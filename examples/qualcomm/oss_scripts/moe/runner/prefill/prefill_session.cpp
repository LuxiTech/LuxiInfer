/*
 * This file is part of LuxiInfer.
 * Copyright (c) 2026 深圳陆兮科技有限公司 (LuxiTech Co., Ltd.)
 * SPDX-License-Identifier: LicenseRef-LuxiTech-NC
 *
 * See LICENSES/LicenseRef-LuxiTech-NC.txt for the full terms.
 * Commercial use requires a separate written license: https://www.luxitech.cn/
 */

#include "prefill_session.h"
#include "../prefill_schedule.h"
#include <exception>
#include <fstream>
#include "../../../../custom_op/lowbit/expert_stream.h"
#include "cold_start.h"
#include "read_ahead.h"

PrefillSession::PrefillSession(
    const std::string& path,
    int plan_tokens,
    std::shared_ptr<const moe::ModelAdapter> adapter)
    : root(path),
      model(std::move(adapter)),
      expert_workspace_tokens(prefill_expert_batch_tokens(plan_tokens, true)),
      core(runtime, path, expert_workspace_tokens),
      embedding(path) {
  runtime.defer_contexts = true;
  if (!core.mapped || !core.fuse_residual)
    throw std::runtime_error("native mapped residual required");
  const int layer_count = model->info().layers;
  if (layer_count < 4 || layer_count > 40 || layer_count % 4)
    throw std::runtime_error("prefill layers must contain complete hybrid groups");

  for (int layer = 0; layer < layer_count; layer++) {
    banks.push_back(std::make_unique<moe::ExpertBank>(root, "compact", layer));
    stride = std::max(stride, align4096(banks.back()->maximum + 4095));
  }
  if (plan_tokens < 128 || plan_tokens > 1024 || plan_tokens % 128)
    throw std::runtime_error("invalid prefill plan length");
  capacity = configuredExpertSlots();
  sequence_tokens = plan_tokens;
  workspace_tokens = plan_tokens;
  sequence_valid_tokens = getenv("PREFILL_VALID_TOKENS")
      ? atoi(getenv("PREFILL_VALID_TOKENS"))
      : plan_tokens;
  if (sequence_tokens > 128) {
    // DSP consumes this layer's memo directly. Uncached memory avoids a
    // full-bank CPU cache flush each time the selected expert table changes.
    if (async_io) {
      layer_memo =
          std::make_shared<Buffer>(runtime, 4096 + (256 - capacity) * stride, false, false);
      // Registering a delayed fd does not reserve DSP VA. Map the large bank
      // before QNN restores its contexts and IO, and keep it until Native ends.
      core.map_buffer(layer_memo, FASTRPC_MAP_FD);
    }
    if (layer_memo) {
      staged_ids.resize(sequence_tokens * 8);
      staged_scores.resize(sequence_tokens * 8);
      staged_shared.resize(sequence_tokens * 2048);
    }
  }
  printf(
      "PREFILL_SCHEDULE plan_tokens=%d ar_len=128 layer_major=1 memo_bytes=%zu\n",
      sequence_tokens,
      layer_memo ? layer_memo->size : 0);
  pool_count = reuse ? layer_count : 4;
  if (!reuse)
    throw std::runtime_error("all-LRU cache requires direct buffer reuse");

  // Expert payloads and bank headers are filled before DSP use; state buffers
  // still initialize normally.
  const bool initialize_experts =
      !(getenv("SKIP_EXPERT_ZERO") &&
        std::string(getenv("SKIP_EXPERT_ZERO")) == "1");
  for (int i = 0; i < pool_count; i++) {
    expert_slots.push_back(std::make_shared<Buffer>(
        runtime, 4096 + capacity * stride, initialize_experts));
    core.map_buffer(expert_slots.back());
    caches.emplace_back(capacity);
  }

  const int io_workers =
      getenv("EXPERT_IO_WORKERS") ? atoi(getenv("EXPERT_IO_WORKERS")) : 8;
  const int startup_workers = startup_policy == "none"
      ? io_workers
      : (getenv("STARTUP_IO_WORKERS") ? atoi(getenv("STARTUP_IO_WORKERS"))
                                      : io_workers);
  if (io_workers < 1 || io_workers > 16 || startup_workers < 1 ||
      startup_workers > 16)
    throw std::runtime_error("expert IO workers must be 1 through 16");
  readers = std::make_unique<ExpertReaders>(startup_workers, stride);
  printf(
      "PREFILL_IO_CONFIG workers=%d startup_workers=%d\n",
      io_workers,
      startup_workers);
  if (async_io && !layer_memo)
    for (int i = 0; i < 2; i++) {
      pipeline_banks.push_back(std::make_shared<Buffer>(
          runtime, 4096 + capacity * stride, initialize_experts));
      core.map_buffer(pipeline_banks.back());
    }
  printf(
      "EXPERT_BUFFER_INIT explicit_zero=%d payload_written_before_use=1\n",
      initialize_experts);
  if (startup_policy != "none" && startup_policy != "sync" &&
      startup_policy != "overlap")
    throw std::runtime_error("invalid startup prefetch policy");

  if (startup_policy != "none") {
    if (!async_io)
      throw std::runtime_error("startup preload requires pipeline");
    const char* initial_image = getenv("PREFILL_INITIAL_IMAGE");
    const bool has_initial_image = initial_image && std::string(initial_image) == "1";
    const auto table_path = cold_start_table(root, has_initial_image);
    printf(
        "STARTUP_COLD_PROFILE kind=%s table=%s\n",
        has_initial_image ? "image" : "text",
        table_path.c_str());
    const auto table = bytes(table_path);
    // 启动 profile 仍有每层 64 个候选，仅加载当前容量对应的前缀。
    if (table.size() != 40 * kMaxExpertSlots * 4)
      throw std::runtime_error("cold table dimensions");
    const auto* ids = reinterpret_cast<const int32_t*>(table.data());
    for (int layer = 0; layer < layer_count; layer++) {
      std::set<int> seen;
      for (int i = 0; i < capacity; i++) {
        const int expert = ids[layer * kMaxExpertSlots + i], slot = i;
        if (expert < 0 || expert >= 256 || !seen.insert(expert).second)
          throw std::runtime_error("invalid cold IDs");
        auto& bank = *banks[layer];
        const size_t offset = bank.offset(expert), length = bank.length(expert),
                     aligned = offset & ~size_t(4095);
        const size_t span = align4096(offset - aligned + length);
        startup_reads.push_back(
            {bank.fd,
             0,
             aligned,
             span,
             offset - aligned,
             length,
             static_cast<uint8_t*>(expert_slots[layer]->data) + 4096 +
                 slot * stride});
        caches[layer].entries[slot] = {expert, 0};
      }
    }
    readers->start(startup_reads.data(), startup_reads.size());
    if (startup_policy == "sync")
      readers->finish();
  }

  // Grouped Native output is sequence-sized; QNN registers an AR128 tensor.
  // Give QNN its own chain so one fd is never registered at both lengths.
  const auto chain = expert_workspace_tokens > 128
      ? std::make_shared<Buffer>(runtime, 128 * 2048 * 4)
      : core.outbuf[0];
  const int resident_capacity = getenv("DECODE_CONTEXT_CAPACITY")
      ? atoi(getenv("DECODE_CONTEXT_CAPACITY"))
      : 0;
  shared_io = std::make_unique<SharedIo>(runtime);
  const bool with_vision = getenv("VISION_INPUT") &&
      std::string(getenv("VISION_INPUT")) == "1";
  check(qwen35_shared_prepare_vision(
      with_vision ? (root + "/vision.bin").c_str() : nullptr),
      "prepare shared vision");
  for (int layer = 0; layer < layer_count; layer++) {
    attention.emplace_back(new Attention(
        runtime,
        root,
        layer,
        model->is_linear(layer),
        false,
        resident_capacity));
    if (attention.back()->mapped[0].active)
      for (int c = 0; c < 2; ++c)
        core.map_buffer(attention.back()->mapped[c].storage, FASTRPC_MAP_FD);
    if (!attention.back()->linear) {
      for (int c = 0; c < 2; ++c)
        attention.back()->cache_owner().inbuf[
            attention.back()->cache_input[c]]->shared_views = true;
      const int window = attention.back()->history + 128;
      if (prefill_window && prefill_window != window)
        throw std::runtime_error("inconsistent prefill KV windows");
      prefill_window = window;
    }
    router.emplace_back(new Graph(
        runtime, root + "/layer" + std::to_string(layer) + "/moe-front.bin"));
    // Release each layer's provisional activation IO before building the next.
    shared_io->bind_layer(*attention.back(), *router.back(), chain);
  }
  size_t avoided_host_bytes = 0, retained_handoff_bytes = 0,
         packed_kv16_bytes = 0;
  for (const auto& layer : attention)
    for (int c = 0; c < 2; ++c) {
      if (!layer->swap_state[c])
        avoided_host_bytes += layer->cache_bytes(c) +
            Graph::size(layer->graph.outputs[layer->output[c + 2]]);
      if (!layer->linear && layer->handoff_cache[c].empty())
        avoided_host_bytes += 512 * size_t(layer->history + 128) * 2;
      retained_handoff_bytes += layer->handoff_cache[c].size() * 2;
      if (layer->mapped[c].packed) {
        packed_kv16_bytes += layer->cache_bytes(c);
      }
    }
  printf(
      "PREFILL_STATE_MEMORY avoided_host_bytes=%zu retained_handoff_bytes=%zu\n",
      avoided_host_bytes,
      retained_handoff_bytes);
  if (packed_kv16_bytes) {
    printf("PREFILL_PACKED_KV16 bytes=%zu\n", packed_kv16_bytes);
  }
  // QNN IO remains AR128; grouped Native calls need separate sequence-sized IO.
  if (expert_workspace_tokens == 128) {
    core.inbuf[0] = shared_io->hidden;
    core.inbuf[1] = shared_io->ids;
    core.inbuf[2] = shared_io->scores;
    core.inbuf[3] = shared_io->shared;
    core.residual = shared_io->residual;
  } else
    core.residual = std::make_shared<Buffer>(runtime, plan_tokens * 2048 * 4);
  plan_inputs = core.inbuf;
  plan_output = core.outbuf[0];
  plan_residual = core.residual;
  head = std::make_unique<Graph>(runtime, root + "/head.bin");
  std::vector<Graph*> graphs;
  for (int i = 0; i < layer_count; i++) {
    graphs.push_back(&attention[i]->graph);
    graphs.push_back(router[i].get());
  }
  graphs.push_back(head.get());
  if (const char* enabled = getenv("VISION_INPUT");
      enabled && std::string(enabled) == "1") {
    vision = std::make_unique<VisionEncoder>(runtime, root);
    const std::shared_ptr<Buffer> workspace[] = {plan_inputs[0], plan_residual};
    for (int direction = 0; direction < 2; ++direction) {
      auto& tensor = direction ? vision->graph.outputs[0]
                               : vision->graph.inputs[0];
      auto& buffer = direction ? vision->graph.outbuf[0]
                               : vision->graph.inbuf[0];
      if (Graph::size(tensor) <= workspace[direction]->size) {
        if (!direction && !getenv("DEVICE_CHAT"))
          memcpy(workspace[direction]->data, buffer->data, Graph::size(tensor));
        runtime.shared_workspace_bytes += buffer->size;
        buffer = workspace[direction];
        vision->graph.bind(tensor, buffer);
      }
    }
    printf(
        "VISION_WORKSPACE_REUSE bytes=%llu\n",
        (unsigned long long)runtime.shared_workspace_bytes);
    graphs.push_back(&vision->graph);
  }
  ContextRestore restore;

  restore.load(runtime, graphs);
  for (auto* graph : graphs)
    graph->register_io();
  for (int i = 0; i < 4; i++)
    core.map_buffer(core.inbuf[i]);
  core.map_buffer(core.outbuf[0]);
  core.map_buffer(core.residual);

  const std::string rope_root =
      getenv("CHAT_ROPE_ROOT") ? getenv("CHAT_ROPE_ROOT") : root;
  cos = bytes(rope_root + "/cos.f32");
  sin = bytes(rope_root + "/sin.f32");
  const int rope_positions = cos.size() / (32 * sizeof(float));
  const auto recurrent =
      std::find_if(attention.begin(), attention.end(), [](const auto& a) {
        return a->linear;
      });
  if (const char* capacity = getenv("DECODE_CONTEXT_CAPACITY"))
    logical_capacity = atoi(capacity);
  else if (!prefill_window)
    logical_capacity = rope_positions;
  else if (recurrent == attention.end())
    logical_capacity = std::min(prefill_window, rope_positions);
  else
    logical_capacity =
        (*recurrent)->input.size() == 4 ? prefill_window - 128 : prefill_window;
  if (!prefill_window)
    prefill_window = logical_capacity;
  if (logical_capacity < 1 || sequence_tokens > prefill_window)
    throw std::runtime_error("prefill plan exceeds compiled KV window");
  validate_rope_tables(cos.size(), sin.size(), logical_capacity);
  if (startup_policy != "none") {
    if (startup_policy == "overlap")
      readers->finish();
    for (auto& buffer : expert_slots)
      core.sync_buffer(buffer, DMA_BUF_SYNC_END | DMA_BUF_SYNC_WRITE);
    startup_seed_pending = true;
  }
  if (startup_workers != io_workers) {
    readers.reset();
    readers = std::make_unique<ExpertReaders>(io_workers, stride);
  }
}

void PrefillSession::reset() {
  drain_reads();
  image_cursor = 0;
  staged_router_layer = -1;
  memo_layer = -1;
  memo_valid.fill(false);
  core.end_output_read();
  metrics = {};
  active_group = -1;
  next_layer = 0;
  chunk_start = 0;
  sequence_start = 0;
  for (auto& a : attention)
    a->reset();
  // Startup seeds belong only to the first request; independent samples reset
  // cold entries.
  if (startup_seed_pending)
    startup_seed_pending = false;
  else
    for (auto& cache : caches)
      cache.reset();
}

void PrefillSession::embed(const int64_t* tokens, float* out) {
  core.end_output_read();
  if (chunk_start == sequence_start)
    metrics = {};
  active_group = -1;
  next_layer = 0;
  if (chunk_start < 0 || chunk_start + valid_tokens > logical_capacity)
    throw std::runtime_error("prefill chunk position");
  std::fill(out + valid_tokens * 2048, out + 128 * 2048, 0.f);
  for (int token = 0; token < valid_tokens; token++) {
    if (tokens[token] < 0 || tokens[token] >= 248320)
      throw std::runtime_error("token ID");
    if (tokens[token] == model->info().image_pad) {
      if (image_cursor + 2048 > image_features.size())
        throw std::runtime_error("image tokens exceed encoded features");
      memcpy(
          out + token * 2048, image_features.data() + image_cursor, 2048 * 4);
      image_cursor += 2048;
      continue;
    }
    embedding.lookup(tokens[token], out + token * 2048);
  }
  metrics.calls[0]++;
}

void PrefillSession::prepare_layer_memo(int layer) {
  if (!layer_memo || memo_layer == layer)
    return;
  finish_memo_copy();
  memo_valid.fill(false);
  memo_slot_ids.fill(-1);
  route_first_use.fill(-1);
  memset(
      static_cast<uint8_t*>(layer_memo->data) + expert_stream::kReadyOffset,
      0,
      256 * sizeof(uint32_t));
  memo_offsets.fill(0);
  memo_cold_ids.clear();
  memo_used = 0;
  for (int slot = 0; slot < capacity; slot++) {
    const int expert = caches[layer].entries[slot].expert;
    memo_slot_ids[slot] = expert;
    if (expert < 0)
      continue;
    if (expert >= 256 || memo_offsets[expert])
      throw std::runtime_error("invalid resident expert slot");
    memo_offsets[expert] = expert_stream::kResident | (4096 + slot * stride);
    memo_valid[expert] = true;
  }
  memo_layer = layer;
}

uint8_t* PrefillSession::memo_payload(int layer, int expert) {
  const uint64_t offset = memo_offsets.at(expert);
  if (!offset)
    throw std::runtime_error("expert has no physical payload");
  const auto& buffer = (offset & expert_stream::kResident)
      ? expert_slots.at(layer) : layer_memo;
  const size_t begin = offset & ~expert_stream::kResident;
  if (begin > buffer->size || banks[layer]->length(expert) > buffer->size - begin)
    throw std::runtime_error("expert payload exceeds its bank");
  return static_cast<uint8_t*>(buffer->data) + begin;
}

void PrefillSession::finish_memo_copy() {
  if (memo_copy == MemoCopy::None)
    return;
  readers->finish();
  core.sync_buffer(
      expert_slots[memo_copy_layer], DMA_BUF_SYNC_END | DMA_BUF_SYNC_WRITE);
  memo_copy = MemoCopy::None;
  memo_copy_layer = -1;
  memo_copies.clear();
}

void PrefillSession::attend(
    int layer,
    const float* x,
    float* norm,
    float* residual) {
  if (layer != next_layer)
    throw std::runtime_error("prefill layer order");
  core.end_output_read();
  auto& a = *attention[layer];
  a.prefill(
      x,
      chunk_start,
      reinterpret_cast<const float*>(cos.data()),
      reinterpret_cast<const float*>(sin.data()),
      valid_tokens);
  memcpy(norm, a.hidden(), 128 * 2048 * 4);
  memcpy(residual, a.residual(), 128 * 2048 * 4);
  metrics.calls[1]++;
  // Let the preceding layer's final LRU copy run through this first QNN call
  // before the shared memo is reused for the new layer.
  const int offset = chunk_start - sequence_start;
  if (offset == 0)
    prepare_layer_memo(layer);
  if (layer_memo) {
    if (offset == 0)
      staged_router_layer = -1;
    execute_route(
        layer,
        a.hidden(),
        staged_ids.data() + offset * 8,
        staged_scores.data() + offset * 8,
        staged_shared.data() + offset * 2048);
    if (offset + 128 == sequence_tokens)
      staged_router_layer = layer;
  }
}

void PrefillSession::route(
    int layer,
    const float* x,
    int32_t* ids,
    float* scores,
    float* shared) {
  if (!layer_memo) {
    execute_route(layer, x, ids, scores, shared);
    return;
  }
  if (layer != next_layer || staged_router_layer != layer)
    throw std::runtime_error("prefill router handoff order");
  const int offset = chunk_start - sequence_start;
  memcpy(ids, staged_ids.data() + offset * 8, 128 * 8 * 4);
  memcpy(scores, staged_scores.data() + offset * 8, 128 * 8 * 4);
  memcpy(shared, staged_shared.data() + offset * 2048, 128 * 2048 * 4);
}

void PrefillSession::execute_route(
    int layer,
    const float* x,
    int32_t* ids,
    float* scores,
    float* shared) {
  if (layer != next_layer)
    throw std::runtime_error("router layer order");
  auto& r = *router[layer];
  auto* input = r.input(r.role_index(true, 0));
  if (input != x)
    memcpy(input, x, 128 * 2048 * 4);
  r.execute();
  memcpy(ids, r.output(r.role_index(false, 0)), 128 * 8 * 4);
  if (layer_memo) {
    if (chunk_start == sequence_start)
      finish_memo_copy();
    prefetch_route(layer, ids);
  }
  memcpy(scores, r.output(r.role_index(false, 1)), 128 * 8 * 4);
  memcpy(shared, r.output(r.role_index(false, 2)), 128 * 2048 * 4);
  metrics.calls[2]++;
}

void PrefillSession::prefetch_route(int layer, const int32_t* ids) {
  const int chunk_offset = chunk_start - sequence_start;
  if (chunk_offset == 0) {
    if (!route_reads.empty())
      throw std::runtime_error("unconsumed route prefetch");
    // Keep the allocation stable while workers consume records already
    // published by earlier Router chunks.
    route_reads.resize(256);
    route_read_ids.clear();
  }
  auto& bank = *banks[layer];
  for (int token = 0; token < valid_tokens; token++) {
    std::array<bool, 256> seen{};
    for (int rank = 0; rank < 8; rank++) {
      const int expert = ids[token * 8 + rank];
      if (expert < 0 || expert >= 256 || seen[expert])
        throw std::runtime_error("Top8 route prefetch");
      seen[expert] = true;
      if (route_first_use[expert] >= 0)
        continue;
      route_first_use[expert] = (chunk_offset + token) * 8 + rank;
      if (memo_valid[expert])
        continue;
      auto& request = route_reads[route_read_ids.size()];
      const size_t offset = bank.offset(expert),
                   aligned = offset & ~size_t(4095);
      request.fd = bank.fd;
      request.file_offset = aligned;
      request.prefix = offset - aligned;
      request.payload_bytes = bank.length(expert);
      request.read_bytes = align4096(request.prefix + request.payload_bytes);
      auto empty = std::find(
          memo_slot_ids.begin(), memo_slot_ids.begin() + capacity, -1);
      if (empty != memo_slot_ids.begin() + capacity) {
        const size_t slot = empty - memo_slot_ids.begin();
        *empty = expert;
        memo_offsets[expert] = expert_stream::kResident | (4096 + slot * stride);
        memo_cold_ids.push_back(expert);
      } else {
        if (memo_used >= 256 - capacity)
          throw std::runtime_error("expert memo capacity exceeded");
        memo_offsets[expert] = 4096 + memo_used++ * stride + request.prefix;
      }
      request.cache_destination = memo_payload(layer, expert);
      if (read_ahead)
        request.staged = read_ahead->find(sequence_start, layer, expert);
      request.completion = reinterpret_cast<uint32_t*>(
                               static_cast<uint8_t*>(layer_memo->data) +
                               expert_stream::kReadyOffset) +
          expert;
      route_read_ids.push_back(expert);
    }
  }
  if (chunk_offset == 0)
    readers->start(route_reads.data(), route_read_ids.size(), true);
  else
    readers->extend(route_read_ids.size());
  if (chunk_offset + 128 == sequence_tokens)
    readers->seal();
}

void PrefillSession::fill(
    int layer,
    const std::vector<int>& ids,
    const std::vector<ExpertCache::Binding>& bindings) {
  auto& bank = *banks[layer];
  auto& buffer = *expert_slots[reuse ? layer : layer % 4];
  auto* data = static_cast<uint8_t*>(buffer.data);
  memcpy(data, bank.index.data(), 4096);
  auto* table = reinterpret_cast<uint64_t*>(data + 32);
  std::fill(table, table + 256, 0);
  std::vector<ExpertRead> requests;
  for (size_t j = 0; j < ids.size(); j++) {
    const int e = ids[j];
    table[e] = 4096 + bindings[j].slot * stride;
    if (bindings[j].hit)
      continue;
    size_t offset = bank.offset(e), length = bank.length(e),
           aligned = offset & ~size_t(4095),
           span = align4096(offset - aligned + length);
    requests.push_back({
        bank.fd, 0, aligned, span, offset - aligned, length, data + table[e]});
  }
  if (!requests.empty())
    readers->read(requests.data(), requests.size());
  core.sync_buffer(
      expert_slots[reuse ? layer : layer % 4],
      DMA_BUF_SYNC_END | DMA_BUF_SYNC_WRITE);
}

void PrefillSession::retain_expert_weights(
    int layer,
    const std::vector<ExpertCache::Entry>& previous,
    const std::vector<ExpertCache::Entry>& retained,
    const std::array<std::vector<int>, 2>& bank_ids) {
  std::vector<ExpertRead> retain;
  const bool flush_payloads =
      !layer_memo || chunk_start - sequence_start + 128 == sequence_tokens;
  if (layer_memo && flush_payloads) {
    // Native has consumed all payloads. Dead memo slots can hold resident
    // sources that move to another LRU slot, before any resident is replaced.
    std::array<bool, 256> live{};
    for (const auto& entry : retained)
      if (entry.expert >= 0 &&
          !(memo_offsets[entry.expert] & expert_stream::kResident))
        live[(memo_offsets[entry.expert] - 4096) / stride] = true;
    std::vector<ExpertRead> snapshots;
    for (int slot = 0; slot < capacity; ++slot) {
      const int expert = retained[slot].expert;
      if (expert < 0 || memo_slot_ids[slot] == expert ||
          !(memo_offsets[expert] & expert_stream::kResident))
        continue;
      const auto free =
          std::find(live.begin(), live.begin() + 256 - capacity, false);
      if (free == live.begin() + 256 - capacity)
        throw std::runtime_error("no dead memo slot for LRU permutation");
      *free = true;
      const size_t offset = 4096 + (free - live.begin()) * stride;
      ExpertRead request;
      request.payload_bytes = banks[layer]->length(expert);
      request.cached = memo_payload(layer, expert);
      request.destination = static_cast<uint8_t*>(layer_memo->data) + offset;
      snapshots.push_back(request);
      memo_offsets[expert] = offset;
    }
    if (!snapshots.empty()) {
      readers->read(snapshots.data(), snapshots.size());
    }
  }
  for (int slot = 0; slot < capacity; slot++) {
    const int expert = retained[slot].expert;
    // Intermediate chunks update LRU metadata only. Payloads remain in the
    // current-layer memo until its final chunk; compare with physical seeds.
    const int physical_id =
        layer_memo ? memo_slot_ids[slot] : previous[slot].expert;
    if (!flush_payloads || expert < 0 || physical_id == expert)
      continue;
    const uint8_t* source = layer_memo ? memo_payload(layer, expert) : nullptr;
    for (int ping = 0; !layer_memo && ping < 2; ping++)
      if (std::find(bank_ids[ping].begin(), bank_ids[ping].end(), expert) !=
          bank_ids[ping].end()) {
        auto* data = static_cast<uint8_t*>(pipeline_banks[ping]->data);
        const auto* table = reinterpret_cast<const uint64_t*>(data + 32);
        source = data + table[expert];
      }
    if (!source)
      throw std::runtime_error(
          "retained expert absent from final pipeline banks");
    ExpertRead request;
    request.payload_bytes = banks[layer]->length(expert);
    request.cached = source;
    request.cache_destination =
        static_cast<uint8_t*>(expert_slots[layer]->data) + 4096 + slot * stride;
    retain.push_back(request);
  }
  if (flush_payloads) {
    if (layer_memo) {
      // The payload memo remains untouched until the following layer's first
      // Attention finishes. Decode needs the LRU only after final prefill.
      memo_copies = std::move(retain);
      readers->start(memo_copies.data(), memo_copies.size());
      memo_copy = MemoCopy::Retain;
      memo_copy_layer = layer;
    } else {
      readers->read(retain.data(), retain.size());
      core.sync_buffer(
          expert_slots[layer], DMA_BUF_SYNC_END | DMA_BUF_SYNC_WRITE);
    }
  }
}

void PrefillSession::experts(
    int layer,
    const float* x,
    const int32_t* ids,
    const float* scores,
    const float* shared,
    const float* residual,
    float* out,
    int tokens) {
  if (layer != next_layer)
    throw std::runtime_error("MoE layer order");
  if (tokens < 128 || tokens > sequence_tokens || tokens % 128 ||
      (tokens > 128 &&
       (!layer_memo || tokens != sequence_tokens ||
        chunk_start != sequence_start)))
    throw std::runtime_error("MoE token group");
  const int active_tokens =
      tokens == 128 ? valid_tokens : sequence_valid_tokens;
  if (active_tokens < 1 || active_tokens > tokens)
    throw std::runtime_error("invalid MoE valid length");
  prepare_layer_memo(layer);
  finish_memo_copy();
  bool inputs_published = false;
  auto publish_inputs = [&] {
    if (inputs_published)
      return;
    memcpy(core.input(0), x, tokens * 2048 * 4);
    memcpy(core.input(1), ids, tokens * 8 * 4);
    memcpy(core.input(2), scores, tokens * 8 * 4);
    memcpy(core.input(3), shared, tokens * 2048 * 4);
    memcpy(core.residual->data, residual, tokens * 2048 * 4);
    core.publish_inputs();
    core.sync_buffer(core.residual, DMA_BUF_SYNC_END | DMA_BUF_SYNC_WRITE);
    inputs_published = true;
  };

  // 汇总当前组的 Top8 路由；Attention 的 AR128 与专家归并大小相互独立。
  std::array<int, 256> histogram{}, last_use;
  last_use.fill(-1);
  for (int token = 0; token < active_tokens; token++) {
    std::array<bool, 256> seen{};
    for (int k = 0; k < 8; k++) {
      int e = ids[token * 8 + k];
      if (e < 0 || e >= 256 || seen[e])
        throw std::runtime_error("Top8");
      seen[e] = true;
      ++histogram[e];
      last_use[e] = token * 8 + k;
    }
  }
  auto& cache = caches[reuse ? layer : layer % 4];

  std::vector<int> cached, missing;
  auto previous = cache.entries;

  for (int e = 0; e < 256; e++)
    if (histogram[e]) {
      if (layer_memo ? memo_valid[e] : cache.find(e) >= 0)
        cached.push_back(e);
      else
        missing.push_back(e);
    }
  std::sort(missing.begin(), missing.end(), [&](int a, int b) {
    return last_use[a] < last_use[b];
  });
  const int batch_capacity = capacity;

  // 命中专家先算，缺失读取与计算重叠。多块输入直接消费共享 memo；
  // 单块输入仍用两个受 LRU 槽容量约束的 pipeline bank。
  std::vector<std::vector<int>> batches;
  if (!cached.empty())
    batches.push_back(cached);
  for (size_t offset = 0; offset < missing.size(); offset += batch_capacity)
    batches.emplace_back(
        missing.begin() + offset,
        missing.begin() + std::min(missing.size(), offset + batch_capacity));
  std::vector<ExpertRead> prefetched;
  std::array<std::vector<int>, 2> bank_ids;

  auto stage = [&](size_t batch, std::vector<ExpertRead>& requests) {
    const int ping = batch % 2;
    const auto& selected = batches[batch];
    auto* data = static_cast<uint8_t*>(pipeline_banks[ping]->data);
    auto& bank = *banks[layer];
    memcpy(data, bank.index.data(), 4096);
    auto* table = reinterpret_cast<uint64_t*>(data + 32);
    std::fill(table, table + 256, 0);
    for (size_t j = 0; j < selected.size(); j++)
      table[selected[j]] = 4096 + j * stride;
    bank_ids[ping] = selected;
    requests.resize(selected.size());
    for (size_t j = 0; j < selected.size(); j++) {
      const int expert = selected[j];
      const size_t offset = bank.offset(expert), length = bank.length(expert),
                   aligned = offset & ~size_t(4095);
      requests[j] = {
          bank.fd, 0, aligned, align4096(offset - aligned + length),
          offset - aligned, length, data + 4096 + j * stride};
    }
    readers->start(requests.data(), requests.size());
  };
  if (layer_memo) {
    auto* data = static_cast<uint8_t*>(layer_memo->data);
    auto& bank = *banks[layer];
    auto* table = reinterpret_cast<uint64_t*>(data + 32);
    auto* order =
        reinterpret_cast<uint16_t*>(data + expert_stream::kOrderOffset);
    auto* ready =
        reinterpret_cast<uint32_t*>(data + expert_stream::kReadyOffset);
    memcpy(data, bank.index.data(), 32);
    std::fill(table, table + 256, 0);
    const int32_t resident[] = {
        expert_slots[layer]->fd, int(expert_slots[layer]->size)};
    memcpy(data + expert_stream::kResidentOffset, resident, sizeof(resident));
    // Empty startup slots are filled by the same readers as misses. Flush
    // their cached FD once, before DSP can consume any published readiness.
    for (int expert : memo_cold_ids) {
      uint32_t state;
      while (!(state = __atomic_load_n(ready + expert, __ATOMIC_ACQUIRE))) {
        if (stop_requested && *stop_requested && (*stop_requested)())
          throw std::runtime_error("prefill interrupted; reset required");
        std::this_thread::sleep_for(std::chrono::microseconds(50));
      }
      if (state != expert_stream::kReady)
        throw std::runtime_error("cold resident expert read failed");
    }
    if (!memo_cold_ids.empty()) {
      core.sync_buffer(expert_slots[layer], DMA_BUF_SYNC_END | DMA_BUF_SYNC_WRITE);
      memo_cold_ids.clear();
    }
    std::vector<int> selected = cached;
    std::vector<int> pending = missing;
    std::sort(pending.begin(), pending.end(), [&](int a, int b) {
      return route_first_use[a] < route_first_use[b];
    });
    selected.insert(selected.end(), pending.begin(), pending.end());
    for (size_t i = 0; i < selected.size(); i++) {
      const int expert = selected[i];
      order[i] = expert;
      table[expert] = memo_offsets[expert];
    }
    for (int expert : cached)
      __atomic_store_n(ready + expert, expert_stream::kReady, __ATOMIC_RELEASE);
    for (int expert : missing)
      if (std::find(route_read_ids.begin(), route_read_ids.end(), expert) ==
          route_read_ids.end())
        throw std::runtime_error("expert missing from layer route queue");
    int descriptor[] = {
        layer_memo->fd,
        int(layer_memo->size),
        ++generations[0],
        expert_stream::mapping_control(0, tokens, active_tokens),
        expert_stream::kResidentPhase,
        int(selected.size()),
        active_tokens * 8,
        layer};
    memcpy(core.input(4), descriptor, sizeof(descriptor));
    if (read_ahead && tokens == sequence_tokens && tokens > 128) {
      read_ahead->observe(layer, histogram);
      if (size_t(layer + 1) < banks.size()) {
        read_ahead->schedule(
            sequence_start,
            layer + 1,
            *banks[layer + 1],
            caches[layer + 1],
            *readers);
      }
    }
    try {
      publish_inputs();
      core.execute(true);
    } catch (...) {
      if (!route_reads.empty()) {
        try {
          readers->finish();
        } catch (const std::exception& error) {
          fprintf(stderr, "pending stream read failed: %s\n", error.what());
        }
        route_reads.clear();
        route_read_ids.clear();
      }
      throw;
    }
    metrics.native_calls++;
    metrics.assignments += active_tokens * 8;
    for (int expert : selected)
      memo_valid[expert] = true;
    if (!route_reads.empty() &&
        chunk_start - sequence_start + tokens == sequence_tokens) {
      try {
        readers->finish();
      } catch (...) {
        route_reads.clear();
        route_read_ids.clear();
        throw;
      }
      route_reads.clear();
      route_read_ids.clear();
    }
  } else
    for (size_t batch = 0; batch < batches.size(); batch++) {
      auto& selected = batches[batch];
      const auto bindings = cache.prepare(selected);
      int assignments = 0;
      for (int expert : selected)
        assignments += histogram[expert];
      const bool staged = async_io && !(batch == 0 && !cached.empty());

      std::shared_ptr<Buffer> current;
      int mapping_index;
      if (staged) {
        if (prefetched.empty()) {
          stage(batch, prefetched);
          try {
            publish_inputs();
          } catch (...) {
            // The reader borrows prefetched until finish, including error
            // paths.
            try {
              readers->finish();
            } catch (const std::exception& error) {
              fprintf(stderr, "pending expert read failed: %s\n", error.what());
            }
            throw;
          }
          readers->finish();
        }
        current = pipeline_banks[batch % 2];
        mapping_index = int(batch % 2) + 1;
        core.sync_buffer(current, DMA_BUF_SYNC_END | DMA_BUF_SYNC_WRITE);
      } else {
        fill(layer, selected, bindings);
        current = expert_slots[layer];
        mapping_index = async_io ? 3 : layer % 4;
      }
      std::vector<ExpertRead> next_reads;
      if (async_io && batch + 1 < batches.size())
        stage(batch + 1, next_reads);
      bool last = batch + 1 == batches.size();

      int phase = batch == 0 ? (last ? 0 : 1) : (last ? 3 : 2);
      // bank fd/大小/generation/映射窗、累加阶段、专家数、路由项数、层号。
      // phase: 0=单批，1=首批，2=中间批，3=末批；仅末批合入 shared/residual。
      int descriptor[] = {
          current->fd,
          int(current->size),
          ++generations[mapping_index],
          expert_stream::mapping_control(mapping_index, tokens, active_tokens),
          phase,
          int(selected.size()),
          assignments,
          layer};
      memcpy(core.input(4), descriptor, 32);

      try {
        publish_inputs();
        core.execute(last);
      } catch (...) {
        // next_reads 的存储被 reader 借用，异常展开前也必须等读取结束。
        if (!next_reads.empty()) {
          try {
            readers->finish();
          } catch (const std::exception& error) {
            fprintf(stderr, "pending expert read failed: %s\n", error.what());
          }
        }
        throw;
      }
      metrics.native_calls++;
      metrics.assignments += assignments;
      if (!next_reads.empty()) {
        readers->finish();
      }
      prefetched = std::move(next_reads);
    }

  // Preserve AR128 slot order when one expert call spans several blocks.
  if (tokens > 128) {
    for (int block = 0; block + 128 < tokens; block += 128)
      cache.advance(ids + block * 8, 128, block, stamp_offsets[layer]);
    chunk_start = sequence_start + tokens - 128;
    last_use.fill(-1);
    valid_tokens = active_tokens - (tokens - 128);
    for (int i = 0; i < valid_tokens * 8; i++) {
      const int expert = ids[(tokens - 128) * 8 + i];
      last_use[expert] = i;
    }
    previous = cache.entries;
  }

  const uint64_t stamp_base =
      stamp_offsets[layer] + uint64_t(chunk_start - sequence_start) * 8;
  if (async_io) {
    auto slots = ExpertCache::plan_retention(previous, last_use, stamp_base);
    retain_expert_weights(layer, previous, slots, bank_ids);
    cache.entries = std::move(slots);
  } else {
    for (auto& entry : cache.entries)
      if (entry.expert >= 0 && last_use[entry.expert] >= 0)
        entry.stamp = stamp_base + last_use[entry.expert] + 1;
  }
  cache.clock = stamp_base + uint64_t(valid_tokens) * 8;
  memcpy(out, core.output(0), tokens * 2048 * 4);
  if (sequence_tokens == 128)
    attention[layer]->feedback();
  metrics.calls[3] += tokens / 128;
  if (chunk_start - sequence_start + 128 == sequence_tokens)
    next_layer++;
}

void PrefillSession::project(const float* x, float* logits) {
  if (next_layer != int(attention.size()))
    throw std::runtime_error("incomplete prefill graph");
  core.end_output_read();
  int in = head->index(true, 0), out = head->index(false, 0);
  const size_t count = Graph::elements(head->inputs[in]);
  if (count != 2048 && count != 128 * 2048)
    throw std::runtime_error("prefill head shape");
  if (count == 2048)
    memcpy(head->input(in), x + (valid_tokens - 1) * 2048, count * 4);
  else {
    memcpy(head->input(in), x, count * 4);
    memcpy(
        static_cast<float*>(head->input(in)) + 127 * 2048,
        x + (valid_tokens - 1) * 2048,
        2048 * 4);
  }
  head->execute();
  memcpy(logits, head->output(out), 248320 * 4);
  metrics.calls[4]++;
  finish_memo_copy();
  chunk_start += valid_tokens;
}

void PrefillSession::prepare_read_ahead(int prompt_tokens) {
#if defined(SM_MOE_DSP_ARCH) && SM_MOE_DSP_ARCH == 81
  if (read_ahead)
    drain_reads();
  if (prefill_has_next_grouped_window(
          prompt_tokens, workspace_tokens, bool(layer_memo)))
    read_ahead = std::make_unique<ExpertReadAhead>(
        stride, banks.size(), readers->worker_count());
#else
  (void)prompt_tokens;
#endif
}

void PrefillSession::drain_reads() {
  std::exception_ptr failure;
  if (readers) {
    try {
      readers->drain();
    } catch (...) {
      failure = std::current_exception();
    }
  }
  if (memo_copy == MemoCopy::Retain) {
    try {
      core.sync_buffer(
          expert_slots[memo_copy_layer], DMA_BUF_SYNC_END | DMA_BUF_SYNC_WRITE);
    } catch (...) {
      if (!failure)
        failure = std::current_exception();
    }
  }
  route_reads.clear();
  route_read_ids.clear();
  read_ahead.reset();
  memo_copies.clear();
  memo_copy = MemoCopy::None;
  memo_copy_layer = -1;
  memo_layer = -1;
  staged_router_layer = -1;
  if (failure)
    std::rethrow_exception(failure);
}

void PrefillSession::finish_prefill_native() {
  drain_reads();
  readers.reset();
  core.close();
  layer_memo.reset();
}

PrefillSession::~PrefillSession() {
  try {
    finish_prefill_native();
    vision.reset();
    head.reset();
    router.clear();
    attention.clear();
    printf(
        "PTE_LIFECYCLE context_creates=%llu context_frees=%llu memory_registers=%llu memory_deregisters=%llu\n",
        (unsigned long long)runtime.context_creates,
        (unsigned long long)runtime.context_frees,
        (unsigned long long)runtime.memory_registers,
        (unsigned long long)runtime.memory_deregisters);
  } catch (const std::exception& e) {
    fprintf(stderr, "session cleanup failed: %s\n", e.what());
  }
}
