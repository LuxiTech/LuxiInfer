/*
 * This file is part of LuxiInfer.
 * Copyright (c) 2026 深圳陆兮科技有限公司 (LuxiTech Co., Ltd.)
 * SPDX-License-Identifier: LicenseRef-LuxiTech-NC
 *
 * See LICENSES/LicenseRef-LuxiTech-NC.txt for the full terms.
 * Commercial use requires a separate written license: https://www.luxitech.cn/
 */

#include "decode_session.h"
#include <filesystem>
#include "../qnn/phase_memory.h"

namespace moe::decode {

DecodeSession::DecodeSession(
    const std::string& path,
    size_t cache_mib,
    std::shared_ptr<const ModelAdapter> adapter)
    : root(path),
      model(std::move(adapter)),
      core(runtime, path),
      embedding(path) {
  runtime.defer_contexts = true;
  if (!core.mapped || !core.fuse_residual)
    throw std::runtime_error("native mapped residual required");

  cache_encoding_version(cache_encoding);
  runtime.register_op_packages(
      root + "/libet_qnnop.so", shared_operator_providers(getenv("SHARED_MODEL_ROOT")));
  size_t maximum = 0;

  for (int layer = 0; layer < 40; layer++) {
    banks.push_back(std::make_unique<moe::ExpertBank>(root, "banks", layer));
    maximum = std::max(maximum, align4096(banks.back()->maximum + 4095));
  }
  for (int i = 0; i < 2; i++) {
    bank_slots.push_back(std::make_shared<Buffer>(runtime, 4096));
    auto& b = *bank_slots.back();
    check(
        fastrpc_mmap(
            CDSP_DOMAIN_ID, b.fd, b.data, 0, b.size, FASTRPC_MAP_FD_DELAYED),
        "bank slot map");
  }
  const int io_workers = getenv("DECODE_EXPERT_IO_WORKERS")
      ? atoi(getenv("DECODE_EXPERT_IO_WORKERS"))
      : 8;
  if (io_workers < 1 || io_workers > 16)
    throw std::runtime_error("decode reader count must be 1 through 16");
  cache = std::make_unique<ExpertCache>(
      runtime, 40, maximum, cache_mib * 1048576, true, root);

  readers = std::make_unique<ExpertReaders>(io_workers, maximum);
  for (int layer = 0; layer < 40; layer++) {
    attention.emplace_back(
        new Attention(runtime, root, layer, model->is_linear(layer)));
    for (int c = 0; c < 2; ++c)
      if (attention.back()->mapped[c].active)
        core.map_buffer(attention.back()->mapped[c].storage);
    if (attention.back()->fused_router)
      router.emplace_back(nullptr);
    else
      router.emplace_back(new Graph(
          runtime, root + "/layer" + std::to_string(layer) + "/moe-front.bin"));
  }
  shared_io =
      std::make_unique<SharedIo>(runtime, attention, router, core.outbuf[0]);
  core.inbuf[0] = shared_io->hidden;
  core.inbuf[1] = shared_io->ids;
  core.inbuf[2] = shared_io->scores;
  core.inbuf[3] = shared_io->shared;
  core.residual = shared_io->residual;
  head = std::make_unique<Graph>(runtime, root + "/head.bin");
  for (bool output : {false, true}) {
    const int index = head->index(!output, 0);
    auto& tensor = output ? head->outputs[index] : head->inputs[index];
    auto& buffer = output ? head->outbuf[index] : head->inbuf[index];
    if (auto shared = moe::prefill_head_buffer(output, tensor)) {
      runtime.shared_workspace_bytes += buffer->size;
      buffer = shared;
      head->bind(tensor, shared);
    }
  }
  printf(
      "PHASE_MEMORY_SHARED state_bytes=%llu workspace_bytes=%llu\n",
      (unsigned long long)runtime.shared_state_bytes,
      (unsigned long long)runtime.shared_workspace_bytes);
  std::vector<Graph*> graphs;
  for (int i = 0; i < 40; i++) {
    graphs.push_back(&attention[i]->graph);
    if (!attention[i]->fused_router)
      graphs.push_back(router[i].get());
  }
  graphs.push_back(head.get());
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
  validate_rope_tables(cos.size(), sin.size(), context_capacity);
  if (ready_queue) {
    ready_buffer =
        std::make_shared<Buffer>(runtime, 4096, Buffer::CachePolicy::Uncached);
    core.map_buffer(ready_buffer);
  }
  int mapped_banks[41];
  for (int layer = 0; layer < 40; layer++)
    mapped_banks[layer] = cache->fd(layer);
  mapped_banks[40] = cache->size();
  check(
      et_decode_rpc_configure_banks(core.handle, mapped_banks, 41),
      "configure expert bank mapper");
  reset();
}

void DecodeSession::reset() {
  core.end_output_read();
  cache->reset();
  for (auto& a : attention)
    a->reset();
  position = prefix_tokens;
  next_layer = 0;
  in_step = false;
  calls = {};
}

void DecodeSession::embed(
    const int64_t* token,
    int64_t requested_position,
    float* out) {
  if (in_step || requested_position != position || position < prefix_tokens ||
      position >= context_capacity)
    throw std::runtime_error(
        "decode position must advance sequentially from prefill");
  if (*token < 0 || *token >= 248320)
    throw std::runtime_error("token ID");
  in_step = true;
  next_layer = 0;
  calls = {};
  if (*token == model->info().image_pad && getenv("DEVICE_CHAT")) {
    if (image_cursor + 2048 > image_features.size())
      throw std::runtime_error("Image token has no encoded features");
    std::copy_n(image_features.data() + image_cursor, 2048, out);
    image_cursor += 2048;
  } else
    embedding.lookup(*token, out);
  calls[0]++;
}

void DecodeSession::attend(
    int layer,
    const float* x,
    float* norm,
    float* residual) {
  if (!in_step || layer != next_layer)
    throw std::runtime_error("attention layer order");
  core.end_output_read();
  auto& a = *attention[layer];
  a.execute(
      x,
      position,
      reinterpret_cast<const float*>(cos.data()),
      reinterpret_cast<const float*>(sin.data()));
  memcpy(norm, a.graph.output(a.output[0]), 2048 * 4);
  memcpy(residual, a.graph.output(a.output[1]), 2048 * 4);
  calls[1]++;
}

void DecodeSession::route(
    int layer,
    const float* x,
    int32_t* ids,
    float* scores,
    float* shared) {
  if (!in_step || layer != next_layer)
    throw std::runtime_error("router layer order");
  if (attention[layer]->fused_router) {
    auto& a = *attention[layer];
    memcpy(ids, a.graph.output(a.output[4]), 8 * 4);
    memcpy(scores, a.graph.output(a.output[5]), 8 * 4);
    memcpy(shared, a.graph.output(a.output[6]), 2048 * 4);
  } else {
    auto& r = *router[layer];
    memcpy(r.input(r.role_index(true, 0)), x, 2048 * 4);
    r.execute();
    memcpy(ids, r.output(r.role_index(false, 0)), 8 * 4);
    memcpy(scores, r.output(r.role_index(false, 1)), 8 * 4);
    memcpy(shared, r.output(r.role_index(false, 2)), 2048 * 4);
  }
  calls[2]++;
}

void DecodeSession::experts(
    int layer,
    const float* x,
    const int32_t* ids,
    const float* scores,
    const float* shared,
    const float* residual,
    float* out) {
  if (!in_step || layer != next_layer)
    throw std::runtime_error("MoE layer order");
  memcpy(core.input(0), x, 2048 * 4);
  memcpy(core.input(1), ids, 8 * 4);
  memcpy(core.input(2), scores, 8 * 4);
  memcpy(core.input(3), shared, 2048 * 4);
  memcpy(core.residual->data, residual, 2048 * 4);
  core.publish_inputs();
  core.sync_buffer(core.residual, DMA_BUF_SYNC_END | DMA_BUF_SYNC_WRITE);

  auto& bank = *banks[layer];
  auto& output = *bank_slots[layer % 2];
  auto* destination = static_cast<uint8_t*>(output.data);
  memcpy(destination, bank.index.data(), 4096);
  auto* offsets = reinterpret_cast<uint64_t*>(destination + 32);
  std::fill(offsets, offsets + 256, 0);
  std::array<ExpertRead, 8> requests;
  std::set<int> selected;
  for (int i = 0; i < 8; i++) {
    int e = ids[i];
    if (e < 0 || e >= 256 || !selected.insert(e).second)
      throw std::runtime_error("Top8 route");
    size_t offset = bank.offset(e), length = bank.length(e),
           start = offset & ~size_t(4095),
           span = align4096(offset - start + length);
    requests[i] = {bank.fd, 0, start, span, offset - start, length, nullptr};
  }
  cache->prepare(layer, ids, requests.data());
  cache->use_direct(layer, ids, requests.data(), offsets);
  for (int i = 0; i < 8; i++)
    if (!(offsets[ids[i]] >> 63))
      throw std::runtime_error("compact bank requires direct cache weights");
  uint64_t expected_bytes = 0;
  for (const auto& request : requests)
    if (!request.cached)
      expected_bytes += request.read_bytes;
  unsigned hit_mask = 0;

  for (int i = 0; i < 8; i++)
    if (requests[i].cached && !requests[i].cache_destination)
      hit_mask |= 1U << i;
  // ready 模式一次 RPC 内先消费命中，再消费陆续就绪的缺失专家。
  // split 是兼容路径：分别提交命中与缺失，最终仍按原 Top8 rank 求和。
  const bool ready = hit_first && ready_queue && hit_mask != 255;
  const bool split = hit_first && !ready_queue && hit_mask && hit_mask != 255;

  // bank fd/大小/generation/映射窗、常驻层 fd/大小、mask 或 ready-fd、phase。
  // phase: 0=整批，1=命中部分，2=缺失部分，3=ready 队列。
  int descriptor[] = {
      output.fd,
      int(output.size),
      ++generations[layer % 2],
      layer % 2,
      cache->fd(layer),
      cache->size(),
      0,
      0};
  if (split || ready) {
    // Publish before readers start: hits are pinned, and readers write only
    // disjoint miss slots.
    if (!ready)
      cache->publish(layer);
    core.sync_buffer(
        bank_slots[layer % 2], DMA_BUF_SYNC_END | DMA_BUF_SYNC_WRITE);
    descriptor[6] = hit_mask;
    descriptor[7] = 1;
    if (ready) {
      auto* flags = static_cast<uint32_t*>(ready_buffer->data);
      __atomic_store_n(flags, unsigned(descriptor[2]), __ATOMIC_RELEASE);
      __atomic_store_n(flags + 1, 0U, __ATOMIC_RELEASE);
      for (int i = 0; i < 8; i++)
        __atomic_store_n(
            flags + 32 * (i + 1),
            (hit_mask >> i) & 1U,
            __ATOMIC_RELEASE);
      descriptor[6] = ready_buffer->fd;
      descriptor[7] = 3;
    }
    memcpy(core.input(4), descriptor, 32);
  }

  readers->start(
      requests.data(),
      8,
      ready ? static_cast<uint32_t*>(ready_buffer->data) : nullptr,
      cache->fd(layer));
  try {
    if (split)
      core.execute(false);
    if (overlap_feedback)
      attention[layer]->feedback();
    if (ready)
      core.execute(true, layer == 39);
  } catch (...) {
    readers->finish();
    throw;
  }
  readers->finish();
  if (readers->disk_bytes() != expected_bytes)
    throw std::runtime_error("reader chunk byte coverage mismatch");
  if (!ready) {
    if (hit_mask != 255)
      cache->publish(layer);
    core.sync_buffer(
        bank_slots[layer % 2], DMA_BUF_SYNC_END | DMA_BUF_SYNC_WRITE);
  }
  if (split) {
    descriptor[6] = hit_mask ^ 255;
    descriptor[7] = 2;
  }

  memcpy(core.input(4), descriptor, 32);
  if (!ready)
    core.execute(true, layer == 39);
  memcpy(out, core.output(0), 2048 * 4);

  if (!overlap_feedback)
    attention[layer]->feedback();
  calls[3]++;
  next_layer++;
}

void DecodeSession::project(const float* x, float* logits) {
  if (!in_step || next_layer != 40)
    throw std::runtime_error("incomplete decode graph");
  if (core.use_mailbox && !core.service_done.load(std::memory_order_acquire))
    throw std::runtime_error("native forward has not completed");
  core.end_output_read();
  int input = head->index(true, 0), output = head->index(false, 0);
  if (Graph::size(head->inputs[input]) != 2048 * 4 ||
      Graph::size(head->outputs[output]) != 248320 * 4)
    throw std::runtime_error("AR1 head shape");
  memcpy(head->input(input), x, 2048 * 4);
  head->execute();
  memcpy(logits, head->output(output), 248320 * 4);
  calls[4]++;
  position++;
  in_step = false;
}

DecodeSession::~DecodeSession() {
  try {
    core.close();
    for (auto& b : bank_slots)
      check(
          fastrpc_munmap(CDSP_DOMAIN_ID, b->fd, b->data, b->size),
          "bank slot unmap");
    head.reset();
    router.clear();
    attention.clear();
    printf(
        "DECODE_LIFECYCLE context_creates=%llu context_frees=%llu memory_registers=%llu memory_deregisters=%llu\n",
        (unsigned long long)runtime.context_creates,
        (unsigned long long)runtime.context_frees,
        (unsigned long long)runtime.memory_registers,
        (unsigned long long)runtime.memory_deregisters);
  } catch (const std::exception& e) {
    fprintf(stderr, "session cleanup failed: %s\n", e.what());
  }
}

} // namespace moe::decode
