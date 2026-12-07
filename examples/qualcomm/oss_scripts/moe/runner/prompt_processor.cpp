/*
 * This file is part of LuxiInfer.
 * Copyright (c) 2026 深圳陆兮科技有限公司 (LuxiTech Co., Ltd.)
 * SPDX-License-Identifier: LicenseRef-LuxiTech-NC
 *
 * See LICENSES/LicenseRef-LuxiTech-NC.txt for the full terms.
 * Commercial use requires a separate written license: https://www.luxitech.cn/
 */

#include "prefill/prefill_session.h"
#include "qnn/qnn_cache.h"
#include <executorch/extension/module/module.h>
#include <executorch/extension/tensor/tensor_ptr.h>

void PrefillSession::prepare_decode() {
  finish_memo_copy();
  if (!route_reads.empty())
    throw std::runtime_error("unfinished prefill reads at decode handoff");
  if (read_ahead)
    drain_reads();
  core.end_output_read();
  // DSP mappings fix each fd's length. Retain grouped IO in io_mappings and
  // reuse the AR128 buffers already registered with QNN for subsequent turns.
  core.inbuf[0] = shared_io->hidden;
  core.inbuf[1] = shared_io->ids;
  core.inbuf[2] = shared_io->scores;
  core.inbuf[3] = shared_io->shared;
  core.outbuf[0] = attention[0]->hidden_alias;
  core.residual = shared_io->residual;
  sequence_tokens = 128;
  sequence_start = 0;
  memo_layer = -1;
  staged_router_layer = -1;
}

void PrefillSession::append(
    const int64_t* tokens,
    size_t count,
    const float* features,
    size_t feature_count,
    const float* rotary_cos,
    const float* rotary_sin,
    size_t table_count,
    Qwen35SessionState& state,
    float* logits,
    const std::function<bool()>& stopped) {
  if (!tokens || !count || !logits || state.position < 0 ||
      state.position >= state.capacity ||
      count >= size_t(state.capacity - state.position) ||
      state.capacity != logical_capacity || state.slots != capacity ||
      !prefill_module || !core.handle || feature_count % 2048 ||
      (feature_count && !features))
    throw std::runtime_error("invalid resident prefill request");
  const int last_start = state.position + int((count - 1) / 128) * 128;
  if (std::any_of(
          attention.begin(), attention.end(), [last_start](const auto& a) {
            return a->linear ? a->input.size() != 4 : a->history < last_start;
          }))
    throw std::runtime_error(
        "Re-export prefill with full-context history and valid-length padding");
  validate_rope_tables(
      table_count * sizeof(float), table_count * sizeof(float), state.capacity);
  if (!rotary_cos || !rotary_sin || table_count != cos.size() / sizeof(float))
    throw std::runtime_error("prefill RoPE table geometry");
  if (stopped && stopped())
    throw std::runtime_error("prefill interrupted; reset required");

  const auto started = Clock::now();
  memcpy(cos.data(), rotary_cos, cos.size());
  memcpy(sin.data(), rotary_sin, sin.size());
  import_append_state(state);
  prepare_read_ahead(static_cast<int>(count));
  image_features.clear();
  if (feature_count)
    image_features.assign(features, features + feature_count);
  image_cursor = 0;
  const int begin = state.position;
  int windows = 0;
  for (size_t offset = 0; offset < count; offset += workspace_tokens) {
    const int current = int(std::min(size_t(workspace_tokens), count - offset));
    const int start = state.position;
    const auto window_started = Clock::now();
    auto result = execute_plan(tokens + offset, current, start, stopped);
    if (metrics.calls[1] != 40 * (sequence_tokens / 128) ||
        metrics.calls[3] != 40 * (sequence_tokens / 128) ||
        metrics.assignments != current * 8 * 40)
      throw std::runtime_error("incomplete layer-major prefill");
    memcpy(
        logits,
        result[0].toTensor().const_data_ptr<float>(),
        248320 * sizeof(float));
    export_append_state(state, start, current, offset + current == count);
    ++windows;
    printf(
        "PREFILL_WINDOW order=layer_major start=%d valid_tokens=%d plan_tokens=%d native_calls=%d total_ms=%.6f\n",
        start,
        current,
        sequence_tokens,
        metrics.native_calls,
        elapsed(window_started));
  }
  if (image_cursor != image_features.size())
    throw std::runtime_error("unconsumed prefill image features");
  if (read_ahead)
    drain_reads();
  printf(
      "CHAT_PREFILL order=layer_major start=%d tokens=%zu windows=%d total_ms=%.6f\n",
      begin,
      count,
      windows,
      elapsed(started));
}

void PrefillSession::import_append_state(const Qwen35SessionState& state) {
  drain_reads();
  core.end_output_read();
  memo_layer = -1;
  staged_router_layer = -1;
  if (state.position == 0) {
    for (size_t layer = 0; layer < attention.size(); ++layer)
      attention[layer]->reset(state.layer[layer].cache);
  } else {
    for (int layer = 0; layer < 40; ++layer) {
      auto& a = attention[layer];
      for (int c = 0; c < 2; ++c) {
        if (a->mapped[c].active)
          a->mapped[c].invalidate();
        const auto& tensor = a->cache_tensor(c);
        auto destination = a->mapped[c].active
            ? a->mapped[c].view()
            : qnn_cache_view(tensor, a->cache_data(c));
        const auto& source = state.layer[layer].cache[c];
        if (destination.dtype == CacheDType::PackedAffineUint16 &&
            source.data == destination.data) {
          if (source.elements != destination.elements ||
              source.dtype != destination.dtype ||
              source.scale != destination.scale ||
              source.offset != destination.offset || !state.append_only) {
            throw std::runtime_error("Packed KV handoff layout mismatch");
          }
          continue;
        }
        if (a->linear && source.elements != destination.elements)
          throw std::runtime_error("GDN state import size mismatch");
        write_packed_cache(a->mapped[c].packed_fd(), [&] {
          copy_cache_range(
              source,
              destination,
              a->linear ? CacheLayout::State
                  : c   ? CacheLayout::Value
                        : CacheLayout::Key,
              a->linear || state.append_only
                  ? 0
                  : state.capacity - 1 - state.position,
              a->linear || a->mapped[c].active ? 0 : a->history - state.position,
              a->linear ? source.elements : state.position,
              !a->linear);
        });
      }
    }
  }
  restore_expert_cache(state);
}

void PrefillSession::restore_expert_cache(const Qwen35SessionState& state) {
  for (int layer = 0; layer < 40; ++layer) {
    auto& cache = caches[layer];
    cache.clock = 0;
    for (int slot = 0; slot < capacity; ++slot) {
      cache.entries[slot] = {
          state.layer[layer].experts[slot],
          state.layer[layer].stamps[slot]};
      cache.clock = std::max(cache.clock, cache.entries[slot].stamp);
    }
    stamp_offsets[layer] = cache.clock;
  }
}

std::vector<executorch::runtime::EValue> PrefillSession::execute_plan(
    const int64_t* tokens,
    int count,
    int start,
    const std::function<bool()>& stopped) {
  if (!prefill_module || !tokens || count < 1 || count > workspace_tokens ||
      start < 0 || start > logical_capacity - count)
    throw std::runtime_error("invalid prefill window");
  if (stopped && stopped())
    throw std::runtime_error("prefill interrupted; reset required");
  finish_memo_copy();
  core.end_output_read();
  core.inbuf = plan_inputs;
  core.outbuf[0] = plan_output;
  core.residual = plan_residual;
  sequence_tokens = (count + 127) / 128 * 128;
  sequence_start = start;
  sequence_valid_tokens = count;
  for (int layer = 0; layer < 40; ++layer)
    stamp_offsets[layer] = caches[layer].clock;
  std::vector<int64_t> padded(tokens, tokens + count);
  padded.resize(
      dynamic_plan ? sequence_tokens : workspace_tokens,
      model->info().end_of_text);
  auto input = executorch::extension::make_tensor_ptr(
      {1, int(padded.size())},
      padded.data(),
      executorch::aten::ScalarType::Long);
  stop_requested = &stopped;
  try {
    auto result = prefill_module->execute(
        "prefill_forward", std::vector<executorch::runtime::EValue>{*input});
    stop_requested = nullptr;
    if (!result.ok() || result->size() != 2)
      throw std::runtime_error("layer-major prefill PTE execution failed");
    return std::move(*result);
  } catch (...) {
    stop_requested = nullptr;
    try {
      drain_reads();
    } catch (const std::exception& error) {
      fprintf(stderr, "prefill read cleanup failed: %s\n", error.what());
    }
    throw;
  }
}

void PrefillSession::export_append_state(
    Qwen35SessionState& state, int begin, size_t count, bool final_window) {
  // Only new KV crosses back: historical decode codes retain their original
  // grid and never undergo an additional round trip through prefill encoding.
  for (int layer = 0; layer < 40; ++layer) {
    auto& a = *attention[layer];
    for (int c = 0; c < 2; ++c) {
      const auto& tensor = a.cache_tensor(c);
      auto source = a.mapped[c].active
          ? a.mapped[c].view()
          : qnn_cache_view(tensor, a.export_data(c));
      source.elements = a.export_bytes(c) / 2;
      auto destination = state.layer[layer].cache[c];
      const auto layout = a.linear ? CacheLayout::State
          : c                      ? CacheLayout::Value
                                   : CacheLayout::Key;
      if (!a.linear && a.mapped[c].active && source.data == destination.data) {
        if (source.elements != destination.elements ||
            source.dtype != destination.dtype || source.scale != destination.scale ||
            source.offset != destination.offset)
          throw std::runtime_error("Mapped KV handoff grid mismatch");
        continue;
      }
      if (!a.linear && source.data == destination.data) {
        if (!final_window)
          continue;
        const size_t length = begin + count;
        // Shared FA storage changes stride at stage boundaries. Its grids
        // match, so move the entire valid prefix without re-encoding it.
        copy_cache_range(
            source,
            destination,
            layout,
            source.elements / 512 - length,
            state.append_only ? 0 : destination.elements / 512 - length,
            length,
            true);
        continue;
      }
      if (!a.linear && !state.append_only) {
        // Move old sliding history once before inserting this turn's suffix.
        std::vector<uint16_t> old(
            destination.data, destination.data + destination.elements);
        copy_cache_range(
            {old.data(), old.size(), destination.scale, destination.offset,
             destination.dtype},
            destination,
            layout,
            state.capacity - 1 - begin,
            state.capacity - 1 - begin - count,
            begin);
      }
      write_packed_cache(state.layer[layer].packed_fd[c], [&] {
        copy_cache_range(
            source,
            destination,
            layout,
            a.linear ? 0 : a.mapped[c].active ? begin : source.elements / 512 - count,
            a.linear                ? 0
                : state.append_only ? begin
                                    : state.capacity - 1 - count,
            a.linear ? source.elements : count);
      });
    }
    for (int slot = 0; slot < capacity; ++slot) {
      state.layer[layer].experts[slot] = caches[layer].entries[slot].expert;
      state.layer[layer].stamps[slot] = caches[layer].entries[slot].stamp;
    }
  }
  state.position = begin + count;
}
