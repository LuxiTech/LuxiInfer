/*
 * This file is part of LuxiInfer.
 * Copyright (c) 2026 深圳陆兮科技有限公司 (LuxiTech Co., Ltd.)
 * SPDX-License-Identifier: LicenseRef-LuxiTech-NC
 *
 * See LICENSES/LicenseRef-LuxiTech-NC.txt for the full terms.
 * Commercial use requires a separate written license: https://www.luxitech.cn/
 */

#include "attention.h"
#include "../qnn/qnn_cache.h"
#include "../qnn/phase_memory.h"
#include "../qwen35_ports.h"

namespace moe::decode {

Attention::Attention(
    Runtime& runtime,
    const std::string& root,
    int layer,
    bool is_linear)
    : graph(
          runtime,
          root + "/layer" + std::to_string(layer) + "/attention.bin"),
      linear(is_linear) {
  const auto& order = layer_io[layer];
  if (order.size() < 2 || order.size() != 2 + order[0] + order[1] ||
      order[0] != graph.inputs.size() || order[1] != graph.outputs.size())
    throw std::runtime_error("AR1 IO order");
  if (!graph.role_inputs.empty()) {
    moe::check_qwen_ports(graph, 1);
    const auto& ports = *graph.shared_binding->ports;
    for (const auto& port : ports.inputs)
      if (order[2 + port.logical] != port.argument)
        throw std::runtime_error(
            "AR1 input order differs from the shared graph");
    for (const auto& port : ports.outputs)
      if (order[2 + order[0] + port.logical] != port.argument)
        throw std::runtime_error(
            "AR1 output order differs from the shared graph");
    input = graph.role_inputs;
    output = graph.role_outputs;
    fused_router = true;
  } else {
    if (order[0] != (linear ? 3 : 6) || (order[1] != 4 && order[1] != 7))
      throw std::runtime_error("AR1 IO order");
    for (unsigned i = 0; i < order[0]; i++)
      input.push_back(graph.index(true, order[2 + i]));
    for (unsigned i = 0; i < order[1]; i++)
      output.push_back(graph.index(false, order[2 + order[0] + i]));
    fused_router = order[1] == 7;
  }
  for (int c = 0; c < 2; c++) {
    const int target = input[c + (linear ? 1 : 4)];
    const auto live = moe::prefill_resident_cache(layer, c);
    if (!linear && FIELD(graph.inputs[target], dataType) == QNN_DATATYPE_INT_32) {
      mapped[c].initialize(graph, graph.outputs[output[c + 2]], layer, c, true);
      mapped[c].storage = moe::prefill_state_buffer(
          layer, c, false, mapped[c].metadata, mapped[c].packed);
      if (mapped[c].storage)
        runtime.shared_state_bytes += Graph::size(mapped[c].metadata);
      else
        mapped[c].storage = std::make_shared<Buffer>(runtime, Graph::size(mapped[c].metadata), false, false);
      mapped[c].storage->shared_views = true;
      state[c] = mapped[c].storage;
      state_elements[c] = Graph::elements(mapped[c].metadata);
      history = state_elements[c] / 512;
      initial_tokens = getenv("PREFILL_VALID_TOKENS")
          ? atoi(getenv("PREFILL_VALID_TOKENS"))
          : getenv("PREFILL_TOKENS") ? atoi(getenv("PREFILL_TOKENS")) : 128;
      if (!append_kv || initial_tokens < 0 || initial_tokens > history)
        throw std::runtime_error("Mapped KV requires a valid append-only prefix");
      resident_prefix_ready[c] = live.same_storage_and_encoding(mapped[c].view());
      if (initial_tokens && !resident_prefix_ready[c]) {
        initial[c].resize(512 * size_t(initial_tokens));
        auto destination = qnn_cache_view(mapped[c].metadata, initial[c].data());
        destination.elements = initial[c].size();
        auto source = live;
        std::vector<uint8_t> old;
        size_t source_begin = 0;
        if (!source.data) {
          const auto encoding =
              read_cache_encoding(cache_encoding, layer * 2 + c);
          old = bytes(
              root + "/cache-prefill/layer" + std::to_string(layer) +
              "-cache" + std::to_string(c) + ".u16");
          if (old.size() != encoding.elements * 2 || encoding.elements % 512 ||
              size_t(initial_tokens) > encoding.elements / 512)
            throw std::runtime_error("Mapped KV prefix metadata");
          source = {
              reinterpret_cast<uint16_t*>(old.data()),
              encoding.elements,
              encoding.scale,
              encoding.offset};
          source_begin = source.elements / 512 - initial_tokens;
        }
        copy_cache_range(
            source,
            destination,
            c ? CacheLayout::Value : CacheLayout::Key,
            source_begin,
            0,
            initial_tokens);
      }
      maps[c] = grid_map(graph.outputs[output[c+2]], mapped[c].metadata);
      identity[c] = maps[c].empty();
      continue;
    }
    if (auto shared = moe::prefill_state_buffer(
            layer, c, false, graph.inputs[target])) {
      runtime.shared_state_bytes += graph.inbuf[target]->size;
      graph.inbuf[target] = shared;
      graph.bind(graph.inputs[target], shared);
    }
    if (linear) {
      const int out = output[c + 2];
      if (auto shared = moe::prefill_state_buffer(
              layer, c, true, graph.outputs[out])) {
        runtime.shared_state_bytes += graph.outbuf[out]->size;
        graph.outbuf[out] = shared;
        graph.bind(graph.outputs[out], shared);
      }
    }
    state[c] = graph.inbuf[target];
    if (!linear)
      history = Graph::elements(graph.inputs[target]) / 512;
    const auto destination = cache_view(c);
    state_elements[c] = destination.elements;
    initial_tokens = getenv("PREFILL_VALID_TOKENS")
        ? atoi(getenv("PREFILL_VALID_TOKENS"))
        : getenv("PREFILL_TOKENS") ? atoi(getenv("PREFILL_TOKENS"))
                                   : 128;
    if (linear && live.data) {
      if (live.elements != destination.elements)
        throw std::runtime_error("GDN state layout");
      if (!live.same_storage_and_encoding(destination))
        copy_cache_range(
            live, destination, CacheLayout::State, 0, 0, live.elements);
      resident_prefix_ready[c] = true;
    } else {
      auto source = live;
      std::vector<uint8_t> file;
      if (!source.data) {
        const auto encoding =
            read_cache_encoding(cache_encoding, layer * 2 + c);
        file = bytes(
            root + "/cache-prefill/layer" + std::to_string(layer) + "-cache" +
            std::to_string(c) + ".u16");
        if (file.size() != encoding.elements * sizeof(uint16_t))
          throw std::runtime_error("prefill cache metadata");
        source = {
            reinterpret_cast<uint16_t*>(file.data()),
            encoding.elements,
            encoding.scale,
            encoding.offset};
      }
      const size_t source_window = source.elements / 512;
      if (linear && destination.elements != source.elements)
        throw std::runtime_error("GDN state layout");
      if (!linear &&
          (!source_window || source.elements % 512 ||
           destination.elements != 512 * size_t(history) ||
           initial_tokens < 0 || size_t(initial_tokens) > source_window ||
           initial_tokens > history))
        throw std::runtime_error("KV cache layout or prefix length");
      initial[c].resize(
          linear ? source.elements : 512 * size_t(initial_tokens));
      if (!initial[c].empty())
        copy_cache_range(
            source,
            {initial[c].data(),
             initial[c].size(),
             destination.scale,
             destination.offset,
             destination.dtype},
            linear ? CacheLayout::State
                   : (c ? CacheLayout::Value : CacheLayout::Key),
            linear || live.data ? 0 : source_window - initial_tokens,
            0,
            linear ? source.elements : initial_tokens);
    }
    maps[c] = grid_map(graph.outputs[output[c + 2]], graph.inputs[target]);
    identity[c] = true;
    for (size_t i = 0; i < maps[c].size(); i++)
      if (maps[c][i] != i) {
        identity[c] = false;
        break;
      }
  }
}

QuantizedCacheView Attention::cache_view(int c) {
  if (c < 0 || c >= 2)
    throw std::runtime_error("Invalid cache index");
  if (mapped[c].active)
    return mapped[c].view();
  return qnn_cache_view(
      cache_tensor(c), state[c]->data);
}

void Attention::reset() {
  last_position = initial_tokens - 1;
  for (int c = 0; c < 2; ++c) {
    auto destination = cache_view(c);
    if (mapped[c].active) mapped[c].invalidate();
    if (resident_prefix_ready[c])
      continue;
    write_packed_cache(mapped[c].packed_fd(), [&] {
      clear_cache(destination);
      if (linear || initial_tokens)
        copy_cache_range(
          {initial[c].data(),
           initial[c].size(),
           destination.scale,
           destination.offset},
          destination,
          linear ? CacheLayout::State
                 : (c ? CacheLayout::Value : CacheLayout::Key),
          0,
          linear || append_kv ? 0 : history - initial_tokens,
          linear ? initial[c].size() : initial_tokens);
    });
  }
}

void Attention::clear() {
  last_position = -1;
  if (resident_prefix_ready[0] || resident_prefix_ready[1])
    initial_tokens = 0;
  for (int c = 0; c < 2; ++c) {
    write_packed_cache(mapped[c].packed_fd(), [&] {
      clear_cache(cache_view(c));
    });
    if (mapped[c].active) mapped[c].invalidate();
  }
}

void Attention::execute(
    const float* hidden,
    int position,
    const float* cos,
    const float* sin) {
  last_position = position;
  memcpy(alias->data, hidden, 2048 * 4);
  if (!linear) {
    if (position < 0 || position > history)
      throw std::runtime_error("FA position");
    memcpy(graph.input(input[1]), cos + position * 32, 32 * 4);
    memcpy(graph.input(input[2]), sin + position * 32, 32 * 4);
    if (mapped[0].active) {
      const int lengths[] = {1, 0, position};
      memcpy(graph.input(input[3]), lengths, sizeof(lengths));
      for (int c = 0; c < 2; ++c)
        mapped[c].publish(graph, input[c+4], identity[0] && identity[1]);
    } else {
    auto* mask = static_cast<float*>(graph.input(input[3]));
    std::fill(mask, mask + history + 1, -255.f);
    if (append_kv) {
      std::fill(mask, mask + position, 0.f);
      mask[history] = 0.f;
    } else
      std::fill(mask + history - position, mask + history + 1, 0.f);
    }
  }
  graph.execute();
}

void Attention::feedback() {
  // 只有布局和量化网格都一致时，GDN 才能交换句柄而不复制 state。
  // append 模式只写当前 token 的 K/V；历史槽无需每步整体搬移。
  for (int c = 0; c < 2; c++) {
    auto* from = static_cast<const uint16_t*>(graph.output(output[c + 2]));
    auto* to = static_cast<uint16_t*>(state[c]->data);
    if (mapped[c].packed && last_position < history) {
      using attention_cache::PackedKv16;
      write_packed_cache(mapped[c].packed_fd(), [&] {
        for (unsigned h = 0; h < PackedKv16::heads; ++h) {
          for (unsigned d = 0; d < PackedKv16::dimension; ++d) {
            const auto code = from[h * PackedKv16::dimension + d];
            const auto offset = c
                ? PackedKv16::value(history, h, last_position, d)
                : PackedKv16::key(history, h, last_position, d);
            to[offset] = identity[c] ? code : maps[c][code];
          }
        }
      });
    } else if (linear && identity[c] && swap_state) {
      const int in = input[c + 1], out = output[c + 2];
      if (Graph::size(graph.inputs[in]) != Graph::size(graph.outputs[out]) ||
          FIELD(graph.inputs[in], dataType) !=
              FIELD(graph.outputs[out], dataType))
        throw std::runtime_error("state swap layout");
      if (FIELD(graph.inputs[in], rank) != FIELD(graph.outputs[out], rank) ||
          !std::equal(
              FIELD(graph.inputs[in], dimensions),
              FIELD(graph.inputs[in], dimensions) +
                  FIELD(graph.inputs[in], rank),
              FIELD(graph.outputs[out], dimensions)))
        throw std::runtime_error("state swap dimensions");
      // Both memory handles already belong to this context and have identical
      // layouts.
      std::swap(
          FIELD(graph.inputs[in], memHandle),
          FIELD(graph.outputs[out], memHandle));
      std::swap(graph.inbuf[in], graph.outbuf[out]);
      state[c] = graph.inbuf[in];
      graph.bindings[FIELD(graph.inputs[in], id)] = graph.inbuf[in];
      graph.bindings[FIELD(graph.outputs[out], id)] = graph.outbuf[out];
    } else if (linear) {
      if (identity[c])
        memcpy(to, from, state_elements[c] * 2);
      else
        for (size_t i = 0; i < state_elements[c]; i++)
          to[i] = maps[c][from[i]];
    } else if (append_kv && last_position < history) {
      if (c == 0)
        for (int row = 0; row < 512; row++)
          to[row * history + last_position] =
              identity[c] ? from[row] : maps[c][from[row]];
      else
        for (int h = 0; h < 2; h++)
          for (int i = 0; i < 256; i++)
            to[h * history * 256 + last_position * 256 + i] =
                identity[c] ? from[h * 256 + i] : maps[c][from[h * 256 + i]];
    } else if (c == 0)
      for (int row = 0; row < 512; row++) {
        memmove(to + row * history, to + row * history + 1, (history - 1) * 2);
        to[row * history + history - 1] =
            identity[c] ? from[row] : maps[c][from[row]];
      }
    else
      for (int h = 0; h < 2; h++) {
        memmove(
            to + h * history * 256,
            to + h * history * 256 + 256,
            (history - 1) * 256 * 2);
        if (identity[c])
          memcpy(
              to + h * history * 256 + (history - 1) * 256,
              from + h * 256,
              256 * 2);
        else
          for (int i = 0; i < 256; i++)
            to[h * history * 256 + (history - 1) * 256 + i] =
                maps[c][from[h * 256 + i]];
      }
  }
}

std::vector<uint8_t> cache_encoding;
std::array<std::vector<uint32_t>, 40> layer_io;

} // namespace moe::decode
