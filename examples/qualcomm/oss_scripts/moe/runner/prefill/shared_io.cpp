/*
 * This file is part of LuxiInfer.
 * Copyright (c) 2026 深圳陆兮科技有限公司 (LuxiTech Co., Ltd.)
 * SPDX-License-Identifier: LicenseRef-LuxiTech-NC
 *
 * See LICENSES/LicenseRef-LuxiTech-NC.txt for the full terms.
 * Commercial use requires a separate written license: https://www.luxitech.cn/
 */

#include "shared_io.h"
#include "../qwen35_ports.h"

void SharedIo::bind(
    Graph& graph,
    bool input,
    int index,
    const std::shared_ptr<Buffer>& buffer) {
  auto& tensors = input ? graph.inputs : graph.outputs;
  auto& buffers = input ? graph.inbuf : graph.outbuf;
  if (Graph::size(tensors[index]) > buffer->size)
    throw std::runtime_error(
        "shared IO capacity: " + graph.name + (input ? " input " : " output ") +
        std::to_string(index) + " requires " +
        std::to_string(Graph::size(tensors[index])) + " bytes, allocated " +
        std::to_string(buffer->size));
  buffers[index] = buffer;
  graph.bind(tensors[index], buffer);
}

SharedIo::SharedIo(Runtime& runtime) {
  auto allocate = [&](size_t size) {
    auto buffer = std::make_shared<Buffer>(runtime, size);
    bytes += buffer->size;
    return buffer;
  };
  hidden = allocate(128 * 2048 * 4);
  residual = allocate(128 * 2048 * 4);
  ids = allocate(128 * 8 * 4);
  scores = allocate(128 * 8 * 4);
  shared = allocate(128 * 2048 * 4);
  cos = allocate(128 * 32 * 4);
  sin = allocate(128 * 32 * 4);
  last_token_index = allocate(sizeof(int32_t));
}

void SharedIo::bind_layer(
    Attention& a,
    Graph& r,
    const std::shared_ptr<Buffer>& chain) {
  moe::check_qwen_ports(r, 128);
  bind(a.graph, true, a.input[0], chain);
  a.hidden_alias = chain;
  if (a.linear && a.input.size() == 4)
    bind(a.graph, true, a.input[3], last_token_index);
  // Recurrent and KV buffers remain private to each layer for the full session.
  if (!a.linear) {
    // The first full-attention graph supplies the compiled prefill window.
    if (!mask) {
      mask = std::make_shared<Buffer>(
          a.graph.runtime, Graph::size(a.graph.inputs[a.input[3]]));
      bytes += mask->size;
    }
    bind(a.graph, true, a.input[1], cos);
    bind(a.graph, true, a.input[2], sin);
    bind(a.graph, true, a.input[3], mask);
  }
  bind(a.graph, false, a.output[0], hidden);
  bind(a.graph, false, a.output[1], residual);
  bind(r, true, r.role_index(true, 0), hidden);
  bind(r, false, r.role_index(false, 0), ids);
  bind(r, false, r.role_index(false, 1), scores);
  bind(r, false, r.role_index(false, 2), shared);
}
