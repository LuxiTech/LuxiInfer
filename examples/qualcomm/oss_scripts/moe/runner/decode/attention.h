/*
 * This file is part of LuxiInfer.
 * Copyright (c) 2026 深圳陆兮科技有限公司 (LuxiTech Co., Ltd.)
 * SPDX-License-Identifier: LicenseRef-LuxiTech-NC
 *
 * See LICENSES/LicenseRef-LuxiTech-NC.txt for the full terms.
 * Commercial use requires a separate written license: https://www.luxitech.cn/
 */

#pragma once

#include "../qnn/qnn_front.h"
#include "cache_utils.h"
#include "../runtime_utils.h"
#include "../state_manager.h"
#include "../cache_encoding.h"
#include "../qnn/mapped_cache.h"
#include <array>
#include <cmath>

namespace moe::decode {

extern std::vector<uint8_t> cache_encoding;
extern std::array<std::vector<uint32_t>, 40> layer_io;

// AR1 的 conv/recurrent state 或 full-attention K/V；这些内存跨 token 常驻。
struct Attention {
  Graph graph;
  bool linear, fused_router;
  int history = 0;
  MappedCache mapped[2];
  const Qnn_Tensor_t& cache_tensor(int c) {
    return mapped[c].active ? mapped[c].metadata : graph.inputs[input[c + (linear ? 1 : 4)]];
  }
  std::vector<int> input, output;
  std::vector<uint16_t> initial[2], maps[2];
  bool resident_prefix_ready[2]{};
  size_t state_elements[2]{};
  int initial_tokens = 0;
  bool identity[2];
  bool swap_state =
      getenv("GDN_STATE_SWAP") && std::string(getenv("GDN_STATE_SWAP")) == "1";
  bool append_kv =
      getenv("KV_APPEND_ONLY") && std::string(getenv("KV_APPEND_ONLY")) == "1";
  int last_position = -1;
  std::shared_ptr<Buffer> alias, state[2];

  Attention(
      Runtime& runtime,
      const std::string& root,
      int layer,
      bool is_linear);

  void reset();

  void clear();

  QuantizedCacheView cache_view(int c);

  void execute(
      const float* hidden,
      int position,
      const float* cos,
      const float* sin);

  void feedback();

};

} // namespace moe::decode
