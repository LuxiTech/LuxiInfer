/*
 * This file is part of LuxiInfer.
 * Copyright (c) 2026 深圳陆兮科技有限公司 (LuxiTech Co., Ltd.)
 * SPDX-License-Identifier: LicenseRef-LuxiTech-NC
 *
 * See LICENSES/LicenseRef-LuxiTech-NC.txt for the full terms.
 * Commercial use requires a separate written license: https://www.luxitech.cn/
 */

#pragma once

#include <stdexcept>

// QNN always consumes AR128 blocks. Native can merge four or more blocks
// when the layer's expert weights are available together.
constexpr int prefill_expert_batch_tokens(int window_tokens, bool has_layer_memo) {
  constexpr int block_tokens = 128;
  return has_layer_memo && window_tokens >= 4 * block_tokens ? window_tokens
                                                             : block_tokens;
}

constexpr bool prefill_has_next_grouped_window(
    int tokens,
    int workspace_tokens,
    bool has_layer_memo) {
  if (tokens <= workspace_tokens)
    return false;
  const int remaining = tokens - workspace_tokens;
  const int next = remaining < workspace_tokens ? remaining : workspace_tokens;
  return prefill_expert_batch_tokens((next + 127) / 128 * 128, has_layer_memo) >
      128;
}

inline int prefill_plan_tokens(int prompt_tokens, int workspace_tokens) {
  if (prompt_tokens < 128 || prompt_tokens % 128 || workspace_tokens < 128 ||
      workspace_tokens > 1024 || workspace_tokens % 128)
    throw std::runtime_error("invalid AR128 prefill workspace");
  return prompt_tokens < workspace_tokens ? prompt_tokens : workspace_tokens;
}
