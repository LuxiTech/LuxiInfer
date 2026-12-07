/*
 * This file is part of LuxiInfer.
 * Copyright (c) 2026 深圳陆兮科技有限公司 (LuxiTech Co., Ltd.)
 * SPDX-License-Identifier: LicenseRef-LuxiTech-NC
 *
 * See LICENSES/LicenseRef-LuxiTech-NC.txt for the full terms.
 * Commercial use requires a separate written license: https://www.luxitech.cn/
 */

#pragma once

#include <optional>
#include <string>

namespace example {
inline std::string chatml_turn(
    const std::string& user,
    const std::string& system,
    std::optional<bool> previous_ended_with_eos) {
  std::string turn;
  if (previous_ended_with_eos.has_value()) {
    turn = *previous_ended_with_eos ? "\n" : "<|im_end|>\n";
  } else if (!system.empty()) {
    turn = "<|im_start|>system\n" + system + "<|im_end|>\n";
  }
  return turn + "<|im_start|>user\n" + user +
      "<|im_end|>\n<|im_start|>assistant\n";
}
} // namespace example
