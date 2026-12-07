/*
 * This file is part of LuxiInfer.
 * Copyright (c) 2026 深圳陆兮科技有限公司 (LuxiTech Co., Ltd.)
 * SPDX-License-Identifier: LicenseRef-LuxiTech-NC
 *
 * See LICENSES/LicenseRef-LuxiTech-NC.txt for the full terms.
 * Commercial use requires a separate written license: https://www.luxitech.cn/
 */

#pragma once

#include <algorithm>
#include <iterator>
#include <stdexcept>
#include <string>
#include <string_view>

namespace moe_chat {

struct Argument {
  std::string_view name;
  const char* value;
};

inline Argument next_argument(int argc, char** argv, int& index) {
  const std::string_view name = argv[index];
  constexpr std::string_view switches[] = {
      "--interactive",
      "--no-interactive",
      "--enable-thinking",
      "--no-enable-thinking",
      "--ignore-eos",
      "--no-ignore-eos",
      "--stream",
      "--no-stream",
      "--vision",
      "--no-vision",
      "--help"};
  if (std::find(std::begin(switches), std::end(switches), name) !=
      std::end(switches))
    return {name, nullptr};
  if (++index == argc)
    throw std::invalid_argument("Missing value for " + std::string(name));
  return {name, argv[index]};
}

} // namespace moe_chat
