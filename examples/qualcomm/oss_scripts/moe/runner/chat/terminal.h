/*
 * This file is part of LuxiInfer.
 * Copyright (c) 2026 深圳陆兮科技有限公司 (LuxiTech Co., Ltd.)
 * SPDX-License-Identifier: LicenseRef-LuxiTech-NC
 *
 * See LICENSES/LicenseRef-LuxiTech-NC.txt for the full terms.
 * Commercial use requires a separate written license: https://www.luxitech.cn/
 */

#pragma once

#include <cstdio>
#include <istream>
#include <string>

namespace moe_chat {
class ScopedConsoleOutput {
 public:
  explicit ScopedConsoleOutput(FILE* output = nullptr);
  ~ScopedConsoleOutput();
  ScopedConsoleOutput(const ScopedConsoleOutput&) = delete;
  ScopedConsoleOutput& operator=(const ScopedConsoleOutput&) = delete;

 private:
  void restore();
  int stdout_fd, stderr_fd;
};

bool normalize_terminal_line(std::string& line);
bool read_terminal_prompt(std::istream& input, FILE* output, std::string& line);
} // namespace moe_chat
