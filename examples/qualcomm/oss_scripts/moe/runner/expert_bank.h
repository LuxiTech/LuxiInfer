/*
 * This file is part of LuxiInfer.
 * Copyright (c) 2026 深圳陆兮科技有限公司 (LuxiTech Co., Ltd.)
 * SPDX-License-Identifier: LicenseRef-LuxiTech-NC
 *
 * See LICENSES/LicenseRef-LuxiTech-NC.txt for the full terms.
 * Commercial use requires a separate written license: https://www.luxitech.cn/
 */

#pragma once
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace moe {
class ExpertBank {
 public:
  ExpertBank(const std::string& root, const char* directory, int layer);
  ~ExpertBank();
  ExpertBank(const ExpertBank&) = delete;
  ExpertBank& operator=(const ExpertBank&) = delete;
  size_t offset(int expert) const;
  size_t length(int expert) const;
  const std::vector<uint8_t> index;
  size_t maximum = 0;
  int fd = -1;
};
} // namespace moe
