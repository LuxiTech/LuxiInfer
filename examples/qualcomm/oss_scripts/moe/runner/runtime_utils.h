/*
 * This file is part of LuxiInfer.
 * Copyright (c) 2026 深圳陆兮科技有限公司 (LuxiTech Co., Ltd.)
 * SPDX-License-Identifier: LicenseRef-LuxiTech-NC
 *
 * See LICENSES/LicenseRef-LuxiTech-NC.txt for the full terms.
 * Commercial use requires a separate written license: https://www.luxitech.cn/
 */

#pragma once
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

using Clock = std::chrono::steady_clock;

inline double elapsed(Clock::time_point started) {
  return std::chrono::duration<double, std::milli>(Clock::now() - started)
      .count();
}

inline size_t align4096(size_t size) {
  return (size + 4095) & ~size_t(4095);
}

void validate_rope_tables(size_t cos_bytes, size_t sin_bytes, size_t positions);

std::vector<uint8_t> bytes(const std::string& name);
void save(const std::string& name, const void* data, size_t size);
