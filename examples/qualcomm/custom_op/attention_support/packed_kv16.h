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

namespace attention_cache {

// HMX consumes 32 x 32 panels with interleaved pairs along the reduction axis.
// The value layout fixes the stride to 256 tokens even for the last panel.
struct PackedKv16 {
  static constexpr unsigned heads = 2;
  static constexpr unsigned dimension = 256;
  static constexpr unsigned value_rows = 256;

  static size_t
  key(size_t capacity, unsigned head, unsigned token, unsigned lane) {
    return (head * capacity + (token / 32) * 32) * dimension + (lane / 2) * 64 +
        (token % 32) * 2 + lane % 2;
  }

  static size_t
  value(size_t capacity, unsigned head, unsigned token, unsigned lane) {
    return (head * capacity + (token / value_rows) * value_rows) * dimension +
        (lane / 32) * value_rows * 32 + (token % value_rows / 2) * 64 +
        (lane % 32) * 2 + token % 2;
  }
};

} // namespace attention_cache
