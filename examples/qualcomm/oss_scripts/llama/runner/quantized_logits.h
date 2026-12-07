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
#include <cstdint>
#include <type_traits>

#if defined(__aarch64__)
#include <arm_neon.h>
#endif

namespace example {

// Positive per-tensor scales preserve argmax, including the first-index tie
// rule.
template <typename T>
int32_t quantized_argmax(const T* logits, int32_t size) {
#if defined(__aarch64__)
  if constexpr (std::is_same_v<T, uint16_t>) {
    constexpr int32_t block_size = 64;
    if (size < block_size) {
      return std::max_element(logits, logits + size) - logits;
    }
    // Keep the first winning block so the index lookup rereads at most 64 codes.
    uint16_t maximum = 0;
    int32_t first_block = 0;
    int32_t start = 0;
    for (; start <= size - block_size; start += block_size) {
      const uint16_t* block = logits + start;
      const auto max01 = vmaxq_u16(vld1q_u16(block), vld1q_u16(block + 8));
      const auto max23 =
          vmaxq_u16(vld1q_u16(block + 16), vld1q_u16(block + 24));
      const auto max45 =
          vmaxq_u16(vld1q_u16(block + 32), vld1q_u16(block + 40));
      const auto max67 =
          vmaxq_u16(vld1q_u16(block + 48), vld1q_u16(block + 56));
      const auto value = vmaxvq_u16(
          vmaxq_u16(vmaxq_u16(max01, max23), vmaxq_u16(max45, max67)));
      if (value > maximum) {
        maximum = value;
        first_block = start;
      }
    }
    if (start < size) {
      const uint16_t* tail = std::max_element(logits + start, logits + size);
      if (*tail > maximum) {
        return tail - logits;
      }
    }
    const auto* block = logits + first_block;
    return std::find(block, block + block_size, maximum) - logits;
  }
#endif
  return std::max_element(logits, logits + size) - logits;
}

} // namespace example
