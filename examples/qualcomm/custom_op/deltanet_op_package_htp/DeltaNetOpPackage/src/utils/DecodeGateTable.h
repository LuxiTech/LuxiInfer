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

struct DecodeGateTable {
  static constexpr size_t kBlocksPerHead = 65536 / 64;
  const uint32_t* words = nullptr;
  size_t word_count = 0;
  size_t directory_words = 0;

  bool lookup(size_t head, uint16_t code, uint16_t& result) const {
    if (directory_words == 0) {
      // Legacy LUTs store two adjacent uint16 codes per little-endian word.
      const uint32_t pair = words[head * 32768 + code / 2];
      result = static_cast<uint16_t>(pair >> ((code & 1) * 16));
      return true;
    }

    // Each 64-code block has an absolute payload word offset and a base/width.
    const size_t entry = 2 * (head * kBlocksPerHead + code / 64);
    const size_t offset = words[entry];
    const uint32_t descriptor = words[entry + 1];
    const uint32_t width = descriptor >> 16;
    if (width > 16 || offset < directory_words || offset > word_count ||
        2 * width > word_count - offset) {
      return false;
    }
    const uint16_t minimum = static_cast<uint16_t>(descriptor);
    if (width == 0) {
      result = minimum;
      return true;
    }

    const uint32_t bit = (code % 64) * width;
    const size_t word = offset + bit / 32;
    const uint32_t shift = bit % 32;
    uint32_t delta = words[word] >> shift;
    if (shift + width > 32) {
      delta |= words[word + 1] << (32 - shift);
    }
    const uint32_t value = minimum + (delta & ((1u << width) - 1));
    if (value > UINT16_MAX) {
      return false;
    }
    result = static_cast<uint16_t>(value);
    return true;
  }
};
