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

namespace attention {

template <unsigned Dimension>
struct alignas(2048) GroupedScratchU16Storage {
  static_assert(Dimension == 128 || Dimension == 256);
  static constexpr unsigned batches = Dimension == 128 ? 1 : 2;
  uint8_t query[batches * 32 * Dimension * 2];
  uint8_t probability[batches * 32 * 1024 * 2];
  uint16_t product[batches * 32 * 256];
  int32_t accumulator[batches * 32 * Dimension];
  uint8_t kv[131072];
  uint32_t bias[128];
  int32_t query_sum[batches * 32];
  uint32_t probability_sum[batches * 32];
  uint32_t maximum[batches * 32];
  uint32_t normalizer[batches * 32];
  uint32_t rescale[batches * 32];
};
using GroupedScratchU16 = GroupedScratchU16Storage<256>;
using GroupedScratchU16D128 = GroupedScratchU16Storage<128>;
static_assert(sizeof(GroupedScratchU16D128) == 234 * 1024);
static_assert(offsetof(GroupedScratchU16D128, query) % 2048 == 0);
static_assert(offsetof(GroupedScratchU16D128, probability) % 2048 == 0);
static_assert(offsetof(GroupedScratchU16D128, product) % 2048 == 0);
static_assert(offsetof(GroupedScratchU16D128, kv) % 2048 == 0);
static_assert(alignof(GroupedScratchU16) == 2048);
static_assert(sizeof(GroupedScratchU16) == 386 * 1024);
static_assert(sizeof(GroupedScratchU16) % 2048 == 0);
static_assert(offsetof(GroupedScratchU16, query) % 2048 == 0);
static_assert(offsetof(GroupedScratchU16, probability) % 2048 == 0);
static_assert(offsetof(GroupedScratchU16, product) % 2048 == 0);
static_assert(offsetof(GroupedScratchU16, kv) % 2048 == 0);
} // namespace attention
