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

enum class CacheDType : uint32_t {
  AffineUint16 = 0,
  PackedAffineUint16 = 2,
};

struct QuantizedCacheView {
  uint16_t* data;
  size_t elements;
  float scale;
  int32_t offset;
  CacheDType dtype = CacheDType::AffineUint16;

  bool same_storage_and_encoding(const QuantizedCacheView& other) const {
    return data && data == other.data && elements == other.elements &&
        dtype == other.dtype && scale == other.scale && offset == other.offset;
  }
};

enum class CacheLayout { State, Key, Value };

void clear_cache(const QuantizedCacheView& cache);
void copy_cache_range(
    const QuantizedCacheView& source,
    const QuantizedCacheView& destination,
    CacheLayout layout,
    size_t source_begin,
    size_t destination_begin,
    size_t count,
    bool clear_unused = false);

// A null handoff omits the snapshot; a null encoding preserves input codes.
void append_prefill_kv(
    const QuantizedCacheView& history,
    const uint16_t* block,
    const uint16_t* encoding,
    uint16_t* handoff,
    CacheLayout layout,
    size_t valid_tokens);
