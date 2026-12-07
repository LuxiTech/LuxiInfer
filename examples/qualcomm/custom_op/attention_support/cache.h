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
#include <cstddef>
#include <cstdint>

#define ET_ATTENTION_DELAYED_MAPPING_ABI "ExecuTorch.AttentionValid.DelayedMapping.1"
#define ET_ATTENTION_V79_PACKED_KV8_ABI "ExecuTorch.AttentionValid.V79.PackedKV8.1"
#define ET_ATTENTION_V81_PACKED_KV8_ABI "ExecuTorch.AttentionValid.V81.PackedKV8.1"
#define ET_ATTENTION_V81_PACKED_KV8_SHAPES_ABI "ExecuTorch.AttentionValid.V81.PackedKV8.2"
#define ET_ATTENTION_V81_EAGER_D256_KV8_ABI "ExecuTorch.AttentionValid.V81.PackedKV8.EagerD256.1"
#define ET_ATTENTION_V79_PACKED_KV16_ABI "ExecuTorch.AttentionValid.V79.PackedKV16.1"
#define ET_ATTENTION_V81_PACKED_KV16_ABI "ExecuTorch.AttentionValid.V81.PackedKV16.1"

namespace attention_cache {

constexpr uint32_t packed_storage_flag = 1u << 31;
constexpr int32_t delayed_fd_flag = 1 << 30;
constexpr int32_t compact_kv8_fd_flag = 1 << 29;
constexpr int32_t packed_kv16_fd_flag = 1 << 28;
constexpr unsigned max_packed_rows = 16640;

inline bool packed_kv8_shape(
    unsigned kv_heads,
    unsigned dimension,
    unsigned queries) {
  return (queries == 1 || queries == 128) &&
      ((kv_heads == 8 && dimension == 128) ||
       (kv_heads == 2 && dimension == 256));
}

inline bool v79_packed_kv16_capacity(unsigned capacity) {
  return capacity && capacity <= 16384 && capacity % 256 == 0;
}

inline unsigned packed_rows(unsigned capacity) {
  return std::min(max_packed_rows, (capacity + 511u) & ~255u);
}

inline size_t packed_offset(size_t logical_bytes) {
  return (logical_bytes + 4095u) & ~size_t(4095u);
}

inline size_t
packed_bytes(unsigned heads, unsigned dimension, unsigned capacity) {
  return size_t(heads) * dimension * packed_rows(capacity) * 4;
}

inline size_t compact_kv8_value_offset(
    unsigned heads,
    unsigned dimension,
    unsigned rows) {
  return size_t(heads) * rows * (dimension + sizeof(uint16_t));
}

inline size_t compact_kv8_bytes(
    unsigned heads,
    unsigned dimension,
    unsigned capacity) {
  const unsigned rows = packed_rows(capacity);
  return compact_kv8_value_offset(heads, dimension, rows) +
      size_t(heads) * rows * dimension;
}

} // namespace attention_cache
