/*
 * This file is part of LuxiInfer.
 * Copyright (c) 2026 深圳陆兮科技有限公司 (LuxiTech Co., Ltd.)
 * SPDX-License-Identifier: LicenseRef-LuxiTech-NC
 *
 * See LICENSES/LicenseRef-LuxiTech-NC.txt for the full terms.
 * Commercial use requires a separate written license: https://www.luxitech.cn/
 */

#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include "../../../../../attention_support/cache.h"

namespace attention {

constexpr uint32_t exact_append_flag = 1u << 30;
constexpr uint32_t logical_size_mask = exact_append_flag - 1;
constexpr unsigned max_workers = 8;
constexpr unsigned fast_kv_rows = 16640;
constexpr unsigned online_threshold = 8192;
constexpr unsigned short_key_limit = 8;

struct Geometry {
  unsigned batch, heads, queries, dimension, kv_heads;

  bool valid() const {
    return batch && heads && queries && dimension && dimension <= 4096 &&
        kv_heads && heads % kv_heads == 0 &&
        batch <= unsigned(INT32_MAX) / heads &&
        batch * heads <= unsigned(INT32_MAX) / queries &&
        batch * heads * queries <= unsigned(INT32_MAX) / dimension;
  }

  bool fast() const {
    return valid() && batch == 1 && kv_heads <= max_workers &&
        ((dimension == 256 &&
          (heads / kv_heads == 4 || heads / kv_heads == 8)) ||
         (dimension == 128 && heads / kv_heads == 2)) &&
        queries <= 256;
  }

  bool compact_kv8_shape() const {
    return batch == 1 && heads == 16 && kv_heads == 8 && dimension == 128 &&
        (queries == 1 || queries == 128);
  }
};

struct Quantization {
  float scale;
  int zero;

  bool valid() const {
    return std::isfinite(scale) && scale > 0 && zero >= 0 && zero <= 65535;
  }

  float dequantize(uint16_t code) const {
    return (int(code) - zero) * scale;
  }

  uint16_t quantize(float value) const {
    const float code = std::floor(value / scale + zero + 0.5f);
    return code <= 0 ? 0 : code >= 65535 ? 65535 : uint16_t(code);
  }
};

struct Configuration {
  Geometry geometry{};
  unsigned capacity = 0, valid = 0, first = 0, history = 0;
  unsigned element_bytes = 2;
  bool sanitized_logits = false;
  bool compact_kv8 = false;
  bool packed_kv16 = false;

  bool configure(
      const int32_t* key,
      const int32_t* value,
      const int32_t* lengths,
      const float* grids,
      unsigned cache_element_bytes = 2,
      unsigned grid_count = 13,
      unsigned htp_arch = 0) {
    if (grid_count != 13 && grid_count != 15) {
      return false;
    }
    sanitized_logits = grid_count == 15;
    if (cache_element_bytes != 1 && cache_element_bytes != 2) {
      return false;
    }
    element_bytes = cache_element_bytes;
    compact_kv8 = (key[0] & attention_cache::compact_kv8_fd_flag) != 0;
    const bool supports_packed_kv16 = htp_arch == 79 || htp_arch == 81;
    packed_kv16 = supports_packed_kv16 && (key[0] & attention_cache::packed_kv16_fd_flag);
    if (!geometry.valid() || key[0] < 0 || value[0] < 0 ||
        (key[0] == value[0]) != compact_kv8 ||
        ((value[0] & attention_cache::compact_kv8_fd_flag) != 0) !=
            compact_kv8 ||
        (uint32_t(value[1]) & attention_cache::packed_storage_flag) ||
        (uint32_t(key[1]) & ~attention_cache::packed_storage_flag) !=
            uint32_t(value[1]) ||
        key[2] != value[2] || lengths[0] < 1 ||
        unsigned(lengths[0]) > geometry.queries || lengths[1] < 0 ||
        lengths[2] < 0) {
      return false;
    }
    const uint64_t row_bytes = uint64_t(geometry.batch) * geometry.kv_heads *
        geometry.dimension * element_bytes;
    const unsigned bytes = uint32_t(key[1]) & logical_size_mask;
    if (!bytes || row_bytes > bytes || bytes % row_bytes) {
      return false;
    }
    capacity = bytes / row_bytes;
    valid = lengths[0];
    first = lengths[1];
    history = lengths[2];
    if (first > capacity || history > capacity - first) {
      return false;
    }
    const bool packed_shape = (htp_arch == 79 || htp_arch == 81)
        ? geometry.batch == 1 &&
            attention_cache::packed_kv8_shape(
                geometry.kv_heads, geometry.dimension, geometry.queries)
        : geometry.compact_kv8_shape();
    if (compact_kv8 &&
        (!packed_shape || element_bytes != 1 ||
         capacity > 16384 || first || valid > capacity - history ||
         (!(key[0] & attention_cache::delayed_fd_flag) &&
          (htp_arch != 81 || geometry.dimension != 256)) ||
         (uint32_t(key[1]) & attention_cache::packed_storage_flag))) {
      return false;
    }
    if (supports_packed_kv16 &&
        (((value[0] & attention_cache::packed_kv16_fd_flag) != 0) !=
             packed_kv16 ||
         (packed_kv16 &&
          (compact_kv8 || element_bytes != 2 || geometry.batch != 1 ||
           geometry.heads != 16 || geometry.kv_heads != 2 ||
           geometry.dimension != 256 ||
           (geometry.queries != 1 && geometry.queries != 128) ||
           !attention_cache::v79_packed_kv16_capacity(capacity) || first ||
           valid > capacity - history ||
           (key[0] & attention_cache::delayed_fd_flag) ||
           (uint32_t(key[1]) & attention_cache::packed_storage_flag))))) {
      return false;
    }
    for (unsigned i = 0; i < grid_count; ++i) {
      if (!std::isfinite(grids[i])) {
        return false;
      }
    }
    if (grids[2] <= 0) {
      return false;
    }
    for (unsigned i : {0u, 3u, 5u, 7u, 9u, 11u}) {
      if (grids[i] <= 0 || grids[i + 1] < 0 || grids[i + 1] > 65535 ||
          std::floor(grids[i + 1]) != grids[i + 1]) {
        return false;
      }
    }
    if (element_bytes == 1 && (grids[10] > 255 || grids[12] > 255)) {
      return false;
    }
    if (sanitized_logits &&
        (grids[13] <= 0 || grids[14] < 0 || grids[14] > 65535 ||
         std::floor(grids[14]) != grids[14])) {
      return false;
    }
    return true;
  }

  bool short_decode() const {
    return geometry.queries == 1 && geometry.heads == 16 &&
        geometry.kv_heads == 2 && geometry.dimension == 256 &&
        history + valid <= short_key_limit;
  }

  bool fast() const {
    return geometry.fast() &&
        uint64_t(capacity) + geometry.queries <= fast_kv_rows;
  }
};

} // namespace attention
