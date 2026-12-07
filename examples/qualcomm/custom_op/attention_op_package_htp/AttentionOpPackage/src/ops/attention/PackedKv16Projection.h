/*
 * This file is part of LuxiInfer.
 * Copyright (c) 2026 深圳陆兮科技有限公司 (LuxiTech Co., Ltd.)
 * SPDX-License-Identifier: LicenseRef-LuxiTech-NC
 *
 * See LICENSES/LicenseRef-LuxiTech-NC.txt for the full terms.
 * Commercial use requires a separate written license: https://www.luxitech.cn/
 */

#pragma once

#if QCOM_HTP_V79 || QCOM_HTP_V81
#include "PackedKv16Math.h"
#endif

template <bool online>
static void packed_projection_pair(
    uint16_t* tile,
    const uint16_t* first,
    const uint16_t* second,
    QHPI_Quant_Parameters quant) {
#if QCOM_HTP_V79 || QCOM_HTP_V81
  if constexpr (online) {
    attention_kv16::projection_pair(
        tile, first, second, quant.zero_offset, quant.stepsize);
    return;
  }
#endif
  alignas(128) uint16_t codes[64];
  std::memcpy(codes, first, 64);
  std::memcpy(codes + 32, second, 64);
  to_half(tile, codes, 64, quant);
  auto ordered = *reinterpret_cast<const HVX_Vector*>(tile);
  *reinterpret_cast<HVX_Vector*>(tile) =
      Q6_V_lo_W(Q6_W_vshuff_VVR(Q6_V_vror_VR(ordered, 64), ordered, -2));
}

template <bool in_place, bool online = false>
static inline void convert_packed_key(
    uint16_t* dst,
    const uint16_t* stored,
    unsigned head,
    unsigned start,
    unsigned count,
    const Configuration& config,
    const QHPI_Tensor* projection,
    const float* meta) {
  if constexpr (in_place)
    stored = dst;
  constexpr unsigned dim = attention_cache::PackedKv16::dimension;
  const QHPI_Quant_Parameters old{int(meta[10]), meta[9]};
  const auto current = qhpi_tensor_quant_parameters(projection);
  const unsigned stride = config.geometry.queries;
  const auto* next =
      static_cast<const uint16_t*>(qhpi_tensor_raw_data(projection)) +
      head * dim * stride;
  auto* tile = dst;
  const unsigned end = start + count;
  const unsigned full = std::clamp(config.history & ~31u, start, end);
  packed_codes_to_half(tile, stored, (full - start) * dim, old);
  tile += (full - start) * dim;
  for (unsigned token = full; token < end; token += 32) {
    const unsigned past = std::clamp(config.history, token, token + 32) - token;
    const unsigned valid =
        std::clamp(config.history + config.valid, token, token + 32) - token;
    for (unsigned lane = 0; lane < dim; lane += 2, tile += 64) {
      if (!valid) {
        *reinterpret_cast<HVX_Vector*>(tile) = Q6_V_vzero();
        continue;
      }
      if (!past && valid == 32) {
        const unsigned at = token - config.history;
        packed_projection_pair<online>(
            tile,
            next + lane * stride + at,
            next + (lane + 1) * stride + at,
            current);
        continue;
      }
      alignas(128) uint16_t current_codes[64], converted[64];
      for (unsigned i = past; i < 32; ++i) {
        const unsigned at = token + i - config.history;
        current_codes[2 * i] =
            i < valid ? next[lane * stride + at] : current.zero_offset;
        current_codes[2 * i + 1] =
            i < valid ? next[(lane + 1) * stride + at] : current.zero_offset;
      }
      std::fill_n(current_codes, 2 * past, uint16_t(current.zero_offset));
#if QCOM_HTP_V79 || QCOM_HTP_V81
      if constexpr (online)
        attention_kv16::projection_block(
            converted, current_codes, current.zero_offset, current.stepsize);
      else
#endif
        to_half(converted, current_codes, 64, current);
      if (past) {
        packed_codes_to_half(tile, stored + (tile - dst), 64, old);
      }
      std::memcpy(tile + 2 * past, converted + 2 * past, (32 - past) * 4);
    }
  }
}

template <bool in_place, bool online = false>
static inline void convert_packed_value(
    uint16_t* dst,
    const uint16_t* stored,
    unsigned head,
    unsigned start,
    unsigned count,
    unsigned column,
    unsigned columns,
    const Configuration& config,
    const QHPI_Tensor* projection,
    const float* meta) {
  if constexpr (in_place)
    stored = dst;
  constexpr unsigned dim = attention_cache::PackedKv16::dimension;
  const QHPI_Quant_Parameters old{int(meta[12]), meta[11]};
  const auto current = qhpi_tensor_quant_parameters(projection);
  const auto* next =
      static_cast<const uint16_t*>(qhpi_tensor_raw_data(projection)) +
      head * dim * config.geometry.queries;
  const unsigned end = start + count;
  const unsigned full = std::clamp(config.history & ~1u, start, end);
  const unsigned valid = config.history + config.valid;
  for (unsigned col = 0; col < columns; col += 32) {
    auto* tile = dst + col * count;
    packed_codes_to_half(tile, stored + col * count, (full - start) * 32, old);
    tile += (full - start) * 32;
    for (unsigned token = full; token < end; token += 2, tile += 64) {
      if (token >= valid) {
        *reinterpret_cast<HVX_Vector*>(tile) = Q6_V_vzero();
        continue;
      }
      const bool past = token < config.history;
      if (!past && token + 1 < valid) {
        const auto* row = next + (token - config.history) * dim + column + col;
        packed_projection_pair<online>(tile, row, row + dim, current);
        continue;
      }
      alignas(128) uint16_t current_codes[64], converted[64];
      for (unsigned t = 0; t < 2; ++t) {
        const unsigned row = token + t;
        for (unsigned lane = 0; lane < 32; ++lane) {
          current_codes[lane * 2 + t] = row >= config.history && row < valid
              ? next[(row - config.history) * dim + column + col + lane]
              : current.zero_offset;
        }
      }
#if QCOM_HTP_V79 || QCOM_HTP_V81
      if constexpr (online)
        attention_kv16::projection_block(
            converted, current_codes, current.zero_offset, current.stepsize);
      else
#endif
        to_half(converted, current_codes, 64, current);
      if (past) {
        packed_codes_to_half(tile, stored + (tile - dst), 64, old);
        for (unsigned lane = 1; lane < 64; lane += 2) {
          tile[lane] = converted[lane];
        }
      } else {
        std::memcpy(tile, converted, sizeof(converted));
      }
    }
  }
}

// DMA tiles and shared panels have the same lane order. History uses the
// cache grid; the new rows use their projection grid until they are committed.
static inline void packed_kv16_projection_panel(
    uint16_t* dst,
    const uint16_t* stored,
    unsigned head,
    bool value,
    unsigned start,
    const Configuration& config,
    const QHPI_Tensor* new_key,
    const QHPI_Tensor* new_value,
    const float* grids) {
  using Layout = attention_cache::PackedKv16;
  if (value) {
    convert_packed_value<false>(
        dst,
        stored,
        head,
        start,
        Layout::value_rows,
        0,
        Layout::dimension,
        config,
        new_value,
        grids);
  } else {
    convert_packed_key<false>(
        dst, stored, head, start, Layout::value_rows, config, new_key, grids);
  }
}
