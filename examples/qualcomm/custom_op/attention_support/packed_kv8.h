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
#include <cstring>

#include "cache.h"

namespace attention {

struct PackedKv8 {
  uint8_t* keys;
  uint8_t* values;
  uint16_t* key_sums;
  unsigned rows;
  unsigned dimension;
  bool compact;

  PackedKv8(
      uint8_t* storage,
      unsigned heads,
      unsigned rows,
      unsigned dimension = 256,
      bool compact = false)
      : keys(storage),
        values(
            storage +
            (compact ? attention_cache::compact_kv8_value_offset(
                           heads,
                           dimension,
                           rows)
                     : size_t(heads) * rows * dimension * 2)),
        key_sums(reinterpret_cast<uint16_t*>(
            storage + size_t(heads) * rows * dimension)),
        rows(rows),
        dimension(dimension),
        compact(compact) {}

  uint8_t* key_panel(unsigned head, unsigned first) const {
    return keys + (head * rows + first) * dimension;
  }

  uint8_t* value_column(
      unsigned head,
      unsigned first,
      unsigned column,
      unsigned padded) const {
    const unsigned width =
        compact ? 256u : std::min(256u, padded - first / 256 * 256);
    return values + (head * (rows / 256) + first / 256) * 256 * dimension +
        column / 32 * width * 32 + first % 256 * 32;
  }

  uint8_t& key_byte(unsigned head, unsigned token, unsigned lane) const {
    auto* panel = key_panel(head, token & ~31u);
    return panel
        [(lane / 32) * 1024 + (lane % 32 / 4) * 128 + (token % 32) * 4 +
         lane % 4];
  }

  uint8_t& value_byte(unsigned head, unsigned token, unsigned lane) const {
    const unsigned row = token % 256;
    auto* column = value_column(head, token - row, lane, 0);
    return column
        [(row / 32) * 1024 + (row % 32 / 4) * 128 + (lane % 32) * 4 + row % 4];
  }

  // The caller owns this head. Write only the committed or currently visible
  // rows so that a partial tile can be extended without a row-major copy.
  void append(
      unsigned head,
      unsigned history,
      unsigned count,
      unsigned ar,
      const uint8_t* key,
      const uint8_t* value) const {
    key += head * dimension * ar;
    value += head * ar * dimension;
    for (unsigned i = 0; i < count;) {
      const unsigned token = history + i;
      const unsigned run = std::min(count - i, 32u - token % 32);
      auto* dst = key_panel(head, token & ~31u) + (token % 32) * 4;
      uint16_t sums[32] = {};
      uint8_t tile[128];
      for (unsigned d = 0; d < dimension; d += 4) {
        for (unsigned row = 0; row < run; ++row) {
          for (unsigned lane = 0; lane < 4; ++lane) {
            const uint8_t code = key[(d + lane) * ar + i + row];
            tile[row * 4 + lane] = code ^ 128;
            sums[row] += code;
          }
        }
        std::memcpy(dst + (d / 32) * 1024 + (d % 32 / 4) * 128, tile, run * 4);
      }
      std::copy_n(sums, run, key_sums + head * rows + token);
      i += run;
    }
    for (unsigned i = 0; i < count;) {
      const unsigned token = history + i;
      const unsigned row = token % 256;
      const unsigned run = std::min(count - i, 4u - row % 4);
      for (unsigned column = 0; column < dimension; column += 32) {
        auto* dst = value_column(head, token & ~255u, column, 0) +
            (row / 32) * 1024 + (row % 32 / 4) * 128 + row % 4;
        if (run == 4) {
          uint8_t tile[128];
          for (unsigned d = 0; d < 32; ++d) {
            for (unsigned lane = 0; lane < 4; ++lane) {
              tile[d * 4 + lane] =
                  value[(i + lane) * dimension + column + d] ^ 128;
            }
          }
          std::memcpy(dst, tile, sizeof(tile));
        } else {
          for (unsigned d = 0; d < 32; ++d) {
            for (unsigned lane = 0; lane < run; ++lane) {
              dst[d * 4 + lane] =
                  value[(i + lane) * dimension + column + d] ^ 128;
            }
          }
        }
      }
      i += run;
    }
  }
};

} // namespace attention
