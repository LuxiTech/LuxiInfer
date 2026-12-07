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
#include <limits>
#include "AttentionConfig.h"
#include "PackedKv8.h"

namespace attention {

struct Inputs {
  const uint16_t* query;
  const void *key, *new_key, *value, *new_value;
  const float* grids;
  Quantization query_quant, new_key_quant, new_value_quant, output_quant;
};

inline unsigned cache_code(const void* data, size_t index, unsigned bytes) {
  return bytes == 1 ? static_cast<const uint8_t*>(data)[index]
                    : static_cast<const uint16_t*>(data)[index];
}

// Portable FP32 fallback. Work is one output vector and a bounded score tile;
// neither allocation nor iteration depends on unused cache capacity.
template <bool packed_history = false>
inline void reference_row(
    const Configuration& c,
    const Inputs& in,
    unsigned batch,
    unsigned head,
    unsigned row,
    float* work,
    uint16_t* output,
    const PackedKv8* packed = nullptr) {
  const auto& g = c.geometry;
  const size_t query_index =
      ((size_t(batch) * g.heads + head) * g.queries + row) * g.dimension;
  if (row >= c.valid) {
    std::fill(
        output + query_index,
        output + query_index + g.dimension,
        in.output_quant.zero);
    return;
  }
  const unsigned kv_head = head / (g.heads / g.kv_heads);
  const size_t kv = size_t(batch) * g.kv_heads + kv_head;
  const auto* meta = in.grids;
  const Quantization kq{meta[9], int(meta[10])}, vq{meta[11], int(meta[12])};
  const Quantization dot_quant{meta[0], int(meta[1])};
  const Quantization scaled_quant{meta[3], int(meta[4])};
  const Quantization logit_quant{meta[5], int(meta[6])};
  float* scores = work + g.dimension;
  std::fill(work, work + g.dimension, 0.0f);
  float maximum = -std::numeric_limits<float>::infinity(), normalizer = 0;
  const unsigned keys = c.history + row + 1;
  for (unsigned start = 0; start < keys; start += 256) {
    const unsigned width = std::min(256u, keys - start);
    float next_maximum = maximum;
    for (unsigned col = 0; col < width; ++col) {
      const unsigned logical = start + col;
      float dot = 0;
      for (unsigned d = 0; d < g.dimension; ++d) {
        float k;
        if (logical >= c.history) {
          k = in.new_key_quant.dequantize(cache_code(
                  in.new_key,
                  (kv * g.dimension + d) * g.queries + logical - c.history,
                  c.element_bytes));
        } else if constexpr (packed_history) {
          k = kq.dequantize(packed->key_byte(kv, logical, d) ^ 128);
        } else {
          k = kq.dequantize(cache_code(
              in.key,
              (kv * g.dimension + d) * c.capacity + c.first + logical,
              c.element_bytes));
        }
        dot += in.query_quant.dequantize(in.query[query_index + d]) * k;
      }
      dot = dot_quant.dequantize(dot_quant.quantize(dot));
      dot = scaled_quant.dequantize(scaled_quant.quantize(dot * meta[2]));
      if (c.sanitized_logits) {
        const Quantization sanitized{meta[13], int(meta[14])};
        dot = sanitized.dequantize(sanitized.quantize(dot));
      }
      scores[col] = logit_quant.dequantize(logit_quant.quantize(dot));
      next_maximum = std::max(next_maximum, scores[col]);
    }
    const float alpha = std::exp(maximum - next_maximum);
    normalizer *= alpha;
    for (unsigned d = 0; d < g.dimension; ++d) {
      work[d] *= alpha;
    }
    for (unsigned col = 0; col < width; ++col) {
      const unsigned logical = start + col;
      const float probability = std::exp(scores[col] - next_maximum);
      normalizer += probability;
      for (unsigned d = 0; d < g.dimension; ++d) {
        float v;
        if (logical >= c.history) {
          v = in.new_value_quant.dequantize(cache_code(
                  in.new_value,
                  (kv * g.queries + logical - c.history) * g.dimension + d,
                  c.element_bytes));
        } else if constexpr (packed_history) {
          v = vq.dequantize(packed->value_byte(kv, logical, d) ^ 128);
        } else {
          v = vq.dequantize(cache_code(
              in.value,
              (kv * c.capacity + c.first + logical) * g.dimension + d,
              c.element_bytes));
        }
        work[d] += probability * v;
      }
    }
    maximum = next_maximum;
  }
  for (unsigned d = 0; d < g.dimension; ++d) {
    output[query_index + d] = in.output_quant.quantize(work[d] / normalizer);
  }
}

} // namespace attention
