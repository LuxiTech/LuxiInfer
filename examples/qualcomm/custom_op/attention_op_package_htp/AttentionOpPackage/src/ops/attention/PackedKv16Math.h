/*
 * This file is part of LuxiInfer.
 * Copyright (c) 2026 深圳陆兮科技有限公司 (LuxiTech Co., Ltd.)
 * SPDX-License-Identifier: LicenseRef-LuxiTech-NC
 *
 * See LICENSES/LicenseRef-LuxiTech-NC.txt for the full terms.
 * Commercial use requires a separate written license: https://www.luxitech.cn/
 */

#pragma once

#include <cstdint>
#include <cstring>

#include "HvxUtils.h"

namespace attention_kv16 {

inline uint16_t half_bits(float value) {
  uint32_t raw;
  std::memcpy(&raw, &value, sizeof(raw));
  const uint32_t sign = (raw >> 16) & 0x8000;
  const uint32_t mag = raw & 0x7fffffff;
  if (mag >= 0x38800000 && mag < 0x47800000) {
    const uint32_t rounded = mag + 0xfff + ((mag >> 13) & 1);
    return sign | ((rounded - 0x38000000) >> 13);
  }
  const uint32_t exponent = mag >> 23;
  if (exponent > 142) {
    const uint32_t payload = mag & 0x7fffff;
    return sign | 0x7c00 |
        (exponent == 255 && payload ? 0x200 | (payload >> 13) : 0);
  }
  if (exponent < 102)
    return sign;
  const uint32_t mantissa = (mag & 0x7fffff) | 0x800000;
  const uint32_t shift = 126 - exponent;
  const uint32_t rounding = (1u << (shift - 1)) - 1 + ((mantissa >> shift) & 1);
  return sign | ((mantissa + rounding) >> shift);
}

#if defined(__hexagon__)
#define ET_V79_SCALAR_PACK __attribute__((target("no-hvx"), noinline))
#else
#define ET_V79_SCALAR_PACK
#endif

ET_V79_SCALAR_PACK inline void projection_pair(
    uint16_t* dst,
    const uint16_t* first,
    const uint16_t* second,
    int zero,
    float scale) {
  for (unsigned i = 0; i < 32; ++i) {
    dst[2 * i] = first ? half_bits((int(first[i]) - zero) * scale) : 0;
    dst[2 * i + 1] = second ? half_bits((int(second[i]) - zero) * scale) : 0;
  }
}

ET_V79_SCALAR_PACK inline void
projection_block(uint16_t* dst, const uint16_t* src, int zero, float scale) {
  for (unsigned i = 0; i < 64; ++i)
    dst[i] = half_bits((int(src[i]) - zero) * scale);
}
#undef ET_V79_SCALAR_PACK

inline void pack_queries(
    uint8_t* packed,
    const uint16_t* src,
    unsigned rows,
    unsigned dimension,
    int zero,
    float scale) {
  auto* dst = reinterpret_cast<uint16_t*>(packed);
  for (unsigned c = 0; c < dimension; c += 32)
    for (unsigned r = 0; r < 32; r += 2)
      projection_pair(
          dst + (c / 32) * 1024 + (r / 2) * 64,
          r < rows ? src + r * dimension + c : nullptr,
          r + 1 < rows ? src + (r + 1) * dimension + c : nullptr,
          zero,
          scale);
}

// Both inputs are FP32 exp(score - max) in [0, 1]. Round directly into
// consecutive HMX lanes. The FP16 subnormal lattice has spacing 2^-24.
inline HVX_Vector probability_half(HVX_Vector lo, HVX_Vector hi) {
  const auto encode = [](HVX_Vector x) -> HVX_Vector {
    const auto tie = Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(x, 13), Q6_V_vsplat_R(1));
    const auto rounded =
        Q6_Vw_vadd_VwVw(Q6_Vw_vadd_VwVw(x, Q6_V_vsplat_R(0xfff)), tie);
    const auto normal = Q6_Vuw_vlsr_VuwR(
        Q6_Vw_vsub_VwVw(rounded, Q6_V_vsplat_R(0x38000000)), 13);
    const auto bias = op_utils::hvxSplatF32(0x1.8p23f);
    const auto subnormal = Q6_Vw_vsub_VwVw(
        op_utils::hvxAddF32(
            op_utils::hvxMulF32(x, op_utils::hvxSplatF32(0x1p24f)), bias),
        bias);
    return Q6_V_vmux_QVV(
        Q6_Q_vcmp_gt_VuwVuw(Q6_V_vsplat_R(0x38800000), x), subnormal, normal);
  };
  return Q6_Vuh_vpack_VwVw_sat(encode(hi), encode(lo));
}

// Scaling by 2^-4 transfers a quantized QK score to the next grid
// without changing its integer code. These bounds keep all intermediate
// nonzero values normal and the round-trip error below half a code.
inline bool same_scaled_score_codes(const float* grid, unsigned count) {
  return count == 13 && grid[2] == 0x1p-4f &&
      grid[0] >= 0x1p-60f && grid[0] <= 0x1p60f &&
      grid[3] == grid[0] * grid[2] && grid[4] == grid[1];
}

struct ScoreGrid {
  int shift = -1;
  int bias = 0;

  static ScoreGrid make(const float* grid, unsigned count) {
    if (count != 13 || grid[3] != grid[5] || grid[4] != grid[6])
      return {};
    const auto exponent = [](float x) {
      uint32_t bits;
      std::memcpy(&bits, &x, sizeof(bits));
      const int e = int(bits >> 23) - 127;
      return !(bits & 0x807fffffu) && e >= -100 && e <= 100 ? e : 1000;
    };
    const int first = exponent(grid[0]), scale = exponent(grid[2]),
              next = exponent(grid[3]);
    if (first == 1000 || scale == 1000 || next == 1000 ||
        first + scale < -100 || first + scale > 100)
      return {};
    const int shift = next - first - scale;
    if (shift < 0 || shift > 7 || !(grid[1] >= 0 && grid[1] <= 65535) ||
        !(grid[4] >= 0 && grid[4] <= 65535) || int(grid[1]) != grid[1] ||
        int(grid[4]) != grid[4])
      return {};
    return {shift, (int(grid[4]) << shift) - int(grid[1]) + (1 << shift) / 2};
  }

  // Keep the first grid's saturation, then round the exact power-of-two
  // ratio in integers. The caller packs the result with U16 saturation.
  HVX_Vector encode(HVX_Vector x, HVX_Vector inverse, HVX_Vector offset) const {
    const auto scaled =
        op_utils::hvxAddF32(op_utils::hvxMulF32(x, inverse), offset);
    const auto clipped = Q6_Vsf_vmin_VsfVsf(
        Q6_Vsf_vmax_VsfVsf(scaled, Q6_V_vzero()),
        op_utils::hvxSplatF32(65535.f));
    return Q6_Vw_vasr_VwR(
        Q6_Vw_vadd_VwVw_sat(Q6_Vw_equals_Vsf(clipped), Q6_V_vsplat_R(bias)),
        shift);
  }
};

} // namespace attention_kv16
