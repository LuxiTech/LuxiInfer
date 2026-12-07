/*
 * This file is part of LuxiInfer.
 * Copyright (c) 2026 深圳陆兮科技有限公司 (LuxiTech Co., Ltd.)
 * SPDX-License-Identifier: LicenseRef-LuxiTech-NC
 *
 * See LICENSES/LicenseRef-LuxiTech-NC.txt for the full terms.
 * Commercial use requires a separate written license: https://www.luxitech.cn/
 */

#pragma once

#include "../htp_op_package/include/HvxUtils.h"

namespace moe::dsp {

inline HVX_Vector sigmoid_f32(HVX_Vector x) {
  using op_utils::hvxSplatF32;
  const auto zero = Q6_V_vzero();
  const auto one = hvxSplatF32(1.f);
  const auto magnitude = Q6_V_vand_VV(x, Q6_V_vsplat_R(0x7fffffff));
  const auto in_range = Q6_Q_vcmp_gt_VsfVsf(hvxSplatF32(87.f), magnitude);
  const auto a = Q6_V_vmux_QVV(in_range, magnitude, zero);

  // exp(-a) = 2^-k * exp(r), |r| <= ln(2)/2. Split ln(2) to keep
  // the small remainder accurate even when a is close to 87.
  const auto log2e_a =
      Q6_Vqf32_vmpy_VsfVsf(a, hvxSplatF32(1.4426950408889634f));
  const auto k = Q6_Vw_equals_Vsf(
      Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(log2e_a, hvxSplatF32(.5f))));
  const auto k_float = Q6_Vsf_equals_Vw(k);
  const auto coarse = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_Vqf32Vsf(
      Q6_Vqf32_vmpy_VsfVsf(k_float, hvxSplatF32(.693145751953125f)), a));
  const auto r = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(
      Q6_Vqf32_vmpy_VsfVsf(k_float, hvxSplatF32(1.4286068203094172e-6f)),
      coarse));

  // Sixth-degree Taylor polynomial, evaluated in parallel by powers of r.
  const auto r2 = Q6_Vqf32_vmpy_VsfVsf(r, r);
  const auto r4 = Q6_Vqf32_vmpy_Vqf32Vqf32(r2, r2);
  const auto quadratic = Q6_Vqf32_vadd_Vqf32Vsf(
      Q6_Vqf32_vmpy_VsfVsf(r, hvxSplatF32(1.f / 6.f)), hvxSplatF32(.5f));
  const auto quartic = Q6_Vqf32_vadd_Vqf32Vqf32(
      Q6_Vqf32_vadd_Vqf32Vsf(
          Q6_Vqf32_vmpy_VsfVsf(r, hvxSplatF32(1.f / 120.f)),
          hvxSplatF32(1.f / 24.f)),
      Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(r2), hvxSplatF32(1.f / 720.f)));
  const auto exp_r = Q6_Vqf32_vadd_Vqf32Vqf32(
      Q6_Vqf32_vadd_Vqf32Vqf32(
          Q6_Vqf32_vadd_VsfVsf(one, r),
          Q6_Vqf32_vmpy_Vqf32Vqf32(r2, quadratic)),
      Q6_Vqf32_vmpy_Vqf32Vqf32(r4, quartic));
  // exp(-a) is a normal FP32 value throughout the guarded range.
  const auto tail =
      Q6_Vw_vsub_VwVw(Q6_Vsf_equals_Vqf32(exp_r), Q6_Vw_vasl_VwR(k, 23));

  // For t = exp(-a), the seed (98 - 80t + 32t²)/99 has relative
  // error <= 1/99 for 1/(1+t). Two Newton steps square it twice.
  const auto denominator = Q6_Vqf32_vadd_VsfVsf(one, tail);
  const auto slope = Q6_Vqf32_vadd_Vqf32Vsf(
      Q6_Vqf32_vmpy_VsfVsf(tail, hvxSplatF32(32.f / 99.f)),
      hvxSplatF32(-80.f / 99.f));
  auto reciprocal = Q6_Vqf32_vadd_Vqf32Vsf(
      Q6_Vqf32_vmpy_VsfVsf(tail, Q6_Vsf_equals_Vqf32(slope)),
      hvxSplatF32(98.f / 99.f));
  const auto two = Q6_Vqf32_equals_Vsf(hvxSplatF32(2.f));
  for (int i = 0; i < 2; ++i) {
    const auto correction = Q6_Vqf32_vsub_Vqf32Vqf32(
        two, Q6_Vqf32_vmpy_Vqf32Vqf32(denominator, reciprocal));
    reciprocal = Q6_Vqf32_vmpy_Vqf32Vqf32(reciprocal, correction);
  }
  const auto lower = Q6_V_vmux_QVV(
      in_range,
      Q6_Vsf_vmpy_VsfVsf(tail, Q6_Vsf_equals_Vqf32(reciprocal)),
      zero);
  return Q6_V_vmux_QVV(
      Q6_Q_vcmp_gt_VsfVsf(x, zero), Q6_Vsf_vsub_VsfVsf(one, lower), lower);
}

} // namespace moe::dsp
