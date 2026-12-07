/*
 * This file is part of LuxiInfer.
 * Copyright (c) 2026 深圳陆兮科技有限公司 (LuxiTech Co., Ltd.)
 * SPDX-License-Identifier: LicenseRef-LuxiTech-NC
 *
 * See LICENSES/LicenseRef-LuxiTech-NC.txt for the full terms.
 * Commercial use requires a separate written license: https://www.luxitech.cn/
 */

#pragma once
#include "../../htp_arch.h"
#include "../qhpi_adapter.h"
#include <cstdint>

#ifdef __hexagon__
#include "HAP_perf.h"
#endif

namespace moe::dsp::decode {

uint32_t execute_integer_moe(
    QHPI_RuntimeHandle* handle,
    uint32_t output_count,
    QHPI_Tensor** outputs,
    uint32_t input_count,
    const QHPI_Tensor* const* inputs);

#ifdef __hexagon__
constexpr int kWorkers = QCOM_HTP_V79 ? 4 : 8;
constexpr int kTokens = 1;

struct Request {
  volatile uint32_t ready;
  uint8_t *a, *w;
  uint32_t* bias;
  uint16_t* raw;
  uint32_t k, groups, worker, nblocks, block_bytes;
};

struct Sync {
  volatile uint32_t workers, arrived, departed, done, go, next, combined, error,
      prepared, inputs_ready;
  const uint8_t *bank, *cached_bank;
  const float* residual;
  const uint32_t* ready_words;
  Request requests[8];
};

inline uint32_t read(const volatile uint32_t* p) {
  return __atomic_load_n(p, __ATOMIC_ACQUIRE);
}

inline void write(volatile uint32_t* p, uint32_t v) {
  __atomic_store_n(p, v, __ATOMIC_RELEASE);
}

inline uint32_t increment(volatile uint32_t* p) {
  return __atomic_fetch_add(p, 1, __ATOMIC_ACQ_REL);
}
#endif

} // namespace moe::dsp::decode
