/*
 * This file is part of LuxiInfer.
 * Copyright (c) 2026 深圳陆兮科技有限公司 (LuxiTech Co., Ltd.)
 * SPDX-License-Identifier: LicenseRef-LuxiTech-NC
 *
 * See LICENSES/LicenseRef-LuxiTech-NC.txt for the full terms.
 * Commercial use requires a separate written license: https://www.luxitech.cn/
 */

#pragma once
#include "../qhpi_adapter.h"
#include "vtcm_layout.h"
#include <cstdint>

uint32_t execute_integer_moe(
    QHPI_RuntimeHandle* handle,
    uint32_t output_count,
    QHPI_Tensor** outputs,
    uint32_t input_count,
    const QHPI_Tensor* const* inputs);

#ifdef __hexagon__
#include "HAP_perf.h"

constexpr int kWorkers = moe_prefill_vtcm::kWorkers;

struct Request {
  volatile uint32_t ready;
  uint8_t *a, *w;
  uint32_t* bias;
  uint16_t* raw;
  uint32_t k, groups, worker, nblocks, block_bytes, row_tiles;
};

struct Sync {
  volatile uint32_t workers, arrived, departed, done, go, next, combined, error,
      prepared, executed, assignments;
  const uint8_t *bank, *resident_bank;
  const float* residual;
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
