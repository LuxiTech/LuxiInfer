/*
 * This file is part of LuxiInfer.
 * Copyright (c) 2026 深圳陆兮科技有限公司 (LuxiTech Co., Ltd.)
 * SPDX-License-Identifier: LicenseRef-LuxiTech-NC
 *
 * See LICENSES/LicenseRef-LuxiTech-NC.txt for the full terms.
 * Commercial use requires a separate written license: https://www.luxitech.cn/
 */

#pragma once

#include "HTP/core/qhpi.h"
#include <cstdint>

struct QHPI_RuntimeHandle {
  uint32_t resource, slices, slice;
  void* sync;
};

struct QHPI_Tensor {
  void* data;
};

namespace native_qhpi {
inline void* tensor_raw_data(const QHPI_Tensor* tensor) {
  return tensor->data;
}

inline uint32_t thread_resources(QHPI_RuntimeHandle* handle) {
  return handle->resource;
}

inline uint32_t num_slices(QHPI_RuntimeHandle* handle) {
  return handle->slices;
}

inline uint32_t slice_number(QHPI_RuntimeHandle* handle) {
  return handle->slice;
}

inline void* sync_block(QHPI_RuntimeHandle* handle) {
  return handle->sync;
}
} // namespace native_qhpi
