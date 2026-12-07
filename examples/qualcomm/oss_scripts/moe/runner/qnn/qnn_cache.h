/*
 * This file is part of LuxiInfer.
 * Copyright (c) 2026 深圳陆兮科技有限公司 (LuxiTech Co., Ltd.)
 * SPDX-License-Identifier: LicenseRef-LuxiTech-NC
 *
 * See LICENSES/LicenseRef-LuxiTech-NC.txt for the full terms.
 * Commercial use requires a separate written license: https://www.luxitech.cn/
 */

#pragma once

#include "../state_manager.h"
#include <QnnTypes.h>
#include <stdexcept>

inline QuantizedCacheView qnn_cache_view(const Qnn_Tensor_t& tensor, void* data) {
  if (tensor.version != QNN_TENSOR_VERSION_1 && tensor.version != QNN_TENSOR_VERSION_2)
    throw std::runtime_error("Unsupported QNN cache tensor version");
  const auto dtype = tensor.version == QNN_TENSOR_VERSION_1
      ? tensor.v1.dataType : tensor.v2.dataType;
  const auto quant = tensor.version == QNN_TENSOR_VERSION_1
      ? tensor.v1.quantizeParams : tensor.v2.quantizeParams;
  const auto rank = tensor.version == QNN_TENSOR_VERSION_1
      ? tensor.v1.rank : tensor.v2.rank;
  const auto* dimensions = tensor.version == QNN_TENSOR_VERSION_1
      ? tensor.v1.dimensions : tensor.v2.dimensions;
  size_t elements = 1;
  for (unsigned i = 0; i < rank; ++i)
    elements *= dimensions[i];
  if (dtype != QNN_DATATYPE_UFIXED_POINT_16 ||
      quant.quantizationEncoding != QNN_QUANTIZATION_ENCODING_SCALE_OFFSET)
    throw std::runtime_error("Expected an affine UINT16 cache tensor");
  return {static_cast<uint16_t*>(data), elements,
          quant.scaleOffsetEncoding.scale, quant.scaleOffsetEncoding.offset};
}
