/*
 * This file is part of LuxiInfer.
 * Copyright (c) 2026 深圳陆兮科技有限公司 (LuxiTech Co., Ltd.)
 * SPDX-License-Identifier: LicenseRef-LuxiTech-NC
 *
 * See LICENSES/LicenseRef-LuxiTech-NC.txt for the full terms.
 * Commercial use requires a separate written license: https://www.luxitech.cn/
 */

#include "cache_utils.h"
#include "../qnn/qnn_cache.h"
#include <cmath>

std::vector<uint16_t> remap(
    const Qnn_Tensor_t& source,
    const Qnn_Tensor_t& destination) {
  // 构造整张 UINT16→UINT16 LUT，转换输出网格到下一批 state 输入网格。
  auto a = qnn_cache_view(source, nullptr),
       b = qnn_cache_view(destination, nullptr);
  if (a.scale == b.scale && a.offset == b.offset)
    return {};
  std::vector<uint16_t> result(65536);
  for (int i = 0; i < 65536; i++)
    result[i] = std::clamp(
        long(lround((i + a.offset) * double(a.scale) / b.scale - b.offset)),
        0L,
        65535L);
  return result;
}
