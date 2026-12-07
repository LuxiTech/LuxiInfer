/*
 * This file is part of LuxiInfer.
 * Copyright (c) 2026 深圳陆兮科技有限公司 (LuxiTech Co., Ltd.)
 * SPDX-License-Identifier: LicenseRef-LuxiTech-NC
 *
 * See LICENSES/LicenseRef-LuxiTech-NC.txt for the full terms.
 * Commercial use requires a separate written license: https://www.luxitech.cn/
 */

#pragma once
#include "../qnn/qnn_front.h"

namespace moe::decode {

std::vector<uint16_t> grid_map(
    const Qnn_Tensor_t& from,
    const Qnn_Tensor_t& to);

} // namespace moe::decode
