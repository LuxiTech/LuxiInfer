/*
 * This file is part of LuxiInfer.
 * Copyright (c) 2026 深圳陆兮科技有限公司 (LuxiTech Co., Ltd.)
 * SPDX-License-Identifier: LicenseRef-LuxiTech-NC
 *
 * See LICENSES/LicenseRef-LuxiTech-NC.txt for the full terms.
 * Commercial use requires a separate written license: https://www.luxitech.cn/
 */

#pragma once
#include <cstddef>

namespace moe::decode {

// temperature=0 的 greedy 采样，拒绝非有限 logits，保留首个最大值。
size_t checked_argmax(const float* values, size_t count);

} // namespace moe::decode
