/*
 * This file is part of LuxiInfer.
 * Copyright (c) 2026 深圳陆兮科技有限公司 (LuxiTech Co., Ltd.)
 * SPDX-License-Identifier: LicenseRef-LuxiTech-NC
 *
 * See LICENSES/LicenseRef-LuxiTech-NC.txt for the full terms.
 * Commercial use requires a separate written license: https://www.luxitech.cn/
 */

#pragma once

#include <string>
#include <vector>

namespace example {

// Pixels use the same bicubic resize and patch order as the Qwen processor.
std::vector<float> qwen_image_patches(
    const std::string& path,
    int height,
    int width,
    int patch = 16,
    int merge = 2,
    int temporal = 2);

} // namespace example
