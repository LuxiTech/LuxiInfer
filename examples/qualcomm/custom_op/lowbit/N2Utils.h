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

// 原地 N2→N4 展开；128 B 对齐，容量至少为 compressed_bytes 的两倍。
void n2_expand_in_place(uint8_t* buffer, int compressed_bytes);
