/*
 * This file is part of LuxiInfer.
 * Copyright (c) 2026 深圳陆兮科技有限公司 (LuxiTech Co., Ltd.)
 * SPDX-License-Identifier: LicenseRef-LuxiTech-NC
 *
 * See LICENSES/LicenseRef-LuxiTech-NC.txt for the full terms.
 * Commercial use requires a separate written license: https://www.luxitech.cn/
 */

#pragma once

#include "../../../../htp_arch.h"

#ifndef DELTANET_U16_FULL_PRECISION_REDUCTION
#define DELTANET_U16_FULL_PRECISION_REDUCTION 0
#endif
#ifndef DELTANET_U16_SPLIT_REDUCTION
#define DELTANET_U16_SPLIT_REDUCTION 1
#endif
#ifndef DELTANET_U16_KARATSUBA_REDUCTION
#define DELTANET_U16_KARATSUBA_REDUCTION 1
#endif
#ifndef DELTANET_U16_RADIX256_REDUCTION
#define DELTANET_U16_RADIX256_REDUCTION 0
#endif
#ifndef DELTANET_U16_INTEGER_STATE_UPDATE
#define DELTANET_U16_INTEGER_STATE_UPDATE 1
#endif
