/*
 * This file is part of LuxiInfer.
 * Copyright (c) 2026 深圳陆兮科技有限公司 (LuxiTech Co., Ltd.)
 * SPDX-License-Identifier: LicenseRef-LuxiTech-NC
 *
 * See LICENSES/LicenseRef-LuxiTech-NC.txt for the full terms.
 * Commercial use requires a separate written license: https://www.luxitech.cn/
 */

#pragma once

#include "qnn_front.h"
#include "../state_manager.h"

namespace moe {

// The resident Prefill session outlives Decode. Only serial stages may borrow
// these buffers. FA may change its history stride in place when grids match;
// incompatible layouts keep their private allocation.
std::shared_ptr<Buffer> prefill_state_buffer(
    int layer,
    int cache,
    bool output,
    const Qnn_Tensor_t& target,
    bool packed_kv16 = false);
QuantizedCacheView prefill_resident_cache(int layer, int cache);
std::shared_ptr<Buffer> prefill_head_buffer(
    bool output, const Qnn_Tensor_t& target);

} // namespace moe
