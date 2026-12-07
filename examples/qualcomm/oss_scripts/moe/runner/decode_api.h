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
#include <cstdint>
#include <memory>

namespace moe {
class ModelAdapter;
namespace decode {
int open(const char* root, int cache_mib, std::shared_ptr<const ModelAdapter> adapter);
}
} // namespace moe
#include "state_manager.h"
#include "session_state.h"

// The prefill owner must outlive this API: its shared contexts and expert
// buffers are borrowed by decode for the entire conversation.
extern "C" {
__attribute__((visibility("default"))) size_t qwen35_decode_session_state_size(size_t caller_size);
__attribute__((visibility("default"))) int
qwen35_decode_step(int64_t token, float* logits, size_t count);
__attribute__((visibility("default"))) int qwen35_decode_set_inputs(
    const float* features,
    size_t feature_count,
    const float* cos,
    const float* sin,
    size_t table_count);
__attribute__((visibility("default"))) int qwen35_decode_reset();
__attribute__((visibility("default"))) int qwen35_decode_position();
__attribute__((visibility("default"))) int qwen35_decode_export_state(
    Qwen35SessionState* state);
__attribute__((visibility("default"))) int qwen35_decode_import_state(
    const Qwen35SessionState* state);
__attribute__((visibility("default"))) void qwen35_decode_close();
__attribute__((visibility("default"))) const char* qwen35_decode_error();
}
