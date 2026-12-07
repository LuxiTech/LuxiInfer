/*
 * This file is part of LuxiInfer.
 * Copyright (c) 2026 深圳陆兮科技有限公司 (LuxiTech Co., Ltd.)
 * SPDX-License-Identifier: LicenseRef-LuxiTech-NC
 *
 * See LICENSES/LicenseRef-LuxiTech-NC.txt for the full terms.
 * Commercial use requires a separate written license: https://www.luxitech.cn/
 */

#pragma once

#include "context_api.h"
#include "graph_resolver.h"

const QnnSystemContext_GraphInfoV1_t* borrow_shared_graph(
    const SharedGraphBinding& binding,
    Qnn_ContextHandle_t* context,
    Qnn_GraphHandle_t* graph,
    bool* packed_kv16);
void release_shared_graph(Qnn_ContextHandle_t context);
int register_shared_io(
    Qnn_ContextHandle_t context,
    const Qnn_MemDescriptor_t* descriptor,
    Qnn_MemHandle_t* handle);
int unregister_shared_io(Qnn_ContextHandle_t context, Qnn_MemHandle_t handle);
uint64_t shared_context_count();
