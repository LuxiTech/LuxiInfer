/*
 * This file is part of LuxiInfer.
 * Copyright (c) 2026 深圳陆兮科技有限公司 (LuxiTech Co., Ltd.)
 * SPDX-License-Identifier: LicenseRef-LuxiTech-NC
 *
 * See LICENSES/LicenseRef-LuxiTech-NC.txt for the full terms.
 * Commercial use requires a separate written license: https://www.luxitech.cn/
 */

#pragma once
#include "infer_api.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Export et_moe_backend_query_v1 from the provider library. The returned table
 * lives until dlclose. Calls are serialized per session. A NULL return string
 * means success; errors are borrowed until the next provider call. No exception
 * may cross this ABI. The host owns all argument pointers for the call only.
 * open receives the extracted resource directory in config->base.model_path.
 * generate enforces the model's context capacity, polls stopped during prefill
 * and decode, and emits bytes on its calling thread. It fills result, including
 * whether the session needs reset. On failed open the provider releases any
 * partial state and leaves *session NULL.
 */
typedef struct {
  size_t struct_size;
  uint32_t abi_version;
  const char* backend;
  uint32_t backend_version;
  const char* (*open)(const et_infer_config_v2* config, void** session);
  const char* (*load)(void* session);
  const char* (*generate)(
      void* session,
      const et_infer_request* request,
      et_infer_token_callback emit,
      int (*stopped)(void*),
      void* user,
      et_infer_result* result);
  const char* (*reset)(void* session);
  void (*destroy)(void* session);
} et_moe_backend_v1;

ET_INFER_API const et_moe_backend_v1* et_moe_backend_query_v1(void);
#ifdef __cplusplus
}
#endif
