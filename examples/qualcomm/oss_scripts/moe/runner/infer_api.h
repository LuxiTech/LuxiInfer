/*
 * This file is part of LuxiInfer.
 * Copyright (c) 2026 深圳陆兮科技有限公司 (LuxiTech Co., Ltd.)
 * SPDX-License-Identifier: LicenseRef-LuxiTech-NC
 *
 * See LICENSES/LicenseRef-LuxiTech-NC.txt for the full terms.
 * Commercial use requires a separate written license: https://www.luxitech.cn/
 */

#pragma once

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define ET_INFER_API __attribute__((visibility("default")))
typedef uint64_t et_infer_session;

typedef struct {
  const char* model_path; /* model.pte or deployed model directory */
  const char* workspace_directory;
  const char* library_directory;
  const char* shared_directory; /* directory models only */
  const char* tokenizer_path; /* directory models only */
  const char* model_config; /* optional replacement metadata file */
  const char* system_prompt; /* NULL inherits the model setting */
  int enable_vision;
} et_infer_config;

/* Zero-initialize and set struct_size. Zero sampling and capacity values
 * inherit defaults. backend_library is an optional caller-selected provider .so
 * path. */
typedef struct {
  size_t struct_size;
  et_infer_config base;
  const char* backend_library;
  int context_capacity, cache_experts;
  float repetition_penalty;
  int repeat_last_n;
} et_infer_config_v2;

/* Zero-initialize. NULL options inherit the resolved model settings. Provide
 * a non-NULL prompt with text or an image in a vision-enabled session.
 * An explicit token limit must be positive and fit the session capacity.
 * An explicit temperature must be finite and nonnegative. */
typedef struct {
  const char* prompt;
  const char* image_path;
  const int* max_new_tokens;
  const float* temperature;
  const int* enable_thinking;
  const int* ignore_eos;
} et_infer_request;

typedef enum {
  ET_INFER_EOS,
  ET_INFER_TOKEN_LIMIT,
  ET_INFER_CONTEXT_LIMIT,
  ET_INFER_STOPPED
} et_infer_stop_reason;

typedef struct {
  et_infer_stop_reason reason;
  int requires_reset;
  int64_t prompt_tokens, generated_tokens;
  int kv_tokens, pending_tokens, context_capacity;
} et_infer_result;

/* Token bytes are valid for the callback and can end inside a UTF-8 character.
 * The callback runs on the thread calling generate. load and stop are
 * reentrant. Only one session may be open per process. Zero is an invalid
 * handle. Functions return zero on success, 2 for invalid arguments, or 1 for
 * other failures. et_infer_last_error describes the failure on the calling
 * thread until its next session API call.
 */
typedef void (
    *et_infer_token_callback)(const char* bytes, size_t size, void* user);
ET_INFER_API int et_infer_open(
    const et_infer_config* config,
    et_infer_session* session);
ET_INFER_API int et_infer_open_v2(
    const et_infer_config_v2* config,
    et_infer_session* session);
ET_INFER_API int et_infer_load(et_infer_session session);
ET_INFER_API int et_infer_generate(
    et_infer_session session,
    const et_infer_request* request,
    et_infer_token_callback callback,
    void* user,
    et_infer_result* result);
/* report receives one UTF-8 statistics JSON object after successful generation.
 */
ET_INFER_API int et_infer_generate_with_report(
    et_infer_session session,
    const et_infer_request* request,
    et_infer_token_callback token,
    et_infer_token_callback report,
    void* user,
    et_infer_result* result);
ET_INFER_API int et_infer_stop(et_infer_session session);
ET_INFER_API int et_infer_reset(et_infer_session session);
ET_INFER_API int et_infer_close(et_infer_session session);
ET_INFER_API const char* et_infer_last_error(void);
ET_INFER_API int et_infer_run_chat(int argc, char** argv);

#ifdef __cplusplus
}
#endif
