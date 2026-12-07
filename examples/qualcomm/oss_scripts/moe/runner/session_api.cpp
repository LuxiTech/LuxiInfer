/*
 * This file is part of LuxiInfer.
 * Copyright (c) 2026 深圳陆兮科技有限公司 (LuxiTech Co., Ltd.)
 * SPDX-License-Identifier: LicenseRef-LuxiTech-NC
 *
 * See LICENSES/LicenseRef-LuxiTech-NC.txt for the full terms.
 * Commercial use requires a separate written license: https://www.luxitech.cn/
 */

#include <cmath>
#include "infer_api.h"
#include "runner.h"

namespace {
std::mutex registry_mutex;
std::shared_ptr<moe::Runner> active;
uint64_t id = 0;
thread_local std::string last_error;

template <class Action>
int call(Action action) noexcept {
  try {
    action();
    last_error.clear();
    return 0;
  } catch (const std::invalid_argument& e) {
    last_error = e.what();
    return 2;
  } catch (const std::exception& e) {
    last_error = e.what();
  } catch (...) {
    last_error = "Unknown MoE session error";
  }
  return 1;
}
} // namespace

namespace moe {
uint64_t open_session(
    moe_chat::Options options,
    const moe_chat::SessionOverrides& overrides) {
  auto session = Runner::open(std::move(options), overrides);
  std::lock_guard<std::mutex> lock(registry_mutex);
  active = std::move(session);
  return ++id;
}

std::shared_ptr<Runner> find_session(uint64_t handle) {
  std::lock_guard<std::mutex> lock(registry_mutex);
  if (!active || handle != id)
    throw std::runtime_error("MoE session is closed");
  return active;
}

void close_session(uint64_t handle) {
  std::shared_ptr<Runner> session;
  {
    std::lock_guard<std::mutex> lock(registry_mutex);
    if (!active || handle != id)
      return;
    session = std::move(active);
  }
  session->shutdown();
}
} // namespace moe

extern "C" int et_infer_open(
    const et_infer_config* config,
    et_infer_session* out) {
  et_infer_config_v2 options{};
  options.struct_size = sizeof(options);
  if (config)
    options.base = *config;
  return et_infer_open_v2(&options, out);
}

extern "C" int et_infer_open_v2(
    const et_infer_config_v2* extended,
    et_infer_session* out) {
  return call([&] {
    if (!out)
      throw std::invalid_argument("Missing output handle");
    *out = 0;
    if (!extended || extended->struct_size < sizeof(et_infer_config_v2))
      throw std::invalid_argument("Invalid MoE session configuration size");
    if (extended->context_capacity < 0 || extended->cache_experts < 0)
      throw std::invalid_argument(
          "Negative context capacity or expert cache size");
    const auto* config = &extended->base;
    if (!config->model_path || !config->workspace_directory ||
        !config->library_directory)
      throw std::invalid_argument(
          "Model, workspace and library paths are required");
    moe_chat::Options options;
    options.model_root = config->model_path;
    options.package_cache = config->workspace_directory;
    options.library_directory = config->library_directory;
    options.vision_enabled = config->enable_vision;
    if (config->shared_directory)
      options.shared_model = config->shared_directory;
    if (config->tokenizer_path)
      options.tokenizer_path = config->tokenizer_path;
    if (config->model_config)
      options.model_config = config->model_config;
    moe_chat::SessionOverrides overrides;
    if (extended->backend_library)
      options.backend_library = extended->backend_library;
    if (extended->context_capacity)
      overrides.capacity = extended->context_capacity;
    if (extended->cache_experts)
      overrides.cache_experts = extended->cache_experts;
    if (extended->repetition_penalty)
      overrides.repetition_penalty = extended->repetition_penalty;
    if (extended->repeat_last_n)
      overrides.repeat_last_n = extended->repeat_last_n;
    if ((overrides.repetition_penalty &&
         (!std::isfinite(*overrides.repetition_penalty) ||
          *overrides.repetition_penalty < 1)) ||
        (overrides.repeat_last_n && *overrides.repeat_last_n < 1))
      throw std::invalid_argument("Invalid repetition penalty or window");
    if (config->system_prompt)
      overrides.system_prompt = config->system_prompt;
    *out = moe::open_session(std::move(options), overrides);
  });
}

extern "C" int et_infer_load(et_infer_session id) {
  return call([&] { moe::find_session(id)->ensure_loaded(); });
}

extern "C" int et_infer_generate(
    et_infer_session id,
    const et_infer_request* input,
    et_infer_token_callback callback,
    void* user,
    et_infer_result* out) {
  return et_infer_generate_with_report(id, input, callback, nullptr, user, out);
}

extern "C" int et_infer_generate_with_report(
    et_infer_session id,
    const et_infer_request* input,
    et_infer_token_callback callback,
    et_infer_token_callback report,
    void* user,
    et_infer_result* out) {
  return call([&] {
    if (!input || !input->prompt || !out)
      throw std::invalid_argument("A request, prompt and result are required");
    moe_chat::Request request;
    request.prompt = input->prompt;
    if (input->image_path)
      request.image_path = input->image_path;
    if (input->max_new_tokens)
      request.max_new_tokens = *input->max_new_tokens;
    if (input->temperature)
      request.temperature = *input->temperature;
    if (input->enable_thinking)
      request.thinking = *input->enable_thinking;
    if (input->ignore_eos)
      request.ignore_eos = *input->ignore_eos;
    const auto result = moe::find_session(id)->invoke(
        std::move(request), [&](const std::string& piece) {
          if (callback)
            callback(piece.data(), piece.size(), user);
        });
    et_infer_stop_reason reason;
    switch (result.reason) {
      case moe_chat::StopReason::Eos:
        reason = ET_INFER_EOS;
        break;
      case moe_chat::StopReason::TokenLimit:
        reason = ET_INFER_TOKEN_LIMIT;
        break;
      case moe_chat::StopReason::ContextLimit:
        reason = ET_INFER_CONTEXT_LIMIT;
        break;
      case moe_chat::StopReason::Stopped:
        reason = ET_INFER_STOPPED;
        break;
      default:
        throw std::logic_error("Unexpected generation result");
    }
    *out = {
        reason,
        result.requires_reset,
        result.stats.num_prompt_tokens,
        result.stats.num_generated_tokens,
        result.kv_tokens,
        result.pending_tokens,
        result.capacity};
    if (report) {
      const auto json = result.json();
      report(json.data(), json.size(), user);
    }
  });
}
extern "C" int et_infer_stop(et_infer_session id) {
  return call([&] { moe::find_session(id)->stop(); });
}
extern "C" int et_infer_reset(et_infer_session id) {
  return call([&] { moe::find_session(id)->reset(); });
}
extern "C" int et_infer_close(et_infer_session id) {
  return call([&] { moe::close_session(id); });
}
extern "C" const char* et_infer_last_error(void) {
  return last_error.c_str();
}
