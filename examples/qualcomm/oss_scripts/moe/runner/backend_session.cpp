/*
 * This file is part of LuxiInfer.
 * Copyright (c) 2026 深圳陆兮科技有限公司 (LuxiTech Co., Ltd.)
 * SPDX-License-Identifier: LicenseRef-LuxiTech-NC
 *
 * See LICENSES/LicenseRef-LuxiTech-NC.txt for the full terms.
 * Commercial use requires a separate written license: https://www.luxitech.cn/
 */

#include "backend_session.h"
#include <dlfcn.h>
#include <filesystem>
#include <stdexcept>

namespace moe {
namespace {
void check(const char* error) {
  if (error)
    throw std::runtime_error(error);
}
} // namespace

bool BackendSession::select(
    moe_chat::Options& o,
    const moe_chat::SessionOverrides& overrides) {
  o.descriptor = read_model_descriptor(o.model_root);
  if (overrides.model_family && *overrides.model_family != o.descriptor.family)
    throw std::invalid_argument(
        "Requested model family differs from the package");
  if (o.backend_library.empty()) {
    if (o.descriptor.backend != "qwen35" || o.descriptor.backend_version != 1)
      throw std::invalid_argument(
          "Provide a backend library for " + o.descriptor.backend);
    return false;
  }
  auto provider = std::shared_ptr<BackendSession>(new BackendSession);
  provider->library_ = dlopen(o.backend_library.c_str(), RTLD_NOW | RTLD_LOCAL);
  if (!provider->library_)
    throw std::runtime_error(dlerror());
  const auto query = reinterpret_cast<decltype(&et_moe_backend_query_v1)>(
      dlsym(provider->library_, "et_moe_backend_query_v1"));
  if (!query)
    throw std::invalid_argument(
        "Missing et_moe_backend_query_v1 in backend library");
  const auto* api = query();
  if (!api || api->struct_size < sizeof(et_moe_backend_v1) ||
      api->abi_version != 1 || !api->backend ||
      api->backend != o.descriptor.backend ||
      api->backend_version !=
          static_cast<uint32_t>(o.descriptor.backend_version) ||
      !api->open || !api->load || !api->generate || !api->reset ||
      !api->destroy)
    throw std::invalid_argument(
        "Incompatible MoE backend library for " + o.descriptor.backend);
  provider->api_ = api;
  if (std::filesystem::is_regular_file(o.model_root))
    o.model_root = unpack_model_package(o.model_root, o.package_cache);
  et_infer_config_v2 config{};
  config.struct_size = sizeof(config);
  config.base = {
      o.model_root.c_str(),
      o.package_cache.c_str(),
      o.library_directory.c_str(),
      o.shared_model.c_str(),
      o.tokenizer_path.c_str(),
      o.model_config.c_str(),
      overrides.system_prompt ? overrides.system_prompt->c_str() : nullptr,
      o.vision_enabled};
  config.context_capacity = overrides.capacity.value_or(0);
  config.cache_experts = overrides.cache_experts.value_or(0);
  config.repetition_penalty = overrides.repetition_penalty.value_or(0);
  config.repeat_last_n = overrides.repeat_last_n.value_or(0);
  check(api->open(&config, &provider->session_));
  if (!provider->session_)
    throw std::runtime_error("Backend returned an empty session");
  o.external_backend = std::move(provider);
  o.backend_defaults = overrides;
  o.interactive = overrides.interactive.value_or(o.interactive);
  o.stream = overrides.stream.value_or(o.stream);
  if (o.log_path.empty())
    o.log_path =
        (std::filesystem::path(
             o.package_cache.empty() ? o.model_root : o.package_cache) /
         "chat.log")
            .string();
  return true;
}

BackendSession::~BackendSession() {
  if (session_)
    api_->destroy(session_);
  if (library_)
    dlclose(library_);
}

moe_chat::GenerationResult BackendSession::start(
    const moe_chat::Request* first,
    moe_chat::Client& client) {
  check(api_->load(session_));
  return first ? invoke(*first, client) : moe_chat::GenerationResult{};
}

moe_chat::GenerationResult BackendSession::invoke(
    const moe_chat::Request& request,
    moe_chat::Client& client) {
  if (request.kind == moe_chat::Request::Kind::Reset) {
    check(api_->reset(session_));
    needs_reset_ = false;
    return {};
  }
  if (needs_reset_)
    throw std::logic_error("Reset the backend before generating again");
  const int thinking = request.thinking.value_or(false),
            ignore_eos = request.ignore_eos.value_or(false);
  const et_infer_request input{
      request.prompt.c_str(),
      request.image_path.empty() ? nullptr : request.image_path.c_str(),
      request.max_new_tokens ? &*request.max_new_tokens : nullptr,
      request.temperature ? &*request.temperature : nullptr,
      request.thinking ? &thinking : nullptr,
      request.ignore_eos ? &ignore_eos : nullptr};
  et_infer_result output{};
  needs_reset_ = true;
  struct Sink {
    moe_chat::Client& client;
    std::exception_ptr error;
  } sink{client, {}};
  const char* error = api_->generate(
      session_,
      &input,
      [](const char* bytes, size_t size, void* user) {
        auto& sink = *static_cast<Sink*>(user);
        try {
          if (!sink.error && size)
            sink.client.token(std::string(bytes, size));
        } catch (...) {
          sink.error = std::current_exception();
        }
      },
      [](void* user) -> int {
        const auto& sink = *static_cast<Sink*>(user);
        return sink.error || sink.client.stopped();
      },
      &sink,
      &output);
  if (sink.error)
    std::rethrow_exception(sink.error);
  check(error);
  if (output.prompt_tokens < 0 || output.generated_tokens < 0 ||
      output.kv_tokens < 0 || output.pending_tokens < 0 ||
      output.context_capacity < output.kv_tokens ||
      output.pending_tokens > output.context_capacity - output.kv_tokens)
    throw std::runtime_error("Invalid backend generation counts");
  moe_chat::GenerationResult result;
  switch (output.reason) {
    case ET_INFER_EOS:
      result.reason = moe_chat::StopReason::Eos;
      break;
    case ET_INFER_STOPPED:
      result.reason = moe_chat::StopReason::Stopped;
      break;
    case ET_INFER_TOKEN_LIMIT:
      result.reason = moe_chat::StopReason::TokenLimit;
      break;
    case ET_INFER_CONTEXT_LIMIT:
      result.reason = moe_chat::StopReason::ContextLimit;
      break;
    default:
      throw std::runtime_error("Invalid backend stop reason");
  }
  result.stats.num_prompt_tokens = output.prompt_tokens;
  result.stats.num_generated_tokens = output.generated_tokens;
  result.kv_tokens = output.kv_tokens;
  result.pending_tokens = output.pending_tokens;
  result.capacity = output.context_capacity;
  result.thinking = thinking;
  result.ignore_eos = ignore_eos;
  result.requires_reset = needs_reset_ = output.requires_reset != 0;
  return result;
}
} // namespace moe
