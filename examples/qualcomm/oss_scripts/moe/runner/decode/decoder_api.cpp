/*
 * This file is part of LuxiInfer.
 * Copyright (c) 2026 深圳陆兮科技有限公司 (LuxiTech Co., Ltd.)
 * SPDX-License-Identifier: LicenseRef-LuxiTech-NC
 *
 * See LICENSES/LicenseRef-LuxiTech-NC.txt for the full terms.
 * Commercial use requires a separate written license: https://www.luxitech.cn/
 */

#include "../decode_api.h"
#include "../model_method.h"
#include "decoder_state.h"

#include <executorch/extension/module/module.h>
#include <executorch/extension/tensor/tensor_ptr.h>
#include <executorch/runtime/platform/runtime.h>

namespace moe::decode {

using namespace executorch::runtime;

namespace {
std::unique_ptr<executorch::extension::Module> module;
std::string last_error;
bool failed = false;
bool prefill_interrupted = false;
bool cache_abi_checked = false;
std::array<uint64_t, 6> lifetime{};

std::array<uint64_t, 6> resources() {
  const auto& rt = session->runtime;
  return {
      rt.context_creates,
      rt.context_frees,
      rt.memory_registers,
      rt.memory_deregisters,
      rt.buffer_allocations,
      rt.buffer_frees};
}
} // namespace

extern "C" size_t qwen35_decode_session_state_size(size_t caller_size) {
  cache_abi_checked = caller_size == sizeof(Qwen35SessionState);
  return sizeof(Qwen35SessionState);
}

extern "C" const char* qwen35_decode_error() {
  return last_error.c_str();
}

extern "C" void qwen35_decode_close() {
  session.reset();
  if (module)
    clear_decode_stage_data();
  module.reset();
  failed = false;
  prefill_interrupted = false;
}

int open(
    const char* root,
    int cache_mib,
    std::shared_ptr<const ModelAdapter> adapter) try {
  if (!cache_abi_checked)
    throw std::runtime_error("Decode cache ABI was not negotiated; install the matching runner and decode library");
  if (session || module) {
    last_error = "decode session is already open";
    return 1;
  }
  if (!root || !*root || cache_mib < 0 || cache_mib > 4096)
    throw std::runtime_error("invalid decode session settings");
  runtime_init();
  model_root = root;
  module = std::make_unique<executorch::extension::Module>(
      model_root + "/decode.pte",
      executorch::extension::Module::LoadMode::Mmap);
  if (!adapter)
    adapter = session_model_adapter();
  const auto status =
      ModelMethodLoader::load(*module, "decode_forward", *adapter);
  if (status != Error::Ok)
    throw std::runtime_error("decode PTE load " + std::to_string(int(status)));
  session = std::make_unique<DecodeSession>(
      model_root, cache_mib, std::move(adapter));
  for (const auto& attention : session->attention)
    if (!attention->linear &&
        (attention->mapped[0].active ? attention->history : attention->history + 1) != session->context_capacity)
      throw std::runtime_error("decode capacity differs from compiled graph");
  // Chat reset starts an empty conversation; it never restores this prefix.
  for (auto& attention : session->attention)
    for (auto& snapshot : attention->initial)
      std::vector<uint16_t>().swap(snapshot);
  lifetime = resources();
  int fused_routers = 0;
  for (const auto& attention : session->attention)
    fused_routers += attention->fused_router;
  printf("CHAT_DECODE_READY layers=40 fused_router_layers=%d\n", fused_routers);
  last_error.clear();
  failed = false;
  return 0;
} catch (const std::exception& error) {
  last_error = error.what();
  qwen35_decode_close();
  return 1;
}

extern "C" int qwen35_decode_position() {
  return session ? session->position : -1;
}

extern "C" int qwen35_decode_export_state(Qwen35SessionState* state) try {
  if (!session || failed || prefill_interrupted || session->in_step || !state)
    throw std::runtime_error("decode state is not available for prefill");
  if (session->core.use_mailbox &&
      !session->core.service_done.load(std::memory_order_acquire))
    throw std::runtime_error(
        "native execution must finish before state export");
  session->core.end_output_read();
  state->position = session->position;
  state->capacity = session->context_capacity;
  state->append_only = std::any_of(
      session->attention.begin(),
      session->attention.end(),
      [](const auto& attention) {
        return !attention->linear && attention->append_kv;
      });
  session->cache->export_state(*state);
  for (int layer = 0; layer < 40; ++layer) {
    for (int c = 0; c < 2; ++c) {
      state->layer[layer].cache[c] = session->attention[layer]->cache_view(c);
      state->layer[layer].packed_fd[c] = session->attention[layer]->mapped[c].packed_fd();
    }
  }
  return 0;
} catch (const std::exception& error) {
  last_error = error.what();
  return 1;
}

extern "C" int qwen35_decode_import_state(const Qwen35SessionState* state) try {
  if (!session || failed || session->in_step || !state ||
      state->capacity != session->context_capacity ||
      (!state->aborted &&
       (state->position < 1 || state->position >= state->capacity)))
    throw std::runtime_error("invalid prefill state handoff");
  session->cache->import_state(*state);
  if (state->aborted) {
    prefill_interrupted = true;
    return 0;
  }
  for (int layer = 0; layer < 40; ++layer) {
    session->attention[layer]->last_position = state->position - 1;
    for (int c = 0; c < 2; ++c)
      if (session->attention[layer]->mapped[c].active)
        session->attention[layer]->mapped[c].invalidate();
  }
  session->position = state->position;
  session->prefix_tokens = state->position;
  session->next_layer = 0;
  session->calls = {};
  session->image_cursor = session->image_features.size();
  if (resources() != lifetime)
    throw std::runtime_error("prefill changed decode model resources");
  return 0;
} catch (const std::exception& error) {
  failed = true;
  last_error = error.what();
  return 1;
}

extern "C" int qwen35_decode_set_inputs(
    const float* features,
    size_t feature_count,
    const float* cos,
    const float* sin,
    size_t table_count) try {
  if (!session || failed || session->in_step || !cos || !sin ||
      table_count != session->cos.size() / sizeof(float) ||
      session->cos.size() != session->sin.size() || feature_count % 2048 ||
      (feature_count && !features) ||
      session->image_cursor != session->image_features.size())
    throw std::runtime_error(
        "Invalid multimodal inputs or unfinished image span");
  for (size_t i = 0; i < table_count; ++i)
    if (!std::isfinite(cos[i]) || !std::isfinite(sin[i]))
      throw std::runtime_error("Nonfinite RoPE table");
  for (size_t i = 0; i < feature_count; ++i)
    if (!std::isfinite(features[i]))
      throw std::runtime_error("Nonfinite image embedding");
  if (feature_count)
    session->image_features.assign(features, features + feature_count);
  else
    session->image_features.clear();
  session->image_cursor = 0;
  memcpy(session->cos.data(), cos, session->cos.size());
  memcpy(session->sin.data(), sin, session->sin.size());
  return 0;
} catch (const std::exception& error) {
  last_error = error.what();
  return 1;
}

extern "C" int
qwen35_decode_step(int64_t token, float* logits, size_t count) try {
  if (!session || !module || failed || prefill_interrupted || !logits ||
      count != 248320)
    throw std::runtime_error("invalid decode step or failed session");
  int64_t position = session->position;
  auto input = executorch::extension::make_tensor_ptr(
      {1, 1}, &token, executorch::aten::ScalarType::Long);
  auto position_input = executorch::extension::make_tensor_ptr(
      {1}, &position, executorch::aten::ScalarType::Long);
  auto result = module->execute(
      "decode_forward", std::vector<EValue>{*input, *position_input});
  if (!result.ok() || result->size() != 2)
    throw std::runtime_error("decode execute/output failure");
  const auto& calls = session->calls;
  if (calls[0] != 1 || calls[1] != 40 ||
      calls[2] != 40 || calls[3] != 40 ||
      calls[4] != 1 || session->position != position + 1)
    throw std::runtime_error("incomplete decode step");
  if (resources() != lifetime)
    throw std::runtime_error("context/buffer lifetime changed during chat");
  const auto* values = result->at(0).toTensor().const_data_ptr<float>();
  for (size_t i = 0; i < count; ++i)
    if (!std::isfinite(values[i]))
      throw std::runtime_error("nonfinite logits");
  std::copy(values, values + count, logits);
  return 0;
} catch (const std::exception& error) {
  failed = true;
  last_error = error.what();
  return 1;
}

extern "C" int qwen35_decode_reset() try {
  if (!session || failed || session->in_step)
    throw std::runtime_error("decode session cannot be reset");
  session->core.end_output_read();
  for (auto& attention : session->attention)
    attention->clear();
  session->prefix_tokens = 0;
  session->position = 0;
  session->next_layer = 0;
  session->calls = {};
  session->image_features.clear();
  session->image_cursor = 0;
  prefill_interrupted = false;
  if (resources() != lifetime)
    throw std::runtime_error("reset changed model resources");
  return 0;
} catch (const std::exception& error) {
  failed = true;
  last_error = error.what();
  return 1;
}

} // namespace moe::decode
