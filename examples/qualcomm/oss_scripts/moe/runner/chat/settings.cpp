/*
 * This file is part of LuxiInfer.
 * Copyright (c) 2026 深圳陆兮科技有限公司 (LuxiTech Co., Ltd.)
 * SPDX-License-Identifier: LicenseRef-LuxiTech-NC
 *
 * See LICENSES/LicenseRef-LuxiTech-NC.txt for the full terms.
 * Commercial use requires a separate written license: https://www.luxitech.cn/
 */

#include "settings.h"
#include "../model_package.h"
#include "options.h"

#include <executorch/backends/qualcomm/runtime/QnnDevice.h>
#include <nlohmann/json.hpp>
#include <algorithm>
#include <filesystem>
#include <fstream>
#include <initializer_list>
#include <set>
#include <stdexcept>
#include <vector>

namespace moe_chat {
namespace {
nlohmann::json read_settings_file(const std::filesystem::path& path) {
  std::ifstream stream(path);
  if (!stream)
    throw std::runtime_error(
        "Cannot open model configuration: " + path.string());
  auto value = nlohmann::json::parse(stream);
  if (!value.is_object())
    throw std::runtime_error(
        "Expected a model configuration object: " + path.string());
  return value;
}

void merge_settings(nlohmann::json& base, const nlohmann::json& overrides) {
  for (const auto& [key, value] : overrides.items()) {
    if (value.is_object() && base.contains(key) && base.at(key).is_object())
      merge_settings(base.at(key), value);
    else
      base[key] = value;
  }
}

nlohmann::json read_model_profile(std::filesystem::path path) {
  std::vector<nlohmann::json> profiles;
  std::set<std::filesystem::path> visited;
  for (;;) {
    path = std::filesystem::canonical(path);
    if (!visited.insert(path).second)
      throw std::runtime_error(
          "Circular model profile inheritance: " + path.string());
    auto profile = read_settings_file(path);
    if (!profile.contains("extends")) {
      for (auto it = profiles.rbegin(); it != profiles.rend(); ++it)
        merge_settings(profile, *it);
      return profile;
    }
    const auto& parent = profile.at("extends");
    if (!parent.is_string() ||
        parent.get_ref<const std::string&>().find_first_not_of(" \t\n\r\f\v") ==
            std::string::npos)
      throw std::runtime_error(
          "Expected a parent profile path in " + path.string());
    path = path.parent_path() / parent.get<std::string>();
    profile.erase("extends");
    profiles.push_back(std::move(profile));
  }
}

nlohmann::json model_snapshot(
    const Options& options,
    const nlohmann::json& plan_settings) {
  const auto path =
      std::filesystem::path(options.model_root) / "MODEL_CONFIG.json";
  auto snapshot = std::filesystem::is_regular_file(path)
      ? read_settings_file(path)
      : plan_settings;
  if (snapshot.contains("extends") || snapshot.contains("targets"))
    throw std::runtime_error(
        "Packaged model configuration must be self-contained");
  return snapshot;
}

void validate_profile_keys(
    const nlohmann::json& profile,
    std::initializer_list<const char*> allowed) {
  if (!profile.is_object())
    throw std::runtime_error("Expected a model profile object");
  for (const auto& [key, value] : profile.items()) {
    if (std::find(allowed.begin(), allowed.end(), key) == allowed.end())
      throw std::runtime_error("Unexpected model profile key: " + key);
  }
}
} // namespace

nlohmann::json load_session_settings(
    const Options& options,
    const nlohmann::json& plans) {
  const auto plan_settings =
      plans.value("model_configuration", nlohmann::json::object());
  const auto snapshot = model_snapshot(options, plan_settings);
  validate_moe_model_target(plan_settings);
  validate_moe_model_target(snapshot);
  if (options.model_config.empty())
    return snapshot;
  auto profile = read_model_profile(options.model_config);
  if (!profile.contains("targets"))
    return profile;

  validate_profile_keys(
      profile,
      {"version",
       "model_family",
       "default_target",
       "model",
       "export",
       "runtime",
       "targets"});
  if (profile.at("version") != 1 || !profile.at("version").is_number_integer())
    throw std::runtime_error("Expected a version 1 model profile");
  const auto& targets = profile.at("targets");
  const auto default_soc = profile.at("default_target").get<std::string>();
  if (!targets.is_object() || !targets.contains(default_soc))
    throw std::runtime_error("default_target must name an entry in targets");
  auto target = plan_settings.value("target", nlohmann::json::object());
  target.update(snapshot.value("target", nlohmann::json::object()));
  if (!target.contains("soc_model"))
    target["soc_model"] = executorch::backends::qnn::DeviceProbe::detect().soc_model;
  const auto soc = target.at("soc_model").get<std::string>();
  if (!targets.contains(soc))
    throw std::runtime_error("Model profile has no target for " + soc);
  validate_profile_keys(
      targets.at(soc), {"model", "export", "runtime", "variants"});
  auto settings = profile.value("model", nlohmann::json::object());
  const auto differences =
      targets.at(soc).value("model", nlohmann::json::object());
  if (!settings.is_object() || !differences.is_object())
    throw std::runtime_error(
        "Expected model settings objects in the target profile");
  merge_settings(settings, differences);
  if (settings.contains("target") || settings.contains("version"))
    throw std::runtime_error(
        "Set the version at the top level and the SoC in targets");
  settings["version"] = profile.at("version");
  settings["target"] = std::move(target);
  return settings;
}

static void validate_runtime_settings(const RuntimeSettings& runtime) {
  if ((!runtime.prefill_async_io && runtime.startup_prefetch != "none") ||
      (runtime.ready_io && !runtime.hit_first) ||
      (runtime.startup_prefetch != "none" &&
       runtime.startup_prefetch != "sync" &&
       runtime.startup_prefetch != "overlap") ||
      runtime.startup_io_workers < 1 || runtime.startup_io_workers > 16 ||
      (runtime.decode_io_workers != 4 && runtime.decode_io_workers != 8 &&
       runtime.decode_io_workers != 16) ||
      (runtime.read_chunk_kib != 64 && runtime.read_chunk_kib != 128 &&
       runtime.read_chunk_kib != 256 && runtime.read_chunk_kib != 512 &&
       runtime.read_chunk_kib != 1024))
    throw std::runtime_error("Invalid expert IO or cache schedule");
}

static void apply_saved_model_settings(
    Options& options,
    const nlohmann::json& config) {
  if (!config.is_object() || config.value("version", 1) != 1)
    throw std::runtime_error("Expected a version 1 model configuration");
  const auto quant = config.value("quantization", nlohmann::json::object());
  const auto cache = config.value("cache", nlohmann::json::object());
  const auto context = config.value("context", nlohmann::json::object());
  const auto generation = config.value("generation", nlohmann::json::object());
  const auto schedule = config.value("schedule", nlohmann::json::object());
  auto& runtime = options.runtime;
  const auto embedding = quant.value("embedding", "int4_g32");
  if (embedding != "int4_g32" && embedding != "bf16")
    throw std::runtime_error("Unsupported embedding recipe");
  runtime.embedding_bits = embedding == "int4_g32" ? 4 : 16;
  runtime.expert_bits = quant.value("expert_bits", 2);
  if (runtime.expert_bits != 2 ||
      quant.value("expert_activation_bits", 8) != 8 ||
      quant.value("expert_gu_group", 1024) != 1024 ||
      quant.value("expert_down_group", 512) != 512)
    throw std::runtime_error(
        "Native experts require N2/A8 with groups 1024/512");
  for (const char* field : {"kv_dtype", "conv_state_dtype", "gdn_state_dtype"})
    if (cache.value(field, "uint16") != "uint16")
      throw std::runtime_error(std::string("Qwen cache requires UINT16 for ") + field);
  runtime.kv_append_only = cache.value("append_only", true);
  runtime.state_swap = cache.value("state_swap", true);
  runtime.prefill_async_io = schedule.value("prefill_async_io", true);
  runtime.startup_prefetch = schedule.value("startup_prefetch", "overlap");
  runtime.startup_io_workers = schedule.value("startup_io_workers", 4);
  runtime.decode_io_workers =
      schedule.value("io_workers", runtime.decode_io_workers);
  runtime.read_chunk_kib =
      schedule.value("read_chunk_kib", runtime.read_chunk_kib);
  runtime.hit_first = schedule.value("decode_hit_first", true);
  runtime.ready_io = schedule.value("decode_ready_io", true);
  runtime.overlap_feedback = schedule.value("overlap_feedback", true);
  const auto load_mode = schedule.value("context_load_mode", std::string("auto"));
  if (load_mode != "auto" && load_mode != "async")
    throw std::runtime_error("Shared contexts require batched initialization");
  options.capacity = context.value("max_seq_len", options.capacity);
  const auto order = schedule.value("prefill_order", std::string("layer_major"));
  if (order != "layer_major" && order != "chunk_major")
    throw std::runtime_error("Invalid prefill order in saved settings");
  options.cache_experts =
      schedule.value("cache_experts", options.cache_experts);
  options.prefill_io_workers = runtime.decode_io_workers;
  const auto readers = schedule.find("prefill_io_workers");
  if (readers != schedule.end() && !readers->is_null()) {
    if (!readers->is_number_integer() || *readers < 1 || *readers > 16)
      throw std::runtime_error(
          "prefill_io_workers must be an integer from 1 to 16");
    options.prefill_io_workers = readers->get<int>();
  }
  options.max_new_tokens =
      generation.value("max_new_tokens", options.max_new_tokens);
  options.temperature = generation.value("temperature", options.temperature);
  options.ignore_eos = generation.value("ignore_eos", options.ignore_eos);
  options.stream = generation.value("stream", options.stream);
  options.interactive = generation.value("interactive", options.interactive);
  options.system_prompt =
      generation.value("system_prompt", options.system_prompt);
  options.thinking = generation.value("enable_thinking", options.thinking);
}

void apply_model_settings(
    Options& options,
    const nlohmann::json& config,
    const SessionOverrides& overrides) {
#if defined(SM_MOE_DSP_ARCH) && SM_MOE_DSP_ARCH == 81
  if (config.empty()) {
    options.prefill_io_workers = 16;
    options.runtime.read_chunk_kib = 512;
  }
#endif
  if (!config.empty()) {
    apply_saved_model_settings(options, config);
  } else if (
      !std::filesystem::is_regular_file(
          options.model_root + "/prefill/embedding.int4") &&
      std::filesystem::is_regular_file(
          options.model_root + "/prefill/embedding.bf16")) {
    options.runtime.embedding_bits = 16;
  }
  options.system_prompt =
      overrides.system_prompt.value_or(options.system_prompt);
  options.capacity = overrides.capacity.value_or(options.capacity);
  options.cache_experts =
      overrides.cache_experts.value_or(options.cache_experts);
  options.max_new_tokens =
      overrides.max_new_tokens.value_or(options.max_new_tokens);
  options.prefill_io_workers =
      overrides.prefill_io_workers.value_or(options.prefill_io_workers);
  options.runtime.decode_io_workers =
      overrides.decode_io_workers.value_or(options.runtime.decode_io_workers);
  options.runtime.read_chunk_kib =
      overrides.read_chunk_kib.value_or(options.runtime.read_chunk_kib);
  options.temperature = overrides.temperature.value_or(options.temperature);
  options.thinking = overrides.thinking.value_or(options.thinking);
  options.stream = overrides.stream.value_or(options.stream);
  options.interactive = overrides.interactive.value_or(options.interactive);
  options.ignore_eos = overrides.ignore_eos.value_or(options.ignore_eos);
  validate_runtime_settings(options.runtime);
}
} // namespace moe_chat
