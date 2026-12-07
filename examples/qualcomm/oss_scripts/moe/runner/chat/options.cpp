/*
 * This file is part of LuxiInfer.
 * Copyright (c) 2026 深圳陆兮科技有限公司 (LuxiTech Co., Ltd.)
 * SPDX-License-Identifier: LicenseRef-LuxiTech-NC
 *
 * See LICENSES/LicenseRef-LuxiTech-NC.txt for the full terms.
 * Commercial use requires a separate written license: https://www.luxitech.cn/
 */

#include "options.h"
#include "arguments.h"
#include <nlohmann/json.hpp>
#include "../backend_session.h"
#include "../model_adapter.h"
#include "../workspace.h"
#include "../prefill_schedule.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <stdexcept>

namespace moe_chat {
namespace {
int integer_option(const std::string& value) {
  size_t used = 0;
  const int result = std::stoi(value, &used);
  if (used != value.size())
    throw std::runtime_error("Invalid integer: " + value);
  return result;
}
} // namespace

Options parse_options(int argc, char** argv, std::unique_ptr<moe::Workspace>& workspace) {
  Options options;
  SessionOverrides overrides;
  std::optional<bool> vision;
  for (int i = 1; i < argc; ++i) {
    const auto arg = next_argument(argc, argv, i);
    const std::string flag(arg.name);
    if (flag == "--help") {
      printf(
          "moe_runner --model-root DIR_OR_PTE [--tokenizer-path tokenizer.json]\n"
          "  or: moe_runner --model-store DIR --model-id NAME --library-directory DIR\n"
          "  or: moe_runner --device-info\n"
          "  [--backend-library PATH] [--package-cache DIR] [--library-directory DIR]\n"
          "  [--prompt TEXT ...] [--interactive] [--system-prompt TEXT]\n"
          "  [--image-path JPG_OR_PNG] (image files are decoded on device)\n"
          "  [--max-new-tokens 128] [--temperature 0] [--enable-thinking|--no-enable-thinking]\n"
          "  [--stream|--no-stream] [--vision|--no-vision]\n"
          "  [--ignore-eos]\n"
          "  [--max-seq-len 1152] [--cache-experts 32] [--shared-model DIR]\n"
          "  [--prefill-io-workers N] [--decode-io-workers 4|8|16]\n"
          "  [--read-chunk-kib 64|128|256|512|1024]\n"
          "  [--model-config FILE] (overrides the bundled settings)\n"
          "  [--log-path FILE]\n"
          "Interactive commands: /image PATH QUESTION, /reset, /exit.\n");
      options.help_requested = true;
      return options;
    }
    if (flag == "--interactive")
      overrides.interactive = true;
    else if (flag == "--no-interactive")
      overrides.interactive = false;
    else if (flag == "--enable-thinking")
      overrides.thinking = true;
    else if (flag == "--no-enable-thinking")
      overrides.thinking = false;
    else if (flag == "--ignore-eos")
      overrides.ignore_eos = true;
    else if (flag == "--no-ignore-eos")
      overrides.ignore_eos = false;
    else if (flag == "--stream" || flag == "--no-stream")
      overrides.stream = flag == "--stream";
    else if (flag == "--vision" || flag == "--no-vision")
      vision = flag == "--vision";
    else {
      const std::string value(arg.value);
      if (flag == "--model-family")
        overrides.model_family = value;
      else if (flag == "--backend-library")
        options.backend_library = value;
      else if (flag == "--model-root")
        options.model_root = value;
      else if (flag == "--tokenizer-path")
        options.tokenizer_path = value;
      else if (flag == "--shared-model")
        options.shared_model = value;
      else if (flag == "--package-cache")
        options.package_cache = value;
      else if (flag == "--library-directory")
        options.library_directory = value;
      else if (flag == "--model-config")
        options.model_config = value;
      else if (flag == "--prompt")
        options.prompts.push_back(value);
      else if (flag == "--image-path")
        options.image_path = value;
      else if (flag == "--system-prompt")
        overrides.system_prompt = value;
      else if (flag == "--log-path")
        options.log_path = value;
      else if (flag == "--max-new-tokens")
        overrides.max_new_tokens = integer_option(value);
      else if (flag == "--max-seq-len")
        overrides.capacity = integer_option(value);
      else if (flag == "--cache-experts")
        overrides.cache_experts = integer_option(value);
      else if (flag == "--prefill-io-workers")
        overrides.prefill_io_workers = integer_option(value);
      else if (flag == "--decode-io-workers")
        overrides.decode_io_workers = integer_option(value);
      else if (flag == "--read-chunk-kib")
        overrides.read_chunk_kib = integer_option(value);
      else if (flag == "--temperature") {
        size_t used = 0;
        overrides.temperature = std::stof(value, &used);
        if (used != value.size())
          throw std::runtime_error("Invalid temperature: " + value);
      } else
        throw std::runtime_error("Unknown argument: " + flag);
    }
  }
  const bool has_image = !options.image_path.empty() ||
      std::any_of(
          options.prompts.begin(),
          options.prompts.end(),
          [](const std::string& text) {
            return text.rfind("/image ", 0) == 0;
          });
  options.vision_enabled = vision.value_or(
      overrides.interactive.value_or(options.prompts.empty()) || has_image);
  if (!moe::BackendSession::select(options, overrides)) {
    if (!options.library_directory.empty() && std::filesystem::is_directory(options.model_root)) {
      const auto cache = options.package_cache.empty()
          ? (std::filesystem::absolute(options.model_root).parent_path() / ".moe-model-cache").string()
          : options.package_cache;
      workspace = std::make_unique<moe::Workspace>(options.model_root, cache, options.library_directory);
      options.model_root = workspace->root();
    }
    resolve_options(options, overrides);
  }
  if (options.prompts.empty() && !overrides.interactive.has_value())
    options.interactive = true;
  options.vision_enabled = vision.value_or(options.interactive || has_image);
  return options;
}

void resolve_options(Options& options, const SessionOverrides& overrides) {
  if (std::filesystem::is_regular_file(options.model_root)) {
    const auto assets = std::filesystem::path(
        unpack_model_package(options.model_root, options.package_cache));
    options.model_root = (assets / "model").string();
    options.shared_model = (assets / "shared-model").string();
    options.tokenizer_path = (assets / "tokenizer.json").string();
    options.package_lock = lock_package_model(options.model_root);
    if (options.library_directory.empty())
      options.library_directory =
          std::filesystem::canonical("/proc/self/exe").parent_path().string();
    link_model_libraries(options.model_root, options.library_directory);
  }
  if (options.model_root.empty() || options.tokenizer_path.empty())
    throw std::runtime_error("--model-root and --tokenizer-path are required");
  if (!options.vision_enabled && !options.image_path.empty())
    throw std::runtime_error("--image-path requires vision");
  options.model_root = std::filesystem::canonical(options.model_root).string();
  if (!options.shared_model.empty())
    options.shared_model =
        std::filesystem::path(options.shared_model).lexically_normal().string();
  nlohmann::json plans;
  std::ifstream manifest(options.model_root + "/prefill/plans/PLANS.json");
  if (!manifest)
    throw std::runtime_error(
        "Missing prefill plan bundle; redeploy with run_chat.py");
  manifest >> plans;
  const auto configuration = load_session_settings(options, plans);
  validate_moe_model_target(configuration);
  options.repetition_penalty =
      overrides.repetition_penalty.value_or(options.repetition_penalty);
  options.repeat_last_n =
      overrides.repeat_last_n.value_or(options.repeat_last_n);
  apply_model_settings(options, configuration, overrides);
  if ((plans.at("version") != 2 && plans.at("version") != 3) ||
      plans.value("prefill_pte", "") != "prefill.pte" ||
      plans.at("ar_len") != 128 || plans.at("capacity") != options.capacity)
    throw std::runtime_error(
        "Prefill plan bundle does not match the compiled context");
  const auto order = plans.at("prefill_order").get<std::string>();
  if (order != "layer_major" && order != "chunk_major")
    throw std::runtime_error("Invalid prefill plan order");
  options.prefill_workspace_tokens = plans.at("version") == 3
      ? plans.at("workspace_tokens").get<int>()
      : order == "chunk_major" ? 128 : plans.value("max_prefill_tokens", 1024);
  options.tokenizer_path = std::filesystem::absolute(options.tokenizer_path)
                               .lexically_normal()
                               .string();
  if (options.max_new_tokens < 1 || options.max_new_tokens > options.capacity ||
      options.capacity < 1024 || options.capacity > 32768 ||
      options.capacity % 128 || options.prefill_workspace_tokens < 128 ||
      options.prefill_workspace_tokens > 1024 ||
      options.prefill_workspace_tokens % 128 ||
      (options.cache_experts != 16 && options.cache_experts != 32 &&
       options.cache_experts != 64) ||
      options.prefill_io_workers < 1 || options.prefill_io_workers > 16 ||
      !std::isfinite(options.temperature) || options.temperature < 0)
    throw std::runtime_error(
        "Invalid generation, context or expert cache setting");
  if (options.shared_model.empty())
    options.shared_model =
        (std::filesystem::path(options.model_root).parent_path() /
         "shared-model")
            .string();
  else
    options.shared_model = std::filesystem::absolute(options.shared_model)
                               .lexically_normal()
                               .string();
  if (options.log_path.empty())
    options.log_path = options.model_root + "/chat.log";
}

void configure_environment(
    const Options& o,
    const moe::ModelInfo& model,
    int prefix_tokens,
    int valid_tokens) {
  if (valid_tokens < 0)
    valid_tokens = prefix_tokens;
  const std::string prefill = o.model_root + "/prefill",
                    decode = o.model_root + "/decode";
  const int plan_tokens =
      prefill_plan_tokens(prefix_tokens, o.prefill_workspace_tokens);
  const std::string plan = prefill + "/plans/prefill.pte";
  if (!std::filesystem::is_regular_file(plan))
    throw std::runtime_error("Missing prefill plan: " + plan);
  const bool vision_enabled = o.vision_enabled &&
      std::filesystem::is_regular_file(prefill + "/vision.bin");
  printf(
      "CHAT_PREFILL_PLAN order=%s prompt_tokens=%d plan_tokens=%d path=%s vision_enabled=%d\n",
      "layer_major",
      prefix_tokens,
      plan_tokens,
      plan.c_str(),
      vision_enabled);
  for (const auto& item : std::vector<std::pair<std::string, std::string>>{
           {"CHAT_PREFILL_PLAN", plan},
           {"LD_LIBRARY_PATH", prefill},
           {"MOE_QNN_LIBRARY_PATH", prefill},
           {"ADSP_LIBRARY_PATH",
            prefill + ";" + decode +
                ";/odm/lib64/rfsa;/vendor/dsp/cdsp;/vendor/lib/rfsa/adsp;/dsp"},
           {"SHARED_MODEL_ROOT", o.shared_model},
           {"SHARED_OP_PACKAGE", decode + "/libet_qnnop.so"},
           {"HANDOFF_DECODE_ROOT", decode},
           {"HANDOFF_MAX_TOKENS", std::to_string(o.max_new_tokens)},
           {"HANDOFF_EOS_IDS", model.stop_ids_csv()},
           {"PREFILL_TOKENS", std::to_string(prefix_tokens)},
           {"PREFILL_VALID_TOKENS", std::to_string(valid_tokens)},
           {"DECODE_CONTEXT_CAPACITY", std::to_string(o.capacity)},
           {"EXPERT_CACHE_SLOTS", std::to_string(o.cache_experts)},
           {"EMBEDDING_BITS", std::to_string(o.runtime.embedding_bits)},
           {"EXPERT_BITS", std::to_string(o.runtime.expert_bits)},
           {"NATIVE_MAPPED_IO", "1"},
           {"NATIVE_RESIDUAL", "1"},
           {"REUSE_EXPERTS", "1"},
           {"INHERIT_EXPERT_CACHE", "1"},
           {"ASYNC_EXPERT_IO", o.runtime.prefill_async_io ? "1" : "0"},
           {"EXPERT_IO_WORKERS", std::to_string(o.prefill_io_workers)},
           {"DECODE_EXPERT_IO_WORKERS",
            std::to_string(o.runtime.decode_io_workers)},
           {"STARTUP_EXPERT_PREFETCH", o.runtime.startup_prefetch},
           {"STARTUP_IO_WORKERS", std::to_string(o.runtime.startup_io_workers)},
           {"SKIP_EXPERT_ZERO", "1"},
           {"EXPERT_READ_CHUNK_KIB", std::to_string(o.runtime.read_chunk_kib)},
           {"KV_APPEND_ONLY", o.runtime.kv_append_only ? "1" : "0"},
           {"GDN_STATE_SWAP", o.runtime.state_swap ? "1" : "0"},
           {"NATIVE_MAILBOX", "1"},
           {"HIT_FIRST_EXPERTS", o.runtime.hit_first ? "1" : "0"},
           {"EXPERT_READY_IO", o.runtime.ready_io ? "1" : "0"},
           {"OVERLAP_STATE_FEEDBACK", o.runtime.overlap_feedback ? "1" : "0"},
           {"DEVICE_CHAT", "1"},
           {"CHAT_ROPE_ROOT", o.model_root},
           {"PREFILL_INITIAL_IMAGE", o.image_path.empty() ? "0" : "1"},
           {"VISION_INPUT", vision_enabled ? "1" : "0"}})
    if (setenv(item.first.c_str(), item.second.c_str(), 1))
      throw std::runtime_error("Cannot set " + item.first);
}
} // namespace moe_chat
