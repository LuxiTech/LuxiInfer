/*
 * This file is part of LuxiInfer.
 * Copyright (c) 2026 深圳陆兮科技有限公司 (LuxiTech Co., Ltd.)
 * SPDX-License-Identifier: LicenseRef-LuxiTech-NC
 *
 * See LICENSES/LicenseRef-LuxiTech-NC.txt for the full terms.
 * Commercial use requires a separate written license: https://www.luxitech.cn/
 */

#pragma once

#include <memory>
#include <optional>
#include <string>
#include <vector>
#include "../model_package.h"
#include "settings.h"

namespace moe {
struct ModelInfo;
class BackendSession;
class Workspace;
} // namespace moe

namespace moe_chat {
// Only values supplied by the caller override package metadata.
struct SessionOverrides {
  std::optional<std::string> model_family, system_prompt;
  std::optional<int> capacity, cache_experts, max_new_tokens;
  std::optional<int> prefill_io_workers, decode_io_workers, read_chunk_kib;
  std::optional<float> temperature, repetition_penalty;
  std::optional<int> repeat_last_n;
  std::optional<bool> thinking, stream, interactive, ignore_eos;
};

struct Options {
  moe::ModelDescriptor descriptor;
  std::string backend_library;
  std::shared_ptr<moe::BackendSession> external_backend;
  SessionOverrides backend_defaults;
  std::string model_root, tokenizer_path, shared_model, image_path;
  std::string model_config;
  std::string package_cache, library_directory;
  std::shared_ptr<ModelPackageLock> package_lock;
  RuntimeSettings runtime;
  std::string system_prompt = "你是一个有帮助的人工智能助手。";
  std::vector<std::string> prompts;
  int max_new_tokens = 128, capacity = 1152, cache_experts = 32;
  int prefill_workspace_tokens = 1024;
  int prefill_io_workers = 8;
  float temperature = 0;
  float repetition_penalty = 1.0f;
  int repeat_last_n = 256;
  bool interactive = false, thinking = true;
  bool ignore_eos = false;
  bool help_requested = false;
  bool stream = true, vision_enabled = true;
  bool preload = false;
  std::string log_path;
};

void resolve_options(Options& options, const SessionOverrides& overrides);
Options parse_options(int argc, char** argv, std::unique_ptr<moe::Workspace>& workspace);
void configure_environment(
    const Options&,
    const moe::ModelInfo&,
    int prefix_tokens,
    int valid_tokens = -1);
} // namespace moe_chat
