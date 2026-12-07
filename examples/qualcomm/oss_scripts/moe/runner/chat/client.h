/*
 * This file is part of LuxiInfer.
 * Copyright (c) 2026 深圳陆兮科技有限公司 (LuxiTech Co., Ltd.)
 * SPDX-License-Identifier: LicenseRef-LuxiTech-NC
 *
 * See LICENSES/LicenseRef-LuxiTech-NC.txt for the full terms.
 * Commercial use requires a separate written license: https://www.luxitech.cn/
 */

#pragma once

#include <executorch/extension/llm/runner/stats.h>
#include <chrono>
#include <optional>
#include <string>

namespace moe_chat {
struct GenerationBudget {
  int max_new_tokens = -1, seq_len = -1;
};

struct Request {
  enum class Kind { Generate, Reset, Close };
  Kind kind = Kind::Generate;
  std::string prompt, image_path;
  std::optional<int> max_new_tokens;
  std::optional<float> temperature;
  std::optional<bool> thinking, ignore_eos;
  std::optional<GenerationBudget> budget;
  std::chrono::steady_clock::time_point submitted = std::chrono::steady_clock::now();
};

enum class StopReason { Eos, TokenLimit, ContextLimit, Stopped, Reset };

struct GenerationResult {
  executorch::extension::llm::Stats stats;
  StopReason reason = StopReason::Reset;
  bool requires_reset = false;
  int kv_tokens = 0, pending_tokens = 0, capacity = 0;
  bool thinking = false, ignore_eos = false;
  double generation_ms = 0;
  std::optional<double> handoff_ms, request_to_first_token_ms;
  std::string json() const;
};

class Client {
 public:
  virtual ~Client() = default;
  virtual bool stopped() const = 0;
  virtual void token(const std::string& utf8) = 0;
};
} // namespace moe_chat
