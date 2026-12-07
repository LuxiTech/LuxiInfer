/*
 * This file is part of LuxiInfer.
 * Copyright (c) 2026 深圳陆兮科技有限公司 (LuxiTech Co., Ltd.)
 * SPDX-License-Identifier: LicenseRef-LuxiTech-NC
 *
 * See LICENSES/LicenseRef-LuxiTech-NC.txt for the full terms.
 * Commercial use requires a separate written license: https://www.luxitech.cn/
 */

#pragma once

#include <executorch/extension/llm/runner/irunner.h>
#include <atomic>
#include <condition_variable>
#include <deque>
#include <functional>
#include <mutex>
#include <optional>
#include <thread>
#include "chat/client.h"
#include "chat/options.h"
#include "session_lease.h"

namespace moe {
class Workspace;

class Runner final : public executorch::extension::llm::IRunner,
                     private moe_chat::Client {
 public:
  Runner(moe_chat::Options options, std::unique_ptr<SessionLease> lease);
  static std::shared_ptr<Runner> open(
      moe_chat::Options options,
      const moe_chat::SessionOverrides& overrides);
  ~Runner() override;
  moe_chat::GenerationResult invoke(
      moe_chat::Request request,
      const std::function<void(const std::string&)>& token);
  bool is_loaded() const override;
  executorch::runtime::Error load() override;
  executorch::runtime::Error generate(
      const std::string& prompt,
      const executorch::extension::llm::GenerationConfig& config,
      std::function<void(const std::string&)> token,
      std::function<void(const executorch::llm::Stats&)> stats) override;
  void reset() override;
  void stop() override;

  void ensure_loaded();
  void shutdown();
  int capacity() const {
    return options_.capacity;
  }

 private:
  moe_chat::Request next();
  bool stopped() const override;
  void token(const std::string& text) override;
  void ready();
  void complete(moe_chat::GenerationResult result);
  void run(bool cold_prompt);
  void serve(bool cold_prompt);
  std::unique_ptr<SessionLease> session_lease_;
  moe_chat::Options options_;
  std::unique_ptr<Workspace> workspace_;
  std::thread worker_;
  std::mutex mutex_, shutdown_;
  std::condition_variable changed_;
  std::optional<moe_chat::Request> request_;
  std::deque<std::string> output_;
  std::atomic<bool> stop_{false}, loaded_{false};
  int reported_turns_ = 0;
  bool closing_ = false, exited_ = false, done_ = false, invoking_ = false;
  std::optional<moe_chat::GenerationResult> result_;
  std::exception_ptr error_;
};
} // namespace moe
