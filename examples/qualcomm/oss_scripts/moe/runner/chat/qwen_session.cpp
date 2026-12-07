/*
 * This file is part of LuxiInfer.
 * Copyright (c) 2026 深圳陆兮科技有限公司 (LuxiTech Co., Ltd.)
 * SPDX-License-Identifier: LicenseRef-LuxiTech-NC
 *
 * See LICENSES/LicenseRef-LuxiTech-NC.txt for the full terms.
 * Commercial use requires a separate written license: https://www.luxitech.cn/
 */

#include <cstdlib>
#include <map>
#include "../execution_session.h"
#include "../prefill/program.h"
#include "../workspace.h"
#include "conversation.h"

namespace moe {
namespace {
// configure_environment is shared with the terminal runner. Restore only its
// keys on exit, never replace environ or redirect the application's stdout.
class Environment {
 public:
  Environment() {
    for (const char* key :
         {"MOE_QNN_LIBRARY_PATH",
          "CHAT_PREFILL_PLAN",
          "LD_LIBRARY_PATH",
          "ADSP_LIBRARY_PATH",
          "SHARED_MODEL_ROOT",
          "SHARED_OP_PACKAGE",
          "HANDOFF_DECODE_ROOT",
          "HANDOFF_MAX_TOKENS",
          "HANDOFF_EOS_IDS",
          "PREFILL_TOKENS",
          "PREFILL_VALID_TOKENS",
          "PREFILL_INITIAL_IMAGE",
          "DECODE_CONTEXT_CAPACITY",
          "EXPERT_CACHE_SLOTS",
          "EMBEDDING_BITS",
          "EXPERT_BITS",
          "NATIVE_MAPPED_IO",
          "NATIVE_RESIDUAL",
          "REUSE_EXPERTS",
          "INHERIT_EXPERT_CACHE",
          "ASYNC_EXPERT_IO",
          "EXPERT_IO_WORKERS",
          "DECODE_EXPERT_IO_WORKERS",
          "STARTUP_EXPERT_PREFETCH",
          "STARTUP_IO_WORKERS",
          "SKIP_EXPERT_ZERO",
          "EXPERT_READ_CHUNK_KIB",
          "KV_APPEND_ONLY",
          "GDN_STATE_SWAP",
          "NATIVE_MAILBOX",
          "HIT_FIRST_EXPERTS",
          "EXPERT_READY_IO",
          "OVERLAP_STATE_FEEDBACK",
          "DEVICE_CHAT",
          "CHAT_ROPE_ROOT",
          "VISION_INPUT",
          "QWEN35_TOKENIZER_CACHE"}) {
      const char* previous = getenv(key);
      values_.emplace(
          key, previous ? std::optional<std::string>(previous) : std::nullopt);
    }
  }
  ~Environment() {
    for (const auto& item : values_)
      if (item.second)
        setenv(item.first.c_str(), item.second->c_str(), 1);
      else
        unsetenv(item.first.c_str());
  }

 private:
  std::map<std::string, std::optional<std::string>> values_;
};

class QwenSession final : public ExecutionSession {
 public:
  QwenSession(
      const moe_chat::Options& options,
      Workspace* workspace,
      moe_chat::Client& client)
      : options_(options),
        workspace_(workspace),
        model_(
            make_qwen35_adapter(options.shared_model, options.descriptor.chat)),
        conversation_(
            std::make_unique<moe_chat::Conversation>(options, model_, client)) {
    if (workspace)
      setenv("QWEN35_TOKENIZER_CACHE", workspace->root().c_str(), 1);
  }

  moe_chat::GenerationResult start(
      const moe_chat::Request* first,
      moe_chat::Client&) override {
    conversation_->prepare(first);
    auto* vision =
        program_.load(options_.model_root + "/prefill", model_);
    return conversation_->open_decode(program_.prepare_handoff(
        !first, conversation_->initial_image(vision), workspace_));
  }

  moe_chat::GenerationResult invoke(
      const moe_chat::Request& request,
      moe_chat::Client&) override {
    if (request.kind == moe_chat::Request::Kind::Reset) {
      conversation_->reset_context();
      return {};
    }
    return conversation_->turn(request);
  }
  void finish() override {
    conversation_.reset();
    program_.verify_handoff(0);
  }

 private:
  Environment environment_;
  const moe_chat::Options& options_;
  Workspace* workspace_;
  std::shared_ptr<const ModelAdapter> model_;
  PrefillProgram program_;
  std::unique_ptr<moe_chat::Conversation> conversation_;
};
} // namespace

std::unique_ptr<ExecutionSession> open_qwen_session(
    const moe_chat::Options& options,
    Workspace* workspace,
    moe_chat::Client& client) {
  return std::make_unique<QwenSession>(options, workspace, client);
}
} // namespace moe
