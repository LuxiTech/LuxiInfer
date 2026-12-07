/*
 * This file is part of LuxiInfer.
 * Copyright (c) 2026 深圳陆兮科技有限公司 (LuxiTech Co., Ltd.)
 * SPDX-License-Identifier: LicenseRef-LuxiTech-NC
 *
 * See LICENSES/LicenseRef-LuxiTech-NC.txt for the full terms.
 * Commercial use requires a separate written license: https://www.luxitech.cn/
 */

#pragma once
#include "chat/options.h"
#include "execution_session.h"
#include "infer_backend.h"

namespace moe {
class BackendSession final : public ExecutionSession {
 public:
  static bool select(moe_chat::Options&, const moe_chat::SessionOverrides&);
  ~BackendSession();
  moe_chat::GenerationResult start(const moe_chat::Request*, moe_chat::Client&)
      override;
  moe_chat::GenerationResult invoke(const moe_chat::Request&, moe_chat::Client&)
      override;
  BackendSession(const BackendSession&) = delete;
  BackendSession& operator=(const BackendSession&) = delete;

 private:
  BackendSession() = default;
  void* library_ = nullptr;
  const et_moe_backend_v1* api_ = nullptr;
  void* session_ = nullptr;
  bool needs_reset_ = false;
};
} // namespace moe
