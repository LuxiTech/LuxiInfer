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
#include "chat/client.h"

namespace moe_chat {
struct Options;
}
namespace moe {
class Workspace;
class ExecutionSession {
 public:
  virtual ~ExecutionSession() = default;
  virtual moe_chat::GenerationResult start(
      const moe_chat::Request*,
      moe_chat::Client&) = 0;
  virtual moe_chat::GenerationResult invoke(
      const moe_chat::Request&,
      moe_chat::Client&) = 0;
  virtual void finish() {}
};
std::unique_ptr<ExecutionSession>
open_qwen_session(const moe_chat::Options&, Workspace*, moe_chat::Client&);
} // namespace moe
