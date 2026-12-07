/*
 * This file is part of LuxiInfer.
 * Copyright (c) 2026 深圳陆兮科技有限公司 (LuxiTech Co., Ltd.)
 * SPDX-License-Identifier: LicenseRef-LuxiTech-NC
 *
 * See LICENSES/LicenseRef-LuxiTech-NC.txt for the full terms.
 * Commercial use requires a separate written license: https://www.luxitech.cn/
 */

#include <nlohmann/json.hpp>
#include "client.h"

namespace moe_chat {
std::string GenerationResult::json() const {
  if (reason == StopReason::Reset)
    return R"({"reset":true})";
  const char* name = "max_new_tokens";
  switch (reason) {
    case StopReason::Eos:
      name = "eos";
      break;
    case StopReason::ContextLimit:
      name = "context_limit";
      break;
    case StopReason::Stopped:
      name = "stopped";
      break;
    default:
      break;
  }
  auto report = nlohmann::json::parse(
      executorch::extension::llm::stats_to_json_string(stats));
  report.update(
      {{"position", kv_tokens},
       {"kv_cache_tokens", kv_tokens},
       {"pending_tokens", pending_tokens},
       {"context_tokens", kv_tokens + pending_tokens},
       {"context_capacity", capacity},
       {"enable_thinking", thinking},
       {"generation_ms", generation_ms},
       {"stop_reason", name},
       {"ignore_eos", ignore_eos},
       {"eos", reason == StopReason::Eos},
       {"stopped", reason == StopReason::Stopped},
       {"requires_reset", requires_reset}});
  if (handoff_ms)
    report["handoff_ms"] = *handoff_ms;
  if (request_to_first_token_ms)
    report["request_to_first_token_ms"] = *request_to_first_token_ms;
  return report.dump();
}
} // namespace moe_chat
