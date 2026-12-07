/*
 * This file is part of LuxiInfer.
 * Copyright (c) 2026 深圳陆兮科技有限公司 (LuxiTech Co., Ltd.)
 * SPDX-License-Identifier: LicenseRef-LuxiTech-NC
 *
 * See LICENSES/LicenseRef-LuxiTech-NC.txt for the full terms.
 * Commercial use requires a separate written license: https://www.luxitech.cn/
 */

#pragma once

#include <nlohmann/json_fwd.hpp>
#include <string>

namespace moe_chat {
struct Options;
struct SessionOverrides;

struct RuntimeSettings {
  int embedding_bits = 4;
  int expert_bits = 2;
  int decode_io_workers = 8;
  int startup_io_workers = 4;
  int read_chunk_kib = 256;
  bool prefill_async_io = true;
  bool kv_append_only = true;
  bool state_swap = true;
  bool hit_first = true;
  bool ready_io = true;
  bool overlap_feedback = true;
  std::string startup_prefetch = "overlap";
};

nlohmann::json load_session_settings(
    const Options& options,
    const nlohmann::json& plans);

void apply_model_settings(
    Options& options,
    const nlohmann::json& config,
    const SessionOverrides& overrides);
} // namespace moe_chat
