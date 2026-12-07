/*
 * This file is part of LuxiInfer.
 * Copyright (c) 2026 深圳陆兮科技有限公司 (LuxiTech Co., Ltd.)
 * SPDX-License-Identifier: LicenseRef-LuxiTech-NC
 *
 * See LICENSES/LicenseRef-LuxiTech-NC.txt for the full terms.
 * Commercial use requires a separate written license: https://www.luxitech.cn/
 */

#pragma once

#include <executorch/extension/module/module.h>
#include <memory>
#include <string>
#include <vector>
#include "../runtime_utils.h"

struct PrefillSession;
struct VisionEncoder;

namespace moe {
class ModelAdapter;
class Workspace;
struct PrefillResult {
  std::vector<float> logits;
  double loop_ms = 0;
  Clock::time_point finished;
};
// Decode borrows resident expert buffers and graph views until the turn loop
// ends.
class PrefillProgram {
 public:
  PrefillProgram();
  ~PrefillProgram();
  VisionEncoder* load(
      const std::string& root,
      std::shared_ptr<const ModelAdapter> adapter);
  PrefillResult prepare_handoff(
      bool preload,
      std::vector<float> image_features,
      Workspace* workspace = nullptr);
  void verify_handoff(int status) const;

 private:
  std::unique_ptr<executorch::extension::Module> module_;
  std::unique_ptr<PrefillSession> owner_;
  int prompt_tokens_ = 0, plan_tokens_ = 0;
  double setup_ms_ = 0;
  uint64_t creates_ = 0, frees_ = 0, registrations_ = 0;
  void* vision_context_ = nullptr;
};
} // namespace moe
