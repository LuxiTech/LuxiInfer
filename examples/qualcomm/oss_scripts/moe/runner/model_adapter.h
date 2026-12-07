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
#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>
#include "qnn/shared/graph_resolver.h"

namespace moe {
struct ModelInfo {
  int layers, hidden_size, vocabulary, experts, top_k;
  uint64_t end_of_text, image_pad, think_start, think_end;
  std::vector<std::pair<std::string, uint64_t>> special_tokens;
  std::vector<uint64_t> stop_tokens;
  std::string thinking_output;
  std::string stop_ids_csv() const;
};

struct PromptTurn {
  const std::string& text;
  const std::string& system_prompt;
  bool first, previous_ended, with_image, thinking;
};

class ModelAdapter : public SharedGraphResolver {
 public:
  virtual ~ModelAdapter() = default;
  virtual const ModelInfo& info() const = 0;
  virtual bool is_linear(int layer) const = 0;
  virtual std::string system_message(const std::string& text) const = 0;
  virtual std::string prompt(const PromptTurn& turn) const = 0;
};
std::unique_ptr<ModelAdapter> make_qwen35_adapter(
    const std::string& shared_root,
    const nlohmann::json& chat);
std::shared_ptr<const ModelAdapter> session_model_adapter();
} // namespace moe
