/*
 * This file is part of LuxiInfer.
 * Copyright (c) 2026 深圳陆兮科技有限公司 (LuxiTech Co., Ltd.)
 * SPDX-License-Identifier: LicenseRef-LuxiTech-NC
 *
 * See LICENSES/LicenseRef-LuxiTech-NC.txt for the full terms.
 * Commercial use requires a separate written license: https://www.luxitech.cn/
 */

#pragma once

#include <executorch/examples/qualcomm/oss_scripts/llama/runner/repetition_penalty.h>
#include "../model_adapter.h"
#include "../runtime_utils.h"
#include "client.h"
#include "image.h"
#include "options.h"
#include "tokenizer.h"

namespace moe { struct PrefillResult; }

namespace moe_chat {
class Conversation {
 public:
  Conversation(
      Options options,
      std::shared_ptr<const moe::ModelAdapter> adapter,
      Client& client);
  ~Conversation();
  void prepare(const Request* first);
  std::vector<float> initial_image(VisionEncoder* encoder);
  GenerationResult open_decode(moe::PrefillResult prefill);
  GenerationResult turn(const Request& request);
  void reset_context();

 private:
  Options options;
  const std::shared_ptr<const moe::ModelAdapter> model;
  Client& client;
  DeviceTokenizer tokenizer;
  std::unique_ptr<ImageLayout> image_layout;
  std::unique_ptr<RotaryPositions> rotary;
  std::vector<float> first_pixels;
  VisionEncoder* vision = nullptr;
  std::vector<float> logits;
  example::RepetitionPenalty penalty;
  std::vector<uint64_t> first_tokens;
  uint64_t last_input_token = 0;
  int pending = -1, turns = 0;
  bool ended = false, empty = true, decoder_open = false, needs_reset = false;
  executorch::extension::llm::Stats stats;
  double initial_prompt_ms = 0;
  Clock::time_point request_start;

  GenerationResult generate();
  void apply_request(const Request& request);
  std::vector<uint64_t> encode(const std::string& text);
  std::vector<uint64_t>
  prompt_tokens(const std::string& text, bool first, bool image);
  bool prefill(
      const std::vector<uint64_t>& ids,
      const std::vector<float>& features);
};
} // namespace moe_chat
