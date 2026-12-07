/*
 * This file is part of LuxiInfer.
 * Copyright (c) 2026 深圳陆兮科技有限公司 (LuxiTech Co., Ltd.)
 * SPDX-License-Identifier: LicenseRef-LuxiTech-NC
 *
 * See LICENSES/LicenseRef-LuxiTech-NC.txt for the full terms.
 * Commercial use requires a separate written license: https://www.luxitech.cn/
 */

#pragma once

#include "../model_adapter.h"

#include "../runtime_utils.h"
#include "../embedding.h"
#include "expert_readers.h"
#include "native_core.h"
#include <array>
#include <cmath>
#include <set>

#include "../expert_bank.h"
#include "attention.h"
#include "shared_io.h"
#include "../expert_manager.h"

namespace moe::decode {

// 一个 token 严格经过 40 层后才执行 head；context、state 和每层 LRU 跨 token
// 常驻。
struct DecodeSession {
  std::string root;
  std::shared_ptr<const moe::ModelAdapter> model;
  Runtime runtime{Runtime::Phase::Decode, model.get()};
  NativeCore core;
  EmbeddingTable embedding;
  std::vector<std::unique_ptr<moe::ExpertBank>> banks;
  std::vector<std::shared_ptr<Buffer>> bank_slots;
  std::unique_ptr<ExpertCache> cache;
  std::unique_ptr<ExpertReaders> readers;
  std::shared_ptr<Buffer> ready_buffer;
  std::vector<std::unique_ptr<Attention>> attention;
  std::vector<std::unique_ptr<Graph>> router;
  std::unique_ptr<Graph> head;
  std::unique_ptr<SharedIo> shared_io;
  std::vector<uint8_t> cos, sin;
  std::vector<float> image_features;
  size_t image_cursor = 0;
  int context_capacity = getenv("DECODE_CONTEXT_CAPACITY")
      ? atoi(getenv("DECODE_CONTEXT_CAPACITY"))
      : 1152;
  int prefix_tokens = getenv("PREFILL_VALID_TOKENS")
      ? atoi(getenv("PREFILL_VALID_TOKENS"))
      : getenv("PREFILL_TOKENS") ? atoi(getenv("PREFILL_TOKENS"))
                                 : 128;
  int generations[2]{}, position = 128, next_layer = 0;
  bool in_step = false;
  std::array<int, 5> calls{};
  bool ready_queue = getenv("EXPERT_READY_IO") &&
      std::string(getenv("EXPERT_READY_IO")) == "1";
  bool hit_first = !getenv("HIT_FIRST_EXPERTS") ||
      std::string(getenv("HIT_FIRST_EXPERTS")) == "1";
  bool overlap_feedback = getenv("OVERLAP_STATE_FEEDBACK") &&
      std::string(getenv("OVERLAP_STATE_FEEDBACK")) == "1";
  explicit DecodeSession(
      const std::string& path,
      size_t cache_mib,
      std::shared_ptr<const ModelAdapter> adapter = session_model_adapter());

  void reset();

  void embed(const int64_t* token, int64_t requested_position, float* out);

  void attend(int layer, const float* x, float* norm, float* residual);

  void
  route(int layer, const float* x, int32_t* ids, float* scores, float* shared);

  void experts(
      int layer,
      const float* x,
      const int32_t* ids,
      const float* scores,
      const float* shared,
      const float* residual,
      float* out);

  void project(const float* x, float* logits);

  ~DecodeSession();
};

} // namespace moe::decode
