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

#include "../expert_bank.h"

#include "../runtime_utils.h"
#include "expert_readers.h"
#include "native_core.h"
#include "expert_cache.h"
#include "../resident_handoff.h"
#include "../embedding.h"
#include "../session_state.h"
#include <array>
#include <chrono>
#include <cstdlib>
#include <set>
#include <functional>
#include <executorch/extension/module/module.h>

#include "attention.h"
#include "shared_io.h"
#include "vision_encoder.h"

class ExpertReadAhead;

// 每层保留固定容量的专家槽，缺失的 payload 通过 O_DIRECT 按需读取。

struct Metrics {
  int calls[5]{}, native_calls = 0, assignments = 0;
};

// 完整 40 层 AR128 调度；多块计划逐层处理整段输入，复用当前层的临时权重。
// Runtime 声明在资源对象之前，使其最后析构，覆盖所有 QNN/RPC 资源的生命周期。
struct PrefillSession {
  executorch::extension::Module* prefill_module = nullptr;
  bool dynamic_plan = false;
  const std::function<bool()>* stop_requested = nullptr;
  std::string root;
  std::shared_ptr<const moe::ModelAdapter> model;
  Runtime runtime{Runtime::Phase::Prefill, model.get()};
  const int expert_workspace_tokens;
  NativeCore core;
  EmbeddingTable embedding;
  std::vector<std::unique_ptr<moe::ExpertBank>> banks;
  std::vector<std::shared_ptr<Buffer>> expert_slots;
  std::vector<ExpertCache> caches;
  std::vector<ExpertRead> startup_reads;
  // Readers borrow the staged buffers and must stop before they are freed.
  std::unique_ptr<ExpertReadAhead> read_ahead;
  std::unique_ptr<ExpertReaders> readers;
  std::vector<std::unique_ptr<Attention>> attention;
  std::vector<std::unique_ptr<Graph>> router;
  std::unique_ptr<Graph> head;
  std::unique_ptr<VisionEncoder> vision;
  std::unique_ptr<SharedIo> shared_io;
  std::vector<std::shared_ptr<Buffer>> plan_inputs;
  std::shared_ptr<Buffer> plan_output, plan_residual;
  std::vector<uint8_t> cos, sin;
  std::vector<float> image_features;
  size_t image_cursor = 0;
  int generations[4]{}, active_group = -1, next_layer = 0;
  size_t stride = 0;
  bool reuse =
      getenv("REUSE_EXPERTS") && std::string(getenv("REUSE_EXPERTS")) == "1";
  int capacity = 0, pool_count = 0, chunk_start = 0, prefill_window = 0,
      logical_capacity = 0;
  Metrics metrics;
  std::array<uint64_t, 40> stamp_offsets{};
  bool async_io = getenv("ASYNC_EXPERT_IO") &&
      std::string(getenv("ASYNC_EXPERT_IO")) == "1";
  std::vector<std::shared_ptr<Buffer>> pipeline_banks;
  std::string startup_policy = getenv("STARTUP_EXPERT_PREFETCH")
      ? getenv("STARTUP_EXPERT_PREFETCH")
      : async_io ? "overlap" : "none";
  bool startup_seed_pending = false;
  // Positions are absolute; workspace and route-table indices use their offset
  // from sequence_start.
  int sequence_tokens = 128, workspace_tokens = 128, sequence_start = 0,
      valid_tokens = 128, sequence_valid_tokens = 128, memo_layer = -1;
  std::shared_ptr<Buffer> layer_memo;
  std::array<bool, 256> memo_valid{};
  std::array<uint64_t, 256> memo_offsets{};
  std::array<int, 64> memo_slot_ids{};
  std::vector<int> memo_cold_ids;
  int memo_used = 0;
  enum class MemoCopy { None, Retain };
  MemoCopy memo_copy = MemoCopy::None;
  int memo_copy_layer = -1;
  std::vector<ExpertRead> memo_copies;
  std::vector<ExpertRead> route_reads;
  std::vector<int> route_read_ids;
  std::array<int, 256> route_first_use{};
  int staged_router_layer = -1;
  std::vector<int32_t> staged_ids;
  std::vector<float> staged_scores, staged_shared;

  explicit PrefillSession(
      const std::string& path,
      int plan_tokens,
      std::shared_ptr<const moe::ModelAdapter> adapter);

  void prepare_layer_memo(int layer);

  uint8_t* memo_payload(int layer, int expert);

  void finish_memo_copy();

  void prepare_read_ahead(int prompt_tokens);
  void drain_reads();

  void prefetch_route(int layer, const int32_t* ids);

  void finish_prefill_native();

  void prepare_decode();

  void append(
      const int64_t* tokens,
      size_t count,
      const float* features,
      size_t feature_count,
      const float* cos,
      const float* sin,
      size_t table_count,
      Qwen35SessionState& state,
      float* logits,
      const std::function<bool()>& stopped);

  std::vector<executorch::runtime::EValue> execute_plan(
      const int64_t* tokens,
      int count,
      int start,
      const std::function<bool()>& stopped = {});
  void import_append_state(const Qwen35SessionState& state);
  void restore_expert_cache(const Qwen35SessionState& state);
  void export_append_state(
      Qwen35SessionState& state, int begin, size_t count,
      bool final_window = true);

  void reset();

  void embed(const int64_t* tokens, float* out);

  void attend(int layer, const float* x, float* norm, float* residual);

  void
  route(int layer, const float* x, int32_t* ids, float* scores, float* shared);

  void execute_route(
      int layer,
      const float* x,
      int32_t* ids,
      float* scores,
      float* shared);

  void fill(
      int layer,
      const std::vector<int>& ids,
      const std::vector<ExpertCache::Binding>& bindings);

  void experts(
      int layer,
      const float* x,
      const int32_t* ids,
      const float* scores,
      const float* shared,
      const float* residual,
      float* out,
      int tokens = 128);

  void project(const float* x, float* logits);

  ~PrefillSession();

 private:
  void retain_expert_weights(
      int layer,
      const std::vector<ExpertCache::Entry>& previous,
      const std::vector<ExpertCache::Entry>& retained,
      const std::array<std::vector<int>, 2>& bank_ids);
};
