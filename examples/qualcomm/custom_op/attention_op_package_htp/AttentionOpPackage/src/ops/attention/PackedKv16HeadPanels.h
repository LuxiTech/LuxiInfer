/*
 * This file is part of LuxiInfer.
 * Copyright (c) 2026 深圳陆兮科技有限公司 (LuxiTech Co., Ltd.)
 * SPDX-License-Identifier: LicenseRef-LuxiTech-NC
 *
 * See LICENSES/LicenseRef-LuxiTech-NC.txt for the full terms.
 * Commercial use requires a separate written license: https://www.luxitech.cn/
 */

#pragma once

// Two-pass attention needs complete score rows until probabilities are known.
// Stage one KV head after the workers' score slices and reuse both allocations
// for the other head once all readers have finished.
class PackedKv16HeadPanels {
 public:
  PackedKv16HeadPanels(
      const Configuration& config, const QHPI_Tensor* scratch,
      const QHPI_Tensor* vtcm)
      : config_(config) {
    const unsigned end = config.history + config.valid;
    if (!config.packed_kv16 || config.sanitized_logits ||
        config.geometry.queries != 128 || end >= online_threshold)
      return;
    const unsigned vtcm_bytes = qhpi_tensor_shape(vtcm).dims[3] * 2;
    const unsigned worker_words = vtcm_bytes >= worker_start + max_workers * per_worker
        ? per_worker / sizeof(uint16_t) : 0;
    plan = PackedKv16HeadPlan(
        qhpi_tensor_shape(scratch).dims[3], worker_words, max_workers, rows, end,
        config.geometry.kv_heads, dim, config.valid);
    if (plan.staged_rows)
      key_ = static_cast<uint16_t*>(qhpi_tensor_raw_data(scratch)) +
          plan.ddr_score_rows * ((end + 63) & ~63u);
  }

  PackedKv16HeadPlan plan;

  const uint8_t* key(unsigned start) const {
    return reinterpret_cast<const uint8_t*>(key_ + start * dim);
  }

  void prepare(
      unsigned head, unsigned slice, unsigned slices,
      const uint16_t* key, const uint16_t* value, const QHPI_Tensor* new_key,
      const QHPI_Tensor* new_value, const float* grids) const {
    const unsigned blocks = plan.staged_rows / 256;
    const unsigned first = (blocks * slice / slices) * 256;
    const unsigned end = (blocks * (slice + 1) / slices) * 256;
    if (end == first)
      return;
    for (unsigned plane = 0; plane < 2; ++plane) {
      const auto* src = (plane ? value : key) + (head * config_.capacity + first) * dim;
      auto* dst = key_ + (plane * plan.staged_rows + first) * dim;
      stage_packed_kv16_plane(
          dst, src, head, plane, first, end, config_, new_key, new_value, grids);
    }
  }

  void start_value(
      uint8_t* dst, unsigned start, unsigned count, unsigned column,
      unsigned columns, DmaDescriptor* desc) const {
    const auto* value =
        reinterpret_cast<const uint8_t*>(key_ + plan.staged_rows * dim);
    start_packed_kv16_value(
        dst, value, plan.staged_rows, 0, start, count, column, columns, desc);
  }

 private:
  static constexpr unsigned dim = attention_cache::PackedKv16::dimension;
  const Configuration& config_;
  uint16_t* key_ = nullptr;
};
