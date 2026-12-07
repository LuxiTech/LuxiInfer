/*
 * This file is part of LuxiInfer.
 * Copyright (c) 2026 深圳陆兮科技有限公司 (LuxiTech Co., Ltd.)
 * SPDX-License-Identifier: LicenseRef-LuxiTech-NC
 *
 * See LICENSES/LicenseRef-LuxiTech-NC.txt for the full terms.
 * Commercial use requires a separate written license: https://www.luxitech.cn/
 */

#pragma once

#include <algorithm>

namespace attention {

// Two-pass attention retains complete score rows until probabilities are known.
// Spare worker VTCM holds the score rows that cannot fit beside a full KV head.
struct PackedKv16HeadPlan {
  unsigned staged_rows = 0;
  unsigned workers = 0;
  unsigned ddr_score_rows = 0;
  unsigned score_stride_rows = 0;

  PackedKv16HeadPlan() = default;

  PackedKv16HeadPlan(
      unsigned workspace_words,
      unsigned worker_vtcm_words,
      unsigned max_workers,
      unsigned rows_per_worker,
      unsigned end,
      unsigned kvheads,
      unsigned dimension,
      unsigned valid) {
    if (!end || !valid || max_workers < 6)
      return;
    const unsigned padded = (end + 63u) & ~63u;
    const unsigned physical = (end + 255u) & ~255u;
    const unsigned head_words = 2 * physical * dimension;
    const unsigned scores = max_workers * rows_per_worker * padded;
    if (workspace_words < head_words ||
        workspace_words >= kvheads * head_words + scores)
      return;
    const unsigned available_rows = (workspace_words - head_words) / padded;
    const auto fit = [&](unsigned score_rows) {
      for (unsigned count = max_workers; count >= 6; --count) {
        if (count < max_workers && !worker_vtcm_words)
          return;
        const unsigned total_rows = count * score_rows;
        const unsigned ddr_rows = std::min(total_rows, available_rows);
        const unsigned remaining_words = (total_rows - ddr_rows) * padded;
        if (remaining_words <= (max_workers - count) * worker_vtcm_words) {
          staged_rows = physical;
          workers = count;
          ddr_score_rows = ddr_rows;
          score_stride_rows = score_rows;
          return;
        }
      }
    };
    fit(rows_per_worker);
    // The full AR block defines the admitted range. A short final block can
    // use more workers since only its valid query rows have scores.
    if (workers && workers < max_workers && valid < rows_per_worker)
      fit(valid);
  }

  bool computes(unsigned slice) const {
    return !staged_rows || slice < workers;
  }
};

struct PackedKv16WindowPlan {
  static constexpr unsigned panel_rows = 512;
  unsigned staged_rows = 0;
  unsigned state_words = 0;
  unsigned query_words = 0;

  PackedKv16WindowPlan() = default;

  PackedKv16WindowPlan(
      unsigned workspace_words,
      unsigned score_words,
      unsigned history,
      unsigned valid,
      unsigned qheads,
      unsigned qrows,
      unsigned kvheads,
      unsigned dimension,
      bool online,
      bool shared_vtcm) {
    if (score_words >= workspace_words || !kvheads || !dimension)
      return;
    const unsigned available = workspace_words - score_words;
    const unsigned alignment = online ? panel_rows : 256;
    const unsigned limit =
        (available / (2 * kvheads * dimension)) & ~(alignment - 1);
    const unsigned physical_rows = (history + valid + 255u) & ~255u;
    const unsigned states = 2 * qheads * qrows * (dimension + 2);
    const unsigned queries = qheads * qrows * dimension;
    if (online && shared_vtcm && physical_rows > limit &&
        states + queries <= available) {
      // K/V live in one VTCM panel. Across panels DDR retains the packed
      // FP16 queries, FP32 running output, maximum and normalizer.
      state_words = states;
      query_words = queries;
    } else {
      staged_rows = std::min(physical_rows, limit);
    }
  }
};

} // namespace attention
