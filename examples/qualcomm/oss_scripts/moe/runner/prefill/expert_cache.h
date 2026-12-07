/*
 * This file is part of LuxiInfer.
 * Copyright (c) 2026 深圳陆兮科技有限公司 (LuxiTech Co., Ltd.)
 * SPDX-License-Identifier: LicenseRef-LuxiTech-NC
 *
 * See LICENSES/LicenseRef-LuxiTech-NC.txt for the full terms.
 * Commercial use requires a separate written license: https://www.luxitech.cn/
 */

#pragma once

#include <array>
#include <cstdint>
#include <vector>

// 单层专家槽的 LRU 元数据；权重内存由 PrefillSession 管理。
struct ExpertCache {
  struct Entry {
    int expert = -1;
    uint64_t stamp = 0;
  };

  struct Binding {
    int slot;
    bool hit;
  };

  static std::vector<Entry> plan_retention(
      const std::vector<Entry>& previous,
      const std::array<int, 256>& last_use,
      uint64_t stamp_base);

  std::vector<Entry> entries;
  uint64_t clock = 0;

  explicit ExpertCache(int capacity);

  void reset();

  int find(int expert) const;

  // Replay access order without moving payloads after grouped computation.
  void advance(
      const int32_t* ids,
      int tokens,
      int first_token,
      uint64_t stamp_offset = 0);

  std::vector<Binding> prepare(const std::vector<int>& experts);
};
