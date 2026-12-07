/*
 * This file is part of LuxiInfer.
 * Copyright (c) 2026 深圳陆兮科技有限公司 (LuxiTech Co., Ltd.)
 * SPDX-License-Identifier: LicenseRef-LuxiTech-NC
 *
 * See LICENSES/LicenseRef-LuxiTech-NC.txt for the full terms.
 * Commercial use requires a separate written license: https://www.luxitech.cn/
 */

#include "expert_cache.h"

#include <algorithm>
#include <array>
#include <stdexcept>

ExpertCache::ExpertCache(int capacity) : entries(capacity) {}

void ExpertCache::reset() {
  std::fill(entries.begin(), entries.end(), Entry{});
  clock = 0;
}

int ExpertCache::find(int expert) const {
  for (size_t slot = 0; slot < entries.size(); slot++)
    if (entries[slot].expert == expert)
      return slot;
  return -1;
}

std::vector<ExpertCache::Entry> ExpertCache::plan_retention(
    const std::vector<Entry>& previous,
    const std::array<int, 256>& last_use,
    uint64_t stamp_base) {
  std::array<uint64_t, 256> stamps{};
  std::vector<int> recent;
  std::vector<Entry> slots(previous.size());
  std::array<int, 256> old_slots;
  old_slots.fill(-1);
  for (size_t slot = 0; slot < previous.size(); ++slot) {
    const auto& entry = previous[slot];
    if (entry.expert >= 0) {
      old_slots[entry.expert] = static_cast<int>(slot);
      stamps[entry.expert] = entry.stamp;
    }
  }
  for (int expert = 0; expert < 256; ++expert) {
    if (last_use[expert] >= 0)
      stamps[expert] = stamp_base + last_use[expert] + 1;
    if (old_slots[expert] >= 0 || last_use[expert] >= 0)
      recent.push_back(expert);
  }
  std::sort(recent.begin(), recent.end(), [&](int a, int b) {
    return stamps[a] > stamps[b];
  });

  const size_t keep = std::min(previous.size(), recent.size());
  for (size_t i = 0; i < keep; ++i) {
    const int expert = recent[i];
    if (old_slots[expert] >= 0)
      slots[old_slots[expert]] = {expert, stamps[expert]};
  }
  size_t free_slot = 0;
  for (size_t i = 0; i < keep; ++i) {
    const int expert = recent[i];
    if (old_slots[expert] >= 0)
      continue;
    while (slots[free_slot].expert >= 0)
      ++free_slot;
    slots[free_slot++] = {expert, stamps[expert]};
  }
  return slots;
}

void ExpertCache::advance(
    const int32_t* ids,
    int tokens,
    int first_token,
    uint64_t stamp_offset) {
  std::array<int, 256> last_use;
  last_use.fill(-1);
  for (int i = 0; i < tokens * 8; ++i) {
    const int expert = ids[i];
    if (expert < 0 || expert >= 256)
      throw std::runtime_error("LRU route ID");
    last_use[expert] = i;
  }
  const uint64_t stamp_base = stamp_offset + uint64_t(first_token) * 8;
  entries = plan_retention(entries, last_use, stamp_base);
  clock = stamp_base + uint64_t(tokens) * 8;
}

std::vector<ExpertCache::Binding> ExpertCache::prepare(
    const std::vector<int>& experts) {
  if (experts.size() > entries.size())
    throw std::runtime_error("expert cache batch exceeds capacity");
  std::vector<Binding> result(experts.size(), {-1, false});
  std::vector<bool> pinned(entries.size());
  // 先保护本批所有命中，再为缺失专家挑槽，防止覆盖稍后仍要计算的命中权重。
  for (size_t i = 0; i < experts.size(); i++) {
    int slot = find(experts[i]);
    if (slot < 0)
      continue;
    if (pinned[slot])
      throw std::runtime_error("duplicate expert in cache batch");
    result[i] = {slot, true};
    pinned[slot] = true;
    entries[slot].stamp = ++clock;
  }
  // pinned 只在当前批有效；未受保护的最旧槽才能被替换。
  for (size_t i = 0; i < experts.size(); i++)
    if (result[i].slot < 0) {
      int victim = -1;
      for (size_t slot = 0; slot < entries.size(); slot++)
        if (!pinned[slot] &&
            (victim < 0 || entries[slot].stamp < entries[victim].stamp))
          victim = slot;
      if (victim < 0)
        throw std::runtime_error("no unpinned expert cache slot");
      result[i] = {victim, false};
      pinned[victim] = true;
      entries[victim] = {experts[i], ++clock};
    }
  return result;
}
