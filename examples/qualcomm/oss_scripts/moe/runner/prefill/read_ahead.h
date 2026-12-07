/*
 * This file is part of LuxiInfer.
 * Copyright (c) 2026 深圳陆兮科技有限公司 (LuxiTech Co., Ltd.)
 * SPDX-License-Identifier: LicenseRef-LuxiTech-NC
 *
 * See LICENSES/LicenseRef-LuxiTech-NC.txt for the full terms.
 * Commercial use requires a separate written license: https://www.luxitech.cn/
 */

#pragma once

#include "../expert_bank.h"
#include "expert_cache.h"
#include "expert_readers.h"
#include <algorithm>
#include <array>
#include <cstdlib>
#include <memory>
#include <vector>

class ExpertReadAhead {
  static constexpr int kMaxSlots = 32;
  struct Batch {
    int layer = -1, window = -1;
    std::array<int, 256> lookup{};
    std::array<StagedExpertRead, kMaxSlots> reads;
    std::unique_ptr<void, decltype(&std::free)> storage{nullptr, std::free};
  };
  const size_t stride;
  const int slots;
  // Current-layer copies can still use one bank when the next layer is queued.
  std::array<Batch, 2> batches;
  std::vector<std::vector<int>> ranks;

 public:
  ExpertReadAhead(size_t maximum, unsigned layers, int workers)
      : stride(maximum),
        slots(std::min(2 * workers, kMaxSlots)),
        ranks(layers) {}

  void observe(int layer, const std::array<int, 256>& counts) {
    auto& order = ranks[layer];
    order.clear();
    for (int id = 0; id < 256; ++id)
      if (counts[id])
        order.push_back(id);
    std::stable_sort(order.begin(), order.end(), [&](int a, int b) {
      return counts[a] > counts[b];
    });
  }

  StagedExpertRead* find(int window, int layer, int expert) {
    auto& batch = batches[layer % 2];
    const int slot = batch.lookup[expert];
    if (batch.layer != layer || batch.window != window || slot < 0)
      return nullptr;
    return &batch.reads[slot];
  }

  void schedule(
      int window,
      int layer,
      const moe::ExpertBank& bank,
      const ExpertCache& cache,
      ExpertReaders& readers) {
    if (ranks[layer].empty() || !readers.read_ahead_idle())
      return;
    auto& batch = batches[layer % 2];
    if (!batch.storage) {
      void* buffer = nullptr;
      if (posix_memalign(&buffer, 4096, slots * stride))
        return;
      batch.storage.reset(buffer);
    }
    batch.lookup.fill(-1);
    batch.layer = layer;
    batch.window = window;
    int count = 0;
    for (int id : ranks[layer]) {
      if (cache.find(id) >= 0)
        continue;
      const auto offset = bank.offset(id);
      const auto aligned = offset & ~size_t(4095);
      const auto size = align4096(offset - aligned + bank.length(id));
      const int slot = count++;
      auto* buffer = static_cast<uint8_t*>(batch.storage.get()) + slot * stride;
      batch.reads[slot].prepare(bank.fd, aligned, size, buffer);
      batch.lookup[id] = slot;
      if (count == slots)
        break;
    }
    if (count)
      readers.schedule_read_ahead(batch.reads.data(), count);
  }
};
