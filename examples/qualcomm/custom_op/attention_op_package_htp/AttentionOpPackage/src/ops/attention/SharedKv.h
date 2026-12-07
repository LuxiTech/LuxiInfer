/*
 * This file is part of LuxiInfer.
 * Copyright (c) 2026 深圳陆兮科技有限公司 (LuxiTech Co., Ltd.)
 * SPDX-License-Identifier: LicenseRef-LuxiTech-NC
 *
 * See LICENSES/LicenseRef-LuxiTech-NC.txt for the full terms.
 * Commercial use requires a separate written license: https://www.luxitech.cn/
 */

#pragma once
namespace attention_shared {
// The producer and all readers publish successive phases before reusing a panel.
inline bool arrive(
    attention_hmx::Queue& queue,
    uint32_t* progress,
    unsigned slice,
    unsigned slices,
    unsigned phase) {
  __atomic_store_n(progress + slice, phase, __ATOMIC_RELEASE);
  for (unsigned i = 0; i < slices; ++i) {
    while (__atomic_load_n(progress + i, __ATOMIC_ACQUIRE) < phase) {
      if (__atomic_load_n(&queue.error, __ATOMIC_ACQUIRE))
        return false;
      attention_hmx::pause();
    }
  }
  return !__atomic_load_n(&queue.error, __ATOMIC_ACQUIRE);
}

struct alignas(64) Control {
  uint32_t ready[2], consumed[2][2];
};
// Each reader publishes its own counter after HMX stops accessing the slot.
inline bool available(
    Control& state,
    attention_hmx::Queue& queue,
    unsigned slot,
    unsigned previous) {
  if (!previous)
    return true;
  for (unsigned worker = 0; worker < 2; ++worker) {
    while (__atomic_load_n(&state.consumed[worker][slot], __ATOMIC_ACQUIRE) !=
           previous) {
      if (__atomic_load_n(&queue.error, __ATOMIC_ACQUIRE))
        return false;
      attention_hmx::pause();
    }
  }
  return true;
}
} // namespace attention_shared
