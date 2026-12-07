/*
 * This file is part of LuxiInfer.
 * Copyright (c) 2026 深圳陆兮科技有限公司 (LuxiTech Co., Ltd.)
 * SPDX-License-Identifier: LicenseRef-LuxiTech-NC
 *
 * See LICENSES/LicenseRef-LuxiTech-NC.txt for the full terms.
 * Commercial use requires a separate written license: https://www.luxitech.cn/
 */

#pragma once
#include "bank_mapping.h"
#include "qurt.h"
#include "qurt_sem.h"

namespace moe::dsp::decode {

// Map the next layer while QNN executes. Two windows bound DSP virtual memory
// without copying weights or changing the ARM expert cache's ownership.
class BankMapper {
  // 仅两个 DSP 虚拟地址窗：当前层占一个，后台线程准备下一层占另一个。
  // schedule/wait 每次只允许一项在途请求，避免覆盖仍在计算的映射。
  int fds[40]{}, bytes = 0, requested = 0, status = 0;
  BankMapping windows[2];
  qurt_sem_t ready, done;
  qurt_thread_t thread{};
  volatile uint32_t stop = 0;
  void* stack = nullptr;
  bool started = false, pending = false;

  static void work(void* opaque);

 public:
  BankMapper();

  int configure(const int* descriptors, int count);

  bool enabled() const {
    return started;
  }

  int wait(int fd, int length, const uint8_t*& pointer, int& layer);

  void schedule(int layer);

  void close();

  ~BankMapper();
};

} // namespace moe::dsp::decode
