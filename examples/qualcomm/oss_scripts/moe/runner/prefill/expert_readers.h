/*
 * This file is part of LuxiInfer.
 * Copyright (c) 2026 深圳陆兮科技有限公司 (LuxiTech Co., Ltd.)
 * SPDX-License-Identifier: LicenseRef-LuxiTech-NC
 *
 * See LICENSES/LicenseRef-LuxiTech-NC.txt for the full terms.
 * Commercial use requires a separate written license: https://www.luxitech.cn/
 */

#pragma once

#include "expert_read.h"
#include "../runtime_utils.h"
#include <vector>
#include <cerrno>
#include <condition_variable>
#include <mutex>
#include <thread>

// read_bytes/file_offset 是 O_DIRECT 对齐范围；prefix/payload_bytes
// 描述其中的专家。 cached 指向已经读入的权重。

// 固定线程池读取一个批次。start 借用 requests，调用者须保留它直到 finish 返回。
class ExpertReaders {
  std::vector<std::thread> threads;
  std::vector<void*> staging;
  std::mutex mutex;
  std::condition_variable changed;
  int next = 0;
  ExpertRead* requests = nullptr;
  int count = 0, epoch = 0, finished = 0;
  StagedExpertRead* ahead = nullptr;
  int ahead_next = 0, ahead_count = 0, ahead_done = 0;
  bool stopping = false, pending = false, sealed = true;
  static void perform(ExpertRead& request, void* buffer);

  void worker(int index);
  void finish_read_ahead();

 public:
  explicit ExpertReaders(int workers, size_t maximum);

  int worker_count() const {
    return static_cast<int>(threads.size());
  }

  void stop();

  ~ExpertReaders();

  void start(ExpertRead* jobs, int size, bool growable = false);

  // Appended records must be initialized in the original, stable allocation
  // before extend publishes the new count to workers.
  void extend(int size);

  void seal();

  void finish();

  void drain();

  bool read_ahead_idle();
  // Borrow jobs until read_ahead_idle() or drain(). Workers exhaust published
  // demand before taking a read-ahead job.
  void schedule_read_ahead(StagedExpertRead* jobs, int size);

  void read(ExpertRead* jobs, int size);
};
