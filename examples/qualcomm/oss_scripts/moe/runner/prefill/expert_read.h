/*
 * This file is part of LuxiInfer.
 * Copyright (c) 2026 深圳陆兮科技有限公司 (LuxiTech Co., Ltd.)
 * SPDX-License-Identifier: LicenseRef-LuxiTech-NC
 *
 * See LICENSES/LicenseRef-LuxiTech-NC.txt for the full terms.
 * Commercial use requires a separate written license: https://www.luxitech.cn/
 */

#pragma once
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <mutex>

// Both the read-ahead queue and a real Router request may reach this read.
// Whichever arrives first fills its aligned buffer exactly once.
class StagedExpertRead {
  std::mutex mutex;
  int fd = -1, error = 0;
  size_t offset = 0, size = 0;
  uint8_t* buffer = nullptr;
  std::atomic<bool> loaded{false};

 public:
  void prepare(int file, size_t begin, size_t bytes, uint8_t* destination);
  const uint8_t* load();
};

// 对齐磁盘范围与其中的有效专家 payload；目标槽需保留到读取完成。
struct ExpertRead {
  int fd = -1, error = 0;
  size_t file_offset = 0, read_bytes = 0, prefix = 0, payload_bytes = 0;
  uint8_t* destination = nullptr;
  const uint8_t* cached = nullptr;
  uint8_t* cache_destination = nullptr;
  uint32_t* completion = nullptr;
  StagedExpertRead* staged = nullptr;
};
