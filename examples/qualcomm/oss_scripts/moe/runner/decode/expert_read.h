/*
 * This file is part of LuxiInfer.
 * Copyright (c) 2026 深圳陆兮科技有限公司 (LuxiTech Co., Ltd.)
 * SPDX-License-Identifier: LicenseRef-LuxiTech-NC
 *
 * See LICENSES/LicenseRef-LuxiTech-NC.txt for the full terms.
 * Commercial use requires a separate written license: https://www.luxitech.cn/
 */

#pragma once
#include <cstddef>
#include <cstdint>

namespace moe::decode {

// 对齐磁盘范围与其中的有效专家 payload；目标槽需保留到读取完成。
struct ExpertRead {
  int fd = -1, error = 0;
  size_t file_offset = 0, read_bytes = 0, prefix = 0, payload_bytes = 0;
  uint8_t* destination = nullptr;
  const uint8_t* cached = nullptr;
  uint8_t* cache_destination = nullptr;
};

} // namespace moe::decode
