/*
 * This file is part of LuxiInfer.
 * Copyright (c) 2026 深圳陆兮科技有限公司 (LuxiTech Co., Ltd.)
 * SPDX-License-Identifier: LicenseRef-LuxiTech-NC
 *
 * See LICENSES/LicenseRef-LuxiTech-NC.txt for the full terms.
 * Commercial use requires a separate written license: https://www.luxitech.cn/
 */

#pragma once

#include "state_manager.h"
#include <cstdint>

// Views borrow live decode buffers. Expert payloads are already shared; only
// slot identity and LRU metadata cross the prefill/decode DSO boundary.
struct Qwen35LayerState {
  QuantizedCacheView cache[2];
  int packed_fd[2] = {-1, -1};
  int32_t experts[64];
  uint64_t stamps[64];
};

struct Qwen35SessionState {
  int position = 0, capacity = 0, slots = 0;
  bool append_only = true;
  bool aborted = false;
  Qwen35LayerState layer[40];
};
