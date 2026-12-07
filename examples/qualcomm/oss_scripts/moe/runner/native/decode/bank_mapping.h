/*
 * This file is part of LuxiInfer.
 * Copyright (c) 2026 深圳陆兮科技有限公司 (LuxiTech Co., Ltd.)
 * SPDX-License-Identifier: LicenseRef-LuxiTech-NC
 *
 * See LICENSES/LicenseRef-LuxiTech-NC.txt for the full terms.
 * Commercial use requires a separate written license: https://www.luxitech.cn/
 */

#pragma once
#include <cstdint>
#include "../../../../../custom_op/lowbit/decode/integer_moe.h"

namespace moe::dsp::decode {

struct BankMapping {
  int fd = -1, generation = -1;
  uint8_t* pointer = nullptr;
  unsigned bytes = 0;
};

void prepare_integer_bank(Sync* sync, const int32_t* descriptor);
int release_expert_mappings();

} // namespace moe::dsp::decode
