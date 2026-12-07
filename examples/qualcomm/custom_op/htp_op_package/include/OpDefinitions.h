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
#include <cstddef>
#include <cstdint>

namespace htp_op_package {
struct Operation {
  const char* name;
  uint32_t inputs;
  uint32_t outputs;
};

inline constexpr Operation operations[] = {
    {"Chunk", 7, 2},
    {"ChunkReserve", 7, 1},
    {"ChunkExecute", 8, 2},
    {"DeltaNetCoreGatedVtcm", 8, 2},
    {"DeltaNetCore", 6, 2},
    {"DeltaNetCoreVtcm", 6, 2},
    {"AttentionValid", 7, 1},
    {"AttentionInitialize", 7, 2},
    {"AttentionExecute", 9, 1},
};

constexpr auto operationNames() {
  std::array<const char*, sizeof(operations) / sizeof(operations[0])> names{};
  for (size_t i = 0; i < names.size(); ++i)
    names[i] = operations[i].name;
  return names;
}
} // namespace htp_op_package
