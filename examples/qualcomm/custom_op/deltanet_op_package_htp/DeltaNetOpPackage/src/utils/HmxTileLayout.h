/*
 * This file is part of LuxiInfer.
 * Copyright (c) 2026 深圳陆兮科技有限公司 (LuxiTech Co., Ltd.)
 * SPDX-License-Identifier: LicenseRef-LuxiTech-NC
 *
 * See LICENSES/LicenseRef-LuxiTech-NC.txt for the full terms.
 * Commercial use requires a separate written license: https://www.luxitech.cn/
 */

#pragma once
#include "HvxUtils.h"

namespace hmx_tile {
// 将行主序 FP16 矩阵重排为 32x32 HMX tile，块内相邻两行交错存放。
// Column=false 按 tile 行排列，true 按 tile 列排列；矩阵的逻辑行列不变。
// 要求 rows 为 32 的倍数、columns 为 64 的倍数，target 由调用方预先分配。
template <bool Column>
inline void pack(
    const uint16_t* source,
    uint16_t* target,
    unsigned rows,
    unsigned columns) {
  for (unsigned r = 0; r < rows; r += 2)
    for (unsigned c = 0; c < columns; c += 64) {
      // 两行各读取 64 个元素，按 a0,b0,a1,b1,... 交错。
      // 低/高向量分别对应左/右 32 列，写入逻辑上相邻的两个 tile。
      const auto pair = Q6_W_vshuff_VVR(
          vmemu(source + (r + 1) * columns + c),
          vmemu(source + r * columns + c),
          -2);
      // 偏移以 uint16_t 元素计数：每个 tile 1024 个元素，每对行 64 个元素。
      const unsigned at = Column
          ? (c / 32) * rows * 32 + (r / 2) * 64
          : (r / 32) * columns * 32 + (c / 32) * 1024 + (r % 32 / 2) * 64;
      vmemu(target + at) = Q6_V_lo_W(pair);
      vmemu(target + at + (Column ? rows * 32 : 1024)) = Q6_V_hi_W(pair);
    }
}

// 将按 tile 行排列、块内两行交错的 FP16 矩阵还原为行主序，对应 pack<false>。
// 要求 rows 为 32 的倍数、columns 为 64 的倍数，target 由调用方预先分配。
inline void unpack(
    const uint16_t* source,
    uint16_t* target,
    unsigned rows,
    unsigned columns) {
  for (unsigned r = 0; r < rows; r += 32)
    for (unsigned i = 0; i < 32; i += 2)
      for (unsigned c = 0; c < columns; c += 64) {
        // r 是当前块行的起始行，i 是块内行偏移；at 以 uint16_t 元素计数。
        const unsigned at =
            (r / 32) * columns * 32 + (c / 32) * 1024 + (i / 2) * 64;
        // 从左右相邻 tile 读取交错数据，按 16 位元素拆分为两行各 64 个元素。
        const auto pair =
            Q6_W_vdeal_VVR(vmemu(source + at + 1024), vmemu(source + at), -2);
        // 低/高向量分别还原第 r+i 行和第 r+i+1 行。
        vmemu(target + (r + i) * columns + c) = Q6_V_lo_W(pair);
        vmemu(target + (r + i + 1) * columns + c) = Q6_V_hi_W(pair);
      }
}
} // namespace hmx_tile
