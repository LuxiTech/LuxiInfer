/*
 * This file is part of LuxiInfer.
 * Copyright (c) 2026 深圳陆兮科技有限公司 (LuxiTech Co., Ltd.)
 * SPDX-License-Identifier: LicenseRef-LuxiTech-NC
 *
 * See LICENSES/LicenseRef-LuxiTech-NC.txt for the full terms.
 * Commercial use requires a separate written license: https://www.luxitech.cn/
 */

#pragma once

// The 512-token softmax tile fits both KV heads in the existing VTCM tensor
// once workers share the operands. Each 32-column V strip is laid out in
// the order used directly by the HMX PV product.
class OnlineKvPanel {
 public:
  static constexpr unsigned worker_bytes = packed_online_worker_bytes;
  static constexpr unsigned tokens = PackedKv16WindowPlan::panel_rows;
  static constexpr unsigned heads = attention_cache::PackedKv16::heads;
  static constexpr unsigned dim = attention_cache::PackedKv16::dimension;
  explicit OnlineKvPanel(uint8_t* work) : work_(work) {}

  uint8_t* key(unsigned head, unsigned offset) const {
    return work_ + worker_start + max_workers * worker_bytes +
        (head * tokens + offset) * dim * 2;
  }

  uint8_t* value(unsigned head, unsigned width, unsigned column) const {
    return key(head + heads, 0) + column * width * 2;
  }

  bool prepare(
      unsigned slice,
      unsigned slices,
      const uint16_t* key_codes,
      const uint16_t* value_codes,
      unsigned start,
      unsigned width,
      const Configuration& config,
      const QHPI_Tensor* const* in,
      DmaDescriptor* desc) const {
    const auto* grids = static_cast<const float*>(qhpi_tensor_raw_data(in[7]));
    const unsigned key_tiles = width / 32;
    const unsigned value_parts = (width + 255) / 256;
    const unsigned jobs = key_tiles + dim / 32 * value_parts;
    for (unsigned job = slice; job < heads * jobs; job += slices) {
      const unsigned head = job / jobs;
      const unsigned tile = job % jobs;
      if (tile < key_tiles) {
        const unsigned offset = tile * 32;
        auto* dst = reinterpret_cast<uint16_t*>(key(head, offset));
        const auto* src =
            key_codes + (head * config.capacity + start + offset) * dim;
        if (start + offset < config.history &&
            !dma_copy(
                reinterpret_cast<uint8_t*>(dst),
                reinterpret_cast<const uint8_t*>(src),
                32 * dim * 2,
                desc))
          return false;
        convert_packed_key<true, true>(
            dst, dst, head, start + offset, 32, config, in[3], grids);
      } else {
        const unsigned col = (tile - key_tiles) / value_parts * 32;
        const unsigned offset = (tile - key_tiles) % value_parts * 256;
        const unsigned count = std::min(256u, width - offset);
        auto* dst =
            reinterpret_cast<uint16_t*>(value(head, width, col)) + offset * 32;
        const auto* src = value_codes +
            attention_cache::PackedKv16::value(
                              config.capacity, head, start + offset, col);
        if (start + offset < config.history &&
            !dma_copy(
                reinterpret_cast<uint8_t*>(dst),
                reinterpret_cast<const uint8_t*>(src),
                count * 32 * 2,
                desc))
          return false;
        convert_packed_value<true, true>(
            dst,
            dst,
            head,
            start + offset,
            count,
            col,
            32,
            config,
            in[5],
            grids);
      }
    }
    return true;
  }

 private:
  uint8_t* work_;
};
