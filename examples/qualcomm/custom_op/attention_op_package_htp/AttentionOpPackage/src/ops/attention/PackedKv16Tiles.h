/*
 * This file is part of LuxiInfer.
 * Copyright (c) 2026 深圳陆兮科技有限公司 (LuxiTech Co., Ltd.)
 * SPDX-License-Identifier: LicenseRef-LuxiTech-NC
 *
 * See LICENSES/LicenseRef-LuxiTech-NC.txt for the full terms.
 * Commercial use requires a separate written license: https://www.luxitech.cn/
 */

#pragma once

// Both canonical KV and the staging tiles use aligned pairs of HMX lanes.
// Widening subtraction keeps the full signed difference of two UINT16 codes.
static void packed_codes_to_half(
    uint16_t* dst,
    const uint16_t* src,
    unsigned count,
    QHPI_Quant_Parameters q) {
  const auto zero = Q6_Vh_vsplat_R(q.zero_offset);
  const auto scale = hvxSplatF32(q.stepsize);
  for (unsigned i = 0; i < count; i += 64) {
    const auto code = *reinterpret_cast<const HVX_Vector*>(src + i);
    *reinterpret_cast<HVX_Vector*>(dst + i) =
        op_utils::hvxDequantizeU16ToF16(code, zero, scale);
  }
}

#include "PackedKv16Projection.h"

static void start_packed_kv16_value(
    uint8_t* dst, const uint8_t* stored, unsigned capacity, unsigned head,
    unsigned start, unsigned count, unsigned column, unsigned columns,
    DmaDescriptor* descriptors) {
  using Packed = attention_cache::PackedKv16;
  const auto source = [&](unsigned row, unsigned col) {
    return stored + Packed::value(capacity, head, row, col) * 2;
  };
  if (count == Packed::value_rows) {
    dma_start(dst, source(start, column), count * columns * 2, descriptors);
    return;
  }
  unsigned ndesc = 0;
  for (unsigned col = 0; col < columns; col += 32) {
    for (unsigned part = 0; part < count; part += Packed::value_rows) {
      const unsigned width = std::min(Packed::value_rows, count - part);
      auto& desc = descriptors[ndesc++];
      desc.next = descriptors + ndesc;
      desc.control = width * 64 | (1u << 28) | (1u << 29);
      desc.source = source(start + part, column + col);
      desc.destination = dst + (col * count + part * 32) * 2;
    }
  }
  descriptors[ndesc - 1].next = nullptr;
  dma_start(descriptors);
}

static void stage_packed_kv16_plane(
    uint16_t* dst, const uint16_t* src, unsigned head, bool value,
    unsigned first, unsigned end, const Configuration& config,
    const QHPI_Tensor* new_key, const QHPI_Tensor* new_value,
    const float* grids) {
  constexpr unsigned dim = attention_cache::PackedKv16::dimension;
  const unsigned count = (end - first) * dim;
  const unsigned past = std::clamp(config.history & ~255u, first, end);
  const unsigned q = value ? 11 : 9;
  // The CPU writes the source. The HMX tile DMA bypasses DSP data caches.
  invalidate(src, 0, count);
  packed_codes_to_half(
      dst, src, (past - first) * dim, {int(grids[q + 1]), grids[q]});
  for (unsigned i = past; i < end; i += 256)
    packed_kv16_projection_panel(
        dst + (i - first) * dim, src + (i - first) * dim, head, value, i,
        config, new_key, new_value, grids);
  qurt_mem_cache_clean(
      uintptr_t(dst), count * sizeof(*dst), QURT_MEM_CACHE_FLUSH, QURT_MEM_DCACHE);
}

// A short invocation shares converted K/V in the existing score scratch.
// A longer online invocation consumes shared VTCM panels and uses this
// scratch for the packed queries, running output and softmax statistics.
constexpr unsigned packed_online_bias_offset = 100352;
static_assert(packed_online_bias_offset % 2048 == 0);
constexpr unsigned packed_online_worker_bytes = packed_online_bias_offset + 2048;
constexpr unsigned packed_online_vtcm_bytes = worker_start +
    max_workers * packed_online_worker_bytes +
    2 * attention_cache::PackedKv16::heads * PackedKv16WindowPlan::panel_rows *
        attention_cache::PackedKv16::dimension * sizeof(uint16_t);
static_assert(packed_online_vtcm_bytes <= worker_start + max_workers * per_worker);

class PackedKv16Workspace {
 public:
  PackedKv16Workspace(
      const Configuration& config,
      const QHPI_Tensor* workspace,
      const QHPI_Tensor* vtcm)
      : config_(config) {
    if (!config.packed_kv16 || config.geometry.queries == 1)
      return;
    const unsigned keys = config.history + config.valid;
    const bool online = config.sanitized_logits || keys >= online_threshold;
    const unsigned score_words =
        online ? 0 : max_workers * rows * ((keys + 63) & ~63u);
    const unsigned scratch_words = qhpi_tensor_shape(workspace).dims[3];
    const PackedKv16WindowPlan plan(
        scratch_words, score_words,
        config.history, config.valid, config.geometry.heads,
        config.geometry.queries, heads, dim,
        online, qhpi_tensor_shape(vtcm).dims[3] * 2 >= packed_online_vtcm_bytes);
    auto* scratch = static_cast<uint16_t*>(qhpi_tensor_raw_data(workspace));
    if (plan.state_words) {
      query_ = scratch + score_words;
      state_ = reinterpret_cast<float*>(query_ + plan.query_words);
      rolling_lines_ = (plan.query_words + plan.state_words) / 64;
    }
    staged_rows_ = plan.staged_rows;
    if (staged_rows_)
      panels_ = scratch + score_words;
  }

  float* row_state(unsigned head, unsigned begin) const {
    return state_ + (head * config_.geometry.queries + begin) * (dim + 2);
  }

  uint8_t* packed_query(unsigned head, unsigned begin) const {
    return reinterpret_cast<uint8_t*>(
        query_ + (head * config_.geometry.queries + begin) * dim);
  }

  bool windowed() const {
    return state_ != nullptr;
  }

  void prepare(
      unsigned slice,
      unsigned slices,
      const uint16_t* key,
      const uint16_t* value,
      const QHPI_Tensor* new_key,
      const QHPI_Tensor* new_value,
      const float* grids) const {
    if (state_) {
      // Prior score writes are cached. The panel loop writes its accumulators
      // by DMA, so discard old lines before transferring scratch ownership.
      const unsigned first_line = rolling_lines_ * slice / slices;
      const unsigned end_line = rolling_lines_ * (slice + 1) / slices;
      invalidate(reinterpret_cast<uint8_t*>(query_), first_line * 128,
                 (end_line - first_line) * 128);
      return;
    }
    if (!staged_rows_)
      return;
    const unsigned blocks = staged_rows_ / 256;
    const unsigned first = subblock(slice, blocks, slices);
    const unsigned end = subblock(slice + 1, blocks, slices);
    if (first == end)
      return;
    for (unsigned plane = 0; plane < 2 * heads; ++plane) {
      const unsigned head = plane % heads;
      const bool is_value = plane >= heads;
      const auto* src = (is_value ? value : key) +
          (head * config_.capacity + first) * dim;
      auto* dst = panels_ + (plane * staged_rows_ + first) * dim;
      stage_packed_kv16_plane(
          dst, src, head, is_value, first, end, config_,
          new_key, new_value, grids);
    }
  }

  bool contains(unsigned start) const {
    return start < staged_rows_;
  }

  const uint8_t* keys(
      const uint8_t* original,
      unsigned capacity,
      unsigned head,
      unsigned start,
      unsigned dimension) const {
    if (contains(start))
      return reinterpret_cast<const uint8_t*>(
          panels_ + (head * staged_rows_ + start) * dim);
    return original + (head * capacity + start) * dimension * 2;
  }

  const uint8_t* values(
      const uint8_t* original,
      unsigned& capacity,
      unsigned start) const {
    if (!contains(start))
      return original;
    capacity = staged_rows_;
    return reinterpret_cast<const uint8_t*>(panels_ + heads * staged_rows_ * dim);
  }

 private:
  static unsigned subblock(unsigned slice, unsigned blocks, unsigned slices) {
    return (slice * blocks / slices) * 256;
  }

  static constexpr unsigned heads = attention_cache::PackedKv16::heads;
  static constexpr unsigned dim = attention_cache::PackedKv16::dimension;
  const Configuration& config_;
  uint16_t* panels_ = nullptr;
  uint16_t* query_ = nullptr;
  float* state_ = nullptr;
  unsigned rolling_lines_ = 0;
  unsigned staged_rows_ = 0;
};

class PackedKv16Tiles {
 public:
  PackedKv16Tiles(const Configuration& config, const QHPI_Tensor* const* in)
      : workspace(config, in[8], in[0]), config_(config), in_(in) {}

  const PackedKv16Workspace workspace;

  const uint8_t* values() const {
    return reinterpret_cast<const uint8_t*>(cache_pointer(
        static_cast<const int32_t*>(qhpi_tensor_raw_data(in_[4]))));
  }

  // The stored UINT16 codes already have the HMX lane order. Convert the
  // historical span in place and insert this call's projections and padding.
  void key_ready(uint8_t* dst, unsigned head, unsigned start, unsigned count)
      const {
    if (!workspace.contains(start)) {
      auto* tile = reinterpret_cast<uint16_t*>(dst);
      convert_packed_key<true>(tile, tile, head, start, count, config_, in_[3], grids());
    }
  }

  void start_value(
      uint8_t* dst,
      const uint8_t* stored,
      unsigned head,
      unsigned start,
      unsigned count,
      unsigned column,
      unsigned columns,
      DmaDescriptor* descriptors) const {
    unsigned capacity = config_.capacity;
    stored = workspace.values(stored, capacity, start);
    start_packed_kv16_value(
        dst, stored, capacity, head, start, count, column, columns, descriptors);
  }

  void value_ready(
      uint8_t* dst,
      unsigned head,
      unsigned start,
      unsigned count,
      unsigned column,
      unsigned columns) const {
    if (!workspace.contains(start)) {
      auto* tile = reinterpret_cast<uint16_t*>(dst);
      convert_packed_value<true>(
          tile, tile, head, start, count, column, columns, config_, in_[5], grids());
    }
  }

  void short_rows(
      const uint16_t* key,
      const uint16_t* value,
      uint16_t* key_rows,
      uint16_t* value_rows) const {
    const auto* meta = grids();
    const QHPI_Quant_Parameters old_key{int(meta[10]), meta[9]};
    const QHPI_Quant_Parameters old_value{int(meta[12]), meta[11]};
    const auto new_key = qhpi_tensor_quant_parameters(in_[3]);
    const auto new_value = qhpi_tensor_quant_parameters(in_[5]);
    for (unsigned head = 0; head < Packed::heads; ++head) {
      if (config_.history) {
        invalidate(
            key + Packed::key(config_.capacity, head, 0, 0), 0, 32 * dim);
        for (unsigned col = 0; col < dim; col += 32) {
          invalidate(
              value + Packed::value(config_.capacity, head, 0, col),
              0,
              ((config_.history + 1) & ~1u) * 32);
        }
      }
      for (unsigned token = 0; token < config_.history; ++token) {
        alignas(128) uint16_t k[dim], v[dim];
        for (unsigned lane = 0; lane < dim; ++lane) {
          k[lane] = key[Packed::key(config_.capacity, head, token, lane)];
          v[lane] = value[Packed::value(config_.capacity, head, token, lane)];
        }
        const unsigned offset = (head * short_key_limit + token) * dim;
        to_half(key_rows + offset, k, dim, old_key);
        to_half(value_rows + offset, v, dim, old_value);
      }
      const unsigned offset = (head * short_key_limit + config_.history) * dim;
      to_half(key_rows + offset, codes(3) + head * dim, dim, new_key);
      to_half(value_rows + offset, codes(5) + head * dim, dim, new_value);
    }
  }

 private:
  using Packed = attention_cache::PackedKv16;
  static constexpr unsigned dim = Packed::dimension;

  const float* grids() const {
    return static_cast<const float*>(qhpi_tensor_raw_data(in_[7]));
  }

  const uint16_t* codes(unsigned index) const {
    return static_cast<const uint16_t*>(qhpi_tensor_raw_data(in_[index]));
  }

  const Configuration& config_;
  const QHPI_Tensor* const* in_;
};
