/*
 * This file is part of LuxiInfer.
 * Copyright (c) 2026 深圳陆兮科技有限公司 (LuxiTech Co., Ltd.)
 * SPDX-License-Identifier: LicenseRef-LuxiTech-NC
 *
 * See LICENSES/LicenseRef-LuxiTech-NC.txt for the full terms.
 * Commercial use requires a separate written license: https://www.luxitech.cn/
 */

#pragma once
static HVX_Vector pack_integer_weight(
    const uint16_t* source,
    uint8_t* target,
    unsigned k,
    uint8_t* target_hi = nullptr) {
  if (!target_hi)
    target_hi = target + k * 32;
  auto sum = Q6_V_vzero();
  for (unsigned i = 0; i < k; i += 4) {
    auto v0 = *reinterpret_cast<const HVX_Vector*>(source + i * 64);
    auto v1 = *reinterpret_cast<const HVX_Vector*>(source + (i + 1) * 64);
    auto v2 = *reinterpret_cast<const HVX_Vector*>(source + (i + 2) * 64);
    auto v3 = *reinterpret_cast<const HVX_Vector*>(source + (i + 3) * 64);
    sum = Q6_Vh_vadd_VhVh(
        sum, Q6_Vh_vadd_VhVh(Q6_Vh_vadd_VhVh(v0, v1), Q6_Vh_vadd_VhVh(v2, v3)));
    auto p01 = Q6_W_vshuff_VVR(v1, v0, -2), p23 = Q6_W_vshuff_VVR(v3, v2, -2);
    auto b01 = Q6_Vb_vpacke_VhVh(Q6_V_hi_W(p01), Q6_V_lo_W(p01));
    auto b23 = Q6_Vb_vpacke_VhVh(Q6_V_hi_W(p23), Q6_V_lo_W(p23));
    auto result = Q6_W_vshuff_VVR(b23, b01, -2);
    const unsigned offset = (i / 32) * 1024 + (i % 32 / 4) * 128;
    *reinterpret_cast<HVX_Vector*>(target + offset) =
        Q6_V_vxor_VV(Q6_V_lo_W(result), Q6_V_vsplat_R(0x80808080));
    *reinterpret_cast<HVX_Vector*>(target_hi + offset) =
        Q6_V_vxor_VV(Q6_V_hi_W(result), Q6_V_vsplat_R(0x80808080));
  }
  return sum;
}

static void append_compact_prefill(
    const PackedKv8& packed,
    uint16_t* stage,
    unsigned kv,
    unsigned history,
    unsigned end,
    unsigned qrows,
    const uint8_t* nk,
    const uint8_t* nv) {
  const unsigned dim = packed.dimension;
  const auto* new_keys = nk + kv * dim * qrows;
  const auto* new_values = nv + kv * dim * qrows;
  for (unsigned row = history; row < end; row += 64) {
    for (unsigned d = 0; d < dim; ++d) {
      *reinterpret_cast<HVX_Vector*>(stage + d * 64) =
          attention_fixed::load_codes64(new_keys + d * qrows, row - history);
    }
    auto sum = pack_integer_weight(stage, packed.key_panel(kv, row), dim);
    *reinterpret_cast<HVX_Vector*>(packed.key_sums + kv * packed.rows + row) =
        sum;
  }
  for (unsigned row = history; row < end;) {
    const unsigned count = std::min(end - row, 256u - row % 256);
    for (unsigned col = 0; col < dim; col += 64) {
      for (unsigned t = 0; t < count; ++t) {
        *reinterpret_cast<HVX_Vector*>(stage + t * 64) =
            attention_fixed::load_codes64(
                new_values + (row - history + t) * dim, col);
      }
      pack_integer_weight(
          stage,
          packed.value_column(kv, row, col, 0),
          count,
          packed.value_column(kv, row, col + 32, 0));
    }
    row += count;
  }
}

static uint32_t initialize_integer(
    QHPI_RuntimeHandle* handle,
    uint32_t no,
    QHPI_Tensor** out,
    uint32_t ni,
    const QHPI_Tensor* const* in,
    const Configuration* supplied_config = nullptr,
    CacheMappings::Slot* supplied_cache = nullptr) {
  if (no != 2 || ni != 7)
    return QHPI_ERROR_FATAL;
  Configuration parsed{};
  const auto& config = supplied_config ? *supplied_config : parsed;
  if ((!supplied_config && !configuration(ni, in, parsed)) || !config.fast())
    return QHPI_UNSUPPORTED;
  const unsigned slice = qhpi_slice_number(handle),
                 slices = qhpi_num_slices(handle);
  if (!slices || slices > max_workers || slice >= slices)
    return QHPI_UNSUPPORTED;
  const auto shape = qhpi_tensor_shape(in[0]);
  const unsigned qrows = shape.dims[2],
                 kvheads = qhpi_tensor_shape(in[2]).dims[1],
                 dimension = shape.dims[3], capacity = config.capacity;
  if (!((dimension == 256 && shape.dims[1] == kvheads * 4) ||
        (dimension == 128 && shape.dims[1] == kvheads * 2)))
    return QHPI_UNSUPPORTED;
  const unsigned kv_rows = attention_cache::packed_rows(capacity),
                 kv_bytes = kvheads * kv_rows * dimension * 2;
  auto* work = static_cast<uint8_t*>(qhpi_tensor_raw_data(out[0]));
  if (!slice) {
    for (unsigned i = 0; i < header / 128; ++i)
      reinterpret_cast<HVX_Vector*>(work)[i] = Q6_V_vzero();
    __atomic_store_n(
        reinterpret_cast<uint32_t*>(work + integer_mode_offset),
        1u,
        __ATOMIC_RELEASE);
    __atomic_store_n(
        &reinterpret_cast<attention_hmx::Queue*>(work)->workers,
        slices,
        __ATOMIC_RELEASE);
  }
  const auto* lengths =
      static_cast<const int32_t*>(qhpi_tensor_raw_data(in[5]));
  const unsigned history = lengths[2], first = lengths[1], valid = lengths[0],
                 keys = history + valid, padded = (keys + 63) & ~63u;
  const auto* meta = static_cast<const float*>(qhpi_tensor_raw_data(in[6]));
  const auto* fd = static_cast<const int32_t*>(qhpi_tensor_raw_data(in[1]));
  auto* key = config.compact_kv8 ? nullptr
      : supplied_cache ? reinterpret_cast<uint8_t*>(supplied_cache->p)
                       : reinterpret_cast<uint8_t*>(cache_pointer(fd, 2 * kv_bytes));
  auto* cached =
      supplied_cache ? supplied_cache : packed_cache(fd[0], kv_bytes);
  if ((!key && !config.compact_kv8) || !cached)
    return QHPI_ERROR_FATAL;
  const auto* nk = static_cast<const uint8_t*>(qhpi_tensor_raw_data(in[2]));
  const auto* nv = static_cast<const uint8_t*>(qhpi_tensor_raw_data(in[4]));
  auto kq = qhpi_tensor_quant_parameters(in[2]),
       vq = qhpi_tensor_quant_parameters(in[4]);
  if (kq.stepsize != meta[9] || kq.zero_offset != int(meta[10]) ||
      vq.stepsize != meta[11] || vq.zero_offset != int(meta[12]))
    return QHPI_UNSUPPORTED;
  if (config.compact_kv8) {
    const PackedKv8 packed(cached->packed, kvheads, kv_rows, dimension, true);
    const unsigned end = history + valid;
    const unsigned first_key = history & ~31u;
    const unsigned end_panel = (end + 31) & ~31u;
    const unsigned key_bytes = (end_panel - first_key) * dimension;
    const bool vector_append = history % 64 == 0 && valid % 64 == 0;
    const unsigned scratch_stride =
        ((qhpi_tensor_shape(out[0]).dims[3] * 2 - worker_start) / slices) &
        ~127u;
    auto* stage = reinterpret_cast<uint16_t*>(
        work + worker_start + slice * scratch_stride);
    for (unsigned kv = slice; kv < kvheads; kv += slices) {
      auto* first_panel = packed.key_panel(kv, first_key);
      auto* sums = packed.key_sums + kv * kv_rows;
      const unsigned first_sum =
          cached->coherent_epoch == uint32_t(fd[2]) ? history : 0;
      invalidate(sums, first_sum, end - first_sum);
      if (vector_append) {
        append_compact_prefill(packed, stage, kv, history, end, qrows, nk, nv);
      } else {
        invalidate(first_panel, 0, key_bytes);
        sync_compact_values(
            packed, kv, first_key, end_panel, QURT_MEM_CACHE_INVALIDATE);
        packed.append(kv, history, valid, qrows, nk, nv);
      }
      qurt_mem_cache_clean(
          uintptr_t(first_panel), key_bytes,
          QURT_MEM_CACHE_FLUSH, QURT_MEM_DCACHE);
      qurt_mem_cache_clean(
          uintptr_t(sums + (history & ~63u)),
          (((end + 63) & ~63u) - (history & ~63u)) * sizeof(uint16_t),
          QURT_MEM_CACHE_FLUSH, QURT_MEM_DCACHE);
      sync_compact_values(packed, kv, first_key, end_panel, QURT_MEM_CACHE_FLUSH);
    }
    return QHPI_SUCCESS;
  }
  const bool incremental = cached->can_append(fd, first, history, true);
  const PackedKv8 packed(cached->packed, kvheads, kv_rows, dimension);
  auto* sums = packed.key_sums;
  if (incremental && qrows == 1 && valid == 1 && history % 64) {
    for (unsigned kv = slice; kv < kvheads; kv += slices) {
      const unsigned column = history % 64;
      auto* panel = packed.key_panel(kv, history & ~63u);
      alignas(128) uint32_t words[64];
      auto sum = Q6_V_vzero();
      for (unsigned d = 0; d < dimension; d += 128) {
        const auto codes = vmemu(nk + kv * dimension + d);
        vmemu(words + d / 4) = Q6_V_vxor_VV(codes, Q6_V_vsplat_R(0x80808080));
        sum = Q6_Vw_vadd_VwVw(sum, Q6_Vuw_vrmpy_VubRub(codes, 0x01010101));
      }
      for (unsigned shift = 64; shift >= 4; shift /= 2)
        sum = Q6_Vw_vadd_VwVw(sum, Q6_V_vror_VR(sum, shift));
      for (unsigned d = 0; d < dimension; d += 4)
        *reinterpret_cast<uint32_t*>(
            panel + (column / 32) * dimension * 32 + (d / 32) * 1024 +
            (d % 32 / 4) * 128 + (column % 32) * 4) = words[d / 4];
      sums[kv * kv_rows + history] = Q6_R_vextract_VR(sum, 0);
    }
    const unsigned row = history % 256;
    const unsigned width = std::min(256u, padded - history / 256 * 256);
    const auto byte_mask =
        Q6_Q_vcmp_eq_VbVb(Q6_V_vsplat_R(0x03020100), Q6_Vb_vsplat_R(row % 4));
    const unsigned column_blocks = dimension / 64;
    auto append_value = [&](unsigned kv, unsigned col) {
      const auto bytes =
          attention_fixed::load_codes64(nv + kv * dimension, col);
      const auto pair = Q6_Wuw_vunpack_Vuh(bytes);
      auto* destination =
          packed.value_column(kv, history & ~255u, col, padded) +
          row / 32 * 1024 + row % 32 / 4 * 128;
      const auto lo = Q6_Vw_vasl_VwR(
          Q6_V_vxor_VV(Q6_V_lo_W(pair), Q6_V_vsplat_R(128)), row % 4 * 8);
      const auto hi = Q6_Vw_vasl_VwR(
          Q6_V_vxor_VV(Q6_V_hi_W(pair), Q6_V_vsplat_R(128)), row % 4 * 8);
      Q6_vmem_QRIV(byte_mask, reinterpret_cast<HVX_Vector*>(destination), lo);
      Q6_vmem_QRIV(
          byte_mask,
          reinterpret_cast<HVX_Vector*>(destination + width * 32),
          hi);
    };
    if (dimension == 128) {
      for (unsigned kv = slice; kv < kvheads; kv += slices) {
        for (unsigned col = 0; col < dimension; col += 64)
          append_value(kv, col);
        qurt_mem_cache_clean(
            uintptr_t(
                packed.key_panel(kv, history & ~63u) +
                (history % 64 / 32) * dimension * 32),
            dimension * 32,
            QURT_MEM_CACHE_FLUSH,
            QURT_MEM_DCACHE);
        qurt_mem_cache_clean(
            uintptr_t(packed.value_column(kv, history & ~255u, 0, padded)),
            width * dimension,
            QURT_MEM_CACHE_FLUSH,
            QURT_MEM_DCACHE);
      }
    } else {
      for (unsigned task = slice; task < kvheads * column_blocks;
           task += slices)
        append_value(task / column_blocks, task % column_blocks * 64);
    }
    return QHPI_SUCCESS;
  }
  auto* value = reinterpret_cast<uint8_t*>(
      cache_pointer(static_cast<const int32_t*>(qhpi_tensor_raw_data(in[3]))));
  if (!value)
    return QHPI_ERROR_FATAL;
  const unsigned first_block = incremental ? history / 64 : 0,
                 first_tile = incremental ? history / 256 : 0,
                 recent = incremental ? std::min(history, cached->last_valid)
                                      : history;
  // AR1 appends bypass raw history; invalidate the complete tail before
  // repacking.
  const bool direct_tail =
      incremental && (qrows == 1 || cached->last_valid == 1);
  const unsigned recent_keys =
      direct_tail ? history - first_block * 64 : recent;
  const unsigned recent_values =
      direct_tail ? history - first_tile * 256 : recent;
  for (unsigned d = slice; d < kvheads * dimension; d += slices)
    invalidate(key, d * capacity + first + history - recent_keys, recent_keys);
  for (unsigned h = slice; h < kvheads; h += slices)
    invalidate(
        value,
        (h * capacity + first + history - recent_values) * dimension,
        recent_values * dimension);
  cached->wait_for_history_invalidation(slices);
  const unsigned stage_stride =
      ((qhpi_tensor_shape(out[0]).dims[3] * 2 - worker_start) / slices) &
      ~127u;
  auto* stage =
      reinterpret_cast<uint16_t*>(work + worker_start + slice * stage_stride);
  const unsigned blocks = padded / 64;
  for (unsigned task = slice; task < kvheads * (blocks - first_block);
       task += slices) {
    unsigned kv = task / (blocks - first_block),
             start = (first_block + task % (blocks - first_block)) * 64;
    for (unsigned d = 0; d < dimension; ++d) {
      HVX_Vector raw;
      if (start + 64 <= history)
        raw = attention_fixed::load_codes64(
            key + (kv * dimension + d) * capacity, first + start);
      else if (start >= history && start + 64 <= keys)
        raw = attention_fixed::load_codes64(
            nk + (kv * dimension + d) * qrows, start - history);
      else {
        alignas(128) uint16_t codes[64];
        for (unsigned c = 0; c < 64; ++c) {
          unsigned at = start + c;
          codes[c] = at < history
              ? key[(kv * dimension + d) * capacity + first + at]
              : at < keys ? nk[(kv * dimension + d) * qrows + at - history]
                          : uint16_t(meta[10]);
        }
        raw = *reinterpret_cast<HVX_Vector*>(codes);
      }
      *reinterpret_cast<HVX_Vector*>(stage + d * 64) = raw;
    }
    auto sum =
        pack_integer_weight(stage, packed.key_panel(kv, start), dimension);
    *reinterpret_cast<HVX_Vector*>(sums + kv * kv_rows + start) = sum;
  }
  const unsigned tiles = (padded + 255) / 256;
  const unsigned column_blocks = dimension / 64;
  for (unsigned task = slice;
       task < kvheads * (tiles - first_tile) * column_blocks;
       task += slices) {
    unsigned kv = task / ((tiles - first_tile) * column_blocks),
             kt = first_tile + (task / column_blocks) % (tiles - first_tile),
             col = task % column_blocks * 64,
             width = std::min(256u, padded - kt * 256);
    for (unsigned row = 0; row < width; ++row) {
      unsigned at = kt * 256 + row;
      auto raw = at < history
          ? attention_fixed::load_codes64(
                value + (kv * capacity + first + at) * dimension, col)
          : at < keys ? attention_fixed::load_codes64(
                            nv + (kv * qrows + at - history) * dimension, col)
                      : Q6_Vh_vsplat_R(int(meta[12]));
      *reinterpret_cast<HVX_Vector*>(stage + row * 64) = raw;
    }
    pack_integer_weight(
        stage, packed.value_column(kv, kt * 256, col, padded), width);
  }
  return QHPI_SUCCESS;
}
