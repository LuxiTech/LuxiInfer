/*
 * This file is part of LuxiInfer.
 * Copyright (c) 2026 深圳陆兮科技有限公司 (LuxiTech Co., Ltd.)
 * SPDX-License-Identifier: LicenseRef-LuxiTech-NC
 *
 * See LICENSES/LicenseRef-LuxiTech-NC.txt for the full terms.
 * Commercial use requires a separate written license: https://www.luxitech.cn/
 */

#include "PackedKv16Vtcm.h"

template <bool rolling>
static bool online_window(
    QHPI_RuntimeHandle* handle,
    QHPI_Tensor** out,
    const QHPI_Tensor* const* in,
    unsigned kv_rows,
    const Configuration& config,
    const PackedKv16Tiles& u16_tiles,
    unsigned first,
    unsigned end) {
  const unsigned slice = qhpi_slice_number(handle),
                 workers = qhpi_num_slices(handle);
  const unsigned qheads = qhpi_tensor_shape(in[1]).dims[1],
                 dimension = qhpi_tensor_shape(in[1]).dims[3],
                 kvheads = qhpi_tensor_shape(in[3]).dims[1],
                 groups = qheads / kvheads,
                 kv_bytes = kvheads * kv_rows * dimension * 2;
  auto* work = static_cast<uint8_t*>(qhpi_tensor_raw_data(in[0]));
  auto& queue = *reinterpret_cast<attention_hmx::Queue*>(work);

  const auto* l = static_cast<const int32_t*>(qhpi_tensor_raw_data(in[6]));
  const auto* meta = static_cast<const float*>(qhpi_tensor_raw_data(in[7]));
#if QCOM_HTP_V79 || QCOM_HTP_V81
  const auto score_grid = rolling
      ? attention_kv16::ScoreGrid::make(meta, config.sanitized_logits ? 15 : 13)
      : attention_kv16::ScoreGrid{};
#endif
#if QCOM_HTP_V81
  const bool same_codes = rolling && attention_kv16::same_scaled_score_codes(
      meta, config.sanitized_logits ? 15 : 13);
#endif
  const unsigned valid = l[0], history = l[2], keys = history + valid,
                 padded = (keys + 63) & ~63u;
  const unsigned qrows = qhpi_tensor_shape(in[1]).dims[2];
  if (qrows == 1 && slice >= kvheads)
    return true;
  const unsigned worker_bytes = dimension == 128 && qrows > 1
      ? (qhpi_tensor_shape(in[0]).dims[3] * 2 - worker_start) / max_workers
      : per_worker;
  auto* base = work + worker_start +
      slice * (rolling ? OnlineKvPanel::worker_bytes : worker_bytes);
  OnlineKvPanel panel(work);
  auto* cached = packed_cache(
      static_cast<const int32_t*>(qhpi_tensor_raw_data(in[2]))[0], kv_bytes);
  const auto* kpack = cached->packed;
  const bool packed_u16 = config.packed_kv16;
  const auto* vpack = packed_u16 ? u16_tiles.values() : kpack + kv_bytes;
  auto* qa = reinterpret_cast<uint16_t*>(base);
  auto* packed_a = base + 16384;
  auto* packed_c = reinterpret_cast<uint16_t*>(base + 32768);
  auto* acc = reinterpret_cast<float*>(base + 65536);
  // Keep the running output and both statistics contiguous for one DMA per
  // query tile. HMX reads its separate bias register pair from aligned VTCM.
  constexpr unsigned state_bytes =
      rows * (OnlineKvPanel::dim + 2) * sizeof(float);
  auto* bias = reinterpret_cast<uint32_t*>(
      base + (rolling ? packed_online_bias_offset : 98304));
  auto* maximum = reinterpret_cast<uint32_t*>(base + (rolling ? 98304 : 98560));
  auto* normalizer = reinterpret_cast<float*>(base + (rolling ? 98432 : 98688));
  auto* rescale = reinterpret_cast<float*>(base + (rolling ? 98560 : 98816));
  auto* key_buffer = base + 100352;
  auto* descriptors =
      reinterpret_cast<DmaDescriptor*>(cached->dma_words[slice]);
  const auto* q = static_cast<const uint16_t*>(qhpi_tensor_raw_data(in[1]));
  auto* y = static_cast<uint16_t*>(qhpi_tensor_raw_data(out[0]));
  const auto qq = qhpi_tensor_quant_parameters(in[1]),
             oq = qhpi_tensor_quant_parameters(out[0]);
  *reinterpret_cast<HVX_Vector*>(bias) = Q6_V_vsplat_R(0x3c00);
  *reinterpret_cast<HVX_Vector*>(bias + 32) = Q6_V_vzero();
  bool pending = false;

  const unsigned row_tiles = rolling ? (valid + rows - 1) / rows : 1;
  const unsigned tasks = (qrows == 1 ? kvheads : qheads) * row_tiles;
  for (unsigned task = slice; task < tasks; task += workers) {
    const unsigned head = rolling ? task / row_tiles : task;
    const unsigned kv = qrows == 1 ? head : head / groups;
    const unsigned queries = qrows == 1 ? groups : valid;
    const unsigned row_begin = rolling ? task % row_tiles * rows : 0;
    const unsigned row_end = rolling ? std::min(queries, row_begin + rows) : queries;
    for (unsigned begin = row_begin; begin < row_end; begin += rows) {
      const unsigned actual = std::min(rows, queries - begin);
      if (!rolling || !first) {
        for (unsigned r = 0; r < (qrows == 1 ? 8u : rows); ++r) {
          maximum[r] = 0;
          normalizer[r] = 0;
        }
        for (unsigned c = 0; c < (rolling ? rows : actual) * dimension / 32; ++c)
          reinterpret_cast<HVX_Vector*>(acc)[c] = Q6_V_vzero();
      } else {
        const auto* state = u16_tiles.workspace.row_state(head, begin);
        if (!dma_copy(reinterpret_cast<uint8_t*>(acc),
                      reinterpret_cast<const uint8_t*>(state),
                      state_bytes, descriptors)) {
          __atomic_store_n(&queue.error, 1u, __ATOMIC_RELEASE);
          goto finished;
        }
      }
      if (!rolling) {
        dma_start(
            key_buffer,
            u16_tiles.workspace.keys(kpack, kv_rows, kv, first, dimension),
            std::min(256u, end - first) * dimension * 2,
            descriptors);
        pending = true;
      }
      for (unsigned start = first; start < end; start += 512) {
        const unsigned width = std::min(512u, end - start);

        if (!rolling && !dma_wait()) {
          __atomic_store_n(&queue.error, 1u, __ATOMIC_RELEASE);
          goto finished;
        }
        pending = false;

        constexpr unsigned query_bytes =
            rows * OnlineKvPanel::dim * sizeof(uint16_t);
        if (rolling && first) {
          if (!dma_copy(packed_a, u16_tiles.workspace.packed_query(head, begin),
                        query_bytes, descriptors)) {
            __atomic_store_n(&queue.error, 1u, __ATOMIC_RELEASE);
            goto finished;
          }
        } else {
#if QCOM_HTP_V79 || QCOM_HTP_V81
          if constexpr (rolling) {
            attention_kv16::pack_queries(
                packed_a,
                q + (head * qrows + begin) * dimension,
                actual,
                dimension,
                qq.zero_offset,
                qq.stepsize);
          } else
#endif
          {
            for (unsigned r = 0; r < (qrows == 1 ? 8u : rows); ++r) {
              if (r < actual)
                to_half(
                    qa + r * dimension,
                    q +
                        (qrows == 1 ? head * groups + r
                                    : head * qrows + begin + r) *
                            dimension,
                    dimension,
                    qq);
              else
                for (unsigned c = 0; c < dimension / 64; ++c)
                  reinterpret_cast<HVX_Vector*>(qa + r * dimension)[c] =
                      Q6_V_vzero();
            }
            if (qrows == 1)
              pack_decode_a(qa, packed_a, dimension);
            else
              qhblas_hmx_transfer_row_ahf(
                  reinterpret_cast<__fp16*>(qa), packed_a, dimension);
          }
          if (rolling && !dma_copy(
                  u16_tiles.workspace.packed_query(head, begin), packed_a,
                  query_bytes, descriptors)) {
            __atomic_store_n(&queue.error, 1u, __ATOMIC_RELEASE);
            goto finished;
          }
        }
        auto encode = [&](HVX_Vector z) -> HVX_Vector {
#if QCOM_HTP_V79 || QCOM_HTP_V81
          if constexpr (rolling) {
            if (score_grid.shift >= 0)
              return score_grid.encode(
                  z, hvxSplatF32(1.f / meta[0]), hvxSplatF32(meta[1] + .5f));
          }
#endif
          z = qdq(z, meta[0], int(meta[1]));
          z = hvxMulF32(z, hvxSplatF32(meta[2]));
#if QCOM_HTP_V81
          if (!same_codes)
#endif
            z = qdq(z, meta[3], int(meta[4]));
          if (qhpi_tensor_shape(in[7]).dims[3] == 15)
            z = qdq(z, meta[13], int(meta[14]));
          z = hvxAddF32(
              hvxMulF32(z, hvxSplatF32(1.f / meta[5])),
              hvxSplatF32(meta[6] + .5f));
          auto code = Q6_Vw_equals_Vsf(z);
          return Q6_Vw_vmax_VwVw(
              Q6_V_vzero(), Q6_Vw_vmin_VwVw(code, Q6_V_vsplat_R(65535)));
        };
        for (unsigned part = 0; part < width; part += 256) {
          const unsigned piece = std::min(256u, width - part);
          if (!rolling && part) {
            if (!dma_wait()) {
              __atomic_store_n(&queue.error, 1u, __ATOMIC_RELEASE);
              goto finished;
            }
            pending = false;
          }

          if (packed_u16 && !rolling) {
            u16_tiles.key_ready(key_buffer, kv, start + part, piece);
          }
          if (!attention_hmx::submit(
                  queue,
                  slice,
                  packed_a,
                  rolling ? panel.key(kv, part) : key_buffer,
                  reinterpret_cast<uint8_t*>(packed_c),
                  reinterpret_cast<uint8_t*>(bias),
                  qrows == 1 ? 8 : 32,
                  dimension,
                  piece))
            goto finished;

          if (!rolling && part + piece < width) {
            const unsigned next = start + part + piece,
                           next_width = std::min(256u, width - part - piece);
            dma_start(
                key_buffer,
                u16_tiles.workspace.keys(kpack, kv_rows, kv, next, dimension),
                next_width * dimension * 2,
                descriptors);
            pending = true;
          }

          auto* codes = reinterpret_cast<uint16_t*>(base + (part ? 49152 : 0));
          for (unsigned r = 0; r < actual; r += 2)
            for (unsigned c = 0; c < piece; c += 64) {
              auto a = Q6_Wsf_vcvt_Vhf(*reinterpret_cast<const HVX_Vector*>(
                  packed_c + (c / 32) * 1024 + (r / 2) * 64));
              auto b = Q6_Wsf_vcvt_Vhf(*reinterpret_cast<const HVX_Vector*>(
                  packed_c + (c / 32 + 1) * 1024 + (r / 2) * 64));
              *reinterpret_cast<HVX_Vector*>(codes + r * 256 + c) =
                  Q6_Vuh_vpack_VwVw_sat(
                      encode(Q6_V_lo_W(b)), encode(Q6_V_lo_W(a)));
              if (r + 1 < actual)
                *reinterpret_cast<HVX_Vector*>(codes + (r + 1) * 256 + c) =
                    Q6_Vuh_vpack_VwVw_sat(
                        encode(Q6_V_hi_W(b)), encode(Q6_V_hi_W(a)));
            }
        }
        auto load_value = [&](unsigned output_col) {
          if (rolling)
            return;
          if (packed_u16) {
            u16_tiles.start_value(
                key_buffer, vpack, kv, start, width, output_col, 128, descriptors);
            pending = true;
            return;
          }
          unsigned ndesc = 0;
          for (unsigned n = 0; n < 4; ++n)
            for (unsigned part = 0; part < width; part += 256) {
              const unsigned logical = start + part,
                             source_tile = logical / 256,
                             source_width =
                                 std::min(256u, padded - source_tile * 256),
                             piece = std::min(256u, width - part);
              auto& d = descriptors[ndesc];
              d.next = descriptors + ndesc + 1;
              d.control = piece * 32 * 2 | (1u << 28) | (1u << 29);
              d.source = vpack +
                  (kv * (kv_rows / 256) + source_tile) * 256 * dimension * 2 +
                  (output_col / 32 + n) * source_width * 32 * 2;
              d.destination = key_buffer + n * width * 32 * 2 + part * 32 * 2;
              ++ndesc;
            }
          descriptors[ndesc - 1].next = nullptr;
          asm volatile("release(%0):at" ::"r"(descriptors) : "memory");
          asm volatile("dmstart(%0)" ::"r"(descriptors) : "memory");
          pending = true;
        };
        load_value(0);

        alignas(128) uint32_t lanes[32];
        for (unsigned c = 0; c < 32; ++c)
          lanes[c] = c / 2;
        const auto lane = *reinterpret_cast<const HVX_Vector*>(lanes);
        for (unsigned r = 0; r < (qrows == 1 ? 8u : rows); r += 2) {
          if (r >= actual) {
            for (unsigned c = 0; c < width; c += 32)
              *reinterpret_cast<HVX_Vector*>(
                  packed_a + (c / 32) * 2048 + (r / 2) * 128) = Q6_V_vzero();
            continue;
          }
          const auto limit0 = Q6_V_vsplat_R(
                         history + (qrows == 1 ? 0 : begin + r) + 1),
                     limit1 = Q6_V_vsplat_R(
                         r + 1 < actual
                             ? history + (qrows == 1 ? 0 : begin + r + 1) + 1
                             : 0);
          const auto limits = Q6_V_lo_W(Q6_W_vshuff_VVR(limit1, limit0, -4));
          auto mx = Q6_V_lo_W(Q6_W_vshuff_VVR(
              Q6_V_vsplat_R(maximum[r + 1]), Q6_V_vsplat_R(maximum[r]), -4));
          auto load_row = [&](unsigned row, unsigned c) {
            if (row >= actual)
              return Q6_V_vzero();
            const auto* codes = reinterpret_cast<const uint16_t*>(
                base + (c >= 256 ? 49152 : 0));
            const auto raw = *reinterpret_cast<const HVX_Vector*>(
                codes + row * 256 + ((c % 256) & ~63u));
            const auto words = Q6_Wuw_vunpack_Vuh(raw);
            return (c & 32) ? Q6_V_hi_W(words) : Q6_V_lo_W(words);
          };
          auto load_pair = [&](unsigned c) {
            return Q6_W_vshuff_VVR(load_row(r + 1, c), load_row(r, c), -4);
          };
          for (unsigned c = 0; c < width; c += 32) {
            const auto pair = load_pair(c);
            auto lo = Q6_V_lo_W(pair), hi = Q6_V_hi_W(pair);
            lo = Q6_V_vmux_QVV(
                Q6_Q_vcmp_gt_VwVw(
                    limits, Q6_Vw_vadd_VwVw(lane, Q6_V_vsplat_R(start + c))),
                lo,
                Q6_V_vzero());
            hi = Q6_V_vmux_QVV(
                Q6_Q_vcmp_gt_VwVw(
                    limits,
                    Q6_Vw_vadd_VwVw(lane, Q6_V_vsplat_R(start + c + 16))),
                hi,
                Q6_V_vzero());
            mx = Q6_Vw_vmax_VwVw(mx, Q6_Vw_vmax_VwVw(lo, hi));
          }
          for (unsigned shift = 64; shift >= 8; shift /= 2)
            mx = Q6_Vw_vmax_VwVw(mx, Q6_V_vror_VR(mx, shift));
          const auto old = Q6_V_lo_W(Q6_W_vshuff_VVR(
              Q6_V_vsplat_R(maximum[r + 1]), Q6_V_vsplat_R(maximum[r]), -4));
          auto alpha = expv(hvxMulF32(
              Q6_Vsf_equals_Vw(Q6_Vw_vsub_VwVw(old, mx)),
              hvxSplatF32(meta[5])));
          union {
            uint32_t u;
            float f;
          } a0{uint32_t(Q6_R_vextract_VR(alpha, 0))},
              a1{uint32_t(Q6_R_vextract_VR(alpha, 4))};
          rescale[r] = normalizer[r] > 0 ? a0.f : 0.f;
          rescale[r + 1] = normalizer[r + 1] > 0 ? a1.f : 0.f;
          auto sum = Q6_V_vzero();
          for (unsigned c = 0; c < width; c += 32) {
            const auto pair = load_pair(c);
            auto exponential = [&](HVX_Vector code, unsigned offset) {
              auto visible = Q6_Q_vcmp_gt_VwVw(
                  limits,
                  Q6_Vw_vadd_VwVw(lane, Q6_V_vsplat_R(start + c + offset)));
              code = Q6_V_vmux_QVV(visible, code, mx);
              auto e = expv(hvxMulF32(
                  Q6_Vsf_equals_Vw(Q6_Vw_vsub_VwVw(code, mx)),
                  hvxSplatF32(meta[5])));
              return Q6_V_vmux_QVV(visible, e, Q6_V_vzero());
            };
            const auto lo = exponential(Q6_V_lo_W(pair), 0),
                       hi = exponential(Q6_V_hi_W(pair), 16);
            sum = hvxAddF32(sum, hvxAddF32(lo, hi));
            auto* pair_out = reinterpret_cast<HVX_Vector*>(
                packed_a + (c / 32) * 2048 + (r / 2) * 128);
#if QCOM_HTP_V79 || QCOM_HTP_V81
            if constexpr (rolling)
              *pair_out = attention_kv16::probability_half(lo, hi);
            else
#endif
              *pair_out = Q6_Vh_vdeal_Vh(Q6_Vhf_vcvt_VsfVsf(lo, hi));
          }
          for (unsigned shift = 64; shift >= 8; shift /= 2)
            sum = hvxAddF32(sum, Q6_V_vror_VR(sum, shift));
          union {
            uint32_t u;
            float f;
          } s0{uint32_t(Q6_R_vextract_VR(sum, 0))},
              s1{uint32_t(Q6_R_vextract_VR(sum, 4))};
          normalizer[r] = normalizer[r] * rescale[r] + s0.f;
          normalizer[r + 1] = normalizer[r + 1] * rescale[r + 1] + s1.f;
          maximum[r] = Q6_R_vextract_VR(mx, 0);
          maximum[r + 1] = Q6_R_vextract_VR(mx, 4);
        }

        for (unsigned output_col = 0; output_col < dimension;
             output_col += 128) {
          if (!rolling && !dma_wait()) {
            __atomic_store_n(&queue.error, 1u, __ATOMIC_RELEASE);
            goto finished;
          }
          pending = false;

          auto* current_buffer =
              rolling ? panel.value(kv, width, output_col) : key_buffer;

          if (!rolling && packed_u16) {
            u16_tiles.value_ready(current_buffer, kv, start, width, output_col, 128);
          }
          if (!attention_hmx::submit(
                  queue,
                  slice,
                  packed_a,
                  current_buffer,
                  base,
                  reinterpret_cast<uint8_t*>(bias),
                  qrows == 1 ? 8 : 32,
                  width,
                  128))
            goto finished;

          if (output_col + 128 < dimension)
            load_value(output_col + 128);
          else if (!rolling && start + width < end) {
            const unsigned next = start + width,
                           next_width = std::min(256u, padded - next);
            dma_start(
                key_buffer,
                u16_tiles.workspace.keys(kpack, kv_rows, kv, next, dimension),
                next_width * dimension * 2,
                descriptors);
            pending = true;
          }

          if (qrows == 1 || packed_u16) {
            for (unsigned r = 0; r < actual; r += 2) {
              const float f0 = rescale[r], f1 = rescale[r + 1];
              const auto a0 = hvxSplatF32(f0), a1 = hvxSplatF32(f1);
              for (unsigned c = 0; c < 128; c += 32) {
                const auto values =
                    Q6_Wsf_vcvt_Vhf(*reinterpret_cast<const HVX_Vector*>(
                        base + ((c / 32) * 1024 + (r / 2) * 64) * 2));
                auto* p0 = reinterpret_cast<HVX_Vector*>(
                    acc + r * dimension + output_col + c);
                auto* p1 = reinterpret_cast<HVX_Vector*>(
                    acc + (r + 1) * dimension + output_col + c);
                *p0 = f0 == 0.f ? Q6_V_lo_W(values)
                    : f0 == 1.f
                    ? hvxAddF32(*p0, Q6_V_lo_W(values))
                    : hvxAddF32(hvxMulF32(*p0, a0), Q6_V_lo_W(values));
                *p1 = f1 == 0.f ? Q6_V_hi_W(values)
                    : f1 == 1.f
                    ? hvxAddF32(*p1, Q6_V_hi_W(values))
                    : hvxAddF32(hvxMulF32(*p1, a1), Q6_V_hi_W(values));
              }
            }
          } else {
            for (unsigned r = 0; r < actual; ++r) {
              alignas(128) float values[128];
              unpack_row(values, reinterpret_cast<uint16_t*>(base), r, 128);
              const float factor = rescale[r];
              const auto alpha = hvxSplatF32(factor);
              if (factor == 0.f) {
                for (unsigned c = 0; c < 128; c += 32)
                  *reinterpret_cast<HVX_Vector*>(
                      acc + r * dimension + output_col + c) =
                      *reinterpret_cast<const HVX_Vector*>(values + c);
              } else if (factor == 1.f) {
                for (unsigned c = 0; c < 128; c += 32) {
                  auto* o = reinterpret_cast<HVX_Vector*>(
                      acc + r * dimension + output_col + c);
                  *o = hvxAddF32(
                      *o, *reinterpret_cast<const HVX_Vector*>(values + c));
                }
              } else {
                for (unsigned c = 0; c < 128; c += 32) {
                  auto* o = reinterpret_cast<HVX_Vector*>(
                      acc + r * dimension + output_col + c);
                  *o = hvxAddF32(
                      hvxMulF32(*o, alpha),
                      *reinterpret_cast<const HVX_Vector*>(values + c));
                }
              }
            }
          }
        }
      }

      if (rolling && end < padded) {
        auto* state = u16_tiles.workspace.row_state(head, begin);
        if (!dma_copy(reinterpret_cast<uint8_t*>(state),
                      reinterpret_cast<const uint8_t*>(acc),
                      state_bytes, descriptors)) {
          __atomic_store_n(&queue.error, 1u, __ATOMIC_RELEASE);
          goto finished;
        }
        continue;
      }

      for (unsigned r = 0; r < actual; ++r)
        for (unsigned c = 0; c < dimension; c += 64) {
          const auto inverse = hvxSplatF32(1.f / (normalizer[r] * oq.stepsize));
          auto a = hvxAddF32(
              hvxMulF32(
                  *reinterpret_cast<HVX_Vector*>(acc + r * dimension + c),
                  inverse),
              hvxSplatF32(oq.zero_offset + .5f));
          auto b = hvxAddF32(
              hvxMulF32(
                  *reinterpret_cast<HVX_Vector*>(acc + r * dimension + c + 32),
                  inverse),
              hvxSplatF32(oq.zero_offset + .5f));
          *reinterpret_cast<HVX_Vector*>(
              y +
              (qrows == 1 ? head * groups + r : head * qrows + begin + r) *
                  dimension +
              c) =
              Q6_Vuh_vpack_VwVw_sat(Q6_Vw_equals_Vsf(b), Q6_Vw_equals_Vsf(a));
        }
    }
    for (unsigned r = valid; (!rolling || (end == padded && row_end == queries)) && r < qrows; ++r)
      for (unsigned c = 0; c < dimension / 64; ++c)
        reinterpret_cast<HVX_Vector*>(y + (head * qrows + r) * dimension)[c] =
            Q6_Vh_vsplat_R(oq.zero_offset);
  }
finished:
  if (pending && !dma_wait())
    __atomic_store_n(&queue.error, 1u, __ATOMIC_RELEASE);
  return !__atomic_load_n(&queue.error, __ATOMIC_ACQUIRE);
}

static uint32_t online_prefill(
    QHPI_RuntimeHandle* handle,
    QHPI_Tensor** out,
    const QHPI_Tensor* const* in,
    unsigned kv_rows,
    const Configuration& config) {
  auto* work = static_cast<uint8_t*>(qhpi_tensor_raw_data(in[0]));
  auto& queue = *reinterpret_cast<attention_hmx::Queue*>(work);
  const unsigned slice = qhpi_slice_number(handle);
  const unsigned padded = (config.history + config.valid + 63) & ~63u;
  PackedKv16Tiles tiles(config, in);
  bool okay = true;
#if QCOM_HTP_V79 || QCOM_HTP_V81
  if (tiles.workspace.windowed()) {
    // All HVX slices consume a window before any slice overwrites its
    // shared VTCM panels.
    const unsigned slices = qhpi_num_slices(handle);
    auto* progress = reinterpret_cast<uint32_t*>(work + panel_progress_offset);
    unsigned phase = 0;
    auto rendezvous = [&] {
      return attention_shared::arrive(queue, progress, slice, slices, ++phase);
    };
    const auto* key = cache_pointer(
        static_cast<const int32_t*>(qhpi_tensor_raw_data(in[2])));
    const auto* value = cache_pointer(
        static_cast<const int32_t*>(qhpi_tensor_raw_data(in[4])));
    auto* cached = packed_cache(
        static_cast<const int32_t*>(qhpi_tensor_raw_data(in[2]))[0],
        kv_rows * config.geometry.kv_heads * config.geometry.dimension * 2);
    auto* desc = reinterpret_cast<DmaDescriptor*>(cached->dma_words[slice]);
    OnlineKvPanel panel(work);
    constexpr unsigned span = OnlineKvPanel::tokens;
    for (unsigned first = 0; first < padded; first += span) {
      if (first && !rendezvous()) {
        okay = false;
        break;
      }
      if (!panel.prepare(
              slice, slices, key, value, first, std::min(span, padded - first),
              config, in, desc)) {
        __atomic_store_n(&queue.error, 1u, __ATOMIC_RELEASE);
        okay = false;
        break;
      }
      if (!rendezvous()) {
        okay = false;
        break;
      }
      if (!online_window<true>(
              handle, out, in, kv_rows, config, tiles, first,
              std::min(padded, first + span))) {
        okay = false;
        break;
      }
    }
  } else
#endif
  {
    online_window<false>(handle, out, in, kv_rows, config, tiles, 0, padded);
  }
  __atomic_store_n(&queue.jobs[slice].finished, 1u, __ATOMIC_RELEASE);
  return okay ? QHPI_SUCCESS : QHPI_ERROR_FATAL;
}
