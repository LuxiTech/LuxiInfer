/*
 * This file is part of LuxiInfer.
 * Copyright (c) 2026 深圳陆兮科技有限公司 (LuxiTech Co., Ltd.)
 * SPDX-License-Identifier: LicenseRef-LuxiTech-NC
 *
 * See LICENSES/LicenseRef-LuxiTech-NC.txt for the full terms.
 * Commercial use requires a separate written license: https://www.luxitech.cn/
 */

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include "../../htp_arch.h"
#include "../expert_stream.h"
#include "integer_moe.h"

// 同层 token 按专家归并；每份权重可服务多个 32 行 HMX tile。
// HVX 准备输入和后处理，HMX 集中执行矩阵乘；权重读取量由专家去重结果决定。
#include "HAP_perf.h"
#include "hexagon_protos.h"
#include "hmx_integer.h"
#include "../hvx_sigmoid.h"
#include "hvx_hexagon_protos.h"
#define vmem(p)                    \
  (*reinterpret_cast<HVX_Vector*>( \
      const_cast<void*>(static_cast<const void*>(p))))
#include "../N2Utils.h"

// HVX→HMX 单槽握手：ready 0=空闲、1=待计算、2=已完成，地址均属于当前 VTCM。

struct alignas(128) DmaDescriptor {
  void* next;
  volatile uint32_t control;
  uint32_t src, dst;
};

static void dma_start(
    DmaDescriptor& descriptor,
    void* destination,
    const void* source,
    uint32_t bytes) {
  descriptor.next = nullptr;
  descriptor.control = bytes | (1u << 28) | (1u << 29);
  descriptor.src = uintptr_t(source);
  descriptor.dst = uintptr_t(destination);
  asm volatile("release(%0):at" ::"r"(&descriptor) : "memory");
  asm volatile("dmstart(%0)" ::"r"(&descriptor) : "memory");
}

static void dma_wait(DmaDescriptor& descriptor) {
  while (!(descriptor.control >> 31)) {
    uint32_t value;
    asm volatile("%0 = dmwait" : "=r"(value)::"memory");
  }
  asm volatile("" ::: "memory");
}

static void dma_copy(void* destination, const void* source, uint32_t bytes) {
  DmaDescriptor descriptor{};
  dma_start(descriptor, destination, source, bytes);
  dma_wait(descriptor);
}

// 当前 batch 的协作屏障、路由分桶和计数；HMX 等全部 worker 退出后再复用。

static void await(const volatile uint32_t* p, uint32_t value) {
  while (read(p) != value)
    asm volatile("pause(#32)");
}

// group absmax 的动态 A8 网格；code 加 128 后打包，HMX bias 负责补偿零点。
static void prepare_activations(
    uint8_t* packed,
    float* scales,
    const float* source,
    int stride,
    const int* tokens,
    int rows,
    int width,
    int grid,
    bool linear = false) {
  for (int m = 0; m < rows; m++)
    for (int g = 0; g < (width + grid - 1) / grid; g++) {
      const float* row = source + tokens[m] * stride + g * grid;
      const int count = std::min(grid, width - g * grid);
      auto max_vector = Q6_V_vzero();
      const auto abs_mask = Q6_V_vsplat_R(0x7fffffff);
      for (int k = 0; k < count; k += 32)
        max_vector = Q6_Vsf_vmax_VsfVsf(
            max_vector, Q6_V_vand_VV(vmem(row + k), abs_mask));
      for (int shift = 64; shift >= 4; shift /= 2)
        max_vector =
            Q6_Vsf_vmax_VsfVsf(max_vector, Q6_V_vror_VR(max_vector, shift));

      union {
        uint32_t i;
        float f;
      } maximum_bits{uint32_t(Q6_R_vextract_VR(max_vector, 0))};

      const float maximum = maximum_bits.f;
      const float scale = maximum > 0 ? maximum / 127.f : 1.f;
      scales[m * 2 + g] = scale;
      const auto inverse = op_utils::hvxSplatF32(1.f / scale);
      for (int k = 0; k < count; k += 32) {
        const auto value = Q6_Vsf_vmpy_VsfVsf(vmem(row + k), inverse);
        const auto negative = Q6_Q_vcmp_gt_VsfVsf(Q6_V_vzero(), value);
        const auto half = Q6_V_vmux_QVV(
            negative, op_utils::hvxSplatF32(-.5f), op_utils::hvxSplatF32(.5f));
        auto code = Q6_Vw_equals_Vsf(Q6_Vsf_vadd_VsfVsf(value, half));
        code = Q6_Vw_vmax_VwVw(code, Q6_V_vsplat_R(-127));
        code = Q6_Vw_vmin_VwVw(code, Q6_V_vsplat_R(127));
        code = Q6_Vw_vadd_VwVw(code, Q6_V_vsplat_R(128));
        if (linear) {
          vmem(packed + (m * width + g * grid + k) * 4) = code;
          continue;
        }
        auto* target = packed + (m / 32) * width * 64 +
            (g * grid + k) / 32 * 2048 + (m % 32 / 2) * 128;
        if (m % 2)
          vmem(target) = Q6_V_vor_VV(vmem(target), Q6_Vw_vasl_VwR(code, 24));
        else
          vmem(target) = Q6_Vw_vasl_VwR(code, 8);
      }
    }
}

static void pack_a8_pair(
    uint8_t* packed,
    const uint8_t* first,
    const uint8_t* second,
    int row,
    int width) {
  for (int k = 0; k < width; k += 128) {
    const auto a = vmem(first + k);
    const auto b = second ? vmem(second + k) : Q6_V_vzero();
    const auto interleaved = Q6_W_vshuff_VVR(b, a, -1);
    const auto lo = Q6_Wuh_vunpack_Vub(Q6_V_lo_W(interleaved));
    const auto hi = Q6_Wuh_vunpack_Vub(Q6_V_hi_W(interleaved));
    auto* target = packed + (row / 32) * width * 64 + (k / 32) * 2048 +
        (row % 32 / 2) * 128;
    vmem(target) = Q6_Vh_vasl_VhR(Q6_V_lo_W(lo), 8);
    vmem(target + 2048) = Q6_Vh_vasl_VhR(Q6_V_hi_W(lo), 8);
    vmem(target + 4096) = Q6_Vh_vasl_VhR(Q6_V_lo_W(hi), 8);
    vmem(target + 6144) = Q6_Vh_vasl_VhR(Q6_V_hi_W(hi), 8);
  }
}

// 双缓冲权重 tile，把下一块 DMA 与当前块 HMX 交叠；N2 仅在 VTCM 展开为 N4。
// 恢复投影实数尺度后，GU 合成 SwiGLU，down 直接写入加权路由结果。
#if QCOM_HTP_V81
template <
    int FixedN = 0,
    int FixedK = 0,
    int FixedGrid = 0,
    bool FixedRouted = false>
#endif
static void projection(
    Request* request,
    const uint8_t* codes,
    const float* __restrict scales,
    const int16_t* sums,
    int n,
    int padded_k,
    int grid,
    int rows,
    const float* __restrict activation_scales,
    float* __restrict destination,
    int destination_stride,
    bool routed,
    const int* token,
    const int* slot,
    const float* scores) {
#if QCOM_HTP_V81
  if constexpr (FixedN) {
    n = FixedN;
    padded_k = FixedK;
    grid = FixedGrid;
    routed = FixedRouted;
  }
#endif
  const int groups = (padded_k + grid - 1) / grid;
  const int partials = padded_k / 128;
  const float factor = grid == 1024 ? 32.f : 16.f;
  request->k = std::min(grid, padded_k);
  request->groups = groups;
  request->row_tiles = (rows + 31) / 32;
  auto* weight_buffers = request->w;
  constexpr int transfer_bytes = 65536;
  const int block_bytes = padded_k * 16,
            blocks_per_transfer = transfer_bytes / block_bytes;
  DmaDescriptor transfer[2]{};
  dma_start(
      transfer[0],
      weight_buffers,
      codes,
      std::min(transfer_bytes, n / 32 * block_bytes) / 2);
  for (int nb = 0; nb < n / 32;) {
    const int batch = nb / blocks_per_transfer;
    if (nb % blocks_per_transfer == 0) {
      dma_wait(transfer[batch % 2]);
#if !QCOM_HTP_V81
      n2_expand_in_place(
          weight_buffers + (batch % 2) * transfer_bytes,
          std::min(transfer_bytes, (n / 32 - nb) * block_bytes) / 2);
#endif
      if (nb + blocks_per_transfer < n / 32)
        dma_start(
            transfer[(batch + 1) % 2],
            weight_buffers + ((batch + 1) % 2) * transfer_bytes,
            codes + size_t(nb + blocks_per_transfer) * block_bytes / 2,
            std::min(
                transfer_bytes,
                (n / 32 - nb - blocks_per_transfer) * block_bytes) /
                2);
#if QCOM_HTP_V81
      n2_expand_in_place(
          weight_buffers + (batch % 2) * transfer_bytes,
          std::min(transfer_bytes, (n / 32 - nb) * block_bytes) / 2);
#endif
    }
    request->w = weight_buffers + (batch % 2) * transfer_bytes +
        (nb % blocks_per_transfer) * block_bytes;
    const int blocks = std::min(
        {int(SM_MOE_HMX_BATCH),
         blocks_per_transfer - nb % blocks_per_transfer,
         n / 32 - nb});
    request->nblocks = blocks;
    request->block_bytes = block_bytes;
    for (int b = 0; b < blocks; b++)
      for (int g = 0; g < groups; g++) {
        uint32_t* bias = request->bias + (b * groups + g) * 64;
        auto sum = Q6_V_vzero();
        for (int p = g * grid / 128;
             p < std::min((g + 1) * grid / 128, partials);
             p++) {
          auto pair = Q6_Ww_vunpack_Vh(
              vmemu(sums + ((nb + b) * partials + p) * 32));
          sum = Q6_Vw_vadd_VwVw(sum, Q6_V_lo_W(pair));
        }
        vmem(bias) = Q6_V_vsplat_R(grid == 1024 ? 0x2c00 : 0x3000);
        vmem(bias + 32) = Q6_Vw_vsub_VwVw(Q6_V_vzero(), Q6_Vw_vasl_VwR(sum, 7));
      }
    write(&request->ready, 1);
    await(&request->ready, 2);
    for (int first_row = 0; first_row < rows; first_row += 32) {
      const int tile_rows = std::min(32, rows - first_row);
      const auto* raw_rows =
          request->raw + (first_row / 32) * blocks * groups * 1024;
      const auto* scale_rows = activation_scales + first_row * 2;
      const auto* token_rows = token ? token + first_row : nullptr;
      const auto* slot_rows = slot ? slot + first_row : nullptr;
      auto* destination_rows =
          routed ? destination : destination + first_row * destination_stride;
      for (int b = 0; b < blocks; b++)
        for (int m = 0; m < tile_rows; m++) {
          const int block = nb + b;
          HVX_Vector accum = Q6_V_vzero();
          for (int g = 0; g < groups; g++) {
            const auto raw =
                vmem(raw_rows + (b * groups + g) * 1024 + (m / 2) * 64);
            const auto integers =
                Q6_Vw_vdmpy_VhRh_sat(raw, m % 2 ? 0x10000 : 1);
            const auto sw = vmem(scales + (block * groups + g) * 32);
            const auto sa = op_utils::hvxSplatF32(factor * scale_rows[m * 2 + g]);
            auto v = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_equals_Vw(integers), sw);
            v = Q6_Vsf_vmpy_VsfVsf(v, sa);
            accum = Q6_Vsf_vadd_VsfVsf(accum, v);
          }
          float* target;
          if (routed) {
            target = destination +
                size_t(token_rows[m] * 8 + slot_rows[m]) * 2048 + block * 32;
            accum = Q6_Vsf_vmpy_VsfVsf(
                accum,
                op_utils::hvxSplatF32(scores[token_rows[m] * 8 + slot_rows[m]]));
          } else {
            int column = block * 32;
            if (column >= n / 2) {
              column -= n / 2;
              const auto gate =
                  vmem(destination_rows + m * destination_stride + column);
              const auto sigmoid = moe::dsp::sigmoid_f32(gate);
              accum =
                  Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vmpy_VsfVsf(gate, sigmoid), accum);
            }
            target = destination_rows + m * destination_stride + column;
          }
          vmem(target) = accum;
        }
    }
    write(&request->ready, 0);
    nb += blocks;
  }
  request->w = weight_buffers;
}

template <bool Grouped>
static uint32_t execute_integer_moe_impl(
    QHPI_RuntimeHandle* handle,
    uint32_t,
    QHPI_Tensor** outputs,
    uint32_t,
    const QHPI_Tensor* const* inputs) {
  using Layout = moe_prefill_vtcm::Layout<Grouped>;
  auto* sync = static_cast<Sync*>(native_qhpi::sync_block(handle));
  auto* workspace =
      static_cast<uint8_t*>(native_qhpi::tensor_raw_data(outputs[1]));
  auto* route_output =
      static_cast<float*>(native_qhpi::tensor_raw_data(outputs[2]));
  const auto* descriptor =
      static_cast<const int32_t*>(native_qhpi::tensor_raw_data(inputs[4]));
  const bool streaming = descriptor[4] == expert_stream::kPhase ||
      descriptor[4] == expert_stream::kResidentPhase;
  const int phase = streaming ? 0 : descriptor[4];
  const int tokens_count = expert_stream::token_count(descriptor[3]);
  const int valid_tokens = expert_stream::valid_token_count(descriptor[3]);
  const auto* x =
      static_cast<const float*>(native_qhpi::tensor_raw_data(inputs[0]));
  const auto* ids_ddr =
      static_cast<const int32_t*>(native_qhpi::tensor_raw_data(inputs[1]));
  const auto* scores_ddr =
      static_cast<const float*>(native_qhpi::tensor_raw_data(inputs[2]));
  const auto* shared =
      static_cast<const float*>(native_qhpi::tensor_raw_data(inputs[3]));
  auto* output = static_cast<float*>(native_qhpi::tensor_raw_data(outputs[0]));
  if (!workspace || !route_output)
    return 21;
  if constexpr (moe_prefill_vtcm::kCompact)
    workspace = reinterpret_cast<uint8_t*>(
        (uintptr_t(workspace) + moe_prefill_vtcm::kWorkspaceAlignment - 1) &
        ~uintptr_t(moe_prefill_vtcm::kWorkspaceAlignment - 1));
  const uint32_t resource = native_qhpi::thread_resources(handle);
  if (resource == QHPI_RESOURCE_HMX) {
    while (!read(&sync->workers))
      asm volatile("pause(#32)");
    const uint32_t workers = read(&sync->workers);
    await(&sync->arrived, workers);
    write(&sync->go, 1);
    // HMX 消费 HVX 发布的 tile 请求；每个 worker 只有一个未完成请求。
    while (read(&sync->done) != workers) {
      for (unsigned i = 0; i < workers; i++) {
        Request* r = &sync->requests[i];
        if (read(&r->ready) != 1)
          continue;
        for (unsigned b = 0; b < r->nblocks; b++)
          for (unsigned g = 0; g < r->groups; g++) {
            Q6_bias_mxmem2_A((void*)(r->bias + (b * r->groups + g) * 64));
            for (unsigned row = 0; row < r->row_tiles; row++)
              integer_hmx(
                  r->a + (row * r->groups + g) * r->k * 64,
                  r->w + b * r->block_bytes + g * r->k * 16,
                  r->raw + ((row * r->nblocks + b) * r->groups + g) * 1024,
                  r->k);
          }
        write(&r->ready, 2);
      }
    }
    write(&sync->go, 2);
    await(&sync->combined, workers);
    write(&sync->go, 3);
    await(&sync->departed, workers);
    if (!sync->error &&
        (sync->executed != unsigned(descriptor[5]) ||
         sync->assignments != unsigned(descriptor[6])))
      sync->error = 53;
    const auto error = sync->error;
    memset(sync, 0, sizeof(*sync));
    return error;
  }
  if (resource != QHPI_RESOURCE_HVX)
    return 22;
  const uint32_t count = native_qhpi::num_slices(handle);
  write(&sync->workers, count);
  const uint32_t worker = increment(&sync->arrived);
  if (count > unsigned(kWorkers))
    return 23;
  auto* aligned = reinterpret_cast<uint8_t*>(
      (uintptr_t(workspace) + moe_prefill_vtcm::kWorkspaceAlignment - 1) &
      ~uintptr_t(moe_prefill_vtcm::kWorkspaceAlignment - 1));
  auto* hmx = aligned + worker * Layout::kHmxWorkerBytes;
  auto* shared_aux =
      aligned + (Layout::kWide ? count * Layout::kHmxWorkerBytes : 0);
  auto* base = shared_aux + worker * Layout::kAuxWorkerBytes;
  uint8_t* packed = hmx;
  float* gu = reinterpret_cast<float*>(base + Layout::kGuOffset);
  float* middle = gu;
  uint8_t* weights = hmx + Layout::kWeightsOffset;
  uint32_t* bias = reinterpret_cast<uint32_t*>(hmx + Layout::kBiasOffset);
  uint16_t* raw = reinterpret_cast<uint16_t*>(hmx + Layout::kRawOffset);
  float activation_scales[Layout::kBatchRows * 2] __attribute__((aligned(128)));
  Request* request = &sync->requests[worker];
  request->worker = worker;
  request->a = packed;
  request->w = weights;
  request->bias = bias;
  request->raw = raw;
  await(&sync->go, 1);
  auto* ids = reinterpret_cast<int32_t*>(base + Layout::kIdsOffset);
  auto* scores = reinterpret_cast<float*>(base + Layout::kScoresOffset);
  // AR128 uses worker-local routing copies; larger groups use the mapped
  // read-only tables. Each worker retains the same fixed tile workspace.
  if (tokens_count == 128) {
    dma_copy(ids, ids_ddr, 4096);
    dma_copy(scores, scores_ddr, 4096);
  }
  if (tokens_count > 128)
    qurt_mem_cache_clean(
        uintptr_t(scores_ddr),
        tokens_count * 8 * 4,
        QURT_MEM_CACHE_INVALIDATE,
        QURT_MEM_DCACHE);
  const float* all_scores = tokens_count == 128 ? scores : scores_ddr;
  const uint8_t* bank = sync->bank;
  const auto* offsets = reinterpret_cast<const uint64_t*>(bank + 32);
  auto* input_codes =
      workspace + moe_prefill_vtcm::inputCodesOffset(tokens_count);
  auto* input_scales =
      reinterpret_cast<float*>(shared_aux + Layout::kInputScalesOffset);
  const int first_token = worker * (tokens_count / count);
  int local[Layout::kBatchRows];
  for (unsigned i = 0; i < Layout::kBatchRows; i++)
    local[i] = i;
  // Worker 0 owns the shared CSR; stream scratch remains private per worker.
  auto* route_offsets =
      reinterpret_cast<uint32_t*>(shared_aux + Layout::kRouteOffsetsOffset);
  auto* assignments =
      reinterpret_cast<uint16_t*>(shared_aux + Layout::kAssignmentsOffset);
  if (worker == 0) {
    unsigned counts[256]{}, cursor[256];
    if (tokens_count > 128)
      qurt_mem_cache_clean(
          uintptr_t(ids_ddr),
          tokens_count * 8 * 4,
          QURT_MEM_CACHE_INVALIDATE,
          QURT_MEM_DCACHE);
    const auto* all_ids = tokens_count == 128 ? ids : ids_ddr;
    for (int i = 0; i < valid_tokens * 8; i++) {
      if (unsigned(all_ids[i]) >= 256)
        write(&sync->error, 31);
      else
        counts[all_ids[i]]++;
    }
    route_offsets[0] = 0;
    for (int e = 0; e < 256; e++) {
      route_offsets[e + 1] = route_offsets[e] + counts[e];
      cursor[e] = route_offsets[e];
      if (counts[e] > unsigned(valid_tokens))
        write(&sync->error, 31);
    }
    for (int i = 0; i < valid_tokens * 8; i++)
      if (unsigned(all_ids[i]) < 256)
        assignments[cursor[all_ids[i]]++] = i;
  }
  for (int first = first_token; first < first_token + int(tokens_count / count);
       first += 16) {
    dma_copy(packed, x + first * 2048, 16 * 2048 * 4);
    prepare_activations(
        packed,
        input_scales + first * 2,
        reinterpret_cast<float*>(packed),
        2048,
        local,
        16,
        2048,
        1024,
        true);
    for (int m = 0; m < 16; m++)
      if constexpr (Layout::kInputCodeBytes == 1) {
        for (int k = 0; k < 2048; k += 128) {
          const auto a = Q6_Vh_vpacke_VwVw(
              vmem(packed + (m * 2048 + k + 32) * 4),
              vmem(packed + (m * 2048 + k) * 4));
          const auto b = Q6_Vh_vpacke_VwVw(
              vmem(packed + (m * 2048 + k + 96) * 4),
              vmem(packed + (m * 2048 + k + 64) * 4));
          vmem(input_codes + (first + m) * 2048 + k) = Q6_Vb_vpacke_VhVh(b, a);
        }
      } else {
        for (int k = 0; k < 2048; k += 64) {
          const auto first_code = vmem(packed + (m * 2048 + k) * 4),
                     second_code = vmem(packed + (m * 2048 + k + 32) * 4);
          vmem(input_codes + ((first + m) * 2048 + k) * 2) =
              Q6_Vh_vpacke_VwVw(second_code, first_code);
        }
      }
  }
  increment(&sync->prepared);
  await(&sync->prepared, count);
  auto error = read(&sync->error);
  auto* expert_order = reinterpret_cast<uint16_t*>(base + Layout::kOrderOffset);
  auto* ready = reinterpret_cast<uint32_t*>(base + Layout::kReadyOffset);
  if (streaming && !error) {
    dma_copy(expert_order, bank + expert_stream::kOrderOffset, 512);
    dma_copy(ready, bank + expert_stream::kReadyOffset, 1024);
  }
  while (!error && !read(&sync->error)) {
    const unsigned index = increment(&sync->next);
    if (index >= (streaming ? unsigned(descriptor[5]) : 256u))
      break;
    const unsigned expert = streaming ? expert_order[index] : index;
    if (expert >= 256) {
      error = 58;
      write(&sync->error, error);
      break;
    }
    if (streaming) {
      // Each reader publishes only its own payload. Ready experts come first;
      // a slow miss holds neither the other HVX workers nor completed results.
      const auto deadline = HAP_perf_get_qtimer_count() + 5 * 19200000ull;
      while (!ready[expert] && !read(&sync->error)) {
        const unsigned line = expert & ~31u;
        dma_copy(
            ready + line,
            bank + expert_stream::kReadyOffset + line * sizeof(uint32_t),
            128);
        if (HAP_perf_get_qtimer_count() > deadline) {
          error = 59;
          break;
        }
        asm volatile("pause(#32)");
      }
      if (error || ready[expert] != expert_stream::kReady) {
        error = error ? error : 60;
        write(&sync->error, error);
        break;
      }
    }
    int tokens[1024], slots[1024];
    // 同一个专家的 token 连续处理，复用同一权重；offset 为 0 表示不属于当前批。
    const int total = route_offsets[expert + 1] - route_offsets[expert];
    if (!total || !offsets[expert])
      continue;
    increment(&sync->executed);
    __atomic_fetch_add(&sync->assignments, unsigned(total), __ATOMIC_ACQ_REL);
    for (int i = 0; i < total; i++) {
      const int assignment = assignments[route_offsets[expert] + i];
      tokens[i] = assignment >> 3;
      slots[i] = assignment & 7;
    }
    const uint64_t offset = offsets[expert];
    const uint8_t* expert_data = (offset & expert_stream::kResident)
        ? sync->resident_bank + (offset & ~expert_stream::kResident)
        : bank + offset;
    auto* header = reinterpret_cast<uint32_t*>(base + Layout::kHeaderOffset);
    // 专家头与 prepare_experts.py 的 12×UINT32 ABI 一致；
    // GU 的 codes/scales/sums 在 [4/5/6]，down 在
    // [7/8/9]，偏移以专家起点为基准。
    dma_copy(header, expert_data, 128);
    const int width = header[1], down_k = (width + 127) / 128 * 128;
    auto* gu_meta = base + Layout::kMetaOffset;
    auto* down_meta = base + Layout::kDownMetaOffset;
    dma_copy(gu_meta, expert_data + header[5], header[7] - header[5]);
    dma_copy(down_meta, expert_data + header[8], header[3] - header[8]);
    for (int begin = 0; begin < total; begin += Layout::kBatchRows) {
      const int rows = std::min(int(Layout::kBatchRows), total - begin);
      if constexpr (Layout::kInputCodeBytes == 1) {
        for (int m = 0; m < rows; m += 2) {
          for (int r = m; r < std::min(m + 2, rows); ++r) {
            const int token = tokens[begin + r];
            activation_scales[r * 2] = input_scales[token * 2];
            activation_scales[r * 2 + 1] = input_scales[token * 2 + 1];
          }
          pack_a8_pair(
              packed,
              input_codes + tokens[begin + m] * 2048,
              m + 1 < rows ? input_codes + tokens[begin + m + 1] * 2048
                           : nullptr,
              m,
              2048);
        }
      } else {
        for (int m = 0; m < rows; m++) {
          const int token = tokens[begin + m];
          activation_scales[m * 2] = input_scales[token * 2];
          activation_scales[m * 2 + 1] = input_scales[token * 2 + 1];
          for (int k = 0; k < 2048; k += 128) {
            const HVX_Vector codes[] = {
                vmem(input_codes + (token * 2048 + k) * 2),
                vmem(input_codes + (token * 2048 + k + 64) * 2)};
            for (int half = 0; half < 2; half++) {
              const auto pair = Q6_Ww_vunpack_Vh(codes[half]);
              auto* target = packed + (m / 32) * 2048 * 64 +
                  (k + half * 64) / 32 * 2048 + (m % 32 / 2) * 128;
              if (m % 2) {
                vmem(target) = Q6_V_vor_VV(
                    vmem(target), Q6_Vw_vasl_VwR(Q6_V_lo_W(pair), 24));
                vmem(target + 2048) = Q6_V_vor_VV(
                    vmem(target + 2048), Q6_Vw_vasl_VwR(Q6_V_hi_W(pair), 24));
              } else {
                vmem(target) = Q6_Vw_vasl_VwR(Q6_V_lo_W(pair), 8);
                vmem(target + 2048) = Q6_Vw_vasl_VwR(Q6_V_hi_W(pair), 8);
              }
            }
          }
        }
      }
#if QCOM_HTP_V81
      if (width == 512)
        projection<1024, 2048, 1024, false>(
            request,
            expert_data + header[4],
            reinterpret_cast<const float*>(gu_meta),
            reinterpret_cast<const int16_t*>(gu_meta + header[6] - header[5]),
            2 * width,
            2048,
            1024,
            rows,
            activation_scales,
            gu,
            512,
            false,
            nullptr,
            nullptr,
            nullptr);
      else
#endif
        projection(
            request,
            expert_data + header[4],
            reinterpret_cast<const float*>(gu_meta),
            reinterpret_cast<const int16_t*>(gu_meta + header[6] - header[5]),
            2 * width,
            2048,
            1024,
            rows,
            activation_scales,
            gu,
            512,
            false,
            nullptr,
            nullptr,
            nullptr);
      // GU overwrites gate with SwiGLU when its matching up block arrives.
      for (int m = 0; m < rows; m++)
        memset(middle + m * 512 + width, 0, (512 - width) * 4);
      prepare_activations(
          packed, activation_scales, middle, 512, local, rows, down_k, 512);
      auto* down_output = route_output;
#if QCOM_HTP_V81
      if (width == 512)
        projection<2048, 512, 512, true>(
            request,
            expert_data + header[7],
            reinterpret_cast<const float*>(down_meta),
            reinterpret_cast<const int16_t*>(down_meta + header[9] - header[8]),
            2048,
            down_k,
            512,
            rows,
            activation_scales,
            down_output,
            2048,
            true,
            tokens + begin,
            slots + begin,
            all_scores);
      else
#endif
        projection(
            request,
            expert_data + header[7],
            reinterpret_cast<const float*>(down_meta),
            reinterpret_cast<const int16_t*>(down_meta + header[9] - header[8]),
            2048,
            down_k,
            512,
            rows,
            activation_scales,
            down_output,
            2048,
            true,
            tokens + begin,
            slots + begin,
            all_scores);
    }
  }
  increment(&sync->done);
  await(&sync->go, 2);
  error = read(&sync->error);
  // 首/中间批保留分路结果，仅单批或末批按 Top8 rank 合并，并加一次
  // shared/residual。
  if (!error && (phase == 0 || phase == 3))
    for (unsigned t = worker; t < unsigned(tokens_count); t += count)
      for (int j = 0; j < 2048; j += 32) {
        if (t >= unsigned(valid_tokens)) {
          vmem(output + t * 2048 + j) = Q6_V_vzero();
          continue;
        }
        auto sum = Q6_V_vzero();
        for (int s = 0; s < 8; s++)
          sum = Q6_Vsf_vadd_VsfVsf(
              sum, vmem(route_output + (t * 8 + s) * 2048 + j));
        auto result = Q6_Vsf_vadd_VsfVsf(sum, vmem(shared + t * 2048 + j));
        if (sync->residual)
          result =
              Q6_Vsf_vadd_VsfVsf(result, vmem(sync->residual + t * 2048 + j));
        vmem(output + t * 2048 + j) = result;
      }
  increment(&sync->combined);
  await(&sync->go, 3);
  increment(&sync->departed);
  return error;
}
uint32_t execute_integer_moe(
    QHPI_RuntimeHandle* handle,
    uint32_t output_count,
    QHPI_Tensor** outputs,
    uint32_t input_count,
    const QHPI_Tensor* const* inputs) {
  const auto* descriptor =
      static_cast<const int32_t*>(native_qhpi::tensor_raw_data(inputs[4]));
  if constexpr (moe_prefill_vtcm::kCompact)
    if (expert_stream::token_count(descriptor[3]) > 128)
      return execute_integer_moe_impl<true>(
          handle, output_count, outputs, input_count, inputs);
  return execute_integer_moe_impl<false>(
      handle, output_count, outputs, input_count, inputs);
}
