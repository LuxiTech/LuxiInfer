/*
 * This file is part of LuxiInfer.
 * Copyright (c) 2026 深圳陆兮科技有限公司 (LuxiTech Co., Ltd.)
 * SPDX-License-Identifier: LicenseRef-LuxiTech-NC
 *
 * See LICENSES/LicenseRef-LuxiTech-NC.txt for the full terms.
 * Commercial use requires a separate written license: https://www.luxitech.cn/
 */

#if defined(__hexagon__) || !defined(ANDROID)
#include "../kernels/DeltaNetU16.h"
#include "OpRegistration.h"

#ifndef THIS_PKG_NAME_STR
#define STRINGIZE_DETAIL(X) #X
#define STRINGIZE(X) STRINGIZE_DETAIL(X)
#define THIS_PKG_NAME_STR STRINGIZE(THIS_PKG_NAME)
#endif

static float deltanetCoreQhpiCost(
    const uint32_t num_inputs,
    const QHPI_Tensor* const* inputs) {
  if (num_inputs < 3) {
    return 1.0f;
  }
  const QHPI_Shape query_shape = qhpi_tensor_shape(inputs[0]);
  const QHPI_Shape value_shape = qhpi_tensor_shape(inputs[2]);
  if (query_shape.rank != 4 || value_shape.rank != 4) {
    return 1.0f;
  }
  const float batch = static_cast<float>(query_shape.dims[0]);
  const float seq_len = static_cast<float>(query_shape.dims[1]);
  const float heads = static_cast<float>(query_shape.dims[2]);
  const float key_dim = static_cast<float>(query_shape.dims[3]);
  const float value_dim = static_cast<float>(value_shape.dims[3]);
  return std::max(1024.0f, batch * seq_len * heads * key_dim * value_dim);
}

// 适配带 RuntimeHandle 的 QHPI cost 回调签名，复用上面的形状代价估计。
static float deltanetCoreQhpiCost(
    QHPI_RuntimeHandle*,
    const uint32_t num_inputs,
    const QHPI_Tensor* const* inputs) {
  return deltanetCoreQhpiCost(num_inputs, inputs);
}

template <bool StateResident, bool DecodeGate = false>
static uint32_t deltanetCoreQhpiQUint16(
    QHPI_RuntimeHandle* handle,
    uint32_t num_outputs,
    QHPI_Tensor** outputs,
    uint32_t num_inputs,
    const QHPI_Tensor* const* inputs) {
  if (num_inputs != (DecodeGate ? 8u : 6u) || num_outputs != 2) {
    return QHPI_ERROR_FATAL;
  }

  const QHPI_Shape query_shape = qhpi_tensor_shape(inputs[0]);
  const QHPI_Shape key_shape = qhpi_tensor_shape(inputs[1]);
  const QHPI_Shape value_shape = qhpi_tensor_shape(inputs[2]);
  const QHPI_Shape decay_shape = qhpi_tensor_shape(inputs[3]);
  const QHPI_Shape beta_shape = qhpi_tensor_shape(inputs[4]);
  const QHPI_Shape recurrent_shape = qhpi_tensor_shape(inputs[5]);
  if (query_shape.rank != 4 || key_shape.rank != 4 || value_shape.rank != 4 ||
      recurrent_shape.rank != 4 ||
      (decay_shape.rank != 3 && decay_shape.rank != 4) ||
      (beta_shape.rank != 3 && beta_shape.rank != 4)) {
    return QHPI_ERROR_FATAL;
  }

  const size_t batch = query_shape.dims[0];
  const size_t seq_len = query_shape.dims[1];
  const size_t heads = query_shape.dims[2];
  const size_t key_dim = query_shape.dims[3];
  const size_t value_dim = value_shape.dims[3];
  if (batch == 0 || seq_len == 0 || heads == 0 || key_dim == 0 ||
      value_dim == 0 || key_dim > kMaxDeltaNetDim ||
      value_dim > kMaxDeltaNetDim) {
    return QHPI_UNSUPPORTED;
  }
  if (key_shape.dims[0] != batch || key_shape.dims[1] != seq_len ||
      key_shape.dims[2] != heads || key_shape.dims[3] != key_dim ||
      value_shape.dims[0] != batch || value_shape.dims[1] != seq_len ||
      value_shape.dims[2] != heads || recurrent_shape.dims[0] != batch ||
      recurrent_shape.dims[1] != heads || recurrent_shape.dims[2] != key_dim ||
      recurrent_shape.dims[3] != value_dim ||
      !op_utils::hasTimeHeadLayout(decay_shape, batch, seq_len, heads) ||
      !op_utils::hasTimeHeadLayout(beta_shape, batch, seq_len, heads)) {
    return QHPI_ERROR_FATAL;
  }

  const QHPI_Quant_Parameters query_q = qhpi_tensor_quant_parameters(inputs[0]);
  const QHPI_Quant_Parameters key_q = qhpi_tensor_quant_parameters(inputs[1]);
  const QHPI_Quant_Parameters value_q = qhpi_tensor_quant_parameters(inputs[2]);
  DecodeGateTable decay_lookup;
  QHPI_Quant_Parameters decay_q = qhpi_tensor_quant_parameters(inputs[3]);
  if constexpr (DecodeGate) {
    const auto table = qhpi_tensor_shape(inputs[6]);
    const auto grid = qhpi_tensor_shape(inputs[7]);
    if (seq_len != 1 || table.rank != 4 || table.dims[0] != 1 ||
        table.dims[3] != 128 || grid.rank != 4 || grid.dims[3] != 4) {
      return QHPI_UNSUPPORTED;
    }
    if (table.dims[2] == 1) {
      const size_t rows = table.dims[1];
      if (rows > SIZE_MAX / sizeof(uint32_t) / 128) {
        return QHPI_UNSUPPORTED;
      }
      decay_lookup.word_count = rows * 128;
      if (heads >
          decay_lookup.word_count / (2 * DecodeGateTable::kBlocksPerHead)) {
        return QHPI_UNSUPPORTED;
      }
      decay_lookup.directory_words =
          heads * 2 * DecodeGateTable::kBlocksPerHead;
    } else if (
        table.dims[2] != 256 || table.dims[1] != heads ||
        heads > SIZE_MAX / (65536 * sizeof(uint16_t))) {
      return QHPI_UNSUPPORTED;
    }
    const auto* parameters =
        static_cast<const float*>(qhpi_tensor_raw_data(inputs[7]));
    const auto activation_q = qhpi_tensor_quant_parameters(inputs[3]);
    if (activation_q.stepsize != parameters[0] ||
        activation_q.zero_offset != int32_t(parameters[1]))
      return QHPI_UNSUPPORTED;
    decay_q = {int32_t(parameters[3]), parameters[2]};
    decay_lookup.words =
        static_cast<const uint32_t*>(qhpi_tensor_raw_data(inputs[6]));
  }
  const QHPI_Quant_Parameters beta_q = qhpi_tensor_quant_parameters(inputs[4]);
  const QHPI_Quant_Parameters recurrent_state_q =
      qhpi_tensor_quant_parameters(inputs[5]);
  const QHPI_Quant_Parameters output_q =
      qhpi_tensor_quant_parameters(outputs[0]);
  const QHPI_Quant_Parameters state_q =
      qhpi_tensor_quant_parameters(outputs[1]);
  if (!op_utils::isValidQuant(query_q) || !op_utils::isValidQuant(key_q) ||
      !op_utils::isValidQuant(value_q) || !op_utils::isValidQuant(decay_q) ||
      !op_utils::isValidQuant(beta_q) ||
      !op_utils::isValidQuant(recurrent_state_q) ||
      !op_utils::isValidQuant(output_q) || !op_utils::isValidQuant(state_q)) {
    return QHPI_ERROR_FATAL;
  }

  const uint32_t num_slices = std::max<uint32_t>(qhpi_num_slices(handle), 1);
  const uint32_t slice = qhpi_slice_number(handle);
  const size_t value_tile_count = deltanetQhpiValueTileCount(
      batch * heads, num_slices, value_dim, 128 / sizeof(uint16_t));
  const bool success = deltanetCoreQhpiRunQUint16<StateResident, DecodeGate>(
      static_cast<uint16_t*>(qhpi_tensor_raw_data(outputs[0])),
      static_cast<uint16_t*>(qhpi_tensor_raw_data(outputs[1])),
      static_cast<const uint16_t*>(qhpi_tensor_raw_data(inputs[0])),
      static_cast<const uint16_t*>(qhpi_tensor_raw_data(inputs[1])),
      static_cast<const uint16_t*>(qhpi_tensor_raw_data(inputs[2])),
      static_cast<const uint16_t*>(qhpi_tensor_raw_data(inputs[3])),
      static_cast<const uint16_t*>(qhpi_tensor_raw_data(inputs[4])),
      static_cast<const uint16_t*>(qhpi_tensor_raw_data(inputs[5])),
      query_q,
      key_q,
      value_q,
      decay_q,
      beta_q,
      recurrent_state_q,
      output_q,
      state_q,
      decay_shape,
      beta_shape,
      batch,
      seq_len,
      heads,
      key_dim,
      value_dim,
      slice,
      num_slices,
      value_tile_count,
      decay_lookup);
  return success ? QHPI_SUCCESS : QHPI_ERROR_FATAL;
}

// 量化 core 的六输入均为 DDR 中的 QUInt16，各自零点和尺度从 tensor 元数据读取。
static QHPI_Tensor_Signature_v1 deltanet_core_quint16_inputs[] = {
    {QHPI_QUINT16,
     QHPI_LAYOUT_FLAT_4,
     QHPI_STORAGE_DIRECT,
     QHPI_MEM_LOC_DDR_ONLY},
    {QHPI_QUINT16,
     QHPI_LAYOUT_FLAT_4,
     QHPI_STORAGE_DIRECT,
     QHPI_MEM_LOC_DDR_ONLY},
    {QHPI_QUINT16,
     QHPI_LAYOUT_FLAT_4,
     QHPI_STORAGE_DIRECT,
     QHPI_MEM_LOC_DDR_ONLY},
    {QHPI_QUINT16,
     QHPI_LAYOUT_FLAT_4,
     QHPI_STORAGE_DIRECT,
     QHPI_MEM_LOC_DDR_ONLY},
    {QHPI_QUINT16,
     QHPI_LAYOUT_FLAT_4,
     QHPI_STORAGE_DIRECT,
     QHPI_MEM_LOC_DDR_ONLY},
    {QHPI_QUINT16,
     QHPI_LAYOUT_FLAT_4,
     QHPI_STORAGE_DIRECT,
     QHPI_MEM_LOC_DDR_ONLY},
};

// DDR 量化输出 signature：y 和最终 state 均为 QUInt16。
static QHPI_Tensor_Signature_v1 deltanet_core_quint16_outputs[] = {
    {QHPI_QUINT16,
     QHPI_LAYOUT_FLAT_4,
     QHPI_STORAGE_DIRECT,
     QHPI_MEM_LOC_DDR_ONLY},
    {QHPI_QUINT16,
     QHPI_LAYOUT_FLAT_4,
     QHPI_STORAGE_DIRECT,
     QHPI_MEM_LOC_DDR_ONLY},
};

// 只有 final_state 放入 VTCM；y 和所有输入仍在 DDR。
// QNN 分配完整常驻 state 并管理图输出传输，本 kernel 未实现手动 DMA。
static QHPI_Tensor_Signature_v1 deltanet_core_quint16_vtcm_outputs[] = {
    {QHPI_QUINT16,
     QHPI_LAYOUT_FLAT_4,
     QHPI_STORAGE_DIRECT,
     QHPI_MEM_LOC_DDR_ONLY},
    {QHPI_QUINT16,
     QHPI_LAYOUT_FLAT_4,
     QHPI_STORAGE_DIRECT,
     QHPI_MEM_LOC_TCM_ONLY},
};

static QHPI_Kernel_v1 deltanet_core_kernels[] = {
    {.function_name = THIS_PKG_NAME_STR "::DeltaNetCore.quint16.fixed",
     .function = deltanetCoreQhpiQUint16<false>,
     .resources = QHPI_RESOURCE_HVX,
     .source_destructive = false,
     .multithreaded = true,
     .variable_inputs = false,
     .variable_outputs = false,
     .min_inputs = 6,
     .input_signature = deltanet_core_quint16_inputs,
     .min_outputs = 2,
     .output_signature = deltanet_core_quint16_outputs,
     .cost_function = deltanetCoreQhpiCost,
     .sync_block_size = 0,
     .precomputed_data_size = 0,
     .do_precomputation_function = nullptr,
     .function_with_precomputed_data = nullptr,
     .predicate = nullptr},
};

// 新 VTCM：<true> 使用相同优化内核，区别是常驻 state 和首步拷贝。
static QHPI_Kernel_v1 deltanet_core_vtcm_kernels[] = {
    {.function_name = THIS_PKG_NAME_STR "::DeltaNetCoreVtcm.quint16.hvx",
     .function = deltanetCoreQhpiQUint16<true>,
     .resources = QHPI_RESOURCE_HVX,
     .source_destructive = false,
     .multithreaded = true,
     .variable_inputs = false,
     .variable_outputs = false,
     .min_inputs = 6,
     .input_signature = deltanet_core_quint16_inputs,
     .min_outputs = 2,
     .output_signature = deltanet_core_quint16_vtcm_outputs,
     .cost_function = deltanetCoreQhpiCost,
     .sync_block_size = 0,
     .precomputed_data_size = 0,
     .do_precomputation_function = nullptr,
     .function_with_precomputed_data = nullptr,
     .predicate = nullptr},
};

static QHPI_Tensor_Signature_v1 gated_inputs[] = {
    {QHPI_QUINT16,
     QHPI_LAYOUT_FLAT_4,
     QHPI_STORAGE_DIRECT,
     QHPI_MEM_LOC_DDR_OR_TCM},
    {QHPI_QUINT16,
     QHPI_LAYOUT_FLAT_4,
     QHPI_STORAGE_DIRECT,
     QHPI_MEM_LOC_DDR_OR_TCM},
    {QHPI_QUINT16,
     QHPI_LAYOUT_FLAT_4,
     QHPI_STORAGE_DIRECT,
     QHPI_MEM_LOC_DDR_OR_TCM},
    {QHPI_QUINT16,
     QHPI_LAYOUT_FLAT_4,
     QHPI_STORAGE_DIRECT,
     QHPI_MEM_LOC_DDR_OR_TCM},
    {QHPI_QUINT16,
     QHPI_LAYOUT_FLAT_4,
     QHPI_STORAGE_DIRECT,
     QHPI_MEM_LOC_DDR_OR_TCM},
    {QHPI_QUINT16,
     QHPI_LAYOUT_FLAT_4,
     QHPI_STORAGE_DIRECT,
     QHPI_MEM_LOC_DDR_OR_TCM},
    {QHPI_INT32,
     QHPI_LAYOUT_FLAT_4,
     QHPI_STORAGE_DIRECT,
     QHPI_MEM_LOC_DDR_ONLY},
    {QHPI_FLOAT32,
     QHPI_LAYOUT_FLAT_4,
     QHPI_STORAGE_DIRECT,
     QHPI_MEM_LOC_DDR_OR_TCM}};
static QHPI_Kernel_v1 gated_kernels[] = {
    {.function_name = THIS_PKG_NAME_STR "::DeltaNetCoreGatedVtcm.quint16.hvx",
     .function = deltanetCoreQhpiQUint16<true, true>,
     .resources = QHPI_RESOURCE_HVX,
     .source_destructive = false,
     .multithreaded = true,
     .min_inputs = 8,
     .input_signature = gated_inputs,
     .min_outputs = 2,
     .output_signature = deltanet_core_quint16_vtcm_outputs,
     .cost_function = deltanetCoreQhpiCost}};
static QHPI_OpInfo_v1 deltanet_qhpi_ops[] = {
    {.name = THIS_PKG_NAME_STR "::DeltaNetCoreGatedVtcm",
     .num_kernels = 1,
     .kernels = gated_kernels},
    {.name = THIS_PKG_NAME_STR "::DeltaNetCoreVtcm",
     .num_kernels = sizeof(deltanet_core_vtcm_kernels) /
         sizeof(deltanet_core_vtcm_kernels[0]),
     .kernels = deltanet_core_vtcm_kernels,
     .early_rewrite = nullptr,
     .shape_required = nullptr,
     .shape_legalized = nullptr,
     .build_tile = nullptr,
     .late_rewrite = nullptr},
    {.name = THIS_PKG_NAME_STR "::DeltaNetCore",
     .num_kernels =
         sizeof(deltanet_core_kernels) / sizeof(deltanet_core_kernels[0]),
     .kernels = deltanet_core_kernels,
     .early_rewrite = nullptr,
     .shape_required = nullptr,
     .shape_legalized = nullptr,
     .build_tile = nullptr,
     .late_rewrite = nullptr},
};

// 向 QHPI 注册上述算子名称及各自的 kernel/signature/cost 元数据。
// 由 OpPackage 接口初始化时调用，供 QNN 选择 DSP/x86 实现；本函数不执行
// recurrence。
void register_deltanet_qhpi_ops() {
  qhpi_register_ops_v1(
      sizeof(deltanet_qhpi_ops) / sizeof(deltanet_qhpi_ops[0]),
      deltanet_qhpi_ops,
      THIS_PKG_NAME_STR);
}

#else

// Android 桥接库的空入口：保留统一链接符号，实际 QHPI 计算内核在 DSP/x86
// 编译分支中。 这里不执行计算，也不是 CPU 推理回退实现。
void register_deltanet_qhpi_ops() {}

#endif
