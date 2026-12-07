/*
 * This file is part of LuxiInfer.
 * Copyright (c) 2026 深圳陆兮科技有限公司 (LuxiTech Co., Ltd.)
 * SPDX-License-Identifier: LicenseRef-LuxiTech-NC
 *
 * See LICENSES/LicenseRef-LuxiTech-NC.txt for the full terms.
 * Commercial use requires a separate written license: https://www.luxitech.cn/
 */

#pragma once

#include <executorch/backends/qualcomm/runtime/QnnExecuTorch.h>
#include <executorch/examples/qualcomm/custom_op/attention_support/cache.h>

#ifdef __ANDROID__
#include <executorch/backends/qualcomm/runtime/QnnDevice.h>

// Older backend libraries cannot report which package was registered.
#pragma weak QnnExecuTorchHasHtpOpPackageAbi
#endif

namespace example {

struct MappedAttentionCapabilities {
  bool per_layer_packed_kv8 = false;
  bool legacy_qwen3_packed_kv8 = false;
  bool delayed_mapping = false;
  bool eager_d256_kv8 = false;
};

inline MappedAttentionCapabilities registered_attention_capabilities(
    int32_t capacity) {
  MappedAttentionCapabilities caps;
#ifdef __ANDROID__
  if (capacity <= 0 || capacity > 16384 || !QnnExecuTorchHasHtpOpPackageAbi)
    return caps;
  const auto arch = executorch::backends::qnn::DeviceProbe::detect().htp_arch;
  if (arch != 79 && arch != 81)
    return caps;
  const auto has = [](const char* abi) {
    return QnnExecuTorchHasHtpOpPackageAbi(
        "DeltaNetOpPackageInterfaceProvider", abi);
  };
  // Pre-marker packages exported LayerMappings::pin when bit 30 support
  // was added. V81's compact shape check and PackedKv8::append were
  // introduced later, together with its single-FD descriptor ABI.
  caps.delayed_mapping = has(ET_ATTENTION_DELAYED_MAPPING_ABI) ||
      has("_ZN9attention13LayerMappings3pinEPKlS2_RKNS_13ConfigurationE");
  caps.per_layer_packed_kv8 = arch == 79
      ? has(ET_ATTENTION_V79_PACKED_KV8_ABI)
      : has(ET_ATTENTION_V81_PACKED_KV8_SHAPES_ABI);
  caps.eager_d256_kv8 = arch == 81 && caps.per_layer_packed_kv8 &&
      has(ET_ATTENTION_V81_EAGER_D256_KV8_ABI);
  if (arch == 81 && !caps.per_layer_packed_kv8) {
    caps.legacy_qwen3_packed_kv8 = has(ET_ATTENTION_V81_PACKED_KV8_ABI) ||
        (caps.delayed_mapping &&
         has("_ZNK9attention8Geometry17compact_kv8_shapeEv") &&
         has("_ZNK9attention9PackedKv86appendEjjjjPKhS2_"));
  }
  caps.delayed_mapping |= caps.per_layer_packed_kv8 || caps.legacy_qwen3_packed_kv8;
#else
  (void)capacity;
#endif
  return caps;
}

} // namespace example
