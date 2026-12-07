/*
 * This file is part of LuxiInfer.
 * Copyright (c) 2026 深圳陆兮科技有限公司 (LuxiTech Co., Ltd.)
 * SPDX-License-Identifier: LicenseRef-LuxiTech-NC
 *
 * See LICENSES/LicenseRef-LuxiTech-NC.txt for the full terms.
 * Commercial use requires a separate written license: https://www.luxitech.cn/
 */

#pragma once

#include "qnn/qnn_front.h"

namespace moe {
inline bool valid_qwen_port(
    const std::string& role,
    const Qnn_Tensor_t& tensor,
    bool input,
    uint32_t ar) {
  const auto dtype = FIELD(tensor, dataType);
  const auto* dims = FIELD(tensor, dimensions);
  const auto rank = FIELD(tensor, rank);
  const auto shape = [&](std::initializer_list<uint32_t> expected) {
    return rank == expected.size() &&
        std::equal(expected.begin(), expected.end(), dims);
  };
  if (role == "hidden" || role == "residual" || role == "shared_expert")
    return dtype == QNN_DATATYPE_FLOAT_32 && shape({1, ar, 2048});
  if (role == "expert_ids" || role == "expert_scores")
    return shape({1, ar, 8}) &&
        dtype ==
        (role == "expert_ids" ? QNN_DATATYPE_INT_32 : QNN_DATATYPE_FLOAT_32);
  if (role == "cos" || role == "sin")
    return dtype == QNN_DATATYPE_FLOAT_32 && shape({ar, 32});
  if (role == "last_token_index")
    return dtype == QNN_DATATYPE_INT_32 && shape({1});
  if (role == "conv_state")
    return dtype == QNN_DATATYPE_UFIXED_POINT_16 && shape({1, 8192, 4});
  if (role == "recurrent_state")
    return dtype == QNN_DATATYPE_UFIXED_POINT_16 && shape({1, 32, 128, 128});
  if (input && dtype == QNN_DATATYPE_INT_32 &&
      (role == "key" || role == "value" || role == "mask"))
    return shape({1, 1, 1, 3});
  if (role == "mask")
    return dtype == QNN_DATATYPE_FLOAT_32 && rank == 4 && dims[0] == 1 &&
        dims[1] == 1 && dims[2] == ar && dims[3] >= ar;
  if (role == "key" || role == "value") {
    const bool key = role == "key";
    const auto seq = key ? 3 : 2;
    return dtype == QNN_DATATYPE_UFIXED_POINT_16 && rank == 4 && dims[0] == 1 &&
        dims[1] == 2 && dims[key ? 2 : 3] == 256 &&
        (input ? dims[seq] > 0 : dims[seq] == ar);
  }
  return false;
}

inline void check_qwen_ports(const Graph& graph, uint32_t ar) {
  if (!graph.shared_binding || !graph.shared_binding->ports)
    return;
  const auto& ports = *graph.shared_binding->ports;
  std::optional<bool> mapped;
  for (bool input : {true, false}) {
    const auto& tensors = input ? graph.inputs : graph.outputs;
    const auto& indices = input ? graph.role_inputs : graph.role_outputs;
    const auto& roles = input ? ports.inputs : ports.outputs;
    for (size_t i = 0; i < roles.size(); ++i) {
      const auto& tensor = tensors.at(indices[i]);
      const auto& role = roles[i].role;
      if (!valid_qwen_port(role, tensor, input, ar))
        throw std::runtime_error(
            graph.name + ": incompatible QNN tensor for " + role);
      if (input && (role == "key" || role == "value" || role == "mask")) {
        const bool descriptor = FIELD(tensor, dataType) == QNN_DATATYPE_INT_32;
        if (mapped && descriptor != *mapped)
          throw std::runtime_error(
              graph.name + ": inconsistent mapped KV/mask ports");
        mapped = descriptor;
      }
    }
  }
}
} // namespace moe
