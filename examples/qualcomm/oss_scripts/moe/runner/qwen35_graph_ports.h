/*
 * This file is part of LuxiInfer.
 * Copyright (c) 2026 深圳陆兮科技有限公司 (LuxiTech Co., Ltd.)
 * SPDX-License-Identifier: LicenseRef-LuxiTech-NC
 *
 * See LICENSES/LicenseRef-LuxiTech-NC.txt for the full terms.
 * Commercial use requires a separate written license: https://www.luxitech.cn/
 */

#pragma once

#include <nlohmann/json.hpp>
#include <filesystem>
#include <fstream>
#include <map>
#include <stdexcept>
#include "qnn/shared/graph_resolver.h"

namespace moe {
inline GraphPorts read_qwen_graph_ports(
    const std::filesystem::path& directory,
    const std::string& name,
    const nlohmann::json& ports,
    bool linear,
    bool valid_length) {
  const auto fail = [&](const std::string& detail) {
    throw std::invalid_argument(name + ": " + detail);
  };
  if (!ports.is_object() || ports.size() != 2 || !ports.contains("inputs") ||
      !ports.contains("outputs"))
    fail("invalid ports");
  const auto method = name.substr(name.find('_') + 1);
  const std::vector<std::string> router{
      "expert_ids", "expert_scores", "shared_expert"};
  std::vector<std::string> ins{"hidden"}, outs{"hidden", "residual"};
  if (method == "prefill_router") {
    outs = router;
  } else {
    if (method != "prefill_attention" && method != "decode")
      fail("unknown Qwen method");
    if (!linear)
      ins.insert(ins.end(), {"cos", "sin", "mask"});
    const std::vector<std::string> state = linear
        ? std::vector<std::string>{"conv_state", "recurrent_state"}
        : std::vector<std::string>{"key", "value"};
    ins.insert(ins.end(), state.begin(), state.end());
    outs.insert(outs.end(), state.begin(), state.end());
    if (method == "prefill_attention" && linear && valid_length)
      ins.push_back("last_token_index");
    if (method == "decode")
      outs.insert(outs.end(), router.begin(), router.end());
  }
  std::ifstream file(directory / (name + ".io"), std::ios::binary);
  uint32_t counts[2]{};
  if (!file.read(reinterpret_cast<char*>(counts), sizeof(counts)))
    fail("missing IO order");
  GraphPorts result;
  result.input_count = counts[0];
  result.output_count = counts[1];
  for (int direction = 0; direction < 2; ++direction) {
    const auto& roles = ports.at(direction ? "outputs" : "inputs");
    const auto& required = direction ? outs : ins;
    const size_t count = counts[direction];
    if (!roles.is_array() || count != roles.size() ||
        (!direction && count != required.size()))
      fail("port count disagrees with IO order");
    std::vector<uint32_t> order(count);
    if (!file.read(
            reinterpret_cast<char*>(order.data()), count * sizeof(uint32_t)))
      fail("truncated IO order");
    std::vector<bool> seen(count);
    std::map<std::string, uint32_t> positions;
    for (size_t i = 0; i < count; ++i) {
      if (order[i] >= count || seen[order[i]] || !roles[i].is_string() ||
          roles[i].get_ref<const std::string&>().empty() ||
          !positions.emplace(roles[i].get<std::string>(), i).second)
        fail("invalid port role or IO order");
      seen[order[i]] = true;
    }
    auto& bound = direction ? result.outputs : result.inputs;
    for (const auto& role : required) {
      const auto it = positions.find(role);
      if (it == positions.end())
        fail("missing port role " + role);
      bound.push_back({role, order[it->second], it->second});
    }
  }
  if (file.peek() != std::ifstream::traits_type::eof())
    fail("trailing IO order");
  return result;
}
} // namespace moe
