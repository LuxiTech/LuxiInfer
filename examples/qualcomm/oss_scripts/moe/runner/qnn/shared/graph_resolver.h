/*
 * This file is part of LuxiInfer.
 * Copyright (c) 2026 深圳陆兮科技有限公司 (LuxiTech Co., Ltd.)
 * SPDX-License-Identifier: LicenseRef-LuxiTech-NC
 *
 * See LICENSES/LicenseRef-LuxiTech-NC.txt for the full terms.
 * Commercial use requires a separate written license: https://www.luxitech.cn/
 */

#pragma once

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

struct GraphPort {
  std::string role;
  uint32_t argument;
  uint32_t logical;
};

struct GraphPorts {
  std::vector<GraphPort> inputs, outputs;
  size_t input_count = 0, output_count = 0;
};

struct SharedGraphBinding {
  std::string directory, name;
  std::optional<GraphPorts> ports = std::nullopt;
};
class SharedGraphResolver {
 public:
  virtual ~SharedGraphResolver() = default;
  virtual std::optional<SharedGraphBinding> resolve_graph(
      const std::string& path) const = 0;
};
