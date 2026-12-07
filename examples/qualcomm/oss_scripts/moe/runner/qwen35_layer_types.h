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
#include <algorithm>
#include <array>
#include <optional>
#include <stdexcept>

namespace moe {
class Qwen35LayerTypes {
 public:
  void add_group(const nlohmann::json& manifest) {
    const bool typed = manifest.contains("layer_types");
    if (typed_ && *typed_ != typed)
      throw std::invalid_argument("Mixed typed and legacy Qwen graph groups");
    typed_ = typed;
    if (!typed)
      return;
    const auto& layers = manifest.at("layers");
    const auto& types = manifest.at("layer_types");
    if (!layers.is_array() || layers.empty() || !types.is_array() ||
        types.size() != layers.size())
      throw std::invalid_argument(
          "Expected one layer type per Qwen group layer");
    for (size_t i = 0; i < layers.size(); ++i) {
      const auto& layer = layers[i];
      if (!layer.is_number_integer() || layer < 0 || layer >= linear_.size())
        throw std::invalid_argument("Invalid Qwen graph layer index");
      auto& linear = linear_[layer.get<size_t>()];
      if (linear.has_value())
        throw std::invalid_argument("Duplicate Qwen graph layer");
      if (types[i] != "linear_attention" && types[i] != "full_attention")
        throw std::invalid_argument("Unknown Qwen attention layer type");
      linear = types[i] == "linear_attention";
    }
  }

  void validate() const {
    if (typed_.value_or(false) &&
        std::any_of(linear_.begin(), linear_.end(), [](const auto& value) {
          return !value.has_value();
        }))
      throw std::invalid_argument("Incomplete Qwen attention layer types");
  }

  bool is_linear(int layer) const {
    const auto& type = linear_.at(layer);
    return typed_.value_or(false) ? type.value() : layer % 4 != 3;
  }

 private:
  std::optional<bool> typed_;
  std::array<std::optional<bool>, 40> linear_{};
};
} // namespace moe
