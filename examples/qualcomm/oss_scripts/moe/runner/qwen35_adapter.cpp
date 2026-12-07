/*
 * This file is part of LuxiInfer.
 * Copyright (c) 2026 深圳陆兮科技有限公司 (LuxiTech Co., Ltd.)
 * SPDX-License-Identifier: LicenseRef-LuxiTech-NC
 *
 * See LICENSES/LicenseRef-LuxiTech-NC.txt for the full terms.
 * Commercial use requires a separate written license: https://www.luxitech.cn/
 */

#include <nlohmann/json.hpp>
#include <algorithm>
#include <charconv>
#include <filesystem>
#include <fstream>
#include <map>
#include <stdexcept>
#include <string_view>
#include "model_adapter.h"
#include "qwen35_graph_ports.h"
#include "qwen35_layer_types.h"

namespace moe {
namespace {
class Qwen35Adapter final : public ModelAdapter {
 public:
  Qwen35Adapter(std::string root, const nlohmann::json& chat)
      : root_(std::move(root)) {
    for (const auto& [key, value] : chat.items()) {
      if (key == "stop_token_ids") {
        if (!value.is_array() || value.empty())
          throw std::invalid_argument("Expected nonempty stop_token_ids");
        info_.stop_tokens.clear();
        for (const auto& id : value) {
          if (!id.is_number_integer() || id < 0 || id >= info_.vocabulary)
            throw std::invalid_argument("Stop token outside Qwen vocabulary");
          info_.stop_tokens.push_back(id.get<uint64_t>());
        }
      } else if (key == "thinking_output") {
        info_.thinking_output = value.get<std::string>();
      } else if (auto field = format_.find(key); field != format_.end()) {
        field->second = value.get<std::string>();
      } else {
        throw std::invalid_argument("Unknown Qwen chat setting: " + key);
      }
    }
    if (root_.empty())
      return;
    for (const auto& group : std::filesystem::directory_iterator(root_)) {
      if (!group.is_directory() ||
          group.path().filename().string().rfind("group", 0) != 0)
        continue;
      const auto add = [&](const std::string& method) -> SharedGraphBinding& {
        auto [it, inserted] = graphs_.emplace(
            method, SharedGraphBinding{group.path().string(), method});
        if (!inserted)
          throw std::runtime_error("Duplicate shared graph: " + method);
        return it->second;
      };
      const auto manifest = group.path() / "GRAPHS.json";
      nlohmann::json data = nlohmann::json::object();
      if (std::filesystem::exists(manifest))
        std::ifstream(manifest) >> data;
      layer_types_.add_group(data);
      if (data.contains("graphs") && !data.at("graphs").is_null()) {
        const auto& methods = data.at("graphs");
        if (!methods.is_object())
          throw std::runtime_error(
              "Invalid graph table in " + manifest.string());
        for (const auto& item : methods.items()) {
          auto& binding = add(item.key());
          if (item.value().contains("ports")) {
            const auto end = binding.name.find('_');
            int layer = -1;
            if (end == std::string::npos || end <= 5 ||
                binding.name.compare(0, 5, "layer"))
              throw std::invalid_argument(
                  "Invalid Qwen method " + binding.name);
            const auto parsed = std::from_chars(
                binding.name.data() + 5, binding.name.data() + end, layer);
            if (parsed.ec != std::errc{} ||
                parsed.ptr != binding.name.data() + end || layer < 0 ||
                layer >= info_.layers)
              throw std::invalid_argument(
                  "Invalid Qwen method " + binding.name);
            binding.ports = read_qwen_graph_ports(
                group.path(),
                binding.name,
                item.value().at("ports"),
                layer_types_.is_linear(layer),
                data.value("prefill_valid_length", false));
          }
        }
      } else {
        // Early directory deployments only copied the per-method IO tables.
        for (const auto& file :
             std::filesystem::directory_iterator(group.path()))
          if (file.path().extension() == ".io")
            add(file.path().stem().string());
      }
      if (data.contains("layer_types")) {
        for (int layer : data.at("layers")) {
          const auto prefix = "layer" + std::to_string(layer) + "_";
          for (const char* suffix :
               {"prefill_attention", "prefill_router", "decode"}) {
            const auto graph = graphs_.find(prefix + suffix);
            if (graph == graphs_.end() ||
                graph->second.directory != group.path().string())
              throw std::invalid_argument(
                  "Missing Qwen layer graph: " + prefix + suffix);
          }
        }
      }
    }
    layer_types_.validate();
  }
  bool is_linear(int layer) const override {
    return layer_types_.is_linear(layer);
  }
  std::optional<SharedGraphBinding> resolve_graph(
      const std::string& path) const override {
    if (root_.empty())
      return std::nullopt;
    const std::string_view source(path);
    const auto slash = source.find_last_of('/');
    const auto file = source.substr(slash == source.npos ? 0 : slash + 1);
    if (file == "head.bin")
      return SharedGraphBinding{root_ + "/head", ""};
    if (file == "vision.bin")
      return SharedGraphBinding{root_ + "/vision", ""};
    std::string_view method;
    if (file == "forward_0.bin")
      method = "prefill_attention";
    else if (file == "attention.bin")
      method = "decode";
    else if (file == "moe-front.bin")
      method = "prefill_router";
    else
      return std::nullopt;
    if (slash == source.npos || slash == 0)
      return std::nullopt;
    const auto previous = source.find_last_of('/', slash - 1);
    const auto start = previous == source.npos ? 0 : previous + 1;
    const auto parent = source.substr(start, slash - start);
    if (parent.substr(0, 5) != "layer")
      return std::nullopt;
    int layer = -1;
    const auto parsed = std::from_chars(
        parent.data() + 5, parent.data() + parent.size(), layer);
    if (parsed.ec != std::errc{} ||
        parsed.ptr != parent.data() + parent.size() || layer < 0 ||
        layer >= info().layers)
      throw std::runtime_error("shared Qwen layer path");
    auto name = "layer" + std::to_string(layer) + "_" + std::string(method);
    const auto group = graphs_.find(name);
    if (group == graphs_.end())
      throw std::runtime_error("Missing shared graph: " + name);
    return group->second;
  }
  const ModelInfo& info() const override {
    return info_;
  }
  std::string system_message(const std::string& text) const override {
    return format_.at("system_prefix") + text;
  }
  std::string prompt(const PromptTurn& turn) const override {
    std::string content = turn.text;
    if (turn.with_image) {
      for (auto at = content.find("<image>"); at != std::string::npos;
           at = content.find("<image>"))
        content.erase(at, 7);
      const auto first = content.find_first_not_of(" \t\r\n");
      content = first == std::string::npos
          ? ""
          : content.substr(
                first, content.find_last_not_of(" \t\r\n") - first + 1);
    }
    const auto& end = format_.at("turn_end");
    std::string result = turn.first
        ? system_message(turn.system_prompt) + end + "\n"
        : (turn.previous_ended ? "\n" : end + "\n");
    result += format_.at("user_prefix");
    if (turn.with_image)
      result += "<|vision_start|><|image_pad|><|vision_end|>";
    return result + content + end + "\n" + format_.at("assistant_prefix") +
        format_.at(turn.thinking ? "thinking_prefix" : "direct_prefix");
  }

 private:
  static constexpr uint64_t eos = 248046, eot = 248044, think_start = 248068,
                            think_end = 248069;
  ModelInfo info_{
      40,
      2048,
      248320,
      256,
      8,
      eot,
      248056,
      think_start,
      think_end,
      {{"<|im_start|>", 248045},
       {"<|im_end|>", eos},
       {"<|endoftext|>", eot},
       {"<think>", think_start},
       {"</think>", think_end}},
      {eos, eot},
      "<think>\n"};
  std::map<std::string, std::string> format_{
      {"system_prefix", "<|im_start|>system\n"},
      {"turn_end", "<|im_end|>"},
      {"user_prefix", "<|im_start|>user\n"},
      {"assistant_prefix", "<|im_start|>assistant\n"},
      {"thinking_prefix", "<think>\n"},
      {"direct_prefix", "<think>\n\n</think>\n\n"}};
  Qwen35LayerTypes layer_types_;
  std::string root_;
  std::map<std::string, SharedGraphBinding> graphs_;
};
} // namespace

std::unique_ptr<ModelAdapter> make_qwen35_adapter(
    const std::string& root,
    const nlohmann::json& chat) {
  return std::make_unique<Qwen35Adapter>(root, chat);
}
} // namespace moe
