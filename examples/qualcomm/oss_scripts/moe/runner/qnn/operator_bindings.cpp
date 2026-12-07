/*
 * This file is part of LuxiInfer.
 * Copyright (c) 2026 深圳陆兮科技有限公司 (LuxiTech Co., Ltd.)
 * SPDX-License-Identifier: LicenseRef-LuxiTech-NC
 *
 * See LICENSES/LicenseRef-LuxiTech-NC.txt for the full terms.
 * Commercial use requires a separate written license: https://www.luxitech.cn/
 */

#include "operator_bindings.h"
#include "../../../../custom_op/attention_support/cache.h"
#include <iterator>

#include <nlohmann/json.hpp>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string_view>

namespace moe {
namespace {
bool valid_provider(const std::string& symbol) {
  constexpr char first[] =
      "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz_";
  return !symbol.empty() &&
      std::string_view(first).find(symbol.front()) != std::string_view::npos &&
      symbol.find_first_not_of(
          "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz_0123456789") ==
      std::string::npos;
}
} // namespace

bool supports_packed_kv16(const std::string& library, const char* dsp_search_path) {
#if SM_MOE_DSP_ARCH == 79
  constexpr char tag[] = ET_ATTENTION_V79_PACKED_KV16_ABI;
#elif SM_MOE_DSP_ARCH == 81
  constexpr char tag[] = ET_ATTENTION_V81_PACKED_KV16_ABI;
#else
  return false;
#endif
#if SM_MOE_DSP_ARCH == 79 || SM_MOE_DSP_ARCH == 81
  const auto read = [](const std::filesystem::path& path) {
    std::ifstream input(path, std::ios::binary);
    return std::string(std::istreambuf_iterator<char>(input), {});
  };
  const auto registered = read(library);
  if (registered.find(tag, 0, sizeof(tag)) == std::string::npos)
    return false;
  // Some FastRPC versions resolve the DSP package by basename. The CLI may
  // also have deployed identical regular files in the two phase directories.
  const auto filename = std::filesystem::path(library).filename();
  std::string_view paths = dsp_search_path ? dsp_search_path : "";
  while (!paths.empty()) {
    const auto end = paths.find(';');
    const auto candidate = std::filesystem::path(paths.substr(0, end)) / filename;
    std::error_code error;
    if (std::filesystem::is_regular_file(candidate, error))
      return std::filesystem::equivalent(library, candidate, error) ||
          registered == read(candidate);
    if (end == std::string_view::npos)
      break;
    paths.remove_prefix(end + 1);
  }
  return true;
#endif
}

ProviderNames shared_operator_providers(const char* root) {
  if (!root || !*root)
    return {kBundledProvider};
  ProviderNames providers;
  for (const auto& group : std::filesystem::directory_iterator(root)) {
    if (!group.is_directory() ||
        group.path().filename().string().rfind("group", 0) != 0)
      continue;
    const auto path = group.path() / "GRAPHS.json";
    std::ifstream input(path);
    if (!input) {
      if (std::filesystem::exists(path))
        throw std::invalid_argument(
            "Cannot read graph manifest " + path.string());
      providers.insert(kBundledProvider);
      continue;
    }
    const auto manifest = nlohmann::json::parse(input);
    if (!manifest.is_object())
      throw std::invalid_argument("Invalid graph manifest in " + path.string());
    auto operators = manifest.find("operators");
    if (operators == manifest.end()) {
      providers.insert(kBundledProvider);
      continue;
    }
    if (!operators->is_object())
      throw std::invalid_argument("Invalid operator table in " + path.string());
    for (const auto& [target, op] : operators->items()) {
      if (target.empty() || !op.is_object())
        throw std::invalid_argument("Invalid QNN operator in " + path.string());
      for (const char* field : {"package", "provider", "op_type"}) {
        const auto value = op.find(field);
        if (value == op.end() || !value->is_string() ||
            value->get_ref<const std::string&>().empty())
          throw std::invalid_argument(
              "Invalid QNN operator " + target + " field " + field + " in " +
              path.string());
      }
      const auto& provider = op.at("provider").get_ref<const std::string&>();
      if (!valid_provider(provider))
        throw std::invalid_argument("Invalid QNN provider in " + path.string());
      providers.insert(provider);
    }
  }
  return providers;
}

std::map<std::string, std::string> OperatorBindings::resolve(
    const std::string& bundled_library,
    const ProviderNames& required) const {
  std::map<std::string, std::string> selected;
  for (const auto& provider : required) {
    const auto binding = qnn_packages.find(provider);
    if (binding != qnn_packages.end())
      selected.emplace(*binding);
    else if (provider == kBundledProvider)
      selected.emplace(provider, bundled_library);
    else
      throw std::invalid_argument(
          "Model requires QNN provider " + provider +
          "; supply its device library in MOE_OPERATOR_BINDINGS.qnn_packages");
  }
  return selected;
}

OperatorBindings::OperatorBindings(const char* configuration) {
  if (!configuration || !*configuration)
    return;
  try {
    const auto bindings = nlohmann::json::parse(configuration);
    if (!bindings.is_object())
      throw std::invalid_argument("expected an object");
    auto library = [](const nlohmann::json& value) {
      auto path = value.get<std::string>();
      if (path.empty() || path.front() != '/' ||
          path.find_first_of("?#") != std::string::npos ||
          path.find('\0') != std::string::npos)
        throw std::invalid_argument("expected an absolute device library path");
      return path;
    };
    for (const auto& [key, value] : bindings.items()) {
      if (key == "expert_library") {
        expert_library = library(value);
      } else if (key == "qnn_packages" && value.is_object()) {
        for (const auto& [provider, path] : value.items()) {
          if (!valid_provider(provider))
            throw std::invalid_argument("invalid QNN provider symbol");
          qnn_packages.emplace(provider, library(path));
        }
      } else {
        throw std::invalid_argument("invalid field: " + key);
      }
    }
  } catch (const std::exception& e) {
    throw std::invalid_argument(
        std::string("MOE_OPERATOR_BINDINGS: ") + e.what());
  }
}
} // namespace moe
