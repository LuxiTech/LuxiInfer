/*
 * This file is part of LuxiInfer.
 * Copyright (c) 2026 深圳陆兮科技有限公司 (LuxiTech Co., Ltd.)
 * SPDX-License-Identifier: LicenseRef-LuxiTech-NC
 *
 * See LICENSES/LicenseRef-LuxiTech-NC.txt for the full terms.
 * Commercial use requires a separate written license: https://www.luxitech.cn/
 */

#pragma once

#include <map>
#include <set>
#include <string>

namespace moe {
inline constexpr char kBundledProvider[] = "DeltaNetOpPackageInterfaceProvider";
using ProviderNames = std::set<std::string>;
ProviderNames shared_operator_providers(const char* root);
bool supports_packed_kv16(const std::string& library, const char* dsp_search_path);

struct OperatorBindings {
  explicit OperatorBindings(const char* configuration);
  std::map<std::string, std::string> resolve(
      const std::string& bundled_library,
      const ProviderNames& required) const;
  std::map<std::string, std::string> qnn_packages;
  std::string expert_library;
};
} // namespace moe
