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
#include <memory>
#include <string>

namespace moe {
struct ModelDescriptor {
  std::string family = "qwen35", backend = "qwen35";
  int backend_version = 1;
  nlohmann::json chat = nlohmann::json::object();
};

ModelDescriptor read_model_descriptor(const std::string& model_path);
} // namespace moe

std::string unpack_model_package(
    const std::string& filename,
    const std::string& cache_directory = "");
void validate_moe_model_target(const nlohmann::json& config);
void link_model_libraries(
    const std::string& model_root,
    const std::string& library_directory);

class ModelPackageLock;
std::shared_ptr<ModelPackageLock> lock_package_model(
    const std::string& model_root);
