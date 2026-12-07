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
#include <executorch/runtime/backend/interface.h>
#include <executorch/extension/llm/runner/stats.h>
#include <fstream>
#include <functional>
#include <memory>
#include <string>

namespace example {
inline std::function<void(const executorch::extension::llm::Stats&)>
turn_stats_writer(const std::string& path) {
  if (path.empty()) {
    return {};
  }
  auto output = std::make_shared<std::ofstream>(path);
  ET_CHECK_MSG(output->is_open(), "Cannot open turn stats: %s", path.c_str());
  return [output](const executorch::extension::llm::Stats& stats) {
    *output << executorch::extension::llm::stats_to_json_string(stats) << std::endl;
    ET_CHECK_MSG(output->good(), "Cannot write turn stats");
  };
}

inline void set_op_package_directory(const std::string& directory) {
  if (directory.empty()) {
    return;
  }
  using namespace executorch::runtime;
  ET_CHECK_MSG(
      directory.size() < kMaxOptionValueLength,
      "QNN op package path is too long");
  BackendOptions<1> options;
  ET_CHECK_MSG(
      options.set_option(QNN_RUNTIME_OP_PACKAGE_DIRECTORY, directory.c_str()) ==
              Error::Ok &&
          set_option(QNN_BACKEND, options.view()) == Error::Ok,
      "Failed to configure QNN op package directory: %s",
      directory.c_str());
}
} // namespace example
