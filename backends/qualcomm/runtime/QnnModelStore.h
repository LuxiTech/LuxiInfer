/*
 * This file is part of LuxiInfer.
 * Copyright (c) 2026 深圳陆兮科技有限公司 (LuxiTech Co., Ltd.)
 * SPDX-License-Identifier: LicenseRef-LuxiTech-NC
 *
 * See LICENSES/LicenseRef-LuxiTech-NC.txt for the full terms.
 * Commercial use requires a separate written license: https://www.luxitech.cn/
 */

#pragma once

#include <executorch/backends/qualcomm/runtime/QnnDevice.h>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <string_view>

namespace executorch::backends::qnn::model_store {

inline std::string require_file(const std::filesystem::path& path) {
  if (!std::filesystem::is_regular_file(path) ||
      !std::ifstream(path, std::ios::binary)) {
    throw std::invalid_argument("Missing runtime resource: " + path.string());
  }
  return path.string();
}

inline std::filesystem::path resolve_directory(
    const DeviceInfo& device,
    const std::string& store,
    const std::string& model_id,
    const std::string& library_directory) {
  namespace fs = std::filesystem;
  if (!device.htp_arch || !device.soc_model || !*device.soc_model ||
      std::string_view(device.soc_model) == "unknown") {
    throw std::invalid_argument(
        "QNN did not report a recognized SoC for the model store");
  }
  if (store.empty() || library_directory.empty()) {
    throw std::invalid_argument(
        "A model store and a native library directory are required");
  }
  if (model_id.empty() || model_id == "." || model_id == ".." ||
      fs::path(model_id).filename() != model_id ||
      model_id.find('\\') != std::string::npos ||
      model_id.find('\0') != std::string::npos) {
    throw std::invalid_argument(
        "Expected one model directory name, got: " + model_id);
  }

  const auto libs = fs::absolute(library_directory);
  const auto htp = "libQnnHtpV" + std::to_string(device.htp_arch);
  require_file(libs / "libQnnHtp.so");
  require_file(libs / (htp + "Stub.so"));
  require_file(libs / (htp + "Skel.so"));
  return fs::absolute(store) / device.soc_model / model_id;
}

} // namespace executorch::backends::qnn::model_store
