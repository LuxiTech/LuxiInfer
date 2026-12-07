/*
 * This file is part of LuxiInfer.
 * Copyright (c) 2026 深圳陆兮科技有限公司 (LuxiTech Co., Ltd.)
 * SPDX-License-Identifier: LicenseRef-LuxiTech-NC
 *
 * See LICENSES/LicenseRef-LuxiTech-NC.txt for the full terms.
 * Commercial use requires a separate written license: https://www.luxitech.cn/
 */

#include "qnn_package_directory.h"

#include <executorch/backends/qualcomm/runtime/QnnExecuTorch.h>
#include <executorch/backends/qualcomm/runtime/QnnDevice.h>
#include <array>
#include <cstdlib>
#include <cstring>
#include <stdexcept>

namespace executorch::android::qnn {
namespace {

std::recursive_mutex package_directory_mutex;

void check(runtime::Error status, const char* operation) {
  if (status != runtime::Error::Ok) {
    throw std::runtime_error(
        std::string(operation) + ": ExecuTorch error " +
        std::to_string(static_cast<unsigned>(status)));
  }
}

} // namespace

PackageDirectory::PackageDirectory(const std::string& directory)
    : lock_(package_directory_mutex, std::try_to_lock) {
  if (!lock_.owns_lock()) {
    throw std::runtime_error("Another QNN call is active in this process");
  }
  if (directory.size() >= runtime::kMaxOptionValueLength) {
    throw std::invalid_argument("Native library path is too long");
  }
  backends::qnn::DeviceResolver::validate_deltanet_package(
      backends::qnn::DeviceProbe::detect(directory), directory);
  std::strcpy(previous_.key, QNN_RUNTIME_OP_PACKAGE_DIRECTORY);
  previous_.value = std::array<char, runtime::kMaxOptionValueLength>{};
  check(
      runtime::get_option(QNN_BACKEND, {&previous_, 1}),
      "Get op-package path");
  const auto* old = std::getenv("ADSP_LIBRARY_PATH");
  had_adsp_path_ = old != nullptr;
  if (old) {
    adsp_path_ = old;
  }
  const std::string search = directory + (old ? ";" + adsp_path_ : "");
  runtime::BackendOption option = previous_;
  std::array<char, runtime::kMaxOptionValueLength> path{};
  std::memcpy(path.data(), directory.data(), directory.size());
  option.value = path;
  check(runtime::set_option(QNN_BACKEND, {&option, 1}), "Set op-package path");
  if (setenv("ADSP_LIBRARY_PATH", search.c_str(), 1) != 0) {
    (void)runtime::set_option(QNN_BACKEND, {&previous_, 1});
    throw std::runtime_error("Cannot set DSP library search path");
  }
}

PackageDirectory::~PackageDirectory() {
  (void)runtime::set_option(QNN_BACKEND, {&previous_, 1});
  if (had_adsp_path_) {
    setenv("ADSP_LIBRARY_PATH", adsp_path_.c_str(), 1);
  } else {
    unsetenv("ADSP_LIBRARY_PATH");
  }
}

} // namespace executorch::android::qnn
