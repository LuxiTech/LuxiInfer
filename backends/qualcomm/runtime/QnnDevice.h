/*
 * This file is part of LuxiInfer.
 * Copyright (c) 2026 深圳陆兮科技有限公司 (LuxiTech Co., Ltd.)
 * SPDX-License-Identifier: LicenseRef-LuxiTech-NC
 *
 * See LICENSES/LicenseRef-LuxiTech-NC.txt for the full terms.
 * Commercial use requires a separate written license: https://www.luxitech.cn/
 */

#pragma once

#include <string>
#include <string_view>

namespace executorch::backends::qnn {

struct DeviceInfo {
  const char* soc_model;
  unsigned htp_arch;
  const char* android_abi;
  const char* runtime_version; // ExecuTorch build version
};

#ifdef __ANDROID__
#define QNN_DEVICE_EXPORT __attribute__((visibility("default")))
#else
#define QNN_DEVICE_EXPORT
#endif

class QNN_DEVICE_EXPORT DeviceProbe {
 public:
  static const DeviceInfo& detect();
  static const DeviceInfo& detect(const std::string& library_directory);
};

class QNN_DEVICE_EXPORT DeviceResolver {
 public:
  static void validate_deltanet_package(
      const DeviceInfo& device,
      const std::string& directory);
  static std::string moe_library(
      const DeviceInfo& device,
      const std::string& directory);
};

#undef QNN_DEVICE_EXPORT

} // namespace executorch::backends::qnn
