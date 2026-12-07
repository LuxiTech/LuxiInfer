/*
 * This file is part of LuxiInfer.
 * Copyright (c) 2026 深圳陆兮科技有限公司 (LuxiTech Co., Ltd.)
 * SPDX-License-Identifier: LicenseRef-LuxiTech-NC
 *
 * See LICENSES/LicenseRef-LuxiTech-NC.txt for the full terms.
 * Commercial use requires a separate written license: https://www.luxitech.cn/
 */

#pragma once

#include <executorch/runtime/backend/interface.h>
#include <mutex>
#include <string>

namespace executorch::android::qnn {

// The QNN option and DSP search path are process-wide.
class PackageDirectory {
 public:
  explicit PackageDirectory(const std::string& directory);
  ~PackageDirectory();

 private:
  std::unique_lock<std::recursive_mutex> lock_;
  runtime::BackendOption previous_;
  std::string adsp_path_;
  bool had_adsp_path_ = false;
};

} // namespace executorch::android::qnn
