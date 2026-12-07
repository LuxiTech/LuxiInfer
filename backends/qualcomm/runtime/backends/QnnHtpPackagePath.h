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
#ifdef __ANDROID__
#include <unistd.h>
#endif

namespace executorch::backends::qnn {

// Single-target deployments use canonical names. Multi-target AARs qualify
// them.
inline std::string resolve_htp_package_path(
    const std::string& path,
    unsigned arch) {
#ifdef __ANDROID__
  if (arch && path.size() >= 3 &&
      path.compare(path.size() - 3, 3, ".so") == 0) {
    const auto prefix = path.substr(0, path.size() - 3) + "_v";
    const auto qualified = prefix + std::to_string(arch) + ".so";
    if (access(qualified.c_str(), R_OK) == 0)
      return qualified;
    // A partial multi-target directory must never select a stale canonical
    // copy.
    for (const char* version : {"79.so", "81.so", "85.so"})
      if (access((prefix + version).c_str(), F_OK) == 0)
        return qualified;
  }
#else
  (void)arch;
#endif
  return path;
}

} // namespace executorch::backends::qnn
