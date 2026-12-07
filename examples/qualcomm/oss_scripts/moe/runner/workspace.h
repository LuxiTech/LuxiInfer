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
#include <vector>

namespace moe {
// Only this adapter uses the application workspace. Exported model assets are
// read-only; fd handoff, RoPE and runtime snapshots never overwrite them.
class Workspace {
 public:
  Workspace(
      const std::string& model,
      const std::string& cache,
      const std::string& libraries);
  ~Workspace();
  Workspace(const Workspace&) = delete;
  Workspace& operator=(const Workspace&) = delete;
  void prepare_cache_file(int layer, int cache);
  void release_handoff();
  const std::string& root() const {
    return root_;
  }
  const std::string& package_root() const {
    return package_root_;
  }

 private:
  std::string root_;
  std::string package_root_;
  std::vector<int> handoff_fds_;
};

} // namespace moe
