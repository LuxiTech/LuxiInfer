/*
 * Copyright (c) Qualcomm Innovation Center, Inc.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */
#pragma once
#include <mutex>
#include <string>
#include <unordered_map>
#include <unordered_set>

namespace executorch {
namespace backends {
namespace qnn {
class QnnOpPackageManager {
 public:
  QnnOpPackageManager() = default;
  ~QnnOpPackageManager() = default;

  QnnOpPackageManager(const QnnOpPackageManager& rhs) = delete;
  QnnOpPackageManager(QnnOpPackageManager&& rhs) = delete;
  QnnOpPackageManager& operator=(const QnnOpPackageManager& rhs) = delete;
  QnnOpPackageManager& operator=(QnnOpPackageManager&& rhs) = delete;

  bool Add(std::string path, const char* htp_provider = nullptr);

  bool Has(std::string qnn_op_name);

  bool Erase(std::string qnn_op_name);

  void Clear();

  bool HasHtpPackageAbi(const char* provider, const char* abi) const;

 private:
  struct Package {
    std::string htp_provider;
    std::unordered_set<std::string> abis;
  };
  std::unordered_map<std::string, Package> packages_;
  mutable std::mutex table_mutex_;
};

} // namespace qnn
} // namespace backends
} // namespace executorch
