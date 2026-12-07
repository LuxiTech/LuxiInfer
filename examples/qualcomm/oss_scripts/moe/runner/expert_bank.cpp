/*
 * This file is part of LuxiInfer.
 * Copyright (c) 2026 深圳陆兮科技有限公司 (LuxiTech Co., Ltd.)
 * SPDX-License-Identifier: LicenseRef-LuxiTech-NC
 *
 * See LICENSES/LicenseRef-LuxiTech-NC.txt for the full terms.
 * Commercial use requires a separate written license: https://www.luxitech.cn/
 */

#include "expert_bank.h"
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include "runtime_utils.h"

namespace moe {
ExpertBank::ExpertBank(
    const std::string& root,
    const char* directory,
    int layer)
    : index(bytes(
          root + "/indices/layer" + std::to_string(layer) +
          "/bank-index.bin")) {
  if (index.size() != 4096 + 256 * sizeof(uint64_t))
    throw std::runtime_error("Invalid expert bank index length");
  const char* bits = getenv("EXPERT_BITS");
  const auto path = root + "/" + directory + "/layer" + std::to_string(layer) +
      (bits && std::strcmp(bits, "2") == 0 ? "/experts.n2" : "/experts.n4");
  fd = open(path.c_str(), O_RDONLY | O_DIRECT | O_CLOEXEC);
  if (fd < 0)
    throw std::runtime_error("Cannot open expert bank: " + path);
  struct stat st {};
  try {
    if (fstat(fd, &st) || st.st_size < 0)
      throw std::runtime_error("Cannot stat expert bank: " + path);
    const auto size = static_cast<uint64_t>(st.st_size);
    for (int expert = 0; expert < 256; ++expert) {
      const auto begin = offset(expert), count = length(expert);
      if (begin > size || count > size - begin)
        throw std::runtime_error("Invalid expert bank range: " + path);
      maximum = std::max(maximum, count);
    }
  } catch (...) {
    close(fd);
    throw;
  }
}
size_t ExpertBank::offset(int expert) const {
  uint64_t value;
  std::memcpy(
      &value, index.data() + 32 + expert * sizeof(value), sizeof(value));
  return value;
}
size_t ExpertBank::length(int expert) const {
  uint64_t value;
  std::memcpy(
      &value, index.data() + 4096 + expert * sizeof(value), sizeof(value));
  return value;
}
ExpertBank::~ExpertBank() {
  close(fd);
}
} // namespace moe
