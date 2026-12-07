/*
 * This file is part of LuxiInfer.
 * Copyright (c) 2026 深圳陆兮科技有限公司 (LuxiTech Co., Ltd.)
 * SPDX-License-Identifier: LicenseRef-LuxiTech-NC
 *
 * See LICENSES/LicenseRef-LuxiTech-NC.txt for the full terms.
 * Commercial use requires a separate written license: https://www.luxitech.cn/
 */

#include "workspace.h"
#include <linux/memfd.h>
#include <sys/syscall.h>
#include <unistd.h>
#include <cstdlib>
#include <filesystem>
#include <stdexcept>
#include "model_package.h"

namespace moe {
namespace {
namespace fs = std::filesystem;

bool transient(const std::string& name) {
  return name == "cos.f32" || name == "sin.f32" || name == "tokens.i64" ||
      name == "pixels.f32" || name == "resident-handoff.bin" ||
      name == "hot-masks.u32" || name == "cache-prefill" ||
      name == "image-features.f32" || name.rfind("pte-", 0) == 0 ||
      name.rfind("prefill-", 0) == 0 || name.rfind("reused-", 0) == 0 ||
      name.rfind("decode-pte-", 0) == 0 || name.rfind("chat", 0) == 0;
}

void link_assets(const fs::path& source, const fs::path& target) {
  fs::create_directory(target);
  for (const auto& file : fs::directory_iterator(source)) {
    const auto name = file.path().filename().string();
    if (!transient(name))
      fs::create_symlink(fs::absolute(file.path()), target / name);
  }
}

} // namespace

Workspace::Workspace(
    const std::string& model,
    const std::string& cache,
    const std::string& libraries) {
  if (cache.empty())
    throw std::invalid_argument("A workspace directory is required");
  fs::create_directories(cache);
  if (fs::is_regular_file(model))
    package_root_ = unpack_model_package(model, cache);
  const auto source = fs::canonical(
      package_root_.empty() ? fs::path(model)
                            : fs::path(package_root_) / "model");
  const auto parent = fs::canonical(cache);
  std::string pattern = (parent / "qwen35-moe-XXXXXX").string();
  if (!mkdtemp(pattern.data()))
    throw std::runtime_error("Cannot create private MoE workspace");
  root_ = pattern;
  try {
    for (const auto& file : fs::directory_iterator(source)) {
      const auto name = file.path().filename().string();
      if (name != "prefill" && name != "decode" && !transient(name))
        fs::create_symlink(file.path(), fs::path(root_) / name);
    }
    for (const char* stage : {"prefill", "decode"})
      link_assets(source / stage, fs::path(root_) / stage);
    // A plan bundle is immutable, despite its prefill-* filename prefix.
    if (!fs::exists(fs::path(root_) / "prefill/plans"))
      fs::create_directory_symlink(
          source / "prefill/plans", fs::path(root_) / "prefill/plans");
    const auto decode = fs::path(root_) / "decode";
    fs::create_directory(decode / "cache-prefill");
    if (!libraries.empty()) {
      const auto libs = fs::canonical(libraries);
      link_model_libraries(root_, libs.string());
    }

  } catch (...) {
    std::error_code ignored;
    fs::remove_all(root_, ignored);
    throw;
  }
}

void Workspace::prepare_cache_file(int layer, int cache) {
  const auto name = "layer" + std::to_string(layer) + "-cache" +
      std::to_string(cache) + ".u16";
  const int fd = syscall(SYS_memfd_create, "qwen35-cache", MFD_CLOEXEC);
  if (fd < 0)
    throw std::runtime_error("Cannot create in-memory cache handoff");
  handoff_fds_.push_back(fd);
  const auto prefix = fs::path(root_) / "prefill" / ("pte-0-" + name);
  fs::create_symlink("/proc/self/fd/" + std::to_string(fd), prefix);
  fs::create_symlink(prefix, fs::path(root_) / "decode/cache-prefill" / name);
}

Workspace::~Workspace() {
  release_handoff();
  std::error_code error;
  fs::remove_all(root_, error);
}

void Workspace::release_handoff() {
  for (const int fd : handoff_fds_)
    ::close(fd);
  handoff_fds_.clear();
}

} // namespace moe
