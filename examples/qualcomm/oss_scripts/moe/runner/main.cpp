/*
 * This file is part of LuxiInfer.
 * Copyright (c) 2026 深圳陆兮科技有限公司 (LuxiTech Co., Ltd.)
 * SPDX-License-Identifier: LicenseRef-LuxiTech-NC
 *
 * See LICENSES/LicenseRef-LuxiTech-NC.txt for the full terms.
 * Commercial use requires a separate written license: https://www.luxitech.cn/
 */

#include <dlfcn.h>
#include <executorch/backends/qualcomm/runtime/QnnDevice.h>
#include <executorch/backends/qualcomm/runtime/QnnModelStore.h>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <sstream>
#include <stdexcept>
#include <vector>
#include "chat/arguments.h"
#include "infer_api.h"

namespace {
namespace fs = std::filesystem;
using namespace executorch::backends::qnn;

void append_model_arguments(
    std::vector<std::string>& args,
    const fs::path& root) {
  const auto bundle = root / "model.pte";
  if (fs::is_regular_file(bundle)) {
    args.insert(
        args.end(), {"--model-root", model_store::require_file(bundle)});
    return;
  }
  const auto model = root / "model";
  model_store::require_file(model / "prefill/plans/PLANS.json");
  const auto weights = root / "shared-model";
  if (!fs::is_directory(weights)) {
    throw std::invalid_argument("Missing shared weights: " + weights.string());
  }
  args.insert(
      args.end(),
      {"--model-root",
       model.string(),
       "--tokenizer-path",
       model_store::require_file(root / "tokenizer.json"),
       "--shared-model",
       weights.string()});
}

int run(int argc, char** argv) {
  std::string directory, store, id;
  std::vector<std::string> args{argv[0]};
  bool explicit_model = false;
  bool show_device = false;
  for (int i = 1; i < argc; ++i) {
    if (std::string_view(argv[i]) == "--device-info") {
      show_device = true;
      continue;
    }
    const auto arg = moe_chat::next_argument(argc, argv, i);
    if (arg.name == "--model-store")
      store = arg.value;
    else if (arg.name == "--model-id")
      id = arg.value;
    else {
      args.emplace_back(arg.name);
      if (arg.value)
        args.emplace_back(arg.value);
      if (arg.name == "--library-directory")
        directory = arg.value;
      if (arg.name == "--model-root" || arg.name == "--tokenizer-path" ||
          arg.name == "--shared-model")
        explicit_model = true;
      if (arg.name == "--help")
        break;
    }
  }
  const auto& device = DeviceProbe::detect(directory);
  if (show_device) {
    printf(
        "%s v%u %s ExecuTorch %s\n",
        device.soc_model,
        device.htp_arch,
        device.android_abi,
        device.runtime_version);
    return 0;
  }
  if (directory.empty()) {
    auto adjacent = fs::canonical("/proc/self/exe").parent_path();
    directory = adjacent.string();
    // Single-target CLI deployments can supply the runtime via LD_LIBRARY_PATH.
    std::istringstream search(
        std::getenv("LD_LIBRARY_PATH") ? std::getenv("LD_LIBRARY_PATH") : "");
    for (std::string candidate; std::getline(search, candidate, ':');) {
      const auto versioned =
          "libet_infer_v" + std::to_string(device.htp_arch) + ".so";
      if (!candidate.empty() &&
          (fs::is_regular_file(fs::path(candidate) / versioned) ||
           fs::is_regular_file(fs::path(candidate) / "libet_infer.so"))) {
        directory = candidate;
        break;
      }
    }
  }
  if (!store.empty() || !id.empty()) {
    if (store.empty() || id.empty() || explicit_model)
      throw std::invalid_argument(
          "Use --model-store and --model-id together, or supply explicit model paths");
    const auto root =
        model_store::resolve_directory(device, store, id, directory);
    append_model_arguments(args, root);
    args.insert(args.end(), {"--library-directory", directory});
  }
  const auto library = DeviceResolver::moe_library(device, directory);
  void* handle = dlopen(library.c_str(), RTLD_NOW | RTLD_LOCAL);
  if (!handle)
    throw std::runtime_error(dlerror());
  const auto chat = reinterpret_cast<decltype(&et_infer_run_chat)>(
      dlsym(handle, "et_infer_run_chat"));
  if (!chat)
    throw std::runtime_error(dlerror());
  std::vector<char*> arguments;
  for (auto& value : args)
    arguments.push_back(value.data());
  arguments.push_back(nullptr);
  return chat(static_cast<int>(args.size()), arguments.data());
}
} // namespace

int main(int argc, char** argv) {
  setvbuf(stdout, nullptr, _IONBF, 0);
  try {
    return run(argc, argv);
  } catch (const std::exception& error) {
    fprintf(stderr, "%s\n", error.what());
    return 1;
  }
}
