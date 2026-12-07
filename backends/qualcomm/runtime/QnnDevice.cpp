/*
 * This file is part of LuxiInfer.
 * Copyright (c) 2026 深圳陆兮科技有限公司 (LuxiTech Co., Ltd.)
 * SPDX-License-Identifier: LicenseRef-LuxiTech-NC
 *
 * See LICENSES/LicenseRef-LuxiTech-NC.txt for the full terms.
 * Commercial use requires a separate written license: https://www.luxitech.cn/
 */

#include "QnnDevice.h"

#ifdef __ANDROID__
#include <HTP/QnnHtpCommon.h>
#include <HTP/QnnHtpDevice.h>
#include <executorch/backends/qualcomm/qc_compiler_spec_generated.h>
#include <executorch/backends/qualcomm/runtime/backends/QnnImplementation.h>
#if __has_include(<executorch/runtime/core/version.h>)
#include <executorch/runtime/core/version.h>
#endif
#include <elf.h>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <stdexcept>
#include "backends/QnnHtpPackagePath.h"

namespace executorch::backends::qnn {
namespace {
namespace fs = std::filesystem;

#if defined(__aarch64__)
constexpr auto kAbi = "arm64-v8a";
#elif defined(__arm__)
constexpr auto kAbi = "armeabi-v7a";
#elif defined(__x86_64__)
constexpr auto kAbi = "x86_64";
#elif defined(__i386__)
constexpr auto kAbi = "x86";
#else
constexpr auto kAbi = "unknown";
#endif
#ifdef ET_VERSION
constexpr auto kVersion = ET_VERSION;
#else
constexpr auto kVersion = "unknown";
#endif
constexpr DeviceInfo kUnknownDevice{"unknown", 0, kAbi, kVersion};

DeviceInfo query_htp_device(const std::string& library_directory) {
  constexpr auto backend = "libQnnHtp.so";
  const auto path = fs::path(library_directory) / backend;
  QnnImplementation htp(
      !library_directory.empty() && access(path.c_str(), R_OK) == 0
          ? fs::absolute(path).string()
          : backend);
  if (htp.Load(nullptr) != executorch::runtime::Error::Ok)
    return kUnknownDevice;

  const auto* provider = htp.GetQnnInterface().GetInterface();
  const auto& version = provider->apiVersion.coreApiVersion;
  if (provider->backendId != QNN_BACKEND_ID_HTP ||
      version.major != QNN_API_VERSION_MAJOR || version.minor < QNN_API_VERSION_MINOR)
    return kUnknownDevice;
  const auto& api = provider->QNN_INTERFACE_VER_NAME;
  const QnnDevice_PlatformInfo_t* platform = nullptr;
  if (!api.deviceGetPlatformInfo || !api.deviceFreePlatformInfo ||
      api.deviceGetPlatformInfo(nullptr, &platform) != QNN_SUCCESS || !platform)
    return kUnknownDevice;

  DeviceInfo device = kUnknownDevice;
  if (platform->version == QNN_DEVICE_PLATFORM_INFO_VERSION_1 && platform->v1.hwDevices) {
    for (uint32_t i = 0; i < platform->v1.numHwDevices; ++i) {
      const auto& hw = platform->v1.hwDevices[i];
      if (hw.version != QNN_DEVICE_HARDWARE_DEVICE_INFO_VERSION_1)
        continue;
      const auto* ext = hw.v1.deviceInfoExtension;
      if (!ext || ext->devType != QNN_HTP_DEVICE_TYPE_ON_CHIP)
        continue;
      const auto& chip = ext->onChipDevice;
      if (chip.arch == QNN_HTP_DEVICE_ARCH_NONE || chip.arch == QNN_HTP_DEVICE_ARCH_UNKNOWN)
        continue;
      device.htp_arch = static_cast<unsigned>(chip.arch);
      const auto model = static_cast<qnn_delegate::QcomChipset>(chip.socModel);
      const char* name = qnn_delegate::EnumNameQcomChipset(model);
      if (model != qnn_delegate::QcomChipset::UNKNOWN_SM && name && *name)
        device.soc_model = name;
      break;
    }
  }
  api.deviceFreePlatformInfo(nullptr, platform);
  return device;
}

std::string required_file(const fs::path& path) {
  if (!fs::is_regular_file(path) || access(path.c_str(), R_OK) != 0)
    throw std::invalid_argument("Missing runtime resource: " + path.string());
  return path.string();
}

void check_htp_package(const fs::path& canonical, unsigned arch) {
  const auto selected =
      required_file(resolve_htp_package_path(canonical.string(), arch));
  Elf32_Ehdr header{};
  std::ifstream input(selected, std::ios::binary);
  const unsigned expected = ((arch / 10) << 4) | (arch % 10);
  if (!input.read(reinterpret_cast<char*>(&header), sizeof(header)) ||
      memcmp(header.e_ident, ELFMAG, SELFMAG) ||
      header.e_ident[EI_CLASS] != ELFCLASS32 ||
      header.e_ident[EI_DATA] != ELFDATA2LSB ||
      header.e_machine != EM_HEXAGON || (header.e_flags & 0xff) != expected)
    throw std::invalid_argument(
        "Expected a Hexagon v" + std::to_string(arch) +
        " DSP library: " + selected);
}

void require_device(const DeviceInfo& device) {
  if (!device.htp_arch || std::string_view(device.android_abi) != "arm64-v8a")
    throw std::invalid_argument(
        std::string("Unsupported Qualcomm device: ") + device.soc_model + " (" +
        device.android_abi + ")");
}
} // namespace

const DeviceInfo& DeviceProbe::detect() {
  return detect({});
}

const DeviceInfo& DeviceProbe::detect(const std::string& library_directory) {
  static std::mutex mutex;
  static DeviceInfo info = kUnknownDevice;
  std::lock_guard<std::mutex> lock(mutex);
  if (!info.htp_arch) {
    const auto device = query_htp_device(library_directory);
    // A caller may supply the QNN library directory after an earlier probe.
    if (!device.htp_arch)
      return kUnknownDevice;
    info = device;
  }
  return info;
}

void DeviceResolver::validate_deltanet_package(
    const DeviceInfo& device,
    const std::string& directory) {
  require_device(device);
  if (directory.empty())
    throw std::invalid_argument("A native library directory is required");
  const auto libs = fs::absolute(directory);
  required_file(libs / "libQnnDeltaNetOpPackage.so");
  check_htp_package(libs / "libQnnDeltaNetOpPackage_HTP.so", device.htp_arch);
}

std::string DeviceResolver::moe_library(
    const DeviceInfo& device,
    const std::string& directory) {
  require_device(device);
  if (directory.empty())
    throw std::invalid_argument("A native library directory is required");
  const auto libs = fs::absolute(directory);
  // A single-target AAR uses unsuffixed names. Its DSP ELF records the actual
  // ISA.
  check_htp_package(libs / "libet_qnnop.so", device.htp_arch);
  return required_file(resolve_htp_package_path(
      (libs / "libet_infer.so").string(), device.htp_arch));
}

} // namespace executorch::backends::qnn
#endif // __ANDROID__
