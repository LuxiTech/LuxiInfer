/*
 * Copyright (c) Qualcomm Innovation Center, Inc.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */
#include <executorch/backends/qualcomm/runtime/backends/QnnOpPackageManager.h>
#if defined(__linux__) && !defined(__hexagon__)
#include <elf.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <cstdlib>
#include <cstring>
#include <string_view>
#endif

namespace executorch {
namespace backends {
namespace qnn {
namespace {
#if defined(__linux__) && !defined(__hexagon__)
// Transitional DSP packages predate explicit ABI tags. Only defined, exported
// functions in the dynamic symbol table can serve as legacy capabilities.
void add_exported_functions(
    std::string_view image,
    std::unordered_set<std::string>& tags) {
  auto read = [&](uint64_t offset, auto& result) {
    if (offset > image.size() || sizeof(result) > image.size() - offset)
      return false;
    std::memcpy(&result, image.data() + offset, sizeof(result));
    return true;
  };
  constexpr unsigned hexagon_machine = 164;
  Elf32_Ehdr hdr{};
  if (!read(0, hdr) || std::memcmp(hdr.e_ident, ELFMAG, SELFMAG) ||
      hdr.e_ident[EI_CLASS] != ELFCLASS32 ||
      hdr.e_ident[EI_DATA] != ELFDATA2LSB || hdr.e_machine != hexagon_machine ||
      hdr.e_type != ET_DYN || hdr.e_shentsize != sizeof(Elf32_Shdr))
    return;
  auto section = [&](unsigned index, Elf32_Shdr& s) {
    return index < hdr.e_shnum &&
        read(uint64_t(hdr.e_shoff) + index * sizeof(s), s) &&
        uint64_t(s.sh_offset) + s.sh_size <= image.size();
  };
  for (unsigned i = 0; i < hdr.e_shnum; ++i) {
    Elf32_Shdr symbols{}, names{};
    if (!section(i, symbols) || symbols.sh_type != SHT_DYNSYM ||
        symbols.sh_entsize != sizeof(Elf32_Sym) ||
        !section(symbols.sh_link, names) || names.sh_type != SHT_STRTAB)
      continue;
    auto strings = image.substr(names.sh_offset, names.sh_size);
    for (size_t j = 0; j < symbols.sh_size / sizeof(Elf32_Sym); ++j) {
      Elf32_Sym sym{};
      read(uint64_t(symbols.sh_offset) + j * sizeof(sym), sym);
      if (ELF32_ST_TYPE(sym.st_info) != STT_FUNC || sym.st_shndx == SHN_UNDEF ||
          (ELF32_ST_BIND(sym.st_info) != STB_WEAK &&
           ELF32_ST_BIND(sym.st_info) != STB_GLOBAL) ||
          (sym.st_other & 3) != STV_DEFAULT || sym.st_name >= strings.size())
        continue;
      const auto name = strings.substr(sym.st_name);
      const auto end = name.find('\0');
      if (end && end != name.npos)
        tags.emplace(name.substr(0, end));
    }
  }
}

std::unordered_set<std::string> read_abi_tags(
    const std::string& path,
    struct stat& file) {
  const int fd = open(path.c_str(), O_RDONLY | O_CLOEXEC);
  if (fd < 0)
    return {};
  void* mapped = MAP_FAILED;
  if (fstat(fd, &file) == 0 && S_ISREG(file.st_mode) && file.st_size > 0)
    mapped = mmap(nullptr, file.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
  close(fd);
  if (mapped == MAP_FAILED)
    return {};

  // Packages advertise optional ABI revisions as NUL-terminated ASCII tags.
  const std::string_view image(static_cast<const char*>(mapped), file.st_size);
  constexpr std::string_view prefix = "ExecuTorch.";
  constexpr std::string_view alphabet =
      "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789._-";
  std::unordered_set<std::string> tags;
  for (auto pos = image.find(prefix); pos != image.npos;
       pos = image.find(prefix, pos + prefix.size())) {
    const auto tag = image.substr(pos, 256);
    const auto end = tag.find_first_not_of(alphabet);
    if (end != tag.npos && end > prefix.size() && tag[end] == '\0')
      tags.emplace(tag.substr(0, end));
  }
  add_exported_functions(image, tags);
  munmap(mapped, file.st_size);
  return tags;
}
#endif
} // namespace

bool QnnOpPackageManager::Add(std::string path, const char* htp_provider) {
  const std::lock_guard<std::mutex> lock(table_mutex_);
  auto [it, added] = packages_.try_emplace(path);
#if defined(__linux__) && !defined(__hexagon__)
  if (added && htp_provider) {
    auto& package = it->second;
    package.htp_provider = htp_provider;
    struct stat registered {};
    package.abis = read_abi_tags(path, registered);
    const auto name = path.substr(path.find_last_of('/') + 1);
    const char* search = std::getenv("ADSP_LIBRARY_PATH");
    std::string_view dirs = search ? search : "";
    // FastRPC can resolve the DSP library by basename. Accept only tags
    // shared by both images when the first match is a separate deployment.
    while (!package.abis.empty() && !dirs.empty()) {
      const auto end = dirs.find(';');
      const auto dir = dirs.substr(0, end);
      const auto candidate = dir.empty() ? name : std::string(dir) + "/" + name;
      struct stat found {};
      if (stat(candidate.c_str(), &found) == 0 && S_ISREG(found.st_mode)) {
        if (found.st_dev != registered.st_dev ||
            found.st_ino != registered.st_ino) {
          const auto other = read_abi_tags(candidate, found);
          for (auto tag = package.abis.begin(); tag != package.abis.end();) {
            if (!other.count(*tag))
              tag = package.abis.erase(tag);
            else
              ++tag;
          }
        }
        break;
      }
      if (end == dirs.npos)
        break;
      dirs.remove_prefix(end + 1);
    }
  }
#else
  (void)htp_provider;
#endif
  return added;
}

bool QnnOpPackageManager::Has(std::string path) {
  const std::lock_guard<std::mutex> lock(table_mutex_);
  return packages_.count(path) > 0;
}

bool QnnOpPackageManager::Erase(std::string path) {
  const std::lock_guard<std::mutex> lock(table_mutex_);
  return packages_.erase(path) > 0;
}

bool QnnOpPackageManager::HasHtpPackageAbi(
    const char* provider,
    const char* abi) const {
  const std::lock_guard<std::mutex> lock(table_mutex_);
  bool registered = false;
  for (const auto& entry : packages_) {
    if (entry.second.htp_provider == provider) {
      if (!entry.second.abis.count(abi)) {
        return false;
      }
      registered = true;
    }
  }
  return registered;
}

void QnnOpPackageManager::Clear() {
  const std::lock_guard<std::mutex> lock(table_mutex_);
  packages_.clear();
}

} // namespace qnn
} // namespace backends
} // namespace executorch
