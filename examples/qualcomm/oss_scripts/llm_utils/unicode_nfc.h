/*
 * This file is part of LuxiInfer.
 * Copyright (c) 2026 深圳陆兮科技有限公司 (LuxiTech Co., Ltd.)
 * SPDX-License-Identifier: LicenseRef-LuxiTech-NC
 *
 * See LICENSES/LicenseRef-LuxiTech-NC.txt for the full terms.
 * Commercial use requires a separate written license: https://www.luxitech.cn/
 */

#pragma once

#include <dlfcn.h>
#include <unicode/unorm2.h>
#include <unicode/ustring.h>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#ifdef __ANDROID__
#define QNN_ICU_SYMBOL(name) #name
#else
#define QNN_ICU_STRING(name) #name
#define QNN_ICU_SYMBOL(name) QNN_ICU_STRING(name)
#endif

namespace example {
class UnicodeNfc {
 public:
 private:
  using GetNfc = const UNormalizer2* (*)(UErrorCode*);
  using Normalize = int32_t (*)(
      const UNormalizer2*,
      const UChar*,
      int32_t,
      UChar*,
      int32_t,
      UErrorCode*);
  using FromUtf8 =
      UChar* (*)(UChar*, int32_t, int32_t*, const char*, int32_t, UErrorCode*);
  using ToUtf8 =
      char* (*)(char*, int32_t, int32_t*, const UChar*, int32_t, UErrorCode*);
#ifdef __ANDROID__
  void* library = dlopen("libicu.so", RTLD_NOW | RTLD_LOCAL);
#else
  void* library = dlopen("libicuuc.so", RTLD_NOW | RTLD_LOCAL);
#endif
  GetNfc get_nfc = library
      ? reinterpret_cast<decltype(get_nfc)>(
            dlsym(library, QNN_ICU_SYMBOL(unorm2_getNFCInstance)))
      : nullptr;
  Normalize normalize = library
      ? reinterpret_cast<decltype(normalize)>(
            dlsym(library, QNN_ICU_SYMBOL(unorm2_normalize)))
      : nullptr;
  FromUtf8 from_utf8 = library
      ? reinterpret_cast<decltype(from_utf8)>(
            dlsym(library, QNN_ICU_SYMBOL(u_strFromUTF8)))
      : nullptr;
  ToUtf8 to_utf8 = library ? reinterpret_cast<decltype(to_utf8)>(
                                 dlsym(library, QNN_ICU_SYMBOL(u_strToUTF8)))
                           : nullptr;

 public:
  bool available() const {
    return get_nfc && normalize && from_utf8 && to_utf8;
  }

  ~UnicodeNfc() {
    if (library) {
      dlclose(library);
    }
  }
  UnicodeNfc() = default;
  UnicodeNfc(const UnicodeNfc&) = delete;
  UnicodeNfc& operator=(const UnicodeNfc&) = delete;

  std::string nfc(const std::string& text) const {
    if (!available()) {
      throw std::runtime_error("ICU is unavailable for NFC tokenization");
    }
    if (text.size() >= size_t(std::numeric_limits<int32_t>::max())) {
      throw std::runtime_error("Prompt is too large");
    }
    UErrorCode status = U_ZERO_ERROR;
    std::vector<UChar> input(text.size() + 1);
    int32_t input_size = 0;
    from_utf8(
        input.data(),
        input.size(),
        &input_size,
        text.data(),
        text.size(),
        &status);
    if (U_FAILURE(status)) {
      throw std::runtime_error("Invalid UTF-8 input");
    }
    const auto* normalizer = get_nfc(&status);
    const int32_t length =
        normalize(normalizer, input.data(), input_size, nullptr, 0, &status);
    if (status != U_BUFFER_OVERFLOW_ERROR && U_FAILURE(status)) {
      throw std::runtime_error("NFC sizing failed");
    }
    status = U_ZERO_ERROR;
    std::vector<UChar> output(length + 1);
    normalize(
        normalizer,
        input.data(),
        input_size,
        output.data(),
        output.size(),
        &status);
    if (U_FAILURE(status)) {
      throw std::runtime_error("NFC normalization failed");
    }
    const size_t capacity = size_t(length) * 3 + 1;
    if (capacity > static_cast<size_t>(std::numeric_limits<int32_t>::max())) {
      throw std::runtime_error("Normalized prompt is too large");
    }
    std::string result(capacity, '\0');
    int32_t bytes = 0;
    to_utf8(
        result.data(), result.size(), &bytes, output.data(), length, &status);
    if (U_FAILURE(status)) {
      throw std::runtime_error("UTF-8 conversion failed");
    }
    result.resize(bytes);
    return result;
  }
};

} // namespace example
#undef QNN_ICU_SYMBOL
#undef QNN_ICU_STRING
