/*
 * This file is part of LuxiInfer.
 * Copyright (c) 2026 深圳陆兮科技有限公司 (LuxiTech Co., Ltd.)
 * SPDX-License-Identifier: LicenseRef-LuxiTech-NC
 *
 * See LICENSES/LicenseRef-LuxiTech-NC.txt for the full terms.
 * Commercial use requires a separate written license: https://www.luxitech.cn/
 */

#include "tokenizer.h"

#include <executorch/examples/qualcomm/oss_scripts/llm_utils/unicode_nfc.h>
#include <cstdlib>
#include <fstream>
#include <unistd.h>

namespace moe_chat {

tokenizers::Error DeviceTokenizer::load(const std::string& path) {
  std::ifstream source(path);
  if (!source)
    throw std::runtime_error("Cannot open tokenizer: " + path);
  nlohmann::json config;
  source >> config;
  if (config.at("normalizer") != nlohmann::json{{"type", "NFC"}})
    throw std::runtime_error(
        "Expected the Qwen3.5 NFC tokenizer configuration");
  config["normalizer"] = nullptr;
  // Android apps cannot write /data/local/tmp. JNI supplies its private cache.
  const char* cache = getenv("QWEN35_TOKENIZER_CACHE");
  std::string name = std::string(cache ? cache : "/data/local/tmp") +
      "/qwen35-tokenizer-XXXXXX";
  const int fd = mkstemp(name.data());
  const char* temporary = name.c_str();
  if (fd < 0)
    throw std::runtime_error("Cannot create tokenizer configuration");
  ::close(fd);

  struct Remove {
    const char* path;

    ~Remove() {
      unlink(path);
    }
  } remove{temporary};

  {
    std::ofstream file(temporary);
    file << config;
    if (!file)
      throw std::runtime_error("Cannot write tokenizer configuration");
  }
  return tokenizers::HFTokenizer::load(temporary);
}

tokenizers::Result<std::vector<uint64_t>>
DeviceTokenizer::encode(const std::string& text, int8_t bos, int8_t eos) const {
  static const example::UnicodeNfc unicode;
  return tokenizers::HFTokenizer::encode(unicode.nfc(text), bos, eos);
}
} // namespace moe_chat
