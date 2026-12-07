/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */
#include <executorch/examples/qualcomm/oss_scripts/llama/runner/qwen_tokenizer.h>

#if (defined(__ANDROID__) || defined(__linux__)) && \
    __has_include(<unicode/unorm2.h>)
#include <pytorch/tokenizers/hf_tokenizer.h>

#include <executorch/examples/qualcomm/oss_scripts/llm_utils/unicode_nfc.h>
#include <pytorch/tokenizers/pcre2_regex.h>
#include <algorithm>
#include <array>
#include <filesystem>
#include <fstream>
#include <future>

namespace example {
namespace {
using nlohmann::json;
using Ids = std::vector<uint64_t>;

const UnicodeNfc& system_nfc() {
  static const UnicodeNfc nfc;
  return nfc;
}

constexpr char kQwenPattern[] =
    R"((?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+)";

bool uses_qwen_pre_tokenizer(const std::string& path) {
  std::filesystem::path file(path);
  if (std::filesystem::is_directory(file)) {
    file /= "tokenizer.json";
  }
  if (file.extension() != ".json") {
    return false;
  }
  std::ifstream stream(file);
  if (!stream) {
    return false;
  }
  // HF writes these fields ahead of the vocabulary. Stop as soon as we have
  // them so enabling sharding doesn't parse or allocate another vocabulary.
  struct HeaderComplete {};
  json header;
  bool keep_field = false;
  std::string field;
  try {
    auto keep_header = [&](int depth, json::parse_event_t event, json& value) {
      using Event = json::parse_event_t;
      if (depth == 1 && event == Event::key) {
        field = value.get<std::string>();
        keep_field = field == "normalizer" || field == "pre_tokenizer";
        return keep_field;
      }
      if (depth == 1 &&
          (event == Event::object_end || event == Event::array_end ||
           event == Event::value) &&
          keep_field) {
        header[field] = value;
        if (header.size() == 2) {
          throw HeaderComplete{};
        }
      }
      return true;
    };
    [[maybe_unused]] auto parsed = json::parse(stream, keep_header);
    return false;
  } catch (const HeaderComplete&) {
  } catch (const json::exception&) {
    return false;
  }
  const json stages = json::array(
      {{{"type", "Split"},
        {"pattern", {{"Regex", kQwenPattern}}},
        {"behavior", "Isolated"},
        {"invert", false}},
       {{"type", "ByteLevel"},
        {"add_prefix_space", false},
        {"trim_offsets", true},
        {"use_regex", false}}});
  return header["normalizer"] == json{{"type", "NFC"}} &&
      header["pre_tokenizer"] ==
      json{{"type", "Sequence"}, {"pretokenizers", stages}};
}

const std::array<std::string, 256>& byte_symbols() {
  static const auto byte_table = [] {
    tokenizers::ByteLevelPreTokenizer encoder(false, "", false);
    std::array<std::string, 256> table;
    for (size_t i = 0; i < table.size(); ++i) {
      table[i] =
          encoder.pre_tokenize(std::string(1, static_cast<char>(i))).front();
    }
    return table;
  }();
  return byte_table;
}

// HFTokenizer handles special tokens, BOS/EOS, the decoder and the vocabulary.
// Only the normal-text encoding hooks use the Qualcomm prompt path.
class QwenPromptTokenizer final : public tokenizers::HFTokenizer {
 public:
  explicit QwenPromptTokenizer(pcre2_code* regex)
      : regex_(regex, pcre2_code_free) {}

 private:
  // Dispatch via the tokenizer extension point to get this asset's merge ranks.
  using BPETokenizerBase::byte_pair_encode_;

  tokenizers::Error _encode(
      const std::string& input,
      Ids& out,
      uint64_t& last_piece_size) const override {
    std::string normalized;
    try {
      normalized = system_nfc().nfc(input);
    } catch (const std::runtime_error&) {
      return tokenizers::Error::EncodeFailure;
    }
    using MatchData =
        std::unique_ptr<pcre2_match_data, decltype(&pcre2_match_data_free)>;
    MatchData data(
        pcre2_match_data_create_from_pattern(regex_.get(), nullptr),
        pcre2_match_data_free);
    if (!data) {
      return tokenizers::Error::EncodeFailure;
    }
    std::vector<size_t> ends;
    const auto* bytes =
        reinterpret_cast<const unsigned char*>(normalized.data());
    for (size_t pos = 0; pos < normalized.size();) {
      // ICU has validated the subject. This pattern always consumes complete
      // characters and covers the input, including newlines and NUL.
      int matches = pcre2_match(
          regex_.get(),
          bytes,
          normalized.size(),
          pos,
          PCRE2_NO_UTF_CHECK,
          data.get(),
          nullptr);
      if (matches == PCRE2_ERROR_JIT_STACKLIMIT) {
        matches = pcre2_match(
            regex_.get(),
            bytes,
            normalized.size(),
            pos,
            PCRE2_NO_UTF_CHECK | PCRE2_NO_JIT,
            data.get(),
            nullptr);
      }
      if (matches <= 0) {
        return tokenizers::Error::EncodeFailure;
      }
      pos = pcre2_get_ovector_pointer(data.get())[1];
      ends.push_back(pos);
    }
    if (ends.empty()) {
      return tokenizers::Error::Ok;
    }
    constexpr size_t kWorkers = 4;
    std::vector<size_t> cuts{0};
    if (normalized.size() >= 2048) {
      for (size_t i = 1; i < kWorkers; ++i) {
        const auto it = std::lower_bound(
            ends.begin(), ends.end(), normalized.size() / kWorkers * i);
        const size_t cut = static_cast<size_t>(it - ends.begin()) + 1;
        if (cut < ends.size() && cut > cuts.back()) {
          cuts.push_back(cut);
        }
      }
    }
    cuts.push_back(ends.size());
    const auto workers = cuts.size() - 1;
    const auto& byte_table = byte_symbols();
    auto encode_range = [&](size_t worker, Ids& ids, uint64_t& tail) {
      std::string piece;
      size_t pos = cuts[worker] ? ends[cuts[worker] - 1] : 0;
      for (size_t i = cuts[worker]; i < cuts[worker + 1]; ++i) {
        piece.clear();
        for (; pos < ends[i]; ++pos) {
          piece += byte_table[bytes[pos]];
        }
        if (auto id = token_map_->tryGetInteger(piece)) {
          ids.push_back(*id);
          tail = 1;
        } else {
          auto merged = byte_pair_encode_(piece, *token_map_);
          if (!merged.ok()) {
            return merged.error();
          }
          ids.insert(ids.end(), merged->begin(), merged->end());
          tail = merged->size();
        }
      }
      return tokenizers::Error::Ok;
    };
    if (workers == 1) {
      return encode_range(0, out, last_piece_size);
    }
    std::vector<Ids> parts(workers);
    std::vector<uint64_t> tails(workers);
    std::vector<std::future<tokenizers::Error>> jobs;
    for (size_t i = 1; i < workers; ++i) {
      jobs.emplace_back(std::async(
          std::launch::async | std::launch::deferred,
          encode_range,
          i,
          std::ref(parts[i]),
          std::ref(tails[i])));
    }
    auto status = encode_range(0, parts[0], tails[0]);
    for (auto& job : jobs) {
      auto e = job.get();
      if (e != tokenizers::Error::Ok) {
        status = e;
      }
    }
    if (status != tokenizers::Error::Ok) {
      return status;
    }
    for (const auto& p : parts) {
      out.insert(out.end(), p.begin(), p.end());
    }
    last_piece_size = tails.back();
    return tokenizers::Error::Ok;
  }
  std::unique_ptr<pcre2_code, decltype(&pcre2_code_free)> regex_;
};
} // namespace

std::unique_ptr<tokenizers::Tokenizer> load_qwen_prompt_tokenizer(
    const std::string& path) {
  if (system_nfc().available() && uses_qwen_pre_tokenizer(path)) {
    int error;
    PCRE2_SIZE offset;
    auto* regex = pcre2_compile(
        reinterpret_cast<PCRE2_SPTR>(kQwenPattern),
        PCRE2_ZERO_TERMINATED,
        PCRE2_UTF | PCRE2_UCP | PCRE2_ANCHORED,
        &error,
        &offset,
        nullptr);
    if (!regex) {
      return nullptr;
    }
    pcre2_jit_compile(regex, PCRE2_JIT_COMPLETE);
    auto tokenizer = std::make_unique<QwenPromptTokenizer>(regex);
    if (tokenizer->load(path) == tokenizers::Error::Ok) {
      return tokenizer;
    }
  }
  return nullptr;
}
} // namespace example

#else
namespace example {
std::unique_ptr<tokenizers::Tokenizer> load_qwen_prompt_tokenizer(
    const std::string&) {
  return nullptr;
}
} // namespace example
#endif
