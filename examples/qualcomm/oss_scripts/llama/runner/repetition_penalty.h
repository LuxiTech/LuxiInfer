/*
 * This file is part of LuxiInfer.
 * Copyright (c) 2026 深圳陆兮科技有限公司 (LuxiTech Co., Ltd.)
 * SPDX-License-Identifier: LicenseRef-LuxiTech-NC
 *
 * See LICENSES/LicenseRef-LuxiTech-NC.txt for the full terms.
 * Commercial use requires a separate written license: https://www.luxitech.cn/
 */

#pragma once

#include <executorch/examples/qualcomm/oss_scripts/llama/runner/quantized_logits.h>
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <stdexcept>
#include <unordered_map>
#include <vector>

namespace example {

class RepetitionPenalty {
 public:
  static constexpr size_t kDefaultWindowSize = 256;

  explicit RepetitionPenalty(
      float penalty = 1.0f,
      size_t window_size = kDefaultWindowSize)
      : penalty_(penalty), recent_tokens_(window_size) {
    if (window_size == 0) {
      throw std::invalid_argument("repeat_last_n must be positive");
    }
  }

  bool enabled() const {
    return penalty_ != 1.0f;
  }

  void begin_turn(const std::vector<uint64_t>& prompt, bool reset) {
    if (reset) {
      token_counts_.clear();
      next_token_ = 0;
      num_tokens_ = 0;
    }
    if (enabled()) {
      for (uint64_t token : prompt) {
        record_token(token);
      }
    }
  }

  // Only commit accepted tokens, never speculative lookahead candidates.
  void record_token(uint64_t token) {
    if (!enabled()) {
      return;
    }
    if (num_tokens_ == recent_tokens_.size()) {
      auto oldest = token_counts_.find(recent_tokens_[next_token_]);
      if (--oldest->second == 0) {
        token_counts_.erase(oldest);
      }
    } else {
      ++num_tokens_;
    }
    recent_tokens_[next_token_] = token;
    next_token_ = (next_token_ + 1) % recent_tokens_.size();
    ++token_counts_[token];
  }

  template <typename T>
  std::optional<int32_t> argmax_quantized(
      const T* logits,
      int32_t size,
      float scale,
      int64_t zero_point) {
    constexpr auto max_code = std::numeric_limits<T>::max();
    if (enabled() &&
        (penalty_ < 1.0f || !std::isfinite(penalty_) || zero_point < 0 ||
         zero_point > max_code || scale <= 0 ||
         !std::isnormal(scale) ||
         scale > std::numeric_limits<float>::max() / (max_code + 1.0f))) {
      // This path relies on ordered dequantization and a non-increasing penalty.
      return std::nullopt;
    }

    const int32_t maximum = quantized_argmax(logits, size);
    if (!token_counts_.count(maximum)) {
      return maximum;
    }

    repeated_ids_.clear();
    for (const auto& entry : token_counts_) {
      if (entry.first < static_cast<uint64_t>(size)) {
        repeated_ids_.push_back(static_cast<int32_t>(entry.first));
      }
    }
    std::sort(repeated_ids_.begin(), repeated_ids_.end());

    int32_t winner = -1;
    float best_score = -std::numeric_limits<float>::infinity();
    const auto real_logit = [&](int32_t token) {
      return (static_cast<float>(logits[token]) - zero_point) * scale;
    };
    const auto consider = [&](int32_t token, float score) {
      if (winner < 0 || score > best_score) {
        winner = token;
        best_score = score;
      }
    };
    int32_t start = 0;
    const auto consider_unpenalized = [&](int32_t end) {
      if (start < end) {
        const int32_t token =
            start + quantized_argmax(logits + start, end - start);
        consider(token, real_logit(token));
      }
    };
    // Visit each span and penalized ID in vocabulary order for exact ties.
    for (int32_t token : repeated_ids_) {
      consider_unpenalized(token);
      const float score = real_logit(token);
      consider(token, score < 0 ? score * penalty_ : score / penalty_);
      start = token + 1;
    }
    consider_unpenalized(size);
    return winner;
  }

  void apply(
      std::vector<float>& logits,
      float scale = 1.0f,
      int64_t zero_point = 0) const {
    if (!enabled()) {
      return;
    }
    // The sign-dependent penalty must operate on real logits, not unsigned
    // quantized values. For floating-point logits use scale=1, zero_point=0.
    if (scale != 1.0f || zero_point != 0) {
      for (float& logit : logits) {
        logit = (logit - zero_point) * scale;
      }
    }
    for (const auto& entry : token_counts_) {
      uint64_t token = entry.first;
      if (token < logits.size()) {
        float& logit = logits[token];
        logit = logit < 0 ? logit * penalty_ : logit / penalty_;
      }
    }
  }

 private:
  float penalty_;
  std::vector<uint64_t> recent_tokens_;
  size_t next_token_ = 0;
  size_t num_tokens_ = 0;
  std::unordered_map<uint64_t, size_t> token_counts_;
  std::vector<int32_t> repeated_ids_;
};

} // namespace example
