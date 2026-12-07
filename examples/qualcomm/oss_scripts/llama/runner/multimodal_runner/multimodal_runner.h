/*
 * Copyright (c) Qualcomm Innovation Center, Inc.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

// Multimodal runner that extends the base llama runner with vision capabilities

#pragma once

#include <atomic>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <variant>

#include <executorch/examples/qualcomm/oss_scripts/llama/runner/cache_utils.h>
#include <executorch/examples/qualcomm/oss_scripts/llama/runner/decoder_runner.h>
#include <executorch/examples/qualcomm/oss_scripts/llama/runner/imem_alloc.h>
#include <executorch/examples/qualcomm/oss_scripts/llama/runner/kv_manager.h>
#include <executorch/examples/qualcomm/oss_scripts/llama/runner/multimodal_runner/encoder.h>
#include <executorch/examples/qualcomm/oss_scripts/llama/runner/multimodal_runner/multimodal_embedding_merger.h>
#include <executorch/examples/qualcomm/oss_scripts/llama/runner/multimodal_runner/multimodal_prompt_processor.h>
#include <executorch/examples/qualcomm/oss_scripts/llama/runner/multimodal_runner/multimodal_token_generator.h>
#include <executorch/examples/qualcomm/oss_scripts/llama/runner/multimodal_runner/tok_embedding_processor.h>
#include <executorch/examples/qualcomm/oss_scripts/llama/runner/multimodal_runner/tok_embedding_runner.h>
#include <executorch/extension/llm/runner/audio.h>
#include <executorch/extension/llm/runner/image.h>
#include <executorch/extension/llm/runner/irunner.h>
#include <executorch/extension/llm/runner/multimodal_input.h>
#include <executorch/extension/llm/runner/multimodal_runner.h>
#include <executorch/extension/llm/runner/stats.h>
#include <executorch/extension/module/module.h>
#include <pytorch/tokenizers/tokenizer.h>

namespace example {

enum class Modality {
  kAudio = 0,
  kVision,
};

enum class VisionLanguageModel {
  kSmolvlm = 0,
  kInternvl3,
  kQwen3_5,
};

enum class AudioLanguageModel {
  kGraniteSpeech = 0,
};

using ModelVersion = std::variant<VisionLanguageModel, AudioLanguageModel>;

constexpr Modality modality_of(const VisionLanguageModel& vlm) {
  return Modality::kVision;
}

constexpr Modality modality_of(const AudioLanguageModel& alm) {
  return Modality::kAudio;
}

inline Modality modality_of(const ModelVersion& model_version) {
  return std::visit(
      [](const auto& model) { return modality_of(model); }, model_version);
}

class QNNMultimodalRunner
    : public executorch::extension::llm::MultimodalRunner {
 public:
  enum EvalMode {
    kKVCached = 0,
    kHybrid,
    kLookaheadDecoding,
    kUnsupported,
  };

  explicit QNNMultimodalRunner(
      std::unique_ptr<executorch::extension::Module> encoder,
      std::unique_ptr<executorch::extension::Module> tok_embedding,
      std::unique_ptr<executorch::extension::Module> text_decoder,
      const std::string& model_version,
      const std::string& tokenizer_path,
      const std::string& performance_output_path,
      const std::string& dump_logits_path,
      const float temperature = 0.8f,
      const int eval_mode = EvalMode::kHybrid,
      const bool shared_buffer = false,
      const int ngram = 0,
      const int window = 0,
      const int gcap = 0,
      const float repetition_penalty = 1.0f,
      size_t repeat_last_n = RepetitionPenalty::kDefaultWindowSize);

  bool is_loaded() const override;
  ~QNNMultimodalRunner() override;
  executorch::runtime::Error load() override;
  void stop() override;
  void reset() override;
  void prepare_generation() {
    stop_requested_.store(false, std::memory_order_relaxed);
    generation_prepared_ = true;
  }
  int64_t context_position() const {
    return cur_pos_;
  }
  int32_t context_length() const {
    return context_len_;
  }
  bool context_valid() const {
    return context_valid_;
  }
  bool can_start_prefill(int64_t input_tokens = 1) const {
    return prompt_processor_
        ? prompt_processor_->can_prefill(cur_pos_, input_tokens)
        : cur_pos_ == 0;
  }
  const std::string& error_message() const {
    return error_message_;
  }
  bool reached_eos() const {
    return has_pending_token_ && token_generator_->is_eos(pending_token_);
  }

  executorch::runtime::Error generate(
      const std::vector<executorch::extension::llm::MultimodalInput>& inputs,
      const executorch::extension::llm::GenerationConfig& config,
      std::function<void(const std::string&)> token_callback = {},
      std::function<void(const executorch::llm::Stats&)> stats_callback = {})
      override;

  executorch::runtime::Result<ModelVersion> get_model_version();
  executorch::runtime::Result<executorch::runtime::MethodMeta>
  get_encoder_method_meta();

 private:
  executorch::runtime::Result<bool> validate_embedding_io(
      const executorch::runtime::MethodMeta& embedding,
      const executorch::runtime::MethodMeta& decoder,
      int32_t ar);
  executorch::runtime::Error fail(
      executorch::runtime::Error code,
      std::string message);
  std::string error_message_;

  // Modules
  std::unique_ptr<executorch::extension::Module> encoder_;
  std::unique_ptr<executorch::extension::Module> tok_embedding_;
  std::unique_ptr<executorch::extension::Module> text_decoder_;

  inline static const std::string kEncoderForwardName = "forward";

  int32_t context_len_{0};
  int32_t prompt_ar_len_{1};
  int32_t position_id_dim_{1};

  int ngram_{0};
  int window_{0};
  int gcap_{0};

  // Defaults to StaticCahce, indicating that the model does not use a
  // global/local architecture.
  int64_t cur_pos_{0};
  int32_t position_delta_{0};
  uint64_t pending_token_{0};
  bool has_pending_token_{false};
  bool context_valid_{true};
  // An owner can publish a request for cancellation before entering generate().
  bool generation_prepared_{false};
  std::atomic<bool> stop_requested_{false};

  std::string tokenizer_path_;
  std::string performance_output_path_;
  std::string dump_logits_path_;
  float temperature_;
  float repetition_penalty_;
  size_t repeat_last_n_;
  EvalMode eval_mode_;
  bool shared_buffer_;

  ModelVersion model_version_;
  std::unique_ptr<IMemAlloc> buffer_manager_;
  std::unique_ptr<KVManager> kv_manager_;
  std::unique_ptr<tokenizers::Tokenizer> tokenizer_;
  std::unique_ptr<DecoderRunner> decoder_runner_;
  std::unique_ptr<MultimodalPromptProcessor> prompt_processor_;
  std::unique_ptr<MultimodalTokenGenerator> token_generator_;
  std::unique_ptr<EncoderRunner> encoder_runner_;
  std::unique_ptr<TokenEmbeddingRunner> tok_embedding_runner_;
  std::unique_ptr<TokenEmbeddingProcessor> tok_embedding_processor_;
  std::unique_ptr<TokenEmbeddingProcessor> tok_embedding_generator_;
  std::unique_ptr<MultimodalEmbeddingMerger> embedding_merger_;

  // stats
  executorch::llm::Stats stats_;
};
} // namespace example
