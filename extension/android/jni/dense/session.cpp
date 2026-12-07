/*
 * This file is part of LuxiInfer.
 * Copyright (c) 2026 深圳陆兮科技有限公司 (LuxiTech Co., Ltd.)
 * SPDX-License-Identifier: LicenseRef-LuxiTech-NC
 *
 * See LICENSES/LicenseRef-LuxiTech-NC.txt for the full terms.
 * Commercial use requires a separate written license: https://www.luxitech.cn/
 */

#include "session.h"

#include <executorch/examples/qualcomm/oss_scripts/llama/runner/multimodal_runner/chat_template.h>
#include <executorch/examples/qualcomm/oss_scripts/llama/runner/multimodal_runner/qwen_image.h>
#include <executorch/extension/android/jni/qnn_package_directory.h>
#include <executorch/extension/llm/runner/stats.h>
#include <executorch/runtime/platform/runtime.h>
#include <algorithm>
#include <cmath>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <utility>

namespace executorch::android::dense {
namespace {
using extension::Module;
using extension::llm::MultimodalInput;
using runtime::Error;

void check(
    Error status,
    const char* operation,
    const std::string& detail = {}) {
  if (status == Error::Ok)
    return;
  auto message = std::string(operation) + ": " +
      (detail.empty() ? runtime::to_string(status) : detail);
  if (status == Error::InvalidArgument || status == Error::InvalidProgram)
    throw std::invalid_argument(message);
  throw std::runtime_error(message);
}

std::unique_ptr<Module> module(const std::string& path) {
  if (!std::ifstream(path).good())
    throw std::invalid_argument("Cannot read model file: " + path);
  return std::make_unique<Module>(
      path, Module::LoadMode::MmapUseMlockIgnoreErrors);
}
} // namespace

Session::Session(Config config) : config_(std::move(config)) {
  runtime::runtime_init();
  if (config_.image_height != config_.image_width ||
      config_.image_height <= 0 || config_.image_height > 4096 ||
      config_.image_height % 32)
    throw std::invalid_argument(
        "This dense runner requires a square image grid divisible by 32");
  // Do not mutate PTEs or require the /data/local/tmp paths embedded at export.
  qnn::PackageDirectory packages(config_.libraries);
  auto decoder = module(config_.decoder);
  check(decoder->load(), "Read decoder");
  auto names = decoder->method_names();
  if (!names.ok() || !names->count("kv_forward") ||
      !names->count("prefill_forward"))
    throw std::invalid_argument("Dense JNI requires a Qwen3.5 hybrid PTE");
  auto metadata = decoder->method_meta("prefill_forward");
  if (!metadata.ok())
    throw std::invalid_argument("Cannot read prefill metadata");
  auto embedding_meta = metadata->input_tensor_meta(0);
  auto max_past = decoder->get("get_prefill_max_past");
  if (!embedding_meta.ok() || !max_past.ok() || !max_past->isInt())
    throw std::invalid_argument("Missing prefill capacity metadata");
  const auto shape = embedding_meta->sizes();
  if (embedding_meta->scalar_type() != aten::ScalarType::Float ||
      shape.size() != 3 || shape[0] != 1 || shape[1] <= 0 || shape[2] <= 0)
    throw std::invalid_argument("Decoder input must be FP32 [1, AR, hidden]");
  const int64_t past = max_past->toInt();
  if (past < 0 || past > std::numeric_limits<int32_t>::max() - shape[1])
    throw std::invalid_argument("Invalid prefill capacity metadata");
  auto context = decoder->get(
      names->count("get_attention_valid") ? "get_attention_cache_capacity"
                                          : "get_max_context_len");
  if (!context.ok() || !context->isInt() || context->toInt() <= 0 ||
      context->toInt() > std::numeric_limits<int32_t>::max())
    throw std::invalid_argument("Invalid decoder context length metadata");
  const int32_t capacity =
      static_cast<int32_t>(std::min(past + shape[1], context->toInt()));
  if (config_.context_length == 0)
    config_.context_length = capacity;
  if (config_.context_length < 2 || config_.context_length > capacity)
    throw std::invalid_argument(
        "Requested context exceeds compiled prefill capacity");
  runner_ = std::make_unique<example::QNNMultimodalRunner>(
      module(config_.encoder),
      module(config_.embedding),
      std::move(decoder),
      "qwen3_5",
      config_.tokenizer,
      "",
      "",
      0.0f,
      example::QNNMultimodalRunner::kHybrid,
      true,
      /*ngram=*/0,
      /*window=*/0,
      /*gcap=*/0,
      config_.repetition_penalty,
      config_.repeat_last_n);
}

Session::~Session() = default;
void Session::prepare() {
  runner_->prepare_generation();
}

std::string Session::generate(
    const std::string& prompt,
    const std::string& image,
    int count,
    float temperature,
    bool thinking,
    const std::function<void(const std::string&)>& callback) {
  if (prompt.empty() || count <= 0 || !std::isfinite(temperature) ||
      temperature < 0)
    throw std::invalid_argument(
        "Prompt, token budget or temperature is invalid");
  if (!runner_->context_valid())
    throw std::runtime_error("Dense context is incomplete; call resetContext");
  // A new prompt must fit alongside the previous pending sample and leave room
  // for output.
  const int64_t min_input_tokens = started_ ? 2 : 1;
  if (runner_->context_position() + min_input_tokens >=
          config_.context_length ||
      !runner_->can_start_prefill(min_input_tokens))
    throw std::invalid_argument(
        "Dense prefill cannot start at the current context position; "
        "call resetContext");
  qnn::PackageDirectory packages(config_.libraries);
  std::vector<MultimodalInput> inputs;
  const auto marker = prompt.find(IMG_TOKEN);
  if (marker != std::string::npos &&
      (image.empty() ||
       prompt.find(IMG_TOKEN, marker + IMG_TOKEN.size()) !=
           std::string::npos)) {
    throw std::invalid_argument("Provide one image for each <image> marker");
  }
  if (!image.empty()) {
    auto pixels = example::qwen_image_patches(
        image, config_.image_height, config_.image_width);
    auto meta = runner_->get_encoder_method_meta();
    if (!meta.ok())
      check(meta.error(), "Load vision model", runner_->error_message());
    auto tensor_meta = meta->input_tensor_meta(0);
    if (!tensor_meta.ok() ||
        tensor_meta->scalar_type() != aten::ScalarType::Float ||
        tensor_meta->sizes().size() != 3 || tensor_meta->sizes()[0] != 1 ||
        tensor_meta->sizes()[1] !=
            config_.image_height / 16 * (config_.image_width / 16) ||
        tensor_meta->sizes()[2] != 1536)
      throw std::invalid_argument(
          "Image dimensions do not match the encoder PTE");
    inputs.emplace_back(extension::llm::Image(
        std::move(pixels),
        tensor_meta->sizes()[2],
        tensor_meta->sizes()[1],
        1));
  }
  inputs = format_chat_inputs(
      std::move(inputs),
      marker == std::string::npos && !image.empty() ? IMG_TOKEN + prompt
                                                    : prompt,
      config_.system,
      example::VisionLanguageModel::kQwen3_5,
      started_ ? std::optional<bool>(ended_with_eos_) : std::nullopt,
      thinking);
  extension::llm::GenerationConfig generation;
  generation.echo = false;
  generation.max_new_tokens = count;
  generation.seq_len = config_.context_length;
  generation.temperature = temperature;
  std::string stats;
  bool first_piece = true;
  bool generated = false;
  const auto status = runner_->generate(
      inputs,
      generation,
      [&](const std::string& piece) {
        if (piece.empty() || piece == "<|im_end|>" ||
            piece == "<|endoftext|>" || piece == "<|end_of_text|>")
          return;
        if (callback) {
          if (first_piece && thinking)
            callback("<think>\n");
          callback(piece);
        }
        first_piece = false;
      },
      [&](const llm::Stats& value) {
        generated = value.num_generated_tokens > 0;
        stats = extension::llm::stats_to_json_string(value);
      });
  if (status != Error::Ok) {
    const char* operation = "Dense generation";
    if (!runner_->is_loaded())
      operation = "Load dense model";
    else if (!runner_->context_valid())
      operation = "Dense generation (resetContext is required)";
    check(status, operation, runner_->error_message());
  }
  if (generated) {
    started_ = true;
    ended_with_eos_ = runner_->reached_eos();
  }
  if (!stats.empty()) {
    stats.pop_back();
    stats +=
        ",\"global_kv_tokens\":" + std::to_string(runner_->context_position()) +
        ",\"context_length\":" + std::to_string(config_.context_length) +
        ",\"pending_tokens\":" + (started_ ? "1" : "0") +
        ",\"enable_thinking\":" +
        (thinking ? "true" : "false") + "}";
  }
  return stats;
}

void Session::stop() {
  runner_->stop();
}
void Session::reset() {
  runner_->reset();
  started_ = false;
  ended_with_eos_ = false;
}
} // namespace executorch::android::dense
