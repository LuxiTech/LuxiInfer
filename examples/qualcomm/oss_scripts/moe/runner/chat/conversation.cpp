/*
 * This file is part of LuxiInfer.
 * Copyright (c) 2026 深圳陆兮科技有限公司 (LuxiTech Co., Ltd.)
 * SPDX-License-Identifier: LicenseRef-LuxiTech-NC
 *
 * See LICENSES/LicenseRef-LuxiTech-NC.txt for the full terms.
 * Commercial use requires a separate written license: https://www.luxitech.cn/
 */

#include "conversation.h"
#include <executorch/extension/llm/runner/irunner.h>
#include "../decode_api.h"
#include "../prefill_api.h"
#include "../runtime_utils.h"

#include <executorch/extension/llm/sampler/sampler.h>
#include <algorithm>
#include <cmath>
#include <exception>
#include <fstream>
#include "../prefill/program.h"

namespace moe_chat {
using executorch::extension::llm::time_in_ms;

namespace {

// Bionic requires the tokenizer's native TLS segment to be 64-byte aligned.
alignas(64) thread_local volatile int tokenizer_tls_alignment;
} // namespace

Conversation::Conversation(
    Options settings,
    std::shared_ptr<const moe::ModelAdapter> adapter,
    Client& transport)
    : options(std::move(settings)),
      model(std::move(adapter)),
      client(transport),
      logits(model->info().vocabulary),
      penalty(options.repetition_penalty, options.repeat_last_n) {
  tokenizer_tls_alignment = 1;
  stats.model_load_start_ms = time_in_ms();
}

Conversation::~Conversation() {
  if (decoder_open)
    qwen35_decode_close();
}

void Conversation::apply_request(const Request& request) {
  options.max_new_tokens = request.max_new_tokens.value();
  options.temperature = request.temperature.value();
  options.thinking = request.thinking.value();
  options.ignore_eos = request.ignore_eos.value();
}

std::vector<uint64_t> Conversation::encode(const std::string& text) {
  auto result = tokenizer.encode(text, 0, 0);
  if (!result.ok())
    throw std::runtime_error("Text tokenization failed");
  auto ids = std::move(result.get());
  if (std::any_of(ids.begin(), ids.end(), [this](auto id) {
        return id >= uint64_t(model->info().vocabulary);
      }))
    throw std::runtime_error("Tokenizer produced an out-of-vocabulary token");
  return ids;
}

std::vector<uint64_t>
Conversation::prompt_tokens(const std::string& text, bool first, bool image) {
  auto ids = encode(model->prompt(
      {text, options.system_prompt, first, ended, image, options.thinking}));
  const auto images =
      std::count(ids.begin(), ids.end(), model->info().image_pad);
  if (images != int(image))
    throw std::runtime_error(
        "Use --image-path or /image for image input; do not insert vision markers manually");
  if (image) {
    if (!image_layout)
      throw std::runtime_error("Vision assets are not deployed");
    const auto at = std::find(ids.begin(), ids.end(), model->info().image_pad);
    ids.insert(at, image_layout->tokens() - 1, model->info().image_pad);
  }
  return ids;
}

void Conversation::prepare(const Request* first) {
  if (first) {
    request_start = first->submitted;
    apply_request(*first);
    options.image_path = first->image_path;
  }
  if (tokenizer.load(options.tokenizer_path) != tokenizers::Error::Ok)
    throw std::runtime_error(
        "Cannot load tokenizer: " + options.tokenizer_path);
  for (const auto& marker : model->info().special_tokens) {
    const auto ids = encode(marker.first);
    if (ids.size() != 1 || ids[0] != marker.second)
      throw std::runtime_error("Tokenizer does not match the exported model");
  }
  rotary = std::make_unique<RotaryPositions>(
      options.model_root, model->info().image_pad);
  validate_rope_tables(
      rotary->cos.size() * sizeof(float),
      rotary->sin.size() * sizeof(float),
      options.capacity);
  if (options.vision_enabled &&
      std::ifstream(options.model_root + "/prefill/vision.bin"))
    image_layout = std::make_unique<ImageLayout>(
        options.model_root, model->info().image_pad);
  if (first && !first->image_path.empty() && !image_layout)
    throw std::runtime_error(
        "Deploy vision.bin, VISION.json and model-config.json before using --image-path");
  if (!first) {
    rotary->save(options.model_root);
    configure_environment(
        options, model->info(), options.prefill_workspace_tokens, 0);
    return;
  }
  first_tokens = prompt_tokens(first->prompt, true, !first->image_path.empty());
  stats.token_encode_end_ms = time_in_ms();
  const size_t valid = first_tokens.size();
  const size_t target = (valid + 127) / 128 * 128;
  if (valid >= size_t(options.capacity))
    throw std::invalid_argument("Initial prompt leaves no room for generation");
  rotary->append(first_tokens, 0, image_layout.get());
  last_input_token = first_tokens.back();
  rotary->save(options.model_root);
  if (!first->image_path.empty()) {
    const auto started = Clock::now();
    first_pixels = image_patches(first->image_path, *image_layout);
    initial_prompt_ms += elapsed(started);
  }
  std::ofstream file(
      options.model_root + "/prefill/tokens.i64", std::ios::binary);
  auto padded = first_tokens;
  padded.resize(target, model->info().end_of_text);
  file.write(reinterpret_cast<const char*>(padded.data()), padded.size() * 8);
  if (!file)
    throw std::runtime_error("Cannot write prefill tokens");
  file.close();
  configure_environment(
      options, model->info(), padded.size(), first_tokens.size());
  const size_t image_tokens = std::count(
      first_tokens.begin(), first_tokens.end(), model->info().image_pad);
  printf(
      "CHAT_INPUT valid_tokens=%zu text_and_template_tokens=%zu image_tokens=%zu padded_tokens=%zu ar128_blocks=%zu\n",
      first_tokens.size(),
      first_tokens.size() - image_tokens,
      image_tokens,
      padded.size(),
      padded.size() / 128);
  stats.num_prompt_tokens = first_tokens.size();
}

std::vector<float> Conversation::initial_image(VisionEncoder* encoder) {
  vision = encoder;
  if (first_pixels.empty())
    return {};
  const auto started = Clock::now();
  stats.on_model_execution_begin();
  auto features = encode_image(vision, first_pixels);
  stats.on_model_execution_end();
  initial_prompt_ms += elapsed(started);
  if (features.size() != size_t(image_layout->tokens()) * model->info().hidden_size)
    throw std::runtime_error("Vision output differs from image token count");
  first_pixels.clear();
  first_pixels.shrink_to_fit();
  return features;
}

bool Conversation::prefill(
    const std::vector<uint64_t>& ids,
    const std::vector<float>& features) {
  if (client.stopped()) {
    needs_reset = true;
    return false;
  }
  Qwen35SessionState state;
  if (qwen35_decode_export_state(&state))
    throw std::runtime_error(qwen35_decode_error());
  std::vector<int64_t> tokens;
  if (pending >= 0)
    tokens.push_back(pending);
  tokens.insert(tokens.end(), ids.begin(), ids.end());
  stats.num_prompt_tokens = tokens.size();
  needs_reset = true;
  try {
    stats.on_model_execution_begin();
    qwen35_prefill_append(
        tokens.data(),
        tokens.size(),
        features.data(),
        features.size(),
        rotary->cos.data(),
        rotary->sin.data(),
        rotary->cos.size(),
        state,
        logits.data(),
        [this] { return client.stopped(); });
    stats.on_model_execution_end();
  } catch (...) {
    // A partially filled slot may no longer contain its former expert. Mark
    // all slots cold before reset; never publish stale payload identities.
    state.aborted = true;
    for (auto& layer : state.layer) {
      std::fill(std::begin(layer.experts), std::end(layer.experts), -1);
      std::fill(std::begin(layer.stamps), std::end(layer.stamps), 0);
    }
    if (qwen35_decode_import_state(&state))
      throw std::runtime_error(qwen35_decode_error());
    if (client.stopped())
      return false;
    throw;
  }
  if (qwen35_decode_import_state(&state))
    throw std::runtime_error(qwen35_decode_error());
  pending = -1;
  needs_reset = false;
  penalty.begin_turn(ids, empty);
  last_input_token = ids.back();
  return true;
}

GenerationResult Conversation::generate() {
  const int begin = qwen35_decode_position();
  const int limit = std::min(options.max_new_tokens, options.capacity - begin);
  executorch::extension::llm::Sampler sampler(
      model->info().vocabulary, options.temperature, 0.9f, 42);
  uint64_t previous = last_input_token;
  const auto started = Clock::now();
  stats.prompt_eval_end_ms = time_in_ms();
  stats.num_generated_tokens = 0;
  int decode_steps = 0;
  double decode_step_ms = 0;
  std::optional<double> request_to_first_token_ms;
  if (options.thinking && !model->info().thinking_output.empty())
    client.token(model->info().thinking_output);
  ended = false;
  auto reason = limit < options.max_new_tokens ? StopReason::ContextLimit
                                               : StopReason::TokenLimit;
  for (int i = 0; i < limit; ++i) {
    if (client.stopped()) {
      reason = StopReason::Stopped;
      break;
    }
    stats.on_sampling_begin();
    penalty.apply(logits);
    pending = sampler.sample(logits.data());
    penalty.record_token(pending);
    stats.on_sampling_end();
    if (i == 0) {
      stats.first_token_ms = time_in_ms();
      request_to_first_token_ms = elapsed(request_start);
    }
    ++stats.num_generated_tokens;
    const auto& stop_tokens = model->info().stop_tokens;
    ended = std::find(stop_tokens.begin(), stop_tokens.end(), pending) != stop_tokens.end();
    if (ended && !options.ignore_eos) {
      reason = StopReason::Eos;
      break;
    }
    const bool marker = pending == model->info().think_start ||
        pending == model->info().think_end;
    auto piece = tokenizer.decode(previous, pending, !marker);
    if (!piece.ok())
      throw std::runtime_error("Output detokenization failed");
    client.token(piece.get());
    previous = pending;
    if (client.stopped()) {
      reason = StopReason::Stopped;
      break;
    }
    if (i + 1 < limit) {
      stats.on_model_execution_begin();
      const auto step_started = Clock::now();
      if (qwen35_decode_step(pending, logits.data(), logits.size()))
        throw std::runtime_error(qwen35_decode_error());
      decode_step_ms += elapsed(step_started);
      ++decode_steps;
      stats.on_model_execution_end();
      pending = -1;
    }
  }
  ++turns;
  empty = false;
  stats.inference_end_ms = time_in_ms();
  const int position = qwen35_decode_position();
  printf(
      "CHAT_TURN turn=%d input_position=%d output_position=%d generated=%lld eos=%d elapsed_ms=%.6f decode_steps=%d decode_step_total_ms=%.6f\n",
      turns,
      begin,
      position,
      (long long)stats.num_generated_tokens,
      ended,
      elapsed(started),
      decode_steps,
      decode_step_ms);
  return {
      stats,
      reason,
      false,
      position,
      int(pending >= 0),
      options.capacity,
      options.thinking,
      options.ignore_eos,
      elapsed(started),
      std::nullopt,
      request_to_first_token_ms};
}

void Conversation::reset_context() {
  if (qwen35_decode_reset())
    throw std::runtime_error(qwen35_decode_error());
  pending = -1;
  ended = false;
  empty = true;
  needs_reset = false;
  rotary->reset();
  if (qwen35_decode_set_inputs(
          nullptr,
          0,
          rotary->cos.data(),
          rotary->sin.data(),
          rotary->cos.size()))
    throw std::runtime_error(qwen35_decode_error());
}

GenerationResult Conversation::turn(const Request& request) {
  request_start = request.submitted;
  apply_request(request);
  if (needs_reset)
    throw std::logic_error("Reset the conversation after interrupted input");
  const bool image = !request.image_path.empty();
  stats.reset();
  stats.inference_start_ms = time_in_ms();
  const auto started = Clock::now();
  const auto ids = prompt_tokens(request.prompt, empty, image);
  stats.token_encode_end_ms = time_in_ms();
  int output_limit = options.max_new_tokens;
  if (request.budget) {
    executorch::extension::llm::GenerationConfig budget;
    budget.max_new_tokens = request.budget->max_new_tokens;
    budget.seq_len = request.budget->seq_len;
    output_limit = budget.resolve_max_new_tokens(
        options.capacity,
        qwen35_decode_position() + int(ids.size()) + (pending >= 0));
  }
  if (output_limit < 1)
    throw std::runtime_error("No generation budget remains after the prompt");
  if (qwen35_decode_position() + int(ids.size()) + (pending >= 0) >=
      options.capacity)
    throw std::runtime_error("Context is full; reset the conversation");
  std::vector<float> features;
  if (image) {
    if (!vision || !image_layout)
      throw std::runtime_error(
          "Vision was not enabled when creating this module");
    const auto pixels = image_patches(request.image_path, *image_layout);
    stats.on_model_execution_begin();
    features = encode_image(vision, pixels);
    stats.on_model_execution_end();
    if (features.size() != size_t(image_layout->tokens()) * model->info().hidden_size)
      throw std::runtime_error("Vision output differs from image token count");
  }
  rotary->append(
      ids, qwen35_decode_position() + (pending >= 0), image_layout.get());
  if (qwen35_decode_set_inputs(
          features.data(),
          features.size(),
          rotary->cos.data(),
          rotary->sin.data(),
          rotary->cos.size()))
    throw std::runtime_error(qwen35_decode_error());
  if (!prefill(ids, features)) {
    stats.inference_end_ms = time_in_ms();
    stats.prompt_eval_end_ms = stats.inference_end_ms;
    return {
        stats,
        StopReason::Stopped,
        true,
        qwen35_decode_position(),
        int(pending >= 0),
        options.capacity,
        options.thinking,
        options.ignore_eos};
  }
  printf(
      "CHAT_APPEND turn=%d tokens=%zu position=%d elapsed_ms=%.6f state_reset=0\n",
      turns + 1,
      ids.size(),
      qwen35_decode_position(),
      elapsed(started));
  options.max_new_tokens = output_limit;
  return generate();
}

GenerationResult Conversation::open_decode(moe::PrefillResult prefill) {
  if (qwen35_decode_session_state_size(sizeof(Qwen35SessionState)) !=
      sizeof(Qwen35SessionState))
    throw std::runtime_error("Decode cache ABI differs from the runner");
  if (moe::decode::open((options.model_root + "/decode").c_str(), 4096, model))
    throw std::runtime_error(qwen35_decode_error());
  decoder_open = true;
  if (!first_tokens.empty()) {
    stats.num_prompt_tokens = first_tokens.size();
    initial_prompt_ms += prefill.loop_ms;
    stats.aggregate_model_execution_time_ms +=
        static_cast<long>(prefill.loop_ms);
    stats.model_execution_end_ms = time_in_ms();
    stats.model_execution_start_ms =
        stats.model_execution_end_ms - static_cast<long>(prefill.loop_ms);
    if (prefill.logits.size() != logits.size())
      throw std::runtime_error("Unexpected first prefill logit count");
    logits = std::move(prefill.logits);
    const double handoff_ms = elapsed(prefill.finished);
    // Prefill runs while resident sessions are being constructed. Keep its
    // measured work in prompt evaluation rather than model-load time.
    stats.model_load_end_ms =
        time_in_ms() - static_cast<long>(initial_prompt_ms);
    stats.inference_start_ms = stats.model_load_end_ms;
    stats.token_encode_end_ms = stats.inference_start_ms;
    penalty.begin_turn(first_tokens, true);
    auto first = generate();
    first.handoff_ms = handoff_ms;
    return first;
  }
  stats.model_load_end_ms = time_in_ms();
  return {};
}

} // namespace moe_chat
