/*
 * Copyright (c) Qualcomm Innovation Center, Inc.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <executorch/examples/qualcomm/oss_scripts/llama/runner/token_generator.h>
#include <chrono>
#include <numeric>

using executorch::aten::TensorImpl;
using executorch::runtime::Error;
using executorch::runtime::EValue;
using executorch::runtime::MethodMeta;
using executorch::runtime::Result;
using executorch::runtime::TensorInfo;

namespace example {
TokenGenerator::TokenGenerator(
    tokenizers::Tokenizer* tokenizer,
    DecoderRunner* decoder_runner,
    KVManager* kv_manager,
    const std::string& method_name,
    std::unique_ptr<std::unordered_set<uint64_t>>&& eos_ids,
    Metadata metadata,
    executorch::llm::Stats* stats,
    std::unique_ptr<MethodMeta> method_meta)
    : tokenizer_(tokenizer),
      decoder_runner_(decoder_runner),
      kv_manager_(kv_manager),
      method_name_(method_name),
      eos_ids_(std::move(eos_ids)),
      stats_(stats),
      metadata_(metadata) {
  k_cache_in_.resize(metadata_.num_layers);
  v_cache_in_.resize(metadata_.num_layers);
  k_cache_out_.resize(metadata_.num_layers);
  v_cache_out_.resize(metadata_.num_layers);

  // Calculate I/O size
  Result<TensorInfo> attention_mask = method_meta->input_tensor_meta(1);
  Result<TensorInfo> logits = method_meta->output_tensor_meta(0);

  input_toks_.size = metadata_.ar_len * sizeof(int64_t);
  input_pos_.size = metadata_.ar_len * sizeof(int32_t);
  attention_mask_.dtype = attention_mask->scalar_type();
  attention_mask_.size = attention_mask->nbytes();

  switch (metadata_.cache_mode) {
    case CacheMode::StaticCahce:
      window_attention_mask_.size = 0;
      break;
    case CacheMode::HybridCache: {
      Result<TensorInfo> window_attention_mask =
          method_meta->input_tensor_meta(2);
      window_attention_mask_.dtype = window_attention_mask->scalar_type();
      window_attention_mask_.size = window_attention_mask->nbytes();
      break;
    }
    default:
      ET_CHECK_MSG(false, "Unsupported llama cache mode");
      break;
  }

  logits_.dtype = logits->scalar_type();
  logits_.size = logits->nbytes();
}
void TokenGenerator::init_io(
    IMemAlloc* buffer_manager,
    Result<MethodMeta> method_meta) {
  size_t idx = 0;
  input_tensors_.reserve(method_meta->num_inputs());
  output_tensors_.reserve(method_meta->num_outputs());
  // [I]: input_tokens
  Result<TensorInfo> input_toks = method_meta->input_tensor_meta(idx++);
  input_toks_.data =
      reinterpret_cast<int64_t*>(buffer_manager->allocate(input_toks_.size));
  input_toks_.tensor = std::make_unique<TensorImpl>(
      input_toks->scalar_type(),
      input_toks->sizes().size(),
      const_cast<TensorImpl::SizesType*>(input_toks->sizes().data()),
      input_toks_.data,
      const_cast<TensorImpl::DimOrderType*>(input_toks->dim_order().data()));
  input_tensors_.emplace_back(input_toks_.tensor.get());
  buffer_manager->add_memory_info(
      input_toks_.data, input_toks_.size, input_toks.get());

  // [I]: attention_mask
  Result<TensorInfo> attention_mask = method_meta->input_tensor_meta(idx++);
  attention_mask_.size = attention_mask->nbytes();
  attention_mask_.data = buffer_manager->allocate(attention_mask_.size);
  attention_mask_.tensor = std::make_unique<TensorImpl>(
      attention_mask->scalar_type(),
      attention_mask->sizes().size(),
      const_cast<TensorImpl::SizesType*>(attention_mask->sizes().data()),
      attention_mask_.data,
      const_cast<TensorImpl::DimOrderType*>(
          attention_mask->dim_order().data()));
  input_tensors_.emplace_back(attention_mask_.tensor.get());
  buffer_manager->add_memory_info(
      attention_mask_.data, attention_mask_.size, attention_mask.get());

  // [I]: sliding window attention_mask
  if (metadata_.cache_mode == CacheMode::HybridCache) {
    Result<TensorInfo> window_attention_mask =
        method_meta->input_tensor_meta(idx++);
    window_attention_mask_.size = window_attention_mask->nbytes();
    const auto window_mask_sizes = window_attention_mask->sizes();
    window_context_len_swa_ = window_mask_sizes[window_mask_sizes.size() - 1];
    true_swa_enabled_swa_ =
        kv_manager_->uses_swa_mask(window_context_len_swa_);
    window_attention_mask_.data =
        buffer_manager->allocate(window_attention_mask_.size);
    window_attention_mask_.tensor = std::make_unique<TensorImpl>(
        window_attention_mask->scalar_type(),
        window_attention_mask->sizes().size(),
        const_cast<TensorImpl::SizesType*>(
            window_attention_mask->sizes().data()),
        window_attention_mask_.data,
        const_cast<TensorImpl::DimOrderType*>(
            window_attention_mask->dim_order().data()));
    input_tensors_.emplace_back(window_attention_mask_.tensor.get());
    buffer_manager->add_memory_info(
        window_attention_mask_.data,
        window_attention_mask_.size,
        window_attention_mask.get());
  }

  // [I]: input_pos
  Result<TensorInfo> input_pos = method_meta->input_tensor_meta(idx++);
  input_pos_.data =
      reinterpret_cast<int32_t*>(buffer_manager->allocate(input_pos_.size));
  input_pos_.tensor = std::make_unique<TensorImpl>(
      input_pos->scalar_type(),
      input_pos->sizes().size(),
      const_cast<TensorImpl::SizesType*>(input_pos->sizes().data()),
      input_pos_.data,
      const_cast<TensorImpl::DimOrderType*>(input_pos->dim_order().data()));
  input_tensors_.emplace_back(input_pos_.tensor.get());
  buffer_manager->add_memory_info(
      input_pos_.data, input_pos_.size, input_pos.get());

  // [I] kv_cache
  // Prepare the vector of EValue for kv cache to evict token
  cache_inputs_.reserve(2 * metadata_.num_layers);
  size_t index = idx; // bypass input_tokens, atten_mask, input_pos
  for (int cache_group = 0; cache_group < 2; ++cache_group) {
    std::vector<std::unique_ptr<TensorImpl>>& cache =
        (cache_group == 0 ? k_cache_in_ : v_cache_in_);
    std::vector<KVCache> cache_ptrs = (cache_group == 0)
        ? kv_manager_->get_k_cache_()
        : kv_manager_->get_v_cache_();
    for (int layer = 0; layer < metadata_.num_layers; ++layer, ++index) {
      Result<TensorInfo> kv_cache = method_meta->input_tensor_meta(index);

      cache[layer] = std::make_unique<TensorImpl>(
          kv_cache->scalar_type(),
          kv_cache->sizes().size(),
          const_cast<TensorImpl::SizesType*>(kv_cache->sizes().data()),
          cache_ptrs[layer].buffer,
          const_cast<TensorImpl::DimOrderType*>(kv_cache->dim_order().data()));
      input_tensors_.emplace_back(cache[layer].get());
      cache_inputs_.emplace_back(input_tensors_.back());
      buffer_manager->add_memory_info(
          cache_ptrs[layer].buffer, cache[layer]->nbytes(), kv_cache.get());
    }
  }

  // [O]: logits
  Result<TensorInfo> logits = method_meta->output_tensor_meta(0);
  logits_.size = logits->nbytes();
  logits_.data = buffer_manager->allocate(logits_.size);
  logits_.tensor = std::make_unique<TensorImpl>(
      logits->scalar_type(),
      logits->sizes().size(),
      const_cast<TensorImpl::SizesType*>(logits->sizes().data()),
      logits_.data,
      const_cast<TensorImpl::DimOrderType*>(logits->dim_order().data()));
  output_tensors_.emplace_back(logits_.tensor.get());
  buffer_manager->add_memory_info(logits_.data, logits_.size, logits.get());

  // [O] kv_cache
  index = 1;
  for (int cache_group = 0; cache_group < 2; ++cache_group) {
    std::vector<std::unique_ptr<TensorImpl>>& cache =
        (cache_group == 0 ? k_cache_out_ : v_cache_out_);
    std::vector<KVCache> cache_ptrs = (cache_group == 0)
        ? kv_manager_->get_k_cache_()
        : kv_manager_->get_v_cache_();
    for (int layer = 0; layer < metadata_.num_layers; ++layer, ++index) {
      Result<TensorInfo> kv_cache = method_meta->output_tensor_meta(index);
      cache[layer] = std::make_unique<TensorImpl>(
          kv_cache->scalar_type(),
          kv_cache->sizes().size(),
          const_cast<TensorImpl::SizesType*>(kv_cache->sizes().data()),
          cache_ptrs[layer].output_buffer,
          const_cast<TensorImpl::DimOrderType*>(kv_cache->dim_order().data()));
      output_tensors_.emplace_back(cache[layer].get());
      buffer_manager->add_memory_info(
          cache_ptrs[layer].output_buffer,
          cache[layer]->nbytes(),
          kv_cache.get());
    }
  }
  // Prepare the vector of EValue to run inference
  inputs_.reserve(input_tensors_.size());
  for (auto& input_tensor : input_tensors_) {
    inputs_.emplace_back(std::move(input_tensor));
  }
}

const std::vector<std::byte>& TokenGenerator::get_all_logits() {
  return token_all_logits_;
}

// This function only considers the case where token_generator_ar_len equals 1.
executorch::runtime::Error TokenGenerator::configure_thinking(
    bool repair_eos,
    bool enable_budget,
    int32_t budget,
    const std::vector<uint64_t>& prompt) {
  thinking_ = ThinkingController();
  if (!repair_eos && !enable_budget) {
    return executorch::runtime::Error::Ok;
  }
  std::vector<uint64_t> ids;
  for (const auto* text :
       {"<think>", "</think>", "<|im_start|>", "<|im_end|>"}) {
    auto encoded = tokenizer_->encode(text, 0, 0);
    ET_CHECK_OR_RETURN_ERROR(
        encoded.ok() && encoded.get().size() == 1 &&
            encoded.get()[0] < static_cast<uint64_t>(metadata_.vocab_size),
        InvalidArgument,
        "Thinking controls require single-token ChatML/think markers: %s",
        text);
    ids.push_back(encoded.get()[0]);
  }
  ET_CHECK_OR_RETURN_ERROR(
      std::unordered_set<uint64_t>(ids.begin(), ids.end()).size() ==
              ids.size() &&
          eos_ids_->count(ids[0]) == 0 && eos_ids_->count(ids[1]) == 0,
      InvalidArgument,
      "Think markers must be distinct tokens and must not be EOS");
  auto header = tokenizer_->encode("<|im_start|>assistant\n", 0, 0);
  ET_CHECK_OR_RETURN_ERROR(
      header.ok() && !header.get().empty() && header.get()[0] == ids[2],
      InvalidArgument,
      "Cannot encode assistant header");
  thinking_.begin_turn(
      repair_eos,
      enable_budget,
      budget,
      ids[0],
      ids[1],
      ids[2],
      ids[3],
      header.get(),
      prompt);
  return executorch::runtime::Error::Ok;
}

uint64_t TokenGenerator::select_thinking_token(
    uint64_t sampled,
    int64_t remaining_slots) {
  if (!thinking_.enabled()) {
    return sampled;
  }
  const auto token =
      thinking_.select(sampled, eos_ids_->count(sampled) > 0, remaining_slots);
  if (thinking_.reason() != ThinkingController::Reason::None) {
    const char* reason = thinking_.reason() == ThinkingController::Reason::Eos
        ? "early_eos"
        : (thinking_.reason() == ThinkingController::Reason::Budget
               ? "think_budget"
               : "context_limit");
    ET_LOG(
        Info,
        "[QNN_THINK] forced_close reason=%s, sampled=%llu, emitted=%llu, thinking_tokens=%lld, remaining_slots=%lld",
        reason,
        static_cast<unsigned long long>(sampled),
        static_cast<unsigned long long>(token),
        static_cast<long long>(thinking_.generated_think_tokens()),
        static_cast<long long>(remaining_slots));
  }
  return token;
}

Error TokenGenerator::prepare_io(uint64_t cur_token, int64_t start_pos) {
  kv_manager_->prepare_attention_lengths(attention_mask_.data, 1, start_pos);
  // update input_tok
  *input_toks_.data =
      metadata_.use_int64_token ? cur_token : static_cast<int32_t>(cur_token);
  // update position_ids
  *input_pos_.data = static_cast<int32_t>(start_pos);
  return Error::Ok;
}

Result<int64_t> TokenGenerator::generate(
    std::vector<uint64_t> tokens,
    int64_t start_pos,
    int32_t seq_len,
    std::function<void(const std::string&)> token_callback,
    bool dump_logits,
    AttentionSinkRopeRunner* attention_sink_rope_runner,
    bool ignore_eos) {
  ET_CHECK_MSG(
      !tokens.empty(), "Token generation loop shouldn't take empty tokens");
  last_token_ = tokens.back();
  if (dump_logits) {
    token_all_logits_.clear();
  }
  if (!ignore_eos && eos_ids_->count(tokens.back()) > 0) {
    ET_LOG(Info, "Reached EOS after prefill; stopping generation");
    return 0;
  }
  int64_t pos = start_pos; // position in the sequence
  int shifted_pos = start_pos;
  bool enable_attention_sink = attention_sink_rope_runner != nullptr;

  // Token after prefill
  uint64_t cur_token = tokens.back();
  uint64_t prev_token;
  // Rearrange KV cache first
  if (true_swa_enabled_swa_) {
    kv_manager_->rearrange_cache_swa(metadata_.ar_len);
  } else {
    kv_manager_->rearrange_cache(metadata_.ar_len);
  }
  std::vector<int32_t> attention_map(metadata_.ar_len);
  std::iota(attention_map.begin(), attention_map.end(), -1);

  // Initialize attention sink rope runner if given and update position
  // accordingly
  if (enable_attention_sink) {
    ET_CHECK_MSG(
        attention_sink_rope_runner->set_outputs(method_name_, cache_inputs_) ==
            executorch::runtime::Error::Ok,
        "Failed to set output tensor for module %s",
        method_name_.c_str());
    shifted_pos = pos - attention_sink_rope_runner->get_position_shift();
  }

  // Initialize attention mask with current position
  kv_manager_->init_attention_mask(
      attention_mask_.data, attention_map, metadata_.ar_len, shifted_pos);
  // Initialize window attention mask with current position
  if (metadata_.cache_mode == CacheMode::HybridCache) {
    if (true_swa_enabled_swa_) {
      kv_manager_->init_attention_mask_swa(
          window_attention_mask_.data,
          attention_map,
          metadata_.ar_len,
          shifted_pos,
          window_context_len_swa_,
          metadata_.sliding_window);
    } else {
      kv_manager_->init_attention_mask(
          window_attention_mask_.data,
          attention_map,
          metadata_.ar_len,
          shifted_pos,
          metadata_.sliding_window);
    }
  }

  // Initialize the output of the module
  ET_CHECK_MSG(
      decoder_runner_->set_outputs(method_name_, output_tensors_) ==
          executorch::runtime::Error::Ok,
      "Failed to set output tensor for module %s",
      method_name_.c_str());

  using Clock = std::chrono::steady_clock;
  std::chrono::duration<double, std::milli> prepare_time{0};
  std::chrono::duration<double, std::milli> execute_time{0};
  std::chrono::duration<double, std::milli> sampling_time{0};
  std::chrono::duration<double, std::milli> cache_time{0};
  std::chrono::duration<double, std::milli> callback_time{0};
  // Generate our tokens
  while (pos < seq_len - 1 && !decoder_runner_->is_stop_requested()) {
    // The current position plus the future generated cache exceeds the cache
    // size, which means we need to remove eviction_batch_size key-value cache
    // entries to make room for new tokens.
    if (enable_attention_sink &&
        shifted_pos + metadata_.ar_len >
            metadata_.context_len - metadata_.ar_len) {
      attention_sink_rope_runner->evict_token(method_name_, cache_inputs_);
      shifted_pos =
          shifted_pos - attention_sink_rope_runner->get_eviction_batch_size();
      // Initialize attention mask with current position
      kv_manager_->init_attention_mask(
          attention_mask_.data, attention_map, metadata_.ar_len, shifted_pos);
      // Initialize window attention mask with current position
      if (metadata_.cache_mode == CacheMode::HybridCache) {
        if (true_swa_enabled_swa_) {
          kv_manager_->init_attention_mask_swa(
              window_attention_mask_.data,
              attention_map,
              metadata_.ar_len,
              shifted_pos,
              window_context_len_swa_,
              metadata_.sliding_window);
        } else {
          kv_manager_->init_attention_mask(
              window_attention_mask_.data,
              attention_map,
              metadata_.ar_len,
              shifted_pos,
              metadata_.sliding_window);
        }
      }
    }

    // Fill in the token and position data
    const auto prepare_start = Clock::now();
    ET_CHECK_OK_OR_RETURN_ERROR(prepare_io(cur_token, shifted_pos));
    const auto execute_start = Clock::now();
    prepare_time += execute_start - prepare_start;

    // Run inference
    auto logits_res = decoder_runner_->step(method_name_, inputs_);
    const auto execute_end = Clock::now();
    execute_time += execute_end - execute_start;
    if (dump_logits) {
      token_all_logits_.insert(
          token_all_logits_.end(),
          logits_.data,
          logits_.data +
              metadata_.ar_len * metadata_.vocab_size *
                  logits_.getElementSize());
    }
    ET_CHECK_OK_OR_RETURN_ERROR(logits_res.error());
    executorch::aten::Tensor& logits_tensor = logits_res.get();

    prev_token = cur_token;

    const auto sampling_start = Clock::now();
    stats_->on_sampling_begin();
    cur_token =
        decoder_runner_->logits_to_token(logits_tensor, metadata_.ar_len);
    cur_token = select_thinking_token(cur_token, seq_len - (pos + 1));
    last_token_ = cur_token;
    stats_->on_sampling_end();
    decoder_runner_->record_token(cur_token);
    const auto cache_start = Clock::now();
    sampling_time += cache_start - sampling_start;

    // Update KV Cache with the output results
    if (true_swa_enabled_swa_) {
      kv_manager_->update_cache_swa(
          metadata_.ar_len, shifted_pos, metadata_.ar_len, {});
    } else {
      kv_manager_->update_cache(
          metadata_.ar_len, shifted_pos, metadata_.ar_len, {});
    }
    // Update attention mask with current position
    kv_manager_->update_attention_mask(
        attention_mask_.data, metadata_.ar_len, shifted_pos, metadata_.ar_len);
    if (metadata_.cache_mode == CacheMode::HybridCache) {
      if (true_swa_enabled_swa_) {
        kv_manager_->update_attention_mask_swa(
            window_attention_mask_.data,
            attention_map,
            metadata_.ar_len,
            shifted_pos,
            metadata_.ar_len,
            window_context_len_swa_,
            metadata_.sliding_window);
      } else {
        kv_manager_->update_attention_mask(
            window_attention_mask_.data,
            metadata_.ar_len,
            shifted_pos,
            metadata_.ar_len,
            metadata_.sliding_window);
      }
    }
    shifted_pos++;
    pos++;
    const auto callback_start = Clock::now();
    cache_time += callback_start - cache_start;

    // print the token as string, decode it with the Tokenizer object
    ET_ASSIGN_OR_RETURN_TOKENIZER(
        decoded_token__, tokenizer_->decode(prev_token, cur_token));
    if (token_callback) {
      token_callback(decoded_token__);
    }
    callback_time += Clock::now() - callback_start;

    if (!ignore_eos && eos_ids_->count(cur_token) > 0) {
      ET_LOG(Info, "Reached EOS; stopping generation");
      break;
    }
  }
  ET_LOG(
      Info,
      "Decode timing: steps=%ld prepare=%.3f ms execute=%.3f ms sampling=%.3f ms cache=%.3f ms callback=%.3f ms",
      pos - start_pos,
      prepare_time.count(),
      execute_time.count(),
      sampling_time.count(),
      cache_time.count(),
      callback_time.count());

  // Check if generation was truncated due to seq_len limit (no EOS token)
  if (ignore_eos && pos >= seq_len - 1) {
    ET_LOG(Info, "Reached seq_len limit (%d) with ignore_eos enabled", seq_len);
  } else if (eos_ids_->count(cur_token) == 0 && pos >= seq_len - 1) {
    printf("\n");
    ET_LOG(
        Info,
        "Warning: Generation stopped at seq_len limit (%d) without reaching EOS token. Response may be incomplete.",
        seq_len);
    if (!enable_attention_sink) {
      if (seq_len >= metadata_.context_len) {
        ET_LOG(
            Info,
            "- seq_len (%d) already equals compiled max_context_len (%d). Consider recompiling with larger --max_context_len.",
            seq_len,
            metadata_.context_len);
      } else {
        ET_LOG(
            Info,
            "- seq_len (%d) is less than compiled max_context_len (%d). Consider increasing --seq_len (up to %d).",
            seq_len,
            metadata_.context_len,
            metadata_.context_len);
      }
    }
  }

  return pos - start_pos;
}

} // namespace example
