/*
 * Copyright (c) Qualcomm Innovation Center, Inc.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

// A llama 3.2 runner that includes preprocessing and post processing
// logic. The module takes in a string as input and emits a string as output.

#include <c10/util/safe_numerics.h>
#include <executorch/examples/models/llama/runner/runner.h>
#include <executorch/examples/models/llama/tokenizer/llama_tiktoken.h>
#include <executorch/examples/qualcomm/oss_scripts/llama/runner/client_mem.h>
#include <executorch/examples/qualcomm/oss_scripts/llama/runner/lhd_token_generator.h>
#include <executorch/examples/qualcomm/oss_scripts/llama/runner/mapped_attention.h>
#include <executorch/examples/qualcomm/oss_scripts/llama/runner/prompt_logging.h>
#include <executorch/examples/qualcomm/oss_scripts/llama/runner/rpc_mem.h>
#include <executorch/examples/qualcomm/oss_scripts/llama/runner/runner.h>
#include <executorch/examples/qualcomm/oss_scripts/llama/runner/chatml.h>
#include <executorch/examples/qualcomm/oss_scripts/llama/runner/utils.h>
#include <executorch/extension/llm/runner/text_llm_runner.h>
#include <executorch/extension/llm/runner/util.h>
#include <executorch/runtime/core/exec_aten/exec_aten.h>
#include <executorch/runtime/core/exec_aten/util/scalar_type_util.h>
#include <executorch/runtime/platform/log.h>
#include <pytorch/tokenizers/hf_tokenizer.h>
#include <pytorch/tokenizers/llama2c_tokenizer.h>
#include <algorithm>
#include <climits>
#include <fstream>
#include <string_view>

using executorch::extension::llm::get_rss_bytes;
using executorch::extension::llm::print_report;
using executorch::extension::llm::Stats;
using executorch::extension::llm::time_in_ms;
using executorch::runtime::Error;
using executorch::runtime::MethodMeta;
using executorch::runtime::Result;
namespace llm = ::executorch::extension::llm;

namespace example {
namespace {
void print_performance_report(
    const Stats& stats,
    const std::string& performance_output_path) {
  if (performance_output_path.empty()) {
    return;
  }
  // For now, we just print the total inference time for CI, can save more info
  // in future if needed.
  std::ofstream outfile(performance_output_path.c_str());
  if (outfile.is_open()) {
    double num_tok = 0;
    if (stats.num_generated_tokens == 0) {
      // For cases like evaluate perplexity where prompt_len == cache_len
      num_tok = ((stats.num_prompt_tokens)) /
          (double)(stats.prompt_eval_end_ms - stats.inference_start_ms) *
          stats.SCALING_FACTOR_UNITS_PER_SECOND;
    } else {
      num_tok = (stats.num_generated_tokens) /
          (double)(stats.inference_end_ms - stats.inference_start_ms) *
          stats.SCALING_FACTOR_UNITS_PER_SECOND;
    }

    outfile << num_tok;
    outfile.close();
  } else {
    ET_LOG(Error, "Error saving the inference speed file");
  }
}

void save_logits(
    const std::string& dump_logits_path,
    const std::vector<std::byte>& prefill_logits,
    const std::vector<std::byte>& decode_logits) {
  std::ofstream outFile(dump_logits_path.c_str(), std::ios::binary);
  if (outFile.is_open()) {
    outFile.write(
        reinterpret_cast<const char*>(prefill_logits.data()),
        prefill_logits.size());

    outFile.write(
        reinterpret_cast<const char*>(decode_logits.data()),
        decode_logits.size());
    outFile.close();
  } else {
    ET_CHECK_MSG(false, "Error saving the dump logits file");
  }
}

size_t aligned_input_nbytes(
    const Result<MethodMeta>& method_meta,
    size_t index) {
  ET_CHECK_MSG(method_meta.ok(), "Failed to get method metadata");
  auto tensor_meta = method_meta->input_tensor_meta(index);
  ET_CHECK_MSG(tensor_meta.ok(), "Failed to get input tensor metadata");
  return align_shared_buffer_allocation_size(tensor_meta->nbytes());
}

size_t aligned_output_nbytes(
    const Result<MethodMeta>& method_meta,
    size_t index) {
  ET_CHECK_MSG(method_meta.ok(), "Failed to get method metadata");
  auto tensor_meta = method_meta->output_tensor_meta(index);
  ET_CHECK_MSG(tensor_meta.ok(), "Failed to get output tensor metadata");
  return align_shared_buffer_allocation_size(tensor_meta->nbytes());
}

size_t prompt_processor_io_size_from_meta(
    const Result<MethodMeta>& method_meta,
    int32_t ar_len,
    bool is_bert,
    CacheMode cache_mode) {
  size_t total_bytes = 0;
  size_t idx = 0;
  total_bytes += align_shared_buffer_allocation_size(
      static_cast<size_t>(ar_len) * sizeof(int64_t));
  ++idx;
  total_bytes += aligned_input_nbytes(method_meta, idx++);
  if (cache_mode == CacheMode::HybridCache) {
    total_bytes += aligned_input_nbytes(method_meta, idx++);
  }
  if (!is_bert) {
    total_bytes += align_shared_buffer_allocation_size(
        static_cast<size_t>(ar_len) * sizeof(int32_t));
  }
  if (has_last_token_index_input(method_meta.get())) {
    total_bytes +=
        aligned_input_nbytes(method_meta, method_meta->num_inputs() - 1);
  }
  total_bytes += aligned_output_nbytes(method_meta, 0);
  return total_bytes;
}

size_t token_generator_io_size_from_meta(
    const Result<MethodMeta>& method_meta,
    int32_t ar_len,
    CacheMode cache_mode) {
  size_t total_bytes = 0;
  size_t idx = 0;
  total_bytes += align_shared_buffer_allocation_size(
      static_cast<size_t>(ar_len) * sizeof(int64_t));
  ++idx;
  total_bytes += aligned_input_nbytes(method_meta, idx++);
  if (cache_mode == CacheMode::HybridCache) {
    total_bytes += aligned_input_nbytes(method_meta, idx++);
  }
  total_bytes += align_shared_buffer_allocation_size(
      static_cast<size_t>(ar_len) * sizeof(int32_t));
  total_bytes += aligned_output_nbytes(method_meta, 0);
  return total_bytes;
}

} // namespace

Runner::Runner(
    std::unique_ptr<executorch::extension::Module> module,
    const std::string& decoder_model_version,
    const std::string& model_path,
    const std::string& tokenizer_path,
    const std::string& dump_logits_path,
    const std::string& performance_output_path,
    const float temperature,
    const int eval_mode,
    const bool shared_buffer,
    const int ngram,
    const int window,
    const int gcap,
    std::unique_ptr<tokenizers::Tokenizer> tokenizer,
    std::unique_ptr<executorch::extension::Module> attention_sink_rope_module,
    const float repetition_penalty,
    const size_t repeat_last_n)
    : module_(std::move(module)),
      attention_sink_rope_module_(std::move(attention_sink_rope_module)),
      ngram_(ngram),
      window_(window),
      gcap_(gcap),
      tokenizer_path_(tokenizer_path),
      performance_output_path_(performance_output_path),
      dump_logits_path_(dump_logits_path),
      temperature_(temperature),
      repetition_penalty_(repetition_penalty),
      repeat_last_n_(repeat_last_n),
      eval_mode_(static_cast<EvalMode>(eval_mode)),
      shared_buffer_(shared_buffer),
      tokenizer_(std::move(tokenizer)) {
  stats_.reset();

  if (decoder_model_version == "llama2") {
    decoder_model_version_ = DecoderModelVersion::kLlama2;
  } else if (decoder_model_version == "llama3") {
    decoder_model_version_ = DecoderModelVersion::kLlama3;
  } else if (decoder_model_version == "gemma") {
    decoder_model_version_ = DecoderModelVersion::kGemma;
  } else if (decoder_model_version == "gemma2") {
    decoder_model_version_ = DecoderModelVersion::kGemma2;
    cache_mode_ = CacheMode::HybridCache;
  } else if (decoder_model_version == "gemma3") {
    decoder_model_version_ = DecoderModelVersion::kGemma3;
    cache_mode_ = CacheMode::HybridCache;
  } else if (decoder_model_version == "gemma4") {
    decoder_model_version_ = DecoderModelVersion::kGemma4;
    cache_mode_ = CacheMode::HybridCache;
  } else if (decoder_model_version == "granite") {
    decoder_model_version_ = DecoderModelVersion::kGranite;
  } else if (decoder_model_version == "phi_4_mini") {
    decoder_model_version_ = DecoderModelVersion::kPhi4;
  } else if (decoder_model_version == "qwen2_5") {
    decoder_model_version_ = DecoderModelVersion::kQwen2_5;
  } else if (decoder_model_version == "qwen3") {
    decoder_model_version_ = DecoderModelVersion::kQwen3;
  } else if (decoder_model_version == "smollm2_135m") {
    decoder_model_version_ = DecoderModelVersion::kSmollm2_135m;
  } else if (decoder_model_version == "smollm3") {
    decoder_model_version_ = DecoderModelVersion::kSmollm3;
  } else if (decoder_model_version == "codegen") {
    decoder_model_version_ = DecoderModelVersion::kCodegen;
  } else if (decoder_model_version == "glm") {
    decoder_model_version_ = DecoderModelVersion::kGlm;
  } else {
    ET_CHECK_MSG(false, "Unsupported Decoder Model");
  }

  ET_LOG(Info, "creating module: model_path=%s", model_path.c_str());
  ET_LOG(Info, "creating runner: tokenizer_path=%s", tokenizer_path_.c_str());
  ET_LOG(Info, "eval mode=%d", eval_mode_);
}

bool Runner::is_loaded() const {
  return module_->is_loaded() && tokenizer_ && decoder_runner_ &&
      prompt_processor_ && token_generator_ && kv_manager_ && buffer_manager_;
}

Error Runner::load() {
  if (is_loaded()) {
    return Error::Ok;
  }

#if ET_QNN_RUNNER_DEV_MEM_LOG
  const dev_mem::RssSample load_before = dev_mem::sample_rss();
  dev_mem::log_proc_status_mem("load stage: entry");
#endif

  std::string token_generator_method_name, prompt_processor_method_name;
  std::vector<std::string> method_names;
  switch (eval_mode_) {
    case EvalMode::kKVCached:
      prompt_processor_method_name = "kv_forward";
      token_generator_method_name = "kv_forward";
      method_names.emplace_back(token_generator_method_name);
      break;
    case EvalMode::kHybrid:
    case EvalMode::kLookaheadDecoding:
      prompt_processor_method_name = "prefill_forward";
      token_generator_method_name = "kv_forward";
      method_names.emplace_back(prompt_processor_method_name);
      method_names.emplace_back(token_generator_method_name);
      break;
    case EvalMode::kUnsupported:
      ET_CHECK_MSG(false, "Unsupported llama evaluation mode");
      break;
  }
#if ET_QNN_RUNNER_DEV_MEM_LOG
  const dev_mem::RssSample tokenizer_stage_before = dev_mem::sample_rss();
  dev_mem::log_proc_status_mem("load stage: tokenizer/eos setup (before)");
#endif
  auto eos_ids = std::make_unique<std::unordered_set<uint64_t>>();
  const bool uses_chatml =
      decoder_model_version_ == DecoderModelVersion::kQwen2_5 ||
      decoder_model_version_ == DecoderModelVersion::kQwen3 ||
      decoder_model_version_ == DecoderModelVersion::kSmollm2_135m ||
      decoder_model_version_ == DecoderModelVersion::kSmollm3;
  if (tokenizer_ != nullptr && !uses_chatml) {
    eos_ids->insert(tokenizer_->encode("<|eot_id|>", 0, 0).get()[0]);
    eos_ids->insert(tokenizer_->encode("<|eot|>", 0, 0).get()[0]);
    eos_ids->insert(tokenizer_->encode("<|end_of_text|>", 0, 0).get()[0]);
  } else if (tokenizer_ == nullptr) {
    tokenizer_ = llm::load_tokenizer(tokenizer_path_);
    if (tokenizer_ == nullptr) {
      ET_LOG(
          Error, "Failed to load tokenizer with %s", tokenizer_path_.c_str());
      return Error::Internal;
    }
    if (!uses_chatml) {
      eos_ids->insert(tokenizer_->eos_tok());
    }
  }
  bos_token_ = tokenizer_->bos_tok();
  eos_token_ = tokenizer_->eos_tok();
  if (decoder_model_version_ == DecoderModelVersion::kLlama3) {
    auto bos = tokenizer_->piece_to_id("<|begin_of_text|>");
    ET_CHECK_TK_OK_OR_RETURN_ERROR(bos.error(), "Missing Llama3 BOS token");
    bos_token_ = bos.get();
    auto eos = tokenizer_->piece_to_id("<|eot_id|>");
    ET_CHECK_TK_OK_OR_RETURN_ERROR(eos.error(), "Missing Llama3 EOS token");
    eos_token_ = eos.get();
    eos_ids->insert(tokenizer_->encode("<|eot_id|>", 0, 0).get()[0]);
  } else if (decoder_model_version_ == DecoderModelVersion::kPhi4) {
    eos_ids->insert(tokenizer_->encode("<|end|>", 0, 0).get()[0]);
  } else if (uses_chatml) {
    // ChatML prompts have no separate BOS; the role delimiters are in the text.
    bos_token_.reset();
    // A standalone tokenizer.json may leave eos_tok() at 0 (ordinary "!").
    for (const char* marker : {"<|im_end|>", "<|endoftext|>"}) {
      auto ids = tokenizer_->encode(marker, 0, 0);
      ET_CHECK_OR_RETURN_ERROR(
          ids.ok() && ids.get().size() == 1,
          InvalidArgument,
          "ChatML tokenizer must encode %s as one token",
          marker);
      eos_ids->insert(ids.get()[0]);
      if (std::string_view(marker) == "<|im_end|>") {
        eos_token_ = ids.get()[0];
      }
    }
  } else if (
      decoder_model_version_ == DecoderModelVersion::kGemma ||
      decoder_model_version_ == DecoderModelVersion::kGemma2 ||
      decoder_model_version_ == DecoderModelVersion::kGemma3) {
    eos_ids->insert(tokenizer_->encode("<end_of_turn>", 0, 0).get()[0]);
  } else if (decoder_model_version_ == DecoderModelVersion::kGemma4) {
    eos_ids->insert(tokenizer_->encode("<turn|>", 0, 0).get()[0]);
  } else if (decoder_model_version_ == DecoderModelVersion::kCodegen) {
    eos_ids->insert(tokenizer_->encode("<|endoftext|>", 0, 0).get()[0]);
  } else if (decoder_model_version_ == DecoderModelVersion::kGlm) {
    eos_ids->insert(tokenizer_->encode("<|user|>", 0, 0).get()[0]);
  }

#if ET_QNN_RUNNER_DEV_MEM_LOG
  const dev_mem::RssSample tokenizer_stage_after = dev_mem::sample_rss();
  dev_mem::log_rss_delta(
      "load stage: tokenizer/eos setup",
      tokenizer_stage_before,
      tokenizer_stage_after);
  dev_mem::log_proc_status_mem("load stage: tokenizer/eos setup (after)");
  const dev_mem::RssSample method_meta_stage_before = dev_mem::sample_rss();
  dev_mem::log_proc_status_mem("load stage: method_meta fetch (before)");
#endif

  Result<MethodMeta> method_meta =
      module_->method_meta(token_generator_method_name);

#if ET_QNN_RUNNER_DEV_MEM_LOG
  const dev_mem::RssSample method_meta_stage_after = dev_mem::sample_rss();
  dev_mem::log_rss_delta(
      "load stage: method_meta fetch",
      method_meta_stage_before,
      method_meta_stage_after);
  dev_mem::log_proc_status_mem("load stage: method_meta fetch (after)");
#endif

  // For some tokenizer.json, runtime vocab_size might be different, use output
  // shape to get vocab size.
  int32_t vocab_size = method_meta->output_tensor_meta(0)->sizes()[2];
#if ET_QNN_RUNNER_DEV_MEM_LOG
  const dev_mem::RssSample decoder_ctor_stage_before = dev_mem::sample_rss();
  dev_mem::log_proc_status_mem("load stage: decoder runner ctor (before)");
#endif
  decoder_runner_ = std::make_unique<DecoderRunner>(
      module_.get(),
      vocab_size,
      temperature_,
      repetition_penalty_,
      repeat_last_n_);
  decoder_runner_->set_stop_flag(&stop_requested_);

#if ET_QNN_RUNNER_DEV_MEM_LOG
  const dev_mem::RssSample decoder_ctor_stage_after = dev_mem::sample_rss();
  dev_mem::log_rss_delta(
      "load stage: decoder runner ctor",
      decoder_ctor_stage_before,
      decoder_ctor_stage_after);
  dev_mem::log_proc_status_mem("load stage: decoder runner ctor (after)");
  const dev_mem::RssSample load_methods_before = dev_mem::sample_rss();
  dev_mem::log_proc_status_mem("load stage: module load_method (before)");
#endif

  ET_CHECK_OK_OR_RETURN_ERROR(decoder_runner_->load(method_names));
  if (prompt_processor_method_name == "prefill_forward") {
    ET_CHECK_OK_OR_RETURN_ERROR(decoder_runner_->load_prefill_cache_method(
        prompt_processor_method_name));
  }

#if ET_QNN_RUNNER_DEV_MEM_LOG
  const dev_mem::RssSample load_methods_after = dev_mem::sample_rss();
  dev_mem::log_rss_delta(
      "load stage: module load_method",
      load_methods_before,
      load_methods_after);
  dev_mem::log_proc_status_mem("load stage: module load_method (after)");
  const dev_mem::RssSample metadata_stage_before = dev_mem::sample_rss();
  dev_mem::log_proc_status_mem("load stage: metadata extraction (before)");
#endif

  ET_LOG(Info, "Reading metadata from model");
  // retrieve any method meta, can be either prefill or kv
  ET_ASSIGN_OR_RETURN(num_layers_evalue__, module_->get("get_n_layers"));
  int64_t num_layers = num_layers_evalue__.toScalar().to<int64_t>();

  ET_CHECK_MSG(num_layers != -1, "Could not retrieve num layers");
  // k_cache: [1, n_heads, head_dim, seq_len]
  auto k_cache_shape = method_meta->output_tensor_meta(1)->sizes();
  int64_t num_heads = k_cache_shape[1];
  bool use_int64_token = method_meta->input_tensor_meta(0)->scalar_type() ==
      executorch::aten::ScalarType::Long;

  // Use attention mask length to retrieve AR length and context length
  // Cache len equals to context_len - ar_len
  int32_t prompt_processor_ar_len = 0;
  int32_t token_generator_ar_len = 0;
  int32_t max_cache_len = 0;
  int32_t max_ar_len = 0;
  // atten mask: [1, 1, AR-N, CL]
  auto atten_mask_meta_token = method_meta->input_tensor_meta(1);
  token_generator_ar_len = atten_mask_meta_token->sizes()[2];
  context_len_ = atten_mask_meta_token->sizes()[3];
  const bool mapped_attention =
      module_->method_names()->count("get_attention_valid") != 0;
  if (mapped_attention) {
    shared_buffer_ = true;
    ET_ASSIGN_OR_RETURN(
        capacity__, module_->get("get_attention_cache_capacity"));
    context_len_ = capacity__.toInt();
    token_generator_ar_len = method_meta->input_tensor_meta(0)->sizes()[1];
  }
  if (eval_mode_ == EvalMode::kKVCached) {
    prompt_processor_ar_len = token_generator_ar_len;
  } else if (
      eval_mode_ == EvalMode::kHybrid ||
      eval_mode_ == EvalMode::kLookaheadDecoding) {
    auto atten_mask_meta_prompt =
        module_->method_meta(prompt_processor_method_name)
            ->input_tensor_meta(1);
    prompt_processor_ar_len = atten_mask_meta_prompt->sizes()[2];
    if (mapped_attention) {
      prompt_processor_ar_len =
          module_->method_meta(prompt_processor_method_name)
              ->input_tensor_meta(0)
              ->sizes()[1];
    }
  }
  if (prompt_processor_ar_len == context_len_)
    max_cache_len = context_len_;
  else
    max_cache_len = context_len_ -
        std::min(token_generator_ar_len, prompt_processor_ar_len);
  max_ar_len = std::max(token_generator_ar_len, prompt_processor_ar_len);
  if (mapped_attention) {
    max_cache_len = context_len_;
  }
  prompt_ar_len_ = prompt_processor_ar_len;

  // Load the sliding window size if the model supports it.
  // This is used to configure the attention mask for models with window
  // attention
  int32_t sliding_window = context_len_;
  if (module_->method_names()->count("get_sliding_window") > 0) {
    ET_ASSIGN_OR_RETURN(
        sliding_window_evalue__, module_->get("get_sliding_window"));
    sliding_window = sliding_window_evalue__.toInt();
  }
  // Gemma4 uses YOCO: only self-decoder layers have KV I/O; use
  // get_n_self_layers when available so KVManager allocates the correct number
  // of caches.
  int64_t num_kv_layers = num_layers;
  if (module_->method_names()->count("get_n_self_layers") > 0) {
    ET_ASSIGN_OR_RETURN(num_layers_evalue__, module_->get("get_n_self_layers"));
    num_kv_layers = num_layers_evalue__.toScalar().to<int64_t>();
  }
  bool enable_true_swa = false;
  std::vector<int32_t> layer_cache_len;
  std::vector<bool> layer_is_swa;
  int32_t window_context_len = context_len_;
  int32_t prompt_window_context_len = context_len_;
  if (cache_mode_ == CacheMode::HybridCache) {
    const auto window_mask_sizes = method_meta->input_tensor_meta(2)->sizes();
    window_context_len = window_mask_sizes[window_mask_sizes.size() - 1];
    if (window_context_len != context_len_) {
      enable_true_swa = true;
    }

    const size_t base_inputs =
        3 + (cache_mode_ == CacheMode::HybridCache ? 1 : 0);
    const size_t k_cache_start = base_inputs;
    const int32_t full_cache_len = context_len_ - token_generator_ar_len;
    layer_cache_len.resize(num_kv_layers);
    layer_is_swa.assign(num_kv_layers, false);
    for (int64_t layer = 0; layer < num_kv_layers; ++layer) {
      const int32_t cache_len =
          method_meta
              ->input_tensor_meta(k_cache_start + static_cast<size_t>(layer))
              ->sizes()[3];
      const bool descriptor =
          method_meta->input_tensor_meta(k_cache_start + layer)
              ->scalar_type() == executorch::aten::ScalarType::Int;
      layer_cache_len[layer] = descriptor ? context_len_ : cache_len;
      if (!descriptor && (mapped_attention || cache_len != full_cache_len)) {
        layer_is_swa[layer] = true;
        enable_true_swa = true;
      }
    }

    if (eval_mode_ == EvalMode::kHybrid ||
        eval_mode_ == EvalMode::kLookaheadDecoding) {
      auto prompt_method_meta =
          module_->method_meta(prompt_processor_method_name);
      if (!prompt_method_meta.ok()) {
        ET_LOG(
            Error,
            "Failed to fetch prompt method metadata for %s",
            prompt_processor_method_name.c_str());
        return Error::Internal;
      }
      const auto prompt_window_mask_sizes =
          prompt_method_meta->input_tensor_meta(2)->sizes();
      prompt_window_context_len =
          prompt_window_mask_sizes[prompt_window_mask_sizes.size() - 1];
      if (prompt_window_context_len != context_len_) {
        enable_true_swa = true;
      }

      const int32_t prefill_full_cache_len =
          context_len_ - prompt_processor_ar_len;
      for (int64_t layer = 0; layer < num_kv_layers; ++layer) {
        const int32_t prefill_cache_len =
            prompt_method_meta
                ->input_tensor_meta(k_cache_start + static_cast<size_t>(layer))
                ->sizes()[3];
        const bool descriptor =
            prompt_method_meta->input_tensor_meta(k_cache_start + layer)
                ->scalar_type() == executorch::aten::ScalarType::Int;
        if (!descriptor &&
            (mapped_attention || prefill_cache_len != prefill_full_cache_len)) {
          layer_is_swa[layer] = true;
          enable_true_swa = true;
        }
      }
    }
  }
  if (enable_true_swa) {
    int64_t swa_layers = 0;
    int32_t min_cache_len = INT32_MAX;
    int32_t max_cache_len_seen = 0;
    for (int64_t layer = 0; layer < num_kv_layers; ++layer) {
      if (!layer_is_swa.empty() && layer_is_swa[layer]) {
        swa_layers++;
      }
      if (!layer_cache_len.empty()) {
        min_cache_len = std::min(min_cache_len, layer_cache_len[layer]);
        max_cache_len_seen =
            std::max(max_cache_len_seen, layer_cache_len[layer]);
      }
    }
    ET_LOG(
        Info,
        "True SWA enabled: decode_window_context_len=%d, prompt_window_context_len=%d, full_context_len=%d, swa_layers=%lld/%lld, cache_len_range=[%d,%d]",
        window_context_len,
        prompt_window_context_len,
        context_len_,
        static_cast<long long>(swa_layers),
        static_cast<long long>(num_kv_layers),
        (min_cache_len == INT32_MAX ? 0 : min_cache_len),
        max_cache_len_seen);
  }

  if (enable_true_swa &&
      (eval_mode_ == EvalMode::kHybrid ||
       eval_mode_ == EvalMode::kLookaheadDecoding)) {
    auto prompt_method_meta =
        module_->method_meta(prompt_processor_method_name);
    if (!prompt_method_meta.ok()) {
      ET_LOG(
          Error,
          "Failed to fetch prompt method metadata for %s",
          prompt_processor_method_name.c_str());
      return Error::Internal;
    }
    const size_t base_inputs =
        3 + (cache_mode_ == CacheMode::HybridCache ? 1 : 0);
    const size_t k_cache_start = base_inputs;
    for (int64_t layer = 0; layer < num_kv_layers; ++layer) {
      if (!layer_is_swa.empty() && layer_is_swa[layer]) {
        const int32_t prefill_cache_len =
            prompt_method_meta
                ->input_tensor_meta(k_cache_start + static_cast<size_t>(layer))
                ->sizes()[3];
        if (prefill_cache_len != layer_cache_len[layer]) {
          ET_LOG(
              Error,
              "Unsupported true SWA export: prefill_forward and kv_forward use different cache layouts "
              "(layer=%lld prefill_cache_len=%d decode_cache_len=%d). "
              "The legacy prefill/decode compaction test path has been removed; please refresh/export the model with a consistent true-SWA cache layout.",
              static_cast<long long>(layer),
              prefill_cache_len,
              layer_cache_len[layer]);
          return Error::NotSupported;
        }
      }
    }
  }
#if ET_QNN_RUNNER_DEV_MEM_LOG
  const dev_mem::RssSample metadata_stage_after = dev_mem::sample_rss();
  dev_mem::log_rss_delta(
      "load stage: metadata extraction",
      metadata_stage_before,
      metadata_stage_after);
  dev_mem::log_proc_status_mem("load stage: metadata extraction (after)");
  const dev_mem::RssSample load_io_before = dev_mem::sample_rss();
  dev_mem::log_proc_status_mem("load stage: io/cache allocation (before)");
#endif
  const auto attention_caps = mapped_attention && !attention_sink_rope_module_ &&
          (eval_mode_ == EvalMode::kKVCached || eval_mode_ == EvalMode::kHybrid)
      ? registered_attention_capabilities(context_len_)
      : MappedAttentionCapabilities{};
  bool compact_kv8 = attention_caps.legacy_qwen3_packed_kv8 &&
      decoder_model_version_ == DecoderModelVersion::kQwen3 && !enable_true_swa &&
      num_heads == 8 && num_kv_layers == 28 && token_generator_ar_len == 1 &&
      (eval_mode_ == EvalMode::kKVCached || prompt_processor_ar_len == 128);
  std::vector<KVManager::Metadata::CacheSpec> cache_specs;
  if (mapped_attention) {
    cache_specs.resize(num_kv_layers);
    for (const auto& name :
         {token_generator_method_name, prompt_processor_method_name}) {
      ET_ASSIGN_OR_RETURN(cache_meta__, module_->method_meta(name));
      const size_t first = kv_cache_input_start(cache_meta__, num_kv_layers);
      for (int64_t layer = 0; layer < num_kv_layers; ++layer) {
        ET_ASSIGN_OR_RETURN(
            ki__, cache_meta__.input_tensor_meta(first + layer));
        ET_ASSIGN_OR_RETURN(
            vi__,
            cache_meta__.input_tensor_meta(first + num_kv_layers + layer));
        ET_ASSIGN_OR_RETURN(ko__, cache_meta__.output_tensor_meta(1 + layer));
        ET_ASSIGN_OR_RETURN(
            vo__, cache_meta__.output_tensor_meta(1 + num_kv_layers + layer));
        auto& spec = cache_specs[layer];
        spec.k_input_bytes = std::max(spec.k_input_bytes, ki__.nbytes());
        spec.v_input_bytes = std::max(spec.v_input_bytes, vi__.nbytes());
        spec.k_output_bytes = std::max(spec.k_output_bytes, ko__.nbytes());
        spec.v_output_bytes = std::max(spec.v_output_bytes, vo__.nbytes());
        spec.update_mode = KVManager::infer_cache_update_mode(
            ki__,
            vi__,
            ko__,
            vo__,
            !layer_is_swa.empty() && layer_is_swa[layer]);
        if (spec.update_mode == KVManager::Metadata::kMappedAppend) {
          spec.mapped_capacity = context_len_;
        }
        if (attention_caps.per_layer_packed_kv8) {
          const bool supported =
              spec.update_mode == KVManager::Metadata::kMappedAppend &&
              KVManager::supports_packed_kv8(ko__, vo__);
          spec.per_layer_packed_kv8 = name == token_generator_method_name
              ? supported
              : spec.per_layer_packed_kv8 && supported;
        }
        if (compact_kv8) {
          const auto k = ko__.sizes();
          const auto v = vo__.sizes();
          const int32_t ar_len = name == token_generator_method_name
              ? token_generator_ar_len
              : prompt_processor_ar_len;
          compact_kv8 = spec.update_mode == KVManager::Metadata::kMappedAppend &&
              ko__.scalar_type() == executorch::aten::ScalarType::Byte &&
              k[0] == 1 && k[1] == num_heads && k[2] == 128 && k[3] == ar_len &&
              v[0] == 1 && v[1] == num_heads && v[2] == ar_len && v[3] == 128;
        }
        ET_ASSIGN_OR_RETURN(
            kzero__,
            module_->get(
                "get_kv_input_" + std::to_string(layer) + "_zero_point"));
        ET_ASSIGN_OR_RETURN(
            vzero__,
            module_->get(
                "get_kv_input_" + std::to_string(num_kv_layers + layer) +
                "_zero_point"));
        spec.k_zero_point = kzero__.toInt();
        spec.v_zero_point = vzero__.toInt();
      }
    }
  }
  kv_manager_ = std::make_unique<KVManager>(
      KVManager::Metadata{
          context_len_,
          max_ar_len,
          max_cache_len,
          num_heads,
          num_kv_layers,
          std::move(cache_specs),
          compact_kv8,
          attention_caps.delayed_mapping,
          attention_caps.eager_d256_kv8},
      std::make_unique<MethodMeta>(
          std::move(module_->method_meta(token_generator_method_name).get())));
  if (enable_true_swa) {
    kv_manager_->configure_cache_size_swa(layer_cache_len, layer_is_swa);
  }

  if (attention_sink_rope_module_ != nullptr) {
    attention_sink_rope_runner_ = std::make_unique<AttentionSinkRopeRunner>(
        attention_sink_rope_module_.get());
    ET_CHECK_OK_OR_RETURN_ERROR(
        attention_sink_rope_runner_->load(method_names));
  }

  prompt_processor_ = std::make_unique<PromptProcessor>(
      decoder_runner_.get(),
      kv_manager_.get(),
      prompt_processor_method_name,
      PromptProcessor::Metadata{
          context_len_,
          num_heads,
          num_kv_layers,
          prompt_processor_ar_len,
          vocab_size,
          use_int64_token,
          sliding_window,
          cache_mode_,
          mapped_attention},
      std::make_unique<MethodMeta>(
          std::move(module_->method_meta(prompt_processor_method_name).get())));
  if (eval_mode_ == EvalMode::kLookaheadDecoding) {
    token_generator_ = std::make_unique<LhdTokenGenerator>(
        tokenizer_.get(),
        decoder_runner_.get(),
        kv_manager_.get(),
        token_generator_method_name,
        std::move(eos_ids),
        LhdTokenGenerator::Metadata{
            context_len_,
            num_heads,
            num_kv_layers,
            token_generator_ar_len,
            vocab_size,
            use_int64_token,
            ngram_,
            window_,
            gcap_,
            sliding_window,
            cache_mode_},
        &stats_,
        std::make_unique<MethodMeta>(std::move(
            module_->method_meta(token_generator_method_name).get())));
  } else {
    token_generator_ = std::make_unique<TokenGenerator>(
        tokenizer_.get(),
        decoder_runner_.get(),
        kv_manager_.get(),
        token_generator_method_name,
        std::move(eos_ids),
        TokenGenerator::Metadata{
            context_len_,
            num_heads,
            num_kv_layers,
            token_generator_ar_len,
            vocab_size,
            use_int64_token,
            sliding_window,
            cache_mode_},
        &stats_,
        std::make_unique<MethodMeta>(std::move(
            module_->method_meta(token_generator_method_name).get())));
  }

  auto prompt_processor_method_meta =
      module_->method_meta(prompt_processor_method_name);
  auto token_generator_method_meta =
      module_->method_meta(token_generator_method_name);

  buffer_manager_ = std::make_unique<ClientMem>();
  if (shared_buffer_) {
    buffer_manager_ = std::make_unique<RpcMem>(
        kv_manager_->total_cache_size_in_bytes(),
        prompt_processor_io_size_from_meta(
            prompt_processor_method_meta,
            prompt_processor_ar_len,
            prompt_processor_ar_len == context_len_,
            cache_mode_),
        token_generator_io_size_from_meta(
            token_generator_method_meta, token_generator_ar_len, cache_mode_));
  }
  ET_LOG(Info, "creating io_memory");
  // prepare io
  const Error cache_status = enable_true_swa
      ? kv_manager_->init_cache_swa(
            buffer_manager_.get(),
            prompt_processor_ar_len,
            layer_cache_len,
            layer_is_swa)
      : kv_manager_->init_cache(buffer_manager_.get(), prompt_processor_ar_len);
  if (cache_status != Error::Ok) {
    kv_manager_.reset();
    buffer_manager_.reset();
    return cache_status;
  }
  prompt_processor_->init_io(
      buffer_manager_.get(),
      module_->method_meta(prompt_processor_method_name));
  token_generator_->init_io(
      buffer_manager_.get(), module_->method_meta(token_generator_method_name));
#if ET_QNN_RUNNER_DEV_MEM_LOG
  const dev_mem::RssSample load_io_after = dev_mem::sample_rss();
  dev_mem::log_rss_delta(
      "load stage: io/cache allocation", load_io_before, load_io_after);
  dev_mem::log_proc_status_mem("load stage: io/cache allocation (after)");

  const size_t prompt_io_bytes =
      prompt_processor_->total_prompt_processor_io_size_in_bytes();
  const size_t token_io_bytes =
      token_generator_->total_token_generator_io_size_in_bytes();
  const size_t total_static_buffers = kv_manager_->total_cache_size_in_bytes() +
      prompt_io_bytes + token_io_bytes;
  const dev_mem::RssSample load_after = dev_mem::sample_rss();
  ET_LOG(
      Info,
      "[DEV_MEM] load current RSS: before=%.2f MiB after=%.2f MiB delta=%.2f MiB",
      dev_mem::bytes_to_mib(load_before.current_bytes),
      dev_mem::bytes_to_mib(load_after.current_bytes),
      dev_mem::bytes_to_mib(dev_mem::saturating_sub(
          load_after.current_bytes, load_before.current_bytes)));
  ET_LOG(
      Info,
      "[DEV_MEM] load peak RSS: before=%.2f MiB after=%.2f MiB delta=%.2f MiB",
      dev_mem::bytes_to_mib(load_before.peak_bytes),
      dev_mem::bytes_to_mib(load_after.peak_bytes),
      dev_mem::bytes_to_mib(dev_mem::saturating_sub(
          load_after.peak_bytes, load_before.peak_bytes)));
  ET_LOG(
      Info,
      "[DEV_MEM] static buffers: kv_cache=%.2f MiB prompt_io=%.2f MiB token_io=%.2f MiB total=%.2f MiB",
      dev_mem::bytes_to_mib(kv_manager_->total_cache_size_in_bytes()),
      dev_mem::bytes_to_mib(prompt_io_bytes),
      dev_mem::bytes_to_mib(token_io_bytes),
      dev_mem::bytes_to_mib(total_static_buffers));
#endif
  return Error::Ok;
}

Error Runner::generate(
    const std::string& prompt,
    const llm::GenerationConfig& config,
    std::function<void(const std::string&)> token_callback,
    std::function<void(const Stats&)> stats_callback) {
  return generate_from_prompt_or_file(
      prompt, false, config, token_callback, stats_callback, false);
}

Error Runner::generate_from_prompt_or_file(
    const std::string& prompt,
    bool tokenized_prompt,
    const llm::GenerationConfig& config,
    std::function<void(const std::string&)> token_callback,
    std::function<void(const Stats&)> stats_callback,
    bool log_input) {
  stop_requested_.store(false, std::memory_order_relaxed);
  ET_CHECK_OR_RETURN_ERROR(
      context_valid_,
      InvalidState,
      "QNN context is incomplete; call resetContext()/reset() before generating again");
  ET_CHECK_OR_RETURN_ERROR(
      !prompt.empty(), InvalidArgument, "prompt cannot be empty");
  ET_CHECK_OR_RETURN_ERROR(
      config.max_new_tokens >= -1 && config.num_bos >= 0 &&
          config.num_bos <= 127 && config.num_eos >= 0 && config.num_eos <= 127,
      InvalidArgument,
      "Invalid generation configuration");
  const bool thinking_controls =
      config.repair_think_eos || config.enable_think_budget;
  ET_CHECK_OR_RETURN_ERROR(
      config.think_budget > 0 && !(thinking_controls && config.ignore_eos),
      InvalidArgument,
      "think_budget must be positive; thinking controls cannot be combined with ignore_eos");
  ET_CHECK_OR_RETURN_ERROR(
      !thinking_controls || eval_mode_ != EvalMode::kLookaheadDecoding,
      NotSupported,
      "Thinking controls support KV/hybrid decoding, not lookahead");
  if (!is_loaded()) {
    stats_.model_load_start_ms = time_in_ms();
    ET_CHECK_OK_OR_RETURN_ERROR(load());
    stats_.model_load_end_ms = time_in_ms();
  }
  const auto load_start = stats_.model_load_start_ms;
  const auto load_end = stats_.model_load_end_ms;
  stats_.reset();
  stats_.num_decode_tokens = 0;
  stats_.model_load_start_ms = load_start;
  stats_.model_load_end_ms = load_end;
  stats_.inference_start_ms = time_in_ms();
  ET_CHECK_OK_OR_RETURN_ERROR(
      decoder_runner_->set_temperature(config.temperature));
  ET_LOG(
      Info,
      "[QNN_GENERATION] temperature=%g, repetition_penalty=%g, repeat_last_n=%zu, ignore_eos=%d",
      static_cast<double>(config.temperature),
      static_cast<double>(repetition_penalty_),
      repeat_last_n_,
      static_cast<int>(config.ignore_eos));
  ET_LOG(
      Info,
      "[QNN_GENERATION] repair_think_eos=%d, enable_think_budget=%d, think_budget=%d",
      static_cast<int>(config.repair_think_eos),
      static_cast<int>(config.enable_think_budget),
      config.think_budget);
  if (config.max_new_tokens == 0) {
    ET_LOG(
        Info,
        "[QNN_GENERATION] max_new_tokens=0; skipping input and generation");
    stats_.inference_end_ms = time_in_ms();
    if (stats_callback) {
      stats_callback(stats_);
    }
    return Error::Ok;
  }

  int32_t seq_len = config.seq_len;
  if (attention_sink_rope_runner_ == nullptr && seq_len > context_len_) {
    ET_LOG(
        Info,
        "Warning: Requested seq_len (%d) exceeds compiled max_context_len (%d) without attention sink. Clamping to %d.",
        seq_len,
        context_len_,
        context_len_);
    seq_len = context_len_;
  } else if (seq_len <= 0) {
    if (seq_len != -1) {
      ET_LOG(
          Info,
          "Warning: Invalid seq_len (%d). Using compiled max_context_len (%d).",
          seq_len,
          context_len_);
    }
    seq_len = context_len_;
  }
  int32_t n_bos = (cur_pos_ == 0) ? config.num_bos : 0;

  ET_LOG(
      Info,
      "[QNN_INPUT] source=%s, cached_tokens=%lld, pending_token=%lld, num_bos=%d, num_eos=%d",
      tokenized_prompt ? "token_file" : "text",
      static_cast<long long>(cur_pos_),
      pending_token_ ? static_cast<long long>(*pending_token_) : -1LL,
      tokenized_prompt ? 0 : n_bos,
      tokenized_prompt ? 0 : config.num_eos);
  if (log_input) {
    log_prompt(prompt);
  }

  // encode the (string) prompt into tokens sequence
  std::vector<uint64_t> prompt_tokens;
  if (tokenized_prompt) {
    std::ifstream inFile(prompt, std::ios::binary);
    if (inFile.is_open()) {
      // Get file size
      inFile.seekg(0, std::ios::end);
      size_t fileSize = inFile.tellg();
      inFile.seekg(0, std::ios::beg);

      // Resize vector and read raw data
      prompt_tokens.resize(fileSize / sizeof(uint64_t));

      inFile.read(reinterpret_cast<char*>(prompt_tokens.data()), fileSize);
      inFile.close();
    } else {
      ET_CHECK_MSG(
          false,
          "Unable to read tokenized prompt from file: %s",
          prompt.c_str());
    }
  } else {
    // HFTokenizer treats bos/eos as a postprocessor switch, not token counts.
    // Encode without automatic special tokens and insert the requested IDs.
    tokenizers::Result<std::vector<uint64_t>> encode_res =
        tokenizer_->encode(prompt, 0, 0);
    ET_CHECK_TK_OK_OR_RETURN_ERROR(encode_res.error(), "Failed to encode prompt");
    prompt_tokens = encode_res.get();
    ET_CHECK_OR_RETURN_ERROR(
        n_bos == 0 || bos_token_.has_value(),
        InvalidArgument,
        "This ChatML model has no BOS token; use numBos=0 and its chat template");
    if (n_bos > 0) {
      prompt_tokens.insert(prompt_tokens.begin(), n_bos, *bos_token_);
    }
    prompt_tokens.insert(prompt_tokens.end(), config.num_eos, eos_token_);
  }
  int num_prompt_tokens = prompt_tokens.size();
  ET_CHECK_OK_OR_RETURN_ERROR(token_generator_->configure_thinking(
      config.repair_think_eos,
      config.enable_think_budget,
      config.think_budget,
      prompt_tokens));
  ET_CHECK_OR_RETURN_ERROR(
      num_prompt_tokens >= 1,
      InvalidArgument,
      "Expected at least 1 prompt token");
  // The last sampled token has not run through the model yet. Commit it with
  // the next prompt, including EOS, without re-encoding or emitting it twice.
  if (pending_token_) {
    prompt_tokens.insert(prompt_tokens.begin(), *pending_token_);
  }
  int64_t end_pos = 0;
  ET_CHECK_OR_RETURN_ERROR(
      !c10::add_overflows(
          cur_pos_, static_cast<int64_t>(prompt_tokens.size()), &end_pos) &&
          end_pos < static_cast<int64_t>(seq_len),
      InvalidArgument,
      "sequence length exceeded - please increase the seq_len value");
  if (prompt_ar_len_ == context_len_) {
    ET_CHECK_OR_RETURN_ERROR(
        cur_pos_ == 0,
        InvalidArgument,
        "Full-context prefill requires resetContext()/reset() between conversations");
  } else if (!attention_sink_rope_runner_) {
    ET_CHECK_OR_RETURN_ERROR(
        end_pos <= prompt_processor_->prefill_capacity(),
        InvalidArgument,
        "Prompt exceeds the compiled prefill capacity");
  }
  if (config.max_new_tokens > 0) {
    seq_len = static_cast<int32_t>(
        std::min<int64_t>(seq_len, end_pos + config.max_new_tokens));
  }
  ET_LOG(
      Info,
      "[QNN_GENERATION] seq_len=%d, max_new_tokens=%d, prefill_ar_len=%d, input_tokens=%d, prefill_tokens=%zu, echo=%d, warming=%d",
      seq_len,
      config.max_new_tokens,
      prompt_ar_len_,
      num_prompt_tokens,
      prompt_tokens.size(),
      static_cast<int>(config.echo),
      static_cast<int>(config.warming));

  // Prompt Processor first
  if (token_callback && config.echo) {
    token_callback(prompt);
  }
  if (stop_requested_.load(std::memory_order_relaxed)) {
    stats_.inference_end_ms = time_in_ms();
    if (stats_callback) {
      stats_callback(stats_);
    }
    return Error::Ok;
  }
  bool dump_logits = dump_logits_path_.empty() ? false : true;
#if ET_QNN_RUNNER_DEV_MEM_LOG
  const dev_mem::RssSample prefill_before = dev_mem::sample_rss();
#endif
  // Execution errors may leave partial writes; ordinary cancellation returns
  // the last committed AR boundary and keeps the context usable.
  context_valid_ = false;
  decoder_runner_->begin_turn({}, cur_pos_ == 0);
  ET_ASSIGN_OR_RETURN(
      prefill_result,
      prompt_processor_->prefill(
          prompt_tokens,
          cur_pos_,
          dump_logits,
          attention_sink_rope_runner_.get(),
          pending_token_.has_value()));
  cur_pos_ += prefill_result.num_committed_tokens;
  const int64_t committed_pending =
      pending_token_ && prefill_result.num_committed_tokens > 0 ? 1 : 0;
  if (committed_pending) {
    pending_token_.reset();
  }
  if (!prefill_result.next_token ||
      stop_requested_.load(std::memory_order_relaxed)) {
    context_valid_ = true;
    stats_.num_prompt_tokens =
        prefill_result.num_committed_tokens - committed_pending;
    stats_.prompt_eval_end_ms = time_in_ms();
    stats_.inference_end_ms = time_in_ms();
    ET_LOG(
        Info,
        "Prefill cancelled: committed %lld/%zu input tokens; context position=%lld",
        static_cast<long long>(prefill_result.num_committed_tokens),
        prompt_tokens.size(),
        static_cast<long long>(cur_pos_));
    if (stats_callback) {
      stats_callback(stats_);
    }
    return Error::Ok;
  }
  uint64_t cur_token = *prefill_result.next_token;
  cur_token =
      token_generator_->select_thinking_token(cur_token, seq_len - cur_pos_);
  decoder_runner_->record_token(cur_token);
  stats_.first_token_ms = time_in_ms();
  stats_.prompt_eval_end_ms = time_in_ms();

#if ET_QNN_RUNNER_DEV_MEM_LOG
  const dev_mem::RssSample prefill_after = dev_mem::sample_rss();
  dev_mem::log_rss_delta("prefill", prefill_before, prefill_after);
  dev_mem::log_proc_status_mem("prefill (after)");
#endif

  // print the first token from prefill. No prev_token so use cur_token for
  // it.
  if (token_callback) {
    ET_ASSIGN_OR_RETURN_TOKENIZER(
        decoded_token__, tokenizer_->decode(cur_token, cur_token));
    token_callback(decoded_token__);
  }
  ET_LOG(
      Info,
      "RSS after prompt prefill: %f MiB (0 if unsupported)",
      get_rss_bytes() / 1024.0 / 1024.0);

  // start the main loop
  prompt_tokens.push_back(cur_token);
#if ET_QNN_RUNNER_DEV_MEM_LOG
  const dev_mem::RssSample decode_before = dev_mem::sample_rss();
#endif
  ET_ASSIGN_OR_RETURN(
      num_generated_tokens,
      token_generator_->generate(
          prompt_tokens,
          cur_pos_,
          seq_len,
          token_callback,
          dump_logits,
          attention_sink_rope_runner_.get(),
          config.ignore_eos));
  stats_.inference_end_ms = time_in_ms();
#if ET_QNN_RUNNER_DEV_MEM_LOG
  const dev_mem::RssSample decode_after = dev_mem::sample_rss();
  dev_mem::log_rss_delta("decode", decode_before, decode_after);
  dev_mem::log_proc_status_mem("decode (after)");
#endif
  ET_LOG(
      Info,
      "RSS after finishing text generation: %f MiB (0 if unsupported)",
      get_rss_bytes() / 1024.0 / 1024.0);
  cur_pos_ += num_generated_tokens;
  pending_token_ = token_generator_->last_token();
  context_valid_ = true;
  if (cur_pos_ == seq_len) {
    ET_LOG(Info, "Sequence length (%i tokens) reached!", seq_len);
  }

  stats_.num_prompt_tokens = num_prompt_tokens;
  stats_.num_generated_tokens = num_generated_tokens + 1;
  stats_.num_decode_tokens = num_generated_tokens;
  if (!config.warming) {
    print_report(stats_);
    print_performance_report(stats_, performance_output_path_);
  }
  if (dump_logits) {
    save_logits(
        dump_logits_path_,
        prompt_processor_->get_all_logits(),
        token_generator_->get_all_logits());
  }
  if (stats_callback) {
    stats_callback(stats_);
  }
  return Error::Ok;
}

void Runner::stop() {
  stop_requested_.store(true, std::memory_order_relaxed);
}

void Runner::reset() {
  cur_pos_ = 0;
  pending_token_.reset();
  context_valid_ = true;
  stats_.reset();
  if (kv_manager_) {
    kv_manager_->reset_state(prompt_ar_len_, true);
  }
  if (decoder_runner_) {
    decoder_runner_->begin_turn({}, true);
  }
  if (token_generator_) {
    token_generator_->reset();
  }
  if (attention_sink_rope_runner_) {
    attention_sink_rope_runner_->reset();
  }
}

std::string Runner::format_chat_turn(
    const std::string& prompt,
    const std::string& system_prompt,
    bool thinking) const {
  std::string formatted_prompt;
  switch (decoder_model_version_) {
    case kLlama2:
    case kCodegen:
      formatted_prompt.append(prompt);
      break;
    case kLlama3:
      if (has_unfinished_response()) {
        formatted_prompt.append("<|eot_id|>");
      }
      if (!has_history() && !system_prompt.empty()) {
        formatted_prompt.append(
            "<|start_header_id|>system<|end_header_id|>\n\n");
        formatted_prompt.append(system_prompt);
        formatted_prompt.append("<|eot_id|>");
      }
      formatted_prompt.append("<|start_header_id|>user<|end_header_id|>\n\n");
      formatted_prompt.append(prompt);
      formatted_prompt.append(
          "<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n");
      break;
    case kGemma:
    case kGemma3:
      formatted_prompt.append("<start_of_turn>user\n");
      if (!has_history() && !system_prompt.empty()) {
        formatted_prompt.append(system_prompt).append("\n");
      }
      formatted_prompt.append(prompt);
      formatted_prompt.append("<end_of_turn>\n<start_of_turn>model\n");
      break;
    case kGemma2:
      formatted_prompt.append("<start_of_turn>user\n");
      formatted_prompt.append(prompt);
      formatted_prompt.append("<end_of_turn>\n");
      formatted_prompt.append("<start_of_turn>model\n");
      break;
    case kGemma4:
      if (!has_history()) {
        formatted_prompt.append("<bos>");
      }
      if (!has_history() && !system_prompt.empty()) {
        formatted_prompt.append("<|turn>system\n");
        formatted_prompt.append(system_prompt);
        formatted_prompt.append("<turn|>\n");
      }
      formatted_prompt.append("<|turn>user\n");
      formatted_prompt.append(prompt);
      formatted_prompt.append("<turn|>\n");
      formatted_prompt.append("<|turn>model\n");
      break;
    case kGranite:
      if (!has_history() && !system_prompt.empty()) {
        formatted_prompt.append("<|start_of_role|>system<|end_of_role|>");
        formatted_prompt.append(system_prompt);
        formatted_prompt.append("<|end_of_text|>\n");
      }
      formatted_prompt.append("<|start_of_role|>user<|end_of_role|>");
      formatted_prompt.append(prompt);
      formatted_prompt.append("<|end_of_text|>\n");
      formatted_prompt.append("<|start_of_role|>assistant<|end_of_role|>");
      break;
    case kPhi4:
      if (!has_history() && !system_prompt.empty()) {
        formatted_prompt.append("<|system|>");
        formatted_prompt.append(system_prompt);
        formatted_prompt.append("<|end|>");
      }
      formatted_prompt.append("<|user|>");
      formatted_prompt.append(prompt);
      formatted_prompt.append("<|end|><|assistant|>");
      break;
    case kQwen2_5:
    case kQwen3:
      formatted_prompt = chatml_turn(
          prompt,
          system_prompt,
          has_history() ? std::optional<bool>(!has_unfinished_response())
                        : std::nullopt);
      if (!thinking && decoder_model_version_ != kQwen2_5) {
        formatted_prompt.append("<think>\n\n</think>\n\n");
      }
      return formatted_prompt;
    case kSmollm2_135m:
      if (!has_history() && !system_prompt.empty()) {
        formatted_prompt.append("<|im_start|>system\n");
        formatted_prompt.append(system_prompt);
        formatted_prompt.append("<|im_end|>\n");
      }
      formatted_prompt.append("<|im_start|>user\n");
      formatted_prompt.append(prompt);
      formatted_prompt.append("<|im_end|>\n");
      formatted_prompt.append("<|im_start|>assistant\n\n");
      break;
    case kSmollm3:
      if (!has_history() && !system_prompt.empty()) {
        formatted_prompt.append("<|im_start|>system\n");
        formatted_prompt.append(system_prompt);
        formatted_prompt.append("\n\n");
      }
      formatted_prompt.append("<|im_start|>user\n");
      formatted_prompt.append(prompt);
      formatted_prompt.append("<|im_end|>\n");
      formatted_prompt.append("<|im_start|>assistant\n");
      break;
    case kGlm:
      formatted_prompt.append("<|user|>\n");
      formatted_prompt.append(prompt);
      if (!has_history() && !system_prompt.empty()) {
        formatted_prompt.append("<|system|>\n");
        formatted_prompt.append(system_prompt);
      }
      formatted_prompt.append("<|assistant|>\n");
      break;
    default:
      ET_CHECK_MSG(false, "unsupported llama version");
      break;
  }
  return formatted_prompt;
}

Result<DecoderModelVersion> Runner::get_decoder_model_version() const {
  return decoder_model_version_;
}

} // namespace example
