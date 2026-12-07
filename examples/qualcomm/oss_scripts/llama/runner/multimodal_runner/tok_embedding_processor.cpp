/*
 * Copyright (c) Qualcomm Innovation Center, Inc.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <executorch/examples/qualcomm/oss_scripts/llama/runner/multimodal_runner/tok_embedding_processor.h>
#include <executorch/extension/tensor/tensor.h>
#include <executorch/runtime/core/exec_aten/util/tensor_util.h>
#include <algorithm>

using executorch::aten::TensorImpl;
using executorch::runtime::Error;
using executorch::runtime::MethodMeta;
using executorch::runtime::Result;
using executorch::runtime::TensorInfo;

namespace example {

TokenEmbeddingProcessor::TokenEmbeddingProcessor(
    TokenEmbeddingRunner* tok_embedding_runner,
    const std::string& method_name,
    Metadata metadata)
    : tok_embedding_runner_(tok_embedding_runner),
      method_name_(method_name),
      metadata_(metadata) {
  input_toks_.size = metadata_.ar_len * sizeof(int64_t);
  embeddings_.size = metadata_.ar_len * metadata_.embedding_dim * sizeof(float);
  prompt_embeddings_.size = 0; // Will be set in prefill()
}

void TokenEmbeddingProcessor::init_io(
    IMemAlloc* buffer_manager,
    Result<MethodMeta> method_meta) {
  input_tensors_.reserve(method_meta->num_inputs());
  output_tensors_.reserve(method_meta->num_outputs());

  // [I]: input_tokens
  Result<TensorInfo> input_toks = method_meta->input_tensor_meta(0);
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

  // [O]: embeddings
  Result<TensorInfo> embeddings = method_meta->output_tensor_meta(0);
  embeddings_.data =
      reinterpret_cast<float*>(buffer_manager->allocate(embeddings_.size));

  embeddings_.tensor = std::make_unique<TensorImpl>(
      embeddings->scalar_type(),
      embeddings->sizes().size(),
      const_cast<TensorImpl::SizesType*>(embeddings->sizes().data()),
      embeddings_.data,
      const_cast<TensorImpl::DimOrderType*>(embeddings->dim_order().data()));
  output_tensors_.emplace_back(embeddings_.tensor.get());
  buffer_manager->add_memory_info(
      embeddings_.data, embeddings_.size, embeddings.get());

  inputs_.reserve(input_tensors_.size());
  for (auto& input_tensor : input_tensors_) {
    inputs_.emplace_back(std::move(input_tensor));
  }
}

void TokenEmbeddingProcessor::update_prompt_embedding(
    int32_t num_prompt_tokens,
    int64_t prompt_pos) {
  for (int i = 0; i < metadata_.ar_len; i++) {
    if (prompt_pos + i < num_prompt_tokens) {
      std::memcpy(
          prompt_embeddings_.data + (prompt_pos + i) * metadata_.embedding_dim,
          embeddings_.data + i * metadata_.embedding_dim,
          metadata_.embedding_dim * sizeof(float));
    }
  }
}

Error TokenEmbeddingProcessor::prefill(
    const std::vector<uint64_t>& prompt_tokens) {
  int64_t prompt_pos = 0;
  int32_t num_prompt_tokens = prompt_tokens.size();
  const int32_t num_iters = 1 + ((num_prompt_tokens - 1) / metadata_.ar_len);
  const bool direct_output = metadata_.use_int64_token;
  prompt_embeddings_.size =
      num_prompt_tokens * metadata_.embedding_dim * sizeof(float);

  // Allocate memory using std::vector for smart pointer management
  const size_t buffer_tokens = direct_output
      ? static_cast<size_t>(num_iters) * metadata_.ar_len
      : num_prompt_tokens;
  prompt_embeddings_buffer_.resize(buffer_tokens * metadata_.embedding_dim);
  prompt_embeddings_.data = prompt_embeddings_buffer_.data();

  prompt_embeddings_sizes_ = {
      static_cast<executorch::aten::TensorImpl::SizesType>(1),
      static_cast<executorch::aten::TensorImpl::SizesType>(num_prompt_tokens),
      static_cast<executorch::aten::TensorImpl::SizesType>(
          metadata_.embedding_dim)};
  prompt_embeddings_.tensor = std::make_unique<TensorImpl>(
      executorch::aten::ScalarType::Float,
      prompt_embeddings_sizes_.size(),
      prompt_embeddings_sizes_.data(),
      prompt_embeddings_.data);

  ET_CHECK_OK_OR_RETURN_ERROR(
      tok_embedding_runner_->set_outputs(method_name_, output_tensors_));

  Error status = Error::Ok;
  for (int32_t i = 0; i < num_iters; ++i) {
    prepare_io(prompt_tokens, prompt_pos);

    if (direct_output) {
      embeddings_.tensor->set_data(
          prompt_embeddings_.data + prompt_pos * metadata_.embedding_dim);
      status =
          tok_embedding_runner_->set_outputs(method_name_, output_tensors_);
      if (status != Error::Ok) {
        break;
      }
    }
    status = tok_embedding_runner_->step(method_name_, inputs_).error();
    if (status != Error::Ok) {
      break;
    }

    // Update prompt_embedding
    if (!direct_output) {
      update_prompt_embedding(num_prompt_tokens, prompt_pos);
    }

    prompt_pos += metadata_.ar_len;
  }
  if (direct_output) {
    embeddings_.tensor->set_data(embeddings_.data);
    const Error reset_status =
        tok_embedding_runner_->set_outputs(method_name_, output_tensors_);
    if (status == Error::Ok) {
      status = reset_status;
    }
  }
  return status;
}

Error TokenEmbeddingProcessor::write_block(
    const std::vector<uint64_t>& tokens,
    int64_t offset,
    float* destination,
    size_t destination_bytes) {
  ET_CHECK_OR_RETURN_ERROR(
      metadata_.use_int64_token && destination &&
          destination_bytes == embeddings_.size && offset >= 0 &&
          static_cast<size_t>(offset) < tokens.size(),
      InvalidArgument,
      "Invalid direct embedding block");
  const size_t valid =
      std::min<size_t>(metadata_.ar_len, tokens.size() - offset);
  std::fill(input_toks_.data + valid, input_toks_.data + metadata_.ar_len, 0);
  prepare_io(tokens, offset);
  embeddings_.tensor->set_data(destination);
  Error status =
      tok_embedding_runner_->set_outputs(method_name_, output_tensors_);
  if (status == Error::Ok) {
    status = tok_embedding_runner_->step(method_name_, inputs_).error();
  }
  embeddings_.tensor->set_data(embeddings_.data);
  const auto restored =
      tok_embedding_runner_->set_outputs(method_name_, output_tensors_);
  return status == Error::Ok ? restored : status;
}

void TokenEmbeddingProcessor::prepare_io(
    const std::vector<uint64_t>& prompt_tokens,
    int64_t prompt_pos) {
  for (int i = 0; i < metadata_.ar_len; i++) {
    // Prepare input token data
    if (prompt_pos + i < prompt_tokens.size()) {
      // Support CPU 4-bit embedding, which requires int64 input.
      // However, for QNN embedding, only int32 input is needed.
      // Therefore, we need to cast to the correct type to write the data.
      if (metadata_.use_int64_token) {
        input_toks_.data[i] = prompt_tokens[prompt_pos + i];
      } else {
        int32_t* input_toks_ptr = reinterpret_cast<int32_t*>(input_toks_.data);
        input_toks_ptr[i] = static_cast<int32_t>(prompt_tokens[prompt_pos + i]);
      }
    }
  }
}

} // namespace example
