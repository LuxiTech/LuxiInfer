/*
 * Copyright (c) Qualcomm Innovation Center, Inc.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once
#include <executorch/examples/qualcomm/oss_scripts/llama/runner/cache_utils.h>
#include <executorch/examples/qualcomm/oss_scripts/llama/runner/imem_alloc.h>
#include <executorch/examples/qualcomm/oss_scripts/llama/runner/multimodal_runner/tok_embedding_runner.h>
#include <executorch/examples/qualcomm/oss_scripts/llama/runner/utils.h>
#include <memory>
#include <string>
#include <vector>

namespace example {
/**
 * @class TokenEmbeddingProcessor
 * @brief Class for processing prompts to generate embeddings using embedding
 * runner.
 */
class TokenEmbeddingProcessor {
 public:
  struct Metadata {
    int32_t context_len;
    int32_t ar_len;
    int32_t vocab_size;
    bool use_int64_token;
    int32_t embedding_dim;
  };

  TokenEmbeddingProcessor(
      TokenEmbeddingRunner* token_tok_embedding_runner,
      const std::string& method_name,
      Metadata metadata);

  /**
   * @brief Initialize I/O tensor and allocate I/O data buffer.
   * @param buffer_manager Pointer to IMemAlloc instance.
   * @param method_meta Method metadata.
   */
  void init_io(
      IMemAlloc* buffer_manager,
      executorch::runtime::Result<executorch::runtime::MethodMeta> method_meta);

  float* block_buffer() const {
    return embeddings_.data;
  }

  bool supports_direct_block() const {
    return metadata_.use_int64_token;
  }
  executorch::runtime::Error write_block(
      const std::vector<uint64_t>& tokens,
      int64_t offset,
      float* destination,
      size_t destination_bytes);
  void update_prompt_embedding(int32_t num_prompt_tokens, int64_t prompt_pos);

  /**
   * Process prompt tokens to generate embeddings.
   * @param prompt_tokens The text prompt tokens. Encoded by tokenizer.
   * @return The status of the embedding execution.
   */
  executorch::runtime::Error prefill(
      const std::vector<uint64_t>& prompt_tokens);

  /**
   * @brief Get total I/O size in bytes.
   * @return Total I/O size in bytes.
   */
  inline const size_t total_embedding_processor_io_size_in_bytes() const {
    return align_shared_buffer_allocation_size(input_toks_.size) +
        align_shared_buffer_allocation_size(embeddings_.size);
  }

  inline const TensorStruct<float>& get_prompt_embeddings() const {
    return prompt_embeddings_;
  }

 private:
  /**
   * @brief Fill in I/O buffers with prompt tokens.
   * @param prompt_tokens Vector of prompt tokens.
   */
  void prepare_io(
      const std::vector<uint64_t>& prompt_tokens,
      int64_t prompt_pos);

  TokenEmbeddingRunner* tok_embedding_runner_;
  std::string method_name_;

  // metadata
  Metadata metadata_;

  // inputs and outputs
  TensorStruct<int64_t> input_toks_;
  TensorStruct<float> embeddings_;
  TensorStruct<float> prompt_embeddings_;
  std::vector<float> prompt_embeddings_buffer_;
  std::vector<executorch::aten::TensorImpl::SizesType> prompt_embeddings_sizes_;

  std::vector<executorch::runtime::EValue> inputs_;
  std::vector<executorch::aten::Tensor> input_tensors_;
  std::vector<executorch::aten::Tensor> output_tensors_;
};
} // namespace example
