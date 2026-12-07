/*
 * Copyright (c) Qualcomm Innovation Center, Inc.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

// Given inputs, run a text decoder and return logits.

#include <executorch/examples/qualcomm/oss_scripts/llama/runner/decoder_runner.h>

#include <algorithm>
#include <cmath>
#include <ctime>
using executorch::aten::Tensor;
using executorch::extension::Module;
using executorch::extension::llm::Sampler;
using executorch::llm::kTopp;
using executorch::runtime::Error;
using executorch::runtime::EValue;
using executorch::runtime::Result;

namespace example {

DecoderRunner::DecoderRunner(
    Module* module,
    int32_t vocab_size,
    float temperature,
    float repetition_penalty,
    size_t repeat_last_n)
    : module_(module),
      sampler_(std::make_unique<Sampler>(
          vocab_size,
          temperature,
          kTopp,
          static_cast<unsigned long long>(std::time(nullptr)))),
      repetition_penalty_(repetition_penalty, repeat_last_n),
      temperature_(temperature) {
  ET_CHECK_MSG(
      std::isfinite(repetition_penalty) && repetition_penalty >= 1.0f,
      "repetition_penalty must be finite and >= 1.0");
}

Error DecoderRunner::set_outputs(
    const std::string& method_name,
    std::vector<executorch::aten::Tensor> output_values) {
  for (size_t i = 0; i < output_values.size(); ++i) {
    ET_CHECK_OK_OR_RETURN_ERROR(
        module_->set_output(method_name, output_values[i], i));
  }
  return Error::Ok;
}

Error DecoderRunner::load(const std::vector<std::string>& method_names) {
  for (const std::string& method_name : method_names) {
    ET_CHECK_OK_OR_RETURN_ERROR(module_->load_method(method_name));
  }
  {
    for (const std::string& method_name : method_names) {
      ET_ASSIGN_OR_RETURN(meta, module_->method_meta(method_name));
      ET_ASSIGN_OR_RETURN(output_meta, meta.output_tensor_meta(0));
      if (output_meta.scalar_type() == executorch::aten::ScalarType::Float) {
        continue;
      }
      quantized_logits_ = true;
      ET_ASSIGN_OR_RETURN(available_methods, module_->method_names());
      if (!available_methods.count("get_logits_scale") ||
          !available_methods.count("get_logits_zero_point")) {
        ET_CHECK_OR_RETURN_ERROR(
            !repetition_penalty_.enabled() && temperature_ == 0,
            InvalidArgument,
            "Sampling requires logits quantization metadata");
        break;
      }
      ET_ASSIGN_OR_RETURN(scale, module_->get("get_logits_scale"));
      ET_ASSIGN_OR_RETURN(zero_point, module_->get("get_logits_zero_point"));
      ET_CHECK_OR_RETURN_ERROR(
          scale.isDouble() && zero_point.isInt(),
          InvalidArgument,
          "Sampling requires valid logits quantization metadata");
      logits_scale_ = static_cast<float>(scale.toDouble());
      logits_zero_point_ = zero_point.toInt();
      ET_CHECK_OR_RETURN_ERROR(
          std::isfinite(logits_scale_) && logits_scale_ > 0,
          InvalidArgument,
          "Invalid logits scale for sampling");
      has_logits_quantization_ = true;
      break;
    }
  }
  return Error::Ok;
}

Error DecoderRunner::set_temperature(float temperature) {
  ET_CHECK_OR_RETURN_ERROR(
      std::isfinite(temperature) && temperature >= 0,
      InvalidArgument,
      "Temperature must be finite and non-negative");
  ET_CHECK_OR_RETURN_ERROR(
      temperature == 0 || !quantized_logits_ || has_logits_quantization_,
      InvalidArgument,
      "Non-greedy sampling requires logits quantization metadata");
  temperature_ = temperature;
  sampler_->set_temperature(temperature);
  return Error::Ok;
}

Error DecoderRunner::load_prefill_cache_method(
    const std::string& prefill_method) {
  ET_ASSIGN_OR_RETURN(methods, module_->method_names());
  if (!methods.count(kPrefillCacheMethod)) {
    return Error::Ok;
  }
  ET_ASSIGN_OR_RETURN(full_meta, module_->method_meta(prefill_method));
  ET_ASSIGN_OR_RETURN(cache_meta, module_->method_meta(kPrefillCacheMethod));
  ET_CHECK_OR_RETURN_ERROR(
      cache_meta.num_inputs() == full_meta.num_inputs() &&
          cache_meta.num_outputs() + 1 == full_meta.num_outputs(),
      InvalidArgument,
      "Cache-only prefill IO count mismatch");
  for (size_t i = 0; i < cache_meta.num_inputs() + cache_meta.num_outputs();
       ++i) {
    const bool input = i < cache_meta.num_inputs();
    const auto index = input ? i : i - cache_meta.num_inputs();
    ET_ASSIGN_OR_RETURN(
        cache_tensor,
        input ? cache_meta.input_tensor_meta(index)
              : cache_meta.output_tensor_meta(index));
    ET_ASSIGN_OR_RETURN(
        full_tensor,
        input ? full_meta.input_tensor_meta(index)
              : full_meta.output_tensor_meta(index + 1));
    ET_CHECK_OR_RETURN_ERROR(
        cache_tensor.scalar_type() == full_tensor.scalar_type() &&
            cache_tensor.sizes().size() == full_tensor.sizes().size() &&
            std::equal(
                cache_tensor.sizes().begin(),
                cache_tensor.sizes().end(),
                full_tensor.sizes().begin()) &&
            std::equal(
                cache_tensor.dim_order().begin(),
                cache_tensor.dim_order().end(),
                full_tensor.dim_order().begin()),
        InvalidArgument,
        "Cache-only prefill tensor layout mismatch: %zu",
        i);
  }
  return module_->load_method(kPrefillCacheMethod);
}

Error DecoderRunner::execute(
    const std::string& method_name,
    std::vector<EValue>& inputs) {
  return module_->execute(method_name, inputs).error();
}

bool DecoderRunner::is_method_loaded(
    const std::vector<std::string>& method_names) {
  bool method_loaded = true;
  for (const std::string& method_name : method_names) {
    method_loaded &= module_->is_method_loaded(method_name);
  }
  return method_loaded;
}

// This function is functional, meaning it shouldn't modify any state of the
// input. It should be safe to call multiple times with the same inputs. The
// outer loop (call site) is responsible for managing state.
Result<Tensor> DecoderRunner::step(
    const std::string& method_name,
    std::vector<EValue>& inputs) {
  Result<std::vector<EValue>> outputs_res =
      module_->execute(method_name, inputs);
  ET_CHECK_OK_OR_RETURN_ERROR(outputs_res.error());
  ET_CHECK_MSG(
      outputs_res.get()[0].isTensor(),
      "Non Tensor Output returned from executing LLM");

  // Return the logits tensor
  return outputs_res.get()[0].toTensor();
}

} // namespace example
