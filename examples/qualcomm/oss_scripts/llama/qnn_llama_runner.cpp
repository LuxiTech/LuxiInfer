/*
 * Copyright (c) Qualcomm Innovation Center, Inc.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

/**
 * @file
 *
 * This tool can run Llama2 110M, Llama3.2 1B / 3B, Gemma 2B, Gemma2 2B, Gemma3
 * 1B, Granite3.3 2B, phi4-mini-instruct, Qwen2.5 0.5B / 1.5B, Qwen3 0.6B
 * / 1.7B, SmolLM2 135M, SmolLM3 3B with Qualcomm AI Engine Direct.
 *
 */

#ifdef __ANDROID__
#include <executorch/backends/qualcomm/runtime/QnnDevice.h>
#include <executorch/backends/qualcomm/runtime/QnnModelStore.h>
#endif
#include <executorch/backends/qualcomm/runtime/QnnExecuTorch.h>
#include <executorch/examples/qualcomm/oss_scripts/llama/runner/cli_options.h>
#include <executorch/examples/qualcomm/oss_scripts/llama/runner/runner.h>
#include <executorch/extension/llm/runner/irunner.h>
#include <executorch/runtime/platform/log.h>
#include <gflags/gflags.h>
#include <fstream>
#include <vector>

#ifdef __ANDROID__
DEFINE_bool(device_info, false, "Print the detected Qualcomm device and exit.");
DEFINE_string(model_store, "", "Root of the per-SoC model directories.");
DEFINE_string(model_id, "", "Model directory name inside the device's SoC directory.");
#endif
DEFINE_string(
    op_package_dir,
    "",
    "Directory containing deployed QNN op packages.");
DEFINE_string(decoder_model_version, "llama2", "The decoder model to execute.");
DEFINE_string(
    model_path,
    "kv_llama_qnn.pte",
    "Model serialized in flatbuffer format.");
DEFINE_string(
    attention_sink_rope_path,
    "",
    "[Attention Sink] The Attention Sink Rope Model is serialized using the flatbuffer format. If specified, seq_len can exceed the context length defined in the model.");
DEFINE_string(
    output_path,
    "outputs.txt",
    "Executorch inference data output path.");
DEFINE_string(stats_output_path, "", "Write one Stats JSON record per turn.");
DEFINE_string(
    performance_output_path,
    "inference_speed.txt",
    "Records inference speed. For CI purpose.");
DEFINE_string(
    dump_logits_path,
    "",
    "If path is provided, program will dump all logits generated. This option is for analysis purpose. It is not recommended for general usage as it will cause token rate drop and increase in memory usage.");
DEFINE_string(tokenizer_path, "tokenizer.bin", "Tokenizer stuff.");
DEFINE_string(
    prompt,
    "The answer to the ultimate question is",
    "User prompts for Llama. When multiple prompts are entered, a multi-turn conversation will be initiated. Note that this feature is currently for testing purposes only.");
DEFINE_string(
    tokenized_prompt,
    "",
    "This is an alternative of passing prompts. Users could provide this in a raw file, with tokens saved in uint64 format.");
DEFINE_string(
    system_prompt,
    "",
    "Tells the model what kind of assistant it should be. For example, You are a helpful AI assistant for travel tips and recommendations. Default is None");
DEFINE_double(
    temperature,
    0.0f,
    "Temperature; Default is 0.0f. 0 = greedy argmax sampling (deterministic). Lower temperature = more deterministic");
DEFINE_int32(
    seq_len,
    128,
    "Total number of tokens to generate (prompt + output).");
DEFINE_int32(
    eval_mode,
    1,
    "0: TokenGenerator(kv) / 1: HybridMode (prefill+kv) / 2: Lookahead Decoding");
DEFINE_bool(
    shared_buffer,
    false,
    "Specifies to use shared buffers for zero-copy use case between the application and device/co-processor associated with the backend.");
DEFINE_int32(num_iters, 1, "total num of iterations to run.");
DEFINE_bool(
    ignore_eos,
    false,
    "Ignore EOS and continue to seq_len for fixed-length benchmarking.");
DEFINE_double(
    repetition_penalty,
    1.0,
    "Penalty for tokens in the most recent 256 prompt/generated tokens; >= 1.0, 1.0 disables it. Runtime only.");
DEFINE_int32(
    ngram,
    0,
    "[Lookahead Decoding] Represents the size of the n-grams used in the lookahead process.");
DEFINE_int32(
    window,
    0,
    "[Lookahead Decoding] Determines how many future tokens the algorithm attempts to predict in each step.");
DEFINE_int32(
    gcap,
    0,
    "[Lookahead Decoding] Represents the maximum number of speculations or candidate n-grams that the algorithm considers in each step for verification. It balances the trade-off between computation efficiency and exploring more possibilities.");

std::vector<std::string> CollectPrompts(int argc, char** argv) {
  // Collect all prompts from command line, example usage:
  // --prompt "prompt1" --prompt "prompt2" --prompt "prompt3"
  std::vector<std::string> prompts;
  for (int i = 1; i < argc; i++) {
    if (std::string(argv[i]) == "--prompt" && i + 1 < argc) {
      prompts.push_back(argv[i + 1]);
      i++; // Skip the next argument
    }
  }
  return prompts;
}

DEFINE_bool(
    repair_think_eos,
    false,
    "Replace premature EOS inside think with </think>");
DEFINE_bool(
    enable_think_budget,
    false,
    "Limit thinking tokens and continue with the answer");
DEFINE_int32(
    think_budget,
    512,
    "Maximum generated thinking tokens when enabled");

executorch::runtime::Error start_runner(
    std::unique_ptr<executorch::extension::Module> module,
    std::vector<std::string>& prompts,
    std::unique_ptr<executorch::extension::Module> attention_sink_rope_module) {
  const bool use_tokenized_prompt =
      !gflags::GetCommandLineFlagInfoOrDie("tokenized_prompt").is_default;
  // create llama runner
  example::Runner runner(
      std::move(module),
      FLAGS_decoder_model_version.c_str(),
      FLAGS_model_path.c_str(),
      FLAGS_tokenizer_path.c_str(),
      FLAGS_dump_logits_path.c_str(),
      FLAGS_performance_output_path.c_str(),
      FLAGS_temperature,
      FLAGS_eval_mode,
      FLAGS_shared_buffer,
      FLAGS_ngram,
      FLAGS_window,
      FLAGS_gcap,
      nullptr,
      std::move(attention_sink_rope_module),
      static_cast<float>(FLAGS_repetition_penalty));
  auto decoder_model_version = runner.get_decoder_model_version();
  ET_CHECK_MSG(decoder_model_version.ok(), "Failed to load decoder model");
  std::vector<char> buf;
  buf.reserve(5 * FLAGS_seq_len); // assume each token is around 5 char
  std::ofstream fout(FLAGS_output_path.c_str());
  auto stats_callback = example::turn_stats_writer(FLAGS_stats_output_path);
  auto callback = [&](const std::string& piece) {
    for (const char c : piece) {
      buf.push_back(c);
    }
  };
  executorch::extension::llm::GenerationConfig config{
      .echo = true,
      .ignore_eos = FLAGS_ignore_eos,
      .seq_len = FLAGS_seq_len,
      .temperature = static_cast<float>(FLAGS_temperature)};
  config.repair_think_eos = FLAGS_repair_think_eos;
  config.enable_think_budget = FLAGS_enable_think_budget;
  config.think_budget = FLAGS_think_budget;
  switch (decoder_model_version.get()) {
    case example::DecoderModelVersion::kLlama2:
    case example::DecoderModelVersion::kLlama3:
    case example::DecoderModelVersion::kGemma:
    case example::DecoderModelVersion::kGemma2:
    case example::DecoderModelVersion::kGemma3:
      config.num_bos = 1;
      break;
    default:
      // ChatML has no BOS; Gemma4 already includes it in its chat template.
      break;
  }
  if (use_tokenized_prompt) {
    prompts = {FLAGS_tokenized_prompt};
  }
  for (int i = 0; i < FLAGS_num_iters; ++i) {
    if (i > 0) {
      runner.reset();
    }
    for (const auto& prompt : prompts) {
      // Token files and Qwen2.5 base completions bypass the chat template.
      const auto input =
          use_tokenized_prompt || *decoder_model_version == example::kQwen2_5
          ? prompt
          : runner.format_chat_turn(prompt, FLAGS_system_prompt);
      ET_CHECK_OK_OR_RETURN_ERROR(runner.generate_from_prompt_or_file(
          input.c_str(), use_tokenized_prompt, config, callback, stats_callback));
    }
  }

  fout.write(buf.data(), buf.size());
  fout.close();
  return executorch::runtime::Error::Ok;
}

int main(int argc, char** argv) {
  std::vector<std::string> prompts = CollectPrompts(argc, argv);
  gflags::ParseCommandLineFlags(&argc, &argv, true);
#ifdef __ANDROID__
  using namespace executorch::backends::qnn;
  const auto& device = DeviceProbe::detect(FLAGS_op_package_dir);
  if (FLAGS_device_info) {
    printf("%s v%u %s ExecuTorch %s\n", device.soc_model, device.htp_arch,
           device.android_abi, device.runtime_version);
    return 0;
  }
  if (!FLAGS_model_store.empty() || !FLAGS_model_id.empty()) {
    try {
      const auto root = model_store::resolve_directory(
          device, FLAGS_model_store, FLAGS_model_id, FLAGS_op_package_dir);
      DeviceResolver::validate_deltanet_package(device, FLAGS_op_package_dir);
      FLAGS_model_path =
          model_store::require_file(root / "hybrid_llama_qnn.pte");
      FLAGS_tokenizer_path = model_store::require_file(root / "tokenizer.json");
    } catch (const std::exception& error) {
      fprintf(stderr, "%s\n", error.what());
      return 1;
    }
  }
#endif
  example::set_op_package_directory(FLAGS_op_package_dir);
  if (!gflags::GetCommandLineFlagInfoOrDie("prompt").is_default &&
      !gflags::GetCommandLineFlagInfoOrDie("tokenized_prompt").is_default) {
    ET_CHECK_MSG(false, "Only provide prompt or tokenized_input but not both.");
  }
  if (!gflags::GetCommandLineFlagInfoOrDie("dump_logits_path").is_default &&
      FLAGS_eval_mode != 0) {
    ET_CHECK_MSG(
        false, "Only TokenGenerator(kv) mode is supported to dump all logits.");
  }

  std::unique_ptr<executorch::extension::Module> module =
      std::make_unique<executorch::extension::Module>(
          FLAGS_model_path.c_str(),
          executorch::extension::Module::LoadMode::MmapUseMlockIgnoreErrors);
  std::unique_ptr<executorch::extension::Module> attention_sink_rope_module;
  if (!FLAGS_attention_sink_rope_path.empty()) {
    attention_sink_rope_module =
        std::make_unique<executorch::extension::Module>(
            FLAGS_attention_sink_rope_path.c_str(),
            executorch::extension::Module::LoadMode::MmapUseMlockIgnoreErrors);
  }
  return static_cast<int>(start_runner(
      std::move(module), prompts, std::move(attention_sink_rope_module)));
}
