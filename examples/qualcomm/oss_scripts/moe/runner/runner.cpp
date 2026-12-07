/*
 * This file is part of LuxiInfer.
 * Copyright (c) 2026 深圳陆兮科技有限公司 (LuxiTech Co., Ltd.)
 * SPDX-License-Identifier: LicenseRef-LuxiTech-NC
 *
 * See LICENSES/LicenseRef-LuxiTech-NC.txt for the full terms.
 * Commercial use requires a separate written license: https://www.luxitech.cn/
 */

#include "runner.h"
#include "backend_session.h"
#include "execution_session.h"
#include "workspace.h"

#include <cmath>
#include <filesystem>
#include <stdexcept>

namespace moe {
void Runner::ready() {
  if (workspace_)
    workspace_->release_handoff();
  std::lock_guard<std::mutex> lock(mutex_);
  loaded_.store(true);
  changed_.notify_all();
}

Runner::Runner(moe_chat::Options options, std::unique_ptr<SessionLease> lease)
    : session_lease_(std::move(lease)), options_(std::move(options)) {
  if (!session_lease_)
    throw std::invalid_argument("A MoE session lease is required");
}

std::shared_ptr<Runner> Runner::open(
    moe_chat::Options options,
    const moe_chat::SessionOverrides& overrides) {
  auto lease = std::make_unique<SessionLease>();
  options.preload = true;
  if (BackendSession::select(options, overrides))
    return std::make_shared<Runner>(std::move(options), std::move(lease));
  auto files = std::make_unique<Workspace>(
      options.model_root, options.package_cache, options.library_directory);
  if (!files->package_root().empty()) {
    options.shared_model = files->package_root() + "/shared-model";
    options.tokenizer_path = files->package_root() + "/tokenizer.json";
  }
  options.model_root = files->root();
  moe_chat::resolve_options(options, overrides);
  if (!std::filesystem::is_regular_file(options.tokenizer_path))
    throw std::invalid_argument("Tokenizer file does not exist");
  if (options.vision_enabled &&
      !std::filesystem::is_regular_file(
          options.model_root + "/prefill/vision.bin"))
    throw std::invalid_argument("Vision graph is missing");
  auto runner = std::make_shared<Runner>(std::move(options), std::move(lease));
  runner->workspace_ = std::move(files);
  return runner;
}

Runner::~Runner() {
  shutdown();
}

void Runner::stop() {
  stop_.store(true);
}
bool Runner::stopped() const {
  return stop_.load();
}

void Runner::shutdown() {
  std::lock_guard<std::mutex> join(shutdown_);
  {
    std::lock_guard<std::mutex> lock(mutex_);
    closing_ = true;
    stop();
    changed_.notify_all();
  }
  if (worker_.joinable())
    worker_.join();
  loaded_.store(false);
}

moe_chat::Request Runner::next() {
  std::unique_lock<std::mutex> lock(mutex_);
  changed_.wait(lock, [&] { return request_.has_value() || closing_; });
  if (closing_) {
    moe_chat::Request close;
    close.kind = moe_chat::Request::Kind::Close;
    return close;
  }
  auto result = std::move(*request_);
  request_.reset();
  return result;
}

void Runner::token(const std::string& text) {
  std::lock_guard<std::mutex> lock(mutex_);
  output_.push_back(text);
  changed_.notify_all();
}

void Runner::complete(moe_chat::GenerationResult result) {
  if (result.reason != moe_chat::StopReason::Reset)
    printf("CHAT_STATS turn=%d %s\n", ++reported_turns_, result.json().c_str());
  std::lock_guard<std::mutex> lock(mutex_);
  result_.emplace(std::move(result));
  done_ = true;
  changed_.notify_all();
}

void Runner::run(bool cold_prompt) {
  std::exception_ptr failure;
  try {
    serve(cold_prompt);
  } catch (...) {
    failure = std::current_exception();
  }
  std::lock_guard<std::mutex> lock(mutex_);
  if (failure)
    error_ = failure;
  loaded_.store(false);
  exited_ = true;
  changed_.notify_all();
}

void Runner::serve(bool cold_prompt) {
  std::optional<moe_chat::Request> first;
  if (cold_prompt) {
    first = next();
    if (first->kind == moe_chat::Request::Kind::Close)
      return;
  }
  std::shared_ptr<ExecutionSession> session = options_.external_backend;
  if (!session)
    session = open_qwen_session(options_, workspace_.get(), *this);
  auto initial = session->start(first ? &*first : nullptr, *this);
  ready();
  if (first)
    complete(std::move(initial));
  while (true) {
    const auto request = next();
    if (request.kind == moe_chat::Request::Kind::Close)
      break;
    try {
      complete(session->invoke(request, *this));
    } catch (...) {
      std::lock_guard<std::mutex> lock(mutex_);
      error_ = std::current_exception();
      done_ = true;
      changed_.notify_all();
    }
  }
  session->finish();
}

moe_chat::GenerationResult Runner::invoke(
    moe_chat::Request request,
    const std::function<void(const std::string&)>& callback) {
  request.submitted = std::chrono::steady_clock::now();
  std::unique_lock<std::mutex> lock(mutex_);
  if (invoking_)
    throw std::logic_error("Another generation or reset is in progress");
  invoking_ = true;
  struct EndInvocation {
    bool& active;
    ~EndInvocation() {
      active = false;
    }
  } operation{invoking_};
  if (closing_ || exited_)
    throw std::logic_error("MoE session is closed or failed");
  // Reset before the first prompt does not load several GiB of model weights.
  if (!worker_.joinable() && request.kind == moe_chat::Request::Kind::Reset)
    return {};
  if (request.kind == moe_chat::Request::Kind::Generate) {
    const bool external = options_.external_backend != nullptr;
    const auto& defaults = options_.backend_defaults;
    if (!request.max_new_tokens)
      request.max_new_tokens =
          external ? defaults.max_new_tokens : options_.max_new_tokens;
    if (!request.temperature)
      request.temperature =
          external ? defaults.temperature : options_.temperature;
    if (!request.thinking)
      request.thinking = external ? defaults.thinking : options_.thinking;
    if (!request.ignore_eos)
      request.ignore_eos = external ? defaults.ignore_eos : options_.ignore_eos;
    const auto capacity = external ? defaults.capacity : options_.capacity;
    if (request.max_new_tokens &&
        (*request.max_new_tokens < 1 ||
         (capacity && *request.max_new_tokens > *capacity)))
      throw std::invalid_argument("Invalid max_new_tokens for this session");
    if (request.temperature &&
        (!std::isfinite(*request.temperature) || *request.temperature < 0))
      throw std::invalid_argument("Temperature must be finite and nonnegative");
    if (!request.image_path.empty() && !options_.vision_enabled)
      throw std::invalid_argument("An image requires a vision-enabled session");
    if (request.image_path.empty() &&
        request.prompt.find_first_not_of(" \t\r\n\f\v") == std::string::npos)
      throw std::invalid_argument("A nonblank prompt or an image is required");
  }
  stop_.store(false);
  error_ = nullptr;
  output_.clear();
  done_ = false;
  request_ = std::move(request);
  if (!worker_.joinable())
    worker_ = std::thread(&Runner::run, this, !options_.preload);
  changed_.notify_all();
  std::exception_ptr callback_error;
  while (true) {
    changed_.wait(lock, [&] { return !output_.empty() || done_ || exited_; });
    while (!output_.empty()) {
      auto text = std::move(output_.front());
      output_.pop_front();
      lock.unlock();
      if (!callback_error) {
        try {
          if (callback)
            callback(text);
        } catch (...) {
          callback_error = std::current_exception();
          stop();
        }
      }
      lock.lock();
    }
    if (done_ || exited_)
      break;
  }
  if (callback_error)
    std::rethrow_exception(callback_error);
  if (error_)
    std::rethrow_exception(error_);
  if (!done_)
    throw std::runtime_error("MoE session closed during generation");
  return *result_;
}

bool Runner::is_loaded() const {
  return loaded_.load();
}

void Runner::ensure_loaded() {
  std::unique_lock<std::mutex> lock(mutex_);
  if (!closing_ && !exited_ && !loaded_) {
    if (!worker_.joinable())
      worker_ = std::thread(&Runner::run, this, false);
    changed_.wait(lock, [&] { return loaded_ || exited_ || closing_; });
  }
  if (closing_ || exited_) {
    if (error_)
      std::rethrow_exception(error_);
    throw std::logic_error("MoE session is closed");
  }
}

executorch::runtime::Error Runner::load() {
  try {
    ensure_loaded();
    return executorch::runtime::Error::Ok;
  } catch (const std::logic_error&) {
    return executorch::runtime::Error::InvalidState;
  } catch (const std::exception&) {
    return executorch::runtime::Error::Internal;
  }
}

void Runner::reset() {
  moe_chat::Request request;
  request.kind = moe_chat::Request::Kind::Reset;
  invoke(std::move(request), {});
}
executorch::runtime::Error Runner::generate(
    const std::string& prompt,
    const executorch::extension::llm::GenerationConfig& config,
    std::function<void(const std::string&)> token,
    std::function<void(const executorch::llm::Stats&)> stats_callback) {
  if (!config.grammar.empty() || !config.grammar_type.empty() ||
      config.num_bos || config.num_eos)
    return executorch::runtime::Error::NotSupported;
  moe_chat::Request request;
  request.prompt = prompt;
  request.max_new_tokens = config.max_new_tokens < 0
      ? capacity()
      : std::min(config.max_new_tokens, capacity());
  request.budget =
      moe_chat::GenerationBudget{config.max_new_tokens, config.seq_len};
  request.temperature = config.temperature;
  request.thinking = options_.thinking;
  request.ignore_eos = config.ignore_eos;
  try {
    if (config.echo && token)
      token(prompt);
    const auto result = invoke(std::move(request), token);
    if (stats_callback)
      stats_callback(result.stats);
    return result.requires_reset ? executorch::runtime::Error::InvalidState
                                 : executorch::runtime::Error::Ok;
  } catch (const std::invalid_argument&) {
    return executorch::runtime::Error::InvalidArgument;
  } catch (const std::logic_error&) {
    return executorch::runtime::Error::InvalidState;
  } catch (const std::exception&) {
    return executorch::runtime::Error::Internal;
  }
}
} // namespace moe
