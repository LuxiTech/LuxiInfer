/*
 * This file is part of LuxiInfer.
 * Copyright (c) 2026 深圳陆兮科技有限公司 (LuxiTech Co., Ltd.)
 * SPDX-License-Identifier: LicenseRef-LuxiTech-NC
 *
 * See LICENSES/LicenseRef-LuxiTech-NC.txt for the full terms.
 * Commercial use requires a separate written license: https://www.luxitech.cn/
 */

#include "expert_readers.h"
#include "../../../../custom_op/lowbit/expert_stream.h"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <unistd.h>

namespace {
int read_aligned(int fd, void* buffer, size_t size, size_t offset) {
  ssize_t got;
  do {
    got = pread(fd, buffer, size, offset);
  } while (got < 0 && errno == EINTR);
  if (got < 0)
    return errno;
  return size_t(got) == size ? 0 : EIO;
}
} // namespace

void StagedExpertRead::prepare(
    int file,
    size_t begin,
    size_t bytes,
    uint8_t* destination) {
  fd = file;
  offset = begin;
  size = bytes;
  buffer = destination;
  loaded.store(false, std::memory_order_relaxed);
}

const uint8_t* StagedExpertRead::load() {
  if (!loaded.load(std::memory_order_acquire)) {
    std::lock_guard<std::mutex> lock(mutex);
    if (!loaded.load(std::memory_order_relaxed)) {
      error = read_aligned(fd, buffer, size, offset);
      loaded.store(true, std::memory_order_release);
    }
  }
  return error ? nullptr : buffer;
}

void ExpertReaders::perform(ExpertRead& request, void* buffer) {
  // 每个 worker 有自己的对齐 staging，随后只复制有效 payload，去掉对齐填充。
  if (request.staged) {
    const auto* source = request.staged->load();
    if (source)
      request.cached = source + request.prefix;
  }
  const uint8_t* payload = request.cached;
  if (!payload) {
    request.error = read_aligned(
        request.fd, buffer, request.read_bytes, request.file_offset);
    if (request.error) {
      if (request.completion)
        __atomic_store_n(
            request.completion, expert_stream::kFailed, __ATOMIC_RELEASE);
      return;
    }
    payload = static_cast<uint8_t*>(buffer) + request.prefix;
  }
  if (request.cache_destination)
    memcpy(request.cache_destination, payload, request.payload_bytes);
  if (request.destination)
    memcpy(request.destination, payload, request.payload_bytes);
  if (request.completion)
    __atomic_store_n(
        request.completion, expert_stream::kReady, __ATOMIC_RELEASE);
}

void ExpertReaders::worker(int index) {
  int seen = 0;
  while (true) {
    StagedExpertRead* background = nullptr;
    {
      std::unique_lock<std::mutex> lock(mutex);
      changed.wait(lock, [&] {
        return stopping || epoch != seen || ahead_next < ahead_count;
      });
      if (stopping)
        return;
      if (epoch == seen)
        background = &ahead[ahead_next++];
      else
        seen = epoch;
    }
    if (background) {
      background->load();
      std::lock_guard<std::mutex> lock(mutex);
      if (++ahead_done == ahead_count)
        changed.notify_all();
      continue;
    }
    while (true) {
      int job;
      {
        std::unique_lock<std::mutex> lock(mutex);
        changed.wait(lock, [&] {
          return stopping || next < count || sealed;
        });
        if (stopping)
          return;
        if (next >= count)
          break;
        job = next++;
      }
      perform(requests[job], staging[index]);
    }
    {
      std::lock_guard<std::mutex> lock(mutex);
      ++finished;
    }
    changed.notify_all();
  }
}

ExpertReaders::ExpertReaders(int workers, size_t maximum)
    : staging(std::max(workers, 1), nullptr) {
  try {
    for (auto& pointer : staging)
      if (posix_memalign(&pointer, 4096, maximum))
        throw std::runtime_error("expert staging allocation");
    for (int i = 0; i < workers; i++)
      threads.emplace_back(&ExpertReaders::worker, this, i);
  } catch (...) {
    stop();
    throw;
  }
}

void ExpertReaders::stop() {
  {
    std::lock_guard<std::mutex> lock(mutex);
    stopping = true;
  }
  changed.notify_all();
  for (auto& thread : threads)
    if (thread.joinable())
      thread.join();
  for (auto& pointer : staging) {
    free(pointer);
    pointer = nullptr;
  }
}

ExpertReaders::~ExpertReaders() {
  stop();
}

void ExpertReaders::start(ExpertRead* jobs, int size, bool growable) {
  if (pending)
    throw std::runtime_error("expert read batch still pending");
  if (growable && threads.empty())
    throw std::runtime_error("growable reads require worker threads");
  requests = jobs;
  count = size;
  pending = true;
  sealed = !growable;
  if (threads.empty()) {
    for (int i = 0; i < size; i++)
      perform(jobs[i], staging[0]);
  } else {
    std::lock_guard<std::mutex> lock(mutex);
    next = 0;
    finished = 0;
    ++epoch;
    changed.notify_all();
  }
}

void ExpertReaders::extend(int size) {
  {
    std::lock_guard<std::mutex> lock(mutex);
    if (!pending || sealed || size < count)
      throw std::runtime_error("invalid expert read extension");
    count = size;
  }
  changed.notify_all();
}

void ExpertReaders::seal() {
  {
    std::lock_guard<std::mutex> lock(mutex);
    if (!pending)
      throw std::runtime_error("no expert read batch pending");
    sealed = true;
  }
  changed.notify_all();
}

void ExpertReaders::finish() {
  if (!pending)
    throw std::runtime_error("no expert read batch pending");
  seal();
  if (!threads.empty()) {
    std::unique_lock<std::mutex> lock(mutex);
    changed.wait(lock, [&] {
      return finished == int(threads.size());
    });
  }
  pending = false;
  for (int i = 0; i < count; i++)
    if (requests[i].error)
      throw std::runtime_error(
          "expert pread errno=" + std::to_string(requests[i].error));
}

void ExpertReaders::drain() {
  if (pending) {
    try {
      finish();
    } catch (...) {
      finish_read_ahead();
      throw;
    }
  }
  finish_read_ahead();
}

bool ExpertReaders::read_ahead_idle() {
  std::lock_guard<std::mutex> lock(mutex);
  return ahead_done == ahead_count;
}

void ExpertReaders::schedule_read_ahead(StagedExpertRead* jobs, int size) {
  std::lock_guard<std::mutex> lock(mutex);
  if (ahead_done != ahead_count || threads.empty())
    throw std::logic_error("invalid expert read-ahead batch");
  ahead = jobs;
  ahead_next = ahead_done = 0;
  ahead_count = size;
  changed.notify_all();
}

void ExpertReaders::finish_read_ahead() {
  std::unique_lock<std::mutex> lock(mutex);
  changed.wait(lock, [&] { return ahead_done == ahead_count; });
}

void ExpertReaders::read(ExpertRead* jobs, int size) {
  start(jobs, size);
  finish();
}
