/*
 * This file is part of LuxiInfer.
 * Copyright (c) 2026 深圳陆兮科技有限公司 (LuxiTech Co., Ltd.)
 * SPDX-License-Identifier: LicenseRef-LuxiTech-NC
 *
 * See LICENSES/LicenseRef-LuxiTech-NC.txt for the full terms.
 * Commercial use requires a separate written license: https://www.luxitech.cn/
 */

#include "expert_readers.h"

#include <sys/ioctl.h>
#include <linux/dma-buf.h>

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <unistd.h>

namespace moe::decode {

void ExpertReaders::perform(ExpertRead& request, void* buffer) {
  const uint8_t* payload = request.cached;
  if (!payload) {
    ssize_t got;
    do {
      got = pread(request.fd, buffer, request.read_bytes, request.file_offset);
    } while (got < 0 && errno == EINTR);

    if (got != ssize_t(request.read_bytes)) {
      request.error = got < 0 ? errno : EIO;
      return;
    }
    payload = static_cast<uint8_t*>(buffer) + request.prefix;
  }

  if (request.cache_destination)
    memcpy(request.cache_destination, payload, request.payload_bytes);
  if (request.destination)
    memcpy(request.destination, payload, request.payload_bytes);
}

void ExpertReaders::worker(int index) {
  int seen = 0;
  while (true) {
    {
      std::unique_lock<std::mutex> lock(mutex);
      changed.wait(lock, [&] {
        return stopping || epoch != seen;
      });
      if (stopping)
        return;
      seen = epoch;
    }
    while (true) {
      int job = next.fetch_add(1);
      if (job >= count)
        break;
      perform(requests[job], staging[index]);
      if (ready_words) {
        auto& request = requests[job];
        if (request.error)
          __atomic_store_n(
              ready_words + 1, uint32_t(request.error), __ATOMIC_RELEASE);
        if (remaining[owners[job]].fetch_sub(1, std::memory_order_acq_rel) ==
                1 &&
            !request.error) {
          // The final chunk observes all payload stores before publishing
          // this expert's ready flag.
          dma_buf_sync sync{DMA_BUF_SYNC_END | DMA_BUF_SYNC_WRITE};
          const int status = ioctl(cache_fd, DMA_BUF_IOCTL_SYNC, &sync);
          const int error = status ? errno : 0;
          if (status) {
            request.error = error;
            __atomic_store_n(
                ready_words + 1, uint32_t(request.error), __ATOMIC_RELEASE);
          } else
            __atomic_store_n(
                ready_words + 32 * (owners[job] + 1), 1U, __ATOMIC_RELEASE);
        }
      }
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
  if (const char* value = getenv("EXPERT_READ_CHUNK_KIB"))
    chunk_bytes = size_t(atoi(value)) * 1024;
  if (chunk_bytes &&
      (chunk_bytes < 4096 || chunk_bytes > maximum || chunk_bytes % 4096))
    throw std::runtime_error("invalid expert read chunk size");
  chunks.reserve(128);
  owners.reserve(128);
  try {
    for (auto& pointer : staging)
      if (posix_memalign(&pointer, 4096, chunk_bytes ? chunk_bytes : maximum))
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

void ExpertReaders::start(
    ExpertRead* jobs,
    int size,
    uint32_t* readiness,
    int destination_fd) {
  // 一个实例同一时间只处理一个批次；epoch 唤醒整组 worker。
  if (pending)
    throw std::runtime_error("expert read batch still pending");
  ready_words = readiness;
  cache_fd = destination_fd;
  if (ready_words &&
      (!chunk_bytes || threads.empty() || size != 8 || cache_fd < 0))
    throw std::runtime_error(
        "ready queue requires chunk readers and eight assignments");

  requests = jobs;
  count = size;
  if (chunk_bytes) {
    chunks.clear();
    owners.clear();
    for (int job = 0; job < size; job++) {
      const auto& source = jobs[job];
      if (source.cached) {
        if (source.destination || source.cache_destination) {
          chunks.push_back(source);
          owners.push_back(job);
        }
        continue;
      }
      // Chunks cover the same aligned disk range and copy disjoint portions
      // of the payload.
      for (size_t offset = 0; offset < source.read_bytes;
           offset += chunk_bytes) {
        auto chunk = source;
        chunk.file_offset += offset;
        chunk.read_bytes = std::min(chunk_bytes, source.read_bytes - offset);
        const size_t first = std::max(offset, source.prefix),
                     last = std::min(
                         offset + chunk.read_bytes,
                         source.prefix + source.payload_bytes);
        chunk.prefix = first - offset;
        chunk.payload_bytes = last > first ? last - first : 0;
        chunk.destination = source.destination
            ? source.destination + (first - source.prefix)
            : nullptr;
        chunk.cache_destination = source.cache_destination
            ? source.cache_destination + (first - source.prefix)
            : nullptr;
        chunks.push_back(chunk);
        owners.push_back(job);
      }
    }
    requests = chunks.data();
    count = chunks.size();
  }
  if (ready_words) {
    for (auto& n : remaining)
      n = 0;
    for (int owner : owners)
      ++remaining[owner];
  }

  pending = true;
  if (threads.empty()) {
    for (int i = 0; i < count; i++)
      perform(requests[i], staging[0]);
  } else {
    std::lock_guard<std::mutex> lock(mutex);
    next = 0;
    finished = 0;
    if (count) {
      ++epoch;
      changed.notify_all();
    } else {
      finished = threads.size();
    }
  }
}

void ExpertReaders::finish() {
  if (!pending)
    throw std::runtime_error("no expert read batch pending");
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

uint64_t ExpertReaders::disk_bytes() const {
  uint64_t total = 0;
  for (int i = 0; i < count; i++)
    if (!requests[i].cached)
      total += requests[i].read_bytes;
  return total;
}

} // namespace moe::decode
