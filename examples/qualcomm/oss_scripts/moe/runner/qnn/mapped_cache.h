/*
 * This file is part of LuxiInfer.
 * Copyright (c) 2026 深圳陆兮科技有限公司 (LuxiTech Co., Ltd.)
 * SPDX-License-Identifier: LicenseRef-LuxiTech-NC
 *
 * See LICENSES/LicenseRef-LuxiTech-NC.txt for the full terms.
 * Commercial use requires a separate written license: https://www.luxitech.cn/
 */

#pragma once

#include "qnn_front.h"
#include "qnn_cache.h"
#include "../qwen35_ports.h"
#include "../../../../custom_op/attention_support/cache.h"
#include "../../../../custom_op/attention_support/packed_kv16.h"
#include <nlohmann/json.hpp>
#include <array>
#include <cmath>
#include <cerrno>
#include <limits>
#include <linux/dma-buf.h>
#include <sys/ioctl.h>

// Bit-28 caches are updated by the CPU and read through a descriptor by the DSP.
template <typename Write>
void write_packed_cache(int fd, Write write) {
  if (fd < 0) {
    write();
    return;
  }
  const auto sync = [fd](uint64_t phase) {
    dma_buf_sync request{phase | DMA_BUF_SYNC_WRITE};
    int result;
    do {
      result = ioctl(fd, DMA_BUF_IOCTL_SYNC, &request);
    } while (result < 0 && (errno == EINTR || errno == EAGAIN));
    if (result < 0)
      throw std::runtime_error("Cannot synchronize packed KV write");
  };
  sync(DMA_BUF_SYNC_START);
  try {
    write();
  } catch (...) {
    sync(DMA_BUF_SYNC_END);
    throw;
  }
  sync(DMA_BUF_SYNC_END);
}

struct MappedCache {
  bool active = false;
  bool packed = false;
  Qnn_Tensor_t metadata{};
  std::array<uint32_t, 4> dimensions{};
  std::shared_ptr<Buffer> storage;
  uint32_t epoch = 0;

  void initialize(
      const Graph& graph,
      const Qnn_Tensor_t& output,
      int layer,
      int cache,
      bool decode) {
    if (!graph.shared_binding || cache < 0 || cache > 1 ||
        !moe::valid_qwen_port(
            cache ? "value" : "key", output, false, decode ? 1 : 128))
      throw std::runtime_error("Invalid mapped Qwen KV output shape or model root");
    const auto path = graph.shared_binding->directory + "/GRAPHS.json";
    const auto raw = bytes(path);
    const auto manifest = nlohmann::json::parse(raw.begin(), raw.end());
    const auto& document = manifest.at("attention_cache").at(std::to_string(layer));
    if (document.at("descriptor_words").get<int>() != 3 ||
        document.at("layout").get<std::string>() != "prefix")
      throw std::runtime_error("Unsupported mapped KV descriptor");
    const auto& encoding = document.at(decode ? "decode" : "prefill").at(cache);
    const auto capacity = document.at("capacity").get<uint32_t>();
    std::copy(FIELD(output, dimensions), FIELD(output, dimensions) + 4, dimensions.begin());
    dimensions[cache ? 2 : 3] = capacity;
    size_t elements = 1;
    for (auto value : dimensions) {
      if (!value || elements > ((1u << 30) - 1) / 2 / value)
        throw std::runtime_error("Mapped KV descriptor size overflow");
      elements *= value;
    }
    const float scale = encoding.at("scale").get<float>();
    const int32_t offset = encoding.at("offset").get<int32_t>();
    if (encoding.at("elements").get<size_t>() != elements ||
        !std::isfinite(scale) || scale <= 0 || offset > 0 || offset < -65535)
      throw std::runtime_error("Invalid mapped KV encoding");
    metadata = output;
    FIELD(metadata, dimensions) = dimensions.data();
    FIELD(metadata, rank) = 4;
    FIELD(metadata, quantizeParams).scaleOffsetEncoding.scale = scale;
    FIELD(metadata, quantizeParams).scaleOffsetEncoding.offset = offset;
    const auto ops = manifest.find("operators");
    const bool bundled_attention = ops == manifest.end() ||
        (ops->contains("qnn_custom_ops.attention_valid.default") &&
         ops->at("qnn_custom_ops.attention_valid.default").at("provider") ==
             moe::kBundledProvider);
    // Older manifests use the Qwen35 adapter's fixed 16 query heads.
    packed = graph.packed_kv16_supported && bundled_attention &&
        document.value("query_heads", 16) == 16 &&
        attention_cache::v79_packed_kv16_capacity(capacity) &&
        document.at("prefill") == document.at("decode");
    active = true;
    invalidate();
  }

  QuantizedCacheView view() const {
    auto result = qnn_cache_view(metadata, storage->data);
    if (packed) {
      result.dtype = CacheDType::PackedAffineUint16;
    }
    return result;
  }

  int packed_fd() const {
    return packed ? storage->fd : -1;
  }

  void invalidate() {
    if (epoch == std::numeric_limits<uint32_t>::max())
      throw std::runtime_error("Mapped KV generation exhausted");
    ++epoch;
  }

  void publish(Graph& graph, int input, bool exact) const {
    const auto logical_bytes = Graph::size(metadata);
    if (!active || !storage || logical_bytes > storage->size ||
        logical_bytes >= (1u << 30) ||
        Graph::elements(graph.inputs.at(input)) != 3 ||
        FIELD(graph.inputs.at(input), dataType) != QNN_DATATYPE_INT_32)
      throw std::runtime_error("Mapped KV storage is not ready");
    const int32_t descriptor[] = {
        storage->fd | (packed ? attention_cache::packed_kv16_fd_flag : 0),
        int32_t(logical_bytes) | (exact ? int32_t(1u << 30) : 0),
        int32_t(epoch)};
    memcpy(graph.input(input), descriptor, sizeof(descriptor));
  }
};
