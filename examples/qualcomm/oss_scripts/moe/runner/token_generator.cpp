/*
 * This file is part of LuxiInfer.
 * Copyright (c) 2026 深圳陆兮科技有限公司 (LuxiTech Co., Ltd.)
 * SPDX-License-Identifier: LicenseRef-LuxiTech-NC
 *
 * See LICENSES/LicenseRef-LuxiTech-NC.txt for the full terms.
 * Commercial use requires a separate written license: https://www.luxitech.cn/
 */

#include <executorch/runtime/backend/interface.h>
#include <executorch/extension/module/module.h>
#include <executorch/extension/tensor/tensor_ptr.h>
#include <executorch/runtime/platform/runtime.h>
#include "decode/decoder_state.h"
#include "decode_api.h"
#include "model_method.h"

namespace moe::decode {

using namespace executorch::runtime;
std::string model_root;
std::unique_ptr<DecodeSession> session;

void clear_decode_stage_data() {
  // A resident prefill plan can own other entries in the same binary map.
  const auto prefix = model_root + "/";
  for (auto it = embedded_binaries.lower_bound(prefix);
       it != embedded_binaries.end() &&
       it->first.compare(0, prefix.size(), prefix) == 0;)
    it = embedded_binaries.erase(it);
  cache_encoding.clear();
  for (auto& order : layer_io)
    order.clear();
}

struct Stage {
  uint32_t kind, layer;
};

// 解析自定义 PTE 的 122 阶段计划；融合 Attention/Router binary 可以覆盖基础图。
// 所有层共用一个 DecodeSession，QNN context/state 和专家缓存跨 token 保留。
class DecodeBackend final : public BackendInterface {
 public:
  bool is_available() const override {
    return true;
  }

  Result<DelegateHandle*> init(
      BackendInitContext&,
      FreeableBuffer* processed,
      ArrayRef<CompileSpec>) const override {
    try {
      if (processed->size() < 128)
        return Error::DelegateInvalidCompatibility;
      auto* p = static_cast<const uint8_t*>(processed->data());
      uint32_t version, kind, layer;
      uint64_t size, aux_offset, aux_size;
      if (memcmp(p, "Q36DECO1", 8))
        return Error::DelegateInvalidCompatibility;
      memcpy(&version, p + 8, 4);
      memcpy(&kind, p + 12, 4);
      memcpy(&layer, p + 16, 4);
      memcpy(&size, p + 24, 8);
      memcpy(&aux_offset, p + 32, 8);
      memcpy(&aux_size, p + 40, 8);
      if ((version != 1 && !(version == 3 && getenv("SHARED_MODEL_ROOT"))) ||
          kind > 4 || layer >= 40 || size > processed->size() - 128 ||
          (aux_size &&
           (aux_offset > processed->size() ||
            aux_size > processed->size() - aux_offset)))
        return Error::DelegateInvalidCompatibility;
      if (kind == 0) {
        if (aux_size)
          return Error::DelegateInvalidCompatibility;
        auto current = bytes(model_root + "/cache-encoding.bin");
        try {
          validate_cache_encoding_payload(current, p + 128, size);
        } catch (const std::exception& error) {
          fprintf(stderr, "backend cache compatibility: %s\n", error.what());
          return Error::DelegateInvalidCompatibility;
        }
        cache_encoding = std::move(current);
        return static_cast<DelegateHandle*>(new Stage{kind, layer});
      }
      if (version == 3) {
        if (kind == 1) {
          if (size || aux_size < 8 || aux_size % 4)
            return Error::DelegateInvalidCompatibility;
          layer_io[layer].resize(aux_size / 4);
          memcpy(layer_io[layer].data(), p + aux_offset, aux_size);
        } else if (size || aux_size)
          return Error::DelegateInvalidCompatibility;
        return static_cast<DelegateHandle*>(new Stage{kind, layer});
      }
      const auto base = model_root + "/layer" + std::to_string(layer);
      if (kind == 1) {
        if (!size || aux_size < 8 || aux_size % 4)
          return Error::DelegateInvalidCompatibility;
        if (!ModelMethodLoader::model().is_linear(layer)) {
          auto io = bytes(base + "/io.bin");
          if (io.size() < 8 || io.size() % 4)
            return Error::DelegateInvalidCompatibility;
          layer_io[layer].resize(io.size() / 4);
          memcpy(layer_io[layer].data(), io.data(), io.size());
        } else {
          embedded_binaries[base + "/attention.bin"] = {p + 128, size};
          layer_io[layer].resize(aux_size / 4);
          memcpy(layer_io[layer].data(), p + aux_offset, aux_size);
        }
      } else if (kind == 2) {
        if (!size)
          return Error::DelegateInvalidCompatibility;
        embedded_binaries[base + "/moe-front.bin"] = {p + 128, size};
      } else if (kind == 4) {
        if (!size)
          return Error::DelegateInvalidCompatibility;
        embedded_binaries[model_root + "/head.bin"] = {p + 128, size};
      }
      return static_cast<DelegateHandle*>(new Stage{kind, layer});
    } catch (const std::exception& e) {
      fprintf(stderr, "backend init: %s\n", e.what());
      return Error::Internal;
    }
  }

  Error execute(
      BackendExecutionContext&,
      DelegateHandle* handle,
      Span<EValue*> args) const override {
    try {
      if (!session)
        throw std::runtime_error("decode session not initialized");
      auto stage = *static_cast<Stage*>(handle);
      const size_t counts[] = {3, 3, 4, 6, 2};
      if (args.size() != counts[stage.kind])
        throw std::runtime_error("stage arguments");
      auto input = [&](int i) {
        return args[i]->toTensor().const_data_ptr<float>();
      };
      auto output = [&](int i) {
        return args[i]->toTensor().mutable_data_ptr<float>();
      };
      switch (stage.kind) {
        case 0:
          session->embed(
              args[0]->toTensor().const_data_ptr<int64_t>(),
              args[1]->toTensor().const_data_ptr<int64_t>()[0],
              output(2));
          break;
        case 1:
          session->attend(stage.layer, input(0), output(1), output(2));
          break;
        case 2:
          session->route(
              stage.layer,
              input(0),
              args[1]->toTensor().mutable_data_ptr<int32_t>(),
              output(2),
              output(3));
          break;
        case 3:
          session->experts(
              stage.layer,
              input(0),
              args[1]->toTensor().const_data_ptr<int32_t>(),
              input(2),
              input(3),
              input(4),
              output(5));
          break;
        case 4:
          session->project(input(0), output(1));
          break;
      }
      return Error::Ok;
    } catch (const std::exception& e) {
      fprintf(stderr, "stage execute: %s\n", e.what());
      return Error::Internal;
    }
  }

  void destroy(DelegateHandle* handle) const override {
    delete static_cast<Stage*>(handle);
  }
};

static DecodeBackend backend_instance;
static Backend backend{"Qwen36DecodeStage", &backend_instance};
static auto registered = register_backend(backend);

} // namespace moe::decode
