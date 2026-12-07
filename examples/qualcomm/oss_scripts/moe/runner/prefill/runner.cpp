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
#include <executorch/runtime/core/exec_aten/util/tensor_util.h>
#include <cmath>
#include "prefill_session.h"
#include "vision_encoder.h"
#include "../prefill_api.h"
#include "../infer_api.h"
#include "../prefill_schedule.h"
#include "../model_method.h"
#include "../qnn/shared/graph_binding.h"
#include "../qnn/phase_memory.h"
#include "../qnn/qnn_cache.h"
#include "../chat/chat.h"
#include "program.h"
#include "../workspace.h"

using namespace executorch::runtime;
static std::string model_root;
// The registered ExecuTorch delegate borrows the active program.
static PrefillSession* session = nullptr;

std::shared_ptr<Buffer> moe::prefill_state_buffer(
    int layer,
    int cache,
    bool output,
    const Qnn_Tensor_t& target,
    bool packed_kv16) {
  if (!session || layer < 0 || layer >= int(session->attention.size()) ||
      cache < 0 || cache >= 2)
    return nullptr;
  auto& owner = *session->attention[layer];
  auto& graph = owner.graph;
  const int index = output ? owner.output[cache + 2] : owner.cache_input[cache];
  const auto& tensor = output ? graph.outputs[index] : owner.cache_tensor(cache);
  if (owner.mapped[cache].active) {
    if (output || owner.mapped[cache].packed != packed_kv16 ||
        !Graph::same_encoding_and_layout(tensor, target)) {
      return nullptr;
    }
    return owner.mapped[cache].storage;
  }
  if (packed_kv16) {
    return nullptr;
  }
  if (!owner.linear) {
    const char* append = getenv("KV_APPEND_ONLY");
    if (output || !append || std::string(append) != "1" ||
        !owner.handoff_cache[cache].empty() ||
        FIELD(tensor, dataType) != QNN_DATATYPE_UFIXED_POINT_16 ||
        FIELD(target, dataType) != QNN_DATATYPE_UFIXED_POINT_16 ||
        FIELD(tensor, dataFormat) != QNN_TENSOR_DATA_FORMAT_FLAT_BUFFER ||
        FIELD(target, dataFormat) != QNN_TENSOR_DATA_FORMAT_FLAT_BUFFER ||
        FIELD(tensor, rank) != 4 || FIELD(target, rank) != 4)
      return nullptr;
    const auto* from = FIELD(tensor, dimensions);
    const auto* to = FIELD(target, dimensions);
    const int axis = cache ? 2 : 3;
    for (int i = 0; i < 4; ++i)
      if (i == axis ? from[i] != to[i] + 1 : from[i] != to[i])
        return nullptr;
    if (from[0] != 1 || from[1] != 2 || from[cache ? 3 : 2] != 256)
      return nullptr;
    const auto a = qnn_cache_view(tensor, nullptr);
    const auto b = qnn_cache_view(target, nullptr);
    if (a.scale != b.scale || a.offset != b.offset || a.dtype != b.dtype)
      return nullptr;
    return graph.inbuf[index];
  }
  if (!Graph::same_encoding_and_layout(tensor, target))
    return nullptr;
  return output ? graph.outbuf[index] : graph.inbuf[index];
}

QuantizedCacheView moe::prefill_resident_cache(int layer, int cache) {
  if (!session || layer < 0 ||
      layer >= int(session->attention.size()) || cache < 0 || cache >= 2)
    return {};
  auto& owner = *session->attention[layer];
  if (owner.linear)
    return qnn_cache_view(owner.cache_tensor(cache), owner.cache_data(cache));
  return owner.mapped[cache].packed ? owner.mapped[cache].view()
                                    : QuantizedCacheView{};
}

std::shared_ptr<Buffer> moe::prefill_head_buffer(
    bool output, const Qnn_Tensor_t& target) {
  if (!session || !session->head)
    return nullptr;
  auto& graph = *session->head;
  const int index = graph.index(!output, 0);
  const auto& tensor = output ? graph.outputs[index] : graph.inputs[index];
  if (!Graph::same_encoding_and_layout(tensor, target))
    return nullptr;
  return output ? graph.outbuf[index] : graph.inbuf[index];
}


static bool dynamic_sequence = false;

void qwen35_prefill_append(
    const int64_t* tokens,
    size_t count,
    const float* features,
    size_t feature_count,
    const float* cos,
    const float* sin,
    size_t table_count,
    Qwen35SessionState& state,
    float* logits,
    const std::function<bool()>& stopped) {
  if (!session)
    throw std::runtime_error("prefill session is not resident");
  session->append(
      tokens,
      count,
      features,
      feature_count,
      cos,
      sin,
      table_count,
      state,
      logits,
      stopped);
}

struct Stage {
  uint32_t kind, layer, plan_tokens;
  bool dynamic = false;
};

// PTE 只描述 122 个阶段：embedding、40×(Attention/Router/Native)、head。
// delegate binary 在 init 阶段借用 PTE 内存，执行阶段由同一个 PrefillSession
// 调度。
class PrefillBackend final : public BackendInterface {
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
      uint32_t version, kind, layer, plan_tokens;
      uint64_t size, aux_offset, aux_size;
      if (memcmp(p, "Q36PREF1", 8))
        return Error::DelegateInvalidCompatibility;
      memcpy(&version, p + 8, 4);
      memcpy(&kind, p + 12, 4);
      memcpy(&layer, p + 16, 4);
      memcpy(&plan_tokens, p + 20, 4);
      memcpy(&size, p + 24, 8);
      memcpy(&aux_offset, p + 32, 8);
      memcpy(&aux_size, p + 40, 8);
      if (!((version == 1 && plan_tokens == 0) ||
            ((version == 3 || version == 4) && getenv("SHARED_MODEL_ROOT") &&
             plan_tokens >= 128 && plan_tokens <= 1024 &&
             plan_tokens % 128 == 0) ||
            (version == 2 && plan_tokens > 128 && plan_tokens <= 1024 &&
             plan_tokens % 128 == 0)) ||
          kind > 4 || layer >= 40 || size > processed->size() - 128 ||
          (aux_size &&
           (aux_offset > processed->size() ||
            aux_size > processed->size() - aux_offset)))
        return Error::DelegateInvalidCompatibility;
      if (version == 3 || version == 4) {
        if (size || aux_size)
          return Error::DelegateInvalidCompatibility;
        if (kind == 0)
          dynamic_sequence = version == 4;
        return static_cast<DelegateHandle*>(
            new Stage{kind, layer, plan_tokens, version == 4});
      }
      std::string base = model_root + "/layer" + std::to_string(layer);
      if (kind == 1) {
        if (!size)
          return Error::DelegateInvalidCompatibility;
        const bool linear = moe::ModelMethodLoader::model().is_linear(layer);
        auto path =
            !linear ? model_root + "/cold/layer" + std::to_string(layer) : base;
        embedded_binaries[path + "/forward_0.bin"] = {p + 128, size};
        if (!linear) {
          if (!aux_size)
            return Error::DelegateInvalidCompatibility;
          embedded_binaries[base + "/forward_0.bin"] = {
              p + aux_offset, aux_size};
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
      return static_cast<DelegateHandle*>(
          new Stage{kind, layer, version == 1 ? 128 : plan_tokens});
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
        throw std::runtime_error("prefill session not initialized");
      auto stage = *static_cast<Stage*>(handle);
      if (uint32_t(session->sequence_tokens) > stage.plan_tokens)
        throw std::runtime_error("prefill stage sequence length mismatch");
      const size_t counts[] = {2, 3, 4, 6, 2};
      if (args.size() != counts[stage.kind])
        throw std::runtime_error("stage arguments");
      if (stage.dynamic && stage.kind != 4) {
        const size_t first_output[] = {1, 1, 1, 5};
        for (size_t i = first_output[stage.kind]; i < args.size(); ++i) {
          auto& tensor = args[i]->toTensor();
          std::vector<executorch::aten::SizesType> sizes(
              tensor.sizes().begin(), tensor.sizes().end());
          sizes[1] = session->sequence_tokens;
          if (resize_tensor(tensor, {sizes.data(), sizes.size()}) != Error::Ok)
            throw std::runtime_error(
                "prefill workspace exceeds its token bound");
        }
      }
      auto input = [&](int i) {
        return args[i]->toTensor().const_data_ptr<float>();
      };
      auto output = [&](int i) {
        return args[i]->toTensor().mutable_data_ptr<float>();
      };
      const int chunks = session->sequence_tokens / 128;
      if (session->stop_requested && *session->stop_requested &&
          (*session->stop_requested)())
        throw std::runtime_error("prefill interrupted; reset required");
      if (stage.kind == 3 &&
          prefill_expert_batch_tokens(
              session->sequence_tokens, bool(session->layer_memo)) > 128) {
        session->chunk_start = session->sequence_start;
        session->experts(
            stage.layer,
            input(0),
            args[1]->toTensor().const_data_ptr<int32_t>(),
            input(2),
            input(3),
            input(4),
            output(5),
            session->sequence_tokens);
        return Error::Ok;
      }
      for (int chunk = 0; chunk < chunks; chunk++) {
        if (session->stop_requested && *session->stop_requested &&
            (*session->stop_requested)())
          throw std::runtime_error("prefill interrupted; reset required");
        session->chunk_start = session->sequence_start + chunk * 128;
        session->valid_tokens =
            std::min(128, session->sequence_valid_tokens - chunk * 128);
        const size_t hidden_offset = size_t(chunk) * 128 * 2048;
        const size_t route_offset = size_t(chunk) * 128 * 8;
        switch (stage.kind) {
          case 0:
            session->embed(
                args[0]->toTensor().const_data_ptr<int64_t>() + chunk * 128,
                output(1) + hidden_offset);
            break;
          case 1:
            session->attend(
                stage.layer,
                input(0) + hidden_offset,
                output(1) + hidden_offset,
                output(2) + hidden_offset);
            if (chunks > 1)
              session->attention[stage.layer]->feedback();
            break;
          case 2:
            session->route(
                stage.layer,
                input(0) + hidden_offset,
                args[1]->toTensor().mutable_data_ptr<int32_t>() + route_offset,
                output(2) + route_offset,
                output(3) + hidden_offset);
            break;
          case 3:
            session->experts(
                stage.layer,
                input(0) + hidden_offset,
                args[1]->toTensor().const_data_ptr<int32_t>() + route_offset,
                input(2) + route_offset,
                input(3) + hidden_offset,
                input(4) + hidden_offset,
                output(5) + hidden_offset);
            break;
          case 4:
            if (chunk + 1 == chunks)
              session->project(input(0) + hidden_offset, output(1));
            break;
        }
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

static PrefillBackend backend_instance;
static Backend backend{"Qwen36PrefillStage", &backend_instance};
static auto registered = register_backend(backend);

moe::PrefillProgram::PrefillProgram() = default;

moe::PrefillProgram::~PrefillProgram() {
  session = nullptr;
  owner_.reset();
  embedded_binaries.clear();
}

VisionEncoder* moe::PrefillProgram::load(
    const std::string& root,
    std::shared_ptr<const ModelAdapter> adapter) {
  runtime_init();
  model_root = root;
  const auto setup = Clock::now();
  dynamic_sequence = false;
  module_ = std::make_unique<executorch::extension::Module>(
      getenv("CHAT_PREFILL_PLAN") ? std::string(getenv("CHAT_PREFILL_PLAN"))
                                  : model_root + "/prefill.pte",
      executorch::extension::Module::LoadMode::Mmap);
  auto error = ModelMethodLoader::load(*module_, "prefill_forward", *adapter);
  if (error != Error::Ok)
    throw std::runtime_error("PTE load_method " + std::to_string(int(error)));
  if (!getenv("SHARED_MODEL_ROOT")) {
    if (!embedded_binaries.count(model_root + "/head.bin"))
      throw std::runtime_error("missing embedded prefill head");
    for (int layer = 0; layer < adapter->info().layers; ++layer) {
      const auto suffix = "/layer" + std::to_string(layer);
      if (!embedded_binaries.count(model_root + suffix + "/forward_0.bin") ||
          !embedded_binaries.count(model_root + suffix + "/moe-front.bin") ||
          (!adapter->is_linear(layer) &&
           !embedded_binaries.count(
               model_root + "/cold" + suffix + "/forward_0.bin")))
        throw std::runtime_error(
            "missing embedded prefill graphs for layer " +
            std::to_string(layer));
    }
  }
  auto meta = module_->method_meta("prefill_forward");
  if (!meta.ok())
    throw std::runtime_error("prefill method metadata");
  auto input_meta = meta->input_tensor_meta(0);
  if (!input_meta.ok() || input_meta->sizes().size() != 2 ||
      input_meta->sizes()[0] != 1)
    throw std::runtime_error("prefill input dimensions");
  prompt_tokens_ =
      getenv("PREFILL_TOKENS") ? atoi(getenv("PREFILL_TOKENS")) : 128;
  const int workspace_tokens = input_meta->sizes()[1];
  plan_tokens_ = workspace_tokens;
  owner_ = std::make_unique<PrefillSession>(
      model_root, plan_tokens_, std::move(adapter));
  session = owner_.get();
  session->prefill_module = module_.get();
  session->dynamic_plan = dynamic_sequence;
  setup_ms_ = elapsed(setup);
  session->reset();
  return session->vision.get();
}

moe::PrefillResult moe::PrefillProgram::prepare_handoff(
    bool preload,
    std::vector<float> image_features,
    Workspace* workspace) {
  const int prompt_tokens = prompt_tokens_, plan_tokens = plan_tokens_;
  PrefillResult handoff{};
  const char* decode_root = getenv("HANDOFF_DECODE_ROOT");
  const auto save_cache = [&](int layer, int c, const std::string& prefix) {
    auto& attention = *session->attention[layer];
    if (!decode_root || !prefill_resident_cache(layer, c).data) {
      if (workspace)
        workspace->prepare_cache_file(layer, c);
      attention.save_cache(
          prefix + "layer" + std::to_string(layer) + "-cache" +
              std::to_string(c) + ".u16",
          c);
    }
  };
  const int valid_tokens = getenv("PREFILL_VALID_TOKENS")
      ? atoi(getenv("PREFILL_VALID_TOKENS"))
      : prompt_tokens;
  if (!preload && (valid_tokens < 1 || valid_tokens > session->logical_capacity ||
      valid_tokens > prompt_tokens || prompt_tokens - valid_tokens >= 128))
    throw std::runtime_error("invalid prefill padding length");
  if (prompt_tokens < 128 || prompt_tokens > session->prefill_window ||
      prompt_tokens % 128 || plan_tokens < 128 || plan_tokens > 1024 ||
      plan_tokens % 128)
    throw std::runtime_error(
        "prefill sequence exceeds the compiled KV history or plan alignment");
  auto data = preload ? std::vector<uint8_t>{} : bytes(model_root + "/tokens.i64");
  if (!preload && data.size() != size_t(prompt_tokens) * 8)
    throw std::runtime_error("token input size");
  printf(
      "PTE_READY layers=40 ar_len=128 prompt_tokens=%d chunks=%d plan_calls=122 embedded_qnn_contexts=%d expert_slots=%zu expert_buffer_bytes=%zu rpc_buffer_bytes=%llu peak_rpc_buffer_bytes=%llu setup_ms=%.6f context_creates=%llu memory_registers=%llu hot=0\n",
      prompt_tokens,
      prompt_tokens / 128,
      getenv("SHARED_MODEL_ROOT") ? 0 : 81,
      session->expert_slots.size() * session->capacity,
      session->expert_slots.size() * session->expert_slots[0]->size,
      (unsigned long long)session->runtime.buffer_bytes,
      (unsigned long long)session->runtime.peak_buffer_bytes,
      setup_ms_,
      (unsigned long long)session->runtime.context_creates,
      (unsigned long long)session->runtime.memory_registers);
  session->image_features = std::move(image_features);

  double graph_total = 0;
  int native_total = 0;
  if (!preload)
    session->prepare_read_ahead(valid_tokens);
  const auto sequence_begin = Clock::now();
  const int chunks_per_plan = plan_tokens / 128;
  for (int chunk = 0; !preload && chunk < prompt_tokens / 128; chunk += chunks_per_plan) {
    const int active_tokens = std::min(plan_tokens, valid_tokens - chunk * 128);
    const int window_chunks = (active_tokens + 127) / 128;
    auto& rt = session->runtime;
    auto creates = rt.context_creates, frees = rt.context_frees,
         regs = rt.memory_registers, deregs = rt.memory_deregisters,
         allocs = rt.buffer_allocations, deallocs = rt.buffer_frees;
    auto t = Clock::now();
    auto result = session->execute_plan(
        reinterpret_cast<const int64_t*>(data.data()) + chunk * 128,
        active_tokens,
        chunk * 128);
    const double total_ms = elapsed(t);
    auto& m = session->metrics;
    if (m.calls[0] != window_chunks || m.calls[1] != 40 * window_chunks ||
        m.calls[2] != 40 * window_chunks || m.calls[3] != 40 * window_chunks ||
        m.calls[4] != 1 || m.assignments != active_tokens * 8 * 40 ||
        session->chunk_start != chunk * 128 + active_tokens)
      throw std::runtime_error("chunk task coverage");
    if (rt.context_creates != creates || rt.context_frees != frees ||
        rt.memory_registers != regs || rt.memory_deregisters != deregs ||
        rt.buffer_allocations != allocs || rt.buffer_frees != deallocs)
      throw std::runtime_error("changed runtime buffer/context lifetime");
    graph_total += total_ms;
    native_total += m.native_calls;
    if (chunk + window_chunks == prompt_tokens / 128) {
      if (session->image_cursor != session->image_features.size())
        throw std::runtime_error(
            "encoded image features were not fully consumed");
      handoff.finished = Clock::now();
      handoff.loop_ms = std::chrono::duration<double, std::milli>(
                            handoff.finished - sequence_begin).count();
      printf(
          "PREFILL_TOTAL tokens=%d chunks=%d graph_ms=%.6f loop_ms=%.6f tokens_per_second=%.6f native_calls=%d padded_tokens=%d\n",
          valid_tokens,
          prompt_tokens / 128,
          graph_total,
          handoff.loop_ms,
          1000 * valid_tokens / handoff.loop_ms,
          native_total,
          prompt_tokens);
      const auto& output = result[0].toTensor();
      const auto* scores = output.const_data_ptr<float>();
      if (!std::all_of(scores, scores + output.numel(), [](float value) {
            return std::isfinite(value);
          }))
        throw std::runtime_error("Nonfinite prefill logits");
      handoff.logits.assign(scores, scores + output.numel());
      for (int layer = 0; layer < 40; layer++)
        for (int c = 0; c < 2; c++)
          save_cache(layer, c, model_root + "/pte-0-");
    }
  }
  if (preload)
    for (int layer = 0; layer < 40; ++layer)
      for (int c = 0; c < 2; ++c)
        save_cache(layer, c, model_root + "/pte-0-");
  printf(
      "PREFILL_REUSE_TOTAL enabled=%d expert_buffers=%zu expert_slots=%d buffer_bytes=%zu weight_copy_bytes=0 extra_read_bytes=0\n",
      session->reuse,
      session->expert_slots.size(),
      session->capacity,
      session->expert_slots.size() * session->expert_slots[0]->size);
  if (decode_root) {
    if (!session->reuse)
      throw std::runtime_error("invalid direct reuse handoff");
    auto started = Clock::now();
    // Decode duplicates these borrowed DMA descriptors only as each layer is imported.
    ResidentExperts transfer{};
    memcpy(transfer.magic, "Q36DATA2", 8);
    transfer.stride = session->stride;
    transfer.data_offset = 4096;
    transfer.capacity = session->capacity;
    transfer.layers = 40;
    uint64_t total_bytes = 0;
    for (int layer = 0; layer < 40; layer++) {
      auto& buffer = *session->expert_slots[layer];
      auto& record = transfer.layer[layer];
      record.fd = buffer.fd;
      record.bytes = buffer.size;
      total_bytes += buffer.size;
      for (int slot = 0; slot < session->capacity; slot++) {
        const auto entry = session->caches[layer].entries[slot];
        if (entry.expert < -1 || (entry.expert == -1 && entry.stamp))
          throw std::runtime_error("invalid reuse seed");
        record.ids[slot] = entry.expert;
        record.stamps[slot] = entry.stamp;
      }
      record.fingerprint = residentFingerprint(
          static_cast<const uint8_t*>(buffer.data),
          transfer.stride,
          transfer.data_offset,
          transfer.capacity,
          record.ids);
      if (record.hot_mask)
        throw std::runtime_error("all-LRU cache forbids hot slots");
    }
    save(
        std::string(decode_root) + "/resident-handoff.bin",
        &transfer,
        sizeof(transfer));
    printf(
        "EXPERT_RESIDENT_EXPORT layers=40 experts=%d buffer_bytes=%llu metadata_bytes=%zu read_bytes=0 copy_bytes=0 export_ms=%.6f\n",
        40 * session->capacity,
        (unsigned long long)total_bytes,
        sizeof(transfer),
        elapsed(started));
  }
  if (decode_root) {
    const auto adsp = std::string(decode_root) + ";" + model_root +
        ";/odm/lib64/rfsa;/vendor/dsp/cdsp;/vendor/lib/rfsa/adsp;/dsp";
    setenv("ADSP_LIBRARY_PATH", adsp.c_str(), 1);
    if (!preload)
      session->prepare_decode();
    creates_ = session->runtime.context_creates;
    frees_ = session->runtime.context_frees;
    registrations_ = session->runtime.memory_registers;
    vision_context_ =
        session->vision ? session->vision->graph.context : nullptr;
  }
  return handoff;
}

void moe::PrefillProgram::verify_handoff(int result) const {
  if (session->runtime.context_creates != creates_ ||
      session->runtime.context_frees != frees_ ||
      session->runtime.memory_registers != registrations_ ||
      (session->vision && session->vision->graph.context != vision_context_))
    throw std::runtime_error("prefill/vision lifetime changed during decode");
  printf(
      "MODEL_RESIDENT retained_contexts=%llu vision_alive=%d context_frees_during_decode=0 decode_exit=%d\n",
      (unsigned long long)(session->runtime.live_contexts +
                           shared_context_count()),
      session->vision != nullptr,
      result);
}

extern "C" int et_infer_run_chat(int argc, char** argv) try {
  if (argc < 1 || !argv)
    throw std::invalid_argument("Invalid inference arguments");
  for (int i = 0; i < argc; ++i)
    if (!argv[i])
      throw std::invalid_argument("Null inference argument");
  return moe_chat::run_terminal(argc, argv);
} catch (const std::exception& error) {
  fprintf(stderr, "Inference failed: %s\n", error.what());
  return 1;
}
