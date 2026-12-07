/*
 * This file is part of LuxiInfer.
 * Copyright (c) 2026 深圳陆兮科技有限公司 (LuxiTech Co., Ltd.)
 * SPDX-License-Identifier: LicenseRef-LuxiTech-NC
 *
 * See LICENSES/LicenseRef-LuxiTech-NC.txt for the full terms.
 * Commercial use requires a separate written license: https://www.luxitech.cn/
 */

#include <dlfcn.h>
#include <nlohmann/json.hpp>
#include <algorithm>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <map>
#include <regex>
#include <stdexcept>
#include <string>
#include <vector>
#include "../runner/cache_encoding.h"
#include "../runner/qnn/qnn_cache.h"
#include "../runner/qwen35_layer_types.h"
#include "../runner/qwen35_graph_ports.h"
#include "System/QnnSystemInterface.h"

#define FIELD(t, f) ((t).version == QNN_TENSOR_VERSION_1 ? (t).v1.f : (t).v2.f)

static void check(Qnn_ErrorHandle_t code) {
  if (code)
    throw std::runtime_error("QnnSystem error " + std::to_string(code));
}

static std::vector<char> read(const std::string& path) {
  std::ifstream file(path, std::ios::binary | std::ios::ate);
  if (!file)
    throw std::runtime_error("open " + path);
  std::vector<char> data(file.tellg());
  file.seekg(0);
  file.read(data.data(), data.size());
  if (!file)
    throw std::runtime_error("read " + path);
  return data;
}

int main(int argc, char** argv) try {
  if (argc != 4 && argc != 5)
    throw std::runtime_error(
        "cache_metadata SDK SHARED_EXPORT OUTPUT [GROUPS]");
  std::map<int, std::filesystem::path> directories;
  const std::regex group_name("group(0|[1-9][0-9]*)");
  for (const auto& entry : std::filesystem::directory_iterator(argv[2])) {
    std::smatch match;
    const auto name = entry.path().filename().string();
    if (entry.is_directory() && std::regex_match(name, match, group_name))
      directories.emplace(std::stoi(match[1]), entry.path());
  }
  const int groups = argc == 5 ? std::stoi(argv[4]) : directories.size();
  if (groups < 1 || static_cast<size_t>(groups) > directories.size())
    throw std::runtime_error("Requested cache metadata groups are unavailable");
  void* library = dlopen(
      (std::string(argv[1]) + "/lib/x86_64-linux-clang/libQnnSystem.so")
          .c_str(),
      RTLD_NOW);
  if (!library)
    throw std::runtime_error(dlerror());
  auto providers_fn = reinterpret_cast<Qnn_ErrorHandle_t (*)(
      const QnnSystemInterface_t***, uint32_t*)>(
      dlsym(library, "QnnSystemInterface_getProviders"));
  if (!providers_fn)
    throw std::runtime_error("system provider symbol");
  const QnnSystemInterface_t** providers = nullptr;
  uint32_t count = 0;
  check(providers_fn(&providers, &count));
  if (!count)
    throw std::runtime_error("system provider missing");
  auto system = providers[0]->QNN_SYSTEM_INTERFACE_VER_NAME;
  moe::Qwen35LayerTypes layer_types;
  std::map<int, CacheEncoding> encodings;
  int processed = 0;
  for (const auto& [group, path] : directories) {
    if (++processed > groups)
      break;
    const auto root = path.string();
    nlohmann::json manifest = nlohmann::json::object();
    std::vector<int> layers;
    if (std::filesystem::exists(path / "GRAPHS.json")) {
      const auto raw = read(root + "/GRAPHS.json");
      manifest = nlohmann::json::parse(raw.begin(), raw.end());
      layers = manifest.at("layers").get<std::vector<int>>();
    } else {
      // Old graph-only deployments used consecutive four-layer groups.
      if (group >= 10)
        throw std::runtime_error("Missing layer manifest in " + root);
      for (int i = 0; i < 4; ++i)
        layers.push_back(group * 4 + i);
    }
    layer_types.add_group(manifest);
    const auto binary = read(root + "/context0.bin");
    QnnSystemContext_Handle_t context = nullptr;
    check(system.systemContextCreate(&context));
    const QnnSystemContext_BinaryInfo_t* info = nullptr;
    Qnn_ContextBinarySize_t size = 0;
    check(system.systemContextGetBinaryInfo(
        context,
        const_cast<char*>(binary.data()),
        binary.size(),
        &info,
        &size));
    auto* graphs = info->version == 1 ? info->contextBinaryInfoV1.graphs
        : info->version == 2          ? info->contextBinaryInfoV2.graphs
                                      : info->contextBinaryInfoV3.graphs;
    const auto graph_count = info->version == 1
        ? info->contextBinaryInfoV1.numGraphs
        : info->version == 2 ? info->contextBinaryInfoV2.numGraphs
                             : info->contextBinaryInfoV3.numGraphs;
    for (int layer : layers) {
      if (layer < 0 || layer >= 40 || encodings.count(layer * 2))
        throw std::runtime_error("Invalid or duplicate cache layer in " + root);
      const bool linear = layer_types.is_linear(layer);
      const auto name = "layer" + std::to_string(layer) + "_prefill_attention";
      const QnnSystemContext_GraphInfoV1_t* selected = nullptr;
      for (unsigned index = 0; index < graph_count; index++)
        if (name == graphs[index].graphInfoV1.graphName)
          selected = &graphs[index].graphInfoV1;
      if (!selected)
        throw std::runtime_error("missing graph " + name);
      std::optional<GraphPorts> ports;
      if (manifest.contains("graphs") && manifest.at("graphs").contains(name)) {
        const auto& method = manifest.at("graphs").at(name);
        if (method.contains("ports"))
          ports = moe::read_qwen_graph_ports(
              path,
              name,
              method.at("ports"),
              linear,
              manifest.value("prefill_valid_length", false));
      }
      const auto order_bytes = read(root + "/" + name + ".io");
      if (order_bytes.size() < 8 || order_bytes.size() % sizeof(uint32_t))
        throw std::runtime_error("short IO order");
      std::vector<uint32_t> order(order_bytes.size() / sizeof(uint32_t));
      std::memcpy(order.data(), order_bytes.data(), order_bytes.size());
      if (order[0] != selected->numGraphInputs ||
          order[1] != selected->numGraphOutputs ||
          order.size() != 2ULL + order[0] + order[1] ||
          (linear ? (order[0] != 3 && order[0] != 4) : order[0] != 6) ||
          (!ports && order[1] != 4))
        throw std::runtime_error(
            "Cache graph IO disagrees with layer type for " + name);
      for (int cache = 0; cache < 2; cache++) {
        const auto semantic = (linear ? 1 : 4) + cache;
        const auto argument =
            ports ? ports->inputs.at(semantic).argument : order[2 + semantic];
        const auto prefix = "input_" + std::to_string(argument) + "_";
        bool found = false;
        for (unsigned index = 0; index < selected->numGraphInputs; index++) {
          const auto& t = selected->graphInputs[index];
          if (std::string(FIELD(t, name)).rfind(prefix, 0))
            continue;
          if (!linear && FIELD(t, dataType) == QNN_DATATYPE_INT_32) {
            const auto& record = manifest.at("attention_cache")
                                     .at(std::to_string(layer))
                                     .at("prefill")
                                     .at(cache);
            encodings[layer * 2 + cache] = {
                record.at("scale").get<float>(),
                record.at("offset").get<int32_t>(),
                record.at("elements").get<uint64_t>()};
            found = true;
            break;
          }
          const auto view = qnn_cache_view(t, nullptr);
          uint64_t elements = 1;
          for (unsigned dim = 0; dim < FIELD(t, rank); dim++)
            elements *= FIELD(t, dimensions)[dim];
          if (!linear) {
            // Handoff stores the complete history, including the current AR128
            // block.
            if (FIELD(t, rank) != 4)
              throw std::runtime_error("KV cache must have four dimensions");
            const auto history = FIELD(t, dimensions)[cache ? 2 : 3];
            if (!history)
              throw std::runtime_error("empty KV history");
            elements += elements / history * 128;
          }
          encodings[layer * 2 + cache] = {
              view.scale, view.offset, elements};
          found = true;
          break;
        }
        if (!found)
          throw std::runtime_error("missing cache input " + prefix);
      }
    }
    check(system.systemContextFree(context));
  }
  if (argc == 4) {
    layer_types.validate();
    if (encodings.size() != 80)
      throw std::runtime_error("Incomplete Qwen cache metadata");
  }
  if (encodings.empty() ||
      encodings.rbegin()->first + 1 != int(encodings.size()))
    throw std::runtime_error(
        "Cache metadata requires a contiguous layer prefix");
  std::ofstream output(argv[3], std::ios::binary);
  output.write("Q36CACHE", 8);
  const uint32_t header[] = {1, uint32_t(encodings.size() / 2)};
  output.write(reinterpret_cast<const char*>(header), sizeof(header));
  for (const auto& [index, encoding] : encodings) {
    output.write(reinterpret_cast<const char*>(&encoding.scale), 4);
    output.write(reinterpret_cast<const char*>(&encoding.offset), 4);
    output.write(reinterpret_cast<const char*>(&encoding.elements), 8);
  }
  if (!output)
    throw std::runtime_error("write cache metadata");
  printf(
      "CACHE_ENCODINGS_READY layers=%zu tensors=%zu\n",
      encodings.size() / 2,
      encodings.size());
  return 0;
} catch (const std::exception& error) {
  fprintf(stderr, "%s\n", error.what());
  return 1;
}
