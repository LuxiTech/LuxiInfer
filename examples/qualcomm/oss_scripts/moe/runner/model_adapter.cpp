/*
 * This file is part of LuxiInfer.
 * Copyright (c) 2026 深圳陆兮科技有限公司 (LuxiTech Co., Ltd.)
 * SPDX-License-Identifier: LicenseRef-LuxiTech-NC
 *
 * See LICENSES/LicenseRef-LuxiTech-NC.txt for the full terms.
 * Commercial use requires a separate written license: https://www.luxitech.cn/
 */

#include "model_adapter.h"
#include <cstdlib>
#include "model_package.h"

namespace moe {
std::string ModelInfo::stop_ids_csv() const {
  std::string result;
  for (auto id : stop_tokens) {
    if (!result.empty())
      result += ',';
    result += std::to_string(id);
  }
  return result;
}

std::shared_ptr<const ModelAdapter> session_model_adapter() {
  const char* root = getenv("SHARED_MODEL_ROOT");
  const char* model = getenv("CHAT_ROPE_ROOT");
  const auto descriptor =
      model ? read_model_descriptor(model) : ModelDescriptor{};
  if (descriptor.backend != "qwen35" || descriptor.backend_version != 1)
    throw std::invalid_argument(
        "Unsupported backend for the built-in Qwen model adapter");
  return make_qwen35_adapter(root ? root : "", descriptor.chat);
}
} // namespace moe
