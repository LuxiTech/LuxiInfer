/*
 * This file is part of LuxiInfer.
 * Copyright (c) 2026 深圳陆兮科技有限公司 (LuxiTech Co., Ltd.)
 * SPDX-License-Identifier: LicenseRef-LuxiTech-NC
 *
 * See LICENSES/LicenseRef-LuxiTech-NC.txt for the full terms.
 * Commercial use requires a separate written license: https://www.luxitech.cn/
 */

#pragma once

#include <executorch/extension/module/module.h>
#include <stdexcept>
#include <utility>
#include "model_adapter.h"

namespace moe {
// ExecuTorch initializes the stage delegates synchronously inside load_method,
// before the prefill or decode session and its graph objects exist.
class ModelMethodLoader {
 public:
  static executorch::runtime::Error load(
      executorch::extension::Module& module,
      const char* method,
      const ModelAdapter& model) {
    ModelMethodLoader scope(model);
    return module.load_method(method);
  }

  static const ModelAdapter& model() {
    if (!current_)
      throw std::logic_error("Missing model during MoE stage initialization");
    return *current_;
  }

 private:
  explicit ModelMethodLoader(const ModelAdapter& model)
      : previous_(std::exchange(current_, &model)) {}
  ~ModelMethodLoader() {
    current_ = previous_;
  }
  inline static thread_local const ModelAdapter* current_ = nullptr;
  const ModelAdapter* previous_;
};
} // namespace moe
