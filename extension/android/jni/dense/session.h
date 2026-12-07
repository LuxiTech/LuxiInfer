/*
 * This file is part of LuxiInfer.
 * Copyright (c) 2026 深圳陆兮科技有限公司 (LuxiTech Co., Ltd.)
 * SPDX-License-Identifier: LicenseRef-LuxiTech-NC
 *
 * See LICENSES/LicenseRef-LuxiTech-NC.txt for the full terms.
 * Commercial use requires a separate written license: https://www.luxitech.cn/
 */

#pragma once

#include <functional>
#include <memory>
#include <string>

namespace example {
class QNNMultimodalRunner;
}

namespace executorch::android::dense {

struct Config {
  std::string decoder, embedding, encoder, tokenizer, libraries, system;
  int context_length = 0;
  int image_height = 448;
  int image_width = 448;
  float repetition_penalty = 1.0f;
  int repeat_last_n = 256;
};

class Session {
 public:
  explicit Session(Config config);
  ~Session();
  void prepare();
  std::string generate(
      const std::string& prompt,
      const std::string& image,
      int count,
      float temperature,
      bool thinking,
      const std::function<void(const std::string&)>& callback);
  void stop();
  void reset();

 private:
  Config config_;
  std::unique_ptr<example::QNNMultimodalRunner> runner_;
  bool started_ = false;
  bool ended_with_eos_ = false;
};

} // namespace executorch::android::dense
