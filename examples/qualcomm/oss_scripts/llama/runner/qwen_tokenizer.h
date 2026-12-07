/*
 * This file is part of LuxiInfer.
 * Copyright (c) 2026 深圳陆兮科技有限公司 (LuxiTech Co., Ltd.)
 * SPDX-License-Identifier: LicenseRef-LuxiTech-NC
 *
 * See LICENSES/LicenseRef-LuxiTech-NC.txt for the full terms.
 * Commercial use requires a separate written license: https://www.luxitech.cn/
 */

#pragma once

#include <memory>
#include <string>

#include <pytorch/tokenizers/tokenizer.h>

namespace example {

// Returns nullptr for tokenizers that need the runner's standard loader.
std::unique_ptr<tokenizers::Tokenizer> load_qwen_prompt_tokenizer(
    const std::string& path);

} // namespace example
