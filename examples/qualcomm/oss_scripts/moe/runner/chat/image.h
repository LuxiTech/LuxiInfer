/*
 * This file is part of LuxiInfer.
 * Copyright (c) 2026 深圳陆兮科技有限公司 (LuxiTech Co., Ltd.)
 * SPDX-License-Identifier: LicenseRef-LuxiTech-NC
 *
 * See LICENSES/LicenseRef-LuxiTech-NC.txt for the full terms.
 * Commercial use requires a separate written license: https://www.luxitech.cn/
 */

#pragma once

#include <array>
#include <cstdint>
#include <string>
#include <vector>

struct VisionEncoder;

namespace moe_chat {
struct ImageLayout {
  int height, width, patch, merge, temporal;
  std::array<int, 3> sections;
  ImageLayout(const std::string& root, uint64_t image_pad);
  int tokens() const;
};

std::vector<float> image_patches(
    const std::string& path,
    const ImageLayout& layout);
std::vector<float> encode_image(
    VisionEncoder* vision,
    const std::vector<float>& pixels);

class RotaryPositions {
 public:
  RotaryPositions(const std::string& root, uint64_t image_pad);
  void reset();
  void append(
      const std::vector<uint64_t>& ids,
      size_t start,
      const ImageLayout* image);
  void save(const std::string& root) const;
  std::vector<float> cos, sin;

 private:
  std::vector<float> base_cos, base_sin;
  uint64_t image_pad_;
  int delta = 0;
};
} // namespace moe_chat
