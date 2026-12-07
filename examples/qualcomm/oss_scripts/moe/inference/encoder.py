# This file is part of LuxiInfer.
# Copyright (c) 2026 深圳陆兮科技有限公司 (LuxiTech Co., Ltd.)
# SPDX-License-Identifier: LicenseRef-LuxiTech-NC
#
# See LICENSES/LicenseRef-LuxiTech-NC.txt for the full terms.
# Commercial use requires a separate written license: https://www.luxitech.cn/

import hashlib
import json
from pathlib import Path


def vision_metadata(model: Path, artifacts: Path):
    metadata = json.loads((artifacts / "VISION.json").read_text())
    config_bytes = (model / "config.json").read_bytes()
    config = json.loads(config_bytes)
    vision = config["vision_config"]
    height, width = metadata["image_height"], metadata["image_width"]
    patch, merge = vision["patch_size"], vision["spatial_merge_size"]
    patches = height // patch * (width // patch)
    if (
        metadata["version"] != 1
        or metadata.get("precision") != "W8A16"
        or metadata["model_config_sha256"] != hashlib.sha256(config_bytes).hexdigest()
        or metadata["image_token_id"] != config["image_token_id"]
        or config["image_token_id"] != 248056
        or min(height, width) < patch * merge
        or height % (patch * merge)
        or width % (patch * merge)
        or metadata["input_shape"]
        != [
            1,
            patches,
            vision["in_channels"] * vision["temporal_patch_size"] * patch**2,
        ]
        or metadata["output_shape"] != [1, patches // merge**2, 2048]
    ):
        raise ValueError("Vision artifacts do not match the model and image dimensions")
    if not (artifacts / "vision.bin").is_file():
        raise FileNotFoundError(artifacts / "vision.bin")
    return metadata
