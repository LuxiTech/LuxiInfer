# This file is part of LuxiInfer.
# Copyright (c) 2026 深圳陆兮科技有限公司 (LuxiTech Co., Ltd.)
# SPDX-License-Identifier: LicenseRef-LuxiTech-NC
#
# See LICENSES/LicenseRef-LuxiTech-NC.txt for the full terms.
# Commercial use requires a separate written license: https://www.luxitech.cn/

"""Portable identity and execution contract of a Qualcomm MoE model."""

from dataclasses import asdict, dataclass, field
import re

DESCRIPTOR_FILE = "MODEL_DESCRIPTOR.json"


@dataclass(frozen=True)
class ModelDescriptor:
    model_family: str
    backend: str
    backend_version: int = 1
    chat: dict = field(default_factory=dict)
    version: int = 1

    def __post_init__(self):
        for identifier in (self.model_family, self.backend):
            if not isinstance(identifier, str) or not re.fullmatch(
                r"[a-zA-Z0-9][a-zA-Z0-9_.-]*", identifier
            ):
                raise ValueError(f"Invalid model or backend identifier: {identifier!r}")
        if type(self.version) is not int or self.version != 1:
            raise ValueError("Unsupported MoE model descriptor version")
        if (
            type(self.backend_version) is not int
            or not 1 <= self.backend_version <= 2**31 - 1
        ):
            raise ValueError("Invalid MoE backend version")
        if not isinstance(self.chat, dict):
            raise ValueError("Expected a chat configuration object")

    def to_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, data):
        if not isinstance(data, dict) or "version" not in data:
            raise ValueError("Missing MoE model descriptor version")
        try:
            return cls(**data)
        except TypeError as error:
            raise ValueError(f"Invalid MoE model descriptor: {error}") from error


QWEN35_DESCRIPTOR = ModelDescriptor("qwen35", "qwen35")
