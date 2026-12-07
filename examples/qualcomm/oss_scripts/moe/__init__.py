# This file is part of LuxiInfer.
# Copyright (c) 2026 深圳陆兮科技有限公司 (LuxiTech Co., Ltd.)
# SPDX-License-Identifier: LicenseRef-LuxiTech-NC
#
# See LICENSES/LicenseRef-LuxiTech-NC.txt for the full terms.
# Commercial use requires a separate written license: https://www.luxitech.cn/

"""Explicit model registration; shared workflows never import model internals."""

from importlib import metadata
from executorch.examples.qualcomm.oss_scripts.moe.model.base import ModelAdapter


_models: dict[str, type[ModelAdapter]] = {}


class UnknownModel(ValueError):
    pass


def register_model(name, adapter):
    if (
        not isinstance(name, str)
        or not name
        or not isinstance(adapter, type)
        or not issubclass(adapter, ModelAdapter)
    ):
        raise ValueError("A model name and a ModelAdapter subclass are required")
    if name in _models:
        raise ValueError(f"Model already registered: {name}")
    _models[name] = adapter


def create_model(name="qwen35"):
    if not isinstance(name, str) or not name:
        raise ValueError("A non-empty model_family string is required")
    if name == "qwen35" and name not in _models:
        from executorch.examples.qualcomm.oss_scripts.moe.model.qwen35 import (
            Qwen35Adapter,
        )

        register_model(name, Qwen35Adapter)
    if name not in _models:
        matches = tuple(metadata.entry_points(group="executorch.moe.models", name=name))
        if not matches:
            raise UnknownModel(f"Unsupported MoE model: {name}")
        if len(matches) != 1:
            raise ValueError(f"Multiple installed plugins provide MoE model: {name}")
        adapter = matches[0].load()
        if _models.get(name) is not adapter:
            register_model(name, adapter)
    model = _models[name]()
    if model.descriptor is not None and model.descriptor.model_family != name:
        raise ValueError(
            f"Plugin {name!r} declares model family {model.descriptor.model_family!r}"
        )
    return model
