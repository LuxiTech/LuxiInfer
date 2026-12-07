# This file is part of LuxiInfer.
# Copyright (c) 2026 深圳陆兮科技有限公司 (LuxiTech Co., Ltd.)
# SPDX-License-Identifier: LicenseRef-LuxiTech-NC
#
# See LICENSES/LicenseRef-LuxiTech-NC.txt for the full terms.
# Commercial use requires a separate written license: https://www.luxitech.cn/

import json
import math


def _projection_provider(family):
    from executorch.examples.qualcomm.oss_scripts.moe import create_model
    from executorch.examples.qualcomm.oss_scripts.moe.model.base import ModelAdapter

    adapter = create_model(family)
    if type(adapter).create_quant_recipe is ModelAdapter.create_quant_recipe:
        if adapter.descriptor is None or adapter.descriptor.backend != "qwen35":
            raise ValueError(f"Model {family!r} must provide a text projection recipe")
        return create_model("qwen35")
    return adapter


def quant_recipe_identity(family):
    from executorch.examples.qualcomm.oss_scripts.moe.model.qwen35 import Qwen35Adapter

    adapter = _projection_provider(family)
    if type(adapter).create_quant_recipe is Qwen35Adapter.create_quant_recipe:
        return None
    version = adapter.quant_recipe_version
    if type(version) is not int or version < 1:
        raise ValueError("quant_recipe_version must be a positive integer")
    return {"model_family": family, "version": version}


def projection_recipe(family, role, layer=None, *, linear_attention=False):
    recipe = _projection_provider(family).create_quant_recipe(role, layer)
    if linear_attention:
        from executorch.examples.qualcomm.custom_op.deltanet import (
            annotate_deltanet_u16,
        )

        recipe.custom_quant_annotations.append(annotate_deltanet_u16)
    return recipe


def validate_router_source(directory, damping):
    report = json.loads((directory / "REPORT.json").read_text())
    if (
        report.get("method") != "fixed_grid_gptq"
        or report.get("weight_bits") != 8
        or report.get("activation_bits") != 16
        or not math.isclose(report.get("damping", float("nan")), damping)
    ):
        raise ValueError(
            f"{directory}: Router/shared calibration differs from --model-config; "
            "run prepare_router.py with the selected recipe first"
        )
    return report


def validate_router_graph(module):
    import torch

    weights = [
        node
        for node in module.graph.nodes
        if node.target == torch.ops.quantized_decomposed.dequantize_per_channel.default
    ]
    if len(weights) != 5 or any(
        node.args[4:7] != (-127, 127, torch.int8) for node in weights
    ):
        raise ValueError(
            "The w8a16_gptq recipe requires five calibrated INT8 projection grids"
        )
