# This file is part of LuxiInfer.
# Copyright (c) 2026 深圳陆兮科技有限公司 (LuxiTech Co., Ltd.)
# SPDX-License-Identifier: LicenseRef-LuxiTech-NC
#
# See LICENSES/LicenseRef-LuxiTech-NC.txt for the full terms.
# Commercial use requires a separate written license: https://www.luxitech.cn/

import copy

import torch
from executorch.examples.qualcomm.oss_scripts.llama.quantize.generation import (
    DQ,
    remove_export_checks,
)
from torchao.quantization.pt2e import MinMaxObserver


def activation_observer(encoding, **kwargs):
    _, zero, lower, upper, dtype = encoding
    return MinMaxObserver(
        dtype=dtype,
        quant_min=lower,
        quant_max=upper,
        qscheme=(
            torch.per_tensor_symmetric
            if lower < 0 and zero == 0
            else torch.per_tensor_affine
        ),
        **kwargs,
    )


def observe_quantizers(module, observers):
    """Replace selected activation Q/DQ pairs with range observers for calibration."""
    result = torch.fx.GraphModule(module, copy.deepcopy(module.graph))
    remove_export_checks(result)
    for node in list(result.graph.nodes):
        if node.name not in observers:
            continue
        name = f"observed_activation_{node.name}"
        result.add_module(name, observers[node.name])
        with result.graph.inserting_before(node):
            observed = result.graph.call_module(name, (node.args[0],))
        for decoded in list(node.users):
            assert decoded.target == DQ
            decoded.replace_all_uses_with(observed)
            result.graph.erase_node(decoded)
        result.graph.erase_node(node)

    # Keep dequantized weights live only from their first use.
    constants, weight_preparations = set(), set()
    for node in result.graph.nodes:
        if node.op == "get_attr":
            constants.add(node)
        if (
            node.op == "call_function"
            and node.all_input_nodes
            and all(source in constants for source in node.all_input_nodes)
        ):
            constants.add(node)
            if node.target in {
                torch.ops.torchao.dequantize_affine,
                torch.ops.torchao.dequantize_affine.default,
                torch.ops.quantized_decomposed.dequantize_per_channel.default,
                DQ,
            } or any(source in weight_preparations for source in node.all_input_nodes):
                weight_preparations.add(node)
    graph, emitted = torch.fx.Graph(), {}

    def emit(node):
        if node not in emitted:
            for source in node.all_input_nodes:
                emit(source)
            emitted[node] = graph.node_copy(node, emitted.__getitem__)

    for node in result.graph.nodes:
        if node not in weight_preparations:
            emit(node)
    result.graph = graph
    graph.eliminate_dead_code()
    graph.lint()
    return torch.fx.GraphModule(result, graph)


def update_activation_encoding(node, observer):
    if not torch.isfinite(observer.min_val) or not torch.isfinite(observer.max_val):
        raise RuntimeError(f"Non-finite calibration range at {node.name}")
    scale, zero = observer.calculate_qparams()
    encoding = (scale.item(), zero.item(), *node.args[3:])
    node.args = (node.args[0], *encoding)
    for decoded in list(node.users):
        assert decoded.target == DQ
        decoded.args = (decoded.args[0], *encoding)
    return encoding
