# This file is part of LuxiInfer.
# Copyright (c) 2026 深圳陆兮科技有限公司 (LuxiTech Co., Ltd.)
# SPDX-License-Identifier: LicenseRef-LuxiTech-NC
#
# See LICENSES/LicenseRef-LuxiTech-NC.txt for the full terms.
# Commercial use requires a separate written license: https://www.luxitech.cn/

"""Preserve calibrated GDN arithmetic while changing SDK activation layouts."""

import operator

import torch
import torchao.quantization.pt2e.quantize_pt2e  # noqa: F401

from executorch.examples.qualcomm.custom_op.deltanet_support.chunk import chunk


Q = torch.ops.quantized_decomposed.quantize_per_tensor.default
DQ = torch.ops.quantized_decomposed.dequantize_per_tensor.default
ATEN = torch.ops.aten
_CONVOLUTIONS = {ATEN.conv2d.default, ATEN.convolution.default}
_LAYOUT = {
    ATEN.reshape.default,
    ATEN.transpose.int,
    ATEN.contiguous.default,
    ATEN.squeeze.dim,
    ATEN.unsqueeze.default,
    ATEN.expand.default,
    ATEN.split_with_sizes.default,
    operator.getitem,
}


def _unquantized(node):
    while node.target in (Q, DQ):
        node = node.args[0]
    return node


def _grid(node):
    if node.target != DQ or node.kwargs:
        raise ValueError(f"Expected calibrated per-tensor activation: {node}")
    return node.args[1:]


def _ancestor(node, target):
    while isinstance(node, torch.fx.Node):
        if node.target == target:
            return node
        node = node.args[0] if node.args else None
    raise ValueError(f"Missing GDN layout boundary: {target}")


def _encoded_output(node):
    quantizers = [user for user in node.users if user.target == Q]
    if len(quantizers) != 1:
        raise ValueError(f"Expected one activation encoding after {node}")
    outputs = list(quantizers[0].users)
    if not outputs or any(user.target != DQ for user in outputs):
        raise ValueError(f"Expected dequantized activation after {node}")
    if any(_grid(user) != _grid(outputs[0]) for user in outputs):
        raise ValueError(f"Inconsistent activation encodings after {node}")
    return outputs[0]


def _encode(graph, value, grid):
    value = graph.call_function(Q, (value, *grid))
    return graph.call_function(DQ, (value, *grid))


def _check_layout_path(node, source, grid):
    while node is not source:
        if node.target in (Q, DQ):
            if node.args[1:] != grid or node.kwargs:
                raise ValueError(f"Layout crosses a changed quantization grid: {node}")
        elif node.target == ATEN.to.dtype:
            if node.args[1:] != (torch.float32,):
                raise ValueError(f"Layout crosses a precision conversion: {node}")
        elif node.target not in _LAYOUT:
            raise ValueError(f"Unexpected operation in GDN layout path: {node}")
        node = node.args[0]


def _copy_arithmetic(graph, output, replacements):
    copied = dict(replacements)
    # One calibrated quantizer can feed multiple equivalent DQ branches.
    for node, value in replacements.items():
        if node.target == DQ:
            for user in node.args[0].users:
                if (
                    user.target == DQ
                    and user.args == node.args
                    and user.kwargs == node.kwargs
                ):
                    copied[user] = value
    dependent = set(copied)
    for node in graph.nodes:
        if any(arg in dependent for arg in node.all_input_nodes):
            dependent.add(node)
        if node is output:
            break

    def copy_node(node):
        if node in copied:
            return copied[node]
        if node not in dependent:
            return node
        copied[node] = graph.node_copy(node, copy_node)
        copied[node].meta = dict(node.meta)
        return copied[node]

    return copy_node(output)


def _silu_inputs(output):
    multiply = _unquantized(output)
    if multiply.target != ATEN.mul.Tensor:
        raise ValueError(f"Expected calibrated SiLU multiplication: {multiply}")
    value, sigmoid = multiply.args
    sigmoid = _unquantized(sigmoid)
    if sigmoid.target != ATEN.sigmoid.default:
        raise ValueError(f"Expected calibrated SiLU sigmoid: {sigmoid}")
    other = sigmoid.args[0]
    if _unquantized(value) is not _unquantized(other) or _grid(value) != _grid(other):
        raise ValueError("SiLU inputs must share the calibrated value and encoding")
    return value, other


def _history_layout(module, convolution):
    graph = module.graph
    joined = _ancestor(convolution.args[0], ATEN.unsqueeze.default).args[0]
    joined = _unquantized(joined)
    if joined.target != ATEN.cat.default or joined.args[1] != -1:
        raise ValueError("Expected channel-major GDN convolution history")
    history, projected = joined.args[0]
    projected_grid = _grid(projected)
    transpose = _unquantized(projected)
    if transpose.target != ATEN.transpose.int or transpose.args[1:] != (1, 2):
        raise ValueError("Expected token-major GDN projection")
    projected = transpose.args[0]
    grid = _grid(history)
    if (
        projected_grid != grid
        or _grid(projected) != grid
        or _grid(_encoded_output(joined)) != grid
    ):
        raise ValueError("GDN projection and history must share an encoding")
    selections = [
        node
        for node in graph.nodes
        if node.target == ATEN.index_select.default
        and _unquantized(node.args[0]) is joined
    ]
    if len(selections) != 1 or selections[0].args[1] != 2:
        raise ValueError("Expected one GDN history row selection")
    selection = selections[0]
    with graph.inserting_before(selection):
        value = graph.call_function(ATEN.transpose.int, (history, 1, 2))
        value = _encode(graph, value, grid)
        value = graph.call_function(ATEN.cat.default, ([value, projected], 1))
        value = _encode(graph, value, grid)
        value = graph.call_function(
            ATEN.index_select.default, (value, 1, selection.args[2])
        )
        value = _encode(graph, value, grid)
        value = graph.call_function(ATEN.transpose.int, (value, 1, 2))
    selection.replace_all_uses_with(value)


def _qkv_layout(module, core):
    graph = module.graph
    batch, heads, tokens, dimension = core.args[0].meta["val"].shape
    transposes = core.args[:3]
    if any(
        node.target != ATEN.transpose.int or node.args[1:] != (1, 2)
        for node in transposes
    ):
        raise ValueError("Expected token-major GDN Q/K/V before the chunk core")
    reshapes = [_ancestor(node.args[0], ATEN.reshape.default) for node in transposes]
    head_inputs = [_encoded_output(node) for node in reshapes]
    items = [_ancestor(node.args[0], operator.getitem) for node in reshapes]
    if (
        any(
            node.target != operator.getitem or node.args[1] != index
            for index, node in enumerate(items)
        )
        or len({node.args[0] for node in items}) != 1
    ):
        raise ValueError("Expected a shared GDN Q/K/V split")
    split = items[0].args[0]
    if (
        split.target != ATEN.split_with_sizes.default
        or tuple(split.args[1]) not in ((2048, 2048, 2048), (2048, 2048, 4096))
        or split.args[2] != -1
    ):
        raise ValueError("GDN layout requires Q/K16 and V16 or V32 heads")
    head_counts = [size // dimension for size in split.args[1]]
    if head_counts[-1] != heads:
        raise ValueError("GDN value heads do not match the chunk core")
    silu = _ancestor(split.args[0], ATEN.mul.Tensor)
    silu_output = _encoded_output(silu)
    silu_inputs = _silu_inputs(silu_output)
    squeeze = _unquantized(silu_inputs[0])
    if squeeze.target != ATEN.squeeze.dim or squeeze.args[1] != 2:
        raise ValueError("Expected squeezed GDN depthwise convolution output")
    convolved = squeeze.args[0]
    convolution = _unquantized(convolved)
    if convolution.target not in _CONVOLUTIONS:
        raise ValueError("Expected GDN depthwise convolution")
    input_grid, output_grid = _grid(convolved), _grid(silu_output)
    if any(_grid(node) != input_grid for node in silu_inputs):
        raise ValueError("Convolution and SiLU must share an encoding")
    if any(_grid(node) != output_grid for node in head_inputs):
        raise ValueError("SiLU and per-head activations must share an encoding")
    for node in silu_inputs:
        _check_layout_path(node, convolution, input_grid)
    for node in head_inputs:
        _check_layout_path(node, silu, output_grid)
    _history_layout(module, convolution)
    with graph.inserting_before(transposes[2].args[0]):
        value = graph.call_function(
            ATEN.reshape.default,
            (convolved, [batch, sum(head_counts), dimension, tokens]),
        )
        value = _encode(graph, value, input_grid)
        value = graph.call_function(ATEN.transpose.int, (value, -1, -2))
        value = _encode(graph, value, input_grid)
        value = _copy_arithmetic(graph, silu_output, dict.fromkeys(silu_inputs, value))
        masks = {}
        for old in transposes:
            masked = old.args[0]
            while masked.target in (ATEN.to.dtype, ATEN._to_copy.default):
                masked = masked.args[0]
            if masked.target == ATEN.mul.Tensor:
                mask = masked.args[1]
                if (
                    isinstance(mask, torch.fx.Node)
                    and tuple(mask.meta["val"].shape) == (batch, tokens, 1, 1)
                    and mask not in masks
                ):
                    masks[mask] = graph.call_function(ATEN.transpose.int, (mask, 1, 2))
        start = 0
        for old, head_input, count in zip(transposes, head_inputs, head_counts):
            part = graph.call_function(
                ATEN.slice.Tensor, (value, 1, start, start + count)
            )
            part = _encode(graph, part, output_grid)
            if count != heads:
                part = graph.call_function(ATEN.unsqueeze.default, (part, 2))
                part = _encode(graph, part, output_grid)
                part = graph.call_function(
                    ATEN.expand.default,
                    (part, [batch, count, heads // count, tokens, dimension]),
                )
                part = _encode(graph, part, output_grid)
                part = graph.call_function(
                    ATEN.reshape.default, (part, [batch, heads, tokens, dimension])
                )
                part = _encode(graph, part, output_grid)
            result = _copy_arithmetic(graph, old.args[0], {head_input: part, **masks})
            old.replace_all_uses_with(result)
            start += count


def _gated_norm_layout(module, core):
    graph = module.graph
    values = [user for user in core.users if user.target == operator.getitem]
    value = next(node for node in values if node.args[1] == 0)
    dependent = {value}
    norm = None
    gate = None
    projection = None
    for node in graph.nodes:
        if not any(arg in dependent for arg in node.all_input_nodes):
            continue
        dependent.add(node)
        if node.target in _CONVOLUTIONS:
            projection = node
            break
        if node.target == ATEN.rms_norm.default:
            norm = node
        if node.target == ATEN.mul.Tensor:
            outside = [arg for arg in node.all_input_nodes if arg not in dependent]
            if len(outside) == 1 and _unquantized(outside[0]).target == ATEN.mul.Tensor:
                gate = outside[0]
    if norm is None or gate is None or projection is None:
        raise ValueError("Expected GDN output normalization, gate and projection")
    # The final token-major reshape feeds the output projection's NCHW view.
    output = projection.args[0]
    while True:
        reshape = _ancestor(output, ATEN.reshape.default)
        if len(reshape.args[1]) == 3:
            output = _encoded_output(reshape)
            break
        output = reshape.args[0]
    gate_input = _silu_inputs(gate)[0]
    flattened_gate = _ancestor(gate_input, ATEN.reshape.default)
    z = flattened_gate.args[0]
    gate_boundary = _encoded_output(flattened_gate)
    if _grid(z) != _grid(gate_boundary):
        raise ValueError("Gate reshape must preserve its calibrated encoding")
    _check_layout_path(norm.args[0], value, _grid(norm.args[0]))
    batch, heads, tokens, dimension = core.meta["val"][0].shape
    # Both branches are available at the original merge's output boundary.
    with graph.inserting_before(reshape):
        z_value = graph.call_function(
            ATEN.reshape.default, (z, [batch, tokens, heads, dimension])
        )
        z_value = _encode(graph, z_value, _grid(gate_boundary))
        normalized = graph.call_function(ATEN.transpose.int, (value, 1, 2))
        normalized = graph.call_function(ATEN.to.dtype, (normalized, torch.float32))
        normalized = _encode(graph, normalized, _grid(norm.args[0]))
        gated = _copy_arithmetic(graph, gate, {gate_boundary: z_value})
        result = _copy_arithmetic(
            graph, reshape.args[0], {norm.args[0]: normalized, gate: gated}
        )
        result = graph.call_function(
            ATEN.reshape.default, (result, [batch, tokens, heads * dimension])
        )
        result = _encode(graph, result, _grid(output))
    for dequantizer in list(output.args[0].users):
        dequantizer.replace_all_uses_with(result)


def optimize_gdn_prefill_layout(module):
    """Apply the measured AR128 layouts without changing GDN kernels or weights."""
    cores = [node for node in module.graph.nodes if node.target == chunk]
    if not cores:
        raise ValueError("Expected fused Chunk GDN cores for the AR128 layout")
    changed = 0
    for core in cores:
        batch, heads, tokens, dimension = core.meta["val"][0].shape
        if (batch, tokens, dimension) != (1, 128, 128) or heads not in (16, 32):
            raise ValueError("GDN layout is validated for B1/H16 or H32/AR128/D128")
        if core.meta.get("qwen35_prefill_layout") == "heads_silu_token_norm":
            continue
        if core.args[2].target == ATEN.to.dtype:
            sliced = _ancestor(core.args[2], ATEN.slice.Tensor)
            dependent = {
                user
                for user in core.users
                if user.target == operator.getitem and user.args[1] == 0
            }
            for node in module.graph.nodes:
                if not any(arg in dependent for arg in node.all_input_nodes):
                    continue
                dependent.add(node)
                if node.target == ATEN.rms_norm.default:
                    if sliced.args[1:] != (1, 32, 32 + heads) or tuple(
                        node.args[0].meta["val"].shape
                    ) != (1, 128, heads, 128):
                        raise ValueError("Incomplete GDN head/token layout")
                    break
            else:
                raise ValueError("Missing GDN gated normalization")
            continue
        _qkv_layout(module, core)
        _gated_norm_layout(module, core)
        core.meta["qwen35_prefill_layout"] = "heads_silu_token_norm"
        changed += 1
    module.graph.eliminate_dead_code()
    module.graph.lint()
    module.recompile()
    return changed
