# This file is part of LuxiInfer.
# Copyright (c) 2026 深圳陆兮科技有限公司 (LuxiTech Co., Ltd.)
# SPDX-License-Identifier: LicenseRef-LuxiTech-NC
#
# See LICENSES/LicenseRef-LuxiTech-NC.txt for the full terms.
# Commercial use requires a separate written license: https://www.luxitech.cn/

import torch
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.fx.passes.fake_tensor_prop import FakeTensorProp


def _rotary_input_roles(module, placeholders, roles):
    # The real part of Qwen's rotary product is x_real * cos - x_imag * sin.
    # Both rotary inputs have identical shapes. Resolve their order by tracing
    # the subtraction in the query and key, including intervening Q/DQ nodes.
    rotary = [
        node
        for node, role in zip(placeholders, roles)
        if role is None and node.meta["val"].ndim == 2
    ]
    if len(rotary) != 2 or roles.count(None) != 3:
        raise ValueError(
            "Expected hidden, cos and sin ports in the calibrated Qwen graph"
        )
    qdq = {
        torch.ops.quantized_decomposed.quantize_per_tensor.default,
        torch.ops.quantized_decomposed.dequantize_per_tensor.default,
    }
    sources = {}
    products = {}
    pairs = set()
    for node in module.graph.nodes:
        sources[node] = (
            {node}
            if node in rotary
            else set().union(*(sources[parent] for parent in node.all_input_nodes))
        )
        products[node] = (
            products[node.args[0]]
            if node.target in qdq
            else node.target == torch.ops.aten.mul.Tensor
        )
        if node.target == torch.ops.aten.sub.Tensor:
            left, right = node.args[:2]
            if not (products.get(left) and products.get(right)):
                continue
            first, second = sources[left], sources[right]
            if len(first) == len(second) == 1 and first != second:
                pairs.add((next(iter(first)), next(iter(second))))
    if len(pairs) != 1:
        raise ValueError(
            "Cannot identify Qwen cosine/sine roles in the calibrated rotary graph"
        )
    cos, sin = pairs.pop()
    roles[placeholders.index(cos)] = "cos"
    roles[placeholders.index(sin)] = "sin"
    roles[roles.index(None)] = "hidden"
    return roles


def mapped_attention_front(module, capacity):
    from executorch.examples.qualcomm.custom_op.attention_support.graph import (
        replace_attention,
    )

    placeholders = [node for node in module.graph.nodes if node.op == "placeholder"]
    inputs = tuple(torch.zeros(node.meta["val"].shape) for node in placeholders)
    # Replacing the history and mask with descriptors removes their original
    # capacity. Their positions come from the calibrated graph's dataflow.
    module, inputs, record = replace_attention(module, inputs, capacity)
    roles = [None] * len(inputs)
    for role in ("key", "value", "mask"):
        roles[record.pop(f"{role}_input_index")] = role
    return module, inputs, record, _rotary_input_roles(module, placeholders, roles)


def fp16_attention_core(module, inputs):
    from executorch.examples.qualcomm.oss_scripts.moe.model.split_attention import (
        split_attention_core,
    )

    split_attention_core(module, inputs)
    graph = module.graph
    for node in list(graph.nodes):
        if node.meta.get("fp16_attention_join"):
            with graph.inserting_after(node):
                half = graph.call_function(
                    torch.ops.aten._to_copy.default,
                    (node,),
                    {"dtype": torch.float16},
                )
            with graph.inserting_after(half):
                converted = graph.call_function(
                    torch.ops.aten._to_copy.default,
                    (half,),
                    {"dtype": torch.float32},
                )
            node.replace_all_uses_with(converted)
            half.replace_input_with(converted, node)
            continue
        if node.target != torch.ops.aten.matmul.default:
            continue
        with graph.inserting_before(node):
            values = tuple(
                graph.call_function(
                    torch.ops.aten._to_copy.default,
                    (value,),
                    {"dtype": torch.float16},
                )
                for value in node.args
            )
            product = graph.call_function(torch.ops.aten.matmul.default, values)
            converted = graph.call_function(
                torch.ops.aten._to_copy.default,
                (product,),
                {"dtype": torch.float32},
            )
        node.replace_all_uses_with(converted)
    graph.eliminate_dead_code()
    graph.lint()
    module.recompile()
    FakeTensorProp(module, mode=FakeTensorMode(allow_non_fake_inputs=True)).propagate(
        *inputs
    )
    return module
