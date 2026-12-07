# This file is part of LuxiInfer.
# Copyright (c) 2026 深圳陆兮科技有限公司 (LuxiTech Co., Ltd.)
# SPDX-License-Identifier: LicenseRef-LuxiTech-NC
#
# See LICENSES/LicenseRef-LuxiTech-NC.txt for the full terms.
# Commercial use requires a separate written license: https://www.luxitech.cn/

"""Replace a calibrated causal Attention core with the shared valid-length op."""

import torch

from executorch.examples.qualcomm.custom_op import attention  # noqa: F401
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.fx.passes.fake_tensor_prop import FakeTensorProp


def replace_attention_layers(module, inputs, capacity):
    graph = module.graph
    q = torch.ops.quantized_decomposed.quantize_per_tensor.default
    dq = torch.ops.quantized_decomposed.dequantize_per_tensor.default
    valid_softmax = torch.ops.qnn_custom_ops.attention_valid_softmax.default
    softmaxes = [
        node
        for node in graph.nodes
        if node.target in (torch.ops.aten.softmax.int, valid_softmax)
    ]
    if not softmaxes:
        raise ValueError("Expected calibrated causal Attention cores")

    def left_until(node, predicate):
        while isinstance(node, torch.fx.Node):
            if predicate(node):
                return node
            if not node.args:
                break
            node = node.args[0]
        raise ValueError("Unsupported calibrated Attention core")

    def grid(node, cache=False):
        node = left_until(node, lambda n: n.target == dq)
        encodings = [(0, 65535, torch.int32)]
        if cache:
            encodings.append((0, 255, torch.uint8))
        if node.args[0].target != q or node.args[3:] not in encodings:
            raise ValueError(
                "AttentionValid requires per-tensor U16 Q and U8/U16 KV grids"
            )
        return float(node.args[1]), int(node.args[2])

    def constant(value):
        if not isinstance(value, torch.fx.Node):
            return value
        if value.op == "get_attr":
            return module.get_buffer(value.target)
        if value.op != "call_function":
            raise ValueError("Expected a constant Attention scale")
        args = torch.fx.map_arg(value.args, constant)
        kwargs = torch.fx.map_arg(value.kwargs, constant)
        return value.target(*args, **kwargs)

    def cache_pair(node):
        node = left_until(
            node,
            lambda n: n.target == dq
            and n.args[0].target == q
            and n.args[0].args[0].target == torch.ops.aten.cat.default,
        )
        cat = node.args[0].args[0]
        if len(cat.args[0]) != 2:
            raise ValueError("Expected historical and new KV tensors")
        return cat.args[0]

    placeholders = [node for node in graph.nodes if node.op == "placeholder"]
    values = list(inputs)
    records = []
    for ordinal, softmax in enumerate(softmaxes):
        masked = left_until(
            softmax.args[0],
            lambda n: n.target
            in (
                torch.ops.aten.add.Tensor,
                torch.ops.aten.where.self,
                torch.ops.aten.where.ScalarOther,
            ),
        )
        uses_where = masked.target != torch.ops.aten.add.Tensor
        scaled = masked.args[1] if uses_where else masked.args[0]
        sanitized = None
        source = scaled
        while source.target in (q, dq):
            source = source.args[0]
        if softmax.target == valid_softmax:
            if (
                not uses_where
                or masked.args[0] is not softmax.args[1]
                or constant(masked.args[2]) != 0
            ):
                raise ValueError("Expected valid softmax with sanitized causal logits")
            sanitized = softmax.args[0]
        elif uses_where and source.target in (
            torch.ops.aten.where.self,
            torch.ops.aten.where.ScalarOther,
        ):
            if source.args[0] is not masked.args[0] or constant(source.args[2]) != 0:
                raise ValueError("Expected masked logits with zero fill")
            sanitized = scaled
            scaled = source.args[1]
        divide = left_until(scaled, lambda n: n.target == torch.ops.aten.div.Tensor)
        qk = left_until(
            divide.args[0], lambda n: n.target == torch.ops.aten.matmul.default
        )
        users = list(softmax.users)
        while len(users) == 1:
            user = users[0]
            if user.target in (q, dq):
                users = list(user.users)
            elif (
                uses_where
                and user.target
                in (torch.ops.aten.where.self, torch.ops.aten.where.ScalarOther)
                and user.args[0] is masked.args[0]
                and constant(user.args[2]) == 0
            ):
                users = list(user.users)
            else:
                break
        if len(users) != 1 or users[0].target != torch.ops.aten.matmul.default:
            raise ValueError("Expected one probability/value matmul")
        pv = users[0]
        divisor = constant(divide.args[1])
        divisor = float(
            divisor.item() if isinstance(divisor, torch.Tensor) else divisor
        )
        hk, nk = cache_pair(qk.args[1])
        hv, nv = cache_pair(pv.args[1])
        key_grid, value_grid = grid(hk, cache=True), grid(hv, cache=True)
        cache_nodes = [
            left_until(n, lambda x: x.target == dq) for n in (hk, hv, nk, nv)
        ]
        if len({n.args[3:] for n in cache_nodes}) != 1:
            raise ValueError(
                "AttentionValid requires matching historical and new KV bit widths"
            )
        grids = (
            *grid(divide.args[0]),
            1.0 / divisor,
            *grid(scaled),
            *grid(softmax.args[0]),
            *grid(pv.args[0]),
            *key_grid,
            *value_grid,
            *(grid(sanitized) if sanitized is not None else ()),
        )
        key_input = left_until(hk, lambda n: n.op == "placeholder")
        value_input = left_until(hv, lambda n: n.op == "placeholder")
        if uses_where:
            allowed = masked.args[0]
            if (
                allowed.target
                not in (torch.ops.aten.eq.Scalar, torch.ops.aten.eq.Tensor)
                or constant(allowed.args[1]) != 0
            ):
                raise ValueError("Expected a zero-valued causal mask")
            mask = allowed.args[0]
        else:
            mask = masked.args[1]
        mask_input = left_until(mask, lambda n: n.op == "placeholder")
        queries = qk.args[0].meta["val"].shape[-2]
        heads = nk.meta["val"].shape[1]
        dimension = nk.meta["val"].shape[2]
        for node in (key_input, value_input, mask_input):
            tensor = torch.zeros((1, 1, 1, 3), dtype=torch.int32)
            if node is mask_input:
                tensor.reshape(-1)[0] = queries
            values[placeholders.index(node)] = tensor
        name = f"valid_attention_grids_{ordinal}"
        module.register_buffer(
            name, torch.tensor(grids, dtype=torch.float32).reshape(1, 1, 1, len(grids))
        )
        with graph.inserting_before(pv):
            metadata = graph.get_attr(name)
            result = graph.call_function(
                torch.ops.qnn_custom_ops.attention_valid.default,
                (qk.args[0], key_input, nk, value_input, nv, mask_input, metadata),
            )
        pv.replace_all_uses_with(result)
        records.append(
            dict(
                capacity=capacity,
                query_heads=qk.args[0].meta["val"].shape[1],
                heads=heads,
                dimension=dimension,
                descriptor_words=3,
                layout="prefix",
                key_input_index=placeholders.index(key_input),
                value_input_index=placeholders.index(value_input),
                mask_input_index=placeholders.index(mask_input),
                encodings=[
                    dict(
                        scale=scale, offset=-zero, elements=heads * dimension * capacity
                    )
                    for scale, zero in (key_grid, value_grid)
                ],
            )
        )
    graph.eliminate_dead_code()
    # Descriptor inputs have new shapes; their previous export guards are stale.
    module._forward_pre_hooks.clear()
    for node in list(graph.nodes):
        if "aten._assert_tensor_metadata" in str(node.target) or (
            node.op == "call_module" and node.target == "_guards_fn"
        ):
            if node.users:
                raise ValueError("Unexpected users of an export input guard")
            graph.erase_node(node)
    graph.lint()
    module.recompile()
    FakeTensorProp(module, mode=FakeTensorMode(allow_non_fake_inputs=True)).propagate(
        *values
    )
    return module, tuple(values), records


def replace_attention(module, inputs, capacity):
    if sum(n.target == torch.ops.aten.matmul.default for n in module.graph.nodes) != 2:
        raise ValueError("Expected one QK and one probability/value matmul")
    module, inputs, records = replace_attention_layers(module, inputs, capacity)
    if len(records) != 1:
        raise ValueError("Expected one calibrated Attention core")
    return module, inputs, records[0]
