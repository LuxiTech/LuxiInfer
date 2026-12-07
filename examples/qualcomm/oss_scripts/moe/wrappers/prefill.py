# This file is part of LuxiInfer.
# Copyright (c) 2026 深圳陆兮科技有限公司 (LuxiTech Co., Ltd.)
# SPDX-License-Identifier: LicenseRef-LuxiTech-NC
#
# See LICENSES/LicenseRef-LuxiTech-NC.txt for the full terms.
# Commercial use requires a separate written license: https://www.luxitech.cn/

"""AR128 fronts whose padding does not advance recurrent or convolution state."""

import logging

import torch
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.fx.passes.fake_tensor_prop import FakeTensorProp

from executorch.examples.qualcomm.custom_op.deltanet_support.chunk import PREFILL_AR_LEN
from executorch.examples.qualcomm.oss_scripts.moe.target import PREFILL_GDN_CORES
from executorch.examples.qualcomm.oss_scripts.moe.wrappers.graph_utils import (
    resize_attention,
)


def padded_prefill_front(module, inputs, capacity, gdn_core="chunked_mixed_fp16"):
    if gdn_core not in PREFILL_GDN_CORES:
        raise ValueError(f"Unsupported prefill GDN implementation: {gdn_core!r}")
    if len(inputs) not in (3, 6) or inputs[0].ndim != 3:
        raise ValueError("Expected a GDN or full-attention prefill front")
    ar_len = inputs[0].shape[1]
    if ar_len != PREFILL_AR_LEN:
        raise ValueError(f"Qwen MoE prefill requires AR{PREFILL_AR_LEN}, got AR{ar_len}")
    from executorch.examples.qualcomm.oss_scripts.llama.quantize.generation import (
        mask_chunk_prefill_padding,
        remove_export_checks,
        replace_prefill_cores,
    )

    remove_export_checks(module)
    if len(inputs) == 6:
        # Keep the complete logical history plus a physical AR128 append area.
        # A partial final block can then fit without dropping historical KV.
        inputs = resize_attention(module, capacity + ar_len)
        if capacity > 4096:
            from executorch.examples.qualcomm.oss_scripts.moe.model.attention import (
                fp16_attention_core,
            )

            fp16_attention_core(module, inputs)
        elif capacity + ar_len <= 4096:
            # Sequence tiling would introduce unquantized partial MatMuls.
            from executorch.examples.qualcomm.oss_scripts.moe.model.split_attention import (
                split_attention_core,
            )

            split_attention_core(module, inputs)
        return module, inputs
    graph = module.graph
    placeholders = [node for node in graph.nodes if node.op == "placeholder"]
    with graph.inserting_after(placeholders[-1]):
        index = graph.placeholder("last_token_index")
    index.meta["val"] = torch.tensor([ar_len - 1], dtype=torch.int32)
    inputs = (*inputs, index.meta["val"])
    mask_chunk_prefill_padding(module)
    for core in list(graph.nodes):
        if str(core.target) != "qnn_custom_ops.deltanet_core.default":
            continue
        active = core.args[4].args[1]
        with graph.inserting_before(core):
            active = graph.call_function(torch.ops.aten.unsqueeze.default, (active, -1))
            masked = []
            for value in core.args[:3]:
                half = graph.call_function(
                    torch.ops.aten._to_copy.default, (value,), {"dtype": torch.float16}
                )
                masked.append(
                    graph.call_function(torch.ops.aten.mul.Tensor, (half, active))
                )
        core.args = (*masked, *core.args[3:])
    graph.eliminate_dead_code()
    graph.lint()
    module.recompile()
    FakeTensorProp(module, mode=FakeTensorMode(allow_non_fake_inputs=True)).propagate(
        *inputs
    )
    replace_prefill_cores(module, fused_chunk=gdn_core == "chunk128_hmx")
    module = torch.export.export(module, inputs, strict=False).module()
    remove_export_checks(module)
    if gdn_core == "chunk128_hmx":
        from executorch.examples.qualcomm.oss_scripts.llama.quantize.gdn_layout import (
            optimize_gdn_prefill_layout,
        )

        layers = optimize_gdn_prefill_layout(module)
        module = torch.export.export(module, inputs, strict=False).module()
        remove_export_checks(module)
        logging.info("MoE AR128 SDK layouts: %d GDN layers optimized", layers)
    return module, inputs
