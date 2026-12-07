# Copyright (c) Qualcomm Innovation Center, Inc.
# All rights reserved
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""DeltaNet operators and PT2E annotations used by Qualcomm model export."""

from typing import Tuple

import torch
from executorch.backends.qualcomm.custom_op.annotator import (
    CustomOpsQuantAnnotator,
    IOQuantConfig,
)
from executorch.backends.qualcomm.quantizer.qconfig import get_16a4w_qnn_ptq_config
from torch.library import impl, Library
from torchao.quantization.pt2e.observer import MinMaxObserver
from torchao.quantization.pt2e.quantizer import SharedQuantizationSpec
from torchao.quantization.pt2e.quantizer.quantizer import Q_ANNOTATION_KEY


delta_net_lib = Library("qnn_custom_ops", "FRAGMENT")
delta_net_lib.define(
    "deltanet_core("
    "Tensor query, "
    "Tensor key, "
    "Tensor value, "
    "Tensor decay, "
    "Tensor beta, "
    "Tensor recurrent_state"
    ") -> (Tensor, Tensor)"
)
delta_net_lib.define(
    "deltanet_core.out("
    "Tensor query, "
    "Tensor key, "
    "Tensor value, "
    "Tensor decay, "
    "Tensor beta, "
    "Tensor recurrent_state, "
    "*, Tensor(a!) core_attn_out, Tensor(b!) new_recurrent_state"
    ") -> (Tensor(a!), Tensor(b!))"
)


def _deltanet_core_decay_reference(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    decay: torch.Tensor,
    beta: torch.Tensor,
    recurrent_state: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    initial_dtype = query.dtype
    query = query.float()
    key = key.float()
    value = value.float()
    decay = decay.float()
    beta = beta.float()
    recurrent_state = recurrent_state.float()
    last_recurrent_state = recurrent_state[: query.shape[0]]
    outputs = []

    for i in range(query.shape[1]):
        q_t = query[:, i]
        k_t = key[:, i]
        v_t = value[:, i]
        decay_t = decay[:, i].unsqueeze(-1).unsqueeze(-1)
        beta_t = beta[:, i].unsqueeze(-1)

        last_recurrent_state = last_recurrent_state * decay_t
        kv_mem = (last_recurrent_state * k_t.unsqueeze(-1)).sum(dim=-2)
        delta = (v_t - kv_mem) * beta_t
        last_recurrent_state = last_recurrent_state + k_t.unsqueeze(
            -1
        ) * delta.unsqueeze(-2)
        outputs.append((last_recurrent_state * q_t.unsqueeze(-1)).sum(dim=-2))

    return torch.stack(outputs, dim=1).to(initial_dtype), last_recurrent_state.to(
        initial_dtype
    )


@impl(delta_net_lib, "deltanet_core", dispatch_key="CompositeExplicitAutograd")
def deltanet_core_impl(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    decay: torch.Tensor,
    beta: torch.Tensor,
    recurrent_state: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    return _deltanet_core_decay_reference(
        query, key, value, decay, beta, recurrent_state
    )


@impl(delta_net_lib, "deltanet_core.out", dispatch_key="CompositeExplicitAutograd")
def deltanet_core_out_impl(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    decay: torch.Tensor,
    beta: torch.Tensor,
    recurrent_state: torch.Tensor,
    *,
    core_attn_out: torch.Tensor,
    new_recurrent_state: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    ref_out, ref_state = _deltanet_core_decay_reference(
        query, key, value, decay, beta, recurrent_state
    )
    core_attn_out.copy_(ref_out)
    new_recurrent_state.copy_(ref_state)
    return core_attn_out, new_recurrent_state


def annotate_deltanet_u16(gm: torch.fx.GraphModule) -> None:
    """Use one UINT16 encoding for the recurrent state input and output."""
    quant_cfg = get_16a4w_qnn_ptq_config(act_observer=MinMaxObserver)
    custom_quant_annotator = CustomOpsQuantAnnotator()
    custom_quant_annotator.register_annotation(
        torch.ops.qnn_custom_ops.deltanet_core.default,
        IOQuantConfig(
            input_quant_specs={index: quant_cfg.input_activation for index in range(6)},
            output_quant_specs={
                0: quant_cfg.output_activation,
                1: quant_cfg.output_activation,
            },
        ),
    )
    custom_quant_annotator.build_annotation_fn()(gm)
    for node in gm.graph.nodes:
        if node.target != torch.ops.qnn_custom_ops.deltanet_core.default:
            continue
        # Recurrent state must use one encoding at the graph boundary and
        # after the core updates it in place.
        for user in node.users:
            if user.args[1] == 1:
                user.meta[Q_ANNOTATION_KEY].output_qspec = SharedQuantizationSpec(
                    (node.args[5], node)
                )
