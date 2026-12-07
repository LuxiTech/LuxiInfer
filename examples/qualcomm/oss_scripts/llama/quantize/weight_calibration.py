# This file is part of LuxiInfer.
# Copyright (c) 2026 深圳陆兮科技有限公司 (LuxiTech Co., Ltd.)
# SPDX-License-Identifier: LicenseRef-LuxiTech-NC
#
# See LICENSES/LicenseRef-LuxiTech-NC.txt for the full terms.
# Commercial use requires a separate written license: https://www.luxitech.cn/

import logging
from dataclasses import dataclass

import torch
from executorch.backends.qualcomm.quantizer.observers.per_block_param_observer import (
    PerBlockParamObserver,
)
from executorch.backends.qualcomm.quantizer.observers.per_channel_param_observer import (
    PerChannelParamObserver,
    PerChannelParamObserverWithLossEvaluation,
)
from executorch.backends.qualcomm.utils.constants import DEFAULT_EPS_FP32
from executorch.examples.qualcomm.oss_scripts.llama.quantize.activation_ranges import (
    activation_observer,
)
from executorch.examples.qualcomm.oss_scripts.llama.quantize.gptq import gptq_fixed_grid
from torchao.core.config import AOBaseConfig
from torchao.quantization.transform_module import register_quantize_module_handler

Q = torch.ops.quantized_decomposed.quantize_per_tensor.default
DQ = torch.ops.quantized_decomposed.dequantize_per_tensor.default
_AFFINE_Q = torch.ops.torchao.quantize_affine.default
_CHANNEL_Q = torch.ops.quantized_decomposed.quantize_per_channel.default
_PROJECTIONS = (torch.ops.aten.conv2d.default, torch.ops.aten.linear.default)
_WEIGHT_OBSERVERS = (
    PerBlockParamObserver,
    PerChannelParamObserver,
    PerChannelParamObserverWithLossEvaluation,
)


@dataclass
class _QnnWeightGrid(AOBaseConfig):
    group_size: int
    quant_min: int
    quant_max: int
    blockwise: bool

    def scales(self, weight):
        groups = weight.reshape(weight.shape[0], -1, self.group_size)
        scale = groups.abs().amax(dim=-1) / ((self.quant_max - self.quant_min) / 2)
        scale = scale.clamp_min(DEFAULT_EPS_FP32)
        if self.blockwise:
            base = scale.amax(dim=-1, keepdim=True) / 16
            scale = base * (scale / base).round().clamp(1, 16)
        return scale

    def quantize(self, weight, scale):
        groups = weight.reshape(weight.shape[0], -1, self.group_size)
        codes = (groups / scale.unsqueeze(-1)).round()
        return codes.clamp(self.quant_min, self.quant_max).to(torch.int8)


@register_quantize_module_handler(_QnnWeightGrid)
def _dequantize_trial_weight(module, config):
    scale = config.scales(module.weight)
    codes = config.quantize(module.weight, scale)
    module.weight = (codes.float() * scale.unsqueeze(-1)).reshape_as(module.weight)
    return module


def _activation_encoding(values, template):
    observer = activation_observer(template)
    observer(values)
    scale, zero = observer.calculate_qparams()
    return float(scale), int(zero), *template[2:]


@dataclass
class AWQActivation:
    inverse_codes: torch.Tensor
    inverse_encoding: tuple
    input_encoding: tuple

    def apply(self, module, projection):
        graph = module.graph
        name = f"_awq_inverse_{projection.name}"
        module.register_buffer(name, self.inverse_codes)
        with graph.inserting_before(projection):
            inverse = graph.get_attr(name)
            inverse = graph.call_function(DQ, (inverse, *self.inverse_encoding))
            scaled = graph.call_function(
                torch.ops.aten.mul.Tensor, (projection.args[0], inverse)
            )
            quantized = graph.call_function(Q, (scaled, *self.input_encoding))
            restored = graph.call_function(DQ, (quantized, *self.input_encoding))
        for node in (inverse, scaled, quantized, restored):
            node.meta["nn_module_stack"] = projection.meta.get("nn_module_stack", {})
        projection.args = (restored, *projection.args[1:])
        return quantized


@dataclass
class _ProjectionSamples:
    priorities: torch.Tensor
    rows: torch.Tensor


class WeightCalibration(torch.fx.Interpreter):
    """Sample real projection inputs and refine signed W4 weights on the QNN grid."""

    def __init__(self, module, method, device, *, projection_sample_limits=None):
        super().__init__(module)
        self.method = method
        self.device = torch.device(device)
        self.count = None
        self.token_lengths = None
        self.collect = method != "rtn"
        self.projections = {
            node.name
            for node in module.graph.nodes
            if node.target in _PROJECTIONS and self._is_w4_projection(module, node)
        }
        self.samples = {}
        projection_sample_limits = projection_sample_limits or {}
        self._sample_limits = {
            node.name: projection_sample_limits[path]
            for node in module.graph.nodes
            if node.name in self.projections
            for path, _ in node.meta.get("nn_module_stack", {}).values()
            if path in projection_sample_limits
        }
        # The larger sample stabilizes AWQ's channel-scale search.
        self._sample_limit = 512 if method == "awq" else 128
        self._sample_rng = torch.Generator(device="cpu").manual_seed(0)
        if not self.projections:
            raise ValueError(
                f"{method.upper()} requires signed W4 per-block or per-channel projections."
            )

    @staticmethod
    def _is_w4_projection(module, node):
        weight = node.args[1]
        if weight.op != "call_module" or weight.args[0].op != "get_attr":
            return False
        observer = module.get_submodule(weight.target)
        if (
            not isinstance(observer, _WEIGHT_OBSERVERS)
            or observer.quant_min not in (-8, -7)
            or observer.quant_max != 7
        ):
            return False
        shape = weight.args[0].meta["val"].shape
        return len(shape) == 2 or (
            tuple(shape[2:]) == (1, 1) and (len(node.args) < 7 or node.args[6] == 1)
        )

    def run_node(self, node):
        if self.collect and node.name in self.projections:
            value = self.env[node.args[0]].detach()
            if node.target == torch.ops.aten.conv2d.default:
                value = value.permute(0, 2, 3, 1)
            self._sample_rows(
                node.name, value.reshape(-1, value.shape[-1])[: self.count]
            )
        return super().run_node(node)

    def _sample_rows(self, name, rows):
        valid = self._valid_rows(rows)
        length = rows.shape[0] if valid is None else valid.numel()
        previous = self.samples.get(name)
        retained = 0 if previous is None else previous.rows.shape[0]
        # Keeping the highest random priorities samples the whole stream with
        # bounded memory. Only the newly selected rows move off the device.
        priorities = torch.rand(
            length, generator=self._sample_rng, device="cpu", dtype=torch.float64
        )
        if previous is not None:
            priorities = torch.cat((previous.priorities, priorities))
        limit = self._sample_limits.get(name, self._sample_limit)
        selected = priorities.topk(min(limit, priorities.numel())).indices.sort().values
        indices = selected[selected >= retained] - retained
        if not indices.numel():
            return
        indices = indices.to(rows.device)
        if valid is not None:
            indices = valid[indices]
        sampled = rows.index_select(0, indices).to(device="cpu", dtype=torch.float32)
        if previous is not None:
            sampled = torch.cat((previous.rows[selected[selected < retained]], sampled))
        self.samples[name] = _ProjectionSamples(priorities[selected], sampled)

    def _valid_rows(self, rows):
        if not self.token_lengths:
            return None
        stride, remainder = divmod(rows.shape[0], len(self.token_lengths))
        if remainder:
            return None
        return torch.cat(
            [
                torch.arange(min(length, stride), device=rows.device) + batch * stride
                for batch, length in enumerate(self.token_lengths)
            ]
        )

    @torch.no_grad()
    def refine(self, module):
        refined = {}
        candidates = self.projections if self.method == "rtn" else self.samples
        for node in module.graph.nodes:
            if node.name not in candidates:
                continue
            activation, weight = node.args[:2]
            if activation.target != DQ or weight.op != "call_function":
                continue
            quantized = weight.args[0]
            target = quantized.target
            if isinstance(target, torch._ops.OpOverloadPacket):
                target = target.default
            if target not in (_AFFINE_Q, _CHANNEL_Q):
                continue
            # A tied weight needs joint calibration to share one set of codes.
            if len(quantized.users) != 1 or len(weight.users) != 1:
                continue
            original = module.get_parameter(quantized.args[0].target)
            blockwise = target == _AFFINE_Q
            if blockwise:
                block, scale, zero, _, lower, upper = quantized.args[1:]
                if tuple(block) != (1, block[1], *([1] * (original.ndim - 2))):
                    continue
                group_size = block[1]
            else:
                scale, zero, axis, lower, upper, _ = quantized.args[1:]
                if axis != 0:
                    continue
                group_size = original.shape[1]
            scales = module.get_buffer(scale.target)
            if zero is not None and torch.any(module.get_buffer(zero.target) != 0):
                continue
            grid = _QnnWeightGrid(group_size, lower, upper, blockwise)
            matrix = original.detach().flatten(1).to(self.device, torch.float32)
            activation_plan = None
            if self.method == "rtn":
                effective = grid.scales(matrix)
                codes = grid.quantize(matrix, effective)
            else:
                inputs = self.samples.pop(node.name).rows.to(self.device)
                encoding = activation.args[1:]
                inputs = DQ(Q(inputs, *encoding), *encoding)
                if self.method == "gptq":
                    effective = grid.scales(matrix)
                    codes = gptq_fixed_grid(
                        matrix,
                        inputs,
                        effective,
                        group_size=group_size,
                        quant_min=lower,
                        quant_max=upper,
                    )
                else:
                    effective, codes, activation_plan = self._awq(
                        matrix, inputs, grid, encoding, original.ndim
                    )
            scales.copy_(effective.reshape_as(scales))
            refined[quantized] = (codes.reshape_as(original).cpu(), activation_plan)
        self.samples.clear()
        if not refined:
            raise ValueError(
                f"{self.method.upper()} found no compatible W4 projections to refine."
            )
        logging.info(
            "%s calibrated %d W4 projections", self.method.upper(), len(refined)
        )
        return refined

    @staticmethod
    def _awq(weight, inputs, grid, encoding, weight_rank):
        from torchao.prototype.awq.core import AWQObserver

        observer = AWQObserver(weight, None, grid)
        observer(inputs, None)
        channel_scales = observer.calculate_qparams()
        scaled = weight * channel_scales
        effective = grid.scales(scaled)
        codes = grid.quantize(scaled, effective)
        if torch.all(channel_scales == 1):
            return effective, codes, None
        inverse = channel_scales.reciprocal()
        inverse_encoding = _activation_encoding(inverse, encoding)
        shape = (1, -1, 1, 1) if weight_rank == 4 else (-1,)
        inverse_codes = Q(inverse, *inverse_encoding)
        quantized_inverse = DQ(inverse_codes, *inverse_encoding)
        activation = AWQActivation(
            inverse_codes.reshape(shape).cpu(),
            inverse_encoding,
            _activation_encoding(inputs * quantized_inverse, encoding),
        )
        return effective, codes, activation
