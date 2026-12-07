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
from executorch.examples.qualcomm.oss_scripts.llama.quantize.activation_ranges import (
    activation_observer,
    observe_quantizers,
    update_activation_encoding,
)
from executorch.examples.qualcomm.oss_scripts.llama.quantize.weight_calibration import (
    AWQActivation,
)
from torchao.quantization.pt2e.constant_fold import (
    constant_fold,
    replace_node_with_constant,
)
from torchao.quantization.pt2e.observer import (
    AffineQuantizedObserverBase,
    ObserverBase,
)
from torchao.quantization.pt2e.quantize_pt2e import convert_pt2e

_OBSERVERS = (
    ObserverBase,
    AffineQuantizedObserverBase,
    torch.ao.quantization.observer.ObserverBase,
    torch.ao.quantization.observer.AffineQuantizedObserverBase,
)
_PARAMETER_OBSERVERS = (
    PerBlockParamObserver,
    PerChannelParamObserver,
    PerChannelParamObserverWithLossEvaluation,
)
_AFFINE_OBSERVERS = (
    AffineQuantizedObserverBase,
    torch.ao.quantization.observer.AffineQuantizedObserverBase,
)
_QUANTIZE = (
    torch.ops.quantized_decomposed.quantize_per_tensor.default,
    torch.ops.quantized_decomposed.quantize_per_tensor.tensor,
    torch.ops.quantized_decomposed.quantize_per_channel.default,
    torch.ops.torchao.quantize_affine.default,
)


def _consumer_edges(producers):
    return tuple(
        sorted(
            (user.name, str(user.target), user.all_input_nodes.index(producer))
            for producer in producers
            for user in producer.users
        )
    )


def _observers(module):
    for node in module.graph.find_nodes(op="call_module"):
        observer = module.get_submodule(node.target)
        if isinstance(observer, _OBSERVERS):
            producer = node.args[0]
            stack = tuple(producer.meta.get("nn_module_stack", {}).values())
            encoding = (
                (
                    observer.target_dtype,
                    observer.mapping_type,
                    observer.zero_point_domain,
                )
                if isinstance(observer, _AFFINE_OBSERVERS)
                else (
                    observer.dtype,
                    getattr(observer, "qscheme", None),
                    getattr(observer, "ch_axis", None),
                )
            )
            yield (
                producer.op,
                producer.target,
                producer.name if producer.op != "get_attr" else None,
                _consumer_edges((node,)) if producer.op == "get_attr" else (),
                stack,
                type(observer),
                observer.quant_min,
                observer.quant_max,
                encoding,
            ), node.target, observer


def _is_quantize(node):
    target = node.target
    if isinstance(target, torch._ops.OpOverloadPacket):
        target = target.default
    return node.op == "call_function" and target in _QUANTIZE


def _parameter_quantizers(module):
    parameters = dict(module.named_parameters(remove_duplicate=False))
    for node in module.graph.nodes:
        if not _is_quantize(node):
            continue
        value = node.args[0]
        if value.op == "get_attr" and value.target in parameters:
            layout = tuple(
                tuple(arg) if isinstance(arg, (list, tuple)) else arg
                for arg in node.args[1:]
                if not isinstance(arg, torch.fx.Node)
            )
            yield (
                value.target,
                str(node.target),
                layout,
                _consumer_edges(node.users),
            ), node


def _projection(quantizer):
    return next(iter(next(iter(quantizer.users)).users))


class _InitializeMissingObservers(torch.fx.Interpreter):
    def __init__(self, module, matched):
        super().__init__(module)
        self.matched = matched

    def call_module(self, target, args, kwargs):
        if target in self.matched:
            return args[0]
        return super().call_module(target, args, kwargs)


class _ObserverState:
    def __init__(self, observer):
        # Concat observers refer to FX nodes. Retain their statistics without
        # retaining (or copying) the calibration graph.
        self.buffers = {
            name: value.detach().clone() if value is not None else None
            for name, value in observer._buffers.items()
        }
        if isinstance(observer, _PARAMETER_OBSERVERS):
            self.calibrated = observer.calibrated
        if isinstance(observer, _AFFINE_OBSERVERS):
            self.original_dtype = observer.original_dtype
            self.block_size = observer.block_size

    def restore(self, observer):
        for name, value in self.buffers.items():
            observer.register_buffer(name, value.clone() if value is not None else None)
        if isinstance(observer, _PARAMETER_OBSERVERS):
            observer.calibrated = self.calibrated
        if isinstance(observer, _AFFINE_OBSERVERS):
            observer.original_dtype = self.original_dtype
            observer.block_size = self.block_size


@dataclass
class _FrozenParameter:
    codes: torch.Tensor
    encoding: tuple[torch.Tensor, ...]
    activation: AWQActivation | None


class SharedPTQ:
    """Calibrated PT2E observers and frozen parameters shared across decoder shapes."""

    def __init__(self, module):
        self.observers = {}
        states = {}
        for key, _, observer in _observers(module):
            if observer not in states:
                states[observer] = _ObserverState(observer)
            state = states[observer]
            if self.observers.setdefault(key, state) is not state:
                self.observers[key] = None
        self.parameters = {}

    def freeze(self, module, weight_calibration=None, *, calibrate_awq=None):
        module = convert_pt2e(module, fold_quantize=False)
        parameters = list(_parameter_quantizers(module))
        refined = weight_calibration.refine(module) if weight_calibration else {}
        encodings = {}
        awq_quantizers = {}
        for key, node in parameters:
            encodings[key] = tuple(
                module.get_buffer(arg.target)
                for arg in node.args[1:]
                if isinstance(arg, torch.fx.Node)
            )
            if node in refined:
                codes, activation = refined[node]
                if activation is not None:
                    quantizer = activation.apply(module, _projection(node))
                    awq_quantizers[quantizer] = activation
                replace_node_with_constant(module, node, codes)

        constant_fold(module, _is_quantize)
        if awq_quantizers and calibrate_awq is not None:
            self._calibrate_awq_inputs(module, awq_quantizers, calibrate_awq)
        frozen_nodes = {
            node.name: node for node in module.graph.find_nodes(op="get_attr")
        }
        self.parameters = {
            key: _FrozenParameter(
                module.get_buffer(frozen_nodes[node.name].target),
                encodings[key],
                refined[node][1] if node in refined else None,
            )
            for key, node in parameters
            if node.name in frozen_nodes
        }
        return module

    @staticmethod
    def _calibrate_awq_inputs(module, quantizers, calibrate):
        observers = {
            node.name: activation_observer(activation.input_encoding)
            for node, activation in quantizers.items()
        }
        logging.info("Calibrating %d AWQ activation ranges", len(observers))
        calibrate(observe_quantizers(module, observers))
        for node, activation in quantizers.items():
            activation.input_encoding = update_activation_encoding(
                node, observers[node.name]
            )
        module.recompile()

    def convert(self, module, inputs):
        # Match all edges of an aliased observer before reusing the calibrated state.
        matches = {}
        for key, name, _ in _observers(module):
            matches.setdefault(name, set()).add(self.observers.get(key))
        matches = {
            name: next(iter(observers))
            for name, observers in matches.items()
            if len(observers) == 1 and None not in observers
        }
        if any(name not in matches for _, name, _ in _observers(module)):
            logging.info("Initializing observers for deployment-only operations")
            _InitializeMissingObservers(module, matches).run(*inputs)
        for name, state in matches.items():
            state.restore(module.get_submodule(name))

        module = convert_pt2e(module, fold_quantize=False)
        shared = 0
        for key, node in list(_parameter_quantizers(module)):
            parameter = self.parameters.get(key)
            if parameter is None:
                continue
            if parameter.codes.shape == node.args[0].meta["val"].shape:
                for arg, value in zip(
                    (arg for arg in node.args[1:] if isinstance(arg, torch.fx.Node)),
                    parameter.encoding,
                    strict=True,
                ):
                    module.register_buffer(arg.target, value)
                if parameter.activation is not None:
                    parameter.activation.apply(module, _projection(node))
                replace_node_with_constant(module, node, parameter.codes)
                shared += 1
        constant_fold(module, _is_quantize)
        module.delete_all_unused_submodules()
        logging.info("Reused %d frozen PTQ parameters", shared)
        return module
