# This file is part of LuxiInfer.
# Copyright (c) 2026 深圳陆兮科技有限公司 (LuxiTech Co., Ltd.)
# SPDX-License-Identifier: LicenseRef-LuxiTech-NC
#
# See LICENSES/LicenseRef-LuxiTech-NC.txt for the full terms.
# Commercial use requires a separate written license: https://www.luxitech.cn/

"""Layer groups and graph resources in the Qwen v1 export layout."""

from dataclasses import dataclass
import json
import re
import struct

from executorch.examples.qualcomm.oss_scripts.moe.model.ports import (
    check_method_ports,
    method_ports,
)


RUNTIME_FILES = ("cache-encoding.bin", "cos.f32", "sin.f32", "RUNTIME.json")
CONTEXT_FILES = ("graph.qnn", "weights.bin", "WEIGHTS.json")


def layer_methods(layer: int) -> tuple[str, ...]:
    """Return the attention, router and decode method names in v1 export order."""
    return tuple(
        f"layer{layer}_{method}"
        for method in ("prefill_attention", "prefill_router", "decode")
    )


@dataclass(frozen=True)
class LayerGroup:
    """Describe one shared QNN context and its responsibility for the output head."""

    index: int
    layers: range | tuple[int, ...]
    owns_head: bool

    @property
    def name(self) -> str:
        """Return the group directory used in the export tree and package."""
        return f"group{self.index}"

    @property
    def io_files(self) -> tuple[str, ...]:
        """List the per-method tensor ordering files required by the runner."""
        return tuple(
            f"{method}.io" for layer in self.layers for method in layer_methods(layer)
        )


@dataclass(frozen=True)
class ModelArchitecture:
    """Describe the checkpoint dimensions and maximum layers per shared context."""

    layers: int
    group_size: int
    hidden_size: int
    experts: int
    top_k: int

    @property
    def layer_groups(self) -> tuple[LayerGroup, ...]:
        """Partition the layers and assign the output head to the final group."""
        if self.layers < 1 or self.group_size < 1:
            raise ValueError("Layer count and group size must be positive")
        return tuple(
            LayerGroup(
                index,
                range(start, min(start + self.group_size, self.layers)),
                start + self.group_size >= self.layers,
            )
            for index, start in enumerate(range(0, self.layers, self.group_size))
        )


QWEN35 = ModelArchitecture(
    layers=40, group_size=4, hidden_size=2048, experts=256, top_k=8
)

LINEAR_ATTENTION = "linear_attention"
FULL_ATTENTION = "full_attention"
LEGACY_LAYER_TYPES = tuple(
    FULL_ATTENTION if (layer + 1) % 4 == 0 else LINEAR_ATTENTION
    for layer in range(QWEN35.layers)
)


def validate_layer_types(values, count):
    if not isinstance(values, (list, tuple)) or len(values) != count:
        raise ValueError(f"Expected {count} entries in layer_types")
    if any(kind not in (LINEAR_ATTENTION, FULL_ATTENTION) for kind in values):
        raise ValueError("layer_types must contain linear_attention or full_attention")
    return tuple(values)


def checkpoint_layer_types(config):
    """Resolve the HF text architecture before building calibration or shared graphs."""
    if not isinstance(config, dict):
        raise ValueError("Expected a checkpoint configuration object")
    text = config.get("text_config", config)
    if not isinstance(text, dict):
        raise ValueError("Expected a text configuration object")
    count = text.get("num_hidden_layers", QWEN35.layers)
    if type(count) is not int or count != QWEN35.layers:
        raise ValueError(f"The Qwen MoE backend requires {QWEN35.layers} text layers")
    if "layer_types" in text:
        return validate_layer_types(text["layer_types"], QWEN35.layers)
    if "full_attention_interval" not in text:
        return LEGACY_LAYER_TYPES
    interval = text["full_attention_interval"]
    if type(interval) is not int or interval < 1:
        raise ValueError("full_attention_interval must be a positive integer")
    return tuple(
        FULL_ATTENTION if (layer + 1) % interval == 0 else LINEAR_ATTENTION
        for layer in range(QWEN35.layers)
    )


def group_layer_types(manifest):
    """Return attention types in the group's published layer order."""
    layers = manifest["layers"]
    if "layer_types" in manifest:
        return validate_layer_types(manifest["layer_types"], len(layers))
    return tuple(LEGACY_LAYER_TYPES[layer] for layer in layers)


def check_io_order(path, inputs, outputs, *, graph=None):
    raw = path.read_bytes()
    if len(raw) != 4 * (2 + inputs + outputs):
        raise ValueError(f"{path}: malformed graph IO order")
    order = struct.unpack("<" + "I" * (len(raw) // 4), raw)
    if (
        order[:2] != (inputs, outputs)
        or sorted(order[2 : 2 + inputs]) != list(range(inputs))
        or sorted(order[2 + inputs :]) != list(range(outputs))
    ):
        raise ValueError(f"{path}: incompatible graph IO order")
    if isinstance(graph, dict):
        for field, indices in (
            ("input_order", order[2 : 2 + inputs]),
            ("output_order", order[2 + inputs :]),
        ):
            if field in graph and graph[field] != list(indices):
                raise ValueError(f"{path}: {field} differs from GRAPHS.json")


def group_context(directory, manifest, *, source_sha256=None):
    """Resolve the one shared context and optionally verify its source image."""
    contexts = manifest.get("contexts")
    if not isinstance(contexts, dict) or len(contexts) != 1:
        raise ValueError(f"{directory}: expected one shared context in GRAPHS.json")
    name, digest = next(iter(contexts.items()))
    if (
        not isinstance(name, str)
        or name in ("", ".", "..")
        or "/" in name
        or "\x00" in name
        or not isinstance(digest, str)
        or not re.fullmatch(r"[a-f0-9]{64}", digest)
    ):
        raise ValueError(f"{directory}: invalid shared context name or SHA-256")
    if source_sha256 is not None and source_sha256 != digest:
        raise ValueError(f"{directory}: source SHA-256 does not match GRAPHS.json")
    return name


def check_group_weights(directory, manifest):
    report = json.loads((directory / "WEIGHTS.json").read_bytes())
    digest = report.get("source_sha256") if isinstance(report, dict) else None
    if not isinstance(digest, str):
        raise ValueError(f"{directory}: missing source SHA-256 in WEIGHTS.json")
    group_context(directory, manifest, source_sha256=digest)


def check_group_io(directory, manifest, model_layer_types):
    layers = manifest["layers"]
    types = group_layer_types(manifest)
    if types != tuple(model_layer_types[layer] for layer in layers):
        raise ValueError(
            f"Shared {directory.name}: layer_types differ from model configuration"
        )
    valid_length = bool(manifest.get("prefill_valid_length", False))
    for layer, kind in zip(layers, types):
        full_attention = kind == FULL_ATTENTION
        for name in layer_methods(layer):
            required = method_ports(name.split("_", 1)[1], full_attention, valid_length)
            graph = (manifest.get("graphs") or {}).get(name, {})
            ports = required
            if isinstance(graph, dict) and "ports" in graph:
                ports = graph["ports"]
                check_method_ports(name, ports, required)
            check_io_order(
                directory / f"{name}.io",
                len(ports["inputs"]),
                len(ports["outputs"]),
                graph=graph,
            )


def compiled_groups(root, indices=None):
    """Resolve layer ownership from the graph manifests emitted by the compiler."""
    if indices is None:
        manifests = sorted(root.glob("group*/GRAPHS.json"))
    else:
        manifests = [root / f"group{i}/GRAPHS.json" for i in indices]
    groups = []
    seen = set()
    declared_types = set()
    for path in manifests:
        name = path.parent.name
        if not re.fullmatch(r"group(0|[1-9][0-9]*)", name):
            raise ValueError(f"Invalid Qwen group directory: {name}")
        metadata = json.loads(path.read_text())
        if "operators" in metadata:
            operators = metadata["operators"]
            if not isinstance(operators, dict):
                raise ValueError(f"Invalid operator table in {path}")
            for target, entry in operators.items():
                if (
                    not target
                    or not isinstance(entry, dict)
                    or not all(
                        isinstance(entry.get(key), str) and entry[key]
                        for key in ("provider", "package", "op_type")
                    )
                    or not re.fullmatch(r"[a-zA-Z_][a-zA-Z0-9_]*", entry["provider"])
                ):
                    raise ValueError(
                        f"Invalid operator registration for {target!r} in {path}"
                    )
        layers = tuple(metadata["layers"])
        if not layers or any(
            type(i) is not int or i not in range(QWEN35.layers) for i in layers
        ):
            raise ValueError(f"Invalid layers in {path}")
        if len(set(layers)) != len(layers) or seen.intersection(layers):
            raise ValueError(f"Duplicate layer ownership in {path}")
        seen.update(layers)
        group_layer_types(metadata)
        declared_types.add("layer_types" in metadata)
        group = LayerGroup(int(name[5:]), layers, QWEN35.layers - 1 in layers)
        methods = metadata.get("graphs")
        if methods is None:
            methods = [io.stem for io in path.parent.glob("*.io")]
        elif not isinstance(methods, dict):
            raise ValueError(f"Invalid graph table in {path}")
        if set(methods) != {m for layer in layers for m in layer_methods(layer)}:
            raise ValueError(f"Graph methods disagree with layer ownership in {path}")
        groups.append(group)
    if len(declared_types) > 1:
        raise ValueError(f"Mixed explicit and legacy layer_types in {root}")
    if indices is None and seen != set(range(QWEN35.layers)):
        raise ValueError(f"Incomplete Qwen layer coverage in {root}")
    return tuple(sorted(groups, key=lambda group: group.index))
