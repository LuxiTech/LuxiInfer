# This file is part of LuxiInfer.
# Copyright (c) 2026 深圳陆兮科技有限公司 (LuxiTech Co., Ltd.)
# SPDX-License-Identifier: LicenseRef-LuxiTech-NC
#
# See LICENSES/LicenseRef-LuxiTech-NC.txt for the full terms.
# Commercial use requires a separate written license: https://www.luxitech.cn/

import argparse
import hashlib
import json
from pathlib import Path
import struct
from dataclasses import dataclass, replace

from executorch.examples.qualcomm.oss_scripts.moe.model.qwen35 import (
    add_model_config_argument,
    load_model_config,
)
from executorch.examples.qualcomm.oss_scripts.moe.model.layout import (
    FULL_ATTENTION,
    LINEAR_ATTENTION,
    QWEN35,
    layer_methods,
)
from executorch.examples.qualcomm.oss_scripts.moe.target import PREFILL_GDN_CORES
from executorch.examples.qualcomm.oss_scripts.moe.model.ports import method_ports
from executorch.examples.qualcomm.oss_scripts.moe.wrappers.op_packages import (
    capture_methods,
    group_op_package,
    operator_catalog,
)
from executorch.examples.qualcomm.oss_scripts.moe.wrappers.config import (
    DEFAULT_ATTENTION_CORE,
)


@dataclass
class LayerMethods:
    operators: frozenset[str]
    methods: dict
    ports: dict
    router_calibration: dict | None
    attention_cache: dict | None
    chunk_calls: int


def load_attention_front(path, layer_type):
    import torch

    module = torch.export.load(path).module()
    count = sum(node.op == "placeholder" for node in module.graph.nodes)
    expected = {FULL_ATTENTION: 6, LINEAR_ATTENTION: 3}[layer_type]
    if count != expected:
        raise ValueError(
            f"{path}: {layer_type} expects {expected} inputs, found {count}"
        )
    return module


def build_layer_methods(args, settings, layer, catalog):
    import torch
    import executorch.examples.qualcomm.custom_op.deltanet  # noqa: F401
    from executorch.examples.qualcomm.oss_scripts.moe.model.attention import (
        fp16_attention_core,
        mapped_attention_front,
    )
    from executorch.examples.qualcomm.oss_scripts.moe.wrappers.graph_utils import (
        resize_attention,
    )
    from executorch.examples.qualcomm.oss_scripts.moe.wrappers.prefill import (
        padded_prefill_front,
    )
    from executorch.examples.qualcomm.oss_scripts.moe.model.moe_layer import (
        FusedFront,
        HalfRouter,
        QuantizedFusedFront,
    )
    from executorch.examples.qualcomm.oss_scripts.moe.quantize.recipe import (
        validate_router_graph,
        validate_router_source,
    )

    layer_type = settings.layer_types[layer]
    full_attention = layer_type == FULL_ATTENTION
    attention_method, router_method, decode_method = layer_methods(layer)
    ports = {
        name: method_ports(name.split("_", 1)[1], full_attention)
        for name in (attention_method, router_method, decode_method)
    }
    attention_cache = router_calibration = None
    if settings.quantization.attention == "gptq":
        calibration = json.loads(
            (args.prefill_source / f"layer{layer}/GPTQ.json").read_text()
        )
        if (
            calibration.get("source") != "safetensors"
            or calibration.get("method") != "all_projection_gptq"
        ):
            raise ValueError(
                f"Layer {layer} is missing fresh all-projection GPTQ provenance"
            )
    prefill = load_attention_front(
        args.prefill_source / f"layer{layer}/front-qdq.pt2", layer_type
    )
    mapped_attention = full_attention and args.attention_core == "valid_online"
    if mapped_attention:
        prefill, prefill_inputs, record, ports[attention_method]["inputs"] = (
            mapped_attention_front(prefill, args.capacity)
        )
        attention_cache = {
            key: value for key, value in record.items() if key != "encodings"
        }
        attention_cache["prefill"] = record["encodings"]
    else:
        prefill_inputs = tuple(
            torch.zeros(node.meta["val"].shape)
            for node in prefill.graph.nodes
            if node.op == "placeholder"
        )
        prefill, prefill_inputs = padded_prefill_front(
            prefill, prefill_inputs, args.capacity, args.prefill_gdn_core
        )
    chunk_calls = sum(
        str(node.target) == "qnn_custom_ops.chunk.default"
        for node in prefill.graph.nodes
    )
    if (
        args.prefill_gdn_core == "chunk128_hmx"
        and not full_attention
        and chunk_calls != 1
    ):
        raise ValueError(f"Layer {layer}: expected one fused AR128 Chunk")
    decode = load_attention_front(
        args.decode_source / f"layer{layer}/decode-qdq.pt2", layer_type
    )
    if mapped_attention:
        decode, decode_inputs, record, ports[decode_method]["inputs"] = (
            mapped_attention_front(decode, args.capacity)
        )
        if record["query_heads"] != attention_cache["query_heads"]:
            raise ValueError(f"Layer {layer}: prefill/decode query heads disagree")
        attention_cache["decode"] = record["encodings"]
    else:
        decode_inputs = resize_attention(decode, args.capacity)
        if full_attention:
            fp16_attention_core(decode, decode_inputs)
    constants = args.prefill_source / f"layer{layer}/moe-constants.npz"
    if args.router_qdq:
        router_calibration = validate_router_source(
            args.router_qdq / f"layer{layer}",
            settings.quantization.router_gptq_damping,
        )
        router = torch.export.load(
            args.router_qdq / f"layer{layer}/router-ar128-qdq.pt2"
        ).module()
        decode_router = torch.export.load(
            args.router_qdq / f"layer{layer}/router-ar1-qdq.pt2"
        ).module()
        validate_router_graph(router)
        validate_router_graph(decode_router)
        decoder = QuantizedFusedFront(decode, decode_router)
    else:
        router = HalfRouter(constants)
        decoder = FusedFront(decode, constants)
    methods = {
        attention_method: (prefill, prefill_inputs),
        router_method: (router, (torch.zeros(1, 128, 2048),)),
        decode_method: (decoder, decode_inputs),
    }
    methods, operators = capture_methods(methods, catalog)
    return LayerMethods(
        methods=methods,
        operators=operators,
        ports=ports,
        router_calibration=router_calibration,
        attention_cache=attention_cache,
        chunk_calls=chunk_calls,
    )


def compile_group(args, settings, layers, package):
    import torch
    from executorch.backends.qualcomm._passes.qnn_pass_manager import (
        get_qnn_pass_manager_cls,
    )
    from executorch.backends.qualcomm._passes.tag_quant_io import TagQuantIO
    from executorch.backends.qualcomm.serialization.qc_schema import (
        QcomChipset,
        QnnExecuTorchBackendType,
    )
    from executorch.backends.qualcomm.utils.constants import (
        QCOM_PASS_ACTIVATE_KEY,
        QCOM_PASS_ARGS_KWARGS_DEFAULTS_KEY,
    )
    from executorch.backends.qualcomm.utils.utils import (
        generate_htp_compiler_spec,
        generate_qnn_executorch_compiler_spec,
        to_edge_transform_and_lower_to_qnn,
    )

    specs = generate_qnn_executorch_compiler_spec(
        QcomChipset[settings.target.soc_model],
        generate_htp_compiler_spec(use_fp16=False, use_weight_sharing=True),
        shared_buffer=True,
        op_package_options=package,
    )
    jobs = get_qnn_pass_manager_cls(
        QnnExecuTorchBackendType.kHtpBackend
    ).get_capture_program_passes()
    state_shapes = {(1, 8192, 4), (1, 32, 128, 128)}
    for length in (1, 128, args.capacity, args.capacity - 1):
        state_shapes.update({(1, 2, 256, length), (1, 2, length, 256)})

    def tag(node):
        value = node.meta.get("val")
        if (
            isinstance(value, torch.Tensor)
            and tuple(value.shape) in state_shapes
            and (
                node.op == "placeholder"
                or any(user.op == "output" for user in node.users)
            )
        ):
            return torch.uint16

    jobs[TagQuantIO][QCOM_PASS_ACTIVATE_KEY] = True
    jobs[TagQuantIO][QCOM_PASS_ARGS_KWARGS_DEFAULTS_KEY]["get_quant_io_dtype_fn"] = tag
    models, examples = {}, {}
    for layer in layers.values():
        for name, (model, inputs) in layer.methods.items():
            models[name] = model
            examples[name] = inputs
    manager = to_edge_transform_and_lower_to_qnn(
        models, examples, specs, passes_job=jobs
    )
    args.output.mkdir(parents=True, exist_ok=True)
    path = args.output / "methods.pte"
    with path.open("wb") as handle:
        manager.to_executorch().write_to_file(handle)
    return path


def write_group_artifacts(path, output, qnn):
    from executorch.exir._serialize._program import deserialize_pte_binary
    from executorch.exir.schema import DelegateCall

    program = deserialize_pte_binary(path.read_bytes()).program
    graphs = {}
    payloads = set()
    shared_context = digest = None
    for plan in program.execution_plan:
        instructions = [
            instruction.instr_args
            for chain in plan.chains
            for instruction in chain.instructions
        ]
        if len(instructions) != 1 or not isinstance(instructions[0], DelegateCall):
            raise ValueError(f"{plan.name}: expected one QNN delegate")
        call = instructions[0]
        delegate = plan.delegates[call.delegate_index]
        payload = program.backend_delegate_data[delegate.processed.index].data
        # Restoring a shared PTE segment can give each method its own delegate index.
        if payload not in payloads:
            binary = memoryview(qnn.StripProtocol(payload))
            current = hashlib.sha256(binary).hexdigest()
            if digest is None:
                shared_context, digest = binary, current
            elif current != digest:
                raise ValueError("Shared methods must refer to one context")
            payloads.add(payload)
        count = len(plan.inputs)
        graphs[plan.name] = dict(
            context="context0.bin",
            input_order=[call.args[:count].index(i) for i in plan.inputs],
            output_order=[call.args[count:].index(i) for i in plan.outputs],
        )

    if shared_context is None:
        raise ValueError("Shared methods must refer to one context")
    (output / "context0.bin").write_bytes(shared_context)
    for name, graph in graphs.items():
        inputs, outputs = graph["input_order"], graph["output_order"]
        values = (len(inputs), len(outputs), *inputs, *outputs)
        (output / f"{name}.io").write_bytes(struct.pack(f"<{len(values)}I", *values))
    return graphs, {"context0.bin": digest}


def main():
    parser = argparse.ArgumentParser(
        description="Compile a small group of AR128/AR1 layers with shared constants"
    )
    add_model_config_argument(parser)
    parser.add_argument("--model-family", default="qwen35")
    parser.add_argument("--prefill-source", type=Path, required=True)
    parser.add_argument("--decode-source", type=Path, required=True)
    parser.add_argument("--router-qdq", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--layers", type=int, nargs="+")
    parser.add_argument("--max-seq-len", "--capacity", dest="capacity", type=int)
    parser.add_argument("--qnn-binding", type=Path)
    parser.add_argument("--op-package-host", type=Path, required=True)
    parser.add_argument("--op-package-device", required=True)
    parser.add_argument(
        "--prefill-gdn-core",
        choices=PREFILL_GDN_CORES,
        help="Default: chunk128_hmx on SM8750 and SM8850; "
        "chunked_mixed_fp16 on other targets",
    )
    parser.add_argument("--gdn-state-vtcm", action="store_true")
    parser.add_argument(
        "--attention-core",
        choices=("sdk", "valid_online"),
        default=DEFAULT_ATTENTION_CORE,
    )
    args = parser.parse_args()
    args.layers = args.layers or list(QWEN35.layer_groups[0].layers)
    settings = load_model_config(args.model_config)
    args.prefill_gdn_core = (
        args.prefill_gdn_core or settings.target.default_prefill_gdn_core
    )
    try:
        settings.target.check_prefill_gdn_core(args.prefill_gdn_core)
    except ValueError as error:
        parser.error(str(error))
    args.capacity = args.capacity or settings.context.max_seq_len
    settings = replace(
        settings, context=replace(settings.context, max_seq_len=args.capacity)
    ).validate()
    if bool(args.router_qdq) != (settings.quantization.router_shared == "w8a16_gptq"):
        parser.error(
            "w8a16_gptq needs --router-qdq; fp16 uses checkpoint constants without --router-qdq"
        )
    if len(set(args.layers)) != len(args.layers) or not args.layers:
        parser.error("Select distinct layers for this context")
    if any(layer not in range(QWEN35.layers) for layer in args.layers):
        parser.error("Layer IDs must be 0..39")
    from executorch.examples.qualcomm.oss_scripts.moe.wrappers.binding import (
        load_binding,
    )

    qnn = load_binding(args.qnn_binding)
    import torch

    torch.set_grad_enabled(False)
    torch.set_num_threads(4)
    from executorch.examples.qualcomm.oss_scripts.moe import create_model

    catalog = operator_catalog(
        args.op_package_host,
        args.op_package_device,
        args.gdn_state_vtcm,
        create_model(args.model_family).extra_op_packages(settings.target),
    )
    layers = {
        layer: build_layer_methods(args, settings, layer, catalog) for layer in args.layers
    }
    package, operators = group_op_package(layers, catalog)
    path = compile_group(args, settings, layers, package)
    graphs, contexts = write_group_artifacts(path, args.output, qnn)
    for built in layers.values():
        for name, roles in built.ports.items():
            graphs[name]["ports"] = roles
    from executorch.examples.qualcomm.oss_scripts.moe.utils import (
        validate_qnn_io_memory,
    )

    has_gdn = any(settings.layer_types[i] == LINEAR_ATTENTION for i in layers)
    report = dict(
        **validate_qnn_io_memory(args.output / "context0.bin"),
        target=settings.target.to_dict(),
        compile_settings=settings.compile_settings(),
        model_configuration=settings.to_dict(),
        layers=args.layers,
        layer_types=[settings.layer_types[i] for i in args.layers],
        capacity=args.capacity,
        router="w8a16_gptq" if args.router_qdq else "fp16",
        router_calibration={
            i: layer.router_calibration
            for i, layer in layers.items()
            if layer.router_calibration is not None
        },
        weight_sharing=True,
        operators=operators,
        prefill_core=args.prefill_gdn_core if has_gdn else None,
        prefill_gdn_layout=(
            "heads_silu_token_norm" if has_gdn and args.prefill_gdn_core == "chunk128_hmx" else None
        ),
        prefill_chunk_calls={str(i): layer.chunk_calls for i, layer in layers.items()},
        attention_core=args.attention_core,
        attention_cache={
            str(i): layer.attention_cache
            for i, layer in layers.items()
            if layer.attention_cache is not None
        },
        gdn_state_dtype=settings.cache.gdn_state_dtype,
        gdn_state_vtcm=args.gdn_state_vtcm,
        prefill_valid_length=True,
        prefill_history=args.capacity,
        io_order="QNN input_N_/output_N_ name IDs; resolve against runtime tensor metadata",
        graphs=graphs,
        contexts=contexts,
    )
    (args.output / "GRAPHS.json").write_text(json.dumps(report, indent=2) + "\n")
    print("SHARED_CONTEXT_READY", json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
