# This file is part of LuxiInfer.
# Copyright (c) 2026 深圳陆兮科技有限公司 (LuxiTech Co., Ltd.)
# SPDX-License-Identifier: LicenseRef-LuxiTech-NC
#
# See LICENSES/LicenseRef-LuxiTech-NC.txt for the full terms.
# Commercial use requires a separate written license: https://www.luxitech.cn/

"""Serialize the external-weight MoE execution plan as part of export."""

import argparse
import hashlib
import json
from pathlib import Path
import struct

from dataclasses import replace


from executorch.examples.qualcomm.oss_scripts.moe.model.layout import (
    check_group_io,
    compiled_groups,
    group_layer_types,
    LINEAR_ATTENTION,
)
from executorch.examples.qualcomm.oss_scripts.moe.model.qwen35 import (
    add_model_config_argument,
    load_model_config,
    shared_model_signature,
)


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Pack calibrated per-layer QNN binaries into a complete 40-layer MoE PTE plan"
    )
    add_model_config_argument(parser)
    parser.add_argument(
        "--quiet", action="store_true", help="Suppress per-stage packing output"
    )
    parser.add_argument("--max-seq-len", type=int)
    parser.add_argument("--phase", choices=["prefill", "decode"], required=True)
    parser.add_argument("--cache-encoding", type=Path, help="Required for decode")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--prefill-tokens",
        type=int,
        default=128,
        help="Host workspace token bound; QNN and Native kernels remain AR128",
    )
    parser.add_argument(
        "--shared-model",
        type=Path,
        required=True,
        help="Shared four-layer context groups",
    )
    args = parser.parse_args(argv)
    settings = load_model_config(args.model_config)
    settings = replace(
        settings,
        context=replace(
            settings.context,
            max_seq_len=args.max_seq_len or settings.context.max_seq_len,
        ),
    ).validate()
    if (
        args.prefill_tokens < 128
        or args.prefill_tokens > settings.prefill_workspace_tokens
        or args.prefill_tokens % 128
    ):
        parser.error("Invalid prefill workspace bound")
    if args.phase == "decode" and args.cache_encoding is None:
        parser.error("Decode packing requires --cache-encoding")
    prefill_cores = set()
    gdn_layouts = set()
    groups = compiled_groups(args.shared_model)
    directories = {
        layer: args.shared_model / group.name
        for group in groups
        for layer in group.layers
    }
    for group in groups:
        manifest = json.loads(
            (args.shared_model / group.name / "GRAPHS.json").read_text()
        )
        settings.target.check_manifest(manifest)
        try:
            check_group_io(
                args.shared_model / group.name, manifest, settings.layer_types
            )
        except ValueError as error:
            parser.error(str(error))
        if LINEAR_ATTENTION in group_layer_types(manifest):
            core = manifest.get("prefill_core", "chunked_mixed_fp16")
            try:
                settings.target.check_prefill_gdn_core(core)
            except ValueError as error:
                parser.error(str(error))
            prefill_cores.add(core)
            gdn_layouts.add(manifest.get("gdn_state_vtcm", False))
        if (
            manifest["layers"] != list(group.layers)
            or manifest["capacity"] != settings.context.max_seq_len
            or manifest["router"] != settings.quantization.router_shared
            or not manifest["weight_sharing"]
        ):
            parser.error(f"Shared {group.name} does not match the selected model")
        if not settings.matches_compile_settings(manifest.get("compile_settings")):
            parser.error(
                f"Shared {group.name}: compiled quantization/KV/context mismatch"
            )
    if len(gdn_layouts) > 1:
        parser.error("Shared groups must select one GDN state layout")
    from executorch.exir._serialize._program import (
        PTEFile,
        serialize_pte_binary,
    )
    from executorch.exir.scalar_type import ScalarType
    from executorch.exir.schema import (
        AllocationDetails,
        BackendDelegate,
        BackendDelegateDataReference,
        BackendDelegateInlineData,
        Buffer,
        Chain,
        ContainerMetadata,
        DataLocation,
        DelegateCall,
        EValue,
        ExecutionPlan,
        Instruction,
        Program,
        SubsegmentOffsets,
        Tensor,
        TensorShapeDynamism,
    )

    decode = args.phase == "decode"
    ar_len = 1 if decode else args.prefill_tokens
    hidden_bytes = ar_len * 2048 * 4
    route_bytes = max(4096, ar_len * 8 * 4)
    offsets = dict(
        chain=0,
        norm=hidden_bytes,
        residual=2 * hidden_bytes,
        shared=3 * hidden_bytes,
        ids=4 * hidden_bytes,
        scores=4 * hidden_bytes + route_bytes,
        logits=4 * hidden_bytes + 2 * route_bytes,
    )
    values, instructions, delegates, blobs, records = [], [], [], [], []

    def tensor(shape, slot=None, dtype=ScalarType.FLOAT):
        allocation = AllocationDetails(1, offsets[slot], 0) if slot else None
        value = Tensor(
            dtype,
            0,
            shape,
            list(range(len(shape))),
            False,
            0,
            0,
            allocation,
            (
                TensorShapeDynamism.DYNAMIC_BOUND
                if not decode and len(shape) > 1 and shape[1] == ar_len
                else TensorShapeDynamism.STATIC
            ),
        )
        values.append(EValue(value))
        return len(values) - 1

    def stage(kind, layer, arguments):
        primary = args.cache_encoding if decode and kind == 0 else None
        auxiliary = (
            directories[layer] / f"layer{layer}_decode.io"
            if decode and kind == 1
            else None
        )
        data = primary.read_bytes() if primary else b""
        aux = auxiliary.read_bytes() if auxiliary else b""
        offset = (128 + len(data) + 127) & ~127
        magic = b"Q36DECO1" if decode else b"Q36PREF1"
        header = struct.pack(
            "<8sIIIIQQQ",
            magic,
            3 if decode else 4,
            kind,
            layer,
            ar_len,
            len(data),
            offset,
            len(aux),
        )
        blob = header.ljust(128, b"\0") + data
        if aux:
            blob = blob.ljust(offset, b"\0") + aux
        index = len(delegates)
        blobs.append(BackendDelegateInlineData(blob))
        backend = "Qwen36DecodeStage" if decode else "Qwen36PrefillStage"
        delegates.append(
            BackendDelegate(
                backend,
                BackendDelegateDataReference(DataLocation.INLINE, index),
                [],
            )
        )
        instructions.append(Instruction(DelegateCall(index, arguments)))
        records.append(
            dict(
                kind=kind,
                layer=layer,
                binary=str(primary) if primary else None,
                sha256=hashlib.sha256(data).hexdigest() if data else None,
            )
        )
        if not args.quiet:
            print("STAGE", index, kind, layer, len(blob), flush=True)

    tokens = tensor([1, ar_len], dtype=ScalarType.LONG)
    position = tensor([1], dtype=ScalarType.LONG) if decode else None
    hidden = tensor([1, ar_len, 2048], "chain")
    stage(
        0,
        0,
        [tokens, position, hidden] if decode else [tokens, hidden],
    )
    for layer in sorted(directories):
        norm, residual = tensor([1, ar_len, 2048], "norm"), tensor(
            [1, ar_len, 2048], "residual"
        )
        stage(1, layer, [hidden, norm, residual])
        ids = tensor([1, ar_len, 8], "ids", ScalarType.INT)
        scores, shared = tensor([1, ar_len, 8], "scores"), tensor(
            [1, ar_len, 2048], "shared"
        )
        stage(2, layer, [norm, ids, scores, shared])
        next_hidden = tensor([1, ar_len, 2048], "chain")
        stage(3, layer, [norm, ids, scores, shared, residual, next_hidden])
        hidden = next_hidden
    logits = tensor([1, 1, 248320], "logits")
    stage(4, 0, [hidden, logits])
    assert len(instructions) == 2 + 3 * len(directories)
    signature = shared_model_signature(args.shared_model)
    plan = ExecutionPlan(
        "decode_forward" if decode else "prefill_forward",
        ContainerMetadata("", ""),
        values,
        [tokens, position] if decode else [tokens],
        [logits, hidden],
        [Chain([], [], instructions, None)],
        [],
        delegates,
        [0, offsets["logits"] + 248320 * 4],
    )
    program = Program(0, [plan], [Buffer(b"")], blobs, [], SubsegmentOffsets(0, []))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("wb") as file:
        serialize_pte_binary(
            PTEFile(program),
            extract_delegate_segments=True,
            delegate_alignment=128,
        ).write_to_file(file)
    args.output.with_suffix(".json").write_text(
        json.dumps(
            dict(
                phase=args.phase,
                target=settings.target.to_dict(),
                ar_len=1 if decode else 128,
                plan_tokens=ar_len,
                dynamic_sequence=not decode,
                requested_prefill_tokens=args.prefill_tokens,
                prefill_order="layer_major",
                prefill_core=(
                    next(iter(prefill_cores)) if len(prefill_cores) == 1 else None
                ),
                gdn_state_vtcm=next(iter(gdn_layouts), False),
                compile_settings=settings.compile_settings(),
                shared_signature=signature,
                cache_encoding_sha256=(
                    hashlib.sha256(args.cache_encoding.read_bytes()).hexdigest()
                    if decode
                    else None
                ),
                layers=len(directories),
                weight_mode="external_shared",
                shared_model=str(args.shared_model),
                stages=records,
            ),
            indent=2,
        )
        + "\n"
    )
    print("EXPORTED", args.output, args.output.stat().st_size, flush=True)


if __name__ == "__main__":
    main()
