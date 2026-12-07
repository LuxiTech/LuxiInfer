# This file is part of LuxiInfer.
# Copyright (c) 2026 深圳陆兮科技有限公司 (LuxiTech Co., Ltd.)
# SPDX-License-Identifier: LicenseRef-LuxiTech-NC
#
# See LICENSES/LicenseRef-LuxiTech-NC.txt for the full terms.
# Commercial use requires a separate written license: https://www.luxitech.cn/

import json
import struct
import hashlib

from executorch.examples.qualcomm.oss_scripts.moe.model.layout import (
    QWEN35,
    FULL_ATTENTION,
    LINEAR_ATTENTION,
    group_layer_types,
    compiled_groups,
    checkpoint_layer_types,
    check_group_io,
    check_group_weights,
    check_io_order,
)
from executorch.examples.qualcomm.oss_scripts.moe.build_manifest import (
    validate_runtime_build,
)
from executorch.examples.qualcomm.oss_scripts.moe.inference.plans import check_plan
from executorch.examples.qualcomm.oss_scripts.moe.package import EXTRACT_STATE
from executorch.examples.qualcomm.oss_scripts.moe.utils import (
    runtime_assets,
    validate_rope,
)
from executorch.examples.qualcomm.oss_scripts.moe.wrappers.weights import (
    verify_separated_context,
)


def decode_layer_dir(args, layer):
    directory = (
        f"assets/context{args.decode_capacity}-fused"
        if args.model_settings.layer_types[layer] == FULL_ATTENTION
        else "assets/gdn-fused"
    )
    return args.artifacts / directory / f"layer{layer}"


def check_shared_head(args):
    if args.package_manifest is not None:
        for name in ("graph.qnn", "weights.bin", "WEIGHTS.json"):
            path = args.shared_model / "head" / name
            resource = path.resolve().relative_to(args.artifacts.resolve()).as_posix()
            expected = args.package_manifest["files"].get(resource)
            if expected is None:
                raise ValueError(f"Packaged model is missing head resource: {resource}")
            with path.open("rb") as file:
                digest = hashlib.file_digest(file, "sha256").hexdigest()
            if path.stat().st_size != expected["bytes"] or digest != expected["sha256"]:
                raise ValueError(f"Corrupt packaged head resource: {resource}")
        return
    if (args.artifacts / EXTRACT_STATE).is_file():
        verify_separated_context(args.shared_model / "head")
        return
    head = json.loads((args.artifacts / "head/HEAD.json").read_text())
    args.model_settings.target.check_manifest(head)
    provenance = json.loads((args.shared_model / "head/WEIGHTS.json").read_text())
    with (args.artifacts / "head/head.bin").open("rb") as file:
        digest = hashlib.file_digest(file, "sha256").hexdigest()
    if (
        head["quantization"]["method"] != "all_projection_gptq"
        or digest != provenance["source_sha256"]
    ):
        raise ValueError("Shared head does not match the calibrated GPTQ head")


def check_shared_model(args, *, verify_contexts=False):
    settings = args.model_settings
    gdn_layouts = set()
    for group in compiled_groups(args.shared_model):
        directory = args.shared_model / group.name
        manifest = json.loads((directory / "GRAPHS.json").read_text())
        settings.target.check_manifest(manifest)
        check_group_io(directory, manifest, settings.layer_types)
        if LINEAR_ATTENTION in group_layer_types(manifest):
            core = manifest.get("prefill_core")
            settings.target.check_prefill_gdn_core(core)
            gdn_layouts.add(manifest.get("gdn_state_vtcm", False))
        valid_length = bool(manifest.get("prefill_valid_length", False))
        if not valid_length:
            raise ValueError(
                "Re-export the shared graphs for native chat: AR128 valid-length input is required"
            )
        expected = list(group.layers)
        if (
            manifest["layers"] != expected
            or manifest["capacity"] != args.decode_capacity
            or not manifest["weight_sharing"]
            or manifest["router"] != settings.quantization.router_shared
        ):
            raise ValueError(f"Shared {group.name}: layer/capacity mismatch")
        if (
            "compile_settings" in manifest or settings.quantization.attention == "gptq"
        ) and not settings.matches_compile_settings(manifest.get("compile_settings")):
            raise ValueError(
                f"Shared {group.name}: quantization/KV/context differs from --model-config"
            )
        check_group_weights(directory, manifest)
        if verify_contexts:
            verify_separated_context(directory)
    if len(gdn_layouts) > 1:
        raise ValueError("Shared groups must use the same GDN state layout")
    if settings.quantization.head == "w4a16_gptq":
        check_shared_head(args)


def check_expert_bank(bank, quantization, layer):
    recipe = bank.get("quantization_config", {})
    if quantization.expert_gptq_only and (
        recipe.get("gptq_only") is not True
        or len(bank.get("details", [])) != 256
        or any(d.get("selected_method") != 3 for d in bank["details"])
    ):
        raise ValueError(
            f"Layer {layer}: the selected recipe requires GPTQ for every GU/down matrix"
        )
    if bank.get("calibration_source") is None:
        calibrated = bank.get("sequential") is True
    else:
        calibrated = (
            bank.get("calibration_source") == "original_model"
            and bank.get("sequential") is False
            and bank.get("calibration_dtype") == quantization.calibration_dtype
            and recipe.get("calibration_source") == "original_model"
            and recipe.get("calibration_dtype") == quantization.calibration_dtype
            and recipe.get("calibration_norm") == "original_model"
            and bank.get("full_expert_scale_reconstruction") is True
        )
    if (
        bank.get("codebook") != [-7, -2, 2, 7]
        or not calibrated
        or (bank.get("bits"), bank.get("gu_group"), bank.get("down_group"))
        != (2, 1024, 512)
    ):
        raise ValueError(
            f"Layer {layer} requires reconstructed W2 weights with compatible calibration metadata"
        )


def check_artifacts(args):
    if (
        args.model_settings.quantization.embedding == "int4_g32"
        and args.embedding_table is None
    ):
        raise ValueError(
            "The int4_g32 recipe requires --embedding-table; select bf16 in --model-config to use the BF16 table"
        )
    for phase, path in (
        ("prefill", args.local_prefill_pte),
        ("decode", args.local_decode_pte),
    ):
        if path is not None:
            check_plan(path, args, phase)
    manifest = args.artifacts / "ASSETS.json"
    if manifest.is_file() and json.loads(manifest.read_text()).get(
        "decode_context_load_mode", "async"
    ) != "async":
        raise ValueError("Shared contexts require batched initialization")
    from executorch.examples.qualcomm.oss_scripts.moe.inference.image_cold_profile import (
        image_cold_assets,
    )
    from executorch.examples.qualcomm.oss_scripts.moe.inference.text_cold_profile import (
        text_cold_assets,
    )

    image_cold_assets(
        args.artifacts,
        args.model_settings.target.soc_model,
        args.image_cold_profile_dir,
    )
    text_cold_assets(
        args.artifacts,
        args.model_settings.target.soc_model,
        args.image_cold_profile_dir,
    )
    target_file = args.build_dir / "TARGET.json"
    build_metadata = (
        json.loads(target_file.read_text()) if target_file.is_file() else {}
    )
    args.model_settings.target.check_manifest(build_metadata)
    validate_runtime_build(args.build_dir, build_metadata)
    if build_metadata.get("chat_controls") != 1:
        raise ValueError(
            "Rebuild the native chat runner with this version of build.sh (the unified export builds it automatically)"
        )
    required = [
        args.build_dir / "qwen35_moe_runner",
        args.build_dir / "libet_infer.so",
        args.build_dir / "libet_qnnop.so",
        args.model / "config.json",
        args.model / "generation_config.json",
        args.model / "tokenizer.json",
        args.artifacts / "cold-experts.i32",
        *[
            runtime_assets(args) / name
            for name in ["cache-encoding.bin", "cos.f32", "sin.f32"]
        ],
    ]
    if args.shared_model:
        required.extend(
            [
                args.shared_model / "head/graph.qnn",
                args.shared_model / "head/weights.bin",
                args.shared_model / "head/WEIGHTS.json",
            ]
        )
        for group in compiled_groups(args.shared_model):
            required.extend(
                args.shared_model / group.name / name
                for name in ("graph.qnn", "weights.bin", "WEIGHTS.json", "GRAPHS.json")
            )
            required.extend(
                args.shared_model / group.name / name for name in group.io_files
            )
    if args.embedding_table:
        required.append(args.embedding_table)
    else:
        required.append(args.artifacts / "embedding.bf16")
    for layer in range(QWEN35.layers):
        required.extend(
            [
                args.artifacts / f"banks/layer{layer}/BANK.json",
                args.artifacts / f"indices/layer{layer}/bank-index.bin",
            ]
        )
        if args.deploy_weights:
            required.append(args.artifacts / f"banks/layer{layer}/experts.n2")
        if not args.shared_model:
            directory = decode_layer_dir(args, layer)
            required.extend([directory / "attention.bin", directory / "io.bin"])
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise FileNotFoundError(
            "Missing artifacts/build outputs:\n" + "\n".join(missing)
        )
    validate_rope(runtime_assets(args), args.decode_capacity)
    if args.shared_model:
        check_shared_model(args, verify_contexts=args.check)
    if args.embedding_table:
        with args.embedding_table.open("rb") as handle:
            header = handle.read(24)
        if (
            header != struct.pack("<8s4I", b"Q35EMB4", 1, 248320, 2048, 32)
            or args.embedding_table.stat().st_size != 317849664
        ):
            raise ValueError("Expected group-32 INT4 embedding for 248320 x 2048")
    checkpoint = json.loads((args.model / "config.json").read_text())
    if checkpoint_layer_types(checkpoint) != args.model_settings.layer_types:
        raise ValueError("Checkpoint layer_types differ from model configuration")
    text = checkpoint.get("text_config", checkpoint)
    if (
        text["num_hidden_layers"],
        text["hidden_size"],
        text["num_experts"],
        text["num_experts_per_tok"],
    ) != (40, 2048, 256, 8):
        raise ValueError(
            "This runner requires the 40-layer Qwen3.5-35B-A3B MoE configuration"
        )
    if (args.artifacts / "cold-experts.i32").stat().st_size != 40 * 64 * 4:
        raise ValueError("Expected 64 cold startup experts per layer")
    for layer in range(QWEN35.layers):
        bank = json.loads(
            (args.artifacts / f"banks/layer{layer}/BANK.json").read_text()
        )
        check_expert_bank(bank, args.model_settings.quantization, layer)
        with (args.artifacts / f"indices/layer{layer}/bank-index.bin").open(
            "rb"
        ) as handle:
            if struct.unpack("<8I", handle.read(32)) != (
                0x4E32424B,
                2,
                256,
                2048,
                512,
                1024,
                512,
                7,
            ):
                raise ValueError(f"Layer {layer}: incompatible expert index version")
        if args.shared_model:
            continue
        directory = decode_layer_dir(args, layer)
        metadata = directory / "IO.json"
        if metadata.is_file():
            info = json.loads(metadata.read_text())
            if (
                info.get("router_quantization")
                != args.model_settings.quantization.router_shared
            ):
                raise ValueError(
                    f"Layer {layer}: Router/shared recipe differs from the compiled graph"
                )
            if (
                args.model_settings.layer_types[layer] == FULL_ATTENTION
                and info.get("context") != args.decode_capacity
            ):
                raise ValueError(
                    f"Layer {layer}: compiled context differs from --max-seq-len"
                )
            if "compile_settings" in info:
                expected = args.model_settings.compile_settings()
                if any(
                    info["compile_settings"][key] != expected[key]
                    for key in ("quantization", "cache")
                ):
                    raise ValueError(
                        f"Layer {layer}: compiled quantization/KV interface mismatch"
                    )
        inputs = 6 if args.model_settings.layer_types[layer] == FULL_ATTENTION else 3
        check_io_order(directory / "io.bin", inputs, 7)
