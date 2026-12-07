# This file is part of LuxiInfer.
# Copyright (c) 2026 深圳陆兮科技有限公司 (LuxiTech Co., Ltd.)
# SPDX-License-Identifier: LicenseRef-LuxiTech-NC
#
# See LICENSES/LicenseRef-LuxiTech-NC.txt for the full terms.
# Commercial use requires a separate written license: https://www.luxitech.cn/

from pathlib import PurePosixPath
import hashlib
import shlex
import subprocess

from executorch.examples.qualcomm.oss_scripts.moe.build_manifest import PROBE_LIBRARY
from executorch.examples.qualcomm.oss_scripts.moe.model.layout import (
    FULL_ATTENTION,
    QWEN35,
    compiled_groups,
)
from executorch.examples.qualcomm.oss_scripts.moe.inference.artifacts import (
    decode_layer_dir,
)
from executorch.examples.qualcomm.oss_scripts.moe.inference.image_cold_profile import (
    image_cold_assets,
    MANIFEST_NAME,
    TABLE_NAME,
)
from executorch.examples.qualcomm.oss_scripts.moe.inference.plans import (
    load_prefill_bundle,
)
from executorch.examples.qualcomm.oss_scripts.moe.utils import runtime_assets
from executorch.examples.qualcomm.oss_scripts.moe.inference.text_cold_profile import (
    text_cold_assets,
    MANIFEST_NAME as TEXT_MANIFEST_NAME,
    TABLE_NAME as TEXT_TABLE_NAME,
)


def verify_device_file(device, source, remote):
    with source.open("rb") as stream:
        expected = hashlib.file_digest(stream, "sha256").hexdigest()
    try:
        actual = device.adb("shell", "sha256sum " + shlex.quote(remote)).split()
    except subprocess.CalledProcessError as error:
        raise FileNotFoundError(
            f"Cannot verify deployed file {remote}; deploy the selected weights first"
        ) from error
    if not actual or actual[0] != expected:
        raise ValueError(
            f"Existing device file {remote} differs from the selected artifacts"
        )


def deploy_embedding(args, device, prefill_root, decode_root):
    name = "embedding.int4" if args.embedding_table else "embedding.bf16"
    source = args.embedding_table or args.artifacts / name
    remote = args.remote_root + "/" + name
    if args.deploy_weights:
        device.adb("push", "--sync", source, remote)
    else:
        verify_device_file(device, source, remote)
    for target in (prefill_root, decode_root):
        device.adb("shell", f"ln -sfn {remote} {target}/{name}")


def deploy_vision(args, device, profile_root, prefill_root):
    source = args.vision_artifacts / "vision.bin"
    target = prefill_root + "/vision.bin"
    if args.runtime_vision_bin:
        verify_device_file(device, source, args.runtime_vision_bin)
        device.adb(
            "shell",
            "ln -sfn "
            + shlex.quote(args.runtime_vision_bin)
            + " "
            + shlex.quote(target),
        )
    else:
        device.adb("push", source, target)
    device.adb(
        "push", args.vision_artifacts / "VISION.json", profile_root + "/VISION.json"
    )


def deploy_shared_model(args, device, shared_remote, prefill_root):
    groups = [
        [args.shared_model / "head" / name for name in ("graph.qnn", "weights.bin")]
    ]
    for group in compiled_groups(args.shared_model):
        directory = args.shared_model / group.name
        groups.append(
            [directory / name for name in ("graph.qnn", "weights.bin", "GRAPHS.json")]
            + [directory / name for name in group.io_files]
        )
    if not args.deploy_weights:
        for files in groups:
            for source in files:
                relative = source.relative_to(args.shared_model).as_posix()
                verify_device_file(device, source, shared_remote + "/" + relative)
    else:
        device.adb("shell", "mkdir -p " + shared_remote)
        for files in groups:
            target = shared_remote + "/" + files[0].parent.name
            device.adb("shell", "mkdir -p " + target)
            device.adb("push", "--sync", *files, target + "/")


def deploy_artifacts(args, device, paths):
    chat_plans = load_prefill_bundle(args)
    if args.deploy_weights:
        device.adb(
            "shell",
            "mkdir -p "
            + args.remote_weights
            + "/banks "
            + args.remote_weights
            + "/indices",
        )
        for name in ("banks", "indices"):
            device.adb(
                "push",
                "--sync",
                str(args.artifacts / name) + "/.",
                args.remote_weights + "/" + name + "/",
            )
    adb = device.adb
    prefill_root, decode_root = paths.prefill, paths.decode
    common = [
        "libQnnHtp.so",
        "libQnnSystem.so",
        f"libQnnHtp{args.dsp_arch.upper()}Stub.so",
        f"libQnnHtp{args.dsp_arch.upper()}Skel.so",
        "libQnnHtpPrepare.so",
    ]
    commands = [
        "set -e",
        f"mkdir -p {decode_root}/cache-prefill {prefill_root}",
    ]
    for target, program in [
        (prefill_root, args.prefill_pte),
        (decode_root, args.decode_pte),
    ]:
        source = args.runtime_device_dir or str(PurePosixPath(program).parent)
        local = (
            args.local_prefill_pte if target == prefill_root else args.local_decode_pte
        )
        filename = "prefill.pte" if target == prefill_root else "decode.pte"
        if target == decode_root:
            if local is None:
                commands.append(f"ln -sfn {program} {target}/{filename}")
            else:
                commands.append(f"rm -f {target}/{filename}")
        for name in common:
            commands.append(f"ln -sfn {source}/{name} {target}/{name}")
        commands.append(f"ln -sfn {args.remote_weights}/indices {target}/indices")
    commands.extend(
        [
            f"ln -sfn {decode_root}/libet_qnnop.so {prefill_root}/libet_qnnop.so",
            f"ln -sfn {args.remote_weights}/banks {prefill_root}/compact",
            f"ln -sfn {args.remote_weights}/banks {decode_root}/banks",
        ]
    )
    for layer in range(QWEN35.layers):
        for c in range(2):
            commands.append(
                f"ln -sfn {prefill_root}/pte-0-layer{layer}-cache{c}.u16 {decode_root}/cache-prefill/layer{layer}-cache{c}.u16"
            )
    adb("shell", "\n".join(commands))
    adb("push", "--sync", args.build_dir / "qwen35_moe_runner", prefill_root + "/")
    if (args.build_dir / PROBE_LIBRARY).is_file():
        adb("push", "--sync", args.build_dir / PROBE_LIBRARY, prefill_root + "/")
    if chat_plans is not None:
        adb("shell", "mkdir -p " + prefill_root + "/plans")
        adb("push", str(chat_plans) + "/.", prefill_root + "/plans/")
        snapshot = args.artifacts / "MODEL_CONFIG.json"
        if snapshot.is_file():
            adb("push", snapshot, paths.root + "/MODEL_CONFIG.json")
    adb("push", args.model / "tokenizer.json", args.remote_root + "/tokenizer.json")
    profile_root = str(PurePosixPath(prefill_root).parent)
    for name in ("cos", "sin"):
        adb(
            "push",
            runtime_assets(args) / f"{name}.f32",
            f"{profile_root}/base-{name}.f32",
        )
    adb("push", args.model / "config.json", profile_root + "/model-config.json")
    if (
        args.with_vision
        and args.vision_artifacts
        and (args.vision_artifacts / "vision.bin").is_file()
    ):
        deploy_vision(args, device, profile_root, prefill_root)
    else:
        adb("shell", "rm -f " + prefill_root + "/vision.bin")
    for local, target in (
        (args.local_prefill_pte, prefill_root + "/prefill.pte"),
        (args.local_decode_pte, decode_root + "/decode.pte"),
    ):
        if local is not None:
            adb("push", local, target)
    deploy_embedding(args, device, prefill_root, decode_root)
    adb(
        "push",
        args.artifacts / "cold-experts.i32",
        prefill_root + "/cold-experts.i32",
    )
    optional_cold = image_cold_assets(
        args.artifacts,
        args.model_settings.target.soc_model,
        args.image_cold_profile_dir,
    )
    adb(
        "shell",
        "rm -f "
        + shlex.quote(prefill_root + "/" + TABLE_NAME)
        + " "
        + shlex.quote(prefill_root + "/" + MANIFEST_NAME),
    )
    if optional_cold:
        for local in optional_cold:
            adb("push", local, prefill_root + "/" + local.name)
    optional_text_cold = text_cold_assets(
        args.artifacts,
        args.model_settings.target.soc_model,
        args.image_cold_profile_dir,
    )
    adb(
        "shell",
        "rm -f "
        + shlex.quote(prefill_root + "/" + TEXT_TABLE_NAME)
        + " "
        + shlex.quote(prefill_root + "/" + TEXT_MANIFEST_NAME),
    )
    for local in optional_text_cold:
        adb("push", local, prefill_root + "/" + local.name)
    adb("push", "--sync", args.build_dir / "libet_qnnop.so", decode_root + "/")
    for target in (prefill_root, decode_root):
        adb("push", "--sync", args.build_dir / "libet_infer.so", target + "/")
        for name in ("cos.f32", "sin.f32"):
            adb("push", runtime_assets(args) / name, target + "/" + name)
    adb(
        "push",
        runtime_assets(args) / "cache-encoding.bin",
        decode_root + "/cache-encoding.bin",
    )
    for layer in range(QWEN35.layers):
        if args.shared_model:
            continue
        full_attention = args.model_settings.layer_types[layer] == FULL_ATTENTION
        local = decode_layer_dir(args, layer)
        target = decode_root + (
            f"/layer{layer}" if full_attention else f"/overrides/layer{layer}"
        )
        adb("shell", "mkdir -p " + target)
        adb("push", local / "attention.bin", local / "io.bin", target + "/")

    if args.shared_model:
        deploy_shared_model(args, device, paths.shared_model, prefill_root)
