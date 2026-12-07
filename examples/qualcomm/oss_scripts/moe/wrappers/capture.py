# This file is part of LuxiInfer.
# Copyright (c) 2026 深圳陆兮科技有限公司 (LuxiTech Co., Ltd.)
# SPDX-License-Identifier: LicenseRef-LuxiTech-NC
#
# See LICENSES/LicenseRef-LuxiTech-NC.txt for the full terms.
# Commercial use requires a separate written license: https://www.luxitech.cn/

import argparse
import json
import os
from pathlib import Path, PurePosixPath
import re
import shlex
import shutil
from dataclasses import replace


from executorch.examples.qualcomm.oss_scripts.moe.model.layout import (
    check_group_io,
    compiled_groups,
    group_context,
    RUNTIME_FILES,
)
from executorch.examples.qualcomm.oss_scripts.moe.model.qwen35 import (
    add_model_config_argument,
    load_model_config,
)
from executorch.examples.qualcomm.oss_scripts.moe.inference.device import AndroidDevice
from executorch.examples.qualcomm.oss_scripts.moe.wrappers.weights import (
    separate_context,
)


def main():
    parser = argparse.ArgumentParser(
        description="Capture SDK weight ranges and separate shared contexts, one group at a time"
    )
    add_model_config_argument(parser)
    parser.add_argument("--max-seq-len", type=int)
    parser.add_argument("--source-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--head-context", type=Path)
    parser.add_argument("--groups", type=int, nargs="+", default=None)
    parser.add_argument("--build-dir", type=Path, required=True)
    parser.add_argument("--runtime-device-dir", required=True)
    parser.add_argument("--device", required=True)
    parser.add_argument(
        "--remote-root", default="/data/local/tmp/qwen35-weight-capture"
    )
    args = parser.parse_args()
    settings = load_model_config(args.model_config)
    if args.max_seq_len is not None:
        settings = replace(
            settings, context=replace(settings.context, max_seq_len=args.max_seq_len)
        ).validate()
    if args.groups and (
        len(set(args.groups)) != len(args.groups) or min(args.groups) < 0
    ):
        parser.error("Select distinct, non-negative group IDs")
    groups = compiled_groups(args.source_dir, args.groups)
    if args.groups is None and args.head_context is None:
        parser.error("Full-model separation also needs --head-context")
    if args.head_context and not any(group.owns_head for group in groups):
        parser.error("--head-context belongs to the final layer group")
    for path in [args.remote_root, args.runtime_device_dir]:
        if (
            not re.fullmatch(r"/[A-Za-z0-9_./-]+", path)
            or ".." in PurePosixPath(path).parts
        ):
            parser.error("Device paths must be absolute without shell syntax or ..")
    if not args.remote_root.startswith("/data/local/tmp/"):
        parser.error("Use a dedicated --remote-root under /data/local/tmp")
    sources = []
    for group in groups:
        directory = args.source_dir / group.name
        manifest = json.loads((directory / "GRAPHS.json").read_text())
        check_group_io(directory, manifest, settings.layer_types)
        name = group_context(directory, manifest)
        if not manifest["weight_sharing"]:
            parser.error(f"{group.name} must contain a single shared context")
        if not settings.matches_compile_settings(manifest.get("compile_settings")):
            parser.error(f"{group.name} differs from --model-config")
        operators = manifest.get("operators")
        providers = (
            sorted({op["provider"] for op in operators.values()})
            if operators is not None
            else None
        )
        sources.append((group.name, directory / name, providers))
    if args.head_context:
        sources.append(("head", args.head_context, None))
    device = AndroidDevice(args.device)
    remote = args.remote_root
    device.adb("shell", f"mkdir -p {remote}")
    device.adb("push", args.build_dir / "capture_weights", remote + "/capture_weights")
    device.check_target(settings.target)
    package = args.build_dir / "libet_qnnop.so"
    device.adb("push", package, remote + "/libet_qnnop.so")
    for name, source, providers in sources:
        destination = args.output / name
        destination.mkdir(parents=True, exist_ok=True)
        device.adb("push", source, remote + "/context.bin")
        command = "env " + shlex.quote("LD_LIBRARY_PATH=" + args.runtime_device_dir)
        if bindings := os.environ.get("MOE_OPERATOR_BINDINGS"):
            command += " " + shlex.quote("MOE_OPERATOR_BINDINGS=" + bindings)
        command += " " + shlex.quote(
            "ADSP_LIBRARY_PATH="
            + args.runtime_device_dir
            + ";/odm/lib64/rfsa;/vendor/dsp/cdsp;/vendor/lib/rfsa/adsp;/dsp"
        )
        command += f" timeout 120 {remote}/capture_weights {remote}/context.bin {remote}/libet_qnnop.so {remote}/requests.txt"
        if providers is not None and providers != [
            "DeltaNetOpPackageInterfaceProvider"
        ]:
            command += " " + shlex.join(["--providers", *providers])
        (destination / "capture.log").write_text(device.adb("shell", command))
        requests = destination / "requests.txt"
        device.adb("pull", remote + "/requests.txt", requests)
        separate_context(source, requests, destination)
        print("SEPARATED", name, flush=True)
    if any(group.owns_head for group in groups):
        for name in RUNTIME_FILES:
            source = args.source_dir / name
            if source.is_file():
                shutil.copy2(source, args.output / name)


if __name__ == "__main__":
    main()
