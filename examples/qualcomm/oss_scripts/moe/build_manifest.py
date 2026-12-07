# This file is part of LuxiInfer.
# Copyright (c) 2026 深圳陆兮科技有限公司 (LuxiTech Co., Ltd.)
# SPDX-License-Identifier: LicenseRef-LuxiTech-NC
#
# See LICENSES/LicenseRef-LuxiTech-NC.txt for the full terms.
# Commercial use requires a separate written license: https://www.luxitech.cn/

"""Provenance for the paired ARM and DSP runtime libraries."""

import argparse
import hashlib
import json
from pathlib import Path

NATIVE_SOC_BY_ARCH = {79: "SM8750", 81: "SM8850", 85: "SM8975"}
NATIVE_FILES = (
    "native-prefill/et_prefill_rpc.h",
    "native-prefill/et_prefill_rpc_stub.o",
    "native-decode/et_decode_rpc.h",
    "native-decode/et_decode_rpc_stub.o",
    "libet_qnnop.so",
)
RUNTIME_FILES = (
    "qwen35_moe_runner",
    "libet_infer.so",
    "libet_qnnop.so",
)
PROBE_LIBRARY = "libqnn_executorch_backend.so"


def artifact_hashes(root, names):
    result = {}
    for name in names:
        path = root / name
        if not path.is_file() or not path.stat().st_size:
            raise ValueError(f"Missing or empty build artifact: {path}")
        with path.open("rb") as stream:
            result[name] = hashlib.file_digest(stream, "sha256").hexdigest()
    return result


def validate_runtime_build(root, metadata):
    if metadata.get("native_profile", 0) != 0 or metadata.get("idle_power_management", False):
        raise ValueError(f"Expected a release build in {root}")
    if metadata.get("version", 1) < 2:
        return
    expected = metadata.get("artifacts", {})
    names = (*RUNTIME_FILES, PROBE_LIBRARY) if metadata["version"] >= 3 else RUNTIME_FILES
    actual = artifact_hashes(root, names)
    if actual != {name: expected.get(name) for name in names} or artifact_hashes(root, ("NATIVE_TARGET.json",))[
        "NATIVE_TARGET.json"
    ] != metadata.get("native_build_sha256"):
        raise ValueError(f"Runtime build artifacts changed; rebuild {root}")


def record_build(args):
    root = args.output.resolve()
    metadata = dict(
        version=1,
        dsp_arch=f"v{args.arch}",
        native_profile=0,
        prefill_mapped_io=2,
        prefill_expert_stream=2,
        qnn_sdk=str(args.sdk.resolve()),
        artifacts=artifact_hashes(root, NATIVE_FILES),
    )
    name = "NATIVE_TARGET.json"
    if args.kind == "runtime":
        native = json.loads((root / name).read_text())
        if native != metadata:
            raise ValueError("Native build does not match the requested runtime")
        metadata = dict(
            version=3,
            target=dict(soc_model=args.soc, dsp_arch=f"v{args.arch}"),
            chat_controls=1,
            runtime_layout="two_libraries",
            native_profile=0,
            native_build_sha256=artifact_hashes(root, (name,))[name],
            artifacts=artifact_hashes(root, (*RUNTIME_FILES, PROBE_LIBRARY)),
        )
        name = "TARGET.json"
    temporary = root / (name + ".tmp")
    temporary.write_text(json.dumps(metadata, indent=2) + "\n")
    temporary.replace(root / name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind", choices=("native", "runtime"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--arch", type=int, choices=NATIVE_SOC_BY_ARCH, required=True)
    parser.add_argument("--sdk", type=Path, required=True)
    parser.add_argument("--soc", choices=NATIVE_SOC_BY_ARCH.values())
    args = parser.parse_args()
    if args.kind == "runtime" and args.soc != NATIVE_SOC_BY_ARCH[args.arch]:
        parser.error("--soc must match --arch for runtime builds")
    record_build(args)
