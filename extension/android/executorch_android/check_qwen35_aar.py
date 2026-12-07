# This file is part of LuxiInfer.
# Copyright (c) 2026 深圳陆兮科技有限公司 (LuxiTech Co., Ltd.)
# SPDX-License-Identifier: LicenseRef-LuxiTech-NC
#
# See LICENSES/LicenseRef-LuxiTech-NC.txt for the full terms.
# Commercial use requires a separate written license: https://www.luxitech.cn/

"""Verify Qwen35 Java APIs, native architectures and Android ELF alignment."""

import argparse
import io
from pathlib import Path
import re
import struct
import zipfile


def check_elf(aar, entry):
    name = Path(entry).name
    with aar.open(entry) as file:
        header = file.read(64)
        if len(header) != 64 or header[:4] != b"\x7fELF" or header[5] != 1:
            raise ValueError(f"Invalid native ELF header: {name}")
        identity = (header[4], struct.unpack_from("<H", header, 18)[0])
        if identity == (1, 164):
            # The low byte of e_flags identifies the Hexagon ISA.
            arch = struct.unpack_from("<I", header, 36)[0] & 0xFF
            return identity, f"{arch:02x}"
        if identity != (2, 183):
            raise ValueError(f"Invalid native ELF architecture: {name}")
        offset = struct.unpack_from("<Q", header, 32)[0]
        size, count = struct.unpack_from("<HH", header, 54)
        if (
            size != 56
            or not count
            or offset + size * count > aar.getinfo(entry).file_size
        ):
            raise ValueError(f"Invalid ELF program headers: {name}")
        file.seek(offset)
        loads = 0
        for _ in range(count):
            program = file.read(size)
            if len(program) != size:
                raise ValueError(f"Truncated ELF program header: {name}")
            kind, _, position, address, _, _, _, alignment = struct.unpack(
                "<IIQQQQQQ", program
            )
            if kind == 1:
                loads += 1
                if alignment < 16384 or position % 16384 != address % 16384:
                    raise ValueError(
                        f"Android ELF LOAD segment is not 16 KB aligned: {name} "
                        f"(alignment={alignment:#x}, offset={position:#x}, "
                        f"address={address:#x})"
                    )
        if not loads:
            raise ValueError(f"Missing ELF LOAD segments: {name}")
    return identity, None


def check_aar(path, modules):
    required = {
        "dense": {
            "libexecutorch.so": (2, 183),
            "libQnnDeltaNetOpPackage.so": (2, 183),
            "libQnnDeltaNetOpPackage_HTP.so": (1, 164),
        },
        "moe": {"libet_infer.so": (2, 183), "libet_qnnop.so": (1, 164)},
    }
    with zipfile.ZipFile(path) as aar:
        libraries = {
            Path(name).name: name
            for name in aar.namelist()
            if name.startswith("jni/arm64-v8a/") and name.endswith(".so")
        }
        expected = {
            "libqnn_executorch_backend.so": (2, 183),
            "libQnnHtp.so": (2, 183),
            "libQnnSystem.so": (2, 183),
            "libQnnHtpPrepare.so": (2, 183),
        }
        for module in modules:
            expected.update(required[module])
        identities = {name: check_elf(aar, entry) for name, entry in libraries.items()}
        targets = {target for _, target in identities.values() if target is not None}
        multi_soc = len(targets) > 1
        if not targets or not targets <= {"79", "81", "85"} or (
            multi_soc and targets != {"79", "81"}
        ):
            raise ValueError(
                f"Inconsistent or unsupported Hexagon targets: {sorted(targets)}"
            )
        for name, (identity, _) in identities.items():
            runtime = re.fullmatch(r"libQnnHtpV(\d+)(Stub|Skel)?\.so", name)
            variant = re.fullmatch(r".+_v(\d+)\.so", name)
            if runtime or variant:
                version = (runtime or variant).group(1)
                if version not in targets or (
                    identity == (1, 164) and identities[name][1] != version
                ):
                    raise ValueError(f"Incompatible Hexagon ISA: {name}")
            if runtime:
                kind = runtime.group(2)
                expected_elf = (2, 183) if kind == "Stub" else (1, 164)
                if identity != expected_elf:
                    raise ValueError(f"Invalid native ELF architecture: {name}")
            elif multi_soc and identity == (1, 164) and not variant:
                raise ValueError(f"Missing ISA suffix on DSP library: {name}")
        for arch in sorted(targets):
            required_files = dict(expected)
            if multi_soc:
                for name in ("libQnnDeltaNetOpPackage_HTP.so", "libet_infer.so", "libet_qnnop.so"):
                    if name in required_files:
                        required_files[f"{name[:-3]}_v{arch}.so"] = required_files.pop(name)
            if arch != "85":
                required_files[f"libQnnHtpV{arch}Stub.so"] = (2, 183)
                required_files[f"libQnnHtpV{arch}Skel.so"] = (1, 164)
            for name, identity in required_files.items():
                if name not in identities:
                    raise ValueError(f"Missing native library: {name}")
                if identities[name][0] != identity:
                    raise ValueError(f"Invalid native ELF architecture: {name}")
        for filename in ("LICENSE.pdf", "QNN_NOTICE.txt"):
            asset = f"assets/licenses/qualcomm/{filename}"
            if asset not in aar.namelist() or not aar.getinfo(asset).file_size:
                raise ValueError(f"Missing or empty QAIRT license asset: {asset}")
        with zipfile.ZipFile(io.BytesIO(aar.read("classes.jar"))) as jar:
            for name in (
                "ExecuTorch-LICENSE.txt",
                "LicenseRef-LuxiTech-NC.txt",
                "NOTICE",
            ):
                if f"META-INF/executorch/{name}" not in jar.namelist():
                    raise ValueError(f"Missing runtime notice: {name}")
            apis = {"QnnChatSettings", "QnnRuntime", "QnnRuntime$DeviceInfo"}
            if "dense" in modules:
                apis.update(("LlmModule", "Qwen35DenseModule"))
            if "moe" in modules:
                apis.add("Qwen35MoeModule")
            for name in sorted(apis):
                entry = "org/pytorch/executorch/extension/llm/" + name + ".class"
                if entry not in jar.namelist():
                    raise ValueError(f"Missing Java API: {name}")
    return "+v".join(sorted(targets)), len(libraries)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("aar", type=Path)
    parser.add_argument("--modules", nargs="+", choices=("dense", "moe"), required=True)
    args = parser.parse_args()
    try:
        arch, count = check_aar(args.aar, args.modules)
    except (OSError, ValueError, zipfile.BadZipFile) as error:
        parser.exit(1, f"Invalid Qwen35 AAR: {error}\n")
    print(
        f"QWEN35_AAR_OK modules={','.join(args.modules)} arch=v{arch} libraries={count}"
    )
