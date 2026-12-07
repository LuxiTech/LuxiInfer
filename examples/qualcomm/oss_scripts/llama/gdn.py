# This file is part of LuxiInfer.
# Copyright (c) 2026 深圳陆兮科技有限公司 (LuxiTech Co., Ltd.)
# SPDX-License-Identifier: LicenseRef-LuxiTech-NC
#
# See LICENSES/LicenseRef-LuxiTech-NC.txt for the full terms.
# Commercial use requires a separate written license: https://www.luxitech.cn/

import getpass
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from executorch.backends.qualcomm.serialization.qc_schema import (
    _soc_info_table,
    QcomChipset,
)
from executorch.examples.models.llama.model_args import ModelArgs
from executorch.examples.qualcomm.custom_op.attention_support.package import (
    attention_package,
)
from executorch.examples.qualcomm.custom_op.deltanet_support.chunk import (
    PREFILL_AR_LEN as QWEN35_PREFILL_AR_LEN,
    chunk_package,
    supports_chunk_shape,
)
from executorch.examples.qualcomm.custom_op.deltanet_support.decode_gate import (
    decode_gate_package,
)
from executorch.examples.qualcomm.custom_op.deltanet_support.package import (
    deltanet_package,
)

DEFAULT_OP_PACKAGE_DIR = (
    Path(__file__).resolve().parents[2]
    / "custom_op/deltanet_op_package_htp/DeltaNetOpPackage"
)
DEVICE_WORKSPACE = f"/data/local/tmp/{getpass.getuser()}/executorch/static_llm"
_DENSE_OPS = frozenset({"Chunk", "DeltaNetCoreGatedVtcm", "AttentionValid"})
_TARGET_OPS = {
    "SM8750": _DENSE_OPS,
    "SM8850": _DENSE_OPS,
    "SM8975": frozenset(),  # Native v85 kernels await device validation.
}
GATED_DECODE_SOCS = frozenset(
    soc for soc, ops in _TARGET_OPS.items() if "DeltaNetCoreGatedVtcm" in ops
)

PrefillKernel = Literal["portable", "chunk"]


@dataclass(frozen=True)
class Qwen35OpSelection:
    prefill: PrefillKernel = "portable"
    gated_decode: bool = False
    attention_valid: bool = False


def _prefill_kernel(ops: frozenset[str], args: ModelArgs) -> PrefillKernel:
    if args.ar_len != QWEN35_PREFILL_AR_LEN:
        raise ValueError(
            f"Qwen3.5 GDN prefill requires AR{QWEN35_PREFILL_AR_LEN}, got AR{args.ar_len}"
        )
    batch, heads = args.max_batch_size, args.linear_num_value_heads
    key_dim, value_dim = args.linear_key_head_dim, args.linear_value_head_dim
    if "Chunk" in ops and supports_chunk_shape(
        batch, heads, args.ar_len, key_dim, value_dim
    ):
        return "chunk"
    return "portable"


def _supports_gated_decode(args: ModelArgs) -> bool:
    return (
        args.max_batch_size == 1
        and 0 < args.linear_num_value_heads <= 256
        and 0 < args.linear_key_head_dim <= 256
        and 0 < args.linear_value_head_dim <= 256
    )


def select_qwen35_ops(
    soc_model: str, model_args: ModelArgs, *, hybrid: bool, attention_sink: str | None
) -> Qwen35OpSelection:
    """Select operators after calibration AR length and recipe KV precision are set."""
    ops = _TARGET_OPS.get(soc_model, frozenset())
    layers = model_args.layer_types
    has_gdn = "linear_attention" in layers
    return Qwen35OpSelection(
        prefill=(
            _prefill_kernel(ops, model_args) if hybrid and has_gdn else "portable"
        ),
        gated_decode=(
            has_gdn
            and "DeltaNetCoreGatedVtcm" in ops
            and _supports_gated_decode(model_args)
        ),
        attention_valid=(
            "AttentionValid" in ops
            and model_args.kv_io_bit_width in (8, 16)
            and "full_attention" in layers
            and "sliding_attention" not in layers
            and not attention_sink
        ),
    )


def build_gdn_op_package(soc_model: str, op_package_dir: str | Path) -> list[str]:
    op_package_dir = Path(op_package_dir).resolve()
    arch = _soc_info_table[QcomChipset[soc_model]].htp_info.htp_arch
    if arch < 79:
        raise ValueError("Qwen3.5 requires an HTP v79 or newer target")
    reduction_flags = (
        "-DDELTANET_U16_FULL_PRECISION_REDUCTION=0 "
        "-DDELTANET_U16_SPLIT_REDUCTION=1 "
        "-DDELTANET_U16_KARATSUBA_REDUCTION=0"
    )
    subprocess.run(
        [
            "make",
            f"X86_CPPFLAGS={reduction_flags}",
            f"HEXAGON_CPPFLAGS={reduction_flags}",
            "htp_x86",
            "htp_aarch64",
            f"htp_v{arch}",
        ],
        cwd=op_package_dir,
        check=True,
    )
    build = op_package_dir / "build"
    paths = [
        build / f"hexagon-v{arch}/libQnnDeltaNetOpPackage_HTP.so",
        build / "aarch64-android/libQnnDeltaNetOpPackage.so",
    ]
    missing = [str(path) for path in paths if not path.is_file()]
    if missing:
        raise FileNotFoundError(
            "Missing DeltaNet op package libraries:\n" + "\n".join(missing)
        )
    return [str(path) for path in paths]


def setup_gdn_op_package(
    soc_model: str, op_package_dir: str | Path, ops: Qwen35OpSelection
):
    paths = build_gdn_op_package(soc_model, op_package_dir)
    host = (
        Path(op_package_dir).resolve()
        / "build/x86_64-linux-clang/libQnnDeltaNetOpPackage.so"
    )
    if not host.is_file():
        raise FileNotFoundError(f"Missing DeltaNet host op package library: {host}")
    # The runner resolves device paths relative to the deployment directory.
    dsp, android = (f"./{Path(path).name}" for path in paths)
    options = deltanet_package(host, dsp, state_vtcm=True, android=android)
    packages = []
    if ops.prefill == "chunk":
        packages.append(chunk_package)
    if ops.gated_decode:
        packages.append(decode_gate_package)
    if ops.attention_valid:
        packages.append(attention_package)
    for package in packages:
        options.op_package_infos.extend(package(host, dsp).op_package_infos)
    return options, paths


def qwen35_prefill_capacity(max_seq_len, max_context_len):
    ar = QWEN35_PREFILL_AR_LEN
    blocks = max(2, (max_seq_len + ar - 1) // ar)
    capacity = blocks * ar
    if max_context_len < capacity:
        raise ValueError(
            f"Qwen3.5 AR128 requires max_context_len >= {capacity} "
            f"for max_seq_len={max_seq_len}; received {max_context_len}."
        )
    return capacity


def is_qwen35_model(decoder_model: str) -> bool:
    return decoder_model.startswith("qwen3_5-")
