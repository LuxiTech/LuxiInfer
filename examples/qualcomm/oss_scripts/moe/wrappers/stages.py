# This file is part of LuxiInfer.
# Copyright (c) 2026 深圳陆兮科技有限公司 (LuxiTech Co., Ltd.)
# SPDX-License-Identifier: LicenseRef-LuxiTech-NC
#
# See LICENSES/LicenseRef-LuxiTech-NC.txt for the full terms.
# Commercial use requires a separate written license: https://www.luxitech.cn/

"""Construct Qwen export stages in the order consumed by the shared scheduler."""

import sys

from executorch.examples.qualcomm.oss_scripts.moe.build_manifest import PROBE_LIBRARY
from executorch.examples.qualcomm.oss_scripts.moe.model.layout import (
    CONTEXT_FILES,
    RUNTIME_FILES,
)
from executorch.examples.qualcomm.oss_scripts.moe.quantize.cache import (
    prepared_artifacts,
)
from executorch.examples.qualcomm.oss_scripts.moe.wrappers.base_component import Stage
from executorch.examples.qualcomm.oss_scripts.moe.wrappers.config import ROOT


def _script_stage(
    name,
    script,
    arguments,
    outputs,
    cleanup=(),
    *,
    always_run=False,
    preserve_outputs=False,
    requires=None,
    publishes=(),
    resource="cpu",
    needs_device=False,
):
    command = (sys.executable, "-u", str(ROOT / script), *map(str, arguments))
    return Stage(
        name,
        command,
        tuple(outputs),
        tuple(cleanup),
        always_run=always_run,
        preserve_outputs=preserve_outputs,
        requires=requires,
        publishes=publishes,
        resource=resource,
        needs_device=needs_device,
    )


def build_stage(c):
    """Build the target libraries and the tools required for weight capture."""
    return Stage(
        "build",
        ("bash", str(ROOT / "build.sh")),
        tuple(
            c.build_dir / name
            for name in (
                "qwen35_moe_runner",
                "libet_infer.so",
                "libet_qnnop.so",
                PROBE_LIBRARY,
                "capture_weights",
                "TARGET.json",
                "NATIVE_TARGET.json",
                "op-package/x86_64-linux-clang/libQnnDeltaNetOpPackage.so",
            )
        ),
    )


def vision_data_stage(c):
    """Fetch calibration images when the vision compiler needs a named dataset."""
    if "vision" in c.components and c.calib_image_dataset and not c.vision_source:
        return _script_stage(
            "vision-data",
            "quantize/calibration_images.py",
            ("--dataset", c.calib_image_dataset, "--cache", c.calib_dataset_dir),
            (c.calib_dataset_dir / c.calib_image_dataset / "DATASET.json",),
            always_run=True,
        )
    return None


def text_stages(c, groups, common, binding, model_family):
    """Compile the head and layer groups as their calibrated inputs become available."""
    out = c.output
    pipeline = c.source == "safetensors"
    if pipeline:
        layers = tuple(layer for group in groups for layer in group.layers)
        yield _script_stage(
            "quantize",
            "quantize/prepare_model.py",
            (
                *common,
                "--model-family",
                model_family,
                "--model",
                c.model,
                "--output",
                c.calibration_dir,
                "--corpus",
                c.corpus,
                "--expert-batch",
                c.expert_batch,
                "--layer-batch",
                c.quantization_layer_batch,
                "--device",
                c.calibration_device,
                *binding,
            ),
            prepared_artifacts(c.calibration_dir, len(layers)),
            preserve_outputs=True,
            publishes=tuple(f"layer{layer}-router" for layer in layers) + ("head",),
            resource="gpu" if c.calibration_device == "cuda" else "cpu",
        )
    yield _script_stage(
        "head",
        "wrappers/head.py",
        (
            *common,
            "--source",
            c.calibration_dir / "head/head-qdq.pt2",
            "--output",
            out / "head",
            *binding,
        ),
        (out / "head/HEAD.json", out / "head/head.bin"),
        (out / "head/head.pte",),
        requires=("quantize:head",) if pipeline else None,
    )
    router = (
        ("--router-qdq", c.calibration_dir / "router")
        if c.model_settings.quantization.router_shared == "w8a16_gptq"
        else ()
    )
    for group in groups:
        directory = out / "qnn-shared" / group.name
        layers = group.layers
        yield _script_stage(
            f"qnn-{group.name}",
            "wrappers/shared.py",
            (
                *common,
                "--model-family",
                model_family,
                "--prefill-source",
                c.calibration_dir / "layers",
                "--decode-source",
                c.calibration_dir / "layers",
                *router,
                "--layers",
                *layers,
                "--output",
                directory,
                "--max-seq-len",
                c.model_settings.context.max_seq_len,
                "--op-package-host",
                c.op_package_host,
                "--op-package-device",
                c.op_package_device,
                "--prefill-gdn-core",
                c.prefill_gdn_core,
                "--attention-core",
                c.attention_core,
                *(("--gdn-state-vtcm",) if c.gdn_state_vtcm else ()),
                *binding,
            ),
            (
                directory / "GRAPHS.json",
                directory / "context0.bin",
                *(directory / name for name in group.io_files),
            ),
            (directory / "methods.pte",),
            requires=(
                tuple(f"quantize:layer{layer}-router" for layer in layers)
                if pipeline
                else None
            ),
        )
    yield _script_stage(
        "runtime-assets",
        "wrappers/runtime_assets.py",
        (
            "--model",
            c.model,
            "--output",
            out / "qnn-shared",
            "--capacity",
            c.model_settings.context.max_seq_len,
        ),
        tuple(out / "qnn-shared" / name for name in RUNTIME_FILES),
        requires=(
            (
                "quantize",
                "head",
                *(f"qnn-{group.name}" for group in groups),
            )
            if pipeline
            else None
        ),
    )


def vision_stage(c, common, binding, model_family):
    """Build the vision encoder or reuse its previously compiled context."""
    out = c.output
    paths = (
        *common,
        "--model-family",
        model_family,
        "--model",
        c.model,
        "--output",
        out / "vision",
    )
    dimensions = ("--image-height", c.image_height, "--image-width", c.image_width)
    if c.vision_source:
        script = "inference/reuse_vision.py"
        arguments = (*paths, *dimensions, "--source", c.vision_source)
    else:
        script = "wrappers/vision.py"
        images = (
            (
                "--calib-manifest",
                c.calib_dataset_dir / c.calib_image_dataset / "DATASET.json",
            )
            if c.calib_image_dataset
            else ("--calib-images", *c.images)
        )
        arguments = (
            *paths,
            *images,
            "--calibration-device",
            c.calibration_device,
            *dimensions,
            *binding,
        )
    return _script_stage(
        "vision",
        script,
        arguments,
        (
            out / "vision/VISION.json",
            out / "vision/vision.bin",
            *((out / "vision/vision.pte",) if c.format == "pte" else ()),
            *((out / "vision/VISION_REUSE.json",) if c.vision_source else ()),
        ),
        (out / "vision/vision.pte",) if c.format == "qnn" else (),
    )


def separation_stages(c, groups, common):
    """Capture and separate weight ranges on the target, one context group at a time."""
    out = c.output
    if c.deploy_runtime:
        yield _script_stage(
            "runtime",
            "inference/sdk_runtime.py",
            (
                "--sdk",
                c.qnn_sdk_root,
                "--soc-model",
                c.soc_model,
                "--device",
                c.device,
                "--remote",
                c.runtime_device_dir,
                "--manifest",
                c.build_dir / "QNN_RUNTIME.json",
            ),
            (c.build_dir / "QNN_RUNTIME.json",),
            needs_device=True,
            always_run=True,
        )
    for group in groups:
        directory = out / "shared-model" / group.name
        outputs = [
            directory / name
            for name in (*CONTEXT_FILES, "GRAPHS.json", *group.io_files)
        ]
        head = ("--head-context", out / "head/head.bin") if group.owns_head else ()
        if group.owns_head:
            outputs.extend(out / "shared-model/head" / name for name in CONTEXT_FILES)
            outputs.extend(out / "shared-model" / name for name in RUNTIME_FILES)
        yield _script_stage(
            f"separate-{group.name}",
            "wrappers/capture.py",
            (
                *common,
                "--source-dir",
                out / "qnn-shared",
                "--output",
                out / "shared-model",
                "--groups",
                group.index,
                *head,
                "--build-dir",
                c.build_dir,
                "--runtime-device-dir",
                c.runtime_device_dir,
                "--device",
                c.device,
                "--remote-root",
                c.remote_root,
            ),
            outputs,
            needs_device=True,
        )


def host_plan_stages(c, common):
    """Serialize the host prefill and decode methods over the separated contexts."""
    out = c.output
    for phase in c.phases:
        workspace_tokens = (
            c.model_settings.prefill_workspace_tokens if phase == "prefill" else 128
        )
        path = out / "plans" / f"{phase}.pte"
        yield _script_stage(
            phase,
            "wrappers/program.py",
            (
                *common,
                "--quiet",
                "--phase",
                phase,
                "--shared-model",
                out / "shared-model",
                "--output",
                path,
                "--prefill-tokens",
                workspace_tokens,
                "--cache-encoding",
                out / "shared-model/cache-encoding.bin",
            ),
            (path, path.with_suffix(".json")),
        )
