# This file is part of LuxiInfer.
# Copyright (c) 2026 深圳陆兮科技有限公司 (LuxiTech Co., Ltd.)
# SPDX-License-Identifier: LicenseRef-LuxiTech-NC
#
# See LICENSES/LicenseRef-LuxiTech-NC.txt for the full terms.
# Commercial use requires a separate written license: https://www.luxitech.cn/

"""Named files, runtime links and host plans in a Qwen package."""

import json
from pathlib import Path
import tempfile

from executorch.examples.qualcomm.oss_scripts.moe.inference.text_cold_profile import (
    text_cold_assets,
)
from executorch.examples.qualcomm.oss_scripts.moe.model.bank_report import (
    published_bank_report,
)
from executorch.examples.qualcomm.oss_scripts.moe.model.layout import (
    check_group_io,
    CONTEXT_FILES,
    compiled_groups,
    RUNTIME_FILES,
)
from executorch.examples.qualcomm.oss_scripts.moe.model.descriptor import (
    DESCRIPTOR_FILE,
    QWEN35_DESCRIPTOR,
)


def qwen_resources(config, groups):
    """Collect named files, relative links and host plans for the Qwen package."""
    out = config.output
    files = {"MODEL_CONFIG.json": out / "MODEL_CONFIG.json"}
    links = {}
    plans = []
    text = "text" in config.components
    if text:
        layers = tuple(layer for group in groups for layer in group.layers)
        for name in ("tokenizer.json", "config.json", "generation_config.json"):
            files[name] = config.model / name
        for name in ("tokenizer_config.json", "preprocessor_config.json"):
            if (config.model / name).is_file():
                files[name] = config.model / name
        for phase in config.phases:
            for suffix in ("pte", "json"):
                files[f"plans/{phase}.{suffix}"] = out / f"plans/{phase}.{suffix}"
            plans.append(out / f"plans/{phase}.pte")
        if "prefill" in config.phases:
            files["plans/PLANS.json"] = out / "plans/PLANS.json"
        for group in groups:
            for name in (*CONTEXT_FILES, "GRAPHS.json", *group.io_files):
                resource = f"shared-model/{group.name}/{name}"
                files[resource] = out / resource
            if group.owns_head:
                for name in CONTEXT_FILES:
                    resource = f"shared-model/head/{name}"
                    files[resource] = out / resource
        for name in RUNTIME_FILES:
            files[f"shared-model/{name}"] = out / "shared-model" / name
        for name in ("cache-encoding.bin", "cos.f32", "sin.f32"):
            files[f"assets/{name}"] = out / "assets" / name
        for layer in layers:
            for name in ("BANK.json", "experts.n2"):
                files[f"banks/layer{layer}/{name}"] = out / f"banks/layer{layer}/{name}"
            files[f"indices/layer{layer}/bank-index.bin"] = (
                out / f"indices/layer{layer}/bank-index.bin"
            )
        embedding = (
            "embedding.int4"
            if config.model_settings.quantization.embedding == "int4_g32"
            else "embedding.bf16"
        )
        for name in (embedding, "cold-experts.i32"):
            files[name] = out / name
        for asset in text_cold_assets(out, config.model_settings.target.soc_model):
            files[asset.name] = asset
            links[f"model/prefill/{asset.name}"] = "../../" + asset.name
        for stage in ("prefill", "decode"):
            for name, source in (
                ("indices", "indices"),
                (embedding, embedding),
                ("compact" if stage == "prefill" else "banks", "banks"),
            ):
                links[f"model/{stage}/{name}"] = f"../../{source}"
        links.update(
            {
                "model/prefill/cold-experts.i32": "../../cold-experts.i32",
                "model/prefill/plans": "../../plans",
                "model/decode/decode.pte": "../../plans/decode.pte",
                "model/decode/cache-encoding.bin": "../../assets/cache-encoding.bin",
                "model/MODEL_CONFIG.json": "../MODEL_CONFIG.json",
                "model/model-config.json": "../config.json",
                "model/base-cos.f32": "../shared-model/cos.f32",
                "model/base-sin.f32": "../shared-model/sin.f32",
            }
        )
        for layer in layers:
            for cache in range(2):
                name = f"layer{layer}-cache{cache}.u16"
                links[f"model/decode/cache-prefill/{name}"] = (
                    f"../../prefill/pte-0-{name}"
                )
    if "vision" in config.components:
        for name in ("vision.bin", "VISION.json"):
            files[f"vision/{name}"] = out / "vision" / name
        links["model/prefill/vision.bin"] = "../../vision/vision.bin"
        links["model/VISION.json"] = "../vision/VISION.json"
    return files, links, plans


def _stage_package_reports(files, directory):
    """Publish portable metadata while leaving the complete export reports on disk."""
    published = dict(files)
    for name, source in files.items():
        if not name.endswith(".json") or "/" not in name:
            continue
        filename = Path(name).name
        report = json.loads(source.read_bytes())
        if filename == "GRAPHS.json":
            report.pop("model_configuration", None)
            for calibration in (report.get("router_calibration") or {}).values():
                calibration.pop("calibration_state", None)
        elif filename == "WEIGHTS.json":
            report.pop("source", None)
        elif filename == "RUNTIME.json":
            report.pop("model", None)
        elif filename == "BANK.json":
            report = published_bank_report(report)
        elif filename == "VISION.json":
            report.pop("calibration_images", None)
            dataset = report.pop("calibration_dataset", None)
            if dataset:
                report["calibration_dataset"] = {
                    key: dataset[key]
                    for key in ("dataset", "archive_sha256")
                    if key in dataset
                }
        elif name == "plans/PLANS.json":
            if "model_configuration" in report:
                snapshot = report["model_configuration"]
                report["model_configuration"] = {"target": snapshot.get("target", {})}
        elif name in ("plans/prefill.json", "plans/decode.json"):
            report.pop("shared_model", None)
            for stage in report.get("stages", []):
                stage.pop("binary", None)
        else:
            continue
        path = directory / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(report, separators=(",", ":")) + "\n")
        published[name] = path
    return published


def pack_qwen_export(
    config, groups=None, *, descriptor=QWEN35_DESCRIPTOR, destination=None
):
    """Package a compiled Qwen export, optionally reusing it for a compatible variant."""
    from executorch.examples.qualcomm.oss_scripts.moe.package import create_package
    from executorch.examples.qualcomm.oss_scripts.moe.model.chat import QwenChat
    from executorch.examples.qualcomm.oss_scripts.moe.model.qwen35 import (
        load_model_snapshot,
        shared_model_signature,
    )
    from executorch.examples.qualcomm.oss_scripts.moe.wrappers.weights import (
        verify_separated_context,
    )

    if descriptor.backend == "qwen35":
        QwenChat.from_options(descriptor.chat)
    settings = load_model_snapshot(config.output / "MODEL_CONFIG.json")
    if "text" in config.components:
        shared = config.output / "shared-model"
        compiled = compiled_groups(shared)
        if groups is not None and {g.name: set(g.layers) for g in groups} != {
            g.name: set(g.layers) for g in compiled
        }:
            raise ValueError("Package groups differ from the compiled graph manifests")
        groups = compiled
        for group in groups:
            directory = shared / group.name
            manifest = json.loads((directory / "GRAPHS.json").read_text())
            check_group_io(directory, manifest, settings.layer_types)
        signature = shared_model_signature(shared)
        for phase in config.phases:
            plan = config.output / f"plans/{phase}.json"
            if json.loads(plan.read_bytes()).get("shared_signature") != signature:
                raise ValueError(f"{plan}: shared context/IO metadata differs")
        for group in groups:
            verify_separated_context(shared / group.name)
        verify_separated_context(shared / "head")
    else:
        groups = ()
    files, links, plans = qwen_resources(config, groups)
    links[f"model/{DESCRIPTOR_FILE}"] = "../" + DESCRIPTOR_FILE
    with tempfile.TemporaryDirectory(prefix="moe-package-reports-") as directory:
        return create_package(
            destination or config.output / "model.pte",
            _stage_package_reports(files, Path(directory)),
            links,
            plans,
            descriptor=descriptor,
        )
