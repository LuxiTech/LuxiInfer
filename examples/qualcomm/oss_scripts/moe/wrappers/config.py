# This file is part of LuxiInfer.
# Copyright (c) 2026 深圳陆兮科技有限公司 (LuxiTech Co., Ltd.)
# SPDX-License-Identifier: LicenseRef-LuxiTech-NC
#
# See LICENSES/LicenseRef-LuxiTech-NC.txt for the full terms.
# Commercial use requires a separate written license: https://www.luxitech.cn/

"""Resolve the numerical recipe and local inputs for a MoE export."""

from dataclasses import asdict, dataclass, replace
from importlib.util import find_spec
import json
import os
from pathlib import Path
import re

from executorch.examples.qualcomm.oss_scripts.moe.model.qwen35 import (
    DEFAULT_MODEL_CONFIG,
    ModelConfig,
    load_model_config,
    load_model_snapshot,
    model_config_from_dict,
)
from executorch.examples.qualcomm.oss_scripts.moe.profiles import (
    load_profile,
    resolve_target_profile,
)
from executorch.examples.qualcomm.oss_scripts.moe.target import (
    EXPORT_SOC_MODELS,
    TargetConfig,
)

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT.parents[3]
DEFAULT_EXPORT_CONFIG = DEFAULT_MODEL_CONFIG
DEFAULT_ATTENTION_CORE = "valid_online"


@dataclass(frozen=True)
class ExportConfig:
    soc_model: str
    model_settings: ModelConfig
    model_config: Path
    model: Path
    calibration_dir: Path
    output: Path
    source: str
    components: tuple[str, ...]
    phases: tuple[str, ...]
    format: str
    build: bool
    deploy_runtime: bool
    prefill_gdn_core: str
    gdn_state_vtcm: bool
    build_dir: Path
    qnn_binding: Path | None
    op_package_host: Path
    op_package_device: str
    device: str | None
    runtime_device_dir: str | None
    remote_root: str
    qnn_sdk_root: Path | None
    hexagon_sdk_root: Path | None
    hexagon_tools_root: Path | None
    android_ndk_root: Path | None
    corpus: Path | None
    images: tuple[Path, ...]
    calibration_device: str
    expert_batch: int
    image_height: int
    image_width: int
    vision_source: Path | None = None
    executorch_android_build: Path | None = None
    calib_image_dataset: str | None = None
    calib_dataset_dir: Path | None = None
    quantization_layer_batch: int = 4
    attention_core: str = DEFAULT_ATTENTION_CORE
    profile_paths: tuple[Path, ...] = ()

    @property
    def dsp_arch(self):
        return self.model_settings.target.dsp_arch

    def to_dict(self):
        data = asdict(self)
        del data["profile_paths"]
        data["dsp_arch"] = self.dsp_arch
        data["model_settings"] = self.model_settings.to_dict()
        return json.loads(json.dumps(data, default=str))


def prepared_calibration_identity(directory):
    complete = directory / "QUANTIZATION_COMPLETE.json"
    state = directory / "PREPARE_STATE.json"
    if complete.is_file():
        identity = json.loads(complete.read_text())
    elif state.is_file():
        identity = json.loads(state.read_text())["identity"]
    else:
        identity = {}
    return identity.get("quant_recipe"), identity.get("checkpoint_mapping")


def load_export_config(
    path=None,
    output=None,
    *,
    model_family="qwen35",
    device=None,
    soc_model=None,
    variant=None,
    components=None,
    model=None,
    source=None,
    calibration_dir=None,
    build_dir=None,
    executorch_android_build=None,
    qnn_sdk_root=None,
    qnn_binding=None,
    corpus=None,
    images=None,
    max_seq_len=None,
    prefill_ar_len=None,
    cache_experts=None,
    calib_image_dataset=None,
    calibration_device=None,
    quantization_layer_batch=None,
    calibration_dtype=None,
):
    direct = path is None
    automatic_calibration = direct and calibration_dir is None
    if direct and soc_model is not None and soc_model not in EXPORT_SOC_MODELS:
        raise ValueError(
            f"No export preset for {soc_model!r}. Choose from {EXPORT_SOC_MODELS} "
            "or supply --config."
        )
    path = Path(path or DEFAULT_EXPORT_CONFIG).resolve()
    profile_paths = []
    data = load_profile(path, relative_paths=("model_config",), sources=profile_paths)
    if not direct and data.get("model_family", model_family) != model_family:
        raise ValueError(f"Export profile does not select {model_family!r}")
    allowed = set(ExportConfig.__dataclass_fields__) - {
        "model_settings",
        "profile_paths",
        "model_config",
        "soc_model",
    }
    model_recipe = None
    if "targets" in data:
        selected = resolve_target_profile(data, soc_model=soc_model, variant=variant)
        model_recipe = selected["model"]
        data = selected["export"]
    else:
        if variant is not None:
            raise ValueError(
                "--variant requires a model-family configuration with targets"
            )
        if type(data.get("version")) is not int or data["version"] != 1:
            raise ValueError("Expected a version 1 export configuration")
        allowed.update(
            ("soc_model", "dsp_arch", "model_config", "model_family", "version")
        )
    unknown = data.keys() - allowed
    if unknown:
        raise ValueError(f"Unknown export settings: {sorted(unknown)}")

    for name, value in (
        ("model", model),
        ("calibration_dir", calibration_dir),
        ("build_dir", build_dir),
        ("executorch_android_build", executorch_android_build),
        ("qnn_sdk_root", qnn_sdk_root),
        ("qnn_binding", qnn_binding),
        ("corpus", corpus),
    ):
        if value is not None:
            data[name] = str(Path(value).resolve())
    if source is not None:
        data["source"] = source
    if images is not None:
        data["images"] = [str(Path(image).resolve()) for image in images]
        data["calib_image_dataset"] = None
    if calib_image_dataset is not None:
        data["calib_image_dataset"] = calib_image_dataset
        data["images"] = []

    def location(name, default=None, base=REPO):
        value = data.get(name, default)
        if value is None:
            return None
        if not isinstance(value, str) or not value:
            raise ValueError(f"{name} must be a nonempty path")
        target = Path(value)
        return (target if target.is_absolute() else base / target).resolve()

    output = (
        Path(output).resolve()
        if output is not None
        else location("output") or Path("moe_qnn").resolve()
    )
    model_path = location("model")
    if model_path is None:
        raise ValueError(
            "Supply --model with the local Hugging Face checkpoint directory"
        )
    components = (
        components
        if components is not None
        else data.get("components", ["text", "vision"])
    )
    checkpoint_file = model_path / "config.json"
    checkpoint_config = (
        json.loads(checkpoint_file.read_text())
        if isinstance(components, list)
        and "text" in components
        and checkpoint_file.is_file()
        else None
    )
    if model_recipe is None:
        config_path = location("model_config", "model.json", path.parent)
        if config_path is None:
            raise ValueError("model_config must name the numerical recipe")
        settings = load_model_config(
            config_path,
            sources=profile_paths,
            soc_model=soc_model or data.get("soc_model"),
            checkpoint_config=checkpoint_config,
        )
    else:
        config_path = path
        settings = model_config_from_dict(
            model_recipe, checkpoint_config=checkpoint_config
        )
    if calibration_dtype is not None:
        settings = replace(
            settings,
            quantization=replace(
                settings.quantization, calibration_dtype=calibration_dtype
            ),
        )
    layer_batch = (
        quantization_layer_batch
        if quantization_layer_batch is not None
        else data.get("quantization_layer_batch", 4)
    )
    if type(layer_batch) is not int or not 1 <= layer_batch <= 4:
        raise ValueError("quantization_layer_batch must be between 1 and 4")
    selected_soc = soc_model or data.get("soc_model", settings.target.soc_model)
    selected_arch = data.get("dsp_arch") if soc_model is None else None
    context = settings.context
    if max_seq_len is not None:
        context = replace(
            context,
            max_seq_len=max_seq_len,
        )
    if prefill_ar_len is not None:
        context = replace(context, prefill_ar_len=prefill_ar_len)
    schedule = settings.schedule
    if cache_experts is not None:
        schedule = replace(schedule, cache_experts=cache_experts)
    settings = replace(
        settings,
        target=TargetConfig.resolve(selected_soc, selected_arch),
        context=context,
        schedule=schedule,
    ).validate()
    if automatic_calibration and isinstance(components, list) and "text" in components:
        from executorch.examples.qualcomm.oss_scripts.moe.model.checkpoint import (
            checkpoint_mapping_identity,
        )
        from executorch.examples.qualcomm.oss_scripts.moe.quantize.recipe import (
            quant_recipe_identity,
        )
        from executorch.examples.qualcomm.oss_scripts.moe.quantize.provenance import (
            validate_checkpoint_source,
        )

        candidates = [output / "quantized"]
        try:
            previous = json.loads((output / "EXPORT_PLAN.json").read_text())[
                "configuration"
            ]
            recorded = (
                previous.get("calibration_dir")
                if Path(previous["output"]).resolve() == output
                else None
            )
        except (OSError, ValueError, KeyError, TypeError):
            recorded = None
        if isinstance(recorded, str) and recorded:
            candidates.append(Path(recorded))
        candidates.append(output.with_name(output.name + "-calibration"))
        for candidate in candidates:
            if (
                not (candidate / "PREPARE_STATE.json").is_file()
                and not (candidate / "QUANTIZATION_COMPLETE.json").is_file()
            ):
                continue
            if candidate.resolve() != output / "quantized":
                try:
                    prepared = load_model_snapshot(candidate / "MODEL_CONFIG.json")
                    validate_checkpoint_source(
                        model_path,
                        json.loads((candidate / "DATA.json").read_text()),
                    )
                    if (
                        prepared_calibration_identity(candidate)
                        != (
                            quant_recipe_identity(model_family),
                            checkpoint_mapping_identity(model_family),
                        )
                        or prepared.compile_settings() != settings.compile_settings()
                        or prepared.quantization != settings.quantization
                        or prepared.target != settings.target
                    ):
                        continue
                except (OSError, ValueError, KeyError, TypeError):
                    continue
            data["calibration_dir"] = str(candidate.resolve())
            break
    phases = data.get("phases", ["prefill", "decode"])
    for name, values, supported in (
        ("components", components, {"text", "vision"}),
        ("phases", phases, {"prefill", "decode"}),
    ):
        if (
            not isinstance(values, list)
            or not values
            or any(
                not isinstance(value, str) or value not in supported for value in values
            )
            or len(set(values)) != len(values)
        ):
            raise ValueError(
                f"{name} must select distinct values from {sorted(supported)}"
            )
    source = data.get("source", "calibrated")
    format_name = data.get("format", "pte")
    if source not in ("calibrated", "safetensors") or format_name not in ("pte", "qnn"):
        raise ValueError("Use source=calibrated/safetensors and format=pte/qnn")
    corpus = location("corpus")
    if "text" in components and source == "safetensors" and corpus is None:
        raise ValueError("Supply --corpus with the training JSONL for text calibration")
    if format_name == "qnn" and set(phases) != {"prefill", "decode"}:
        raise ValueError(
            "Shared QNN contexts contain both phases; phases selects PTE plans only"
        )
    build = data.get("build", True)
    if type(build) is not bool:
        raise ValueError("build must be a JSON boolean")
    if build and "text" in components and selected_soc not in EXPORT_SOC_MODELS:
        raise ValueError(
            f"The native MoE text runtime supports {EXPORT_SOC_MODELS}. "
            f"Received {selected_soc}."
        )
    deploy_runtime = data.get("deploy_runtime", False)
    if type(deploy_runtime) is not bool:
        raise ValueError("deploy_runtime must be a JSON boolean")
    capture_weights = "text" in components and format_name == "pte"
    deploy_runtime = deploy_runtime and capture_weights
    prefill_gdn_core = data.get(
        "prefill_gdn_core", settings.target.default_prefill_gdn_core
    )
    settings.target.check_prefill_gdn_core(prefill_gdn_core)
    gdn_state_vtcm = data.get("gdn_state_vtcm", False)
    if type(gdn_state_vtcm) is not bool:
        raise ValueError("gdn_state_vtcm must be a JSON boolean")
    from executorch.examples.qualcomm.oss_scripts.moe.quantize.execution import (
        resolve_device,
    )

    calibration_device = resolve_device(
        calibration_device
        if calibration_device is not None
        else data.get("calibration_device", "auto")
    )
    if calibration_device == "cpu":
        layer_batch = 1
    if (
        source == "safetensors"
        and "text" in components
        and (
            settings.quantization.attention != "gptq"
            or not settings.quantization.expert_gptq_only
            or settings.quantization.embedding != "int4_g32"
            or settings.quantization.router_shared != "w8a16_gptq"
        )
    ):
        raise ValueError(
            "Raw text preparation requires all-GPTQ weights and INT4 embedding"
        )
    if "text" in components and settings.quantization.head != "w4a16_gptq":
        raise ValueError("The shared text exporter requires a GPTQ W4A16 head")
    dimensions = {name: data.get(name, 448) for name in ("image_height", "image_width")}
    if any(
        type(value) is not int or value < 32 or value % 32
        for value in dimensions.values()
    ):
        raise ValueError("Image dimensions must be positive multiples of 32")
    batch = data.get("expert_batch", 8)
    if type(batch) is not int or batch not in (1, 2, 4, 8, 16, 32):
        raise ValueError("Invalid expert_batch")
    images = data.get("images", [])
    if not isinstance(images, list) or any(
        not isinstance(p, str) or not p for p in images
    ):
        raise ValueError("images must contain calibration image paths")
    vision_source = location("vision_source")
    image_dataset = data.get("calib_image_dataset")
    if image_dataset not in (None, "coco8", "coco128"):
        raise ValueError("Use coco8 or coco128 for calib_image_dataset")
    if (
        "vision" in components
        and not images
        and not image_dataset
        and vision_source is None
    ):
        raise ValueError("Vision export requires calibration images")
    build_dir = location("build_dir") or output / "build"
    if device is None:
        device = data.get("device") or os.environ.get("ANDROID_SERIAL")
    if device is not None and (not isinstance(device, str) or not device):
        raise ValueError("device must be an ADB serial string")
    remote = data.get("remote_root", "/data/local/tmp/qwen35-moe-export")
    if not isinstance(remote, str) or not remote:
        raise ValueError("remote_root must be an absolute device path")
    runtime = data.get("runtime_device_dir", f"{remote}/qnn-runtime")
    package = data.get("op_package_device", f"{remote}/libet_qnnop.so")
    if package is None:
        raise ValueError("op_package_device must name the deployed package")
    for name, value in (
        ("remote_root", remote),
        ("runtime_device_dir", runtime),
        ("op_package_device", package),
    ):
        if value is not None and (
            not isinstance(value, str)
            or not re.fullmatch(r"/[A-Za-z0-9_./-]+", value)
            or ".." in Path(value).parts
        ):
            raise ValueError(f"Invalid absolute device path: {name}")
    if not remote.startswith("/data/local/tmp/"):
        raise ValueError("Use a dedicated remote_root under /data/local/tmp")
    if capture_weights and (not device or not runtime):
        raise ValueError(
            "SDK weight capture needs a runtime_device_dir and an ADB serial. "
            "Use --device, ANDROID_SERIAL or the local profile's device."
        )
    if deploy_runtime and not runtime.startswith("/data/local/tmp/"):
        raise ValueError("Use a dedicated runtime_device_dir under /data/local/tmp")

    binding = location("qnn_binding")
    if binding is None:
        spec = find_spec("executorch.backends.qualcomm.python.PyQnnManagerAdaptor")
        if spec is not None and spec.origin:
            binding = Path(spec.origin).resolve()
    config = ExportConfig(
        profile_paths=tuple(dict.fromkeys(profile_paths)),
        soc_model=settings.target.soc_model,
        model_settings=settings,
        attention_core=data.get("attention_core", DEFAULT_ATTENTION_CORE),
        model_config=config_path,
        model=model_path,
        calibration_dir=location("calibration_dir") or output / "quantized",
        output=output,
        source=source,
        components=tuple(components),
        phases=tuple(phases),
        format=format_name,
        build=build,
        deploy_runtime=deploy_runtime,
        prefill_gdn_core=prefill_gdn_core,
        gdn_state_vtcm=gdn_state_vtcm,
        build_dir=build_dir,
        qnn_binding=binding,
        op_package_host=location(
            "op_package_host",
            str(build_dir / "op-package/x86_64-linux-clang/libQnnDeltaNetOpPackage.so"),
        ),
        op_package_device=package,
        device=device,
        runtime_device_dir=runtime,
        remote_root=remote,
        qnn_sdk_root=location("qnn_sdk_root", os.environ.get("QNN_SDK_ROOT")),
        hexagon_sdk_root=location(
            "hexagon_sdk_root", os.environ.get("HEXAGON_SDK_ROOT")
        ),
        hexagon_tools_root=location(
            "hexagon_tools_root", os.environ.get("HEXAGON_TOOLS_ROOT")
        ),
        android_ndk_root=location(
            "android_ndk_root", os.environ.get("ANDROID_NDK_ROOT")
        ),
        corpus=corpus,
        images=tuple((REPO / p).resolve() for p in images),
        calibration_device=calibration_device,
        expert_batch=batch,
        quantization_layer_batch=layer_batch,
        image_height=dimensions["image_height"],
        image_width=dimensions["image_width"],
        vision_source=vision_source,
        executorch_android_build=location("executorch_android_build")
        or Path(
            os.environ.get("EXECUTORCH_ANDROID_BUILD") or REPO / "build-android"
        ).resolve(),
        calib_image_dataset=image_dataset,
        calib_dataset_dir=location(
            "calib_dataset_dir", "llama-output/.calibration-datasets"
        ),
    )
    if config.attention_core not in ("sdk", "valid_online"):
        raise ValueError("Unsupported Attention core")
    if config.attention_core == "valid_online" and not settings.cache.append_only:
        raise ValueError("Valid-length Attention requires append-only KV cache")
    if config.output == config.calibration_dir:
        raise ValueError(
            "Use a separate output directory to preserve calibration artifacts"
        )
    if config.output.is_relative_to(config.calibration_dir):
        raise ValueError("Use non-overlapping export and calibration directories")
    return config
