# This file is part of LuxiInfer.
# Copyright (c) 2026 深圳陆兮科技有限公司 (LuxiTech Co., Ltd.)
# SPDX-License-Identifier: LicenseRef-LuxiTech-NC
#
# See LICENSES/LicenseRef-LuxiTech-NC.txt for the full terms.
# Commercial use requires a separate written license: https://www.luxitech.cn/

import argparse
import json
import re
from dataclasses import replace
from pathlib import Path, PurePosixPath

from executorch.examples.qualcomm.oss_scripts.moe.cli import (
    RuntimeParser,
    runtime_options,
)
from executorch.examples.qualcomm.oss_scripts.moe.model.qwen35 import (
    DEFAULT_MODEL_CONFIG,
    load_model_snapshot,
    model_config_from_dict,
)
from executorch.examples.qualcomm.oss_scripts.moe.package import (
    EXTRACT_STATE,
    PackageReader,
)
from executorch.examples.qualcomm.oss_scripts.moe.profiles import (
    load_profile,
    resolve_target_profile,
)
from executorch.examples.qualcomm.oss_scripts.moe.target import SOC_MODELS, TargetConfig

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT.parents[3]

_DEPLOYMENT_KEYS = {
    "artifacts",
    "build_dir",
    "cache_experts",
    "decode_pte",
    "device",
    "embedding_table",
    "local_decode_pte",
    "local_prefill_pte",
    "model",
    "prefill_io_workers",
    "prefill_pte",
    "read_chunk_kib",
    "remote_root",
    "remote_weights",
    "runtime_device_dir",
    "shared_model",
    "vision_artifacts",
}


def _resolve_settings(options, defaults, profile, package, snapshot_path):
    """Apply local runtime tuning to the selected numerical profile or PTE snapshot."""
    runtime_catalog = "targets" in profile
    if not runtime_catalog:
        defaults.update(profile)
    model_path = options.model_config
    if model_path is None and snapshot_path is None:
        if runtime_catalog:
            model_path = options.config
        else:
            model_path = REPO / defaults.get("model_config", DEFAULT_MODEL_CONFIG)

    model = None
    if model_path is not None:
        model = (
            profile
            if runtime_catalog and model_path == options.config
            else load_profile(model_path)
        )
    model_catalog = model is not None and "targets" in model
    settings = (
        model_config_from_dict(model)
        if model is not None and not model_catalog
        else None
    )
    if options.variant is not None and not (runtime_catalog or model_catalog):
        raise ValueError("--variant requires a model configuration with named targets")

    soc = options.soc_model
    snapshot = None
    if snapshot_path is not None:
        try:
            snapshot = (
                model_config_from_dict(package.read_json("MODEL_CONFIG.json"))
                if package is not None
                else load_model_snapshot(snapshot_path)
            )
        except (ValueError, OSError):
            # A complete external numerical profile can replace an unreadable snapshot.
            if settings is None or runtime_catalog or options.model_config is None:
                raise
    if snapshot is not None:
        if soc is not None and soc != snapshot.target.soc_model:
            raise ValueError(
                f"Requested target {soc} differs from model target {snapshot.target.soc_model}"
            )
        soc = snapshot.target.soc_model
    if settings is not None:
        declared = model.get("target", {}).get("soc_model")
        if (
            declared
            and soc
            and declared != soc
            and (snapshot is not None or runtime_catalog)
        ):
            raise ValueError(
                f"Numerical profile target {declared} differs from selected target {soc}"
            )
        if snapshot is not None:
            settings = replace(settings, target=snapshot.target)
        soc = soc or settings.target.soc_model
    soc = soc or defaults.get("soc_model")

    if runtime_catalog:
        selected = resolve_target_profile(profile, soc, options.variant)
        runtime = selected["runtime"]
        unknown = runtime.keys() - _DEPLOYMENT_KEYS
        if unknown:
            raise ValueError(f"Unknown inference runtime settings: {sorted(unknown)}")
        if "model" in runtime and not isinstance(runtime["model"], str):
            raise ValueError("runtime.model must be a checkpoint directory path")
        schedule = selected["model"].get("schedule", {})
        if not isinstance(schedule, dict):
            raise ValueError("Expected an object for model.schedule")
        for key in ("cache_experts", "read_chunk_kib", "prefill_io_workers"):
            if key in schedule:
                defaults[key] = schedule[key]
        defaults.update(runtime)
        if model is profile:
            return model_path, model_config_from_dict(selected["model"])
    if model is None:
        return snapshot_path, snapshot
    if model_catalog:
        selected = resolve_target_profile(model, soc, options.variant)
        settings = model_config_from_dict(selected["model"])
    return model_path, settings


def parse_args(argv=None, *, options=None):
    config_parser = runtime_options()
    config_parser.add_argument("--soc-model", "--soc_model", choices=SOC_MODELS)
    config_parser.add_argument(
        "--variant", help="Named variant of the selected model target"
    )
    bound = options is not None
    if bound:
        options = argparse.Namespace(**vars(options))
    options, argv = config_parser.parse_known_args(argv, namespace=options)
    if not bound:
        from executorch.examples.qualcomm.oss_scripts.moe.cli import (
            bind_runtime_options,
        )

        bind_runtime_options(options, "qwen35")
    weights = options.weights_path.resolve() if options.weights_path else None
    image_cold_profile_dir = None
    package = None
    if weights is not None and weights.is_file():
        image_cold_profile_dir = weights.parent
        package = options.package or PackageReader(weights)
        weights = package.cache_root()

    packaged = weights is not None and (
        package is not None or (weights / EXTRACT_STATE).is_file()
    )
    defaults = {}
    if not packaged and weights is not None and (weights / "device.json").is_file():
        defaults = json.loads((weights / "device.json").read_text())
    profile = {}
    if options.config is not None:
        profile = json.loads(options.config.read_text())
        if not isinstance(profile, dict):
            raise ValueError("Expected an inference profile object")
        if "extends" in profile:
            # Standalone deployment profiles resolve model_config from the repository.
            profile = load_profile(options.config, relative_paths=("model_config",))

    snapshot_path = None
    if weights is not None:
        if package is not None:
            has_settings = "MODEL_CONFIG.json" in package.entries
        else:
            has_settings = (weights / "MODEL_CONFIG.json").is_file()
        if has_settings:
            snapshot_path = weights / "MODEL_CONFIG.json"
    try:
        model_configuration, settings = _resolve_settings(
            options, defaults, profile, package, snapshot_path
        )
    except (ValueError, OSError) as error:
        config_parser.error(str(error))

    if weights is not None:
        if packaged:
            defaults["model"] = str(weights)
        if package is not None:
            has_shared = any(
                name.startswith("shared-model/") for name in package.entries
            )
            has_decode = "plans/decode.pte" in package.entries
        else:
            has_shared = (weights / "shared-model").is_dir()
            has_decode = (weights / "plans/decode.pte").is_file()
        defaults.update(
            artifacts=str(weights),
            shared_model=str(weights / ("shared-model" if has_shared else "separated")),
            embedding_table=str(weights / "embedding.int4"),
            vision_artifacts=str(weights / "vision"),
            local_prefill_pte=None,
            local_decode_pte=(
                str(weights / "plans/decode.pte") if has_decode else None
            ),
        )
    if options.descriptor and (
        options.descriptor.backend != "qwen35"
        or options.descriptor.backend_version != 1
    ):
        config_parser.error("This runtime requires the qwen35 backend version 1")
    from executorch.examples.qualcomm.oss_scripts.moe.model.chat import QwenChat

    options.chat = (
        QwenChat.from_options(options.descriptor.chat)
        if options.descriptor and options.descriptor.chat
        else None
    )
    if (
        options.config
        and profile.get("model_family", options.model_family) != options.model_family
    ):
        config_parser.error("Profile and requested model family differ")
    if options.soc_model is None:
        options.soc_model = (
            settings.target.soc_model
            if weights or options.model_config or "targets" in profile
            else defaults.get("soc_model", settings.target.soc_model)
        )
    schedule = settings.schedule
    parser = RuntimeParser(
        parents=[config_parser],
        description="Qwen3.5-35B-A3B Native MoE inference",
    )
    parser.add_argument("--device", default=defaults.get("device"), help="ADB serial")
    parser.add_argument("--model", type=Path, default=defaults.get("model"))
    parser.add_argument(
        "--build-dir",
        type=Path,
        default=REPO / defaults.get("build_dir", "build/moe/qwen35-35B-A3B"),
    )
    parser.add_argument(
        "-a",
        "--output",
        type=Path,
        default=REPO / "llama-output/qwen35-35B-A3B",
    )
    remote = "/data/local/tmp/qwen35-moe-export"
    parser.add_argument(
        "--prefill-pte",
        default=defaults.get("prefill_pte", remote + "/model/prefill/prefill.pte"),
        help="Existing full prefill PTE on the device; sequence plans must match the prompt length",
    )
    parser.add_argument(
        "--decode-pte",
        default=defaults.get("decode_pte", remote + "/model/decode/decode.pte"),
        help="Existing full AR1 PTE path on the device",
    )
    parser.add_argument(
        "--remote-weights", default=defaults.get("remote_weights", remote + "/weights")
    )
    parser.add_argument(
        "--remote-root", default=defaults.get("remote_root", remote + "/runtime")
    )
    parser.add_argument(
        "--embedding-table",
        type=Path,
        default=(
            REPO / defaults["embedding_table"]
            if settings.quantization.embedding == "int4_g32"
            and defaults.get("embedding_table")
            else None
        ),
        help="Packed group-32 INT4 table; recipe is selected by --model-config",
    )
    parser.add_argument(
        "--shared-model",
        type=Path,
        default=(
            REPO / defaults["shared_model"] if defaults.get("shared_model") else None
        ),
        help="Separated shared contexts for all 40 layers",
    )
    parser.add_argument("--prompt", default="什么是注意力机制,你用python来实现一下")
    parser.add_argument("--image-path", "--image_path", type=Path)
    parser.add_argument(
        "--with-vision",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Keep the vision encoder available for initial or later /image turns",
    )
    parser.add_argument(
        "--temperature", "--temp", type=float, default=settings.generation.temperature
    )
    parser.add_argument(
        "--interactive",
        action=argparse.BooleanOptionalAction,
        default=settings.generation.interactive,
    )
    parser.add_argument(
        "--stream",
        action=argparse.BooleanOptionalAction,
        default=settings.generation.stream,
    )
    parser.add_argument(
        "--deploy-weights", action=argparse.BooleanOptionalAction, default=True
    )
    parser.add_argument(
        "--vision-artifacts",
        type=Path,
        default=(
            REPO / defaults["vision_artifacts"]
            if defaults.get("vision_artifacts")
            else None
        ),
    )
    parser.add_argument(
        "--runtime-vision-bin",
        help="Reuse this existing device vision.bin after checking its SHA256",
    )
    parser.add_argument(
        "--max-seq-len",
        "--decode-capacity",
        dest="decode_capacity",
        type=int,
        default=settings.context.max_seq_len,
    )
    parser.add_argument(
        "--kv-dtype", choices=["uint16"], default=settings.cache.kv_dtype
    )
    parser.add_argument(
        "--max-new-tokens", type=int, default=settings.generation.max_new_tokens
    )
    parser.add_argument(
        "--enable-thinking",
        action=argparse.BooleanOptionalAction,
        default=settings.generation.enable_thinking,
    )
    parser.add_argument("--system-prompt", default=settings.generation.system_prompt)
    parser.add_argument(
        "--prefill-async-io",
        action=argparse.BooleanOptionalAction,
        default=schedule.prefill_async_io,
    )
    parser.add_argument(
        "--startup-prefetch",
        choices=["none", "sync", "overlap"],
        default=schedule.startup_prefetch,
    )
    parser.add_argument(
        "--startup-io-workers", type=int, default=schedule.startup_io_workers
    )
    parser.add_argument(
        "--decode-hit-first",
        action=argparse.BooleanOptionalAction,
        default=schedule.decode_hit_first,
    )
    parser.add_argument(
        "--decode-ready-io",
        action=argparse.BooleanOptionalAction,
        default=schedule.decode_ready_io,
    )
    parser.add_argument(
        "--overlap-feedback",
        action=argparse.BooleanOptionalAction,
        default=schedule.overlap_feedback,
    )
    parser.add_argument(
        "--kv-append-only",
        action=argparse.BooleanOptionalAction,
        default=settings.cache.append_only,
    )
    parser.add_argument(
        "--state-swap",
        action=argparse.BooleanOptionalAction,
        default=settings.cache.state_swap,
    )
    parser.add_argument(
        "--local-prefill-pte",
        type=Path,
        default=(
            Path(defaults["local_prefill_pte"])
            if defaults.get("local_prefill_pte")
            else None
        ),
        help="Local packed plan; its JSON sidecar is validated and deployed",
    )
    parser.add_argument(
        "--local-decode-pte",
        type=Path,
        default=(
            Path(defaults["local_decode_pte"])
            if defaults.get("local_decode_pte")
            else None
        ),
        help="Local packed decode plan and JSON sidecar",
    )
    parser.add_argument(
        "--runtime-device-dir",
        default=defaults.get("runtime_device_dir"),
        help="Device directory containing QNN runtime libraries",
    )
    parser.add_argument(
        "--cache-experts",
        type=int,
        choices=[16, 32, 64],
        default=defaults.get("cache_experts", schedule.cache_experts),
        help="Resident LRU expert slots per layer, shared by prefill and decode",
    )
    parser.add_argument(
        "--ignore-eos",
        action=argparse.BooleanOptionalAction,
        default=settings.generation.ignore_eos,
    )
    parser.add_argument(
        "--io-workers", type=int, choices=[4, 8, 16], default=schedule.io_workers
    )
    parser.add_argument(
        "--prefill-io-workers",
        type=int,
        choices=range(1, 17),
        default=defaults.get("prefill_io_workers", schedule.prefill_io_workers),
        help="Override prefill readers independently of decode",
    )
    parser.add_argument(
        "--read-chunk-kib",
        type=int,
        choices=[64, 128, 256, 512, 1024],
        default=defaults.get("read_chunk_kib", schedule.read_chunk_kib),
    )
    options.model_config = model_configuration
    args = parser.parse_args(argv, namespace=options)
    args.image_cold_profile_dir = image_cold_profile_dir
    args.package = package
    args.package_manifest = package.manifest if package is not None else None
    if args.image_path and args.with_vision is False:
        parser.error("--image-path conflicts with --no-with-vision")
    args.with_vision = (
        bool(args.image_path) if args.with_vision is None else args.with_vision
    )
    if args.runtime_vision_bin and not args.with_vision:
        parser.error("--runtime-vision-bin requires --with-vision or --image-path")
    args.artifacts = REPO / defaults["artifacts"] if defaults.get("artifacts") else None
    if args.artifacts is not None:
        if args.vision_artifacts is None:
            args.vision_artifacts = args.artifacts / "vision"
    elif not args.print_config:
        parser.error(
            "Provide --weights-path with the exported model.pte or export directory"
        )
    if args.model is None and not args.print_config:
        parser.error(
            "Provide --model with the checkpoint directory for these exported artifacts"
        )
    try:
        target = TargetConfig.resolve(args.soc_model)
    except ValueError as error:
        parser.error(str(error))
    args.dsp_arch = target.dsp_arch
    args.model_settings = replace(
        settings,
        target=target,
        context=replace(settings.context, max_seq_len=args.decode_capacity),
        cache=replace(
            settings.cache,
            kv_dtype=args.kv_dtype,
            append_only=args.kv_append_only,
            state_swap=args.state_swap,
        ),
        generation=replace(
            settings.generation,
            enable_thinking=args.enable_thinking,
            system_prompt=args.system_prompt,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            ignore_eos=args.ignore_eos,
            interactive=args.interactive,
            stream=args.stream,
        ),
        schedule=replace(
            schedule,
            cache_experts=args.cache_experts,
            prefill_async_io=args.prefill_async_io,
            startup_prefetch=args.startup_prefetch,
            startup_io_workers=args.startup_io_workers,
            decode_hit_first=args.decode_hit_first,
            decode_ready_io=args.decode_ready_io,
            overlap_feedback=args.overlap_feedback,
            io_workers=args.io_workers,
            prefill_io_workers=args.prefill_io_workers,
            read_chunk_kib=args.read_chunk_kib,
        ),
    )
    try:
        args.model_settings = args.model_settings.validate()
    except ValueError as error:
        parser.error(str(error))
    if args.embedding_table and settings.quantization.embedding != "int4_g32":
        parser.error("--embedding-table requires the int4_g32 embedding recipe")
    if args.image_path and args.prompt.count("<image>") > 1:
        parser.error("Only one image is supported")
    if not args.shared_model and not args.print_config:
        parser.error("Device chat requires separated shared weights")
    if not 1 <= args.max_new_tokens <= args.decode_capacity:
        parser.error("--max-new-tokens exceeds the configured context capacity")
    for value in [
        args.prefill_pte,
        args.decode_pte,
        args.remote_root,
        args.remote_weights,
        *([args.runtime_device_dir] if args.runtime_device_dir else []),
        *([args.runtime_vision_bin] if args.runtime_vision_bin else []),
    ]:
        if (
            not re.fullmatch(r"/[A-Za-z0-9_./-]+", value)
            or ".." in PurePosixPath(value).parts
        ):
            parser.error(
                "Device paths must be absolute paths without whitespace, shell syntax or .. components"
            )
    if not args.remote_root.startswith("/data/local/tmp/"):
        parser.error(
            "--remote-root must be a dedicated directory under /data/local/tmp"
        )
    return args
