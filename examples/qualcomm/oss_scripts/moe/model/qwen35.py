# This file is part of LuxiInfer.
# Copyright (c) 2026 深圳陆兮科技有限公司 (LuxiTech Co., Ltd.)
# SPDX-License-Identifier: LicenseRef-LuxiTech-NC
#
# See LICENSES/LicenseRef-LuxiTech-NC.txt for the full terms.
# Commercial use requires a separate written license: https://www.luxitech.cn/

from dataclasses import asdict, dataclass, field
import hashlib
import json
import math
from pathlib import Path

from executorch.examples.qualcomm.oss_scripts.moe.model.layout import (
    check_group_weights,
    checkpoint_layer_types,
    compiled_groups,
    LEGACY_LAYER_TYPES,
    QWEN35,
    validate_layer_types,
)
from executorch.examples.qualcomm.oss_scripts.moe.profiles import (
    load_profile,
    resolve_target_profile,
)
from executorch.examples.qualcomm.oss_scripts.moe.target import TargetConfig

DEFAULT_MODEL_CONFIG = (
    Path(__file__).resolve().parents[1] / "configs/qwen35_35b_a3b/config.json"
)


from executorch.examples.qualcomm.oss_scripts.moe.quantize.strategy import (
    QuantizationConfig,
)


@dataclass(frozen=True)
class CacheConfig:
    kv_dtype: str = "uint16"
    gdn_state_dtype: str = "uint16"
    conv_state_dtype: str = "uint16"
    append_only: bool = True
    state_swap: bool = True


@dataclass(frozen=True)
class ContextConfig:
    max_seq_len: int = 1152
    prefill_ar_len: int = 128


@dataclass(frozen=True)
class GenerationConfig:
    enable_thinking: bool = True
    system_prompt: str = "你是一个有帮助的人工智能助手。"
    max_new_tokens: int = 128
    temperature: float = 0
    ignore_eos: bool = False
    interactive: bool = False
    stream: bool = True


@dataclass(frozen=True)
class ScheduleConfig:
    cache_experts: int = 32
    prefill_async_io: bool = True
    startup_prefetch: str = "overlap"
    io_workers: int = 8
    startup_io_workers: int = 4
    read_chunk_kib: int = 256
    decode_hit_first: bool = True
    decode_ready_io: bool = True
    overlap_feedback: bool = True
    prefill_io_workers: int | None = None

    @property
    def prefill_readers(self) -> int:
        return (
            self.io_workers
            if self.prefill_io_workers is None
            else self.prefill_io_workers
        )


@dataclass(frozen=True)
class ModelConfig:
    target: TargetConfig = field(default_factory=TargetConfig)
    quantization: QuantizationConfig = field(default_factory=QuantizationConfig)
    cache: CacheConfig = field(default_factory=CacheConfig)
    context: ContextConfig = field(default_factory=ContextConfig)
    generation: GenerationConfig = field(default_factory=GenerationConfig)
    schedule: ScheduleConfig = field(default_factory=ScheduleConfig)
    layer_types: tuple[str, ...] = LEGACY_LAYER_TYPES

    def validate(self):
        validate_layer_types(self.layer_types, QWEN35.layers)
        self.target.validate()
        q, c, x, g, s = (
            self.quantization,
            self.cache,
            self.context,
            self.generation,
            self.schedule,
        )
        integers = (
            q.expert_bits,
            q.expert_activation_bits,
            q.expert_gu_group,
            q.expert_down_group,
            q.reconstruction_steps,
            q.reconstruction_min_steps,
            q.reconstruction_patience,
            x.max_seq_len,
            x.prefill_ar_len,
            g.max_new_tokens,
            s.cache_experts,
            s.io_workers,
            s.prefill_readers,
            s.startup_io_workers,
            s.read_chunk_kib,
        )
        if any(type(v) is not int for v in integers):
            raise ValueError(
                "Bit widths, groups, lengths, counts and reconstruction steps must be integers"
            )
        if any(
            type(v) not in (int, float)
            for v in (
                q.expert_gptq_damping,
                q.router_gptq_damping,
                q.matrix_gptq_damping,
                q.reconstruction_min_delta,
                *(
                    ()
                    if q.reconstruction_target_nmse is None
                    else (q.reconstruction_target_nmse,)
                ),
            )
        ):
            raise ValueError(
                "GPTQ damping and reconstruction tolerances must be numeric"
            )
        if q.attention not in {"source_qdq", "gptq"}:
            raise ValueError(
                "Attention is loaded from calibrated QDQ; requantize the source to change its precision"
            )
        if q.vision not in {"w8a16", "w8a16_gptq"}:
            raise ValueError("The vision exporter currently supports the W8A16 recipe")
        if q.head not in {"source_qdq", "w4a16_gptq"}:
            raise ValueError("Unsupported head recipe")
        if q.calibration_dtype not in {"bfloat16", "float32"}:
            raise ValueError("calibration_dtype must be bfloat16 or float32")
        if (
            q.expert_bits,
            q.expert_activation_bits,
            q.expert_gu_group,
            q.expert_down_group,
        ) != (2, 8, 1024, 512):
            raise ValueError(
                "Native MoE requires reconstructed N2/A8, GU group 1024 and down group 512"
            )
        if q.router_shared not in {"w8a16_gptq", "fp16"} or q.embedding not in {
            "int4_g32",
            "bf16",
        }:
            raise ValueError("Unsupported Router/shared or embedding recipe")
        if (
            any(
                not math.isfinite(v) or v <= 0
                for v in (
                    q.expert_gptq_damping,
                    q.router_gptq_damping,
                    q.matrix_gptq_damping,
                )
            )
            or q.reconstruction_steps < 0
            or q.reconstruction_min_steps < 0
            or q.reconstruction_patience < 0
            or not math.isfinite(q.reconstruction_min_delta)
            or not 0 <= q.reconstruction_min_delta < 1
            or (
                q.reconstruction_target_nmse is not None
                and (
                    not math.isfinite(q.reconstruction_target_nmse)
                    or q.reconstruction_target_nmse < 0
                )
            )
        ):
            raise ValueError(
                "Use positive GPTQ damping, nonnegative reconstruction limits and a finite relative min_delta in [0, 1)"
            )
        if any(
            dtype != "uint16"
            for dtype in (c.kv_dtype, c.conv_state_dtype, c.gdn_state_dtype)
        ):
            raise ValueError("Qwen KV, convolution and GDN state caches require UINT16")
        if (
            not 1024 <= x.max_seq_len <= 32768
            or x.max_seq_len % 128
            or x.prefill_ar_len != 128
        ):
            raise ValueError(
                "Use AR128 and an aligned context from 1024 through 32768 tokens"
            )
        if (
            not isinstance(g.system_prompt, str)
            or not g.system_prompt
            or not 1 <= g.max_new_tokens <= x.max_seq_len
        ):
            raise ValueError(
                "Generation needs a nonempty system prompt and valid output length"
            )
        if (
            type(g.temperature) not in (int, float)
            or not math.isfinite(g.temperature)
            or g.temperature < 0
        ):
            raise ValueError("temperature must be finite and nonnegative")
        if s.cache_experts not in {16, 32, 64}:
            raise ValueError("Use 16, 32 or 64 expert slots per layer")
        if (
            s.io_workers not in {4, 8, 16}
            or not 1 <= s.prefill_readers <= 16
            or not 1 <= s.startup_io_workers <= 16
            or s.read_chunk_kib not in {64, 128, 256, 512, 1024}
        ):
            raise ValueError("Invalid expert IO workers or read chunk size")
        if s.startup_prefetch not in {"none", "sync", "overlap"}:
            raise ValueError("Invalid startup prefetch policy")
        if not s.prefill_async_io and s.startup_prefetch != "none":
            raise ValueError(
                "Startup prefetch requires prefill_async_io; select startup_prefetch=none"
            )
        for value in (
            q.expert_gptq_only,
            c.append_only,
            c.state_swap,
            g.enable_thinking,
            g.ignore_eos,
            g.interactive,
            g.stream,
            s.prefill_async_io,
            s.decode_hit_first,
            s.decode_ready_io,
            s.overlap_feedback,
        ):
            if type(value) is not bool:
                raise ValueError("Boolean model settings must be JSON true/false")
        if s.decode_ready_io and not s.decode_hit_first:
            raise ValueError("decode_ready_io requires decode_hit_first")
        return self

    def to_dict(self):
        data = dict(version=1, **asdict(self))
        if self.schedule.prefill_io_workers is None:
            del data["schedule"]["prefill_io_workers"]
        if self.layer_types == LEGACY_LAYER_TYPES:
            del data["layer_types"]
        else:
            data["layer_types"] = list(self.layer_types)
        data["target"] = self.target.to_dict()
        return data

    def compile_settings(self):
        settings = dict(
            quantization={
                "attention": self.quantization.attention,
                "router_shared": self.quantization.router_shared,
            },
            cache={k: v for k, v in asdict(self.cache).items() if k.endswith("dtype")},
            context=asdict(self.context),
        )
        if self.layer_types != LEGACY_LAYER_TYPES:
            settings["layer_types"] = list(self.layer_types)
        return settings

    @property
    def prefill_workspace_tokens(self):
        return 1024

    def matches_compile_settings(self, compiled):
        if not isinstance(compiled, dict) or not isinstance(
            compiled.get("context"), dict
        ):
            return False
        context = dict(compiled["context"])
        # Older manifests included a host workspace limit in the graph identity.
        context.pop("max_prefill_tokens", None)
        return {**compiled, "context": context} == self.compile_settings()


def load_model_config(
    path=DEFAULT_MODEL_CONFIG,
    *,
    checkpoint_config=None,
    sources=None,
    soc_model=None,
    variant=None,
):
    data = load_profile(path, sources=sources)
    if "targets" in data:
        data = resolve_target_profile(data, soc_model, variant)["model"]
    elif variant is not None:
        raise ValueError(
            "A named variant requires a model-family configuration with targets"
        )
    return model_config_from_dict(data, checkpoint_config=checkpoint_config)


def load_model_snapshot(path):
    """Read the self-contained settings saved with calibrated or compiled artifacts."""
    return model_config_from_dict(json.loads(Path(path).read_text()))


def model_config_from_dict(data, *, checkpoint_config=None):
    if (
        not isinstance(data, dict)
        or type(data.get("version", 1)) is not int
        or data.get("version", 1) != 1
    ):
        raise ValueError("Expected a version 1 model configuration object")
    unknown = set(data) - {
        "version",
        "target",
        "quantization",
        "cache",
        "context",
        "generation",
        "schedule",
        "layer_types",
    }
    if unknown:
        raise ValueError(f"Unknown model configuration sections: {sorted(unknown)}")
    if not isinstance(data.get("context", {}), dict) or not isinstance(
        data.get("schedule", {}), dict
    ):
        raise ValueError("Expected context and schedule configuration objects")
    context = dict(data.get("context", {}))
    context.pop("max_prefill_tokens", None)
    schedule = dict(data.get("schedule", {}))
    # Earlier snapshots recorded both fixed runtime policies.
    if schedule.pop("prefill_order", "layer_major") not in ("layer_major", "chunk_major"):
        raise ValueError("Invalid prefill order in saved settings")
    if schedule.pop("context_load_mode", "auto") not in ("auto", "async"):
        raise ValueError("Shared contexts require batched initialization")
    try:
        kinds = validate_layer_types(
            data.get("layer_types", LEGACY_LAYER_TYPES), QWEN35.layers
        )
        if checkpoint_config is not None:
            actual = checkpoint_layer_types(checkpoint_config)
            if "layer_types" in data and kinds != actual:
                raise ValueError(
                    "Model configuration layer_types differ from the checkpoint"
                )
            kinds = actual
        return ModelConfig(
            layer_types=kinds,
            target=TargetConfig.resolve(**data.get("target", {})),
            quantization=QuantizationConfig(**data.get("quantization", {})),
            cache=CacheConfig(**data.get("cache", {})),
            context=ContextConfig(**context),
            generation=GenerationConfig(**data.get("generation", {})),
            schedule=ScheduleConfig(**schedule),
        ).validate()
    except TypeError as error:
        raise ValueError(f"Invalid model configuration: {error}") from error


def add_model_config_argument(parser):
    parser.add_argument("--model-config", type=Path, default=DEFAULT_MODEL_CONFIG)


def shared_model_signature(root):
    signature = {}
    for group in compiled_groups(root):
        directory = root / group.name
        metadata = json.loads((directory / "GRAPHS.json").read_text())
        check_group_weights(directory, metadata)
        signature[group.name] = dict(
            contexts=metadata["contexts"],
            io={
                name: hashlib.sha256((directory / name).read_bytes()).hexdigest()
                for name in sorted(group.io_files)
            },
        )
        ports = {
            name: graph["ports"]
            for name, graph in (metadata.get("graphs") or {}).items()
            if isinstance(graph, dict) and "ports" in graph
        }
        bindings = {}
        if ports:
            bindings["ports"] = ports
        if "operators" in metadata:
            bindings["operators"] = metadata["operators"]
        if bindings:
            signature[group.name]["bindings_sha256"] = hashlib.sha256(
                json.dumps(bindings, sort_keys=True, separators=(",", ":")).encode()
            ).hexdigest()
    signature["head"] = json.loads((root / "head/WEIGHTS.json").read_text())[
        "source_sha256"
    ]
    return signature


from executorch.examples.qualcomm.oss_scripts.moe.model.base import (
    ModelAdapter,
)


from executorch.examples.qualcomm.oss_scripts.moe.model.descriptor import (
    QWEN35_DESCRIPTOR,
)


class Qwen35Adapter(ModelAdapter):
    descriptor = QWEN35_DESCRIPTOR

    def create_quant_recipe(self, role, layer=None):
        """Create a fresh QNN recipe for an attention layer or the output head."""
        from executorch.examples.qualcomm.oss_scripts.llama.static_llm_quant_recipe import (
            Qwen3_5QuantRecipe,
        )

        return Qwen3_5QuantRecipe().recipe

    def add_export_arguments(self, parser):
        parser.add_argument(
            "--variant",
            help="Named export variant in the selected SoC's configuration",
        )
        parser.add_argument(
            "--source",
            choices=("safetensors", "calibrated"),
            help="Prepare from safetensors or reuse calibrated inputs",
        )
        parser.add_argument(
            "--calibration-dir",
            type=Path,
            help="Prepared weights directory (default: OUTPUT/quantized)",
        )
        parser.add_argument("--build-dir", type=Path, help="Native MoE build directory")
        parser.add_argument(
            "-b",
            "--build_folder",
            dest="executorch_android_build",
            type=Path,
            help="Prebuilt ExecuTorch Android runtime directory",
        )
        parser.add_argument("--qnn-sdk-root", "--qnn_sdk_root", type=Path)
        parser.add_argument(
            "--qnn-binding",
            type=Path,
            help="Override the installed PyQnnManagerAdaptor extension",
        )
        parser.add_argument(
            "--corpus",
            type=Path,
            help="Text calibration JSONL, one text field per record",
        )
        vision_data = parser.add_mutually_exclusive_group()
        vision_data.add_argument(
            "--image_path",
            dest="images",
            type=Path,
            nargs="+",
            help="Vision calibration images",
        )
        vision_data.add_argument(
            "--calib-image-dataset",
            "--calib_image_dataset",
            choices=("coco128", "coco8"),
            help="Vision calibration dataset (default: coco128); downloaded and cached automatically",
        )
        parser.add_argument("--max_seq_len", "--max-seq-len", type=int)
        parser.add_argument("--prefill_ar_len", "--prefill-ar-len", type=int)
        parser.add_argument("--cache-experts", "--cache_experts", type=int)
        parser.add_argument(
            "--calibration-device",
            "--calibration_device",
            choices=("auto", "cpu", "cuda"),
            help="Host calibration device (default: auto; CPU runs serially)",
        )
        parser.add_argument(
            "--quantization-layer-batch",
            type=int,
            choices=(1, 2, 3, 4),
            help="Concurrent GPU quantization layers (default: 4; CPU uses 1)",
        )
        parser.add_argument(
            "--calibration-dtype",
            choices=("bfloat16", "float32"),
            help="Original-model calibration precision (default: bfloat16)",
        )
        parser.add_argument("--components", nargs="+", choices=("text", "vision"))

    def create_export_workflow(self, profile, **options):
        from executorch.examples.qualcomm.oss_scripts.moe.wrappers.config import (
            load_export_config,
        )
        from executorch.examples.qualcomm.oss_scripts.moe.wrappers.model_wrapper import (
            ModelWrapper,
        )

        return ModelWrapper(
            load_export_config(
                profile, model_family=self.descriptor.model_family, **options
            ),
            descriptor=self.descriptor,
        )

    def create_inference_backend(self, options, argv):
        from executorch.examples.qualcomm.oss_scripts.moe.inference.config import (
            parse_args,
        )
        from executorch.examples.qualcomm.oss_scripts.moe.inference.model import (
            ModelInference,
        )

        return ModelInference(parse_args(argv, options=options))
