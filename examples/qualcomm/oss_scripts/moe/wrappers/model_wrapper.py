# This file is part of LuxiInfer.
# Copyright (c) 2026 深圳陆兮科技有限公司 (LuxiTech Co., Ltd.)
# SPDX-License-Identifier: LicenseRef-LuxiTech-NC
#
# See LICENSES/LicenseRef-LuxiTech-NC.txt for the full terms.
# Commercial use requires a separate written license: https://www.luxitech.cn/

"""Qwen3.5 graph plans and artifact contracts for the shared export workflow."""

import hashlib
import json
import os
from pathlib import Path
import shutil

from executorch.examples.qualcomm.oss_scripts.moe.wrappers.base_component import (
    ExportWorkflow,
)
from executorch.examples.qualcomm.oss_scripts.moe.wrappers.config import (
    REPO,
    ROOT,
    ExportConfig,
    prepared_calibration_identity,
)
from executorch.examples.qualcomm.oss_scripts.moe.quantize.recipe import (
    quant_recipe_identity,
)
from executorch.examples.qualcomm.oss_scripts.moe.checkpoint import (
    artifact_stamps,
    input_stamp as file_stamp,
    write_json,
)
from executorch.examples.qualcomm.oss_scripts.moe.inference.text_cold_profile import (
    text_cold_assets,
)
from executorch.examples.qualcomm.oss_scripts.moe.model.layout import (
    checkpoint_layer_types,
    QWEN35,
)
from executorch.examples.qualcomm.oss_scripts.moe.model.checkpoint import (
    CheckpointWeights,
    checkpoint_mapping_identity,
)
from executorch.examples.qualcomm.oss_scripts.moe.model.descriptor import (
    DESCRIPTOR_FILE,
    QWEN35_DESCRIPTOR,
)
from executorch.examples.qualcomm.oss_scripts.moe.wrappers.stages import (
    build_stage,
    host_plan_stages,
    separation_stages,
    text_stages,
    vision_data_stage,
    vision_stage,
)
from executorch.examples.qualcomm.oss_scripts.moe.inference.sdk_runtime import (
    runtime_files,
)
from executorch.examples.qualcomm.oss_scripts.moe.model.qwen35 import (
    load_model_snapshot,
)


class ModelWrapper(ExportWorkflow):

    def __init__(
        self, config: ExportConfig, architecture=QWEN35, *, descriptor=QWEN35_DESCRIPTOR
    ):
        self.descriptor = descriptor
        self.architecture = architecture
        self.groups = architecture.layer_groups
        super().__init__(config, ROOT)

    def plan(self):
        c = self.config
        common = ("--model-config", str(c.output / "MODEL_CONFIG.json"))
        binding = ("--qnn-binding", str(c.qnn_binding)) if c.qnn_binding else ()
        stages = []
        data = vision_data_stage(c)
        if data:
            stages.append(data)
        if "text" in c.components:
            if c.build:
                stages.append(build_stage(c))
            stages.extend(
                text_stages(
                    c, self.groups, common, binding, self.descriptor.model_family
                )
            )
        if "vision" in c.components:
            stages.append(
                vision_stage(c, common, binding, self.descriptor.model_family)
            )
        if "text" in c.components and c.format == "pte":
            stages.extend(separation_stages(c, self.groups, common))
            stages.extend(host_plan_stages(c, common))
        return stages

    def checkpoint_shards(self):
        raw_text = (
            self.config.source == "safetensors" and "text" in self.config.components
        )
        raw_vision = (
            "vision" in self.config.components and self.config.vision_source is None
        )
        if not raw_text and not raw_vision:
            return []
        weights = CheckpointWeights(self.config.model, self.descriptor.model_family)
        names = (
            set(weights.mapping.values())
            if raw_text
            else weights.by_shard("model.visual.")
        )
        return [self.config.model / name for name in sorted(names)]

    def check(self):
        c = self.config
        required = [c.model / "config.json"]
        if "text" in c.components or c.vision_source is None:
            if c.qnn_sdk_root is None:
                raise ValueError("Set qnn_sdk_root or QNN_SDK_ROOT")
            required.extend(
                c.qnn_sdk_root / name
                for name in (
                    "include/QNN/QnnInterface.h",
                    "lib/x86_64-linux-clang/libQnnSystem.so",
                    "lib/x86_64-linux-clang/libQnnHtp.so",
                )
            )
            if c.qnn_binding is None:
                raise ValueError(
                    "Build the ExecuTorch Qualcomm host binding for this Python interpreter "
                    "or pass its PyQnnManagerAdaptor extension with --qnn-binding"
                )
            required.append(c.qnn_binding)
        if c.deploy_runtime:
            required.extend(runtime_files(c.qnn_sdk_root, self.settings.target))
        if c.build and "text" in c.components:
            for name, directory in (
                ("hexagon_sdk_root", c.hexagon_sdk_root),
                ("hexagon_tools_root", c.hexagon_tools_root),
                ("android_ndk_root", c.android_ndk_root),
            ):
                if directory is None or not directory.is_dir():
                    raise ValueError(f"Set a valid {name} for the runtime build")
            if os.environ.get("MOE_BUILD_NATIVE") != "0":
                required.append(c.hexagon_tools_root / "bin/hexagon-clang++")
            if c.executorch_android_build:
                required.extend(
                    c.executorch_android_build / name
                    for name in ("libexecutorch.a", "lib/libtokenizers.a")
                )
        elif "text" in c.components:
            required.append(c.op_package_host)
            if c.format == "pte":
                required += [
                    c.build_dir / "capture_weights",
                    c.build_dir / "libet_qnnop.so",
                ]
        if "vision" in c.components and c.vision_source is None:
            required.extend(c.images)
            required.append(c.model / "model.safetensors.index.json")
        if "text" in c.components:
            if c.source == "safetensors":
                if c.corpus is None:
                    raise ValueError("Supply --corpus for safetensors text calibration")
                required += [c.corpus, c.model / "model.safetensors.index.json"]
            else:
                required += [
                    c.calibration_dir / name
                    for name in (
                        "DATA.json",
                        "QUANTIZATION_COMPLETE.json",
                        "MODEL_CONFIG.json",
                        "cold-experts.i32",
                        "head/head-qdq.pt2",
                        "head/GPTQ.json",
                        (
                            "embedding.int4"
                            if self.settings.quantization.embedding == "int4_g32"
                            else "embedding.bf16"
                        ),
                    )
                ]
                for layer in range(self.architecture.layers):
                    required += [
                        c.calibration_dir / f"layers/layer{layer}" / name
                        for name in (
                            "front-qdq.pt2",
                            "decode-qdq.pt2",
                            "moe-constants.npz",
                        )
                    ]
                    required += [
                        c.calibration_dir / f"banks/layer{layer}/BANK.json",
                        c.calibration_dir / f"banks/layer{layer}/experts.n2",
                        c.calibration_dir / f"indices/layer{layer}/bank-index.bin",
                    ]
                    if self.settings.quantization.router_shared == "w8a16_gptq":
                        required += [
                            c.calibration_dir / f"router/layer{layer}" / name
                            for name in (
                                "router-ar128-qdq.pt2",
                                "router-ar1-qdq.pt2",
                                "REPORT.json",
                            )
                        ]
        missing = [str(p) for p in required if not p.is_file()]
        if missing:
            raise FileNotFoundError("Missing export inputs:\n" + "\n".join(missing))
        if "vision" in c.components and c.vision_source:
            from executorch.examples.qualcomm.oss_scripts.moe.inference.reuse_vision import (
                validate_vision_source,
            )

            validate_vision_source(
                c.vision_source,
                c.model,
                self.settings,
                c.image_height,
                c.image_width,
                model_family=self.descriptor.model_family,
            )
        missing = [str(p) for p in self.checkpoint_shards() if not p.is_file()]
        if missing:
            raise FileNotFoundError("Missing checkpoint shards:\n" + "\n".join(missing))
        if "text" in c.components:
            checkpoint = json.loads((c.model / "config.json").read_text())
            if checkpoint_layer_types(checkpoint) != self.settings.layer_types:
                raise ValueError("Export layer_types differ from the checkpoint")
            text_config = checkpoint.get("text_config", checkpoint)
            arch = self.architecture
            expected = {
                "num_hidden_layers": arch.layers,
                "hidden_size": arch.hidden_size,
                "num_experts": arch.experts,
                "num_experts_per_tok": arch.top_k,
            }
            if any(text_config.get(key) != value for key, value in expected.items()):
                raise ValueError(f"Incompatible MoE checkpoint, expected {expected}")
        if "text" in c.components and c.source == "calibrated":
            from executorch.examples.qualcomm.oss_scripts.moe.quantize.provenance import (
                validate_checkpoint_source,
            )

            validate_checkpoint_source(
                c.model, json.loads((c.calibration_dir / "DATA.json").read_text())
            )
            prepared = load_model_snapshot(c.calibration_dir / "MODEL_CONFIG.json")
            if prepared.layer_types != self.settings.layer_types:
                raise ValueError("Calibrated layer_types differ from the checkpoint")
            if prepared_calibration_identity(c.calibration_dir) != (
                quant_recipe_identity(self.descriptor.model_family),
                checkpoint_mapping_identity(self.descriptor.model_family),
            ):
                raise ValueError(
                    "Calibrated quantization recipe or checkpoint mapping differs from the model adapter"
                )
            prepared = prepared.to_dict()
            requested = self.settings.to_dict()
            if prepared["quantization"] != requested["quantization"] or any(
                prepared["cache"][key] != value
                for key, value in requested["cache"].items()
                if key.endswith("dtype")
            ):
                raise ValueError(
                    "Calibrated weight/cache recipes differ from model_config; prepare matching weights"
                )

    def environment(self):
        c = self.config
        env = dict(os.environ)
        for name, value in (
            ("QNN_SDK_ROOT", c.qnn_sdk_root),
            ("HEXAGON_SDK_ROOT", c.hexagon_sdk_root),
            ("HEXAGON_TOOLS_ROOT", c.hexagon_tools_root),
            ("ANDROID_NDK_ROOT", c.android_ndk_root),
            ("EXECUTORCH_ANDROID_BUILD", c.executorch_android_build),
            ("MOE_BUILD_DIR", c.build_dir),
            ("MOE_SOC_MODEL", c.soc_model),
            ("MOE_DSP_ARCH", c.dsp_arch.removeprefix("v")),
        ):
            if value is not None:
                env[name] = str(value)
        env["PYTHONPATH"] = os.pathsep.join(
            filter(None, (str(ROOT), str(REPO.parent), env.get("PYTHONPATH")))
        )
        libraries = []
        if c.android_ndk_root:
            libraries.append(
                c.android_ndk_root
                / "toolchains/llvm/prebuilt/linux-x86_64/lib/x86_64-unknown-linux-gnu"
            )
        if c.qnn_sdk_root:
            libraries.append(c.qnn_sdk_root / "lib/x86_64-linux-clang")
        env["LD_LIBRARY_PATH"] = os.pathsep.join(
            filter(None, [*map(str, libraries), env.get("LD_LIBRARY_PATH", "")])
        )
        return env

    def identity(self):
        from dataclasses import asdict
        from executorch.examples.qualcomm.oss_scripts.moe import create_model
        from executorch.backends.qualcomm.serialization.qc_schema import (
            QnnExecuTorchOpPackagePlatform,
        )

        c = self.config
        inputs = [
            c.model / "config.json",
            c.model / "model.safetensors.index.json",
            c.model / "tokenizer.json",
            c.model / "generation_config.json",
            *c.images,
        ]
        inputs += self.checkpoint_shards()
        extra_ops = []
        if "text" in c.components:
            adapter = create_model(self.descriptor.model_family)
            for package in adapter.extra_op_packages(self.settings.target):
                for info in package.op_package_infos:
                    extra_ops.append(asdict(info))
                    if info.platform == QnnExecuTorchOpPackagePlatform.X86_64:
                        inputs.append(Path(info.op_package_path))
        if "vision" in c.components and c.vision_source:
            inputs += [
                c.vision_source / name
                for name in ("VISION.json", "vision.bin", "vision.pte")
            ]
        if c.source == "safetensors":
            if c.corpus:
                inputs.append(c.corpus)
        elif "text" in c.components:
            inputs += [
                p
                for p in c.calibration_dir.rglob("*")
                if p.is_file()
                and p.suffix in (".pt2", ".npz")
                and p.relative_to(c.calibration_dir).parts[0]
                in ("layers", "router", "head")
            ]
            if c.deploy_runtime:
                inputs.extend(runtime_files(c.qnn_sdk_root, self.settings.target))
            inputs += [
                c.calibration_dir / name
                for name in (
                    "MODEL_CONFIG.json",
                    "DATA.json",
                    "QUANTIZATION_COMPLETE.json",
                )
            ]
            inputs += [
                c.calibration_dir / name
                for name in ("embedding.int4", "embedding.bf16", "cold-experts.i32")
            ]
            for layer in range(self.architecture.layers):
                inputs += [
                    c.calibration_dir / f"banks/layer{layer}" / name
                    for name in ("BANK.json", "experts.n2")
                ]
                inputs.append(
                    c.calibration_dir / f"indices/layer{layer}/bank-index.bin"
                )
        if c.qnn_binding:
            inputs.append(c.qnn_binding)
        if c.qnn_sdk_root:
            inputs.append(c.qnn_sdk_root / "include/QNN/QnnInterface.h")
            inputs += [
                c.qnn_sdk_root / "lib/x86_64-linux-clang" / name
                for name in ("libQnnHtp.so", "libQnnSystem.so")
            ]
        if not c.build and "text" in c.components:
            inputs += [
                c.op_package_host,
                c.build_dir / "capture_weights",
                c.build_dir / "libet_qnnop.so",
            ]
        source_roots = (
            ROOT,
            REPO / "examples/qualcomm/custom_op",
            REPO / "examples/qualcomm/oss_scripts/llama/model",
        )
        sources = sorted(
            p
            for root in source_roots
            for p in root.rglob("*")
            if (
                p.suffix
                in (
                    ".py",
                    ".cpp",
                    ".h",
                    ".idl",
                    ".sh",
                    ".mk",
                    ".xml",
                    ".exports",
                    ".cmake",
                )
                or p.name in ("Makefile", "CMakeLists.txt")
            )
            and "tests" not in p.parts
        )
        sources.append(REPO / "backends/qualcomm/quantizer/metrics.py")
        sources.extend(
            REPO / "examples/qualcomm/oss_scripts/llama/quantize" / name
            for name in ("gdn_layout.py", "generation.py")
        )
        code_hash = hashlib.sha256(
            b"".join(
                str(p.relative_to(REPO)).encode() + p.read_bytes() for p in sources
            )
        ).hexdigest()
        return dict(
            configuration=c.to_dict(),
            extra_op_packages=extra_ops,
            operator_bindings=os.environ.get("MOE_OPERATOR_BINDINGS"),
            checkpoint_mapping=checkpoint_mapping_identity(
                self.descriptor.model_family
            ),
            quant_recipe=(
                quant_recipe_identity(self.descriptor.model_family)
                if "text" in c.components
                else None
            ),
            code_sha256=code_hash,
            inputs={str(p): file_stamp(p) for p in inputs if p.is_file()},
        )

    def finish(self):
        write_json(self.config.output / DESCRIPTOR_FILE, self.descriptor.to_dict())
        c = self.config
        out = c.output
        if "text" in c.components:
            for name in (
                "banks",
                "indices",
                "cold-experts.i32",
                "embedding.int4",
                "embedding.bf16",
                "embedding.json",
            ):
                source = c.calibration_dir / name
                target = out / name
                if not source.exists():
                    continue
                if target.is_symlink() and target.resolve() == source.resolve():
                    continue
                if target.exists() or target.is_symlink():
                    raise ValueError(
                        f"Refusing to replace an unrelated artifact: {target}"
                    )
                target.symlink_to(source, target_is_directory=source.is_dir())
            (out / "assets").mkdir(exist_ok=True)
            for name in ("cache-encoding.bin", "cos.f32", "sin.f32"):
                shutil.copy2(out / "qnn-shared" / name, out / "assets" / name)
        if "prefill" in c.phases and "text" in c.components and c.format == "pte":
            write_json(
                out / "plans/PLANS.json",
                dict(
                    version=3,
                    ar_len=128,
                    capacity=self.settings.context.max_seq_len,
                    workspace_tokens=self.settings.prefill_workspace_tokens,
                    prefill_order="layer_major",
                    prefill_pte="prefill.pte",
                    model_configuration=self.settings.to_dict(),
                ),
            )
        inference_config = None
        if (
            "text" in c.components
            and c.format == "pte"
            and set(c.phases) == {"prefill", "decode"}
        ):
            inference_config = out / "device.json"
            profile = dict(
                model_family=self.descriptor.model_family,
                model_config=str(out / "MODEL_CONFIG.json"),
                soc_model=c.soc_model,
                device=c.device,
                model=str(c.model),
                artifacts=str(out),
                build_dir=str(c.build_dir),
                shared_model=str(out / "shared-model"),
                embedding_table=(
                    str(out / "embedding.int4")
                    if self.settings.quantization.embedding == "int4_g32"
                    else None
                ),
                vision_artifacts=str(out / "vision"),
                local_decode_pte=str(out / "plans/decode.pte"),
                prefill_pte=c.remote_root + "/model/prefill/prefill.pte",
                decode_pte=c.remote_root + "/model/decode/decode.pte",
                runtime_device_dir=c.runtime_device_dir,
                remote_weights=c.remote_root + "/weights",
                remote_root=c.remote_root + "/runtime",
            )
            write_json(inference_config, profile)
        return dict(
            status="complete",
            format=c.format,
            components=list(c.components),
            phases=list(c.phases),
            model_configuration=self.settings.to_dict(),
            source=str(c.calibration_dir),
            weight_mode="external_shared" if c.format == "pte" else "shared_context",
            shared_contexts=(
                str(out / ("shared-model" if c.format == "pte" else "qnn-shared"))
                if "text" in c.components
                else None
            ),
            inference_config=str(inference_config) if inference_config else None,
            external_weight_links="banks, indices and embedding reference calibration_dir; retain that directory",
        )

    def protected_paths(self):
        c = self.config
        return [
            p
            for p in (
                REPO,
                c.model,
                c.model_config,
                *c.profile_paths,
                c.calibration_dir,
                *c.images,
                c.corpus,
                c.qnn_binding,
                c.qnn_sdk_root,
                c.hexagon_sdk_root,
                c.hexagon_tools_root,
                c.android_ndk_root,
                c.executorch_android_build,
                c.vision_source,
            )
            if p
        ]

    def preserved_paths(self):
        out = self.config.output
        return tuple(
            {
                out / path.relative_to(out).parts[0]
                for path in (self.config.calibration_dir, self.config.build_dir)
                if path != out and path.is_relative_to(out)
            }
        )

    def package_path(self):
        return self.config.output / "model.pte" if self.config.format == "pte" else None

    def package_identity(self):
        c = self.config
        text_assets = (
            text_cold_assets(c.output, c.soc_model) if "text" in c.components else ()
        )
        return {
            "text_cold_assets": artifact_stamps(text_assets),
            "model_descriptor": self.descriptor.to_dict(),
        }

    def package(self):
        from executorch.examples.qualcomm.oss_scripts.moe.model.resources import (
            pack_qwen_export,
        )

        return pack_qwen_export(self.config, self.groups, descriptor=self.descriptor)


ExportPipeline = ModelWrapper
