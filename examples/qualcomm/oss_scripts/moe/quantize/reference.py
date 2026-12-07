# This file is part of LuxiInfer.
# Copyright (c) 2026 深圳陆兮科技有限公司 (LuxiTech Co., Ltd.)
# SPDX-License-Identifier: LicenseRef-LuxiTech-NC
#
# See LICENSES/LicenseRef-LuxiTech-NC.txt for the full terms.
# Commercial use requires a separate written license: https://www.luxitech.cn/

"""Original-model activation windows for independent layer quantization."""

import gc
import json
from pathlib import Path
import time

import torch

from executorch.backends.qualcomm.quantizer.metrics import log_quantization
from executorch.examples.qualcomm.oss_scripts.moe.model.checkpoint import (
    CheckpointWeights,
)
from executorch.examples.qualcomm.oss_scripts.moe.quantize.execution import (
    reference_backend,
)


def reference_output(root, layer, dtype):
    record = torch.load(
        Path(root) / "reference" / f"layer{layer}.pt", weights_only=True, mmap=True
    )
    if (
        record.get("layer") != layer
        or record.get("calibration_dtype") != dtype
        or record.get("calibration_source") != "original_model"
        or record["all_output"].dtype
        != {"bfloat16": torch.bfloat16, "float32": torch.float32}[dtype]
    ):
        raise ValueError(f"Layer {layer}: incompatible original-model activation cache")
    return record


def reference_inputs(root, layer, dtype):
    if layer:
        return reference_output(root, layer - 1, dtype)["all_output"].float()
    data = torch.load(Path(root) / "INPUTS-fp32.pt", weights_only=True, mmap=True)
    return torch.cat((data["reference_calibration"], data["reference_heldout"])).float()


@torch.no_grad()
def prepare_reference(args, settings):
    from transformers.models.qwen3_5_moe.configuration_qwen3_5_moe import (
        Qwen3_5MoeTextConfig,
    )
    from transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import (
        Qwen3_5MoeDecoderLayer,
        Qwen3_5MoeTextRotaryEmbedding,
    )

    dtype_name = settings.quantization.calibration_dtype
    dtype = {"bfloat16": torch.bfloat16, "float32": torch.float32}[dtype_name]
    if (
        args.device == "cuda"
        and dtype == torch.bfloat16
        and not torch.cuda.is_bf16_supported()
    ):
        raise RuntimeError("This GPU requires calibration_dtype=float32")
    raw = json.loads((args.model / "config.json").read_text())
    config = Qwen3_5MoeTextConfig(
        **{**raw.get("text_config", raw), "layer_types": list(settings.layer_types)}
    )
    config._attn_implementation = "eager"
    config._experts_implementation = "eager"
    weights = CheckpointWeights(args.model, args.model_family)
    hidden = reference_inputs(args.output, args.first_layer, dtype_name).to(
        device=args.device, dtype=dtype
    )
    positions = torch.arange(hidden.shape[1], device=args.device)[None]
    rotary = Qwen3_5MoeTextRotaryEmbedding(config, device=args.device)
    position_embeddings = rotary(hidden[:1], positions)
    mask = torch.triu(
        torch.full(
            (hidden.shape[1], hidden.shape[1]),
            torch.finfo(dtype).min,
            device=args.device,
            dtype=dtype,
        ),
        diagonal=1,
    )[None, None]
    directory = args.output / "reference"
    directory.mkdir(exist_ok=True)
    for layer in range(args.first_layer, args.last_layer + 1):
        started = time.monotonic()
        if args.device == "cuda":
            torch.cuda.reset_peak_memory_stats()
        with reference_backend(args.device), torch.device("meta"):
            model = Qwen3_5MoeDecoderLayer(config, layer)
        state = {
            name: weights.layer_tensor(layer, name).to(dtype=dtype)
            for name in model.state_dict()
        }
        model.load_state_dict(state, assign=True)
        del state
        model = model.eval().to(args.device)
        norms, outputs = [], []

        def capture_norm(module, inputs):
            norms.append(inputs[0].detach().cpu())

        handle = model.mlp.register_forward_pre_hook(capture_norm)
        try:
            for sequence in range(len(hidden)):
                result = model(
                    hidden[sequence : sequence + 1],
                    position_embeddings=position_embeddings,
                    attention_mask=(
                        mask if config.layer_types[layer] == "full_attention" else None
                    ),
                    position_ids=positions,
                )
                outputs.append(result)
        finally:
            handle.remove()
        hidden = torch.cat(outputs).to(dtype)
        del result
        if not torch.isfinite(hidden).all():
            raise FloatingPointError(
                f"Layer {layer}: nonfinite original-model activations"
            )
        output = hidden.cpu()
        path = directory / f"layer{layer}.pt"
        temporary = path.with_suffix(".pt.tmp")
        torch.save(
            dict(
                layer=layer,
                calibration_source="original_model",
                calibration_dtype=dtype_name,
                all_output=output,
                norm=torch.cat(norms),
                test=dict(output=output[8:9]),
            ),
            temporary,
        )
        temporary.replace(path)
        log_quantization(
            f"reference/layer{layer}",
            event="calibration_activations_ready",
            calibration_dtype=dtype_name,
            samples=len(hidden),
            tokens=hidden.shape[1],
            seconds=time.monotonic() - started,
            calibration_device=args.device,
            cuda_peak_mib=(
                torch.cuda.max_memory_allocated() / 2**20
                if args.device == "cuda"
                else None
            ),
        )
        norms.clear()
        del model, outputs, output
        gc.collect()
        if args.device == "cuda":
            torch.cuda.empty_cache()
