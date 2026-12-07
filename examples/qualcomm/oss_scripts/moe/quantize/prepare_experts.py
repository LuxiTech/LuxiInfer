# This file is part of LuxiInfer.
# Copyright (c) 2026 深圳陆兮科技有限公司 (LuxiTech Co., Ltd.)
# SPDX-License-Identifier: LicenseRef-LuxiTech-NC
#
# See LICENSES/LicenseRef-LuxiTech-NC.txt for the full terms.
# Commercial use requires a separate written license: https://www.luxitech.cn/

import argparse
from dataclasses import replace
import gc
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import time

import numpy as np
import torch
import torch.nn.functional as F

from executorch.backends.qualcomm.quantizer.metrics import (
    error_metrics,
    log_quantization,
)
from executorch.examples.qualcomm.oss_scripts.moe.checkpoint import write_json
from executorch.examples.qualcomm.oss_scripts.moe.model.checkpoint import (
    CheckpointWeights,
    checkpoint_mapping_identity,
)
from executorch.examples.qualcomm.oss_scripts.moe.model.qwen35 import (
    add_model_config_argument,
    load_model_config,
)
from executorch.examples.qualcomm.oss_scripts.moe.quantize.checkpoint import (
    run_front_graph,
)
from executorch.examples.qualcomm.oss_scripts.moe.quantize.execution import (
    resolve_device,
)
from executorch.examples.qualcomm.oss_scripts.moe.quantize.expert_bank import (
    INDEX_BYTES,
    open_expert_bank,
)
from executorch.examples.qualcomm.oss_scripts.moe.quantize.gptq import (
    a8,
    dequantize,
    joint_scales,
    middle,
    quantize,
)
from executorch.examples.qualcomm.oss_scripts.moe.quantize.reference import (
    reference_inputs,
    reference_output,
)


def front_outputs(args, layer, dtype):
    if args.front_output:
        front = torch.load(args.front_output, weights_only=True, mmap=True)
        return front["norm"].float().to(args.device), front["residual"].float().to(
            args.device
        )

    hidden = reference_inputs(args.output, layer, dtype).to(args.device)
    norm, residual = torch.empty_like(hidden), torch.empty_like(hidden)
    for sequence, start, _, out in run_front_graph(args.source_dir, layer, hidden):
        norm[sequence, start : start + 128] = out[0][0]
        residual[sequence, start : start + 128] = out[1][0]
    return norm, residual


def route_experts(args, layer, norm, calibration_norm):
    if args.router_qdq:
        from executorch.examples.qualcomm.oss_scripts.llama.quantize.qwen35 import (
            move_graph,
        )

        router = move_graph(
            torch.export.load(
                args.router_qdq / f"layer{layer}/router-ar128-qdq.pt2"
            ).module(),
            args.device,
        )
        ids, score, shared = router(norm)
        calibration_ids = router(calibration_norm)[0].reshape(-1, 8).long()
        return (
            calibration_ids,
            ids.reshape(-1, 8).long(),
            score.reshape(-1, 8),
            shared.reshape(-1, 2048),
        )

    with np.load(args.source_dir / f"layer{layer}/moe-constants.npz") as constants:
        weights = {
            k: torch.from_numpy(constants[k]).to(args.device).half()
            for k in constants.files
        }
    x = norm.reshape(-1, 2048).half()
    calibration_ids = (
        F.linear(calibration_norm.reshape(-1, 2048), weights["gate_weight"].float())
        .topk(8, -1)
        .indices
    )
    score, ids = F.linear(x, weights["gate_weight"]).float().softmax(-1).topk(8, -1)
    score = score / score.sum(-1, keepdim=True)
    shared = F.linear(
        F.silu(F.linear(x, weights["shared_expert_gate_proj_weight"]))
        * F.linear(x, weights["shared_expert_up_proj_weight"]),
        weights["shared_expert_down_proj_weight"],
    )
    shared = (
        shared * F.linear(x, weights["shared_expert_gate_weight"]).sigmoid()
    ).float()
    return calibration_ids, ids, score, shared


def samples(x, ids, expert, maximum, support):
    selected = x[(ids == expert).any(-1)]
    count = len(selected)
    if count > maximum:
        selected = selected[
            torch.linspace(0, count - 1, maximum, device=x.device).round().long()
        ]
    global_rows = x[
        torch.linspace(0, len(x) - 1, support, device=x.device).round().long()
    ]
    if not count:
        return (
            global_rows,
            torch.full((support,), 1 / support, device=x.device),
            count,
        )
    weights = torch.cat(
        (
            torch.full((len(selected),), 0.65 / len(selected), device=x.device),
            torch.full((support,), 0.35 / support, device=x.device),
        )
    )
    return torch.cat((selected, global_rows)), weights, count


def quantize_expert_batch(wgu, wd, train_rows, val_rows, levels, recipe, label):
    width = max(len(v[0]) for v in train_rows)
    val_width = max(len(v[0]) for v in val_rows)
    cal = torch.stack([F.pad(v[0], (0, 0, 0, width - len(v[0]))) for v in train_rows])
    row_weights = torch.stack([F.pad(v[1], (0, width - len(v[1]))) for v in train_rows])
    validation = torch.stack(
        [F.pad(v[0], (0, 0, 0, val_width - len(v[0]))) for v in val_rows]
    )
    g, u = cal.bmm(wgu.transpose(1, 2)).chunk(2, -1)
    target = (F.silu(g) * u).bmm(wd.transpose(1, 2))
    vg, vu = validation.bmm(wgu.transpose(1, 2)).chunk(2, -1)
    val_target = (F.silu(vg) * vu).bmm(wd.transpose(1, 2))
    actual_x = a8(cal, 1024)
    weighted_x = actual_x * row_weights.sqrt()[:, :, None]
    best = torch.full((len(train_rows),), float("inf"), device=wgu.device)
    chosen = [
        torch.empty_like(wgu, dtype=torch.int8),
        torch.empty_like(wgu[:, :, :2]),
        torch.empty_like(wd, dtype=torch.int8),
        torch.empty_like(wd[:, :, :1]),
    ]
    method = torch.zeros(len(train_rows), dtype=torch.int64, device=wgu.device)
    methods = [True] if recipe.expert_gptq_only else [False, True]
    for gu_gptq in methods:
        qgu, sgu = quantize(
            wgu,
            weighted_x,
            1024,
            levels,
            gu_gptq,
            damping=recipe.expert_gptq_damping,
        )
        gu = dequantize(qgu, sgu, 1024)
        mid = middle(actual_x, gu)
        for down_gptq in methods:
            qd, sd = quantize(
                wd,
                mid * row_weights.sqrt()[:, :, None],
                512,
                levels,
                down_gptq,
                damping=recipe.expert_gptq_damping,
            )
            down = dequantize(qd, sd, 512)
            prediction = middle(a8(validation, 1024), gu).bmm(down.transpose(1, 2))
            error = (prediction - val_target).square().mean((1, 2))
            improve = error < best
            chosen = [
                torch.where(improve[:, None, None], value, previous)
                for value, previous in zip((qgu, sgu, qd, sd), chosen)
            ]
            method = torch.where(improve, int(gu_gptq) * 2 + int(down_gptq), method)
            best = torch.minimum(best, error)
    qgu, sgu, qd, sd = chosen
    optimization = {}
    sgu, sd = joint_scales(
        qgu,
        sgu,
        qd,
        sd,
        cal,
        target,
        validation=(validation, val_target),
        weights=row_weights,
        steps=recipe.reconstruction_steps,
        min_steps=recipe.reconstruction_min_steps,
        patience=recipe.reconstruction_patience,
        min_delta=recipe.reconstruction_min_delta,
        target_nmse=recipe.reconstruction_target_nmse,
        validation_weights=torch.stack(
            [
                F.pad(
                    torch.ones(len(v[0]), device=wgu.device),
                    (0, val_width - len(v[0])),
                )
                for v in val_rows
            ]
        ),
        report=optimization,
        label=label,
    )
    return (qgu, sgu), (qd, sd), method, optimization["experts"]


def layer_errors(reference, actual):
    normalized_gold = (
        reference / reference.square().mean(-1, keepdim=True).add(1e-6).sqrt()
    )
    normalized_actual = actual / actual.square().mean(-1, keepdim=True).add(1e-6).sqrt()
    hidden_error = error_metrics(
        reference.double().square().sum(),
        (reference.double() - actual.double()).square().sum(),
        reference.numel(),
    )
    normalized_error = error_metrics(
        normalized_gold.double().square().sum(),
        (normalized_gold.double() - normalized_actual.double()).square().sum(),
        normalized_gold.numel(),
    )
    return hidden_error, normalized_error


def prepare_layer(args, layer, weights, levels, recipe, expert_settings):
    checkpoint = args.output / f"layer-output/layer{layer}.pt"
    directory = args.output / f"banks/layer{layer}"
    bank = directory / "experts.n2"
    index = args.output / f"indices/layer{layer}/bank-index.bin"
    report_path = directory / "BANK.json"
    if checkpoint.is_file() and report_path.is_file():
        previous = json.loads(report_path.read_text())
        if previous.get("quantization_config") != expert_settings:
            raise ValueError(
                f"Layer {layer}: existing bank has different or unrecorded quantization settings; use a new output directory"
            )
        if (
            bank.is_file()
            and bank.stat().st_size == previous.get("bytes")
            and index.is_file()
            and index.stat().st_size == INDEX_BYTES
        ):
            print("REUSED", layer, flush=True)
            return
    started = time.monotonic()
    original = reference_output(args.output, layer, recipe.calibration_dtype)
    norm, residual = front_outputs(args, layer, recipe.calibration_dtype)
    print(
        "FRONT_READY",
        layer,
        round(time.monotonic() - started, 2),
        flush=True,
    )
    calibration_norm = original["norm"].float().to(args.device)
    calibration_ids, ids, score, shared = route_experts(
        args, layer, norm, calibration_norm
    )
    fit_sequences = [0, 1, 2, 4, 5, 6, 7]
    x = norm.reshape(-1, 2048)
    fit_x = calibration_norm[fit_sequences].reshape(-1, 2048)
    fit_ids = calibration_ids.reshape(10, 1024, 8)[fit_sequences].reshape(-1, 8)
    val_x = calibration_norm[3]
    val_ids = calibration_ids.reshape(10, 1024, 8)[3]
    routed = torch.zeros_like(x)
    details = []
    with (
        weights.layer_slice(layer, "mlp.experts.gate_up_proj") as gate_up_weights,
        weights.layer_slice(layer, "mlp.experts.down_proj") as down_weights,
        open_expert_bank(bank, index, layer, levels) as write_expert,
    ):
        for start in range(0, 256, args.batch):
            experts = list(range(start, min(start + args.batch, 256)))
            wgu = torch.stack(
                [gate_up_weights[e : e + 1][0].to(args.device).float() for e in experts]
            )
            wd = torch.stack(
                [down_weights[e : e + 1][0].to(args.device).float() for e in experts]
            )
            train_rows = [samples(fit_x, fit_ids, e, 256, 128) for e in experts]
            val_rows = [samples(val_x, val_ids, e, 64, 64) for e in experts]
            gate_up, down, method, reconstruction = quantize_expert_batch(
                wgu,
                wd,
                train_rows,
                val_rows,
                levels,
                recipe,
                f"layer{layer}/experts{start}-{experts[-1]}",
            )
            qgu, sgu = gate_up
            qd, sd = down
            gu, down_weight = dequantize(qgu, sgu, 1024), dequantize(qd, sd, 512)
            for b, expert in enumerate(experts):
                write_expert(expert, qgu[b], sgu[b], qd[b], sd[b])
                token, rank = torch.where(ids == expert)
                predicted = middle(a8(x[token][None], 1024), gu[b : b + 1]).bmm(
                    down_weight[b : b + 1].transpose(1, 2)
                )[0]
                routed.index_add_(0, token, predicted * score[token, rank, None])
                details.append(
                    dict(
                        expert=expert,
                        fit_routed_tokens=train_rows[b][2],
                        selection_routed_tokens=val_rows[b][2],
                        selected_method=int(method[b]),
                        reconstruction=reconstruction[b],
                    )
                )
            if start % 64 == 0:
                print(
                    "PROGRESS",
                    layer,
                    start,
                    round(time.monotonic() - started, 2),
                    flush=True,
                )
    hidden = residual + (routed + shared).reshape_as(residual)
    reference = original["test"]["output"].float().to(args.device)
    hidden_error, normalized_error = layer_errors(reference, hidden[8:9])
    sqnr, normalized_sqnr = hidden_error["sqnr_db"], normalized_error["sqnr_db"]
    report = dict(
        quantization_config=expert_settings,
        layer=layer,
        codebook=[-7, -2, 2, 7],
        bits=2,
        gu_group=1024,
        down_group=512,
        sequential=False,
        calibration_source="original_model",
        calibration_dtype=recipe.calibration_dtype,
        heldout_error_scope="single_layer_on_original_model_inputs",
        calibration_tokens=8192,
        fitting_tokens=7168,
        selection_tokens=1024,
        heldout_used_for_fitting=False,
        full_expert_scale_reconstruction=True,
        heldout_hidden_sqnr_db=sqnr,
        heldout_normalized_hidden_sqnr_db=normalized_sqnr,
        heldout_hidden_error=hidden_error,
        heldout_normalized_hidden_error=normalized_error,
        bytes=bank.stat().st_size,
        details=details,
        seconds=time.monotonic() - started,
        calibration_device=args.device,
        cuda_peak_mib=(
            torch.cuda.max_memory_allocated() / 2**20 if args.device == "cuda" else None
        ),
        expert_batch_size=args.batch,
    )
    checkpoint.parent.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=checkpoint.parent) as temp:
        saved = Path(temp) / checkpoint.name
        torch.save(dict(hidden=hidden.cpu()), saved)
        saved.replace(checkpoint)
    write_json(report_path, report)
    log_quantization(
        f"layer{layer}/hidden",
        error_scope="single_layer_on_original_model_inputs",
        output_error=hidden_error,
        normalized_output_error=normalized_error,
    )
    print(
        "LAYER_READY",
        layer,
        "SQNR",
        sqnr,
        "NORMALIZED",
        normalized_sqnr,
        "SECONDS",
        report["seconds"],
        flush=True,
    )


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Reconstruct W2 experts using original-model activation calibration"
    )
    add_model_config_argument(parser)
    parser.add_argument("--model-family", default="qwen35")
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument(
        "--source-dir",
        type=Path,
        required=True,
        help="Per-layer AR128 front-qdq.pt2/constants and cos/sin tables",
    )
    parser.add_argument(
        "--inputs",
        type=Path,
        required=True,
        help="Eight calibration and two heldout 1024-token embedding sequences",
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--last-layer", type=int, default=39)
    parser.add_argument("--first-layer", type=int, default=0)
    parser.add_argument("--front-output", type=Path)
    parser.add_argument("--router-qdq", type=Path)
    parser.add_argument("--batch", type=int, choices=[1, 2, 4, 8, 16, 32], default=8)
    parser.add_argument("--joint-steps", type=int)
    parser.add_argument("--gptq-damping", type=float)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    args = parser.parse_args(argv)
    args.device = resolve_device(args.device)
    defaults = load_model_config(args.model_config).quantization
    recipe = replace(
        defaults,
        reconstruction_steps=(
            defaults.reconstruction_steps
            if args.joint_steps is None
            else args.joint_steps
        ),
        expert_gptq_damping=(
            defaults.expert_gptq_damping
            if args.gptq_damping is None
            else args.gptq_damping
        ),
    )
    if (
        recipe.reconstruction_steps < 0
        or not np.isfinite(recipe.expert_gptq_damping)
        or recipe.expert_gptq_damping <= 0
    ):
        parser.error(
            "Expected nonnegative reconstruction steps and positive GPTQ damping"
        )
    expert_settings = dict(
        calibration_source="original_model",
        calibration_dtype=recipe.calibration_dtype,
        calibration_norm="original_model",
        bits=2,
        activation_bits=8,
        gu_group=1024,
        down_group=512,
        damping=recipe.expert_gptq_damping,
        joint_steps=recipe.reconstruction_steps,
        reconstruction_min_steps=recipe.reconstruction_min_steps,
        reconstruction_patience=recipe.reconstruction_patience,
        reconstruction_min_delta=recipe.reconstruction_min_delta,
        reconstruction_target_nmse=recipe.reconstruction_target_nmse,
        gptq_only=recipe.expert_gptq_only,
        router_shared="w8a16_gptq" if args.router_qdq else "fp16",
    )
    if not 0 <= args.first_layer <= args.last_layer < 40:
        parser.error("--last-layer must be between 0 and 39")
    if args.front_output and args.first_layer != args.last_layer:
        parser.error("--front-output requires a single layer")
    weights = CheckpointWeights(args.model, args.model_family)
    mapping_identity = checkpoint_mapping_identity(args.model_family)
    if mapping_identity is not None:
        expert_settings["checkpoint_mapping"] = mapping_identity
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    torch.set_grad_enabled(False)
    if args.device == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    levels = torch.tensor([-7.0, -2.0, 2.0, 7.0], device=args.device)
    data = torch.load(args.inputs, weights_only=True, mmap=True)
    if tuple(data["calibration"].shape) != (8, 1024, 2048) or tuple(
        data["heldout"].shape
    ) != (2, 1024, 2048):
        raise ValueError(
            "Expected eight calibration and two heldout FP32 embedding sequences"
        )
    for layer in range(args.first_layer, args.last_layer + 1):
        prepare_layer(args, layer, weights, levels, recipe, expert_settings)
        gc.collect()
        if args.device == "cuda":
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
