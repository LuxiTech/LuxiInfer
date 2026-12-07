# Copyright (c) Qualcomm Innovation Center, Inc.
# All rights reserved
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

# TODO: reenable pyre after fixing the issues
# pyre-ignore-all-errors

import argparse
import json
import logging
import math
import os
import shutil
import sys
from contextlib import nullcontext
from multiprocessing.connection import Client
from pathlib import Path
from typing import Dict

import torch
from executorch.backends.qualcomm.export_utils import (
    get_backend_type,
    setup_common_args_and_variables,
)
from executorch.backends.qualcomm.utils.check_qnn_version import describe_sdk_build_id

from executorch.backends.qualcomm.utils.utils import (
    generate_gpu_compiler_spec,
    generate_htp_compiler_spec,
    generate_qnn_executorch_compiler_spec,
    get_soc_to_chipset_map,
)
from executorch.examples.qualcomm.custom_op.attention_support.package import (
    use_dense_online_attention,
)
from executorch.examples.qualcomm.oss_scripts.llama import (
    LLMModelConfig,
    quant_recipe_for_export,
    SUPPORTED_LLM_MODELS,
)
from executorch.examples.qualcomm.oss_scripts.llama.dataset import (
    DataConfig,
    DatasetBuilder,
    MessageSample,
)
from executorch.examples.qualcomm.oss_scripts.llama.decoder_constants import (
    ATTENTION_SINK_EVICTOR,
    AUDIO_ENCODER,
    DECODE_QDQ_FILENAME,
    DECODER_GRAPH_NAMES,
    EVAL_MODE,
    PROMPT_EVAL,
    SQNR_EVAL,
    TASKS_EVAL,
    TEXT_DECODER,
    TEXT_ENCODER,
    TOK_EMBEDDING,
    TOK_EMBEDDING_GRAPH_NAMES,
    VISION_ENCODER,
)


def _ensure_transformers_vlm_eval_compat():
    import transformers

    if not hasattr(transformers, "AutoModelForVision2Seq") and hasattr(
        transformers, "AutoModelForImageTextToText"
    ):
        transformers.AutoModelForVision2Seq = transformers.AutoModelForImageTextToText


_ensure_transformers_vlm_eval_compat()

from executorch.examples.qualcomm.oss_scripts.llama.evaluator.device_evaluator import (
    DefaultEval,
    SqnrEval,
    TaskEval,
)
from executorch.examples.qualcomm.oss_scripts.llama.export_memory import (
    compact_fx_provenance,
)

from executorch.examples.qualcomm.oss_scripts.llama.gdn import (
    DEFAULT_OP_PACKAGE_DIR,
    GATED_DECODE_SOCS,
    is_qwen35_model,
    QWEN35_PREFILL_AR_LEN,
    qwen35_prefill_capacity,
    Qwen35OpSelection,
    setup_gdn_op_package,
)
from executorch.examples.qualcomm.oss_scripts.llama.export_lineage import (
    matching_export_qdq,
    write_export_lineage,
)
from executorch.examples.qualcomm.oss_scripts.llama.export_output import (
    read_export,
    run_lock,
    staged_export,
)
from executorch.examples.qualcomm.oss_scripts.llama.tokenizer import TokenizerWrapper
from executorch.examples.qualcomm.oss_scripts.llama.utils import retrieve_info_from_pte
from executorch.examples.qualcomm.oss_scripts.llama.wrappers import (
    HybridAttentionSinkEvictor,
    is_attention_sink_config_equal,
    MultiModalManager,
    next_power_of_two,
)
from torchao.quantization.utils import compute_error


sys.setrecursionlimit(4096)
FORMAT = "[%(levelname)s %(asctime)s %(filename)s:%(lineno)s] %(message)s"
logging.basicConfig(level=logging.INFO, format=FORMAT)
logging.getLogger().setLevel(logging.INFO)
# Avoid the error message "Could not initialize NNPACK! Reason: Unsupported hardware."
torch.backends.nnpack.set_flags(False)


def compile_attention_sink_evictor(
    args,
    decoder_model_config: LLMModelConfig,
    text_decoder_pte_path: str,
    attention_sink_evictor_pte_path: str,
):
    # For inference, we will check the attention sink configurations to determine if recompilation is needed.
    # For compilation, the attention sink evictor will always be recompiled.
    if (
        args.pre_gen_pte
        and os.path.exists(attention_sink_evictor_pte_path)
        and is_attention_sink_config_equal(attention_sink_evictor_pte_path, args)
    ):
        logging.info("Attention sink evictor is already compiled, skipping...")
        return
    attention_sink_evictor = HybridAttentionSinkEvictor(
        control_args=args, config=decoder_model_config
    )
    attention_sink_evictor.quantize(text_decoder_pte_path)
    attention_sink_evictor.compile(attention_sink_evictor_pte_path)


def compile(
    args,
    decoder_model_config: LLMModelConfig,
    pte_filenames: Dict[str, str],
    tokenizer_wrapper,
    is_multimodal,
) -> None:
    os.makedirs(args.artifact, exist_ok=True)
    op_package_options = None

    online_dense = use_dense_online_attention(args)
    if (
        online_dense
        and args.decoder_model == "qwen3-1_7b"
        and not args.qat
        and args.weight_quant_method is None
    ):
        args.weight_quant_method = "rtn"
    multi_modal_mgr = MultiModalManager(control_args=args, config=decoder_model_config)
    if is_qwen35_model(args.decoder_model) or online_dense:
        ops = (
            Qwen35OpSelection(attention_valid=True)
            if online_dense
            else multi_modal_mgr.text_decoder.ops
        )
        op_package_options, _ = setup_gdn_op_package(
            args.soc_model, args.gdn_op_package_dir, ops
        )
        logging.info(
            f"Using AttentionValid online softmax for {args.decoder_model} full attention"
            if online_dense
            else f"Qwen3.5 operator selection for {args.soc_model}: {ops}"
        )

    skip_quantize = {}

    # Prepare ptq option and compile spec
    compile_specs = {
        AUDIO_ENCODER: None,
        TEXT_ENCODER: None,
        VISION_ENCODER: None,
        TOK_EMBEDDING: None,
        TEXT_DECODER: None,
    }
    use_weight_sharing = decoder_model_config.use_weight_sharing
    for modality in compile_specs:
        if (
            is_multimodal
            and modality in {AUDIO_ENCODER, TEXT_ENCODER, VISION_ENCODER}
            and hasattr(decoder_model_config, modality)
        ):
            to_skip = (
                modality == VISION_ENCODER
                and decoder_model_config.vision_encoder is not None
                and decoder_model_config.vision_encoder.use_fp16
            )
            if args.backend == "htp":
                backend_options = generate_htp_compiler_spec(
                    use_fp16=to_skip,
                )
            elif args.backend == "gpu":
                backend_options = generate_gpu_compiler_spec()
            else:
                raise ValueError(f"Unsupported backend {args.backend}")
            encoder_compile_specs = generate_qnn_executorch_compiler_spec(
                soc_model=get_soc_to_chipset_map()[args.soc_model],
                backend_options=backend_options,
                online_prepare=args.online_prepare,
                dump_intermediate_outputs=args.dump_intermediate_outputs,
                # x86 emulator does not support shared buffer
                shared_buffer=not args.enable_x86_64,
            )
            skip_quantize[modality] = to_skip
            compile_specs[modality] = encoder_compile_specs
        elif is_multimodal and modality == TOK_EMBEDDING:
            if args.backend == "htp":
                backend_options = generate_htp_compiler_spec(
                    use_fp16=False,
                    use_weight_sharing=use_weight_sharing,
                )
            elif args.backend == "gpu":
                backend_options = generate_gpu_compiler_spec()
            else:
                raise ValueError(f"Unsupported backend {args.backend}")
            compile_specs[modality] = [
                generate_qnn_executorch_compiler_spec(
                    soc_model=get_soc_to_chipset_map()[args.soc_model],
                    backend_options=backend_options,
                    online_prepare=args.online_prepare,
                    dump_intermediate_outputs=args.dump_intermediate_outputs,
                    # x86 emulator does not support shared buffer
                    shared_buffer=not args.enable_x86_64,
                )
            ] * len(TOK_EMBEDDING_GRAPH_NAMES)
        elif modality == TEXT_DECODER:
            # compile spec for text decoder
            if args.backend == "htp":
                backend_options = generate_htp_compiler_spec(
                    use_fp16=args.use_fp16,
                    use_multi_contexts=decoder_model_config.num_sharding > 1,
                    use_weight_sharing=use_weight_sharing,
                )
            elif args.backend == "gpu":
                backend_options = generate_gpu_compiler_spec()
            else:
                raise ValueError(f"Unsupported backend {args.backend}")
            skip_quantize[modality] = args.use_fp16
            compile_specs[modality] = [
                generate_qnn_executorch_compiler_spec(
                    soc_model=get_soc_to_chipset_map()[args.soc_model],
                    backend_options=backend_options,
                    online_prepare=args.online_prepare,
                    dump_intermediate_outputs=args.dump_intermediate_outputs,
                    # x86 emulator does not support shared buffer
                    shared_buffer=not args.enable_x86_64,
                    use_mha2sha=not args.disable_mha2sha
                    and not is_qwen35_model(args.decoder_model),
                    op_package_options=op_package_options,
                )
            ] * len(DECODER_GRAPH_NAMES)

    # perform ptq
    multi_modal_mgr.quantize(
        tokenizer_wrapper=tokenizer_wrapper,
        skip_quantize=skip_quantize,
        backend=get_backend_type(args.backend),
        soc_model=args.soc_model,
    )

    # perform compilation
    multi_modal_mgr.compile(
        compile_specs=compile_specs,
        pte_filenames=pte_filenames,
        skip_quantize=skip_quantize,
    )


def _export_bundle(args, config, pte_filenames, pte_paths, is_multimodal):
    destination = Path(args.artifact).resolve()
    stale_names = {
        f"{prefix}{mode}_llama_qnn.pte"
        for prefix in ("", "stories260k_")
        for mode in EVAL_MODE
    }
    stale_names.update(
        f"{pte_filenames[modality]}.pte"
        for modality in (AUDIO_ENCODER, TEXT_ENCODER, VISION_ENCODER, TOK_EMBEDDING)
    )
    stale_names.update(
        (
            f"{ATTENTION_SINK_EVICTOR}.pte",
            DECODE_QDQ_FILENAME,
            "kv_qdq.pt2",
            "qwen35_export.json",
            "tokenizer.json",
            "tokenizer_config.json",
            "special_tokens_map.json",
            "added_tokens.json",
            "chat_template.jinja",
            "chat_templates",
        )
    )
    with staged_export(destination, stale_names) as working:
        gate_tables = destination / "decode_gate_tables"
        may_use_gate_tables = (
            is_qwen35_model(args.decoder_model) and args.soc_model in GATED_DECODE_SOCS
        )
        if gate_tables.is_dir() and (
            may_use_gate_tables or (gate_tables / "index.json").is_file()
        ):
            stale_names.add(gate_tables.name)
            if (gate_tables / "cache").is_dir():
                shutil.copytree(
                    gate_tables / "cache", working / gate_tables.name / "cache"
                )

        staged_args = argparse.Namespace(**{**vars(args), "artifact": str(working)})
        tokenizer_wrapper = TokenizerWrapper(staged_args, config)
        staged_paths = {
            component: str(working / Path(path).name)
            for component, path in pte_paths.items()
        }
        with (
            compact_fx_provenance()
            if is_qwen35_model(args.decoder_model) or use_dense_online_attention(args)
            else nullcontext()
        ):
            compile(
                staged_args,
                config,
                pte_filenames,
                tokenizer_wrapper,
                is_multimodal,
            )
        if args.use_attention_sink:
            compile_attention_sink_evictor(
                staged_args,
                config,
                staged_paths[TEXT_DECODER],
                staged_paths[ATTENTION_SINK_EVICTOR],
            )
        _validate_pte_paths(staged_paths)
        qdq_path = working / DECODE_QDQ_FILENAME
        runtime_tokenizer_path = Path(
            tokenizer_wrapper.runtime_tokenizer_path
        ).resolve()
        write_export_lineage(
            staged_args,
            pte_path=staged_paths[TEXT_DECODER],
            pt2_path=qdq_path if qdq_path.is_file() else None,
            runtime_tokenizer_path=runtime_tokenizer_path,
            qnn_sdk_build_id=describe_sdk_build_id(),
            repo=Path(__file__).resolve().parents[4],
            published_directory=destination,
        )
        if runtime_tokenizer_path.is_relative_to(working):
            runtime_tokenizer_path = destination / runtime_tokenizer_path.relative_to(
                working
            )

    logging.info("Export lineage saved to %s", destination / "export_lineage.json")
    tokenizer_wrapper.control_args = args
    tokenizer_wrapper.artifact = args.artifact
    tokenizer_wrapper.runtime_tokenizer_path = str(runtime_tokenizer_path)
    return tokenizer_wrapper


def inference(
    args,
    decoder_model_config: LLMModelConfig,
    runtime_tokenizer_path,
    tokenizer_wrapper: TokenizerWrapper,
    text_decoder_pte_path: str,
    encoder_pte_paths: Dict[str, str],
    tok_embedding_pte_path: str,
    attention_sink_evictor_pte_path: str,
    is_multimodal,
):
    assert args.model_mode in EVAL_MODE, f"Unknown model_mode: {args.model_mode}."

    pte_paths = {TEXT_DECODER: text_decoder_pte_path}
    _validate_pte_paths(pte_paths)
    eval_results = {
        "pte_size": os.path.getsize(text_decoder_pte_path),
    }

    if args.use_attention_sink:
        pte_paths.update({ATTENTION_SINK_EVICTOR: attention_sink_evictor_pte_path})
        _validate_pte_paths({ATTENTION_SINK_EVICTOR: attention_sink_evictor_pte_path})
        eval_results.update(
            {
                "attention_sink_evictor_pte_size": os.path.getsize(
                    attention_sink_evictor_pte_path
                ),
            }
        )

    if is_multimodal:
        required_multimodal_pte_paths = {TOK_EMBEDDING: tok_embedding_pte_path}
        required_multimodal_pte_paths.update(encoder_pte_paths)
        _validate_pte_paths(required_multimodal_pte_paths)
        eval_results.update(
            {
                "tok_embedding_pte_size": os.path.getsize(tok_embedding_pte_path),
            }
        )
        pte_paths.update(
            {
                TOK_EMBEDDING: tok_embedding_pte_path,
            }
        )
        for modality, encoder_pte_path in encoder_pte_paths.items():
            eval_results.update(
                {f"{modality}_pte_size": os.path.getsize(encoder_pte_path)}
            )
            pte_paths.update(
                {modality: encoder_pte_path},
            )

    if PROMPT_EVAL in args.eval_methods:
        prompt_evaluator = DefaultEval(
            args=args,
            decoder_model_config=decoder_model_config,
            pte_paths=pte_paths,
            runtime_tokenizer_path=runtime_tokenizer_path,
            is_multimodal=is_multimodal,
        )
        output_prompt = prompt_evaluator.run(
            prompt=args.prompt, audio_paths=args.audio_path, image_paths=args.image_path
        )
        eval_results.update(
            {
                "inference_speed": prompt_evaluator.inference_speed,
                "turn_stats": prompt_evaluator.turn_stats,
                "result": output_prompt,
            }
        )
        for idx, stats in enumerate(prompt_evaluator.turn_stats):
            logging.info("Turn %d stats: %s", idx, json.dumps(stats))
        for idx, output in enumerate(output_prompt):
            logging.info(f"Device Inference Results[{idx}]:\n{output}")

    if SQNR_EVAL in args.eval_methods:
        assert not is_multimodal, "Modality Model does not support SQNR_EVAL."
        reference_args = args
        if args.pre_gen_pte:
            pte_info = retrieve_info_from_pte(text_decoder_pte_path)
            reference_args = argparse.Namespace(**vars(args))
            reference_args.max_seq_len = pte_info["pte_max_seq_len"]
            if reference_args.max_context_len is None:
                reference_args.max_context_len = pte_info["pte_max_context_len"]
        multi_modal_mgr = MultiModalManager(
            control_args=reference_args, config=decoder_model_config
        )
        reference = multi_modal_mgr.text_decoder.calibration_prefill
        source_model = reference.decoder
        tok_embedding = reference.tok_embedding
        example_inputs = source_model.get_example_inputs()
        data_config = DataConfig.from_args(
            reference_args,
            token_dtype=(
                tok_embedding.get_example_input()[0].dtype
                if tok_embedding is not None
                else example_inputs[0].dtype
            ),
        )
        data_config.max_context_len = example_inputs[0].shape[1]
        dataset_builder = DatasetBuilder(
            data_config,
            decoder_model_config,
            tokenizer_wrapper,
            attn_mask=example_inputs[1],
        )
        runtime_message = tokenizer_wrapper.prepare_messages(args.prompt)[0]
        message = MessageSample(
            files=runtime_message["files_path"],
            messages=tokenizer_wrapper.make_chat_template(
                runtime_message["text"], args.system_prompt
            ),
        )
        sqnr_evaluator = SqnrEval(
            source_model=source_model,
            get_example_inputs=source_model.get_example_inputs,
            args=args,
            pte_paths=pte_paths,
            tokenizer_wrapper=tokenizer_wrapper,
            decoder_model_config=decoder_model_config,
            runtime_tokenizer_path=runtime_tokenizer_path,
            is_multimodal=is_multimodal,
            dataset_builder=dataset_builder,
            tok_embedding=tok_embedding,
            audio_token_id=reference.meta.get("audio_token_id"),
            image_token_id=reference.meta.get("image_token_id"),
            token_dtype=data_config.token_dtype,
        )
        sqnr, golden_logits, _ = sqnr_evaluator.run(
            message, audio_paths=args.audio_path, image_paths=args.image_path
        )
        logging.info(f"SQNR Eval Score between FP32 nn.Module and QNN: {sqnr}")
        eval_results.update(
            {
                "sqnr": sqnr,
                "inference_speed": sqnr_evaluator.inference_speed,
            }
        )

        qdq_ep_path = matching_export_qdq(
            text_decoder_pte_path,
            Path(text_decoder_pte_path).with_name(DECODE_QDQ_FILENAME),
        )
        if qdq_ep_path is not None:
            qdq_ep = torch.export.load(qdq_ep_path)
            qdq_sqnr_evaluator = SqnrEval(
                source_model=qdq_ep.module(),
                get_example_inputs=source_model.get_example_inputs,
                args=args,
                pte_paths=pte_paths,
                tokenizer_wrapper=tokenizer_wrapper,
                decoder_model_config=decoder_model_config,
                runtime_tokenizer_path=runtime_tokenizer_path,
                is_multimodal=is_multimodal,
                dataset_builder=dataset_builder,
                tok_embedding=tok_embedding,
                audio_token_id=reference.meta.get("audio_token_id"),
                image_token_id=reference.meta.get("image_token_id"),
                token_dtype=data_config.token_dtype,
            )
            qdq_sqnr, cpu_qdq_logits, _ = qdq_sqnr_evaluator.run(
                message, audio_paths=args.audio_path, image_paths=args.image_path
            )
            eval_results["qdq_sqnr"] = qdq_sqnr
            logging.info(f"SQNR Eval Score between CPU QDQ and QNN: {qdq_sqnr}")
            logging.info(
                f"SQNR Eval Score between FP32 nn.Module and CPU QDQ: {compute_error(golden_logits, cpu_qdq_logits).item()}"
            )
        else:
            logging.info(
                "No matching %s for %s. Skipping CPU QDQ evaluation.",
                DECODE_QDQ_FILENAME,
                text_decoder_pte_path,
            )

    if TASKS_EVAL in args.eval_methods:
        assert not is_multimodal, "Multimodal does not support TASKS_EVAL."
        # Generate the eval wrapper
        ppl_evaluator = TaskEval(
            args=args,
            pte_paths=pte_paths,
            tokenizer=tokenizer_wrapper.tokenizer,
            runtime_tokenizer_path=runtime_tokenizer_path,
            is_multimodal=is_multimodal,
        )
        ppl_eval_result = ppl_evaluator.run()
        eval_results["inference_speed"] = ppl_evaluator.inference_speed

        for task, res in ppl_eval_result["results"].items():
            match task:
                case "wikitext":
                    wiki_ppl = ppl_eval_result["results"][task]["word_perplexity,none"]
                    eval_results["wiki_ppl"] = wiki_ppl
                case "hellaswag":
                    acc_norm = ppl_eval_result["results"][task]["acc_norm,none"]
                    eval_results["acc_norm"] = acc_norm
                case _:
                    if args.ip and args.port != -1:
                        raise RuntimeError(
                            "CI currently supports [wikitext, hellaswag] only."
                        )
            logging.info(f"{task}: {res}")

    if args.ip and args.port != -1:
        with Client((args.ip, args.port)) as conn:
            conn.send(json.dumps(eval_results))


def _normalize_decoder_model_name(name: str) -> str:
    canonical = name.lower().replace(".", "_")
    if canonical in SUPPORTED_LLM_MODELS:
        return canonical
    raise argparse.ArgumentTypeError(
        f"Unknown decoder_model: {name}. Available options are: "
        f"{', '.join(SUPPORTED_LLM_MODELS.keys())}"
    )


def _validate_pte_paths(pte_paths: Dict[str, str]) -> None:
    missing = [
        f"{component}: {path}"
        for component, path in pte_paths.items()
        if not os.path.exists(path)
    ]
    if missing:
        raise FileNotFoundError(
            "Missing required pre-generated PTE artifact(s):\n" + "\n".join(missing)
        )


def _repetition_penalty(value):
    penalty = float(value)
    if not math.isfinite(penalty) or penalty < 1.0:
        raise argparse.ArgumentTypeError("repetition_penalty must be finite and >= 1.0")
    return penalty


def _build_parser():
    parser = setup_common_args_and_variables()
    parser.add_argument(
        "-a",
        "--artifact",
        help="path for storing generated artifacts and output by this example. Default ./llama_qnn",
        default="./llama_qnn",
        type=str,
    )

    parser.add_argument(
        "--decoder_model",
        choices=list(SUPPORTED_LLM_MODELS.keys()),
        type=_normalize_decoder_model_name,
        help=f"The llm model to export. Current available options are: { SUPPORTED_LLM_MODELS.keys()}",
        required=True,
    )

    parser.add_argument(
        "--gdn_op_package_dir",
        default=str(DEFAULT_OP_PACKAGE_DIR),
        help="DeltaNet VTCM op package source directory for Qwen3.5.",
    )
    parser.add_argument(
        "--checkpoint",
        help="Pass llama checkpoint.",
        required=False,
        type=str,
    )

    parser.add_argument(
        "--source_safetensors",
        help="Local Hugging Face model directory for weights, tokenizer and encoders. When --checkpoint is given, it remains the decoder weight source.",
        required=False,
        type=str,
    )

    parser.add_argument(
        "--params",
        help="Pass llama params json file.",
        required=False,
        type=str,
    )

    parser.add_argument(
        "--tokenizer_bin",
        help="For Llama2. Pass Llama2 tokenizer binary.",
        required=False,
        type=str,
    )

    parser.add_argument(
        "--tokenizer_model",
        help="Tokenizer model file, Hugging Face tokenizer JSON, or local tokenizer directory.",
        type=str,
        default=None,
    )

    parser.add_argument(
        "--prompt",
        help=(
            "Raw text for inference. The device runner tokenizes each prompt. "
            "Pass multiple prompts to test a multi-turn conversation."
        ),
        required=True,
        type=str,
        nargs="+",
    )

    parser.add_argument(
        "--system_prompt",
        help="For Llama3/Granite. Tells the model what kind of assistant it should be. For example, You are a helpful AI assistant for travel tips and recommendations. Default is None",
        default="",
        type=str,
    )

    parser.add_argument(
        "--temperature",
        help="Sampling temperature for llama.",
        default=0.8,
        type=float,
    )

    parser.add_argument(
        "--repetition_penalty",
        type=_repetition_penalty,
        default=1.0,
        help="Runtime repetition penalty over the most recent 256 prompt/generated tokens, including thinking and earlier turns; 1.0 disables it. Does not affect calibration or compilation.",
    )

    parser.add_argument(
        "--ignore_eos",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Ignore EOS during prompt evaluation and generate to max_seq_len for fixed-length benchmarking. Does not affect compilation or calibration.",
    )
    parser.add_argument(
        "--repair_think_eos",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="QNN text KV/hybrid only: replace premature EOS inside think with </think>.",
    )
    parser.add_argument(
        "--enable_think_budget",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="QNN text KV/hybrid only: close think at its token budget and continue answering.",
    )
    parser.add_argument(
        "--think_budget",
        type=int,
        default=512,
        help="Positive runtime thinking-token budget; no re-export required.",
    )

    parser.add_argument(
        "-d",
        "--dtype-override",
        default="fp32",
        type=str,
        choices=["fp32", "fp16"],
        help="Override the dtype of the model (default is the checkpoint dtype). Options: fp32",
    )

    parser.add_argument(
        "--model_mode",
        help=f"Export and inference in {EVAL_MODE.keys()}",
        default="hybrid",
        choices=list(EVAL_MODE.keys()),
        type=str,
    )

    parser.add_argument(
        "--enable_true_swa",
        help="Enable true sliding-window attention export when the decoder family supports it.",
        action="store_true",
        default=False,
    )

    parser.add_argument(
        "--max_context_len",
        help="Maximum length of the model's memory/cache, including both prompt tokens and generated tokens.",
        default=None,
        type=int,
    )

    parser.add_argument(
        "--disable_mha2sha",
        help="Disable the MHA-to-SHA graph rewrite for decoder compilation.",
        action="store_true",
        default=False,
    )

    parser.add_argument(
        "--max_seq_len",
        help="Maximum sequence length the model can generate.",
        default=512,
        type=int,
    )

    parser.add_argument(
        "--prefill_ar_len",
        help=(
            "Number of prompt tokens per prefill step in hybrid and lookahead "
            "modes (default: %(default)s). Qwen3.5-family hybrid and KV exports "
            f"require {QWEN35_PREFILL_AR_LEN} for calibration. With --pre_gen_pte, "
            "the PTE determines the prefill length."
        ),
        default=128,
        type=int,
    )

    parser.add_argument(
        "-E",
        "--embedding-quantize",
        default=None,
        type=str,
        help="Fallback to cpu embedding operator and type of embedding quantization, '<bitwidth>,<groupsize>', e.g., '4,32'.",
    )

    parser.add_argument(
        "--ngram",
        help="Represents the size of the n-grams used in the lookahead process.",
        default=5,
        type=int,
    )

    parser.add_argument(
        "--window",
        help="Determines how many future tokens the algorithm attempts to predict in each step.",
        default=8,
        type=int,
    )

    parser.add_argument(
        "--gcap",
        help="Represents the maximum number of speculations or candidate n-grams that the algorithm considers in each step for verification. It balances the trade-off between computation efficiency and exploring more possibilities.",
        default=8,
        type=int,
    )

    parser.add_argument(
        "--use_attention_sink",
        default=None,
        type=str,
        help="Use the attention sink feature to have fluent multi-round conversations. Specify the settings as '<sink_size>,<batch_eviction_size>', for example, '4,32'."
        "This setting is for compilation. Once you compile with a chosen <sink_size> and <batch_eviction_size>, they cannot be changed at runtime. If you need to update them, you can recompile the attention sink module along with llama.py.",
    )

    parser.add_argument(
        "--audio_path",
        help="Path to the audio file used during runtime inference only (not compilation or calibration). For multimodal language models (MLLM). If not specified, the default audio from encoder/encoder_config.py will be used. The audio should be preprocessed and saved in raw binary format.",
        default=[],
        type=str,
        nargs="+",
    )

    parser.add_argument(
        "--image_path",
        help="Path to the image file used during runtime inference only (not compilation or calibration). For multimodal language models (MLLM). If not specified, the default image from encoder/encoder_config.py will be used. The image should be preprocessed and saved in raw binary format.",
        default=[],
        type=str,
        nargs="+",
    )

    parser.add_argument(
        "--eval_methods",
        choices=[PROMPT_EVAL, TASKS_EVAL, SQNR_EVAL],
        nargs="+",
        default=[PROMPT_EVAL],
        help="Choose eval methods(default: prompt_eval). Users can provide more than 1 eval methods. For example: --eval_methods tasks_eval sqnr_eval."
        "Following eval methods are supported:"
        "1) prompt_eval: Model will generate the output response based on the provided prompt through the flag --prompt."
        "2) tasks_eval: This will eval the tasks provided through the flag --eval_tasks."
        "3) sqnr_eval: This will eval the sqnr between between QNN's output logit V.S. Static Llama nn.Module's output logit. Eval is based on the provided prompt through the --prompt flag. Please note that sqnr will only eval the prompt's logit but not the new generated token's logit.",
    )

    parser.add_argument(
        "--eval_tasks",
        nargs="+",
        type=str,
        default=None,
        help="list of lm-evaluation-harness tasks to evaluate usage: --eval_tasks task1 task2",
    )

    parser.add_argument(
        "--eval_limit",
        type=int,
        default=1,
        help="number of samples to evalulate. If not set, evaluate all samples",
    )

    parser.add_argument(
        "--eval_num_fewshot",
        type=int,
        default=None,
        metavar="N",
        help="Number of examples to eval in few-shot context",
    )

    parser.add_argument(
        "--calib_tasks",
        nargs="+",
        type=str,
        default=None,
        help="list of lm-evaluation-harness tasks to calibrate usage: --calib_tasks task1 task2",
    )

    parser.add_argument(
        "--calib_limit",
        type=int,
        default=1,
        help="number of samples to calibrate. If not set, calibrate all samples",
    )

    parser.add_argument(
        "--calib_num_fewshot",
        type=int,
        default=None,
        metavar="N",
        help="Number of examples to calibrate in few-shot context",
    )

    parser.add_argument(
        "--calib_samples",
        nargs="+",
        type=str,
        default=None,
        help="One or more paths to calibration sample JSON files. Only JSON format is supported. "
        "Each file must be a flat list of sample objects: "
        '[{"files": ["path_or_url", ...], "messages": [{"role": "user"|"assistant", "content": "..." | [...]}]}]. '
        '"files" is optional and only required for multimodal models (VLM: image paths/URLs, ALM: audio paths/URLs). '
        '"messages" follows the HuggingFace chat template; "content" can be a plain string or a list of content blocks. '
        "Multiple files are merged.",
    )

    parser.add_argument(
        "--calib_hf_dataset",
        type=str,
        default=None,
        help="HuggingFace chat dataset to use as additional calibration data "
        "(e.g. 'HuggingFaceTB/smol-smoltalk').",
    )

    parser.add_argument(
        "--calib_hf_limit",
        type=int,
        default=1,
        help="Number of samples to load from --calib_hf_dataset.",
    )

    parser.add_argument(
        "--calib_text_datasets",
        nargs="+",
        default=None,
        help="Raw-text calibration sources: cci3-hq, wikitext-2, or local JSON/JSONL files with a 'text' field. Hub sources stream from the train split.",
    )

    parser.add_argument(
        "--calib_text_samples",
        nargs="+",
        type=int,
        default=[128],
        help="Number of calibration sequences per text source (default: 128 each). Supply one count for all sources or one per source. Preserved sources use one complete row per sequence.",
    )

    parser.add_argument(
        "--calib_text_preserve_sources",
        nargs="+",
        default=None,
        help="Local JSON/JSONL paths also listed in --calib_text_datasets whose rows must remain intact. No template, packing, truncation or automatic EOS insertion is applied. Oversized rows fail explicitly; other sources retain their existing packing behavior.",
    )

    parser.add_argument(
        "--batch_size",
        type=int,
        default=1,
        help="Batch size for text decoder quantization. Larger values increase throughput "
        "but require more host memory. Only affects the CALIBRATE graph; DECODE and "
        "PREFILL graphs always use batch size 1.",
    )

    parser.add_argument(
        "--qat",
        action="store_true",
        help="Enable Quantization-Aware Training (QAT). If not set, defaults to PTQ.",
    )

    parser.add_argument(
        "--train_config",
        type=str,
        default=os.path.join(os.path.dirname(__file__), "train", "config", "qad.yaml"),
        help="(QAT) Path to a YAML file overriding TrainingArgs defaults "
        "(train/config/config.py) — e.g. epochs, lr, alpha, temperature, "
        "grad_accum_steps, max_grad_norm, warmup_ratio. Defaults to "
        "train/config/qad.yaml.",
    )

    parser.add_argument(
        "--lr_config",
        type=str,
        default=os.path.join(
            os.path.dirname(__file__), "train", "config", "lr_config.yaml"
        ),
        help="(QAT) Path to a YAML file mapping glob patterns over "
        "model.named_parameters() names to per-param-group optimizer kwargs "
        "(lr, weight_decay, betas, eps, ...). Defaults to "
        "train/config/lr_config.yaml.",
    )

    parser.add_argument(
        "--train_tasks",
        nargs="+",
        type=str,
        default=None,
        help="(QAT) list of lm-evaluation-harness tasks for training data. "
        "Usage: --train_tasks task1 task2."
        "And you need to use --calib_tasks to specify calibration data separately. ",
    )

    parser.add_argument(
        "--train_limit",
        type=int,
        default=1,
        help="(QAT) number of samples for train task limits.",
    )

    parser.add_argument(
        "--train_hf_dataset",
        type=str,
        default=None,
        help="(QAT) HuggingFace instruct dataset for training "
        "(e.g. 'HuggingFaceTB/smol-smoltalk')."
        "And you may need to use --calib_tasks to specify calibration data separately. ",
    )

    parser.add_argument(
        "--train_hf_limit",
        type=int,
        default=1000,
        help="(QAT) Number of samples to load from --train_hf_dataset. "
        "And you may need to use --calib_hf_dataset to specify calibration data separately. ",
    )

    parser.add_argument(
        "--train_val_ratio",
        type=float,
        default=1.0,
        help="(QAT) Fraction of the non-calib samples used for training. "
        "The remaining becomes the validation set. "
        "e.g. 0.9 → 90%% train, 10%% val. 1.0 disables validation.",
    )

    parser.add_argument(
        "-F",
        "--use_fp16",
        help="If specified, will run in fp16 precision and discard ptq setting",
        action="store_true",
        default=False,
    )

    parser.add_argument("-v", "--verbose", action="store_true")

    parser.add_argument(
        "--calibration_device",
        choices=["cpu", "cuda"],
        default="cpu",
        help="Device for decoder PTQ calibration only. CUDA requires a visible NVIDIA GPU; QNN compilation remains on CPU.",
    )

    parser.add_argument(
        "--weight_quant_method",
        choices=["minmax", "gptq", "awq", "rtn"],
        default=None,
        help=(
            "PTQ weight method. Qwen3-1.7B with online attention defaults to RTN. "
            "Other models use their recipe. GPTQ, AWQ and RTN refine supported "
            "signed W4 projections on the QNN HTP grid."
        ),
    )

    parser.add_argument(
        "--skip_qdq_save",
        action="store_true",
        help="Skip the full-sequence QDQ evaluation artifact to reduce host export memory and disk use. Does not skip calibration or change the deployed PTE. Incompatible with sqnr_eval.",
    )

    parser.add_argument(
        "--calibration_num_threads",
        type=int,
        default=0,
        help="Thread count for PTQ calibration. 0 = auto-tune (default).",
    )

    parser.add_argument(
        "--freeze_all_params",
        action="store_true",
        help="(QAT CI only) Freeze all model weight parameters during QAT training so that "
        "only quantization scale/zero_point are updated via observer calibration — weights are not "
        "tuned. This is used as a controlled baseline to isolate the effect of weight updates: "
        "comparing --freeze_all_params vs normal QAT shows how much benefit comes from weight "
        "adaptation alone.",
    )

    parser.add_argument(
        "--quant_recipe_suggestion",
        action="store_true",
        help="Enable automatic quant recipe suggestion in PTQ",
    )

    return parser


def _apply_qnn_profile(args):
    with open(args.config_file) as stream:
        config = json.load(stream)
    if not isinstance(config, dict):
        raise ValueError("--config_file must contain a QNN configuration object.")
    if not args.compile_only and not args.enable_x86_64:
        # Android evaluation passes the JSON file directly to QnnConfig.
        if not config.get("soc_model"):
            raise ValueError(
                "Android deployment requires 'soc_model' in --config_file."
            )
        if (
            not args.pre_gen_pte
            and args.soc_model
            and args.soc_model != config["soc_model"]
        ):
            raise ValueError(
                f"Export --soc_model {args.soc_model} differs from the "
                f"Android deployment target {config['soc_model']} in --config_file."
            )
        args.soc_model = config["soc_model"]
        args.build_folder = config.get("build_folder")
        args.device = config.get("device")
        args.host = config.get("host")
        args.backend = config.get("backend", "htp")
    else:
        args.soc_model = args.soc_model or config.get("soc_model")
        args.build_folder = args.build_folder or config.get("build_folder")
        args.device = args.device or config.get("device")
        args.host = args.host or config.get("host")
        args.backend = config.get("backend", args.backend)


def export_llama(args) -> None:
    if args.config_file:
        _apply_qnn_profile(args)
    exporting = not args.pre_gen_pte
    qwen35 = is_qwen35_model(args.decoder_model)
    if args.weight_quant_method and (args.qat or args.use_fp16 or args.pre_gen_pte):
        raise ValueError("--weight_quant_method requires a new PTQ export")
    if args.weight_quant_method in ("gptq", "awq", "rtn") and args.backend != "htp":
        raise ValueError(
            "GPTQ, AWQ and RTN weight calibration require the QNN HTP backend"
        )
    if qwen35:
        if (
            args.backend != "htp"
            or args.enable_x86_64
            or (exporting and (args.qat or args.use_fp16))
        ):
            raise ValueError("GDN VTCM requires quantized HTP device execution.")
        if args.model_mode not in {"hybrid", "kv"} or (
            exporting and args.batch_size != 1
        ):
            raise ValueError("GDN VTCM supports hybrid/kv with batch_size=1.")
        if exporting:
            if args.max_seq_len < QWEN35_PREFILL_AR_LEN:
                raise ValueError(
                    f"Qwen3.5 export requires max_seq_len >= {QWEN35_PREFILL_AR_LEN}."
                )
            if args.prefill_ar_len != QWEN35_PREFILL_AR_LEN:
                raise ValueError(
                    f"{args.decoder_model} export requires --prefill_ar_len {QWEN35_PREFILL_AR_LEN}, "
                    f"received {args.prefill_ar_len}."
                )
        args.shared_buffer = True
    if use_dense_online_attention(args):
        args.shared_buffer = True
    if not set(args.calib_text_preserve_sources or []).issubset(
        args.calib_text_datasets or []
    ):
        raise ValueError("Preserved sources must also appear in --calib_text_datasets.")
    if args.skip_qdq_save and SQNR_EVAL in args.eval_methods:
        raise ValueError("--skip_qdq_save cannot be combined with sqnr_eval")
    if args.calib_text_datasets:
        if any(n <= 0 for n in args.calib_text_samples) or len(
            args.calib_text_samples
        ) not in (1, len(args.calib_text_datasets)):
            raise ValueError(
                "--calib_text_samples requires positive counts: one for all sources or one per dataset."
            )
    if args.calibration_num_threads < 0:
        raise ValueError("--calibration_num_threads must be >= 0")
    if args.calibration_device == "cuda" and not args.pre_gen_pte:
        if args.qat:
            raise ValueError("--calibration_device cuda supports PTQ, not QAT")
        if not torch.cuda.is_available():
            raise RuntimeError(
                "CUDA calibration requested but CUDA is unavailable. Check the PyTorch CUDA build and CUDA_VISIBLE_DEVICES, or use --calibration_device cpu."
            )
    if args.compile_only and args.pre_gen_pte:
        raise RuntimeError("Cannot set both compile_only and pre_gen_pte as true")
    if {TASKS_EVAL, SQNR_EVAL}.intersection(
        args.eval_methods
    ) and args.model_mode not in {"kv", "hybrid"}:
        raise RuntimeError(
            "Eval device perplexity is only supported for KV mode. Hybrid mode will only use KV mode when evaluating tasks/sqnr."
        )
    if TASKS_EVAL in args.eval_methods and args.eval_tasks is None:
        if args.calib_tasks is None:
            logging.warning(
                "--eval_tasks is set but --calib_tasks is not; quantization "
                "calibration will use --prompt instead of a task dataset. "
                "Pass --calib_tasks to match the previous --tasks behavior."
            )
        raise RuntimeError("Please provide --eval_tasks to eval perplexity")
    if exporting and args.decoder_model == "gemma4-e2b" and not args.embedding_quantize:
        raise RuntimeError(
            "gemma4-e2b requires --embedding-quantize: "
            "per-layer embedding is too large for HTP client buffer."
        )
    assert (
        args.decoder_model in SUPPORTED_LLM_MODELS
    ), f"Unknown decoder_model: {args.decoder_model}."
    decoder_model_config = SUPPORTED_LLM_MODELS[args.decoder_model]
    if args.weight_quant_method and decoder_model_config.quant_recipe is None:
        raise ValueError(f"{args.decoder_model} has no PTQ quantization recipe")
    logging.info(f"*** {args.decoder_model} ***\n%s", str(decoder_model_config))
    if exporting:
        recipe = quant_recipe_for_export(decoder_model_config, args)
        if recipe is not None and recipe is not decoder_model_config.quant_recipe:
            logging.info(
                "Selected %s for this export on %s", recipe.__name__, args.soc_model
            )

    if args.model_mode not in EVAL_MODE:
        raise RuntimeError(f"Unknown model_mode: {args.model_mode}.")
    if exporting:
        if args.max_context_len is None:
            args.max_context_len = args.max_seq_len + (
                QWEN35_PREFILL_AR_LEN if qwen35 else 0
            )
        if qwen35 and args.model_mode == "hybrid":
            qwen35_prefill_capacity(args.max_seq_len, args.max_context_len)
        if args.use_attention_sink is None:
            assert (
                args.max_context_len >= args.max_seq_len
            ), "Please ensure max_context_len is >= max_seq_len"
        if args.model_mode in {"hybrid", "lookahead"}:
            assert (
                args.max_context_len >= args.prefill_ar_len
            ), "Please ensure max_context_len is >= prefill_ar_len"
        if args.model_mode == "lookahead":
            assert args.max_context_len > next_power_of_two(
                (args.window + args.gcap) * (args.ngram - 1)
            ), "Please ensure max_context_len is > next_power_of_two((args.window + args.gcap) * (args.ngram - 1))"
        if args.model_mode == "hybrid" and args.online_prepare:
            raise RuntimeError(
                "Currently hybrid mode is not compatible with online_prepare."
            )

    pte_filename = f"{args.model_mode}_llama_qnn"
    if args.decoder_model == "stories260k":
        pte_filename = f"{args.decoder_model}_" + pte_filename
    pte_filenames = {
        TEXT_DECODER: pte_filename,
        AUDIO_ENCODER: f"{AUDIO_ENCODER}_qnn",
        TEXT_ENCODER: f"{TEXT_ENCODER}_qnn",
        VISION_ENCODER: f"{VISION_ENCODER}_qnn",
        TOK_EMBEDDING: f"{TOK_EMBEDDING}_qnn",
    }
    bundle_directory = Path(args.pre_gen_pte or args.artifact).resolve()
    pte_paths = {TEXT_DECODER: str(bundle_directory / f"{pte_filename}.pte")}
    encoder_pte_paths = {
        modality: str(bundle_directory / f"{pte_filenames[modality]}.pte")
        for modality in (AUDIO_ENCODER, VISION_ENCODER)
        if hasattr(decoder_model_config, modality)
    }
    is_multimodal = bool(encoder_pte_paths)
    if is_multimodal:
        if args.use_attention_sink is not None:
            raise ValueError(
                "Multimodal models currently do not support attention sink feature."
            )
        if args.eval_tasks is not None:
            raise ValueError("Multimodal models do not support --eval_tasks.")
        if args.qat:
            raise ValueError("QAT is not supported for multimodal models (VLM/ALM).")
        pte_paths[TOK_EMBEDDING] = str(
            bundle_directory / f"{pte_filenames[TOK_EMBEDDING]}.pte"
        )
        pte_paths.update(encoder_pte_paths)
    if args.use_attention_sink:
        pte_paths[ATTENTION_SINK_EVICTOR] = str(
            bundle_directory / f"{ATTENTION_SINK_EVICTOR}.pte"
        )

    if exporting:
        if is_multimodal:
            if args.calib_samples is None:
                raise ValueError(
                    "For MLLMs calibration data is required for compilation. "
                    "Provide --calib_samples with a vision/audio JSON file."
                )
        else:
            if args.qat and not (args.train_tasks or args.train_hf_dataset):
                raise ValueError(
                    "QAT requires training data: provide --train_tasks / "
                    "--train_hf_dataset together with --calib_* for the "
                    "calibration data."
                )
            if not any(
                (
                    args.calib_tasks,
                    args.calib_samples,
                    args.calib_hf_dataset,
                    args.calib_text_datasets,
                )
            ):
                raise ValueError(
                    "For LLMs calibration data is required for compilation. "
                    "Provide --calib_tasks, --calib_samples, --calib_hf_dataset or --calib_text_datasets."
                )

    if not args.soc_model and (exporting or not args.enable_x86_64):
        raise ValueError("Specify --soc_model for export or Android inference.")
    if args.build_folder:
        args.build_folder = os.path.realpath(args.build_folder)
    elif not args.compile_only:
        raise ValueError("Specify --build_folder for inference.")
    if not args.compile_only and not args.enable_x86_64 and not args.device:
        raise ValueError("Specify --device for Android inference.")

    if (
        exporting
        and decoder_model_config.convert_weights is not None
        and decoder_model_config.repo_id is None
        and not args.source_safetensors
    ):
        if is_multimodal:
            raise ValueError(
                f"Provide --source_safetensors for {args.decoder_model} "
                "to load the vision encoder and token embeddings."
            )
        if not args.checkpoint:
            raise ValueError(
                f"Provide --source_safetensors or --checkpoint for {args.decoder_model}."
            )

    with (
        run_lock(bundle_directory, inside_bundle=True)
        if exporting
        else read_export(bundle_directory, exclusive=bool(args.use_attention_sink))
    ):
        if exporting:
            tokenizer_wrapper = _export_bundle(
                args, decoder_model_config, pte_filenames, pte_paths, is_multimodal
            )
        else:
            _validate_pte_paths(
                {
                    component: path
                    for component, path in pte_paths.items()
                    if component != ATTENTION_SINK_EVICTOR
                }
            )
            if args.max_context_len is None and args.use_attention_sink:
                args.max_context_len = retrieve_info_from_pte(pte_paths[TEXT_DECODER])[
                    "pte_max_context_len"
                ]
            tokenizer_wrapper = TokenizerWrapper(
                args,
                decoder_model_config,
                runtime_only=set(args.eval_methods) == {PROMPT_EVAL},
            )
            if args.use_attention_sink:
                compile_attention_sink_evictor(
                    args,
                    decoder_model_config,
                    pte_paths[TEXT_DECODER],
                    pte_paths[ATTENTION_SINK_EVICTOR],
                )

        if args.compile_only:
            if args.ip and args.port != -1:
                validation_results = {
                    "pte_size": os.path.getsize(pte_paths[TEXT_DECODER])
                }
                if is_multimodal:
                    validation_results["tok_embedding_pte_size"] = os.path.getsize(
                        pte_paths[TOK_EMBEDDING]
                    )
                    validation_results.update(
                        (f"{modality}_pte_size", os.path.getsize(path))
                        for modality, path in encoder_pte_paths.items()
                    )
                with Client((args.ip, args.port)) as conn:
                    conn.send(json.dumps(validation_results))
            print(f"Finish compile_only and save to {args.artifact}")
            return

        inference(
            args,
            decoder_model_config,
            tokenizer_wrapper.runtime_tokenizer_path,
            tokenizer_wrapper,
            pte_paths[TEXT_DECODER],
            encoder_pte_paths,
            pte_paths.get(TOK_EMBEDDING),
            pte_paths.get(ATTENTION_SINK_EVICTOR),
            is_multimodal,
        )
        if args.pre_gen_pte:
            print(f"Finish the running pre_gen_pte from {args.pre_gen_pte}")


def main():
    parser = _build_parser()
    args = parser.parse_args()
    try:
        export_llama(args)
    except Exception as e:
        if args.ip and args.port != -1:
            with Client((args.ip, args.port)) as conn:
                conn.send(json.dumps({"Error": str(e)}))
        else:
            raise


# flake8: noqa: C901
if __name__ == "__main__":
    main()
