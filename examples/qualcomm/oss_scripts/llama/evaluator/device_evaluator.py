# Copyright (c) Qualcomm Innovation Center, Inc.
# All rights reserved
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import argparse
import json
import logging
import os
import shlex
import subprocess
from abc import ABC, abstractmethod
from functools import partial
from typing import Any, Callable, Dict, final, List, Optional, Union

import numpy as np
import torch

from executorch.backends.qualcomm.export_utils import (
    generate_inputs,
    QnnConfig,
    SimpleADB,
)


def _ensure_transformers_vlm_eval_compat():
    try:
        import transformers
    except Exception:
        return

    if hasattr(transformers, "AutoModelForVision2Seq"):
        return
    if hasattr(transformers, "AutoModelForImageTextToText"):
        transformers.AutoModelForVision2Seq = transformers.AutoModelForImageTextToText
        return

    try:
        import transformers.utils.import_utils as transformers_import_utils
    except Exception:
        return

    original = transformers_import_utils._LazyModule.__getattr__
    if getattr(original, "_executorch_vlm_eval_compat", False):
        return

    def patched_getattr(self, name):
        if (
            getattr(self, "__name__", None) == "transformers"
            and name == "AutoModelForVision2Seq"
        ):
            return object
        return original(self, name)

    patched_getattr._executorch_vlm_eval_compat = True
    transformers_import_utils._LazyModule.__getattr__ = patched_getattr


_ensure_transformers_vlm_eval_compat()

from executorch.examples.qualcomm.oss_scripts.llama import LLMModelConfig
from executorch.examples.qualcomm.oss_scripts.llama.dataset import (
    DatasetBuilder,
    MessageSample,
    preprocess_encoder_inputs,
)
from executorch.examples.qualcomm.oss_scripts.llama.decoder_constants import (
    ATTENTION_SINK_EVICTOR,
    AUDIO_ENCODER,
    DECODER_MODEL_VERSION,
    EVAL_MODE,
    MODALITY_INPUT_FLAG_MAP,
    TEXT_DECODER,
    TOK_EMBEDDING,
    VISION_ENCODER,
)
from executorch.examples.qualcomm.oss_scripts.llama.gdn import (
    build_gdn_op_package,
    DEVICE_WORKSPACE,
    is_qwen35_model,
)
from executorch.examples.qualcomm.oss_scripts.llama.inference import (
    DecoderInference,
    EncoderInference,
    ModelInference,
)
from executorch.examples.qualcomm.oss_scripts.llama.tokenizer import TokenizerWrapper
from executorch.examples.qualcomm.oss_scripts.llama.utils import (
    pte_has_method,
    retrieve_info_from_pte,
    safe_dataloader_iter,
)
from executorch.examples.qualcomm.utils import make_output_dir
from pytorch_tokenizers.hf_tokenizer import HuggingFaceTokenizer
from pytorch_tokenizers.llama2c import Llama2cTokenizer as SentencePieceTokenizer
from pytorch_tokenizers.tiktoken import TiktokenTokenizer
from torchao.quantization.utils import compute_error

_LM_EVAL_IMPORT_ERROR = None
try:
    from lm_eval.api.model import TemplateLM
    from lm_eval.evaluator import simple_evaluate
    from lm_eval.models.huggingface import HFLM
except Exception as exc:
    TemplateLM = object
    simple_evaluate = None
    _LM_EVAL_IMPORT_ERROR = exc


def post_process_model_output(output_holder: List, host_output_response_path: str):
    with open(host_output_response_path, "r") as f:
        output_holder.append(f.read())


def post_process_inference_speed(output_holder: List, host_performance_path: str):
    with open(host_performance_path, "r") as f:
        output_holder.append(float(f.read()))


def post_process_logits(
    output_holder: List,
    host_logits_path: str,
    kv_io_bit_width: int,
    num_input_tokens: int,
    output_vocab_size: int,
    logits_scale: float,
    logits_zero_point: int,
):
    dtype = np.float32 if kv_io_bit_width == 32 else np.uint16
    count = num_input_tokens * output_vocab_size
    values = np.fromfile(host_logits_path, dtype=dtype, count=count)
    if values.size != count:
        raise ValueError(
            f"Expected {count} logits in {host_logits_path}, got {values.size}"
        )
    logits = torch.from_numpy(values.reshape(1, num_input_tokens, output_vocab_size))
    output_holder.append((logits.to(torch.float32) - logits_zero_point) * logits_scale)


class EvalBase(ABC):
    def __init__(
        self,
        args: argparse.Namespace,
        pte_paths: Dict,
        runtime_tokenizer_path: str,
        is_multimodal: bool,
        dataset_builder: Optional[DatasetBuilder] = None,
    ):
        self.args = args
        self.pte_paths = pte_paths
        self.runtime_tokenizer_path = runtime_tokenizer_path
        self.qnn_sdk = os.getenv("QNN_SDK_ROOT")
        self.is_multimodal = is_multimodal
        self.dataset_builder = dataset_builder

        self.op_package_directory = None
        self.device_workspace = DEVICE_WORKSPACE
        self.runner = (
            "qnn_multimodal_runner" if self.is_multimodal else "qnn_llama_runner"
        )
        self.adb = None if args.enable_x86_64 else self._get_adb()
        if args.enable_x86_64:
            logging.warning(
                "x86 emulator is NOT recommended as it is for CI purpose, expect significance drop in performance."
            )
            device_output_path = f"{args.artifact}/outputs"
        else:
            device_output_path = self.adb.output_folder

        self.device_output_response_path = f"{device_output_path}/outputs.txt"
        self.device_performance_path = f"{device_output_path}/inference_speed.txt"
        self.device_logits_path = f"{device_output_path}/all_logits.raw"
        self.host_output_response_path = f"{args.artifact}/outputs/outputs.txt"
        self.host_performance_path = f"{args.artifact}/outputs/inference_speed.txt"
        self.host_logits_path = f"{args.artifact}/outputs/all_logits.raw"
        make_output_dir(f"{args.artifact}/outputs")

        self.runner_base_cmd = self._init_runner_base_cmd()

    def _init_runner_base_cmd(self):
        args = self.args
        runner = (
            f"{args.build_folder}/examples/qualcomm/oss_scripts/llama/{self.runner}"
            if args.enable_x86_64
            else f"./{self.runner}"
        )
        path = os.fspath if args.enable_x86_64 else os.path.basename
        base_cmd = [
            runner,
            "--decoder_model_version",
            DECODER_MODEL_VERSION[args.decoder_model],
            "--tokenizer_path",
            path(self.runtime_tokenizer_path),
            "--output_path",
            self.device_output_response_path,
            "--performance_output_path",
            self.device_performance_path,
        ]
        if self.op_package_directory is not None:
            base_cmd.extend(["--op_package_dir", self.op_package_directory])
        if not args.enable_x86_64 and args.shared_buffer:
            base_cmd.append("--shared_buffer")
        if self.is_multimodal:
            encoder_path = next(
                self.pte_paths[modality]
                for modality in (AUDIO_ENCODER, VISION_ENCODER)
                if modality in self.pte_paths
            )
            base_cmd.extend(
                [
                    "--decoder_path",
                    path(self.pte_paths[TEXT_DECODER]),
                    "--encoder_path",
                    path(encoder_path),
                    "--tok_embedding_path",
                    path(self.pte_paths[TOK_EMBEDDING]),
                ]
            )
        else:
            base_cmd.extend(["--model_path", path(self.pte_paths[TEXT_DECODER])])
            if args.use_attention_sink:
                base_cmd.extend(
                    [
                        "--attention_sink_rope_path",
                        path(self.pte_paths[ATTENTION_SINK_EVICTOR]),
                    ]
                )

        return base_cmd

    def _run_runner(self, command: List[str]):
        if self.adb is not None:
            self.adb.execute(
                custom_runner_cmd=(
                    f"cd {shlex.quote(self.device_workspace)} && {shlex.join(command)}"
                )
            )
            return
        env = os.environ.copy()
        env["LD_LIBRARY_PATH"] = (
            f"{self.qnn_sdk}/lib/x86_64-linux-clang/:{self.args.build_folder}/lib"
        )
        try:
            subprocess.run(
                command,
                env=env,
                check=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                errors="replace",
            )
        except subprocess.CalledProcessError as error:
            detail = (error.stdout or "").strip()
            raise RuntimeError(
                f"{self.runner} failed with exit code {error.returncode}\n{detail}"
            ) from error

    def _init_multimodal_base_cmd(self, modality_inputs):
        args = self.args
        modality_input_cmd = []
        modality_input_files = []
        for modality, inputs in modality_inputs.items():
            if not all([inputs[0], modality in MODALITY_INPUT_FLAG_MAP]):
                continue

            input_list_filename = f"{modality}_input_list.txt"
            input_list_file, input_files = generate_inputs(
                self.args.artifact,
                input_list_filename=input_list_filename,
                inputs=inputs,
                prefix_input_filename=modality,
            )
            modality_input_files.append(input_list_file)
            modality_input_files.extend(input_files)
            if args.enable_x86_64:
                input_list_filename = f"{self.args.artifact}/{input_list_filename}"
                # Rewrite the input list so each entry is an absolute path,
                # because the x86 runner does not cd into the artifact directory.
                with open(input_list_file, "r") as f:
                    lines = f.readlines()
                with open(input_list_file, "w") as f:
                    for line in lines:
                        tokens = line.rstrip("\n").split(" ")
                        f.write(
                            " ".join(
                                f"{self.args.artifact}/{t}" if t else t for t in tokens
                            )
                            + "\n"
                        )
            modality_input_cmd.extend(
                [f"--{MODALITY_INPUT_FLAG_MAP[modality]}", input_list_filename]
            )

        return modality_input_cmd, modality_input_files

    @final
    def _get_adb(self):
        args = self.args
        qnn_config = QnnConfig.load_config(
            args.config_file if args.config_file else args
        )
        qwen35 = is_qwen35_model(args.decoder_model)
        online_attention = not qwen35 and pte_has_method(
            self.pte_paths[TEXT_DECODER], "get_attention_valid"
        )
        # Earlier preview PTEs used these absolute deployment paths.
        if online_attention and args.decoder_model == "qwen3-1_7b":
            self.device_workspace = f"{DEVICE_WORKSPACE}/qwen317_online"
        adb = SimpleADB(
            qnn_config=qnn_config,
            pte_path=list(self.pte_paths.values()),
            workspace=self.device_workspace,
            runner=f"examples/qualcomm/oss_scripts/llama/{self.runner}",
        )
        if qwen35 or online_attention:
            self.op_package_directory = self.device_workspace
            if not qnn_config.skip_push:
                package_paths = build_gdn_op_package(
                    qnn_config.soc_model, args.gdn_op_package_dir
                )
                adb.backend_library_paths[qnn_config.backend].extend(package_paths)
        return adb

    @abstractmethod
    def run(self) -> Any:
        pass


class DefaultEval(EvalBase):
    def __init__(
        self,
        args,
        decoder_model_config,
        pte_paths,
        runtime_tokenizer_path,
        is_multimodal,
        dataset_builder=None,
    ):
        super().__init__(
            args, pte_paths, runtime_tokenizer_path, is_multimodal, dataset_builder
        )
        self.turn_stats = []
        self.inference_speed = 0
        self.decoder_model_config = decoder_model_config

        self.runner_cmd = [
            *self.runner_base_cmd,
            "--eval_mode",
            str(EVAL_MODE[args.model_mode]),
            "--temperature",
            str(args.temperature),
            "--system_prompt",
            args.system_prompt or "",
            f"--ignore_eos={str(args.ignore_eos).lower()}",
            "--repetition_penalty",
            str(args.repetition_penalty),
            "--seq_len",
            str(args.max_seq_len),
        ]
        if args.model_mode == "lookahead":
            self.runner_cmd.extend(
                [
                    "--window",
                    str(args.window),
                    "--gcap",
                    str(args.gcap),
                    "--ngram",
                    str(args.ngram),
                ]
            )
        if args.repair_think_eos or args.enable_think_budget:
            if is_multimodal or args.model_mode == "lookahead":
                raise ValueError("Thinking controls require a text KV/hybrid runner")
            if args.think_budget <= 0 or args.ignore_eos:
                raise ValueError("think_budget must be positive; disable ignore_eos")
            self.runner_cmd.extend(
                [
                    f"--repair_think_eos={str(args.repair_think_eos).lower()}",
                    f"--enable_think_budget={str(args.enable_think_budget).lower()}",
                    f"--think_budget={args.think_budget}",
                ]
            )

    def run(self, prompt, audio_paths=None, image_paths=None):
        model_output_holder = []
        host_stats = os.path.join(
            os.path.dirname(self.host_performance_path), "turn_stats.jsonl"
        )
        device_stats = os.path.join(
            os.path.dirname(self.device_performance_path), "turn_stats.jsonl"
        )

        runner_cmd = [*self.runner_cmd, "--stats_output_path", device_stats]
        for text in prompt:
            runner_cmd.extend(["--prompt", text])
        request_files = []

        if self.is_multimodal and (audio_paths or image_paths):
            modality_inputs = preprocess_encoder_inputs(
                self.decoder_model_config,
                self.args.decoder_model,
                audio_paths or [],
                image_paths or [],
                repo_id=self.args.source_safetensors,
            )
            modality_args, modality_files = self._init_multimodal_base_cmd(
                modality_inputs
            )
            runner_cmd.extend(modality_args)
            request_files.extend(modality_files)

        if self.adb is not None:
            self.adb.push(files=[self.runtime_tokenizer_path])
            self.adb.push_files(request_files)
        self._run_runner(runner_cmd)
        if self.args.enable_x86_64:
            post_process_model_output(
                output_holder=model_output_holder,
                host_output_response_path=self.host_output_response_path,
            )
        else:
            self.adb.pull(
                host_output_path=self.host_output_response_path,
                device_output_path=self.device_output_response_path,
                callback=partial(
                    post_process_model_output,
                    output_holder=model_output_holder,
                    host_output_response_path=self.host_output_response_path,
                ),
            )
            self.adb.pull(host_output_path=host_stats, device_output_path=device_stats)
        with open(host_stats) as f:
            self.turn_stats = [json.loads(line) for line in f]
        if len(self.turn_stats) != len(prompt):
            raise ValueError(
                f"Expected {len(prompt)} turn stats, got {len(self.turn_stats)}"
            )
        duration_ms = sum(
            s["inference_end_ms"] - s["inference_start_ms"] for s in self.turn_stats
        )
        generated = sum(s["generated_tokens"] for s in self.turn_stats)
        self.inference_speed = (
            1000 * generated / duration_ms if duration_ms > 0 else None
        )
        with open(self.host_performance_path, "w") as f:
            f.write(
                str(self.inference_speed) if self.inference_speed is not None else ""
            )
        return model_output_holder


class SqnrEval(EvalBase):
    """
    SQNR Evaluator: compares FP32 nn.Module logits vs on-device QNN logits.

    """

    def __init__(
        self,
        source_model,
        get_example_inputs: Callable,
        args,
        pte_paths,
        tokenizer_wrapper: TokenizerWrapper,
        decoder_model_config: LLMModelConfig,
        runtime_tokenizer_path,
        is_multimodal,
        dataset_builder,
        encoder: Optional[Union[torch.nn.Module, torch.fx.GraphModule]] = None,
        tok_embedding: Optional[Union[torch.nn.Module, torch.fx.GraphModule]] = None,
        audio_token_id: Optional[int] = None,
        image_token_id: Optional[int] = None,
        token_dtype: Optional[torch.dtype] = None,
    ):
        super().__init__(
            args, pte_paths, runtime_tokenizer_path, is_multimodal, dataset_builder
        )
        self.inference_speed = 0
        self.source_model = source_model
        self.get_example_inputs = get_example_inputs
        self.tokenizer = tokenizer_wrapper.tokenizer
        self.enable_x86_64 = args.enable_x86_64
        self.max_seq_length = args.max_seq_len
        self.enable_attention_sink = args.use_attention_sink is not None

        pte_meta_info = retrieve_info_from_pte(pte_path=pte_paths[TEXT_DECODER])
        self.output_vocab_size = pte_meta_info["output_vocab_size"]
        pte_max_context_len = pte_meta_info["pte_max_context_len"]
        self.logits_scale = pte_meta_info["logits_scale"]
        self.logits_zero_point = pte_meta_info["logits_zero_point"]
        self.kv_io_bit_width = pte_meta_info["kv_io_bit_width"]

        self._inference = ModelInference(
            decoder=DecoderInference(
                get_example_inputs=get_example_inputs,
                audio_token_id=audio_token_id,
                image_token_id=image_token_id,
                max_context_len=self.max_seq_length,
                use_i64_token=(
                    token_dtype == torch.int64
                    if token_dtype is not None
                    else args.embedding_quantize is not None
                ),
            ),
            encoder=EncoderInference() if encoder is not None else None,
        )
        self._encoder_module = encoder
        self._tok_embedding_module = tok_embedding
        self.decoder_model_config = decoder_model_config

        if args.model_mode != "kv":
            logging.warning(
                f"Current Sqnr Eval does not support {args.model_mode}, switching to kv mode."
            )

        if pte_max_context_len != self.max_seq_length:
            logging.warning(
                f"The pte provided has a max_context_len {pte_max_context_len}, which is different from --max_seq_len {self.max_seq_length} provided to the script, please ensure this is desired."
            )
            if (
                not self.enable_attention_sink
                and pte_max_context_len < self.max_seq_length
            ):
                logging.warning(
                    f"The pte max_context_len {pte_max_context_len} is used since it is shorter than --max_seq_len {self.max_seq_length}"
                )
                self.max_seq_length = pte_max_context_len

    def run(self, message: MessageSample, audio_paths=None, image_paths=None):
        dataloaders = self.dataset_builder.build_runtime_dataloader(message)
        audio_dataloader = dataloaders.get(AUDIO_ENCODER)
        vision_dataloader = dataloaders.get(VISION_ENCODER)
        text_dataloader = dataloaders[TEXT_DECODER]
        audio_batch, vision_batch, text_batch = next(
            iter(
                zip(
                    safe_dataloader_iter(audio_dataloader),
                    safe_dataloader_iter(vision_dataloader),
                    text_dataloader,
                )
            )
        )
        token_ids = text_batch["token_ids"]
        prompt_len = len(token_ids[0])
        if prompt_len >= self.max_seq_length:
            raise ValueError(
                f"SQNR prompt has {prompt_len} tokens. Use fewer than "
                f"{self.max_seq_length} tokens to leave room for the runner's output."
            )
        input_ids, attn_mask = text_batch["input_ids"], text_batch["attention_mask"]
        encoder_inputs = (audio_batch or vision_batch or {}).get("inputs")
        logits = self._inference.predict_step(
            self.source_model,
            input_ids=input_ids,
            attn_mask=attn_mask,
            tok_embedding=self._tok_embedding_module,
            encoder_module=self._encoder_module,
            encoder_inputs=encoder_inputs,
        )

        input_file_name = f"{self.args.artifact}/input_tokens.raw"
        golden_logits = logits[:, :prompt_len, :]
        inps = input_ids[0, :prompt_len].to(torch.uint64).numpy()
        inps.tofile(input_file_name)

        output_logits_holder = []
        output_performance_holder = []

        runner_cmd = [
            *self.runner_base_cmd,
            "--seq_len",
            str(inps.size + 1),
            "--eval_mode",
            str(EVAL_MODE["kv"]),
            "--temperature",
            "0",
            "--dump_logits_path",
            self.device_logits_path,
            "--tokenized_prompt",
            (
                input_file_name
                if self.enable_x86_64
                else os.path.basename(input_file_name)
            ),
        ]
        request_files = [input_file_name]

        if self.is_multimodal and (audio_paths or image_paths):
            modality_inputs = preprocess_encoder_inputs(
                self.decoder_model_config,
                self.args.decoder_model,
                audio_paths or [],
                image_paths or [],
                repo_id=self.args.source_safetensors,
            )
            modality_args, modality_files = self._init_multimodal_base_cmd(
                modality_inputs
            )
            runner_cmd.extend(modality_args)
            request_files.extend(modality_files)

        if self.adb is not None:
            self.adb.push(files=[self.runtime_tokenizer_path])
            self.adb.push_files(request_files)
        self._run_runner(runner_cmd)
        if self.enable_x86_64:
            post_process_logits(
                output_holder=output_logits_holder,
                host_logits_path=self.host_logits_path,
                kv_io_bit_width=self.kv_io_bit_width,
                num_input_tokens=inps.size,
                output_vocab_size=self.output_vocab_size,
                logits_scale=self.logits_scale,
                logits_zero_point=self.logits_zero_point,
            )
            post_process_inference_speed(
                output_holder=output_performance_holder,
                host_performance_path=self.host_performance_path,
            )
        else:
            self.adb.pull(
                host_output_path=self.host_logits_path,
                device_output_path=self.device_logits_path,
                callback=partial(
                    post_process_logits,
                    output_holder=output_logits_holder,
                    host_logits_path=self.host_logits_path,
                    kv_io_bit_width=self.kv_io_bit_width,
                    num_input_tokens=inps.size,
                    output_vocab_size=self.output_vocab_size,
                    logits_scale=self.logits_scale,
                    logits_zero_point=self.logits_zero_point,
                ),
            )
            self.adb.pull(
                host_output_path=self.host_performance_path,
                device_output_path=self.device_performance_path,
                callback=partial(
                    post_process_inference_speed,
                    output_holder=output_performance_holder,
                    host_performance_path=self.host_performance_path,
                ),
            )
        self.inference_speed = output_performance_holder[0]

        sqnr = compute_error(golden_logits, output_logits_holder[0])
        return sqnr.item(), golden_logits, output_logits_holder[0]


class TaskEval(EvalBase):
    class QnnRunnerEvalWrapper(TemplateLM):
        """Runs lm_eval tasks on device via QNN runner."""

        backend = "causal"
        batch_size = 1
        device = torch.device("cpu")
        logits_cache = True
        softmax_dtype = None

        # The scoring and rolling-window logic only needs our tokenizer and
        # logits. Constructing HFLM would load a second model on the host.
        if _LM_EVAL_IMPORT_ERROR is None:
            _loglikelihood_tokens = HFLM._loglikelihood_tokens
            _select_cont_toks = HFLM._select_cont_toks
            loglikelihood_rolling = HFLM.loglikelihood_rolling

        def __init__(  # noqa: C901
            self,
            args,
            runner_base_cmd: List[str],
            run_runner: Callable[[List[str]], None],
            adb: Optional[SimpleADB],
            pte_path: str,
            device_performance_path: str,
            device_logits_path: str,
            host_performance_path: str,
            host_logits_path: str,
            tokenizer: Union[
                SentencePieceTokenizer, TiktokenTokenizer, HuggingFaceTokenizer
            ],
            runtime_tokenizer_path,
        ):
            if _LM_EVAL_IMPORT_ERROR is not None:
                raise ImportError(
                    "Please install compatible llm eval dependencies via "
                    "examples/models/llama/install_requirements.sh"
                ) from _LM_EVAL_IMPORT_ERROR

            super().__init__()
            self.inference_speed = None
            self.tokenizer = tokenizer

            self.args = args
            self.runner_base_cmd = runner_base_cmd
            self.run_runner = run_runner
            self.adb = adb
            self.pte_path = pte_path
            self.runtime_tokenizer_path = runtime_tokenizer_path

            self.device_performance_path = device_performance_path
            self.device_logits_path = device_logits_path
            self.host_performance_path = host_performance_path
            self.host_logits_path = host_logits_path

            self.enable_x86_64 = args.enable_x86_64
            self.max_seq_length = args.max_seq_len
            self.enable_attention_sink = args.use_attention_sink is not None
            pte_meta_info = retrieve_info_from_pte(pte_path=self.pte_path)
            self.output_vocab_size = pte_meta_info["output_vocab_size"]
            self.vocab_size = self.output_vocab_size
            pte_max_context_len = pte_meta_info["pte_max_context_len"]
            self.logits_scale = pte_meta_info["logits_scale"]
            self.logits_zero_point = pte_meta_info["logits_zero_point"]
            self.kv_io_bit_width = pte_meta_info["kv_io_bit_width"]

            if args.model_mode != "kv":
                logging.warning(
                    f"Current QnnRunnerEvalWrapper does not support {args.model_mode}, switching to kv mode."
                )

            if pte_max_context_len != self.max_seq_length:
                logging.warning(
                    f"The pte provided has a max_context_len {pte_max_context_len}, which is different from --max_seq_len {self.max_seq_length} provided to the script, please ensure this is desired."
                )
                if (
                    not self.enable_attention_sink
                    and pte_max_context_len < self.max_seq_length
                ):
                    logging.warning(
                        f"The pte max_context_len {pte_max_context_len} is used since it is shorter than --max_seq_len {self.max_seq_length}"
                    )
                    self.max_seq_length = pte_max_context_len

            if self.adb is not None:
                self.adb.push(files=[self.runtime_tokenizer_path])

        @property
        def eot_token_id(self):
            if isinstance(self.tokenizer, TiktokenTokenizer):
                return self.tokenizer.eot_id
            return self.tokenizer.eos_id

        @property
        def prefix_token_id(self):
            bos_id = self.tokenizer.bos_id
            return self.eot_token_id if bos_id is None else bos_id

        @property
        def max_length(self):
            return self.max_seq_length - 1

        def tok_encode(self, string, **kwargs):
            return self.tokenizer.encode(string, bos=False, eos=False)

        def generate_until(self, requests, **kwargs):
            raise NotImplementedError("QNN tasks_eval supports likelihood requests")

        def _model_call(self, inps):
            _, seq_len = inps.shape
            input_file_name = f"{self.args.artifact}/input_tokens.raw"
            inps = inps.to(torch.uint64).numpy()
            inps.tofile(input_file_name)
            output_logits_holder = []
            output_performance_holder = []

            runner_cmd = [
                *self.runner_base_cmd,
                "--seq_len",
                str(seq_len + 1),
                "--eval_mode",
                str(EVAL_MODE["kv"]),
                "--temperature",
                "0",
                "--dump_logits_path",
                self.device_logits_path,
                "--tokenized_prompt",
                (
                    input_file_name
                    if self.enable_x86_64
                    else os.path.basename(input_file_name)
                ),
            ]
            if self.adb is not None:
                self.adb.push_files([input_file_name])
            self.run_runner(runner_cmd)
            if self.enable_x86_64:
                post_process_logits(
                    output_holder=output_logits_holder,
                    host_logits_path=self.host_logits_path,
                    kv_io_bit_width=self.kv_io_bit_width,
                    num_input_tokens=inps.size,
                    output_vocab_size=self.output_vocab_size,
                    logits_scale=self.logits_scale,
                    logits_zero_point=self.logits_zero_point,
                )
                post_process_inference_speed(
                    output_holder=output_performance_holder,
                    host_performance_path=self.host_performance_path,
                )
            else:
                self.adb.pull(
                    host_output_path=self.host_logits_path,
                    device_output_path=self.device_logits_path,
                    callback=partial(
                        post_process_logits,
                        output_holder=output_logits_holder,
                        host_logits_path=self.host_logits_path,
                        kv_io_bit_width=self.kv_io_bit_width,
                        num_input_tokens=inps.size,
                        output_vocab_size=self.output_vocab_size,
                        logits_scale=self.logits_scale,
                        logits_zero_point=self.logits_zero_point,
                    ),
                )
                self.adb.pull(
                    host_output_path=self.host_performance_path,
                    device_output_path=self.device_performance_path,
                    callback=partial(
                        post_process_inference_speed,
                        output_holder=output_performance_holder,
                        host_performance_path=self.host_performance_path,
                    ),
                )
            self.inference_speed = output_performance_holder[0]
            return output_logits_holder[0]

    def __init__(
        self, args, pte_paths, tokenizer, runtime_tokenizer_path, is_multimodal
    ):
        super().__init__(
            args=args,
            pte_paths=pte_paths,
            runtime_tokenizer_path=runtime_tokenizer_path,
            is_multimodal=is_multimodal,
        )
        self.inference_speed = None
        self.tasks = args.eval_tasks
        self.num_fewshot = args.eval_num_fewshot
        self.limit = args.eval_limit
        self.eval_wrapper = TaskEval.QnnRunnerEvalWrapper(
            args=args,
            runner_base_cmd=self.runner_base_cmd,
            run_runner=self._run_runner,
            adb=self.adb,
            pte_path=self.pte_paths[TEXT_DECODER],
            device_performance_path=self.device_performance_path,
            device_logits_path=self.device_logits_path,
            host_performance_path=self.host_performance_path,
            host_logits_path=self.host_logits_path,
            tokenizer=tokenizer,
            runtime_tokenizer_path=self.runtime_tokenizer_path,
        )

    def run(self):
        with torch.no_grad():
            eval_results = simple_evaluate(
                model=self.eval_wrapper,
                tasks=self.tasks,
                num_fewshot=self.num_fewshot,
                limit=self.limit,
            )
        self.inference_speed = self.eval_wrapper.inference_speed
        return eval_results
