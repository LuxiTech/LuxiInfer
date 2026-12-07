# This file is part of LuxiInfer.
# Copyright (c) 2026 深圳陆兮科技有限公司 (LuxiTech Co., Ltd.)
# SPDX-License-Identifier: LicenseRef-LuxiTech-NC
#
# See LICENSES/LicenseRef-LuxiTech-NC.txt for the full terms.
# Commercial use requires a separate written license: https://www.luxitech.cn/

"""Common command-line entry points for registered MoE models."""

import argparse
import json
from pathlib import Path

from executorch.examples.qualcomm.oss_scripts.moe.inference.base import (
    MoeRuntime,
    published_config,
)
from executorch.examples.qualcomm.oss_scripts.moe import create_model, UnknownModel
from executorch.examples.qualcomm.oss_scripts.moe.profiles import load_profile
from executorch.examples.qualcomm.oss_scripts.moe.target import (
    EXPORT_SOC_MODELS,
    SOC_MODELS,
)


def model_family(path, requested, default):
    if requested or path is None:
        return requested or default
    return load_profile(path).get("model_family", default)


def bind_runtime_options(options, default):
    from executorch.examples.qualcomm.oss_scripts.moe.model.descriptor import (
        DESCRIPTOR_FILE,
        ModelDescriptor,
    )
    from executorch.examples.qualcomm.oss_scripts.moe.package import PackageReader

    weights = options.weights_path
    options.package = None
    descriptor = None
    if weights and weights.is_file():
        options.package = PackageReader(weights)
        descriptor = options.package.descriptor
    elif weights and (weights / DESCRIPTOR_FILE).is_file():
        descriptor = ModelDescriptor.from_dict(
            json.loads((weights / DESCRIPTOR_FILE).read_text())
        )
    family = model_family(
        options.config,
        options.model_family,
        descriptor.model_family if descriptor else default,
    )
    if descriptor and family != descriptor.model_family:
        raise ValueError(
            f"Requested model {family!r} differs from packaged model {descriptor.model_family!r}"
        )
    options.model_family = family
    options.descriptor = descriptor


def runtime_model(options):
    try:
        return create_model(options.model_family)
    except UnknownModel:
        if (
            options.descriptor is None
            or options.descriptor.backend == options.model_family
        ):
            raise
        return create_model(options.descriptor.backend)


class RuntimeOptionError(ValueError):
    pass


class RuntimeParser(argparse.ArgumentParser):
    def error(self, message):
        raise RuntimeOptionError(message)


def common_options(parser_type=argparse.ArgumentParser):
    parser = parser_type(add_help=False, allow_abbrev=False)
    parser.add_argument("--model-family")
    parser.add_argument("--config", type=Path, help="Optional local profile")
    return parser


def runtime_options():
    parser = common_options(RuntimeParser)
    parser.set_defaults(package=None, descriptor=None)
    parser.add_argument("--weights-path", "--artifacts", dest="weights_path", type=Path)
    parser.add_argument("--model-config", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--check", action="store_true", help="Check local artifacts and build outputs"
    )
    mode.add_argument(
        "--print-config", action="store_true", help="Print effective model settings"
    )
    return parser


def export_main(argv=None, *, default_model="qwen35"):
    common = common_options()
    family, _ = common.parse_known_args(argv)
    parser = argparse.ArgumentParser(
        parents=[common], description="Export a registered Qualcomm MoE model"
    )
    try:
        parser.add_argument("-a", "--artifact", "--output", dest="output", type=Path)
        parser.add_argument(
            "-s",
            "--device",
            help="ADB serial for shared-weight capture (or ANDROID_SERIAL)",
        )
        parser.add_argument(
            "-m",
            "--soc-model",
            "--soc_model",
            choices=SOC_MODELS if family.config else EXPORT_SOC_MODELS,
        )
        parser.add_argument(
            "--model",
            "--model_path",
            type=Path,
            help="Local Hugging Face checkpoint directory",
        )
        mode = parser.add_mutually_exclusive_group()
        mode.add_argument("--print-plan", action="store_true")
        mode.add_argument("--check", action="store_true")
        parser.add_argument("--no-resume", action="store_true")
        model = create_model(
            model_family(family.config, family.model_family, default_model)
        )
        model.add_export_arguments(parser)
        args = parser.parse_args(argv)
        controls = {"config", "model_family", "print_plan", "check", "no_resume"}
        options = {
            key: value
            for key, value in vars(args).items()
            if key not in controls and value is not None
        }
        workflow = model.create_export_workflow(args.config, **options)
        if args.print_plan:
            print(workflow.describe())
        elif args.check:
            workflow.check()
            print("EXPORT_PREREQUISITES_OK")
        else:
            return workflow.run(resume=not args.no_resume)
    except (ValueError, OSError, RuntimeError) as error:
        parser.exit(1, f"Export failed: {error}\n")


def run_main(argv=None, *, default_model="qwen35"):
    parser = runtime_options()
    try:
        options, remaining = parser.parse_known_args(argv)
        bind_runtime_options(options, default_model)
        if (
            options.print_config
            and options.descriptor
            and not (options.config or options.model_config or remaining)
        ):
            print(json.dumps(published_config(options), ensure_ascii=False, indent=2))
            return
        model = runtime_model(options)
        backend = model.create_inference_backend(options, remaining)
        return MoeRuntime(backend).run()
    except RuntimeOptionError as error:
        argparse.ArgumentParser.error(parser, str(error))
    except (ValueError, OSError, RuntimeError) as error:
        parser.exit(1, f"Inference failed: {error}\n")
