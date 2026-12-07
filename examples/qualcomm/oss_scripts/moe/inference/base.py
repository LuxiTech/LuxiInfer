# This file is part of LuxiInfer.
# Copyright (c) 2026 深圳陆兮科技有限公司 (LuxiTech Co., Ltd.)
# SPDX-License-Identifier: LicenseRef-LuxiTech-NC
#
# See LICENSES/LicenseRef-LuxiTech-NC.txt for the full terms.
# Commercial use requires a separate written license: https://www.luxitech.cn/

"""Inference lifecycle shared by model adapters and device frontends."""

from abc import ABC, abstractmethod
import json


def _snapshot(options, package):
    if package is not None:
        if "MODEL_CONFIG.json" in package.entries:
            return package.read_json("MODEL_CONFIG.json")
    elif options.weights_path:
        path = options.weights_path / "MODEL_CONFIG.json"
        if path.is_file():
            return json.loads(path.read_text())
    return {}


def published_config(options):
    """Read effective settings from the adapter or the published model metadata."""
    descriptor = vars(options).get("descriptor")
    package = vars(options).get("package")
    resolved = vars(options).get("model_settings")
    if resolved is not None:
        settings = resolved if isinstance(resolved, dict) else resolved.to_dict()
    else:
        if options.model_config is not None:
            from executorch.examples.qualcomm.oss_scripts.moe.profiles import (
                load_profile,
            )

            settings = load_profile(options.model_config)
        else:
            settings = _snapshot(options, package)
        if (
            descriptor
            and descriptor.backend == "qwen35"
            and descriptor.backend_version == 1
        ):
            from executorch.examples.qualcomm.oss_scripts.moe.model.qwen35 import (
                model_config_from_dict,
            )

            if options.model_config is not None and "targets" in settings:
                from executorch.examples.qualcomm.oss_scripts.moe.profiles import (
                    resolve_target_profile,
                )

                soc = vars(options).get("soc_model")
                if soc is None:
                    published = _snapshot(options, package)
                    if published:
                        soc = model_config_from_dict(published).target.soc_model
                settings = resolve_target_profile(
                    settings, soc, vars(options).get("variant")
                )["model"]
            settings = model_config_from_dict(settings).to_dict()
    if not isinstance(settings, dict):
        raise ValueError("Expected a configuration object in MODEL_CONFIG.json")
    if descriptor and (package is None or package.manifest["version"] != 1):
        return {**settings, "model_descriptor": descriptor.to_dict()}
    return settings


class InferenceBackend(ABC):
    def __init__(self, args):
        self.args = args

    @abstractmethod
    def prepare(self, *, validate=True):
        pass

    def check_plans(self):
        """Verify execution plans and optionally return a CLI success message."""

    def execute(self, metadata):
        """Run inference with the prepared model resources."""
        return self.run_chat()

    def run_chat(self):
        raise NotImplementedError


class MoeRuntime:
    def __init__(self, backend: InferenceBackend):
        self.backend = backend

    def run(self, *, validate=True):
        args = self.backend.args
        if args.print_config:
            print(json.dumps(published_config(args), ensure_ascii=False, indent=2))
            return
        metadata = self.backend.prepare(validate=validate)
        if args.check:
            print(self.backend.check_plans() or "INFERENCE_CHECK_OK")
            return
        return self.backend.execute(metadata)
