# This file is part of LuxiInfer.
# Copyright (c) 2026 深圳陆兮科技有限公司 (LuxiTech Co., Ltd.)
# SPDX-License-Identifier: LicenseRef-LuxiTech-NC
#
# See LICENSES/LicenseRef-LuxiTech-NC.txt for the full terms.
# Commercial use requires a separate written license: https://www.luxitech.cn/

from abc import ABC, abstractmethod

from executorch.examples.qualcomm.oss_scripts.moe.model.descriptor import (
    ModelDescriptor,
)


class ModelAdapter(ABC):
    descriptor: ModelDescriptor | None = None
    checkpoint_mapping_version = 1
    quant_recipe_version = 1

    def canonical_checkpoint_key(self, source_key: str) -> str:
        """Map a safetensors index key to the name consumed by the model blocks."""
        return source_key

    def create_quant_recipe(self, role, layer=None):
        """Provide a projection recipe when this model customizes text quantization."""
        raise NotImplementedError

    def add_export_arguments(self, parser):
        """Register optional model-specific CLI arguments before the final parse."""

    def extra_op_packages(self, target):
        """Return additional QnnExecuTorchOpPackageOptions for this compilation target."""
        return ()

    @abstractmethod
    def create_export_workflow(self, profile, **options):
        """Bind the common CLI options to a model-specific export workflow."""

    def create_inference_backend(self, options, argv):
        """Reuse the descriptor's host backend or implement a custom deployment."""
        if self.descriptor and self.descriptor.backend != self.descriptor.model_family:
            from executorch.examples.qualcomm.oss_scripts.moe import create_model

            backend = create_model(self.descriptor.backend)
            if (
                type(backend).create_inference_backend
                is not ModelAdapter.create_inference_backend
            ):
                return backend.create_inference_backend(options, argv)
        raise ValueError(
            "This model needs a host inference adapter or the native runner"
        )
