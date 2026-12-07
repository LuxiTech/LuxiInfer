# This file is part of LuxiInfer.
# Copyright (c) 2026 深圳陆兮科技有限公司 (LuxiTech Co., Ltd.)
# SPDX-License-Identifier: LicenseRef-LuxiTech-NC
#
# See LICENSES/LicenseRef-LuxiTech-NC.txt for the full terms.
# Commercial use requires a separate written license: https://www.luxitech.cn/

"""Compatibility entry point for the shared MoE runtime."""

from pathlib import Path

from executorch.examples.qualcomm.oss_scripts.moe.cli import (
    bind_runtime_options,
    run_main,
    runtime_options,
    runtime_model,
)
from executorch.examples.qualcomm.oss_scripts.moe.inference.base import MoeRuntime


def main(argv=None):
    return run_main(argv, default_model="qwen35")


def run_inference(
    *,
    config=None,
    weights_path=None,
    device=None,
    soc_model=None,
    prompt="请介绍一下自己。",
    temperature=None,
    ignore_eos=None,
    image_path=None,
    with_vision=None,
    interactive=None,
    stream=None,
    enable_thinking=None,
    max_new_tokens=None,
):
    """Run a native session; omitted controls inherit the selected configuration."""
    if not isinstance(prompt, str):
        raise ValueError("prompt must be a string")
    booleans = dict(
        ignore_eos=ignore_eos,
        with_vision=with_vision,
        interactive=interactive,
        stream=stream,
        enable_thinking=enable_thinking,
    )
    for name, value in booleans.items():
        if value is not None and not isinstance(value, bool):
            raise ValueError(f"{name} must be bool or None")
    options = runtime_options().parse_args([])
    options.config = Path(config) if config is not None else None
    options.weights_path = Path(weights_path) if weights_path is not None else None
    overrides = dict(
        prompt=prompt,
        device=device,
        soc_model=soc_model,
        image_path=Path(image_path) if image_path is not None else None,
        temperature=temperature,
        max_new_tokens=max_new_tokens,
        **booleans,
    )
    vars(options).update(
        {key: value for key, value in overrides.items() if value is not None}
    )
    bind_runtime_options(options, "qwen35")
    model = runtime_model(options)
    return MoeRuntime(model.create_inference_backend(options, [])).run()


if __name__ == "__main__":
    main()
