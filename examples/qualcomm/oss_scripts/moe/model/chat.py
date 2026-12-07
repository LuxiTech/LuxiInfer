# This file is part of LuxiInfer.
# Copyright (c) 2026 深圳陆兮科技有限公司 (LuxiTech Co., Ltd.)
# SPDX-License-Identifier: LicenseRef-LuxiTech-NC
#
# See LICENSES/LicenseRef-LuxiTech-NC.txt for the full terms.
# Commercial use requires a separate written license: https://www.luxitech.cn/

"""Qwen ChatML token and prompt settings for export and inference."""

from dataclasses import dataclass


@dataclass(frozen=True)
class QwenChat:
    system_prefix: str = "<|im_start|>system\n"
    user_prefix: str = "<|im_start|>user\n"
    assistant_prefix: str = "<|im_start|>assistant\n"
    turn_end: str = "<|im_end|>"
    thinking_prefix: str = "<think>\n"
    direct_prefix: str = "<think>\n\n</think>\n\n"
    thinking_output: str = "<think>\n"
    stop_token_ids: tuple[int, ...] = (248046, 248044)

    @classmethod
    def from_options(cls, values):
        try:
            chat = cls(**values)
        except TypeError as error:
            raise ValueError(f"Unknown Qwen chat setting: {error}") from error
        for key, value in values.items():
            if key != "stop_token_ids" and not isinstance(value, str):
                raise ValueError(f"Expected text for Qwen chat setting {key}")
        ids = chat.stop_token_ids
        if (
            not isinstance(ids, (list, tuple))
            or not ids
            or any(type(i) is not int or i not in range(248320) for i in ids)
        ):
            raise ValueError("Expected nonempty stop_token_ids in the Qwen vocabulary")
        return chat
