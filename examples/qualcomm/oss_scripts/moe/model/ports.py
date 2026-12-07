# This file is part of LuxiInfer.
# Copyright (c) 2026 深圳陆兮科技有限公司 (LuxiTech Co., Ltd.)
# SPDX-License-Identifier: LicenseRef-LuxiTech-NC
#
# See LICENSES/LicenseRef-LuxiTech-NC.txt for the full terms.
# Commercial use requires a separate written license: https://www.luxitech.cn/

"""Logical tensor roles in a Qwen shared method, before QNN reorders its IO."""


def method_ports(method, full_attention, valid_length=True):
    router = ["expert_ids", "expert_scores", "shared_expert"]
    if method == "prefill_router":
        return {"inputs": ["hidden"], "outputs": router}
    if method not in ("prefill_attention", "decode"):
        raise ValueError(f"Unknown Qwen method: {method}")
    state = ["key", "value"] if full_attention else ["conv_state", "recurrent_state"]
    inputs = ["hidden", *(["cos", "sin", "mask"] if full_attention else []), *state]
    if not full_attention and valid_length and method == "prefill_attention":
        inputs.append("last_token_index")
    outputs = ["hidden", "residual", *state]
    if method == "decode":
        outputs += router
    return {"inputs": inputs, "outputs": outputs}


def check_method_ports(method, ports, required):
    if not isinstance(ports, dict) or set(ports) != {"inputs", "outputs"}:
        raise ValueError(f"{method}: invalid ports")
    for direction, names in ports.items():
        if (
            not isinstance(names, list)
            or any(not isinstance(name, str) or not name for name in names)
            or len(names) != len(set(names))
        ):
            raise ValueError(f"{method}: invalid {direction} port roles")
        missing = set(required[direction]).difference(names)
        if missing:
            raise ValueError(f"{method}: missing {direction} roles {sorted(missing)}")
        if direction == "inputs" and len(names) != len(required[direction]):
            raise ValueError(f"{method}: unsupported input port")
