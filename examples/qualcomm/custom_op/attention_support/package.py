# This file is part of LuxiInfer.
# Copyright (c) 2026 深圳陆兮科技有限公司 (LuxiTech Co., Ltd.)
# SPDX-License-Identifier: LicenseRef-LuxiTech-NC
#
# See LICENSES/LicenseRef-LuxiTech-NC.txt for the full terms.
# Commercial use requires a separate written license: https://www.luxitech.cn/

"""QNN registration for valid-length causal Attention."""

import torch
from executorch.examples.qualcomm.custom_op.htp_op_package.package import op_package


def use_dense_online_attention(args):
    return (
        args.decoder_model == "qwen3-1_7b"
        and args.soc_model in ("SM8750", "SM8850")
        and args.backend == "htp"
        and args.batch_size == 1
        and not args.use_fp16
        and not args.enable_x86_64
        and not args.use_attention_sink
        and args.model_mode in ("hybrid", "kv")
        and (
            args.model_mode == "kv"
            or (args.max_context_len or args.max_seq_len) > args.prefill_ar_len
        )
    )


def attention_package(host, device):
    import executorch.examples.qualcomm.custom_op.attention  # noqa: F401

    return op_package(
        host,
        device,
        [(torch.ops.qnn_custom_ops.attention_valid.default, "AttentionValid")],
    )
