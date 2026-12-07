# This file is part of LuxiInfer.
# Copyright (c) 2026 深圳陆兮科技有限公司 (LuxiTech Co., Ltd.)
# SPDX-License-Identifier: LicenseRef-LuxiTech-NC
#
# See LICENSES/LicenseRef-LuxiTech-NC.txt for the full terms.
# Commercial use requires a separate written license: https://www.luxitech.cn/


def published_bank_report(bank: dict) -> dict:
    """Select the expert bank layout and calibration evidence used at inference."""
    fields = (
        "layer",
        "bytes",
        "codebook",
        "bits",
        "gu_group",
        "down_group",
        "sequential",
        "calibration_source",
        "calibration_dtype",
        "full_expert_scale_reconstruction",
    )
    report = {key: bank[key] for key in fields if key in bank}
    if "quantization_config" in bank:
        recipe = bank["quantization_config"]
        report["quantization_config"] = {
            key: recipe[key]
            for key in (
                "gptq_only",
                "activation_bits",
                "calibration_source",
                "calibration_dtype",
                "calibration_norm",
            )
            if key in recipe
        }
    if "details" in bank:
        report["details"] = [
            {key: expert[key] for key in ("expert", "selected_method") if key in expert}
            for expert in bank["details"]
        ]
    return report
