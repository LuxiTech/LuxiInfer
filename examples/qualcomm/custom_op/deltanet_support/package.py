# This file is part of LuxiInfer.
# Copyright (c) 2026 深圳陆兮科技有限公司 (LuxiTech Co., Ltd.)
# SPDX-License-Identifier: LicenseRef-LuxiTech-NC
#
# See LICENSES/LicenseRef-LuxiTech-NC.txt for the full terms.
# Commercial use requires a separate written license: https://www.luxitech.cn/

"""QNN package registration shared by DeltaNet model exporters."""

import torch
from executorch.examples.qualcomm.custom_op.htp_op_package.package import op_package


def deltanet_package(host, device, *, state_vtcm=False, android=None):
    import executorch.examples.qualcomm.custom_op.deltanet  # noqa: F401

    operators = [
        (
            torch.ops.qnn_custom_ops.deltanet_core.default,
            "DeltaNetCoreVtcm" if state_vtcm else "DeltaNetCore",
        ),
    ]
    return op_package(host, device, operators, android=android)
