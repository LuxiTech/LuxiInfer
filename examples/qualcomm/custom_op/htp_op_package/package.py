# This file is part of LuxiInfer.
# Copyright (c) 2026 深圳陆兮科技有限公司 (LuxiTech Co., Ltd.)
# SPDX-License-Identifier: LicenseRef-LuxiTech-NC
#
# See LICENSES/LicenseRef-LuxiTech-NC.txt for the full terms.
# Commercial use requires a separate written license: https://www.luxitech.cn/

"""Registration for the shared HTP operator bundle."""

from pathlib import Path

from executorch.backends.qualcomm.serialization.qc_schema import (
    QnnExecuTorchOpPackageInfo,
    QnnExecuTorchOpPackageOptions,
    QnnExecuTorchOpPackagePlatform,
    QnnExecuTorchOpPackageTarget,
)


def op_package(host, device, operators, *, android=None):
    locations = (
        (
            str(Path(host).resolve()),
            QnnExecuTorchOpPackageTarget.CPU,
            QnnExecuTorchOpPackagePlatform.X86_64,
        ),
        (
            device,
            QnnExecuTorchOpPackageTarget.HTP,
            QnnExecuTorchOpPackagePlatform.AARCH64_ANDROID,
        ),
    )
    if android is not None:
        locations += (
            (
                android,
                QnnExecuTorchOpPackageTarget.CPU,
                QnnExecuTorchOpPackagePlatform.AARCH64_ANDROID,
            ),
        )
    return QnnExecuTorchOpPackageOptions(
        op_package_infos=[
            QnnExecuTorchOpPackageInfo(
                op_package_name="DeltaNetOpPackage",
                interface_provider="DeltaNetOpPackageInterfaceProvider",
                custom_op_name=str(operator),
                qnn_op_type_name=name,
                op_package_path=path,
                target=target,
                platform=platform,
            )
            for operator, name in operators
            for path, target, platform in locations
        ]
    )
