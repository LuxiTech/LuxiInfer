# This file is part of LuxiInfer.
# Copyright (c) 2026 深圳陆兮科技有限公司 (LuxiTech Co., Ltd.)
# SPDX-License-Identifier: LicenseRef-LuxiTech-NC
#
# See LICENSES/LicenseRef-LuxiTech-NC.txt for the full terms.
# Commercial use requires a separate written license: https://www.luxitech.cn/

"""Select QNN registrations from the operators in the calibrated layer graphs."""

from executorch.backends.qualcomm.serialization.qc_schema import (
    QnnExecuTorchOpPackageOptions,
    QnnExecuTorchOpPackagePlatform as Platform,
    QnnExecuTorchOpPackageTarget as Target,
)


def operator_catalog(host, device, state_vtcm, extra_packages=()):
    from executorch.examples.qualcomm.custom_op.attention_support.package import (
        attention_package,
    )
    from executorch.examples.qualcomm.custom_op.deltanet_support.chunk import (
        chunk_package,
    )
    from executorch.examples.qualcomm.custom_op.deltanet_support.package import (
        deltanet_package,
    )

    catalog = {}
    for package in (
        deltanet_package(host, device, state_vtcm=state_vtcm),
        chunk_package(host, device),
        attention_package(host, device),
        *extra_packages,
    ):
        by_operator = {}
        for info in package.op_package_infos:
            by_operator.setdefault(info.custom_op_name, []).append(info)
        for target, entries in by_operator.items():
            if target in catalog:
                raise ValueError(f"Conflicting QNN operator registrations for {target}")
            identities = {
                (i.op_package_name, i.interface_provider, i.qnn_op_type_name)
                for i in entries
            }
            if len(identities) != 1 or not all(next(iter(identities))):
                raise ValueError(f"Inconsistent QNN operator registration for {target}")
            locations = {(i.platform, i.target) for i in entries}
            required = {
                (Platform.X86_64, Target.CPU),
                (Platform.AARCH64_ANDROID, Target.HTP),
            }
            if (
                not required.issubset(locations)
                or len(locations) != len(entries)
                or any(
                    not i.op_package_path
                    or i.platform == Platform.UNKNOWN
                    or i.target == Target.UNKNOWN
                    for i in entries
                )
            ):
                raise ValueError(
                    f"{target} requires distinct host CPU and Android HTP registrations"
                )
            catalog[target] = entries
    return catalog


def graph_operators(graphs, catalog):
    targets = {
        str(node.target)
        for graph in graphs
        for node in graph.nodes
        if node.op == "call_function"
    }
    missing = sorted(
        op for op in targets - catalog.keys() if op.startswith("qnn_custom_ops.")
    )
    if missing:
        raise ValueError(f"Missing QNN operator registrations: {', '.join(missing)}")
    return frozenset(targets.intersection(catalog))


def capture_methods(methods, catalog):
    import torch

    captured = {
        name: (torch.export.export(module, inputs, strict=True), inputs)
        for name, (module, inputs) in methods.items()
    }
    graphs = (
        submodule.graph
        for program, _ in captured.values()
        for submodule in program.graph_module.modules()
        if isinstance(submodule, torch.fx.GraphModule)
    )
    return captured, graph_operators(graphs, catalog)


def group_op_package(layers, catalog):
    required = sorted(set().union(*(layer.operators for layer in layers.values())))
    options = QnnExecuTorchOpPackageOptions(
        op_package_infos=[info for operator in required for info in catalog[operator]]
    )
    host_providers = {}
    for info in options.op_package_infos:
        if info.platform == Platform.X86_64:
            provider = host_providers.setdefault(
                info.op_package_path, info.interface_provider
            )
            if provider != info.interface_provider:
                raise ValueError(
                    f"QNN host library {info.op_package_path} has conflicting providers"
                )
    operators = {}
    for target in required:
        info = catalog[target][0]
        operators[target] = {
            "package": info.op_package_name,
            "provider": info.interface_provider,
            "op_type": info.qnn_op_type_name,
        }
    return options, operators
