# Custom Operator Support

LuxiInfer exports DeltaNet and causal attention operators to Qualcomm HTP using a shared QNN
package named `DeltaNetOpPackage`. The name is also stored in exported PTEs. The examples below
run a DeltaNet recurrence on the CPU, then build the package that the Qwen exporter uses on Android.

## Prerequisites

Start in the repository root on x86-64 Linux. Set up the Python environment and build the ExecuTorch
QNN host adaptor first. The v1.5.0 toolchain uses QAIRT `2.51.200.261021`, Hexagon SDK `6.7.0.0`,
Hexagon Tools `21.0.04`, and Android NDK `r28c`. Both examples run without a phone or model weights.
[Setup in English](../README_EN.md#source-and-toolchains) · [中文环境配置](../README.md#source-and-toolchains)

## Run the DeltaNet reference on the CPU

Importing `deltanet` registers `torch.ops.qnn_custom_ops.deltanet_core`. It returns the attention
output and the updated recurrent state. This example starts with an empty state and processes one
token. The query and key select the first row of the state, so that row and the output both take
the value `[3, 4]`. [PyTorch implementation](deltanet.py)

```bash
python - <<'PY'
import torch
from executorch.examples.qualcomm.custom_op import deltanet

query = torch.tensor([[[[1.0, 0.0]]]])
key = query
value = torch.tensor([[[[3.0, 4.0]]]])
decay = torch.ones(1, 1, 1)
beta = torch.ones_like(decay)
state = torch.zeros(1, 1, 2, 2)

output, new_state = torch.ops.qnn_custom_ops.deltanet_core.default(
    query, key, value, decay, beta, state
)
torch.testing.assert_close(output, value)
torch.testing.assert_close(new_state, torch.tensor([[[[3.0, 4.0], [0.0, 0.0]]]]))
print(output.flatten().tolist())
PY
```

## Build and register the QNN package

Choose `SM8750` for HTP v79 or `SM8850` for HTP v81. The following command calls the same build
and registration function as the dense model exporter. It selects the DeltaNet recurrent operator
and `AttentionValid`, then prints their QNN names and the two libraries to deploy to the phone.
[Exporter setup](../oss_scripts/llama/gdn.py) · [Package build rules](htp_op_package/Makefile)

```bash
export SOC=SM8750
python - <<'PY'
import os
from executorch.examples.qualcomm.oss_scripts.llama.gdn import (
    DEFAULT_OP_PACKAGE_DIR,
    Qwen35OpSelection,
    setup_gdn_op_package,
)

options, device_libraries = setup_gdn_op_package(
    os.environ["SOC"], DEFAULT_OP_PACKAGE_DIR, Qwen35OpSelection(attention_valid=True)
)
print(", ".join(sorted({op.qnn_op_type_name for op in options.op_package_infos})))
print(*device_libraries, sep="\n")
PY
```

The operator names should be `AttentionValid, DeltaNetCoreVtcm`. The build writes these files under
`examples/qualcomm/custom_op/deltanet_op_package_htp/DeltaNetOpPackage/build/`.

| Library relative to the build directory | Used by |
| --- | --- |
| `x86_64-linux-clang/libQnnDeltaNetOpPackage.so` | QNN on the host during model export |
| `aarch64-android/libQnnDeltaNetOpPackage.so` | The Android process loading the package |
| `hexagon-v79/libQnnDeltaNetOpPackage_HTP.so` or `hexagon-v81/libQnnDeltaNetOpPackage_HTP.so` | The selected phone’s HTP |

For a full model, the exporter selects the operators for the model configuration and target SoC.
Follow the Qwen3.5-0.8B example to export a PTE, deploy it with the matching libraries, and run a
prompt on the phone. [Android walkthrough](../README_EN.md#dense-export) · [中文导出与运行指南](../README.md#dense-export)

## How an operator reaches the HTP

| PyTorch operator | QNN definition and implementation | Export registration |
| --- | --- | --- |
| [deltanet_core](deltanet.py) returns the output and recurrent state | [DeltaNet XML](deltanet_op_package_htp/DeltaNetOpPackage/config/deltanet_op_package.xml) · [DeltaNet kernels](deltanet_op_package_htp/DeltaNetOpPackage/src/ops/DeltaNetQhpi.cpp) | [DeltaNetCore or DeltaNetCoreVtcm](deltanet_support/package.py) |
| [attention_valid](attention.py) returns one attention output | [Attention XML](attention_op_package_htp/AttentionOpPackage/config/attention_op_package.xml) · [Attention kernels](attention_op_package_htp/AttentionOpPackage/src/ops/Attention.cpp) | [AttentionValid](attention_support/package.py) |

When adding an operator, declare the tensor inputs and outputs with `torch.library`. For example,
`deltanet_core.out` writes the two results into caller-provided tensors. Keep the tensor order in
the PyTorch schema and XML in agreement with the inputs and outputs of the native kernel.
Register the kernel with the package and map the PyTorch target to the same QNN name in the
exporter. [Native operator list](htp_op_package/include/OpDefinitions.h) · [Package entry point](htp_op_package/src/OpPackageInterface.cpp) · [Export registration helper](htp_op_package/package.py)

For quantized models, `IOQuantConfig` maps input and output indices to quantization specifications.
DeltaNet has two outputs, so `annotate_deltanet_u16` specifies both and makes the updated state
share the input state’s encoding for the next token. [DeltaNet quantization](deltanet.py) · [Custom operator annotator](../../../backends/qualcomm/custom_op/annotator.py)
