# LuxiInfer 在 Qualcomm Android 手机上的使用指南

**简体中文** · [English](README_EN.md)

本指南使用 LuxiInfer v1.5.0 源码，在 x86-64 Linux 主机上构建导出工具和 Android runner，分别为 SM8750（HTP v79）或 SM8850（HTP v81）导出 16K 模型。下面以 Qwen3.5-0.8B 和 Qwen3.6-35B-A3B 演示从公开权重到真机对话的完整流程。已有预编译模型时，可直接查看 AAR 接入示例。[双机实测](../../README.md#performance) · [Android 应用接入](#android-aar)

<a id="source-and-toolchains"></a>

## 获取源码和工具链

在 x86-64 Linux 主机上准备 Git、GCC/G++ 13、Clang、Make、Ninja、Python 3.11（含开发头文件和 venv）及 Android Platform Tools 的 `adb`。例如，Ubuntu 24.04 可用 `sudo apt install git build-essential clang ninja-build pkg-config zstd adb` 安装系统工具。克隆 v1.5.0 标签对应的源码。已有该版本工作区时，直接从仓库根目录执行 `git submodule update` 及后续命令。`LUXI_WORK` 用来存放权重和导出产物。

```bash
git clone --branch v1.5.0 https://github.com/LuxiTech/LuxiInfer.git executorch
cd executorch
git submodule update --init --recursive
export EXECUTORCH_ROOT="$PWD"
export LUXI_WORK="$HOME/luxiinfer-work"
```

| 组件 | LuxiTech 测试版本 | 用途 |
| --- | --- | --- |
| ExecuTorch | 1.5.0，上游提交 `f7140a46ff38` | 导出器和 Android 运行时 |
| Qualcomm AI Runtime（QAIRT / QNN SDK） | `2.51.200.261021`，测试安装为 Premium 版 | 主机编图和手机端 HTP 运行库，二者使用同一 SDK。 [Qualcomm AI Engine Direct](https://www.qualcomm.com/developer/software/qualcomm-ai-engine-direct-sdk) · [Qualcomm Software Center](https://softwarecenter.qualcomm.com/) |
| Hexagon SDK / Hexagon Tools | `6.7.0.0` / `21.0.04` | 编译 SM8750 的 v79 和 SM8850 的 v81 DSP 算子。 [Hexagon SDK](https://www.qualcomm.com/developer/software/hexagon-npu-sdk) |
| Android NDK | `r28c`（`28.2.13676358`），目标 ABI 为 `arm64-v8a` | 交叉编译 runner 和 Android 原生库。 [NDK r28c 下载](https://github.com/android/ndk/releases/tag/r28c) |

从供应方取得上述工具链并解压。将下列三个安装根目录替换为本机路径。`HEXAGON_TOOLS_ROOT` 应指向直接包含 `bin/hexagon-clang++` 的那一级。QNN SDK 需要包含目标 SoC 的 HTP stub 和 DSP skel。

```bash
export QNN_SDK_ROOT=/path/to/qairt/2.51.200.261021
export HEXAGON_SDK_ROOT=/path/to/hexagon/6.7.0.0
export ANDROID_NDK_ROOT=/path/to/android-ndk-r28c
export HEXAGON_TOOLS_ROOT="$HEXAGON_SDK_ROOT/tools/HEXAGON_Tools/21.0.04/Tools"
export LD_LIBRARY_PATH="$QNN_SDK_ROOT/lib/x86_64-linux-clang:$HEXAGON_TOOLS_ROOT/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PATH="$QNN_SDK_ROOT/bin/x86_64-linux-clang:$PATH"

grep -E '^(version|build_id):' "$QNN_SDK_ROOT/sdk.yaml"
grep Pkg.Revision "$ANDROID_NDK_ROOT/source.properties"
"$HEXAGON_TOOLS_ROOT/bin/hexagon-clang++" --version
```

## 配置 Python 并编译

从仓库根目录执行以下命令，使用测试模型的 Python 组合，并从本次克隆加载 ExecuTorch。如果系统缺少 Python 3.11，可以用 `conda create -n luxiinfer python=3.11` 和 `conda activate luxiinfer` 代替开头两行。PyTorch 命令选择 CUDA 12.8 的 Linux wheel。量化可以在主机 CPU 上进行，MoE 导出器会自动选择可用的 CUDA 设备。[PyTorch 安装包](https://pytorch.org/get-started/previous-versions/)

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install torch==2.9.1 torchvision==0.24.1 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements-dev.txt -r backends/qualcomm/requirements.txt
python -m pip install torchao==0.15.0 transformers==5.8.1 datasets==3.6.0 lm-eval==0.4.9.2 \
  'torchtune @ git+https://github.com/pytorch/torchtune.git@6f2aa7254458145f99d7004cbd6ebc8e53a06404' \
  flatbuffers ruamel.yaml hydra-core qwen-vl-utils safetensors pillow pybind11
python -m pip install --no-build-isolation ./extension/llm/tokenizers

export PYTHONPATH="$EXECUTORCH_ROOT/src:$EXECUTORCH_ROOT${PYTHONPATH:+:$PYTHONPATH}"
export PYTHON_EXECUTABLE="$(command -v python)"
bash backends/qualcomm/scripts/build.sh --release --job_number 8
export LD_LIBRARY_PATH="$EXECUTORCH_ROOT/build-x86/lib:$LD_LIBRARY_PATH"
export FLATC_EXECUTABLE="$EXECUTORCH_ROOT/build-x86/third-party/flatc_ep/bin/flatc"
export PATH="$(dirname "$FLATC_EXECUTABLE"):$PATH"

python -c 'from executorch.backends.qualcomm.python import PyQnnManagerAdaptor as q; print(q.__file__)'
test -x build-android/examples/qualcomm/oss_scripts/llama/qnn_multimodal_runner
```

`build-x86/` 提供主机工具，`build-android/` 提供 Android 库和 runner。Dense 导出器会按目标编译自定义算子。手机开启 USB 调试并授权后，选择与设备匹配的 SoC。下例选择 SM8850，SM8750 用户在同一处改成 `SM8750`，分别导出各自的模型。

```bash
adb devices -l
export ANDROID_SERIAL="$(adb get-serialno)"  # 连接多台时，改填上面列出的目标序列号
export SOC=SM8850
adb -s "$ANDROID_SERIAL" shell getprop ro.soc.model
```

下载模型权重前，可以先在主机上为目标芯片编译一个加法模型。成功后，输出目录中应有 `add.pte` 和用于性能分析的 `etrecord.bin`。

```bash
mkdir -p "$LUXI_WORK/check/$SOC"
python -m executorch.examples.qualcomm.scripts.export_example \
  -m add --soc "$SOC" -g -f "$LUXI_WORK/check/$SOC/"
```

<a id="dense-export"></a>

## 导出并运行 Qwen3.5-0.8B（Dense）

从模型发布方下载完整的 Hugging Face 检查点。示例用仓库里的图文对话及其配图校准视觉分支，并从 WikiText-2 训练集取 16 段文本校准语言分支。首次获取模型和训练集需联网。导出期间保持目标手机在线，导出器会在该设备的 HTP 上生成门控查找表。下例将输入和生成合计的容量设为 16,384 token，每个预填充分块处理 128 个 token。省略 `--max_context_len` 时，Qwen3.5 导出器会自动为最后一个分块预留 128 个位置。[Qwen3.5-0.8B 权重](https://huggingface.co/Qwen/Qwen3.5-0.8B)

```bash
export DENSE_MODEL="$LUXI_WORK/models/Qwen3.5-0.8B"
export DENSE_OUT="$LUXI_WORK/artifacts/$SOC/Qwen3.5-0.8B"
mkdir -p "$DENSE_OUT"
hf download Qwen/Qwen3.5-0.8B --local-dir "$DENSE_MODEL"

python - <<'PY'
import json
import os
from pathlib import Path

samples = Path("examples/qualcomm/oss_scripts/llama/assets/samples")
sample = json.loads((samples / "vision.json").read_text())[0]
sample["files"] = [str((samples / "images/Statue-of-Liberty-Island-New-York-Bay.png").resolve())]
out = Path(os.environ["DENSE_OUT"]) / "vision-calibration.json"
out.write_text(json.dumps([sample]), encoding="utf-8")
PY

DENSE_ARGS=(--decoder_model qwen3_5-0_8b --source_safetensors "$DENSE_MODEL"
  --soc_model "$SOC" --device "$ANDROID_SERIAL" --model_mode hybrid --prefill_ar_len 128 --max_seq_len 16384
  --prompt "用一句话解释什么是神经网络。")
python -m executorch.examples.qualcomm.oss_scripts.llama.llama "${DENSE_ARGS[@]}" \
  --artifact "$DENSE_OUT" --weight_quant_method gptq --embedding-quantize 4,32 \
  --calib_samples "$DENSE_OUT/vision-calibration.json" \
  --calib_text_datasets wikitext-2 --calib_text_samples 16 --compile_only
```

成功后，目录中应有 `hybrid_llama_qnn.pte`（解码器）、`tok_embedding_qnn.pte`（词嵌入）和 `vision_encoder_qnn.pte`（视觉编码器）。在同一终端执行下列命令，`--pre_gen_pte` 接收这组文件所在的**目录**。脚本通过 ADB 部署并打印回答和分轮统计。

```bash
python -m executorch.examples.qualcomm.oss_scripts.llama.llama "${DENSE_ARGS[@]}" \
  --pre_gen_pte "$DENSE_OUT" --artifact "$DENSE_OUT/run" \
  --build_folder "$EXECUTORCH_ROOT/build-android" --temperature 0
```

每轮的 token 数和时间戳写入 `$DENSE_OUT/run/outputs/turn_stats.jsonl`。切换模型时一并替换检查点、`--decoder_model` 和输出目录。Qwen3-1.7B 是纯文本模型，校准数据只需传 `--calib_text_datasets wikitext-2 --calib_text_samples 16`。省略 `--weight_quant_method` 会在这两款 SoC 的在线注意力路径上选用 RTN，产物为 `hybrid_llama_qnn.pte`。

| 权重 | `--decoder_model` | 校准输入 |
| --- | --- | --- |
| [Qwen3-1.7B](https://huggingface.co/Qwen/Qwen3-1.7B) | `qwen3-1_7b` | 文本 |
| [Qwen3.5-0.8B](https://huggingface.co/Qwen/Qwen3.5-0.8B) | `qwen3_5-0_8b` | 图文，可补充纯文本 |
| [Qwen3.5-2B](https://huggingface.co/Qwen/Qwen3.5-2B) | `qwen3_5-2b` | 图文，可补充纯文本 |

<a id="moe-export"></a>

## 导出并运行 Qwen3.6-35B-A3B（MoE）

MoE 有独立的导出器和 runner。下面从 safetensors 导出 16K 上下文、每层 64 个专家槽的文本模型。导出时保持目标手机在线，流程要在对应 HTP 上捕获共享权重布局，并在输出目录的 `build/` 下编译配套 runner。请为原始权重、量化中间文件和模型包预留磁盘空间。[Qwen3.6-35B-A3B 权重](https://huggingface.co/Qwen/Qwen3.6-35B-A3B)

```bash
export MOE_MODEL="$LUXI_WORK/models/Qwen3.6-35B-A3B"
export MOE_OUT="$LUXI_WORK/artifacts/$SOC/Qwen3.6-35B-A3B"
export CORPUS="$LUXI_WORK/artifacts/wikitext-2-train.jsonl"
mkdir -p "$MOE_OUT"
hf download Qwen/Qwen3.6-35B-A3B --local-dir "$MOE_MODEL"
python - <<'PY'
import os
from datasets import load_dataset

train = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="train")
train.select_columns(["text"]).to_json(os.environ["CORPUS"], force_ascii=False)
PY

MOE_ARGS=(--model "$MOE_MODEL" --output "$MOE_OUT" --source safetensors
  --soc-model "$SOC" --device "$ANDROID_SERIAL" --build_folder "$EXECUTORCH_ROOT/build-android"
  --components text --corpus "$CORPUS" --max-seq-len 16384 --cache-experts 64)
python -m executorch.examples.qualcomm.oss_scripts.moe.moe "${MOE_ARGS[@]}" --check
python -m executorch.examples.qualcomm.oss_scripts.moe.moe "${MOE_ARGS[@]}"
export MOE_PTE="$MOE_OUT/model.pte"
export MOE_RUNNER="$MOE_OUT/build"
```

预检通过时打印 `EXPORT_PREREQUISITES_OK`。要一起导出视觉编码器，可将组件改为 `--components text vision` 并添加 `--calib-image-dataset coco128`，使用单独的输出目录。自备文本校准集时，`--corpus` 接收每行含 `text` 字段的 JSONL，样本长度需满足导出器的分段取样要求。[校准取样代码](oss_scripts/moe/quantize/prepare_safetensors.py)

导出后的 `$MOE_OUT/model.pte` 是一个完整模型包。`plans/` 保存 Prefill 和 Decode 的执行计划，`shared-model/` 保存 QNN 图和共享权重，`banks/` 与 `indices/` 保存各层的 2 位专家权重和索引。包里还包含词嵌入、分词器和模型配置。启用视觉时，`vision/` 会额外包含视觉编码器。[模型打包清单](oss_scripts/moe/model/resources.py)

**已有 MoE 模型包时**，可跳过权重下载和量化。在完成通用 Android 构建后，用下面三行选择为目标 SoC 导出的 PTE，并编译配套 runner。刚刚完成完整导出的读者可直接进行下一段设备部署。

```bash
export MOE_PTE=/path/to/model.pte
export MOE_RUNNER="$EXECUTORCH_ROOT/build/moe/$SOC"
MOE_SOC_MODEL="$SOC" MOE_BUILD_DIR="$MOE_RUNNER" bash examples/qualcomm/oss_scripts/moe/build.sh
```

在目标手机上部署与模型匹配的 QNN 运行库，再启动首轮对话。完整导出会在参与导出的手机上预置这些库，`sdk_runtime` 会按需同步，也可用于另一台同型号手机。

```bash
export MOE_REMOTE_SDK=/data/local/tmp/qwen35-moe-export/qnn-runtime
python -m executorch.examples.qualcomm.oss_scripts.moe.inference.sdk_runtime \
  --sdk "$QNN_SDK_ROOT" --soc-model "$SOC" --device "$ANDROID_SERIAL" \
  --remote "$MOE_REMOTE_SDK" --manifest "$LUXI_WORK/$SOC-qnn-runtime.json"
python -m executorch.examples.qualcomm.oss_scripts.moe.run_chat \
  --weights-path "$MOE_PTE" --build-dir "$MOE_RUNNER" --runtime-device-dir "$MOE_REMOTE_SDK" \
  --device "$ANDROID_SERIAL" --output "$LUXI_WORK/runs/$SOC" \
  --prompt "用一句话解释什么是神经网络。" --max-new-tokens 64 --no-interactive
```

终端会打印回答和本轮结果目录。将 `--no-interactive` 改为 `--interactive` 可继续多轮对话。只查看包内配置可运行 `python -m executorch.examples.qualcomm.oss_scripts.moe.run_chat --weights-path "$MOE_PTE" --print-config`。

<a id="android-aar"></a>

## 在 Android 应用中使用 AAR

把双芯片 release AAR 放在应用模块的 `libs/` 目录。SM8750 和 SM8850 使用同一份 APK。Native 层通过通用的 `libQnnHtp.so` 调用 `QnnDevice_getPlatformInfo()`，从同一条设备记录读取 `arch` 和 `socModel`。`arch` 决定使用哪一版 Stub、Skel 和算子库，`socModel` 用于定位和校验模型。JNI 和 CLI 调用同一份 Native 实现，每个进程在首次查询成功后复用结果。直接引用本地 AAR 时，在应用模块的 `build.gradle` 声明依赖，并让安装器将原生库解压到应用目录，供 QNN 和 FastRPC 访问。

```groovy
android {
    defaultConfig {
        ndk { abiFilters 'arm64-v8a' }
    }
    packaging {
        jniLibs {
            useLegacyPackaging = true
            keepDebugSymbols += ['**/libQnn*.so', '**/libet_qnnop*.so']
        }
    }
}

dependencies {
    implementation files('libs/LuxiInfer-1.5.0-sm8750-sm8850-release.aar')
    implementation 'com.facebook.fbjni:fbjni:0.7.0'
    implementation 'com.facebook.soloader:nativeloader:0.10.5'
    implementation 'org.jetbrains.kotlin:kotlin-stdlib:1.9.23'
    implementation 'androidx.core:core-ktx:1.13.1'
}
```

应用可在下载前调用 `QnnRuntime.detect()`，根据 `socModel` 选择模型导出版本，将文件保存在应用选择的目录。`htpArch` 是 QNN 报告的 HTP 架构，`androidAbi` 是当前进程的 ABI，`runtimeVersion` 是 ExecuTorch 构建版本。未识别的芯片返回 `socModel = "unknown"`，探测不到架构时 `htpArch` 为空。

| 模型类型 | 放入对应模型目录的文件 | 推理入口 |
| --- | --- | --- |
| Qwen3.5-0.8B、2B | `hybrid_llama_qnn.pte`、`tok_embedding_qnn.pte`、`vision_encoder_qnn.pte`、`tokenizer.json` | `Qwen35DenseModule` |
| Qwen3.6-35B-A3B | `model.pte`，或保留相对符号链接的完整解包目录 | `Qwen35MoeModule` |

在后台线程将已下载的模型目录交给推理模块。下面假设 Qwen3.5 的四个文件已保存在 `<filesDir>/model/`。

```java
import java.io.File;
import org.pytorch.executorch.extension.llm.QnnRuntime;
import org.pytorch.executorch.extension.llm.Qwen35DenseModule;

// 下载前调用。用 socModel 选取本机的模型包。
QnnRuntime.DeviceInfo device = QnnRuntime.detect();
android.util.Log.i("LuxiInfer", device.socModel + " / " + device.htpArch);
// 以下代码在文件下载完毕后运行。
String directory = new File(context.getFilesDir(), "model").getAbsolutePath();
String libs = context.getApplicationInfo().nativeLibraryDir;
Qwen35DenseModule.Config config = new Qwen35DenseModule.Config(directory, libs);
config.contextLength = 0; // 使用模型的逻辑容量，16K 模型为 16,384 token。
try (Qwen35DenseModule model = new Qwen35DenseModule(config)) {
    StringBuilder answer = new StringBuilder();
    model.generate("What is 2 plus 3?", 64, 0f, false, answer::append);
    android.util.Log.i("LuxiInfer", answer.toString());
}
```

Qwen3.5 的 `contextLength` 默认为 0，会从 PTE 读取容量。也可显式设置为 2 到模型逻辑容量之间的 token 数。对于单文件 MoE 模型，将 `new Qwen35MoeModule.Config(modelPte, context.getCacheDir().getAbsolutePath(), libs)` 传给 `Qwen35MoeModule`，其中 `modelPte` 是下载的 PTE 文件路径。MoE 的 `contextLength` 保留 0 时使用模型包配置。纯文本会话可设 `enableVision = false`。单文件 PTE 首次打开时会解包，后续复用缓存。模型和缓存同时放在手机上时，需为两份数据及 1 GiB 解包预留空间。

Android C++ 调用方链接 `qnn_executorch_backend` 后也可读取设备信息。[Native 接口](../../backends/qualcomm/runtime/QnnDevice.h)

```cpp
#include <executorch/backends/qualcomm/runtime/QnnDevice.h>

using namespace executorch::backends::qnn;
const auto& device = DeviceProbe::detect();
```

原生 CLI 还支持 `<模型根目录>/<SoC>/<模型名>/` 布局。在手机上，Dense 和纯文本 runner 用 `--device_info` 查看探测结果，在原推理命令中加 `--model_store <模型根目录> --model_id <模型名> --op_package_dir <运行库目录>` 即可自动选取 PTE。MoE runner 对应的参数是 `--device-info` 和 `--model-store <模型根目录> --model-id <模型名> --library-directory <运行库目录>`。

手动部署 MoE CLI 时，将构建目录中的 `libqnn_executorch_backend.so` 随 runner 一起部署，`run_chat` 会自动完成这一步。启动 CLI 前将运行库目录加入 `LD_LIBRARY_PATH` 和 `ADSP_LIBRARY_PATH`。SDK 在 Android 端加载匹配的 Stub，并通过 FastRPC 在 DSP 侧加载 Skel。

<details>
<summary>ExecuTorch 通用 QNN 示例（English）</summary>

## ExecuTorch QNN Backend examples

This directory contains examples for some AI models.

The repository license covers the upstream ExecuTorch examples and the
LuxiInfer source files marked with `LicenseRef-LuxiTech-NC`. [License](../../LICENSE)

We have separated the example scripts into the following subfolders, please refer to [README.md](../../backends/qualcomm/README.md) for the example scripts' directory structure:

1. executor_runner: This folder contains a general executor runner capable of running most of the models. As a rule of thumb, if a model does not have its own customized runner, execute the model using [executor_runner](executor_runner/qnn_executor_runner.cpp). On the other hand, if a model has its own runner, such as [llama](oss_scripts/llama/qnn_llama_runner.cpp), use the customized runner to execute the model. Customized runner should be located under the same folder as the model's python script.

2. oss_scripts: OSS stands for Open Source Software. This folder contains python scripts for open source models. Some models under this folder might also have their own customized runner.
   For example, [llama](oss_scripts/llama/qnn_llama_runner.cpp) contains not only the python scripts to prepare the model but also a customized runner for executing the model.

3. scripts: This folder contains scripts to build models provided by ExecuTorch.

4. util_scripts: This folder includes tutorial example scripts designed to showcase the utilities we've developed. For example, we provide a debugging tool [qnn_intermediate_debugger](./util_scripts/qnn_intermediate_debugger_demo.py) that allow users to compare the intermediate outputs of QNNs V.S. CPUs. By reviewing these scripts, we aim to help users smoothly integrate these utilities into their own projects.



Please check helper of each examples for detailed arguments.

Here are some general information and limitations.

## Prerequisite

Please finish tutorial [Setting up ExecuTorch](https://pytorch.org/executorch/main/getting-started-setup).

Please finish [setup QNN backend](../../docs/source/backends-qualcomm.md).

## Environment

Please set up `QNN_SDK_ROOT` environment variable.
Note that this version should be exactly same as building QNN backend.
Please check [setup](../../docs/source/backends-qualcomm.md).

Please set up `LD_LIBRARY_PATH` to `$QNN_SDK_ROOT/lib/x86_64-linux-clang`.
Or, you could put QNN libraries to default search path of the dynamic linker.

## Device

Please connect an Android phone to the workstation. We use `adb` to communicate with the device.

If the device is in a remote host, you might want to add `-H` to the `adb`
commands in the `SimpleADB` class inside [export_utils.py](../../backends/qualcomm/export_utils.py).

## Please use python xxx.py --help for information of each examples.

Some CLI examples here. Please adjust according to your environment. If you want to export the model without running it, please add `--compile_only` to the command.:

#### First switch to following folder
```bash
cd $EXECUTORCH_ROOT/examples/qualcomm/scripts
```

## Simple Examples to Verify the Backend is Working
```bash
python export_example.py -m add --soc SM8550 -g
```

It will generate a simple add model targeting for "SM8550". You can manually push the `add.pte` file to the device following https://pytorch.org/executorch/stable/build-run-qualcomm-ai-engine-direct-backend.html and run it with

```bash
./qnn_executor_runner --model_path add.pte
```

#### For MobileNet_v2
```bash
python mobilenet_v2.py --device <device_serial> --soc_model "SM8550" --build_folder path/to/build-android/ -d /path/to/imagenet-mini/val
```

#### For DeepLab_v3
```bash
python deeplab_v3.py --device <device_serial> --soc_model "SM8550" --build_folder path/to/build-android/ --download
```

## Model Structure
This section outlines the essential APIs and utilities provided to streamline the process of model conversion, deployment, and evaluation on Qualcomm hardware using ExecuTorch. The official APIs can be found under [export_utils.py](../../backends/qualcomm/export_utils.py)

1. `setup_common_args_and_variables()`:

   `setup_common_args_and_variables()` returns an `argparse.ArgumentParser`. This parser defines both required and optional arguments, which can later be passed into the ExecuTorch QNN API, `QnnConfig.load_config()`.

2. `QnnConfig.load_config()`:

   `QnnConfig.load_config` accepts either:
      1. An `argparse.ArgumentParser` created by `setup_common_args_and_variables()`
      2. A `.json` configuration file. A sample file is provided under [sample_config.json](./sample_config.json) for reference.

   This function returns a `QnnConfig`, which serves as an input to some of the key APIs that will be covered below: `build_executorch_binary()`, `SimpleADB`.

3. `build_executorch_binary()`:

   `build_executorch_binary` is a high-level API used to convert a PyTorch model into a Qualcomm-compatible .pte binary format. This function streamlines the process of quantization, transformation, optimization, and export, enabling users to efficiently deploy models on Qualcomm hardware.

4. `SimpleADB`:

   `SimpleADB` provides a simplified interface for interacting with Android devices. It allows users to execute ADB commands such as:
      1. Push necessary artifacts to device
      2. Execute the runner
      3. Pull the execution outputs/results


## Run Inference Using Shared Buffer
This section shows how to use shared buffer for input/output tensors in QNN ExecuTorch, usually graph inputs and outputs on shared memory to reduce huge tensor copying time from CPU to HTP. This feature can accelerate inference speed. Users need to do shared memory resource management by themselves. The key idea is to use `QnnExecuTorchAllocCustomMem` to allocate a large chunk of memory on the device, then use `QnnExecuTorchFreeCustomMem` to free it after inference.

### Run example scipts with shared buffer
You can specify `--shared_buffer` flag to run example scripts with shared buffer such as:
```
python mobilenet_v2.py --device <device_serial> --soc_model "SM8550" --build_folder path/to/build-android/ -d /path/to/imagenet-mini/val --shared_buffer
```

### Workflow of using shared memory
There are two ways to use shared buffer in QNN ExecuTorch:
1. Use ION buffer (1 tensor to 1 rpc mem)
    - For all I/O tensors, user call QnnExecuTorchAllocCustomMem to request n bytes RPC memory
    - For all I/O tensors, user create TensorImpl with the above memory address
    - Run inference with shared buffer
    - For all I/O tensors, user call QnnExecuTorchFreeCustomMem to free RPC memory
2. Use Custom Memory (many tensors to 1 rpc mem)
    - Call QnnExecuTorchAllocCustomMem to allocate a large RPC memory block capable of holding all I/O tensors
    - For all I/O tensors, create TensorImpl with a sufficient memory block derived from the base RPC memory address, then call QnnExecuTorchAddCustomMemTensorAddr to bind each tensor’s address to the base RPC memory.
    - Run inference with shared buffer
    - Call QnnExecuTorchFreeCustomMem to free RPC memory

## Additional Dependency
This example requires the following Python packages:
- pandas and scikit-learn: used in the mobilebert multi-class text classification example.
- graphviz (optional): used for visualizing QNN graphs during debugging.

Please install them by something like
```bash
pip install scikit-learn pandas graphviz
```

## Limitation

1. The upstream examples in this section were tested with QNN 2.37. The LuxiInfer Qwen toolchain is listed at the top of this guide.

2. The mobilebert example is on QNN HTP fp16, which is only supported by a limited
set of SoCs. Please check QNN documents for details.

3. The mobilebert example needs to train the last classifier layer a bit, so it takes
time to run.

4. [**Important**] Due to the numerical limits of FP16, other use cases leveraging mobileBert wouldn't
guarantee to work.

</details>
