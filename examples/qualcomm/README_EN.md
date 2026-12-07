# LuxiInfer on Qualcomm Android phones

[简体中文](README.md) · **English**

This guide takes Qwen3.5-0.8B and Qwen3.6-35B-A3B from public weights to a conversation on a phone. Use the v1.5.0 source on an x86-64 Linux host to build the exporter and Android runners. Export a separate 16K model for SM8750 (HTP v79) or SM8850 (HTP v81). If you already have a compiled model, go straight to the Android integration example. [On-device benchmarks](../../README_EN.md#performance) · [Use the AAR](#android-aar)

<a id="source-and-toolchains"></a>

## Get the source and toolchains

Install Git, GCC/G++ 13, Clang, Make, Ninja, Python 3.11 with development headers and venv, and `adb` from Android Platform Tools. On Ubuntu 24.04, you can install the system build tools with `sudo apt install git build-essential clang ninja-build pkg-config zstd adb`. Clone the v1.5.0 tag. If you already have that checkout, start at the submodule command in the repository root. The examples use `LUXI_WORK` for weights and exported models.

```bash
git clone --branch v1.5.0 https://github.com/LuxiTech/LuxiInfer.git executorch
cd executorch
git submodule update --init --recursive
export EXECUTORCH_ROOT="$PWD"
export LUXI_WORK="$HOME/luxiinfer-work"
```

| Component | Version tested by LuxiTech | Purpose |
| --- | --- | --- |
| ExecuTorch | 1.5.0, upstream commit `f7140a46ff38` | Exporter and Android runtime |
| Qualcomm AI Runtime (QAIRT / QNN SDK) | `2.51.200.261021`, Premium edition | Use the same SDK to compile graphs on the host and run them on the phone’s HTP. [Qualcomm AI Engine Direct](https://www.qualcomm.com/developer/software/qualcomm-ai-engine-direct-sdk) · [Qualcomm Software Center](https://softwarecenter.qualcomm.com/) |
| Hexagon SDK / Hexagon Tools | `6.7.0.0` / `21.0.04` | Build the v79 and v81 DSP operators for SM8750 and SM8850, respectively. [Hexagon SDK](https://www.qualcomm.com/developer/software/hexagon-npu-sdk) |
| Android NDK | `r28c` (`28.2.13676358`), targeting `arm64-v8a` | Cross-compile the Android runners and native libraries. [NDK r28c downloads](https://github.com/android/ndk/releases/tag/r28c) |

Get the toolchains from their vendors, unpack them, and replace the first three paths below with their installation directories. Set `HEXAGON_TOOLS_ROOT` to the directory that contains `bin/hexagon-clang++`. The QNN SDK must include the HTP stub and DSP skel for your target.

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

## Set up Python and build the runners

Run these commands from the repository root. They use the Python package versions tested for this release and load ExecuTorch from your checkout. If your host lacks Python 3.11, replace the first two lines with `conda create -n luxiinfer python=3.11` and `conda activate luxiinfer`. The PyTorch command installs the CUDA 12.8 Linux wheel. Quantization can run on the host CPU. The MoE exporter selects a CUDA device when one is available. [PyTorch distributions](https://pytorch.org/get-started/previous-versions/)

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

The build puts host tools in `build-x86/` and Android libraries and runners in `build-android/`. The dense exporter builds custom operators for the selected chipset. Enable USB debugging, authorize the host on the phone, and choose its SoC. The example uses SM8850. Set `SOC=SM8750` to export for SM8750.

```bash
adb devices -l
export ANDROID_SERIAL="$(adb get-serialno)"  # With multiple devices, set the target serial from the list above.
export SOC=SM8850
adb -s "$ANDROID_SERIAL" shell getprop ro.soc.model
```

Before downloading weights, compile a small addition model for your target. A successful export writes `add.pte` and the profiling file `etrecord.bin` to the output directory.

```bash
mkdir -p "$LUXI_WORK/check/$SOC"
python -m executorch.examples.qualcomm.scripts.export_example \
  -m add --soc "$SOC" -g -f "$LUXI_WORK/check/$SOC/"
```

<a id="dense-export"></a>

## Export and run Qwen3.5-0.8B (dense)

Download the complete model checkpoint from Hugging Face. The example calibrates the vision branch with the image and conversation supplied in the repository and the language branch with 16 text samples from the WikiText-2 training split. The first download requires internet access. Keep the phone connected during export so the exporter can generate the gating lookup table on its HTP. The example sets the combined input and generation capacity to 16,384 tokens with 128 tokens per prefill chunk. When you omit `--max_context_len`, the Qwen3.5 exporter reserves another 128 positions for the last chunk. [Qwen3.5-0.8B weights](https://huggingface.co/Qwen/Qwen3.5-0.8B)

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
  --prompt "Explain what a neural network is in one sentence.")
python -m executorch.examples.qualcomm.oss_scripts.llama.llama "${DENSE_ARGS[@]}" \
  --artifact "$DENSE_OUT" --weight_quant_method gptq --embedding-quantize 4,32 \
  --calib_samples "$DENSE_OUT/vision-calibration.json" \
  --calib_text_datasets wikitext-2 --calib_text_samples 16 --compile_only
```

The output contains `hybrid_llama_qnn.pte` (decoder), `tok_embedding_qnn.pte` (token embeddings), and `vision_encoder_qnn.pte` (vision encoder). In the same shell, pass the **directory containing the three files** to `--pre_gen_pte`. The script deploys over ADB and prints the response and per-turn statistics.

```bash
python -m executorch.examples.qualcomm.oss_scripts.llama.llama "${DENSE_ARGS[@]}" \
  --pre_gen_pte "$DENSE_OUT" --artifact "$DENSE_OUT/run" \
  --build_folder "$EXECUTORCH_ROOT/build-android" --temperature 0
```

Token counts and timestamps are written to `$DENSE_OUT/run/outputs/turn_stats.jsonl`. To switch models, change the checkpoint, the `--decoder_model` argument, and the output directory together. For the text-only Qwen3-1.7B, pass just `--calib_text_datasets wikitext-2 --calib_text_samples 16` for calibration. Omitting `--weight_quant_method` selects RTN for its online attention path on both target chipsets. The model artifact is `hybrid_llama_qnn.pte`.

| Weights | `--decoder_model` | Calibration input |
| --- | --- | --- |
| [Qwen3-1.7B](https://huggingface.co/Qwen/Qwen3-1.7B) | `qwen3-1_7b` | Text |
| [Qwen3.5-0.8B](https://huggingface.co/Qwen/Qwen3.5-0.8B) | `qwen3_5-0_8b` | Images and text, optionally supplemented with text-only samples |
| [Qwen3.5-2B](https://huggingface.co/Qwen/Qwen3.5-2B) | `qwen3_5-2b` | Images and text, optionally supplemented with text-only samples |

<a id="moe-export"></a>

## Export and run Qwen3.6-35B-A3B (MoE)

MoE uses its own exporter and runner. The following commands export a text model from safetensors with a 16K context and 64 expert cache slots per layer. Keep the target phone connected so the exporter can capture the shared weight layout on its HTP. The exporter builds the runner under `build/` in the output directory. Allow disk space for the original weights, the quantization intermediates, and the model package. [Qwen3.6-35B-A3B weights](https://huggingface.co/Qwen/Qwen3.6-35B-A3B)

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

A successful preflight check prints `EXPORT_PREREQUISITES_OK`. To include the vision encoder, use a separate output directory, select `--components text vision`, and add `--calib-image-dataset coco128`. For your own calibration corpus, pass a JSONL file with a `text` field on each line. Samples must be long enough for the exporter’s segment sampling. [Calibration sampler](oss_scripts/moe/quantize/prepare_safetensors.py)

The exported `$MOE_OUT/model.pte` is a complete model package. It contains prefill and decode execution plans in `plans/`, QNN graphs and shared weights in `shared-model/`, and per-layer 2-bit expert weights and their indices in `banks/` and `indices/`. It also includes the token embeddings, tokenizer, and model configuration. Packages built with vision support include the encoder under `vision/`. [Model package layout](oss_scripts/moe/model/resources.py)

**If you already have a MoE package**, finish the common Android build, select the PTE for your target SoC, and build the runner as shown below. If you just exported the model, the runner is ready and you can continue at the deployment step.

```bash
export MOE_PTE=/path/to/model.pte
export MOE_RUNNER="$EXECUTORCH_ROOT/build/moe/$SOC"
MOE_SOC_MODEL="$SOC" MOE_BUILD_DIR="$MOE_RUNNER" bash examples/qualcomm/oss_scripts/moe/build.sh
```

Deploy the matching QNN runtime and start a conversation. A full export stages the libraries on the phone used for export. The `sdk_runtime` command synchronizes them as needed and also works for another phone with the same chipset.

```bash
export MOE_REMOTE_SDK=/data/local/tmp/qwen35-moe-export/qnn-runtime
python -m executorch.examples.qualcomm.oss_scripts.moe.inference.sdk_runtime \
  --sdk "$QNN_SDK_ROOT" --soc-model "$SOC" --device "$ANDROID_SERIAL" \
  --remote "$MOE_REMOTE_SDK" --manifest "$LUXI_WORK/$SOC-qnn-runtime.json"
python -m executorch.examples.qualcomm.oss_scripts.moe.run_chat \
  --weights-path "$MOE_PTE" --build-dir "$MOE_RUNNER" --runtime-device-dir "$MOE_REMOTE_SDK" \
  --device "$ANDROID_SERIAL" --output "$LUXI_WORK/runs/$SOC" \
  --prompt "Explain what a neural network is in one sentence." --max-new-tokens 64 --no-interactive
```

The runner prints its response and the output directory for the turn. Switch to `--interactive` for a multi-turn conversation. To inspect just the package configuration, run `python -m executorch.examples.qualcomm.oss_scripts.moe.run_chat --weights-path "$MOE_PTE" --print-config`.

<a id="android-aar"></a>

## Use the AAR in an Android app

Place the dual-chipset release AAR in the app module’s `libs/` directory. Both chipsets use the same APK. The native runtime calls `QnnDevice_getPlatformInfo()` in `libQnnHtp.so` and reads `arch` and `socModel` from the same device record. The architecture selects the stub, skel, and operator libraries. The SoC identifies and validates the model package. JNI and CLI callers share the native implementation, which caches the first successful detection in each process. For a local AAR, declare the dependencies in the app module’s `build.gradle` and configure the installer to extract the native libraries where QNN and FastRPC can access them.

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

Before downloading a model, the app can call `QnnRuntime.detect()`, select the compiled model using `socModel`, and store it in a directory of its choice. `htpArch` is the architecture reported by QNN, `androidAbi` is the ABI of the current process, and `runtimeVersion` is the ExecuTorch build version. An unrecognized chipset produces `socModel = "unknown"`. The architecture string is empty if detection fails.

| Model | Files in the model directory | Inference API |
| --- | --- | --- |
| Qwen3.5-0.8B and 2B | `hybrid_llama_qnn.pte`, `tok_embedding_qnn.pte`, `vision_encoder_qnn.pte`, `tokenizer.json` | `Qwen35DenseModule` |
| Qwen3.6-35B-A3B | `model.pte`, or the complete unpacked directory with relative symlinks preserved | `Qwen35MoeModule` |

Open the downloaded model on a background thread. This example assumes that all four Qwen3.5 files are in `<filesDir>/model/`.

```java
import java.io.File;
import org.pytorch.executorch.extension.llm.QnnRuntime;
import org.pytorch.executorch.extension.llm.Qwen35DenseModule;

// Select the model package by socModel before downloading.
QnnRuntime.DeviceInfo device = QnnRuntime.detect();
android.util.Log.i("LuxiInfer", device.socModel + " / " + device.htpArch);
// Run the following after the model files have been downloaded.
String directory = new File(context.getFilesDir(), "model").getAbsolutePath();
String libs = context.getApplicationInfo().nativeLibraryDir;
Qwen35DenseModule.Config config = new Qwen35DenseModule.Config(directory, libs);
config.contextLength = 0; // Read the model capacity (16,384 tokens for a 16K model).
try (Qwen35DenseModule model = new Qwen35DenseModule(config)) {
    StringBuilder answer = new StringBuilder();
    model.generate("What is 2 plus 3?", 64, 0f, false, answer::append);
    android.util.Log.i("LuxiInfer", answer.toString());
}
```

Qwen3.5 defaults to `contextLength = 0`, which reads the capacity from the PTE. To override it, use a token count between 2 and the model’s logical capacity. For a single-file MoE package, pass `new Qwen35MoeModule.Config(modelPte, context.getCacheDir().getAbsolutePath(), libs)` to `Qwen35MoeModule`, where `modelPte` is the downloaded PTE path. Leave `contextLength` at 0 to use the package’s capacity. Set `enableVision = false` for a text-only session. The first load unpacks the PTE and later loads reuse the cache. When keeping both the PTE and its cache on the phone, allow space for both copies plus 1 GiB for unpacking.

Native Android C++ callers can link `qnn_executorch_backend` and query the same device information. [Native API](../../backends/qualcomm/runtime/QnnDevice.h)

```cpp
#include <executorch/backends/qualcomm/runtime/QnnDevice.h>

using namespace executorch::backends::qnn;
const auto& device = DeviceProbe::detect();
```

The CLI also supports a `<model-root>/<SoC>/<model-name>/` directory layout. On the phone, the dense and text runners accept `--device_info` to print the detected device. To select the PTE automatically, add `--model_store <model-root> --model_id <model-name> --op_package_dir <runtime-dir>` to the inference command. The MoE runner accepts `--device-info` and `--model-store <model-root> --model-id <model-name> --library-directory <runtime-dir>`.

For manual MoE CLI deployment, copy `libqnn_executorch_backend.so` from the build directory alongside the runner. The `run_chat` helper does this automatically. Add the runtime directory to `LD_LIBRARY_PATH` and `ADSP_LIBRARY_PATH` before starting the CLI. On Android, the SDK loads the matching stub and uses FastRPC to load the skel on the DSP. [Upstream ExecuTorch QNN examples](README.md#executorch-qnn-backend-examples)
