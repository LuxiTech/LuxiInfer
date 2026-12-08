<p align="center">
  <img src="assets/luxiinfer-banner.jpg" width="100%" alt="LuxiInfer — High-Performance On-Device AI" />
</p>

<h1 align="center">LuxiInfer</h1>

<div align="center">

**Efficient on-device AI inference for Dense and MoE models, with custom core operators, ultra-low-bit quantization, and dynamic expert scheduling to overcome mobile compute and storage bottlenecks.**

<sub>Initial focus: Android · Dense and MoE models · Local inference</sub>

![Current platform: Android](https://img.shields.io/badge/Current-Android-3DDC84.svg) ![Model architectures: Dense and MoE](https://img.shields.io/badge/Models-Dense%20%7C%20MoE-2563EB.svg) ![On-device inference](https://img.shields.io/badge/Inference-On--device-0D9488.svg)

[📰 Latest News](#news) · [🎬 Device Demos](#demo) · [🚀 Quick Start](#quick-start) · [⚡ Performance](#performance) · [🧩 Technical Overview](#technology) · [📄 Licensing](#license)

[简体中文](README.md) | **English**

</div>

<a id="features"></a>

**LuxiInfer** is LuxiTech’s high-performance on-device AI inference solution and application. Designed for large models of different architectures and scales, chip platforms, and device scenarios, it brings together model adaptation, operator optimization, low-bit quantization, storage management, and runtime scheduling to run more models efficiently across a wider range of devices.

The current phase focuses on Android phones, with initial adaptation and validation completed on Qualcomm mobile platforms. The Android app provides local inference and currently supports LuxiTech’s own LuxiLLM models, as well as Dense and MoE models from the Qwen series. These support text conversations, and selected models also support image understanding.

- 📱 **One-click downloads and offline inference:** The app is ready to use out of the box. Select and download a model to start a text conversation, or use a model with vision support for image understanding. Once the model is downloaded, the entire inference workflow can run locally on the phone without an internet connection, helping protect data privacy.
- ⚡ **Custom low-level operators make the most of the NPU:** In the current phase, LuxiInfer targets the Qualcomm Hexagon NPU and uses **custom operators** to optimize computation and data movement. This addresses frequent scheduling and memory-access overhead in hybrid-attention models running on general-purpose frameworks, substantially improving computational efficiency.
- 💾 **Coordinated compute and storage reduce resource overhead:** Depending on the model, LuxiInfer combines **low-bit quantization, dynamic caching, and asynchronous loading** to optimize weight storage, memory usage, and runtime scheduling, allowing models with large parameter counts to fit within mobile resource constraints.
- 🧠 **One solution for multiple model architectures:** The same inference solution supports both **Dense and MoE** architectures, enabling fast responses from 2B models as well as complex text question answering and image understanding with a 35B model running on a phone.

LuxiInfer will continue expanding support for model architectures, chip platforms, and runtime environments, developing more general on-device operators, quantization methods, and runtime solutions to bring high-performance local AI to more devices and use cases.

<a id="news"></a>

## 📰 Latest News

- 📦 **[2026-12-07]** **LuxiInfer v1.5.0** released, making the existing Qualcomm Snapdragon 8 Elite and Qualcomm Snapdragon 8 Elite Gen 5 support and 16K context implementation publicly available. A companion Android APK is included with this release. [Developer Guide](examples/qualcomm/README_EN.md) · [v1.5.0 Release and APK](../../releases/tag/v1.5.0)
- ⚡ **[2026-11-25]** **Model inference performance update.** In measurements with a 4K context, **Qwen3.5-2B** Prefill throughput increased from **1441.75 tokens/s** to **3543.25 tokens/s**, with Decode reaching **51.51 tokens/s**; **Qwen3.5-0.8B** reached **5410.83 tokens/s** for Prefill and **90.91 tokens/s** for Decode. [View Performance Data](#performance)
- 📱 **[2026-11-02]** **LuxiInfer-Android v1.0.0** released, supporting one-click model downloads and local inference on the phone’s NPU.
- 🚀 **[2026-10-23]** Completed mobile deployment of a **35B-A3B MoE** model. **Qwen3.6-35B-A3B MoE measurements** reached **470.661 tokens/s** for text-only Prefill and **14.262 tokens/s** for image-and-text Decode.
- ⚡ **[2026-10-20]** Completed **Dense** model acceleration. With a 4K context, **Qwen3.5-2B** reached **1441.75 tokens/s** for Prefill and **50.95 tokens/s** for Decode.

<a id="demo"></a>

## 🎬 Device Demos

The following demos showcase Dense and MoE models, represented by Qwen3.5-2B and Qwen3.6-35B-A3B.

*Test device: OnePlus 15 (16 GB RAM + 256 GB storage). MoE models achieve peak runtime memory usage as low as approximately **5 GB**.*

<table width="100%">
  <tr>
    <td width="50%" align="center" valign="top">
      <img src="assets/demo-dense-qwen3.5-2b-vision-npu.gif" width="90%" alt="Qwen3.5-2B Dense demo on a phone" />
      <br /><b>Dense · Qwen3.5-2B: Input Processing and Continuous Generation</b>
      <p><b>Prefill: 3792.00 tokens/s, Decode: 42.11 tokens/s</b></p>
    </td>
    <td width="50%" align="center" valign="top">
      <img src="assets/demo-moe-qwen3.6-35b-a3b-file-npu.gif" width="90%" alt="Qwen3.6-35B-A3B MoE demo on a phone" />
      <br /><b>MoE · Qwen3.6-35B-A3B: Local Large-Model Inference on a Phone</b>
      <p><b>Prefill: 461.98 tokens/s, Decode: 13.34 tokens/s</b></p>
    </td>
  </tr>
</table>
<a id="quick-start"></a>

## 🚀 Quick Start

<a id="supported"></a>

### 1. Devices and Models

The following four models are currently supported. Ensure that your phone has enough storage before downloading:

<table width="100%">
  <thead>
    <tr>
      <th width="21%"><div align="center">Model</div></th>
      <th width="18%"><div align="center">Parameters</div></th>
      <th width="24%"><div align="center">Capabilities</div></th>
      <th width="15%"><div align="center">Storage Required</div></th>
      <th width="22%"><div align="center">Supported Devices</div></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td align="center">LuxiLLM-1.7B</td>
      <td align="center">1.7B</td>
      <td align="center">Local text inference on a phone</td>
      <td align="center">Approx. 1.59 GB</td>
      <td align="center" valign="middle" rowspan="4"><div align="center">Android devices powered by Qualcomm<br>Snapdragon 8 Elite<br>or<br>Snapdragon 8 Elite<br>Gen 5</div></td>
    </tr>
    <tr>
      <td align="center">Qwen3.5-0.8B (Dense)</td>
      <td align="center">0.8B</td>
      <td align="center">On-device text chat and image understanding</td>
      <td align="center">Approx. 767 MB</td>
    </tr>
    <tr>
      <td align="center">Qwen3.5-2B (Dense)</td>
      <td align="center">2B</td>
      <td align="center">On-device text chat and image understanding</td>
      <td align="center">Approx. 1.8 GB</td>
    </tr>
    <tr>
      <td align="center">Qwen3.6-35B-A3B (MoE)</td>
      <td align="center">35B total / approx. 3B active</td>
      <td align="center">On-device text chat and image understanding</td>
      <td align="center">Approx. 10.9 GB</td>
    </tr>
  </tbody>
</table>


<a id="download"></a>

### 2. Download and Install

Visit the latest release page for the [**LuxiInfer Android App**](../../releases/latest), download the APK, then install and open it on your Android phone.

### 3. Load a Model and Start Chatting

- **Choose a model.** Open the app’s model library and select a model for your task.
- **Download and load.** Download the model package, then load the model once the download is complete.
- **Start a local conversation.** Enter text for question answering and streaming generation. Models with vision support also accept images.

An internet connection is required to download models. Once downloaded, inference runs locally on the phone and can be used offline.

<a id="performance"></a>

## ⚡ Performance

<a id="small-model-performance"></a>

### 🚀 Dense Model Benchmarks: Qwen3.5-0.8B / Qwen3-1.7B / Qwen3.5-2B

All three models were tested on **Qualcomm Snapdragon 8 Elite** and **Qualcomm Snapdragon 8 Elite Gen 5**.
In a **4K text-only scenario**, LuxiInfer achieves the following on **Qualcomm Snapdragon 8 Elite Gen 5**:

- **Qwen3.5-0.8B:** Prefill **5410.83 tokens/s**, Decode **90.91 tokens/s**.
- **Qwen3.5-2B:** Prefill **3543.25 tokens/s**, Decode **51.51 tokens/s**.
- **Qwen3-1.7B:** Prefill **1945.84 tokens/s**, Decode **43.24 tokens/s**.

The chart below shows measured LuxiInfer throughput on both chips at the **1K and 4K length settings**: **Decode (continuous generation)** on the left and **Prefill (input processing)** on the right. All values are in tok/s; higher is faster.

![LuxiInfer v1.5.0: Measured Prefill and Decode throughput for three Qwen Dense models on Snapdragon 8 Elite and Snapdragon 8 Elite Gen 5 at 1K and 4K length settings](assets/dense-throughput-zh.png)

*The Qwen3-1.7B figures are benchmark results. For devices supported by the current app, see the [Devices and Models](#supported) table.*

<details>
<summary>📦 v1.0.0 </summary>

### 🚀 Dense Model Benchmarks: Qwen3.5-0.8B / 2B

With a **4K context**, LuxiInfer achieves the following on **Qualcomm Snapdragon 8 Elite Gen 5**:

- **Qwen3.5-0.8B:** Prefill **1843.58 tokens/s**, Decode **90.33 tokens/s**.
- **Qwen3.5-2B:** Prefill **1441.75 tokens/s**, Decode **50.95 tokens/s**.

The chart below summarizes inference speeds for **Qwen3.5-0.8B / 2B** on **Qualcomm Snapdragon 8 Elite** and **Qualcomm Snapdragon 8 Elite Gen 5** with a **4K context**: **Decode (continuous generation)** on the left and **Prefill (input processing)** on the right. All values are in token/s; **higher is faster**. Blue represents LuxiInfer, and gray represents Qualcomm’s official reference (ai-hub-models). Each group shows measured speeds and their ratio.

![NPU inference performance comparison for Qwen3.5-0.8B / 2B on Qualcomm Snapdragon 8 Elite and Qualcomm Snapdragon 8 Elite Gen 5 with a 4K context: Prefill up to 2.17 times and Decode up to 2.35 times the reference throughput](<assets/qwen35-performance-chart-zh.png>)

Compared with Qualcomm’s official reference data, LuxiInfer achieves up to **2.17 times** the Prefill throughput (Qwen3.5-2B, Snapdragon 8 Elite) and **2.35 times** the Decode throughput (Qwen3.5-0.8B, Snapdragon 8 Elite Gen 5).

*The Snapdragon 8 Elite figures are benchmark results. For devices supported by the current app, see the [Devices and Models](#supported) table.*

</details>

### 🌟 In-House Model Benchmarks: LuxiLLM-1.7B

On **Qualcomm Snapdragon 8 Elite Gen 5**, LuxiLLM-1.7B reaches a measured NPU **Prefill** throughput of **3552.47 tokens/s** and **Decode** throughput of **56.21 tokens/s** with a **4K context**.

The chart below summarizes measurements on both chips at **1K–16K** length settings:

![Measured Decode and Prefill throughput for LuxiLLM-1.7B on Snapdragon 8 Elite and Snapdragon 8 Elite Gen 5 at length settings from 1K to 16K](assets/luxillm-throughput-zh.png)

LuxiLLM-1.7B scored **58.83 (CMMLU), 63.00 (GSM8K), 63.59 (HellaSwag), and 45.82 (ARC-Challenge)**, covering Chinese language understanding, math word problems, commonsense reasoning, and science question answering, respectively. Learn more on the [LuxiTech website](https://www.luxitech.cn/).

<details>
<summary>📦 v1.0.0 </summary>

### 🌟 In-House Model Benchmarks: LuxiLLM-1.7B

On **Qualcomm Snapdragon 8 Elite Gen 5**, LuxiLLM-1.7B reaches a measured NPU **Prefill** throughput of **2617.54 tokens/s** with a 4K input and **Decode** throughput of **44.66 tokens/s** with a 4K output. **KV Cache** usage is only **62.95 MiB** at the 4K setting.

The table below summarizes measurements at 1K–4K settings:

| Prefill Input Length | Prefill (tokens/s) | Decode Output Length | Decode (tokens/s) | KV Cache (MiB) |
| :---: | :---: | :---: | :---: | :---: |
| 1K | 2308.57 | 1K | 49.21 | 38.95 |
| 2K | 2503.93 | 2K | 47.44 | 46.95 |
| 3K | 2564.37 | 3K | 47.92 | 54.95 |
| 4K | 2617.54 | 4K | 44.66 | 62.95 |

LuxiLLM-1.7B scored **58.83 (CMMLU), 63.00 (GSM8K), 63.59 (HellaSwag), and 45.82 (ARC-Challenge)**, covering Chinese language understanding, math word problems, commonsense reasoning, and science question answering, respectively. Learn more on the [LuxiTech website](https://www.luxitech.cn/).

</details>

<a id="moe-performance"></a>

### 🧠 MoE Model Benchmarks: Qwen3.6-35B-A3B

LuxiInfer delivers high-performance on-device inference for a 35B MoE model **without lookahead expert scheduling or speculative decoding**:

- **Decode up to 14.262 tokens/s.** Supports continuous generation locally on the phone for text question answering and image-and-text interactions.
- **Prefill up to 470.661 tokens/s.** Input processing throughput exceeds 400 tokens/s, accelerating tasks with long inputs.

> 💾 **35B MoE with Low Memory Usage:** Qwen3.6-35B-A3B runs locally on a **Qualcomm Snapdragon 8 Elite Gen 5** phone equipped with **16 GB of RAM**, with peak runtime memory usage as low as **approximately 5 GB**.

#### 📊 1024 → 1024 Token Benchmarks

**Test platform: Qualcomm Snapdragon 8 Elite Gen 5; total context: 2048 tokens.** The following measurements cover text-only and image-and-text tasks under the same configuration, with 1024 input tokens and 1024 output tokens.

![Measured text-only and image-and-text throughput for Qwen3.6-35B-A3B on Snapdragon 8 Elite Gen 5, with 1024 input tokens and 1024 output tokens](assets/moe-input-types-throughput-zh.png)

*For image-and-text tasks, the time to the first response also includes image processing and vision encoding.*

<a id="technology"></a>

## 🧩 Technical Overview

LuxiInfer jointly optimizes model operators, quantization, storage, and runtime scheduling across model architectures and device platforms to provide efficient on-device inference for Dense and MoE models. The current version builds on ExecuTorch and Qualcomm’s native AI acceleration stack, with initial support for Android devices.

### 1. Hybrid Attention: Core Computation and Execution Optimization

Hybrid-attention models process sequence information through different computational modules, placing higher demands on operator efficiency, state management, and hardware execution on edge devices.

LuxiInfer combines custom operators with model execution optimizations tailored to hybrid-attention models, improving mobile inference efficiency through fused computation, state reuse, and hardware acceleration:

- **Operator implementation and computation fusion:** Fuse key computations and combine vectorization with parallel execution to reduce intermediate data movement and improve on-device computational efficiency.
- **State and memory-access optimization:** Reuse intermediate results and working states to reduce repeated computation and memory reads and writes.
- **Hardware acceleration and parallelism:** Optimize execution for the target platform’s hardware capabilities. The current implementation uses Hexagon vectorization and parallel execution to improve Prefill and Decode efficiency.

### 2. MoE Architecture: Expert Computation and Resource Scheduling Optimization

For MoE models with large parameter counts, storing and scheduling expert weights introduces additional deployment challenges. Although only a subset of experts is activated at each step, the full set of weights must still be stored on the device. **Resident memory usage, expert weight reads, and loading delays** become important factors in mobile inference performance.

For Qwen3.6-35B-A3B, LuxiInfer jointly optimizes expert computation, model storage, and resource management, focusing on:

- **2-bit expert quantization:** Compress expert weights to reduce model storage requirements and weight transfer overhead.
- **On-demand loading and dynamic caching:** Load and reuse expert weights as needed to reduce resident memory usage. Measurements show **82%** overlap between the experts selected by adjacent tokens in the same layer.
- **Prefill weight reuse:** Optimize expert weight reuse and batched computation to improve processing efficiency for long inputs.
- **Overlapping reads and computation during Decode:** Coordinate expert weight reads with model computation to reduce loading delays and improve continuous generation efficiency.
- **Resource sharing across phases:** Reuse expert caches and runtime states across Prefill and Decode to reduce repeated loading and resource overhead.

<a id="license"></a>

## 📄 Licensing

LuxiInfer is licensed by file and component. See the repository root for the full terms and copyright notices. [LICENSE](LICENSE) · [NOTICE](NOTICE)

- **ExecuTorch and third-party code.** ExecuTorch source code retains the BSD 3-Clause license. Files modified from upstream retain their original licenses and copyright notices. Other third-party components remain subject to their respective licenses. [Full ExecuTorch License](LICENSES/BSD-3-Clause.txt)
- **LuxiTech’s own code.** Copyright © 2026 LuxiTech Co., Ltd. The Source-Available Non-Commercial License applies to source files authored entirely by the company and bearing both the company’s copyright notice and `LicenseRef-LuxiTech-NC` in their file headers, as well as object code compiled from those files. These materials may be used, modified, and distributed for non-commercial purposes under the license terms. Redistribution must include the full license, preserve applicable notices, and identify substantial modifications. [English License Text](LICENSES/LicenseRef-LuxiTech-NC.txt) · [Chinese Reference Translation](LICENSES/LicenseRef-LuxiTech-NC.zh-CN.md)
- **Commercial licensing.** Commercial use of the LuxiTech materials described above, or modified works containing those materials, requires a separate written commercial license obtained in advance. This includes integration into commercial products, as well as internal evaluation, prototyping, or proof-of-concept work for commercial projects. [Contact LuxiTech for Commercial Licensing](https://www.luxitech.cn/)
- **Model weights.** Third-party model weights, including Qwen, are subject to their respective publishers’ licenses. LuxiLLM-1.7B is a closed-source model, provided for use through the companion AAR and precompiled models.

<a id="contact"></a>

## 🤝 Contact and Collaboration

Please use project Issues to report device compatibility, deployment problems, and performance measurements. Include your phone model / SoC, OS version, app / model version, key configuration settings, and runtime logs.

LuxiTech welcomes technical discussions and collaboration on model adaptation, deployment integration, and performance optimization for phones, edge devices, and local AI applications.

- Technical and business inquiries: [LuxiTech@luxitech.cn](mailto:LuxiTech@luxitech.cn)
- LuxiTech: [GitHub · LuxiTech](https://github.com/LuxiTech)
- Related project: [LuxiChat-App](https://github.com/LuxiTech/LuxiChat-App)

Thanks to the ExecuTorch, Qualcomm AI stack, and Qwen open-source model communities. See the corresponding releases for the sources, versions, and licensing information of models and third-party components.
