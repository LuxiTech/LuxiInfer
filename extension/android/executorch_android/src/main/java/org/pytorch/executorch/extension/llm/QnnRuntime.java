/*
 * This file is part of LuxiInfer.
 * Copyright (c) 2026 深圳陆兮科技有限公司 (LuxiTech Co., Ltd.)
 * SPDX-License-Identifier: LicenseRef-LuxiTech-NC
 *
 * See LICENSES/LicenseRef-LuxiTech-NC.txt for the full terms.
 * Commercial use requires a separate written license: https://www.luxitech.cn/
 */

package org.pytorch.executorch.extension.llm;

/** Reports the Qualcomm device information used by this process. */
public final class QnnRuntime {
  static {
    System.loadLibrary("qnn_executorch_backend");
  }

  private QnnRuntime() {}

  public static final class DeviceInfo {
    public final String socModel, htpArch, androidAbi;
    /** Version of the ExecuTorch runtime used to build this library. */
    public final String runtimeVersion;

    private DeviceInfo(String[] fields) {
      socModel = fields[0];
      htpArch = fields[1];
      androidAbi = fields[2];
      runtimeVersion = fields[3];
    }
  }

  /** Queries the QNN HTP backend. Can be called before downloading a model. */
  public static DeviceInfo detect() {
    return new DeviceInfo(detectNative());
  }

  static native String moeLibraryNative(String nativeLibraryDirectory);
  private static native String[] detectNative();
}
