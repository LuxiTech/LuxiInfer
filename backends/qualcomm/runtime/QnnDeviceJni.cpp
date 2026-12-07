/*
 * This file is part of LuxiInfer.
 * Copyright (c) 2026 深圳陆兮科技有限公司 (LuxiTech Co., Ltd.)
 * SPDX-License-Identifier: LicenseRef-LuxiTech-NC
 *
 * See LICENSES/LicenseRef-LuxiTech-NC.txt for the full terms.
 * Commercial use requires a separate written license: https://www.luxitech.cn/
 */

#ifdef __ANDROID__
#include "QnnDevice.h"

#include <jni.h>
#include <filesystem>
#include <initializer_list>
#include <stdexcept>

namespace {
using namespace executorch::backends::qnn;

std::string path_string(JNIEnv* env, jstring value) {
  if (!value)
    throw std::invalid_argument("A path is required");
  std::u16string text(env->GetStringLength(value), u'\0');
  env->GetStringRegion(
      value, 0, text.size(), reinterpret_cast<jchar*>(text.data()));
  if (text.find(u'\0') != std::u16string::npos)
    throw std::invalid_argument("NUL in path");
  return std::filesystem::path(text).string();
}

jstring java_string(JNIEnv* env, const std::string& text) {
  const auto value = std::filesystem::path(text).u16string();
  return env->NewString(
      reinterpret_cast<const jchar*>(value.data()), value.size());
}

jobjectArray strings(JNIEnv* env, std::initializer_list<std::string> values) {
  auto type = env->FindClass("java/lang/String");
  if (!type)
    return nullptr;
  auto result = env->NewObjectArray(values.size(), type, nullptr);
  if (!result)
    return nullptr;
  jsize index = 0;
  for (const auto& value : values) {
    auto element = java_string(env, value);
    if (!element)
      return nullptr;
    env->SetObjectArrayElement(result, index++, element);
    env->DeleteLocalRef(element);
    if (env->ExceptionCheck())
      return nullptr;
  }
  return result;
}

void raise(JNIEnv* env, const std::exception& error) {
  if (!env->ExceptionCheck())
    env->ThrowNew(
        env->FindClass("java/lang/IllegalArgumentException"), error.what());
}
} // namespace

extern "C" JNIEXPORT jobjectArray JNICALL
Java_org_pytorch_executorch_extension_llm_QnnRuntime_detectNative(
    JNIEnv* env,
    jclass) {
  try {
    const auto& info = DeviceProbe::detect();
    return strings(
        env,
        {info.soc_model,
         info.htp_arch ? "v" + std::to_string(info.htp_arch) : "",
         info.android_abi,
         info.runtime_version});
  } catch (const std::exception& error) {
    raise(env, error);
    return nullptr;
  }
}

extern "C" JNIEXPORT jstring JNICALL
Java_org_pytorch_executorch_extension_llm_QnnRuntime_moeLibraryNative(
    JNIEnv* env,
    jclass,
    jstring directory) {
  try {
    const auto libraries = path_string(env, directory);
    return java_string(
        env,
        DeviceResolver::moe_library(DeviceProbe::detect(libraries), libraries));
  } catch (const std::exception& error) {
    raise(env, error);
    return nullptr;
  }
}
#endif // __ANDROID__
