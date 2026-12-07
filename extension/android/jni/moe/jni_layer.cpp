/*
 * This file is part of LuxiInfer.
 * Copyright (c) 2026 深圳陆兮科技有限公司 (LuxiTech Co., Ltd.)
 * SPDX-License-Identifier: LicenseRef-LuxiTech-NC
 *
 * See LICENSES/LicenseRef-LuxiTech-NC.txt for the full terms.
 * Commercial use requires a separate written license: https://www.luxitech.cn/
 */

#include <executorch/examples/qualcomm/oss_scripts/moe/runner/infer_api.h>

#include <android/log.h>
#include <jni.h>
#include <cmath>
#include <memory>
#include <stdexcept>
#include <string>

namespace {
std::string utf8(JNIEnv* env, jstring value) {
  if (!value)
    throw std::invalid_argument("Null MoE string argument");
  const jsize size = env->GetStringLength(value);
  struct ReleaseChars {
    JNIEnv* env;
    jstring value;
    void operator()(const jchar* chars) const {
      env->ReleaseStringChars(value, chars);
    }
  };
  std::unique_ptr<const jchar, ReleaseChars> chars(
      env->GetStringChars(value, nullptr), ReleaseChars{env, value});
  const jchar* data = chars.get();
  if (!data)
    throw std::runtime_error("Cannot read Java string");
  std::string result;
  bool valid = true;
  for (jsize i = 0; i < size; ++i) {
    uint32_t c = data[i];
    if (c >= 0xd800 && c <= 0xdbff && i + 1 < size && data[i + 1] >= 0xdc00 &&
        data[i + 1] <= 0xdfff) {
      c = 0x10000 + ((c - 0xd800) << 10) + (data[++i] - 0xdc00);
    } else if ((c >= 0xd800 && c <= 0xdfff) || c == 0) {
      valid = false;
      break;
    }
    if (c < 0x80)
      result += char(c);
    else if (c < 0x800) {
      result += char(0xc0 | (c >> 6));
      result += char(0x80 | (c & 63));
    } else if (c < 0x10000) {
      result += char(0xe0 | (c >> 12));
      result += char(0x80 | ((c >> 6) & 63));
      result += char(0x80 | (c & 63));
    } else {
      result += char(0xf0 | (c >> 18));
      result += char(0x80 | ((c >> 12) & 63));
      result += char(0x80 | ((c >> 6) & 63));
      result += char(0x80 | (c & 63));
    }
  }
  if (!valid)
    throw std::invalid_argument("NUL or unpaired surrogate in MoE string");
  return result;
}

void raise(JNIEnv* env, const std::exception& error) {
  if (env->ExceptionCheck()) {
    __android_log_write(
        ANDROID_LOG_ERROR,
        "ExecuTorchMoE",
        "Java exception pending in MoE JNI call");
    return;
  }
  __android_log_write(ANDROID_LOG_ERROR, "ExecuTorchMoE", error.what());
  const char* type = dynamic_cast<const std::invalid_argument*>(&error)
      ? "java/lang/IllegalArgumentException"
      : "java/lang/IllegalStateException";
  auto cls = env->FindClass(type);
  if (cls) {
    env->ThrowNew(cls, error.what());
    env->DeleteLocalRef(cls);
  }
}

void check(int code) {
  if (code == 2)
    throw std::invalid_argument(et_infer_last_error());
  if (code)
    throw std::runtime_error(et_infer_last_error());
}
struct Callback {
  JNIEnv* env;
  jobject object;
  jmethodID method;
  et_infer_session handle;
  std::string report;

  static void token(const char* data, size_t size, void* user) {
    auto& c = *static_cast<Callback*>(user);
    if (c.env->ExceptionCheck())
      return;
    auto bytes = c.env->NewByteArray(size);
    if (bytes) {
      c.env->SetByteArrayRegion(
          bytes, 0, size, reinterpret_cast<const jbyte*>(data));
      if (!c.env->ExceptionCheck())
        c.env->CallVoidMethod(c.object, c.method, bytes);
      c.env->DeleteLocalRef(bytes);
    }
    if (c.env->ExceptionCheck())
      et_infer_stop(c.handle);
  }
};
} // namespace

extern "C" JNIEXPORT jint JNICALL JNI_OnLoad(JavaVM*, void*) {
  return JNI_VERSION_1_6;
}

extern "C" JNIEXPORT jlong JNICALL
Java_org_pytorch_executorch_extension_llm_Qwen35MoeModule_createWithSamplingNative(
    JNIEnv* env,
    jclass,
    jstring model,
    jstring shared,
    jstring tokenizer,
    jstring workspace,
    jstring libraries,
    jstring system,
    jint capacity,
    jint experts,
    jboolean vision,
    jfloat repetition_penalty,
    jint repeat_last_n) {
  try {
    if (!std::isfinite(repetition_penalty) || repetition_penalty < 1 ||
        repeat_last_n <= 0)
      throw std::invalid_argument("Invalid repetition penalty or window");
    const auto path = utf8(env, model), share = utf8(env, shared),
               tokens = utf8(env, tokenizer), work = utf8(env, workspace),
               libs = utf8(env, libraries),
               prompt = system ? utf8(env, system) : "";
    et_infer_config_v2 options{};
    options.struct_size = sizeof(options);
    options.base = {
        path.c_str(),
        work.c_str(),
        libs.c_str(),
        share.c_str(),
        tokens.c_str(),
        nullptr,
        system ? prompt.c_str() : nullptr,
        vision};
    options.context_capacity = capacity;
    options.cache_experts = experts;
    options.repetition_penalty = repetition_penalty;
    options.repeat_last_n = repeat_last_n;
    et_infer_session handle;
    check(et_infer_open_v2(&options, &handle));
    return handle;
  } catch (const std::exception& error) {
    raise(env, error);
    return 0;
  }
}

extern "C" JNIEXPORT void JNICALL
Java_org_pytorch_executorch_extension_llm_Qwen35MoeModule_loadNative(
    JNIEnv* env,
    jclass,
    jlong handle) {
  try {
    check(et_infer_load(handle));
  } catch (const std::exception& error) {
    raise(env, error);
  }
}

namespace {
jstring generate(
    JNIEnv* env,
    jlong handle,
    jstring prompt,
    jstring image,
    et_infer_request request,
    jobject callback) {
  try {
    if (!callback)
      throw std::invalid_argument("A generation callback is required");
    const auto text = utf8(env, prompt), image_path = utf8(env, image);
    request.prompt = text.c_str();
    request.image_path = image_path.c_str();
    auto cls = env->GetObjectClass(callback);
    if (!cls)
      return nullptr;
    auto method = env->GetMethodID(cls, "onBytes", "([B)V");
    env->DeleteLocalRef(cls);
    if (!method)
      return nullptr;
    Callback context{
        env, callback, method, static_cast<et_infer_session>(handle), {}};
    et_infer_result result;
    check(et_infer_generate_with_report(
        handle,
        &request,
        Callback::token,
        [](const char* data, size_t size, void* user) {
          static_cast<Callback*>(user)->report.assign(data, size);
        },
        &context,
        &result));
    if (env->ExceptionCheck())
      return nullptr;
    return env->NewStringUTF(context.report.c_str());
  } catch (const std::exception& error) {
    raise(env, error);
    return nullptr;
  }
}

} // namespace

extern "C" JNIEXPORT jstring JNICALL
Java_org_pytorch_executorch_extension_llm_Qwen35MoeModule_generateNative(
    JNIEnv* env,
    jclass,
    jlong handle,
    jstring prompt,
    jstring image,
    jint count,
    jfloat temperature,
    jboolean thinking,
    jobject callback) {
  const int enabled = thinking;
  et_infer_request request{};
  request.max_new_tokens = &count;
  request.temperature = &temperature;
  request.enable_thinking = &enabled;
  return generate(env, handle, prompt, image, request, callback);
}

extern "C" JNIEXPORT jstring JNICALL
Java_org_pytorch_executorch_extension_llm_Qwen35MoeModule_generateDefaultNative(
    JNIEnv* env,
    jclass,
    jlong handle,
    jstring prompt,
    jstring image,
    jobject callback) {
  return generate(env, handle, prompt, image, {}, callback);
}

extern "C" JNIEXPORT void JNICALL
Java_org_pytorch_executorch_extension_llm_Qwen35MoeModule_stopNative(
    JNIEnv* env,
    jclass,
    jlong handle) {
  try {
    check(et_infer_stop(handle));
  } catch (const std::exception& error) {
    raise(env, error);
  }
}

extern "C" JNIEXPORT void JNICALL
Java_org_pytorch_executorch_extension_llm_Qwen35MoeModule_resetNative(
    JNIEnv* env,
    jclass,
    jlong handle) {
  try {
    check(et_infer_reset(handle));
  } catch (const std::exception& error) {
    raise(env, error);
  }
}

extern "C" JNIEXPORT void JNICALL
Java_org_pytorch_executorch_extension_llm_Qwen35MoeModule_closeNative(
    JNIEnv* env,
    jclass,
    jlong handle) {
  try {
    check(et_infer_close(handle));
  } catch (const std::exception& error) {
    raise(env, error);
  }
}
