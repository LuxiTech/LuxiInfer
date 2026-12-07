/*
 * This file is part of LuxiInfer.
 * Copyright (c) 2026 深圳陆兮科技有限公司 (LuxiTech Co., Ltd.)
 * SPDX-License-Identifier: LicenseRef-LuxiTech-NC
 *
 * See LICENSES/LicenseRef-LuxiTech-NC.txt for the full terms.
 * Commercial use requires a separate written license: https://www.luxitech.cn/
 */

package org.pytorch.executorch.extension.llm;

import com.facebook.jni.HybridData;
import com.facebook.jni.annotations.DoNotStrip;
import java.io.File;
import java.util.Objects;
import org.pytorch.executorch.ExecuTorchRuntime;

/**
 * Resident QNN Qwen3.5 dense runtime, with the same generation methods as Qwen35MoeModule.
 * Construct/generate on a background thread. Callbacks execute on the calling thread.
 * Do not run another QNN model concurrently in this process.
 */
@DoNotStrip
public final class Qwen35DenseModule implements AutoCloseable {
  public static final class Config {
    public String decoderPath, embeddingPath, encoderPath, tokenizerPath;
    public final String nativeLibraryDirectory;
    public String systemPrompt = "你是一个有帮助的人工智能助手。";
    /** Zero infers the logical prefill capacity, excluding padding slots. */
    public int contextLength = 0;
    /** Runtime repetition penalty over the same 256-token window as the CLI. */
    public float repetitionPenalty = 1.0f;
    public int imageHeight = 448, imageWidth = 448;

    public Config(String modelDirectory, String nativeLibraryDirectory) {
      Objects.requireNonNull(modelDirectory);
      decoderPath = new File(modelDirectory, "hybrid_llama_qnn.pte").getPath();
      embeddingPath = new File(modelDirectory, "tok_embedding_qnn.pte").getPath();
      encoderPath = new File(modelDirectory, "vision_encoder_qnn.pte").getPath();
      tokenizerPath = new File(modelDirectory, "tokenizer.json").getPath();
      this.nativeLibraryDirectory = Objects.requireNonNull(nativeLibraryDirectory);
    }
  }

  public interface Callback {
    void onResult(String text);
    default void onStats(String json) {}
  }

  @DoNotStrip private final HybridData mHybridData;
  private Thread running;
  private boolean closing;
  private final Object lifecycle = new Object();

  private final QnnChatSettings chat;

  public Qwen35DenseModule(Config config) {
    this(config, null);
  }

  public Qwen35DenseModule(Config config, QnnChatSettings chat) {
    this.chat = chat;
    Objects.requireNonNull(config);
    ExecuTorchRuntime.getRuntime();
    if (!isAvailableNative()) throw new UnsupportedOperationException("Build Llama JNI with QNN");
    ExecuTorchRuntime.validateFilePath(config.decoderPath, "decoder PTE");
    ExecuTorchRuntime.validateFilePath(config.embeddingPath, "embedding PTE");
    ExecuTorchRuntime.validateFilePath(config.encoderPath, "encoder PTE");
    ExecuTorchRuntime.validateFilePath(config.tokenizerPath, "tokenizer");
    String system = chat == null ? config.systemPrompt : chat.systemPrompt;
    float penalty = chat == null ? config.repetitionPenalty : chat.repetitionPenalty;
    if (system == null || config.contextLength < 0)
      throw new IllegalArgumentException("Invalid system prompt or context length");
    if (!Float.isFinite(penalty) || penalty < 1.0f)
      throw new IllegalArgumentException("Repetition penalty must be finite and at least 1");
    mHybridData = initHybrid(config.decoderPath, config.embeddingPath, config.encoderPath,
        config.tokenizerPath, config.nativeLibraryDirectory, system,
        config.contextLength, config.imageHeight, config.imageWidth, penalty, chat == null ? 256 : chat.repeatLastN);
  }

  public String generate(String prompt, Callback callback) {
    return generateWithImage("", prompt, callback);
  }

  public String generateWithImage(String image, String prompt, Callback callback) {
    if (chat == null) throw new IllegalStateException("Initialize the module with QnnChatSettings");
    return generateWithImage(image, prompt, chat.maxNewTokens, chat.temperature, chat.thinking, callback);
  }

  public String generate(String prompt, int count, float temperature, boolean thinking, Callback callback) {
    return generateWithImage("", prompt, count, temperature, thinking, callback);
  }

  public String generateWithImage(String image, String prompt, int count, float temperature,
      boolean thinking, Callback callback) {
    if (chat != null) chat.checkGeneration(count, temperature, thinking);
    Objects.requireNonNull(prompt);
    Objects.requireNonNull(image);
    Objects.requireNonNull(callback);
    if (count <= 0 || !Float.isFinite(temperature) || temperature < 0)
      throw new IllegalArgumentException("Invalid token budget or temperature");
    if (!image.isEmpty()) ExecuTorchRuntime.validateFilePath(image, "image");
    synchronized (lifecycle) {
      requireOpen();
      if (running != null) throw new IllegalStateException("Generation is already running");
      prepareNative();
      running = Thread.currentThread();
    }
    try {
      Utf8TokenStream stream = new Utf8TokenStream(callback::onResult);
      String stats = generateNative(prompt, image, count, temperature, thinking, stream);
      stream.finish();
      callback.onStats(stats);
      return stats;
    } finally {
      synchronized (lifecycle) { running = null; lifecycle.notifyAll(); }
    }
  }

  public void stop() {
    synchronized (lifecycle) {
      if (!mHybridData.isValid()) throw new IllegalStateException("Dense module is closed");
      if (!closing) stopNative();
    }
  }

  /** Clear KV/GDN history while retaining loaded modules and buffers. */
  public void resetContext() {
    synchronized (lifecycle) {
      requireOpen();
      if (running != null) throw new IllegalStateException("Stop generation before resetting");
      resetNative();
    }
  }

  @Override public void close() {
    boolean interrupted = false;
    synchronized (lifecycle) {
      if (!mHybridData.isValid()) return;
      if (running == Thread.currentThread())
        throw new IllegalStateException("Cannot close from a generation callback");
      closing = true;
      stopNative();
      while (running != null) {
        try { lifecycle.wait(); } catch (InterruptedException e) { interrupted = true; }
      }
      mHybridData.resetNative();
    }
    if (interrupted) Thread.currentThread().interrupt();
  }

  private void requireOpen() {
    if (closing || !mHybridData.isValid()) throw new IllegalStateException("Dense module is closed");
  }

  private static native boolean isAvailableNative();
  private static native HybridData initHybrid(String decoder, String embedding, String encoder,
      String tokenizer, String libraries, String system, int capacity, int height, int width,
      float repetitionPenalty, int repeatLastN);
  private native String generateNative(String prompt, String image, int count, float temperature,
      boolean thinking, Utf8TokenStream callback);
  private native void stopNative();
  private native void prepareNative();
  private native void resetNative();
}
