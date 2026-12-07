/*
 * This file is part of LuxiInfer.
 * Copyright (c) 2026 深圳陆兮科技有限公司 (LuxiTech Co., Ltd.)
 * SPDX-License-Identifier: LicenseRef-LuxiTech-NC
 *
 * See LICENSES/LicenseRef-LuxiTech-NC.txt for the full terms.
 * Commercial use requires a separate written license: https://www.luxitech.cn/
 */

package org.pytorch.executorch.extension.llm;

import java.nio.ByteBuffer;
import java.nio.CharBuffer;
import java.nio.charset.CharsetDecoder;
import java.nio.charset.CodingErrorAction;
import java.nio.charset.StandardCharsets;
import java.util.Objects;

/**
 * Qwen3.5 35B-A3B external-expert runtime. Independent of LlmModule.
 *
 * <p>Construct and generate on a background thread. Callbacks run on that same caller thread.
 * Call load() before entering chat. Subsequent turns reuse context, KV and
 * experts until close(). A bundled PTE is extracted and cached internally. Use an
 * app-private cache directory for workspaceDirectory. Only one instance may be
 * open per process; do not run another QNN model concurrently with this runtime.
 */
public final class Qwen35MoeModule implements AutoCloseable {
  public static final class Config {
    public final String modelDirectory, sharedWeightsDirectory, tokenizerPath;
    public final String workspaceDirectory, nativeLibraryDirectory;
    /** Null inherits the model's system prompt. An empty string is an explicit override. */
    public String systemPrompt;
    /** Zero inherits the exported model metadata; positive values override it. */
    public int contextLength = 0;
    public int expertsPerLayer = 0;
    public boolean enableVision = true;

    public Config(String modelDirectory, String sharedWeightsDirectory, String tokenizerPath,
        String workspaceDirectory, String nativeLibraryDirectory) {
      this.modelDirectory = Objects.requireNonNull(modelDirectory);
      this.sharedWeightsDirectory = Objects.requireNonNull(sharedWeightsDirectory);
      this.tokenizerPath = Objects.requireNonNull(tokenizerPath);
      this.workspaceDirectory = Objects.requireNonNull(workspaceDirectory);
      this.nativeLibraryDirectory = Objects.requireNonNull(nativeLibraryDirectory);
    }

    /** Load one complete model PTE; infer context and expert slots from its metadata. */
    public Config(String modelPte, String workspaceDirectory, String nativeLibraryDirectory) {
      this(modelPte, "", "", workspaceDirectory, nativeLibraryDirectory);
    }
  }

  public interface Callback {
    void onResult(String text);
    default void onStats(String json) {}
  }

  private volatile long handle;

  private final QnnChatSettings chat;

  public Qwen35MoeModule(Config config) {
    this(config, null);
  }

  public Qwen35MoeModule(Config config, QnnChatSettings chat) {
    this.chat = chat;
    Objects.requireNonNull(config);
    System.load(QnnRuntime.moeLibraryNative(config.nativeLibraryDirectory));
    handle = createWithSamplingNative(config.modelDirectory, config.sharedWeightsDirectory,
        config.tokenizerPath, config.workspaceDirectory, config.nativeLibraryDirectory,
        chat == null ? config.systemPrompt : chat.systemPrompt,
        config.contextLength, config.expertsPerLayer, config.enableVision,
        chat == null ? 1.0f : chat.repetitionPenalty, chat == null ? 256 : chat.repeatLastN);
  }

  /** Load QNN graphs and expert buffers without consuming any conversation tokens. */
  public void load() {
    loadNative(requireHandle());
  }

  /** Returns JSON statistics. Retains prior turns; use resetContext() for a new conversation. */
  public String generate(String prompt, Callback callback) {
    return generateWithImage("", prompt, callback);
  }

  public String generateWithImage(String image, String prompt, Callback callback) {
    if (chat != null)
      return generateWithImage(image, prompt, chat.maxNewTokens, chat.temperature, chat.thinking, callback);
    Stream stream = new Stream(Objects.requireNonNull(callback));
    return stream.finish(generateDefaultNative(requireHandle(), Objects.requireNonNull(prompt),
        Objects.requireNonNull(image), stream));
  }

  public String generate(
      String prompt, int maxNewTokens, float temperature, boolean thinking, Callback callback) {
    return generateWithImage("", prompt, maxNewTokens, temperature, thinking, callback);
  }

  /** Decode a JPG/PNG file, preprocess and run the resident vision encoder internally. */
  public String generateWithImage(String imagePath, String prompt, int maxNewTokens,
      float temperature, boolean thinking, Callback callback) {
    if (chat != null) chat.checkGeneration(maxNewTokens, temperature, thinking);
    Stream stream = new Stream(Objects.requireNonNull(callback));
    String stats = generateNative(requireHandle(), Objects.requireNonNull(prompt),
        Objects.requireNonNull(imagePath), maxNewTokens, temperature, thinking, stream);
    return stream.finish(stats);
  }

  /** Thread safe; checked between decode steps. Partial input cancellation requires reset. */
  public void stop() {
    stopNative(requireHandle());
  }

  /** Clears history without unloading model/expert buffers. Rejects a concurrent generation. */
  public void resetContext() {
    resetNative(requireHandle());
  }

  /** Stops generation, joins the model thread and releases resources. Idempotent. */
  @Override
  public synchronized void close() {
    if (handle != 0) {
      long previous = handle;
      handle = 0;
      closeNative(previous);
    }
  }

  private long requireHandle() {
    long value = handle;
    if (value == 0)
      throw new IllegalStateException("MoE module is closed");
    return value;
  }

  // BPE can split a UTF-8 character across tokens. JNI passes bytes rather than
  // using modified UTF-8 NewStringUTF, so Chinese and supplementary characters survive.
  private static final class Stream {
    private final Callback callback;
    private final CharsetDecoder decoder = StandardCharsets.UTF_8.newDecoder()
                                               .onMalformedInput(CodingErrorAction.REPLACE)
                                               .onUnmappableCharacter(CodingErrorAction.REPLACE);
    private ByteBuffer pending = ByteBuffer.allocate(0);
    Stream(Callback callback) {
      this.callback = callback;
    }
    private void onBytes(byte[] bytes) {
      emit(bytes, false);
    }
    String finish(String stats) {
      emit(new byte[0], true);
      callback.onStats(stats);
      return stats;
    }
    private void emit(byte[] bytes, boolean end) {
      ByteBuffer input = ByteBuffer.allocate(pending.remaining() + bytes.length);
      input.put(pending).put(bytes).flip();
      CharBuffer text = CharBuffer.allocate(input.remaining() + 2);
      decoder.decode(input, text, end);
      pending = ByteBuffer.allocate(input.remaining());
      pending.put(input).flip();
      if (end)
        decoder.flush(text);
      text.flip();
      if (text.hasRemaining())
        callback.onResult(text.toString());
    }
  }

  private static native long createWithSamplingNative(String model, String shared, String tokenizer,
      String workspace, String libraries, String system, int capacity, int experts, boolean vision,
      float repetitionPenalty, int repeatLastN);
  private static native void loadNative(long handle);
  private static native String generateNative(long handle, String prompt, String image, int count,
      float temperature, boolean thinking, Stream callback);
  private static native String generateDefaultNative(long handle, String prompt, String image, Stream callback);
  private static native void stopNative(long handle);
  private static native void resetNative(long handle);
  private static native void closeNative(long handle);
}
