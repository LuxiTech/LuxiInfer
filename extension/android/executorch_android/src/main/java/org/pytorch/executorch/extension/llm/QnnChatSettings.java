/*
 * This file is part of LuxiInfer.
 * Copyright (c) 2026 深圳陆兮科技有限公司 (LuxiTech Co., Ltd.)
 * SPDX-License-Identifier: LicenseRef-LuxiTech-NC
 *
 * See LICENSES/LicenseRef-LuxiTech-NC.txt for the full terms.
 * Commercial use requires a separate written license: https://www.luxitech.cn/
 */

package org.pytorch.executorch.extension.llm;

import java.util.Objects;

/** Sampling and chat-template settings for the lifetime of a QNN model instance. */
public final class QnnChatSettings {
  public final float temperature, repetitionPenalty;
  public final int maxNewTokens, repeatLastN;
  public final boolean thinking;
  public final String systemPrompt;

  /** A zero temperature selects greedy sampling. A repetition penalty of one disables it. */
  public QnnChatSettings(float temperature, int maxNewTokens, boolean thinking,
      float repetitionPenalty, int repeatLastN, String systemPrompt) {
    if (!Float.isFinite(temperature) || temperature < 0 || maxNewTokens <= 0)
      throw new IllegalArgumentException("Expected nonnegative temperature and positive token budget");
    if (!Float.isFinite(repetitionPenalty) || repetitionPenalty < 1 || repeatLastN <= 0)
      throw new IllegalArgumentException("Expected penalty >= 1 and a positive repetition window");
    this.temperature = temperature;
    this.maxNewTokens = maxNewTokens;
    this.thinking = thinking;
    this.repetitionPenalty = repetitionPenalty;
    this.repeatLastN = repeatLastN;
    this.systemPrompt = Objects.requireNonNull(systemPrompt);
  }

  void checkGeneration(int count, float temp, boolean think) {
    if (count != maxNewTokens || temp != temperature || think != thinking)
      throw new IllegalArgumentException("Chat settings were fixed at model initialization");
  }
}
