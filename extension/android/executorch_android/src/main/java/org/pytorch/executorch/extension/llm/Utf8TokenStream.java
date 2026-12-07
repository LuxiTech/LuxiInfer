/*
 * This file is part of LuxiInfer.
 * Copyright (c) 2026 深圳陆兮科技有限公司 (LuxiTech Co., Ltd.)
 * SPDX-License-Identifier: LicenseRef-LuxiTech-NC
 *
 * See LICENSES/LicenseRef-LuxiTech-NC.txt for the full terms.
 * Commercial use requires a separate written license: https://www.luxitech.cn/
 */

package org.pytorch.executorch.extension.llm;

import com.facebook.jni.annotations.DoNotStrip;
import java.nio.ByteBuffer;
import java.nio.CharBuffer;
import java.nio.charset.CharsetDecoder;
import java.nio.charset.CodingErrorAction;
import java.nio.charset.StandardCharsets;

/** One generation can split a UTF-8 character across several token callbacks. */
@DoNotStrip
final class Utf8TokenStream {
  private final LlmCallback callback;
  private final CharsetDecoder decoder =
      StandardCharsets.UTF_8.newDecoder().onMalformedInput(CodingErrorAction.REPLACE);
  private final ByteBuffer pending = ByteBuffer.allocate(4);

  @DoNotStrip Utf8TokenStream(LlmCallback callback) {
    this.callback = callback;
  }

  @DoNotStrip void onBytes(byte[] bytes) {
    ByteBuffer input;
    if (pending.position() == 0) {
      input = ByteBuffer.wrap(bytes);
    } else {
      input = ByteBuffer.allocate(pending.position() + bytes.length);
      pending.flip();
      input.put(pending).put(bytes).flip();
      pending.clear();
    }
    decode(input, false);
    pending.put(input);
  }

  @DoNotStrip void finish() {
    pending.flip();
    decode(pending, true);
  }

  private void decode(ByteBuffer input, boolean end) {
    // Android's decoder can retain bytes internally and emit a surrogate pair
    // on the next call, even when the byte buffer itself has no pending bytes.
    CharBuffer text = CharBuffer.allocate(input.remaining() + 2);
    decoder.decode(input, text, end);
    if (end) {
      decoder.flush(text);
    }
    text.flip();
    if (text.hasRemaining()) {
      callback.onResult(text.toString());
    }
  }
}
