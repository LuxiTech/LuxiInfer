/*
 * This file is part of LuxiInfer.
 * Copyright (c) 2026 深圳陆兮科技有限公司 (LuxiTech Co., Ltd.)
 * SPDX-License-Identifier: LicenseRef-LuxiTech-NC
 *
 * See LICENSES/LicenseRef-LuxiTech-NC.txt for the full terms.
 * Commercial use requires a separate written license: https://www.luxitech.cn/
 */

#include "chat.h"
#include "../runner.h"
#include "../workspace.h"
#include "terminal.h"

#include <unistd.h>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <sstream>

namespace moe_chat {
int run_terminal(int argc, char** argv) {
  auto lease = std::make_unique<moe::SessionLease>();
  std::unique_ptr<moe::Workspace> workspace;
  auto options = parse_options(argc, argv, workspace);
  if (options.help_requested)
    return 0;
  using File = std::unique_ptr<FILE, decltype(&fclose)>;
  File console(fdopen(dup(STDOUT_FILENO), "w"), fclose);
  File log(fopen(options.log_path.c_str(), "w"), fclose);
  if (!console || !log)
    throw std::runtime_error(
        "Cannot open console or chat log: " + options.log_path);
  ScopedConsoleOutput redirect(log.get());
  moe::Runner runner(options, std::move(lease));
  size_t index = 0;
  int turns = 0, position = 0;
  while (true) {
    std::string text;
    if (index < options.prompts.size()) {
      text = options.prompts[index++];
      if (!normalize_terminal_line(text))
        continue;
    } else if (
        !options.interactive ||
        !read_terminal_prompt(std::cin, console.get(), text)) {
      break;
    }
    if (text == "/exit")
      break;
    if (text == "/reset") {
      runner.reset();
      position = 0;
      fprintf(console.get(), "对话已清空。\n");
      printf("CHAT_RESET position=0 resources_retained=1\n");
      continue;
    }
    Request request;
    request.image_path = turns == 0 ? options.image_path : "";
    if (text.rfind("/image ", 0) == 0) {
      std::istringstream command(text.substr(7));
      command >> std::quoted(request.image_path);
      std::getline(command, request.prompt);
      if (request.image_path.empty() || !options.vision_enabled ||
          (!options.external_backend && !std::filesystem::is_regular_file(
              options.model_root + "/prefill/vision.bin"))) {
        fprintf(
            console.get(), "请使用 /image 图片路径 问题，并先部署视觉模型。\n");
        continue;
      }
    } else {
      request.prompt = std::move(text);
    }
    if (!turns)
      fprintf(console.get(), "正在加载模型…\n");
    bool prefix = false;
    std::string buffered;
    const auto emit = [&](const std::string& piece) {
      if (!prefix) {
        fputs("助手> ", console.get());
        prefix = true;
      }
      fwrite(piece.data(), 1, piece.size(), console.get());
      fflush(console.get());
    };
    try {
      auto result =
          runner.invoke(std::move(request), [&](const std::string& piece) {
            if (options.stream)
              emit(piece);
            else
              buffered += piece;
          });
      emit(buffered);
      fputc('\n', console.get());
      position = result.kv_tokens;
      ++turns;
      ScopedConsoleOutput report(console.get());
      executorch::extension::llm::print_report(result.stats);
      printf(
          "KV cache: %d / %d tokens; pending: %d; context length: %d; thinking: %s\n",
          position,
          result.capacity,
          result.pending_tokens,
          position + result.pending_tokens,
          result.thinking ? "on" : "off");
    } catch (const std::exception& error) {
      fprintf(console.get(), "%s\n", error.what());
      if (!options.interactive || !runner.is_loaded())
        return 1;
    }
  }
  printf(
      "CHAT_SESSION turns=%d final_position=%d model_reloads=0\n",
      turns,
      position);
  return 0;
}
} // namespace moe_chat
