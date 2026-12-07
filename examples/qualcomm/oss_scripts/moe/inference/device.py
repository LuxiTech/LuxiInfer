# This file is part of LuxiInfer.
# Copyright (c) 2026 深圳陆兮科技有限公司 (LuxiTech Co., Ltd.)
# SPDX-License-Identifier: LicenseRef-LuxiTech-NC
#
# See LICENSES/LicenseRef-LuxiTech-NC.txt for the full terms.
# Commercial use requires a separate written license: https://www.luxitech.cn/

from dataclasses import dataclass
import subprocess
import codecs
import os


@dataclass(frozen=True)
class DevicePaths:
    root: str
    shared_model: str

    @property
    def prefill(self):
        return self.root + "/prefill"

    @property
    def decode(self):
        return self.root + "/decode"


class AndroidDevice:
    def __init__(self, serial):
        self.serial = serial
        self._adb_command = ["adb", "-s", serial] if serial else ["adb"]

    def adb(self, *items):
        return subprocess.run(
            [*self._adb_command, *map(str, items)],
            check=True,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
        ).stdout

    def check_target(self, target):
        actual = self.adb("shell", "getprop ro.soc.model").strip().upper()
        if not actual.startswith(target.soc_model):
            raise ValueError(
                f"Selected {target.soc_model}/{target.dsp_arch}; device reports ro.soc.model={actual!r}"
            )
        return actual

    def terminal(self, command, log_path):
        process = subprocess.Popen(
            [*self._adb_command, "shell", "-T", command],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
        )
        decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
        try:
            with log_path.open("wb") as log:
                while True:
                    data = os.read(process.stdout.fileno(), 4096)
                    if not data:
                        break
                    log.write(data)
                    log.flush()
                    print(decoder.decode(data), end="", flush=True)
                print(decoder.decode(b"", final=True), end="", flush=True)
            return process.wait()
        finally:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
            process.stdout.close()
