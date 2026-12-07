# This file is part of LuxiInfer.
# Copyright (c) 2026 深圳陆兮科技有限公司 (LuxiTech Co., Ltd.)
# SPDX-License-Identifier: LicenseRef-LuxiTech-NC
#
# See LICENSES/LicenseRef-LuxiTech-NC.txt for the full terms.
# Commercial use requires a separate written license: https://www.luxitech.cn/

"""Invalidate Make outputs when flags or toolchains change."""

import os
import sys
import tempfile
from pathlib import Path


def main():
    path = Path(sys.argv[1])
    config = os.environ[sys.argv[2]] + "\n" + " ".join(sys.argv[3:]) + "\n"
    if path.is_file() and path.read_text() == config:
        return
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as file:
        file.write(config)
        temporary = Path(file.name)
    temporary.replace(path)


if __name__ == "__main__":
    main()
