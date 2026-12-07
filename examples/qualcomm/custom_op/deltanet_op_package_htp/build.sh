#!/usr/bin/env bash
# This file is part of LuxiInfer.
# Copyright (c) 2026 深圳陆兮科技有限公司 (LuxiTech Co., Ltd.)
# SPDX-License-Identifier: LicenseRef-LuxiTech-NC
#
# See LICENSES/LicenseRef-LuxiTech-NC.txt for the full terms.
# Commercial use requires a separate written license: https://www.luxitech.cn/

set -euo pipefail
op_root=$(cd "$(dirname "$0")" && pwd)
exec bash "$op_root/../htp_op_package/build.sh" "$@"
