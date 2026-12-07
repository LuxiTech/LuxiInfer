# This file is part of LuxiInfer.
# Copyright (c) 2026 深圳陆兮科技有限公司 (LuxiTech Co., Ltd.)
# SPDX-License-Identifier: LicenseRef-LuxiTech-NC
#
# See LICENSES/LicenseRef-LuxiTech-NC.txt for the full terms.
# Commercial use requires a separate written license: https://www.luxitech.cn/

"""Deploy once, then keep the native tokenizer/model session alive across turns."""

from datetime import datetime
import json
import os
import shlex

from executorch.examples.qualcomm.oss_scripts.moe.inference.device import (
    AndroidDevice,
    DevicePaths,
)
from executorch.examples.qualcomm.oss_scripts.moe.inference.deployment import (
    deploy_artifacts,
)
from executorch.examples.qualcomm.oss_scripts.moe.inference.plans import select_plans


def session_command(args, paths, image=None):
    command = [
        "env",
        "LD_LIBRARY_PATH=" + paths.prefill,
        paths.prefill + "/qwen35_moe_runner",
        "--model-root",
        paths.root,
        "--tokenizer-path",
        args.remote_root + "/tokenizer.json",
        "--shared-model",
        paths.shared_model,
        "--model-config",
        paths.root + "/SESSION_CONFIG.json",
        "--prompt",
        args.prompt,
        "--log-path",
        paths.root + "/chat.log",
        "--vision" if args.with_vision else "--no-vision",
    ]
    if bindings := os.environ.get("MOE_OPERATOR_BINDINGS"):
        command.insert(1, "MOE_OPERATOR_BINDINGS=" + bindings)
    if args.prefill_io_workers is not None:
        command += ["--prefill-io-workers", str(args.prefill_io_workers)]
    if image is not None:
        command += ["--image-path", image]
    return "cd " + shlex.quote(paths.prefill) + " && " + shlex.join(command)


def run_session(args):
    device = AndroidDevice(args.device)
    device.check_target(args.model_settings.target)
    label = datetime.now().strftime("%Y%m%d-%H%M%S-%f") + "-chat"
    directory = args.output / label
    directory.mkdir(parents=True)
    paths = DevicePaths(
        args.remote_root + "/" + label, args.remote_root + "/shared-model"
    )
    record = dict(
        mode="chat",
        model_configuration=args.model_settings.to_dict(),
        serial=args.device,
        weights=str(args.artifacts),
        image=str(args.image_path) if args.image_path else None,
        vision_enabled=args.with_vision,
        prefill_io_workers=args.model_settings.schedule.prefill_readers,
        exit_code=None,
    )
    print("RESULTS", directory, flush=True)
    try:
        select_plans(args)
        deploy_artifacts(args, device, paths)
        settings = directory / "SESSION_CONFIG.json"
        settings.write_text(
            json.dumps(args.model_settings.to_dict(), ensure_ascii=False, indent=2)
            + "\n"
        )
        device.adb("push", settings, paths.root + "/SESSION_CONFIG.json")
        if args.descriptor:
            from executorch.examples.qualcomm.oss_scripts.moe.model.descriptor import (
                DESCRIPTOR_FILE,
            )

            descriptor = directory / DESCRIPTOR_FILE
            descriptor.write_text(json.dumps(args.descriptor.to_dict()))
            device.adb("push", descriptor, paths.root + "/" + DESCRIPTOR_FILE)
        image = None
        if args.image_path:
            image = paths.root + "/input-image" + args.image_path.suffix.lower()
            device.adb("push", args.image_path, image)
        command = session_command(args, paths, image)
        record["command"] = command
        record["exit_code"] = device.terminal(command, directory / "console.log")
        if record["exit_code"]:
            raise RuntimeError(
                f"Device chat exited with {record['exit_code']}; see {directory}"
            )
        return directory
    except (Exception, KeyboardInterrupt) as error:
        record["error"] = str(error)
        raise
    finally:
        (directory / "RUN.json").write_text(
            json.dumps(record, ensure_ascii=False, indent=2) + "\n"
        )
        try:
            device.adb("pull", paths.root + "/chat.log", directory / "runner.log")
        except Exception as error:
            print(f"Could not collect native log: {error}", flush=True)
