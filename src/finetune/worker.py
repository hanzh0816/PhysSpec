"""The subprocess boundary keeps CUDA/environment setup before framework imports."""

import dataclasses
import json
import os
from pathlib import Path
import subprocess
import sys

from .config import timestamp, write_json


def train(output):
    output = Path(output).resolve()
    primary = int(os.environ.get("RANK", "0")) == 0
    try:
        from swift.arguments import SftArguments
        from swift.pipelines import sft_main

        config = json.loads((output / "resolved_config.json").read_text())
        unknown = set(config["swift"]) - {
            field.name for field in dataclasses.fields(SftArguments) if field.init
        }
        if unknown:
            raise ValueError(
                f"Unknown SftArguments for the installed ms-swift: {sorted(unknown)}"
            )
        arguments = SftArguments(**config["swift"])
        if primary:
            import torch

            environment = json.loads((output / "environment.json").read_text())
            environment["runtime"] = {
                "torch_cuda": torch.version.cuda,
                "world_size": int(os.environ.get("WORLD_SIZE", "1")),
                "visible_gpus": [
                    {
                        "index": index,
                        "name": torch.cuda.get_device_name(index),
                        "capability": list(torch.cuda.get_device_capability(index)),
                    }
                    for index in range(torch.cuda.device_count())
                ],
            }
            try:
                driver = subprocess.run(
                    [
                        "nvidia-smi",
                        "--query-gpu=index,uuid,name,driver_version,memory.total",
                        "--format=csv",
                    ],
                    capture_output=True,
                    text=True,
                    check=True,
                    timeout=10,
                )
                environment["runtime"]["nvidia_smi"] = driver.stdout.strip()
            except (OSError, subprocess.SubprocessError) as error:
                environment["runtime"]["nvidia_smi_error"] = str(error)
            write_json(output / "environment.json", environment)
            arguments.save_args()
            write_json(output / "training_args.json", arguments.training_args.to_dict())
            write_json(
                output / "status.json",
                {
                    "state": "running",
                    "framework_arguments_validated": True,
                    "updated_at": timestamp(),
                },
            )
        result = sft_main(arguments)
        if primary:
            write_json(output / "result.json", result)
            write_json(
                output / "status.json",
                {
                    "state": "completed",
                    "framework_arguments_validated": True,
                    "updated_at": timestamp(),
                },
            )
    except BaseException as error:
        if primary:
            write_json(
                output / "status.json",
                {
                    "state": "failed",
                    "error": str(error),
                    "error_type": type(error).__name__,
                    "updated_at": timestamp(),
                },
            )
        raise
    finally:
        distributed = sys.modules.get("torch.distributed")
        if distributed is not None and distributed.is_initialized():
            distributed.destroy_process_group()
