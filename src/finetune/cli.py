"""Prepare an auditable run and capture its isolated training process."""

import argparse
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import subprocess
import sys

from utils.paths import create_output_dir

from .config import load_config, timestamp, write_json
from .data import prepare_split

ENVIRONMENT_KEYS = (
    "CUDA_VISIBLE_DEVICES",
    "CUDA_DEVICE_ORDER",
    "IMAGE_MAX_TOKEN_NUM",
    "VIDEO_MAX_TOKEN_NUM",
    "IMAGE_MIN_TOKEN_NUM",
    "SPATIAL_MERGE_SIZE",
    "MAX_PIXELS",
    "HF_HOME",
    "HF_HUB_OFFLINE",
    "TRANSFORMERS_OFFLINE",
    "TOKENIZERS_PARALLELISM",
    "PYTORCH_CUDA_ALLOC_CONF",
    "OMP_NUM_THREADS",
    "PYTHONPATH",
)
PACKAGES = (
    "ms-swift",
    "torch",
    "torchvision",
    "transformers",
    "peft",
    "accelerate",
    "datasets",
    "deepspeed",
    "flash-attn",
    "qwen-vl-utils",
)


def environment_snapshot(configured):
    versions = {}
    for name in PACKAGES:
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    return {
        "python": sys.version,
        "executable": sys.executable,
        "platform": platform.platform(),
        "hostname": platform.node(),
        "cwd": str(Path.cwd()),
        "packages": versions,
        "installed_packages": dict(
            sorted(
                (distribution.metadata["Name"], distribution.version)
                for distribution in importlib.metadata.distributions()
                if distribution.metadata["Name"]
            )
        ),
        "configured_env": configured,
        "inherited_env": {
            key: os.environ[key] for key in ENVIRONMENT_KEYS if key in os.environ
        },
    }


def prepare_run(config_path, expressions=(), output_dir=None):
    if int(os.environ.get("WORLD_SIZE", "1")) > 1:
        raise ValueError(
            "Invoke the launcher directly with --nproc-per-node N, not inside torchrun"
        )
    config_path = Path(config_path).expanduser().resolve()
    source, config, changes = load_config(config_path, expressions)
    output = create_output_dir(
        Path(output_dir) if output_dir else None, "finetune", config["name"]
    )
    write_json(output / "source_config.json", source)
    write_json(
        output / "overrides.json",
        {"config_path": str(config_path), "set": changes, "output_dir": str(output)},
    )
    write_json(output / "environment.json", environment_snapshot(config["env"]))
    (output / "train.log").touch()
    write_json(
        output / "status.json", {"state": "preparing", "updated_at": timestamp()}
    )
    try:
        manifest = {}
        for split in ("train", "validation"):
            paths = config["dataset"][split]
            if paths:
                filename = "train.jsonl" if split == "train" else "val.jsonl"
                manifest[split] = prepare_split(
                    paths,
                    output / "data" / filename,
                    config["dataset"][split + "_limit"],
                )
        config["swift"].update(
            {
                "output_dir": str(output),
                "add_version": False,
                "dataset": [manifest["train"]["path"]],
                "val_dataset": [manifest["validation"]["path"]]
                if "validation" in manifest
                else [],
                "split_dataset_ratio": 0.0,
            }
        )
        write_json(output / "dataset_manifest.json", manifest)
        write_json(output / "resolved_config.json", config)
        write_json(
            output / "status.json",
            {
                "state": "prepared",
                "framework_arguments_validated": False,
                "updated_at": timestamp(),
            },
        )
    except Exception as error:
        write_json(
            output / "status.json",
            {
                "state": "failed",
                "stage": "preparation",
                "error": str(error),
                "updated_at": timestamp(),
            },
        )
        raise
    return output


def launch_training(output, nproc_per_node=1):
    config = json.loads((output / "resolved_config.json").read_text())
    environment = os.environ.copy()
    environment.update(config["env"])
    environment["PYTHONUNBUFFERED"] = "1"
    command = [sys.executable, "-m", "finetune", "--worker", str(output)]
    if nproc_per_node > 1:
        command = [
            sys.executable,
            "-m",
            "torch.distributed.run",
            "--standalone",
            "--nproc_per_node",
            str(nproc_per_node),
            "-m",
            "finetune",
            "--worker",
            str(output),
        ]
    write_json(
        output / "command.json",
        {"argv": command, "cwd": str(Path.cwd()), "nproc_per_node": nproc_per_node},
    )
    with (output / "train.log").open("a", buffering=1) as log:
        with subprocess.Popen(
            command,
            env=environment,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            errors="replace",
            bufsize=1,
        ) as process:
            try:
                for line in process.stdout:
                    log.write(line)
                    print(line, end="", flush=True)
                returncode = process.wait()
            except KeyboardInterrupt:
                process.terminate()
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
                write_json(
                    output / "status.json",
                    {"state": "interrupted", "updated_at": timestamp()},
                )
                raise
    if returncode:
        status = json.loads((output / "status.json").read_text())
        if status["state"] != "failed":
            write_json(
                output / "status.json",
                {
                    "state": "failed",
                    "returncode": returncode,
                    "updated_at": timestamp(),
                },
            )
        raise RuntimeError(
            f"Training process exited with code {returncode}; see {output / 'train.log'}"
        )


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Run ms-swift SFT with archived configuration and data manifests"
    )
    parser.add_argument(
        "--config",
        type=Path,
        help="JSON configuration; relative paths resolve against the working directory",
    )
    parser.add_argument(
        "--set",
        dest="overrides",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="Repeat to override dotted keys; values are JSON or unquoted strings",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        help="Use an empty directory instead of the dated default",
    )
    parser.add_argument(
        "--nproc-per-node",
        type=int,
        default=1,
        help="Training processes on this host; values above one use torchrun",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate and prepare data without importing Swift or loading the model",
    )
    parser.add_argument("--worker", type=Path, help=argparse.SUPPRESS)
    options = parser.parse_args(argv)
    if options.worker:
        from .worker import train

        train(options.worker)
        return
    if options.config is None:
        parser.error("--config is required")
    if options.nproc_per_node < 1:
        parser.error("--nproc-per-node must be positive")
    output = prepare_run(options.config, options.overrides, options.output_dir)
    print(f"Experiment: {output}", flush=True)
    if options.dry_run:
        print(
            "Prepared data and resolved launcher configuration. Native Swift argument names/defaults are checked when training starts.",
            flush=True,
        )
        return
    launch_training(output, options.nproc_per_node)
