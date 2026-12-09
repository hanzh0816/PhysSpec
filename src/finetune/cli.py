"""Prepare an experiment and launch its training process."""

import argparse
import json
import os
from pathlib import Path
import sys

from utils.paths import create_output_dir

from .config import load_config, write_json
from .data import prepare_split


def prepare_run(config_path, expressions=(), output_dir=None):
    config = load_config(Path(config_path).expanduser(), expressions)
    output = create_output_dir(
        Path(output_dir) if output_dir else None, "finetune", config["name"]
    )
    dataset = config["dataset"]
    train_path = output / "data" / "train.jsonl"
    val_path = output / "data" / "val.jsonl"
    prepare_split(dataset["train"], train_path, dataset.get("train_limit"))
    prepare_split(dataset["validation"], val_path, dataset.get("validation_limit"))

    swift = config["swift"]
    swift.update(
        {
            "output_dir": str(output),
            "add_version": False,
            "dataset": [str(train_path)],
            "val_dataset": [str(val_path)],
            "split_dataset_ratio": 0.0,
        }
    )
    batch_size = swift.get("per_device_train_batch_size")
    accumulation = swift.get("gradient_accumulation_steps")
    nproc_per_node = os.getenv("NPROC_PER_NODE", "1")
    effective_batch_size = None
    if (
        type(batch_size) is int
        and batch_size > 0
        and type(accumulation) is int
        and accumulation > 0
        and nproc_per_node.isdecimal()
        and int(nproc_per_node) > 0
    ):
        effective_batch_size = batch_size * accumulation * int(nproc_per_node)
    summary = {
        "name": config["name"],
        "model": swift["model"],
        "dataset": dataset,
        "learning_rate": swift.get("learning_rate"),
        "effective_batch_size": effective_batch_size,
    }
    for key in ("tuner_type", "lora_rank", "lora_alpha", "max_steps", "num_train_epochs"):
        if key in swift:
            summary[key] = swift[key]
    write_json(output / "config.json", summary)
    return output, config


def main(argv=None):
    parser = argparse.ArgumentParser(description="Prepare data and run ms-swift SFT")
    parser.add_argument(
        "--config",
        type=Path,
        help="Path to the training configuration JSON file",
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
        "--dry-run",
        action="store_true",
        help="Validate and prepare data without importing Swift or loading the model",
    )
    options = parser.parse_args(argv)
    if options.config is None:
        parser.error("--config is required")
    output, config = prepare_run(options.config, options.overrides, options.output_dir)
    print(f"Experiment: {output}", flush=True)
    if options.dry_run:
        print("Prepared data and saved the experiment configuration.", flush=True)
        return
    environment = os.environ.copy()
    environment.setdefault("SWANLAB_LOGDIR", str(output / "swanlog"))

    command = [sys.executable, "-m", "swift.cli.main", "sft", "--output_dir", str(output)]
    for key, value in config["swift"].items():
        if key == "output_dir" or value is None:
            continue
        if key == "report_to" and value == []:
            value = "none"
        if isinstance(value, list):
            command.extend([f"--{key}", *map(str, value)])
        else:
            encoded = (
                json.dumps(value, ensure_ascii=False)
                if isinstance(value, dict)
                else str(value)
            )
            command.append(f"--{key}={encoded}")
    os.execve(sys.executable, command, environment)
