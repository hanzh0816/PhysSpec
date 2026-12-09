"""Read the small launcher schema without importing a training framework."""

import copy
import json
from pathlib import Path

from utils.paths import PROJECT_ROOT

DATASET_KEYS = {"train", "validation", "train_limit", "validation_limit"}
MANAGED_SWIFT = {
    "output_dir",
    "add_version",
    "dataset",
    "val_dataset",
    "split_dataset_ratio",
}


def write_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, default=str) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def apply_overrides(config, expressions):
    """Parse overrides; launcher and Swift validate their own configuration fields."""
    config = copy.deepcopy(config)
    for expression in expressions:
        key, separator, raw = expression.partition("=")
        parts = key.split(".")
        if not separator or any(not part for part in parts):
            raise ValueError(f"Expected dotted KEY=VALUE, got {expression!r}")
        try:
            value = json.loads(raw)
        except json.JSONDecodeError:
            value = raw
        node = config
        for part in parts[:-1]:
            if not isinstance(node, dict) or part not in node:
                raise ValueError(f"Unknown override path: {key}")
            node = node[part]
        if not isinstance(node, dict):
            raise ValueError(f"Override parent is not an object: {key}")
        leaf = parts[-1]
        if leaf not in node and not (
            parts[0] == "swift"
            or (len(parts) == 2 and parts[0] == "dataset" and leaf in DATASET_KEYS)
        ):
            raise ValueError(f"Unknown override key: {key}")
        node[leaf] = value
    return config


def load_config(path, expressions=()):
    config = json.loads(Path(path).read_text())
    if not isinstance(config, dict):
        raise ValueError("Configuration must be a JSON object")
    config = apply_overrides({"name": "qwen3vl"} | config, expressions)
    unknown = set(config) - {"name", "dataset", "swift"}
    if unknown:
        raise ValueError(f"Unknown configuration keys: {sorted(unknown)}")
    if not isinstance(config["name"], str) or not config["name"].strip():
        raise ValueError("name must be a nonempty string")
    for key in ("dataset", "swift"):
        if not isinstance(config.get(key), dict):
            raise ValueError(f"{key} must be an object")
    dataset = config["dataset"]
    unknown = set(dataset) - DATASET_KEYS
    if unknown:
        raise ValueError(f"Unknown dataset keys: {sorted(unknown)}")
    for split in ("train", "validation"):
        paths = dataset.get(split)
        if paths is None:
            raise ValueError(f"dataset.{split} is required")
        paths = [paths] if isinstance(paths, str) else paths
        if (
            not isinstance(paths, list)
            or not paths
            or not all(isinstance(p, str) and p for p in paths)
        ):
            raise ValueError(f"dataset.{split} must be a path or a nonempty list of paths")
        dataset[split] = [
            str((PROJECT_ROOT / Path(p).expanduser()).resolve()) for p in paths
        ]
        for item in dataset[split]:
            if not Path(item).is_file():
                raise FileNotFoundError(item)
        limit = dataset.get(split + "_limit")
        if limit is not None and (type(limit) is not int or limit < 1):
            raise ValueError(
                f"dataset.{split}_limit must be a positive integer or null"
            )
    conflict = MANAGED_SWIFT & config["swift"].keys()
    if conflict:
        raise ValueError(
            f"Launcher manages these swift keys; remove them: {sorted(conflict)}"
        )
    model = config["swift"].get("model")
    if not isinstance(model, str) or not model:
        raise ValueError("swift.model is required")
    model_path = PROJECT_ROOT / Path(model).expanduser()
    if model.startswith(("/", "./", "../", "~")) or model_path.exists():
        if not model_path.is_dir():
            raise FileNotFoundError(model_path)
        config["swift"]["model"] = str(model_path.resolve())
    return config
