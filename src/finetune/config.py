"""Read the small launcher schema without importing a training framework."""

import copy
from datetime import datetime, timezone
import json
from pathlib import Path
import re

MANAGED_SWIFT = {
    "output_dir",
    "add_version",
    "dataset",
    "val_dataset",
    "split_dataset_ratio",
}


def timestamp():
    return datetime.now(timezone.utc).isoformat()


def write_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, default=str) + "\n"
    )
    temporary.replace(path)


def apply_overrides(config, expressions):
    """Existing types are checked; native Swift and environment keys may be added."""
    config = copy.deepcopy(config)
    changes = []
    for expression in expressions:
        key, separator, raw = expression.partition("=")
        parts = key.split(".")
        if not separator or any(not part for part in parts):
            raise ValueError(f"Expected dotted KEY=VALUE, got {expression!r}")
        try:
            value = json.loads(raw)
        except json.JSONDecodeError:
            value = raw
        if len(parts) == 2 and parts[0] == "env" and not isinstance(value, str):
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
            parts[0] == "swift" or (len(parts) == 2 and parts[0] == "env")
        ):
            raise ValueError(f"Unknown override key: {key}")
        previous = node.get(leaf)
        if previous is not None and value is not None:
            numeric = type(previous) in (int, float) and type(value) in (int, float)
            dataset_paths = key in {
                "dataset.train",
                "dataset.validation",
            } and isinstance(value, (str, list))
            if not numeric and not dataset_paths and type(previous) is not type(value):
                raise ValueError(
                    f"Override {key} expects {type(previous).__name__}, got {type(value).__name__}"
                )
            if type(previous) is int and type(value) is float:
                raise ValueError(f"Override {key} expects an integer")
        node[leaf] = value
        changes.append({"key": key, "value": value, "expression": expression})
    return config, changes


def load_config(path, expressions=()):
    source = json.loads(Path(path).read_text())
    if not isinstance(source, dict):
        raise ValueError("Configuration must be a JSON object")
    defaults = {"name": "qwen3vl", "env": {}} | source
    if isinstance(defaults.get("dataset"), dict):
        defaults["dataset"] = {
            "validation": None,
            "train_limit": None,
            "validation_limit": None,
        } | defaults["dataset"]
    config, changes = apply_overrides(defaults, expressions)
    unknown = set(config) - {"name", "dataset", "swift", "env"}
    if unknown:
        raise ValueError(f"Unknown configuration keys: {sorted(unknown)}")
    config.setdefault("name", "qwen3vl")
    config.setdefault("env", {})
    if not isinstance(config["name"], str) or not config["name"].strip():
        raise ValueError("name must be a nonempty string")
    for key in ("dataset", "swift", "env"):
        if not isinstance(config.get(key), dict):
            raise ValueError(f"{key} must be an object")
    dataset = config["dataset"]
    unknown = set(dataset) - {"train", "validation", "train_limit", "validation_limit"}
    if unknown:
        raise ValueError(f"Unknown dataset keys: {sorted(unknown)}")
    for split in ("train", "validation"):
        paths = dataset.get(split)
        if paths is None:
            if split == "train":
                raise ValueError("dataset.train is required")
            dataset[split] = None
        else:
            paths = [paths] if isinstance(paths, str) else paths
            if (
                not isinstance(paths, list)
                or not paths
                or not all(isinstance(p, str) and p for p in paths)
            ):
                raise ValueError(
                    f"dataset.{split} must be a path or a nonempty list of paths"
                )
            dataset[split] = [str(Path(p).expanduser().resolve()) for p in paths]
            for item in dataset[split]:
                if not Path(item).is_file():
                    raise FileNotFoundError(item)
        limit = dataset.setdefault(split + "_limit", None)
        if limit is not None and (type(limit) is not int or limit < 1):
            raise ValueError(
                f"dataset.{split}_limit must be a positive integer or null"
            )
    conflict = MANAGED_SWIFT & config["swift"].keys()
    if conflict:
        raise ValueError(
            f"Launcher manages these swift keys; remove them: {sorted(conflict)}"
        )
    for key in config["swift"]:
        if not re.fullmatch(r"[a-z][a-z0-9_]*", key):
            raise ValueError(f"Invalid Swift argument name: {key}")
    model = config["swift"].get("model")
    if not isinstance(model, str) or not model:
        raise ValueError("swift.model is required")
    if model.startswith(("/", "./", "../", "~")) or Path(model).exists():
        model_path = Path(model).expanduser().resolve()
        if not model_path.is_dir():
            raise FileNotFoundError(model_path)
        config["swift"]["model"] = str(model_path)
    for key, value in config["env"].items():
        if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", key) or not isinstance(
            value, str
        ):
            raise ValueError("env must map valid environment variable names to strings")
        if key in {"WORLD_SIZE", "RANK", "LOCAL_RANK"}:
            raise ValueError(
                f"Distributed launch variable {key} is not configurable here"
            )
    return source, config, changes
