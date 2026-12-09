"""Prepare Swift JSONL files with resolved image paths."""

import json
from pathlib import Path
from urllib.parse import urlparse


def normalize_record(record, source, line):
    location = f"{source}:{line}"
    if not isinstance(record, dict) or not isinstance(record.get("messages"), list):
        raise ValueError(f"{location}: expected an object with messages")
    messages = record["messages"]
    if not messages or any(
        not isinstance(m, dict)
        or not isinstance(m.get("content"), str)
        or m.get("role") not in {"system", "user", "assistant", "tool"}
        for m in messages
    ):
        raise ValueError(
            f"{location}: messages need supported roles and string content"
        )
    if not any(m["role"] == "assistant" and m["content"].strip() for m in messages):
        raise ValueError(f"{location}: no nonempty assistant training target")
    images = record.get("images", [])
    if not isinstance(images, list) or not all(
        isinstance(p, str) and p for p in images
    ):
        raise ValueError(f"{location}: images must be a list of paths or URLs")
    placeholders = sum(m["content"].count("<image>") for m in messages)
    if placeholders != len(images):
        raise ValueError(
            f"{location}: {placeholders} image placeholders but {len(images)} images"
        )
    resolved = []
    for value in images:
        uri = urlparse(value)
        if uri.scheme == "data" or (uri.scheme and uri.netloc and uri.scheme != "file"):
            resolved.append(value)
            continue
        if uri.scheme == "file":
            raise ValueError(f"{location}: use a local path instead of file:// URI")
        path = Path(value).expanduser()
        path = (
            (source.parent / path).resolve()
            if not path.is_absolute()
            else path.resolve()
        )
        if not path.is_file():
            raise FileNotFoundError(f"{location}: image not found: {path}")
        resolved.append(str(path))
    if "images" in record:
        record["images"] = resolved
    return record


def prepare_split(sources, output, limit=None):
    """Write up to limit examples in source order."""
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    total = 0
    with output.open("wb") as target:
        for source in map(Path, sources):
            if limit is not None and total >= limit:
                break
            with source.open("rb") as stream:
                for line, raw in enumerate(stream, 1):
                    if not raw.strip():
                        continue
                    record = normalize_record(json.loads(raw), source, line)
                    encoded = (
                        json.dumps(record, ensure_ascii=False, separators=(",", ":"))
                        + "\n"
                    ).encode()
                    target.write(encoded)
                    total += 1
                    if limit is not None and total >= limit:
                        break
    if not total:
        raise ValueError(f"No training examples selected for {output.name}")
