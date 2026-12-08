"""Build portable Swift manifests while preserving source examples."""

import hashlib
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
    """Limit deterministically across ordered sources; hash all source bytes."""
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    total = 0
    source_records = []
    target_hash = hashlib.sha256()
    with output.open("wb") as target:
        for source in map(Path, sources):
            digest = hashlib.sha256()
            rows = selected = 0
            with source.open("rb") as stream:
                for line, raw in enumerate(stream, 1):
                    digest.update(raw)
                    if not raw.strip():
                        continue
                    rows += 1
                    if limit is not None and total >= limit:
                        continue
                    try:
                        record = json.loads(raw)
                    except (json.JSONDecodeError, UnicodeDecodeError) as error:
                        raise ValueError(
                            f"{source}:{line}: invalid JSON: {error}"
                        ) from error
                    record = normalize_record(record, source, line)
                    encoded = (
                        json.dumps(record, ensure_ascii=False, separators=(",", ":"))
                        + "\n"
                    ).encode()
                    target.write(encoded)
                    target_hash.update(encoded)
                    total += 1
                    selected += 1
            source_records.append(
                {
                    "path": str(source),
                    "sha256": digest.hexdigest(),
                    "rows": rows,
                    "selected_rows": selected,
                }
            )
    if not total:
        raise ValueError(f"No training examples selected for {output.name}")
    return {
        "sources": source_records,
        "path": str(output),
        "rows": total,
        "sha256": target_hash.hexdigest(),
        "limit": limit,
    }
