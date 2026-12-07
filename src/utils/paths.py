"""Allocate experiment directories by Shanghai date, category, and start time."""

from datetime import datetime
from pathlib import Path
import re
from zoneinfo import ZoneInfo

PROJECT_ROOT = Path(__file__).resolve().parents[2]
OUTPUT_ROOT = PROJECT_ROOT / "outputs"
OUTPUT_TIMEZONE = ZoneInfo("Asia/Shanghai")


def create_output_dir(path: Path | None, category: str, label: str) -> Path:
    """Use an empty explicit path or atomically reserve a new dated run directory."""
    if path is not None:
        output = path.expanduser().resolve()
        output.mkdir(parents=True, exist_ok=True)
        if any(output.iterdir()):
            raise FileExistsError(
                f"Output directory is not empty; choose a new --output-dir: {output}"
            )
        return output

    if not re.fullmatch(r"[A-Za-z0-9_-]+", category):
        raise ValueError("Output category must be a single directory name")
    safe_label = re.sub(r"[^A-Za-z0-9_-]+", "_", label).strip("_") or "run"
    now = datetime.now(OUTPUT_TIMEZONE)
    parent = OUTPUT_ROOT / now.strftime("%Y-%m-%d") / category
    parent.mkdir(parents=True, exist_ok=True)
    basename = f"{now:%H%M%S}_{safe_label}"
    attempt = 1
    while True:
        suffix = "" if attempt == 1 else f"_{attempt:02d}"
        output = parent / f"{basename}{suffix}"
        try:
            output.mkdir(exist_ok=False)
        except FileExistsError:
            attempt += 1
        else:
            return output
