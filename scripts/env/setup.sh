#!/usr/bin/env bash
set -euo pipefail

project_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
bootstrap_python="${PHYS_SPEC_PYTHON:-python3}"

"$bootstrap_python" -c 'import sys; assert sys.version_info >= (3, 11), "PhysSpec requires Python >= 3.11; set PHYS_SPEC_PYTHON to a suitable interpreter"'
if [[ ! -x "$project_dir/.venv/bin/python" ]]; then
  "$bootstrap_python" -m venv "$project_dir/.venv"
fi
requirements_file="$project_dir/requirements.txt"
if [[ -f "$project_dir/requirements.lock.txt" ]]; then
  requirements_file="$project_dir/requirements.lock.txt"
fi
"$project_dir/.venv/bin/python" -m pip install --only-binary=:all: -r "$requirements_file"
"$project_dir/.venv/bin/python" -m pip check
