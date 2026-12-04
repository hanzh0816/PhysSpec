#!/usr/bin/env bash
set -euo pipefail
project_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
source "$project_dir/scripts/env/activate.sh"
# Read API credentials from the caller's environment.
exec python "$project_dir/scripts/inference/deepseek.py" "$@"
