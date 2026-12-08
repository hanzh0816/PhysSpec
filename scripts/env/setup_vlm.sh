#!/usr/bin/env bash
set -euo pipefail

project_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
vlm_env="$project_dir/.venv-vlm"
vlm_python="3.11"
torch_index_url=""
index_url=""
constraints=()
requirements=(-r "$project_dir/requirements/vlm.txt")

usage() {
  cat <<'EOF'
Usage: bash scripts/env/setup_vlm.sh [options]

Create an independent ms-swift environment; never modifies the datagen .venv.
Versions are resolved for this host, without using the project's uv.lock.

  --env PATH              Environment directory (default: PROJECT/.venv-vlm)
  --python VERSION        Python major.minor[.patch] (default: 3.11)
  --torch-index-url URL   PyTorch wheel index for this host's CUDA/driver setup
  --index-url URL         Package index/mirror (otherwise use uv's defaults)
  --constraint FILE       Optional per-host version constraints; repeatable
  --requirements FILE     Additional requirements; repeatable
  -h, --help              Show this help

Install uv first: https://docs.astral.sh/uv/getting-started/installation/
Select compatible torch/torchvision wheels for each machine; CUDA indexes and
package versions are intentionally not fixed across 4090, B300 and A800 hosts.
Constraints apply to both the PyTorch and training dependency installation.
An existing environment is reused only if its Python matches --python.
EOF
}

require_value() {
  if [[ $# -lt 2 || -z "$2" || "$2" == --* ]]; then
    printf 'Missing value for %s\n' "$1" >&2
    exit 2
  fi
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --env) require_value "$@"; vlm_env="$2"; shift 2 ;;
    --python) require_value "$@"; vlm_python="$2"; shift 2 ;;
    --torch-index-url) require_value "$@"; torch_index_url="$2"; shift 2 ;;
    --index-url) require_value "$@"; index_url="$2"; shift 2 ;;
    --constraint) require_value "$@"; constraints+=(-c "$2"); shift 2 ;;
    --requirements) require_value "$@"; requirements+=(-r "$2"); shift 2 ;;
    -h|--help) usage; exit 0 ;;
    *) printf 'Unknown option: %s\n' "$1" >&2; usage >&2; exit 2 ;;
  esac
done

if ! command -v uv >/dev/null 2>&1; then
  printf '%s\n' 'Install uv first: https://docs.astral.sh/uv/getting-started/installation/' >&2
  exit 1
fi
if [[ ! "$vlm_python" =~ ^[0-9]+\.[0-9]+(\.[0-9]+)?$ ]]; then
  printf 'Expected a Python major.minor[.patch] version, got: %s\n' "$vlm_python" >&2
  exit 2
fi
vlm_env="$(realpath -m -- "$vlm_env")"
if [[ "$vlm_env" == "$(realpath -m -- "$project_dir/.venv")" ]]; then
  printf '%s\n' 'Refusing to use the datagen .venv; select a separate --env.' >&2
  exit 2
fi
if [[ -e "$vlm_env" ]]; then
  if [[ ! -f "$vlm_env/pyvenv.cfg" || ! -x "$vlm_env/bin/python" ]]; then
    printf 'Existing path is not a usable virtual environment: %s\n' "$vlm_env" >&2
    exit 1
  fi
  "$vlm_env/bin/python" - "$vlm_python" <<'PY'
import sys

requested = tuple(map(int, sys.argv[1].split(".")))
actual = sys.version_info[:len(requested)]
if actual != requested:
    sys.exit(f"Existing environment uses Python {sys.version.split()[0]}; "
             f"requested {sys.argv[1]}. Select another --env or matching --python.")
PY
else
  uv venv --python "$vlm_python" "$vlm_env"
fi

package_index=()
torch_index=()
if [[ -n "$index_url" ]]; then
  package_index=(--index-url "$index_url")
  torch_index=(--index-url "$index_url")
fi
if [[ -n "$torch_index_url" ]]; then
  torch_index=(--index-url "$torch_index_url")
fi

uv pip install --python "$vlm_env/bin/python" "${torch_index[@]}" \
  "${constraints[@]}" torch torchvision
uv pip install --python "$vlm_env/bin/python" "${package_index[@]}" \
  "${constraints[@]}" "${requirements[@]}" -e "$project_dir"
printf '\nTraining environment ready: %s\nActivate with: source %q %q\n' \
  "$vlm_env" "$project_dir/scripts/env/activate_vlm.sh" "$vlm_env"
