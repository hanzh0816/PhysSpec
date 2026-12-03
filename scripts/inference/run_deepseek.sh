#!/usr/bin/env bash
set -euo pipefail
project_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
source "$project_dir/scripts/env/activate.sh"
# Credentials stay in the existing shell configuration and process environment.
# Suppress rc startup output, including possible shell tracing, before execution.
exec zsh -f -c 'source "$HOME/.zshrc" >/dev/null 2>&1; unsetopt XTRACE; exec "$@"' \
  physspec_deepseek "$project_dir/.venv/bin/python" \
  "$project_dir/scripts/inference/deepseek.py" "$@"
