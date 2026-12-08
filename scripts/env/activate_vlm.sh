#!/usr/bin/env bash
# Source this file from bash or zsh; optionally pass the environment directory.
if [[ -n "${BASH_VERSION:-}" ]]; then
  physspec_vlm_source="${BASH_SOURCE[0]}"
elif [[ -n "${ZSH_VERSION:-}" ]]; then
  physspec_vlm_source="${(%):-%x}"
else
  printf '%s\n' 'Source this script from bash or zsh.' >&2
  return 1 2>/dev/null || exit 1
fi
physspec_vlm_root="$(cd -- "$(dirname -- "$physspec_vlm_source")/../.." && pwd)"
physspec_vlm_env="${1:-$physspec_vlm_root/.venv-vlm}"
if [[ ! -f "$physspec_vlm_env/bin/activate" ]]; then
  printf 'Missing training environment: %s; run bash scripts/env/setup_vlm.sh first.\n' \
    "$physspec_vlm_env" >&2
  unset physspec_vlm_root physspec_vlm_source physspec_vlm_env
  return 1 2>/dev/null || exit 1
fi
source "$physspec_vlm_env/bin/activate"
unset physspec_vlm_root physspec_vlm_source physspec_vlm_env
