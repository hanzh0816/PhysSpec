#!/usr/bin/env bash
# Source this file to activate both Python and the project's headless renderer.
if [[ -n "${BASH_VERSION:-}" ]]; then
  physspec_source="${BASH_SOURCE[0]}"
elif [[ -n "${ZSH_VERSION:-}" ]]; then
  physspec_source="${(%):-%x}"
else
  printf '%s\n' 'Source this script from bash or zsh.' >&2
  return 1 2>/dev/null || exit 1
fi
physspec_root="$(cd -- "$(dirname -- "$physspec_source")/../.." && pwd)"
if [[ ! -f "$physspec_root/.venv/bin/activate" ]]; then
  printf '%s\n' 'Missing .venv; run bash scripts/env/setup.sh first.' >&2
  return 1 2>/dev/null || exit 1
fi
source "$physspec_root/.venv/bin/activate"
export PYTHONPATH="$physspec_root/src${PYTHONPATH:+:$PYTHONPATH}"
export MUJOCO_GL="${MUJOCO_GL:-egl}"
# Delta has NVIDIA's EGL library but lacks its system GLVND vendor JSON.
# Register that existing library for this process without changing /etc or /usr.
if [[ "$MUJOCO_GL" == egl && -r /proc/driver/nvidia/version ]]; then
  export __EGL_VENDOR_LIBRARY_FILENAMES="${__EGL_VENDOR_LIBRARY_FILENAMES:-$physspec_root/config/nvidia_egl.json}"
fi
unset physspec_root physspec_source
