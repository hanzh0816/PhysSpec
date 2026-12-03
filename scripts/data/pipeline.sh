#!/usr/bin/env bash
set -e
physspec_project="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
source "$physspec_project/scripts/env/activate.sh"
exec python -m physspec_data "$@"
