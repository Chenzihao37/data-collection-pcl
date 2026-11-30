#!/usr/bin/env bash
set -euo pipefail
TASK="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
CORE_PYTHON="${A42_CORE_PYTHON:-$TASK/../local/core_env/bin/python}"
exec "$CORE_PYTHON" -B "$TASK/paos.py" "$@"
