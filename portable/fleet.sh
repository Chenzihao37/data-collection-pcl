#!/usr/bin/env bash
set -euo pipefail
umask 077
root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
host="${PCL_HOST_ENV:-$root/portable/host.env}"
if [[ -f "$host" ]]; then
    set -a
    source "$host"
    set +a
fi
export PYTHONPATH="$root${PCL_CORE_SOURCE:+:$PCL_CORE_SOURCE}${PYTHONPATH:+:$PYTHONPATH}"
exec "${PCL_CORE_PYTHON:-python3}" -B "$root/portable/fleet.py" "$@"
