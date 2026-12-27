#!/usr/bin/env bash
set -euo pipefail
TASK="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
STATE="$(dirname -- "$TASK")"
mkdir -p "$STATE/tmp" "$STATE/cache/home" "$STATE/runs" "$STATE/evidence"
ulimit -c 0
if [[ ${1:-} == --vlm-smoke ]]; then
    shift
    status=0
    for scene in blocked clear; do
        bash "$TASK/native.sh" --vlm-case "$scene" "$@" || status=1
    done
    exit "$status"
fi
entry="$TASK/native_entry.py"
if [[ ${1:-} == --vlm-case ]]; then
    entry="$TASK/verify_central_vlm.py"
    shift
    set -- --case "$@"
fi
exec env -i HOME="$STATE/cache/home" USER=user LANG=C.UTF-8 \
 PATH=/Embodied_AI/miniconda3/envs/internutopia311/bin:/Embodied_AI/miniconda3/envs/fabrica/bin:/usr/bin:/bin \
 CONDA_PREFIX=/Embodied_AI/miniconda3/envs/internutopia311 ISAAC_SIM_ROOT=/home/user/isaacsim-5.1.0 \
 A42_GPU_DYNAMICS="${A42_GPU_DYNAMICS:-0}" A42_REVISION_ROOT="$STATE" GIT_PYTHON_REFRESH=quiet TMPDIR="$STATE/tmp" XDG_CACHE_HOME="$STATE/cache" \
 XDG_DATA_HOME="$STATE/cache/data" XDG_CONFIG_HOME="$STATE/cache/config" XDG_STATE_HOME="$STATE/cache/state" \
 CUDA_CACHE_PATH="$STATE/cache/cuda" MPLCONFIGDIR="$STATE/cache/matplotlib" \
 OMP_NUM_THREADS=2 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
 bash -c 'set -e; set +u; source "$ISAAC_SIM_ROOT/setup_conda_env.sh"; set -u
 export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
 export PYTHONPATH="/home/user/work/_reproduce_isaac601_20261014/deps:/home/user/beam portable validation 20261026/deps:$A42_REVISION_ROOT/local/baseline/runtime:$A42_REVISION_ROOT/local/deps/site-packages:$PYTHONPATH"
 if [[ "$1" == */verify_central_vlm.py ]]; then
     export LD_PRELOAD="$CONDA_PREFIX/lib/libstdc++.so.6"
 fi
 exec python -B "$@"' bash "$entry" "$@"
