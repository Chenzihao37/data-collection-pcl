#!/usr/bin/env bash
# Launch with linked Isaac Python; changes only this process environment.
set -euo pipefail
TASK="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT="$(cd -- "$TASK/.." && pwd)"
REPOSITORY="$(cd -- "$TASK/../../.." && pwd)"
ISAAC_LINK="$(readlink -f -- "$TASK/local/deps/isaacsim")"
PYTHON_LINK="$(readlink -f -- "$TASK/local/deps/python_env")"
if [[ ! -f "$ISAAC_LINK/setup_conda_env.sh" || ! -x "$PYTHON_LINK/bin/python" ]]; then
  echo "Run the Data Collection-PCL configure command first; see README_zh.md." >&2
  exit 2
fi
A42_PREVIOUS=""
A42_BACKEND="cart"
for A42_ARGUMENT in "$@"; do
  if [[ "$A42_PREVIOUS" == "--backend" ]]; then A42_BACKEND="$A42_ARGUMENT"; fi
  A42_PREVIOUS="$A42_ARGUMENT"
done
if [[ "$A42_BACKEND" == "r1pro" ]]; then
  OG_LINK="$(readlink -f -- "$TASK/local/deps/og_python_env")"
  SOURCE_LINK="$(readlink -f -- "$TASK/local/deps/source_root")"
  if [[ ! -x "$OG_LINK/bin/python" ]]; then
    echo "Run configure-legacy with the original OmniGibson environment first." >&2
    exit 2
  fi
  exec env -i HOME="$HOME" USER="${USER:-user}" LANG=C.UTF-8 \
    PATH="$OG_LINK/bin:/usr/bin:/bin" PYTHONEXE="$OG_LINK/bin/python" \
    PYTHONPATH="$PROJECT:$REPOSITORY" PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 \
    OMNIGIBSON_HEADLESS=1 OMNIGIBSON_DATA_PATH="$SOURCE_LINK/og51_datasets" \
    TORCH_COMPILE_DISABLE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
    bash "$ISAAC_LINK/python.sh" -B -m data_collection_pcl "$@"
fi
exec env -i HOME="$HOME" USER="${USER:-user}" LANG=C.UTF-8 \
  PATH="$PYTHON_LINK/bin:/usr/bin:/bin" CONDA_PREFIX="$PYTHON_LINK" \
  ISAAC_SIM_ROOT="$ISAAC_LINK" PYTHONPATH="$PROJECT:$REPOSITORY" \
  PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 \
  OMP_NUM_THREADS=2 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  bash -c 'set +u; source "$ISAAC_SIM_ROOT/setup_conda_env.sh"; set -u
    exec python -B -m data_collection_pcl "$@"' bash "$@"
