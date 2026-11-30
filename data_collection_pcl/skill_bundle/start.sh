#!/usr/bin/env bash
set -euo pipefail
source "${PAOS_SKILL_ROOT:?}/runtime_env.sh"
exec "${A42_NODE_PYTHON:?Set A42_NODE_PYTHON}" "${PAOS_SKILL_ROOT:?}/start_check.py"
