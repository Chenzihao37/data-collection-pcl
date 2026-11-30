#!/usr/bin/env bash
# The operator's config belongs to the Core instance, beside skills/ and run/.
if [[ -n "${PAOS_SKILL_ROOT:-}" ]]; then
    a42_deployment="${PAOS_SKILL_ROOT}/../../deployments/${PAOS_SKILL_ROOT##*/}/runtime.env"
elif [[ -n "${A42_RUNTIME_ENV:-}" ]]; then
    a42_deployment="$A42_RUNTIME_ENV"
else
    a42_deployment=""
fi
if [[ -n "$a42_deployment" ]]; then
    if [[ ! -r "$a42_deployment" ]]; then
        printf 'A42 deployment file not readable: %s\n' "$a42_deployment" >&2
        exit 1
    fi
    # This is a local, operator-controlled configuration file.
    source "$a42_deployment"
fi
unset a42_deployment
