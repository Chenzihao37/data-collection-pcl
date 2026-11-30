#!/usr/bin/env bash
set -euo pipefail
umask 077
if [[ $# -gt 1 || ( $# -eq 1 && "$1" != --behavior-only ) ]]; then
    printf 'Usage: %s [--behavior-only]\n' "$0" >&2
    exit 2
fi
root="${PCL_ACDC_ROOT:?Set PCL_ACDC_ROOT to the mounted ACDC data directory}"
source_root="${PCL_ACDC_SOURCE:-$root/src/digital-cousins}"
og_root="${PCL_ACDC_OG_DATA:-$root/datasets/omnigibson}"
mkdir -p "$og_root"
install_archive() {
    local archive="$1" bytes="$2" destination="$3" member="$4"
    if [[ -e "$destination/$member" ]]; then
        printf 'Ready %s\n' "$destination"
        return
    fi
    if [[ -e "$destination" ]]; then
        printf 'Existing incomplete asset directory %s. Move it aside before retrying.\n' "$destination" >&2
        return 1
    fi
    if [[ ! -f "$archive" || "$(stat -c '%s' "$archive")" != "$bytes" ]]; then
        printf 'Waiting for complete archive %s\n' "$archive" >&2
        return 1
    fi
    local staging
    staging="$(mktemp -d "$destination.unpack.XXXXXX")"
    chmod 700 "$staging"
    unzip -q "$archive" -d "$staging"
    if [[ ! -e "$staging/$member" ]]; then
        printf 'Expected asset layout is missing in %s\n' "$staging" >&2
        return 1
    fi
    mv -T -- "$staging" "$destination"
    printf 'Ready %s\n' "$destination"
}

if [[ $# -eq 0 ]]; then
    install_archive "$root/datasets/acdc_assets.zip" 45072937462 \
        "$root/datasets/acdc-reference" assets/articulation_info.json
    if [[ ! -e "$source_root/assets" && ! -L "$source_root/assets" ]]; then
        ln -s "$root/datasets/acdc-reference/assets" "$source_root/assets"
    fi
fi
install_archive "$root/datasets/behavior-1k-assets-3.9.0.zip" 31457673073 \
    "$og_root/behavior-1k-assets" objects
