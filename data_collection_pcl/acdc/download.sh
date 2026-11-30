#!/usr/bin/env bash
# Download only the requested ACDC resources. Partial downloads stay on the mount.
set -euo pipefail
root="${PCL_ACDC_ROOT:?Set PCL_ACDC_ROOT to the ACDC data directory on a mounted disk}"
mkdir -p "$root"/{checkpoints,datasets,cache/torch/hub/checkpoints}

fetch() {
    local target="$root/$1" expected="$2"
    shift 2
    if [[ -f "$target" && "$(stat -c '%s' "$target")" == "$expected" ]]; then
        printf 'Ready %s\n' "$target"
        return
    fi
    if [[ -e "$target" ]]; then
        printf 'Unexpected file size at %s. Move it aside before retrying.\n' "$target" >&2
        return 1
    fi
    local partial="$target.part"
    local url tool="${PCL_DOWNLOAD_TOOL:-curl}"
    case "$tool" in
        curl|wget) command -v "$tool" >/dev/null || { printf 'Missing downloader: %s\n' "$tool" >&2; return 1; } ;;
        *) printf 'PCL_DOWNLOAD_TOOL must be curl or wget\n' >&2; return 1 ;;
    esac
    if [[ -f "$partial" && "$(stat -c '%s' "$partial")" -gt "$expected" ]]; then
        printf 'Partial file is larger than expected: %s. Move it aside before retrying.\n' "$partial" >&2
        return 1
    fi
    for url in "$@"; do
        if [[ -f "$partial" && "$(stat -c '%s' "$partial")" == "$expected" ]]; then
            break
        fi
        printf 'Downloading with %s: %s\n' "$tool" "$url"
        if [[ "$tool" == wget ]]; then
            wget --continue --tries=3 --timeout=30 --retry-connrefused \
                --output-document="$partial" "$url" || true
        else
            curl --http1.1 --fail --location --retry 3 --retry-all-errors \
                --connect-timeout 15 --speed-limit 1024 --speed-time 60 \
                --continue-at - --output "$partial" "$url" || true
        fi
    done
    if [[ ! -f "$partial" || "$(stat -c '%s' "$partial")" != "$expected" ]]; then
        printf 'Download incomplete. Progress kept at %s; rerun to resume.\n' "$partial" >&2
        return 1
    fi
    mv -- "$partial" "$target"
    printf 'Ready %s\n' "$target"
}

case "${1:-help}" in
    weights)
        fetch checkpoints/groundingdino_swint_ogc.pth 693997677 \
          https://github.com/IDEA-Research/GroundingDINO/releases/download/v0.1.0-alpha/groundingdino_swint_ogc.pth
        fetch checkpoints/sam2_hiera_large.pt 897952466 \
          https://dl.fbaipublicfiles.com/segment_anything_2/072824/sam2_hiera_large.pt
        fetch checkpoints/depth_anything_v2_metric_hypersim_vitl.pth 1341401882 \
          https://huggingface.co/depth-anything/Depth-Anything-V2-Metric-Hypersim-Large/resolve/main/depth_anything_v2_metric_hypersim_vitl.pth
        fetch cache/torch/hub/checkpoints/dinov2_vits14_pretrain.pth 88283115 \
          https://dl.fbaipublicfiles.com/dinov2/dinov2_vits14/dinov2_vits14_pretrain.pth
        fetch cache/torch/hub/checkpoints/paramnet_360cities_edina_rpfpp.pth 837147876 \
          https://huggingface.co/spaces/jinlinyi/PerspectiveFields/resolve/main/models/paramnet_360cities_edina_rpfpp.pth
        ;;
    acdc-assets)
        fetch datasets/acdc_assets.zip 45072937462 \
          https://storage.googleapis.com/gibson_scenes/acdc_assets.zip
        ;;
    behavior-assets)
        hf_endpoint="${PCL_HF_ENDPOINT:-https://huggingface.co}"
        fetch datasets/behavior-1k-assets-3.9.0.zip 31457673073 \
          "${hf_endpoint%/}/datasets/behavior-1k/zipped-datasets/resolve/main/behavior-1k-assets-3.9.0.zip?download=true" \
          https://hf-mirror.com/datasets/behavior-1k/zipped-datasets/resolve/main/behavior-1k-assets-3.9.0.zip?download=true
        ;;
    *)
        printf '%s\n' 'Usage: PCL_ACDC_ROOT=/mount/path bash download.sh weights|acdc-assets|behavior-assets'
        printf '%s\n' 'Optional: PCL_DOWNLOAD_TOOL=curl|wget PCL_HF_ENDPOINT=https://hf-mirror.com'
        ;;
esac
