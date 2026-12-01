#!/usr/bin/env bash
set -euo pipefail
umask 077
pcl_here="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
pcl_bundle="$pcl_here/../example/data-collection-pcl/data_collection_pcl/skill_bundle"
if [[ ! -f "$pcl_bundle/paos.sh" ]]; then
    pcl_bundle="$pcl_here/../data_collection_pcl/skill_bundle"
fi
pcl_host="${PCL_HOST_ENV:-$pcl_here/host.env}"
if [[ -f "$pcl_host" ]]; then
    source "$pcl_host"
fi
pcl_python="${PCL_CORE_PYTHON:-python}"
pcl_state="${PCL_STATE:-$pcl_here/.pcl-state}"
mkdir -p "$pcl_state"/{bin,instance}
export A42_STATE_DIR="$(cd -- "$pcl_state" && pwd)"
export A42_CORE_PYTHON="$(command -v "$pcl_python")"
pcl_dora="${PCL_DORA:-$(command -v dora || true)}"
if [[ -n "$pcl_dora" && ! -e "$A42_STATE_DIR/bin/dora" ]]; then
    ln -s "$(realpath "$pcl_dora")" "$A42_STATE_DIR/bin/dora"
fi
if [[ ! -f "$A42_STATE_DIR/instance/config.json" ]]; then
    printf '{}\n' > "$A42_STATE_DIR/instance/config.json"
fi
export A42_NODE_PYTHON="${PCL_NODE_PYTHON:-$A42_STATE_DIR/node_env/bin/python}"

case "${1:-help}" in
    bootstrap-node)
        exec "$A42_CORE_PYTHON" "$pcl_bundle/bootstrap.py" --state "$A42_STATE_DIR" \
            --python312 "${PCL_PYTHON312:-$(command -v python3.12)}"
        ;;
    install)
        shift
        "$A42_CORE_PYTHON" -c 'import PhyAgentOS'
        exec "$A42_CORE_PYTHON" "$pcl_bundle/install.py" --receipt "$pcl_here/../build_receipt.json" \
            --artifacts "$pcl_here/../artifacts" "$@"
        ;;
    configure)
        shift
        exec "$A42_CORE_PYTHON" "$pcl_here/configure.py" "$@"
        ;;
    agent)
        for pcl_arg in "$@"; do
            if [[ "$pcl_arg" == --image || "$pcl_arg" == --image=* ]]; then
                shift
                exec "$A42_CORE_PYTHON" "$pcl_bundle/../acdc/multimodal.py" "$@"
            fi
        done
        exec bash "$pcl_bundle/paos.sh" "$@"
        ;;
    acdc-doctor)
        shift
        exec "$A42_CORE_PYTHON" "$pcl_bundle/../acdc/multimodal.py" doctor "$@"
        ;;
    behavior-catalog)
        shift
        exec "$A42_CORE_PYTHON" "$pcl_bundle/../behavior_scene.py" "$@"
        ;;
    acdc-submit)
        shift
        exec "$A42_CORE_PYTHON" "$pcl_bundle/../acdc/submit_scene.py" "$@"
        ;;
    tabletop-layout)
        shift
        pcl_vision_python="${PCL_ACDC_PYTHON:-${PCL_ACDC_ROOT:+$PCL_ACDC_ROOT/envs/acdc-isaac51/bin/python}}"
        exec "${pcl_vision_python:-$A42_CORE_PYTHON}" "$pcl_bundle/../acdc/tabletop_transfer.py" "$@"
        ;;
    acdc)
        shift
        exec "$A42_CORE_PYTHON" "$pcl_bundle/../acdc/import_scene.py" "$@"
        ;;
    help|-h|--help)
        printf '%s\n' 'bash portable/pcl.sh bootstrap-node | install | configure contact|full | acdc … | behavior-catalog … | tabletop-layout … | acdc-submit … | skill … | agent …'
        ;;
    *)
        exec bash "$pcl_bundle/paos.sh" "$@"
        ;;
esac
