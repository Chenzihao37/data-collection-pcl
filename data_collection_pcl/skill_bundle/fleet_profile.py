"""Opt-in 008 packaging, retaining the current scene + robot + shared gateway topology."""
from pathlib import Path
import shutil

import yaml

FLEET = Path(__file__).resolve().parents[1] / "fleet"


def add_provider(node, role):
    destination = node / "source/fleet"
    if role == "scene":
        destination.mkdir()
        for name in ("__init__.py", "assets.py", "assets.lock.json", "contracts.py", "endpoint.py"):
            shutil.copyfile(FLEET / name, destination / name)
    else:
        shutil.copytree(FLEET, destination, ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "tests"))
    launcher = node / node.name
    original = launcher.read_text()
    index = original.index("exec ")
    launcher.write_text(original[:index] + (
        'if [[ "${1:-}" == "--fleet" ]]; then\n'
        '  export PYTHONPATH="$TASK/source:$PYTHONPATH"\n'
        '  exec "${A42_NODE_PYTHON:?Set A42_NODE_PYTHON}" -B -m fleet.endpoint ' + role + '\n'
        'fi\n'
    ) + original[index:])


def add_profile(bundle, profiles):
    from data_collection_pcl.fleet.contracts import PROFILE, specs
    base = bundle / "profiles/native-team-scene"
    path = base.parent / PROFILE
    path.mkdir()
    flow = yaml.safe_load((base / "dataflow.yaml").read_text())
    for node in flow["nodes"]:
        if node["id"] in ("provider", "scene"):
            node["args"] = "--fleet"
    config = yaml.safe_load((base / "gateway.yaml").read_text())
    config["tools"]["specs"] = specs()
    for name, data in [("dataflow", flow), ("gateway", config)]:
        (path / (name + ".yaml")).write_text(yaml.safe_dump(data, sort_keys=False))
    profiles[PROFILE] = {
        **profiles["native-team-scene"], "dataflow": f"profiles/{PROFILE}/dataflow.yaml",
        "required_tools": [item["tool_id"] for item in specs()],
        "required_assets": [f"profiles/{PROFILE}/gateway.yaml"],
    }
    return PROFILE
