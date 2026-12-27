"""Build real, content-pinned Node archives and an installable Data Collection-PCL Skill v2 bundle."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import importlib.util
import io
import json
import os
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path
from tempfile import TemporaryDirectory

import yaml
from scene_profile import make_contact_profile, make_profiles, make_training_profile, scene_node

ROOT = Path(__file__).resolve().parent
ADAPTER = ROOT.parent
STATE = Path(os.environ.get("A42_BUILD_STATE", ROOT / "local")).resolve()
SKILL_NAME = "data-collection-pcl"
GATEWAY_COMMIT = "5aaa9d16aff1c1b689dbb53acbcdef406dcb8d97"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def archive_tree(source, target):
    with target.open("xb") as raw, gzip.GzipFile(fileobj=raw, mode="wb", mtime=0) as compressed:
        with tarfile.open(fileobj=compressed, mode="w") as bundle:
            for path in sorted(source.rglob("*")):
                if path.is_symlink():
                    raise RuntimeError("Node source must not contain symlinks")
                if not path.is_file():
                    continue
                data = path.read_bytes()
                info = tarfile.TarInfo(source.name + "/" + str(path.relative_to(source)))
                info.size = len(data)
                info.mode = 0o755 if path.name == source.name else 0o644
                bundle.addfile(info, io.BytesIO(data))


def node_artifact(name, tree, version):
    manifest = tree / "source-manifest.json"
    inventory = {
        str(path.relative_to(tree)): sha(path)
        for path in sorted(tree.rglob("*"))
        if path.is_file() and path != manifest
    }
    manifest.write_text(json.dumps(inventory, indent=2) + "\n")
    artifact_id = f"{name}-{version}-linux-x86_64"
    archive = STATE / "artifacts" / (artifact_id + ".tar.gz")
    with TemporaryDirectory(prefix=".node-build-", dir=archive.parent) as staging:
        candidate = Path(staging) / archive.name
        archive_tree(tree, candidate)
        checksum = sha(candidate)
        try:
            os.link(candidate, archive)
        except FileExistsError:
            if sha(archive) != checksum:
                raise ValueError(f"Node archive {artifact_id} already contains different bytes. Use a new version.")
    return dict(
        artifact_id=artifact_id,
        version=version,
        platform="linux",
        arch="x86_64",
        artifact_type="directory_tar_gz",
        entrypoint=name,
        sha256=checksum,
    ), archive


def launcher(path, python_entry):
    shutil.copyfile(ROOT / "runtime_env.sh", path.parent / "runtime_env.sh")
    path.write_text(
        "#!/usr/bin/env bash\nset -euo pipefail\n"
        'TASK="$(dirname -- "$(readlink -f -- "${BASH_SOURCE[0]}")")"\n'
        'source "$TASK/runtime_env.sh"\n'
        "export PYTHONDONTWRITEBYTECODE=1\n"
        "export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1\n"
        'export PYTHONPATH="$TASK/source:$TASK/source/gateway/src"\n'
        f'exec "${{A42_NODE_PYTHON:?Set A42_NODE_PYTHON}}" "$TASK/source/{python_entry}" "$@"\n'
    )
    path.chmod(0o755)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--core-source", type=Path, default=ADAPTER.parent.parent.parent,
                        help="PhyAgentOS Core source checkout containing scripts/package_skill.py")
    parser.add_argument("--version", default="0.9.128")
    parser.add_argument("--build-name", required=True)
    parser.add_argument("--gateway-port", type=int, default=19143,
                        choices=range(1024, 65536), metavar="PORT")
    parser.add_argument("--resolver", choices=("local", "registry"), default="local")
    parser.add_argument("--scene-node-deps", type=Path,
                        help="Add scene profiles using the supplied external jsonschema dependency directory")
    parser.add_argument("--scene-deployment", type=Path, help="Private scene deployment JSON on this host")
    parser.add_argument("--with-scenes", action="store_true",
                        help="Include scene and factory-demo profiles without a local deployment at build time")
    parser.add_argument("--with-training", action="store_true", help="Include the Franka training workflow")
    parser.add_argument("--with-fleet", action="store_true",
                        help="Add the A42-008 profile to the published PCL Skill lineage")
    args = parser.parse_args()
    if args.with_fleet:
        if not (args.with_scenes or args.scene_deployment):
            parser.error("--with-fleet requires scene profiles")
        if args.version == "0.9.128":
            parser.error("Pass a new --version for the changed Node archives, e.g. 0.9.129")
        from fleet_profile import add_profile, add_provider
    if args.scene_node_deps and not (args.with_scenes or args.scene_deployment):
        parser.error("--scene-node-deps requires scene profiles")
    if args.with_training and not (args.with_scenes or args.scene_deployment):
        parser.error("--with-training requires scene profiles")
    core_source = args.core_source.expanduser().resolve()
    packager = core_source / "scripts/package_skill.py"
    if not packager.is_file() or not (core_source / "LICENSE").is_file():
        parser.error("--core-source must point to a PhyAgentOS Core source checkout")
    work = STATE / "build" / args.build_name
    work.mkdir(parents=True, exist_ok=False)
    (STATE / "artifacts").mkdir(exist_ok=True)
    lock_gateway = json.loads((ROOT / "gateway.lock.json").read_text())
    gateway_source = STATE / "upstream/gateway" / ("adapter-forge-gateway-" + GATEWAY_COMMIT)
    node_python = STATE / "node_env/bin/python"
    if not node_python.is_file():
        raise RuntimeError("Prepare the isolated Python 3.12 node environment first")
    provider = work / "nodes/pcl_robot_provider"
    (provider / "source").mkdir(parents=True)
    for filename in ("provider.py", "demo_worker.py"):
        shutil.copyfile(ROOT / filename, provider / "source" / filename)
    # Reuse the exact protocol implementation shipped with this pinned Gateway.
    shutil.copytree(
        gateway_source / "src/forge_tool",
        provider / "source/gateway/src/forge_tool",
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
    )
    adapter_copy = provider / "source/a42_adapter"
    adapter_copy.mkdir()
    for module in sorted(ADAPTER.glob("*.py")):
        if module.name != "piper_contact_trial.py":
            shutil.copyfile(module, adapter_copy / module.name)
    shutil.copytree(ADAPTER / "isaac_scene/contact", adapter_copy / "isaac_scene/contact",
                    ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    shared = Path("isaac_scene/adapter/artifact_store.py")
    (adapter_copy / shared).parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(ADAPTER / shared, adapter_copy / shared)
    shutil.copyfile(ADAPTER / "config.example.json", adapter_copy / "config.example.json")
    shutil.copyfile(core_source / "LICENSE", provider / "LICENSE.a42-adapter")
    shutil.copyfile(gateway_source / "LICENSE", provider / "LICENSE.forge-tool")
    launcher(provider / "pcl_robot_provider", "provider.py")
    if args.with_fleet:
        add_provider(provider, "robot")
    lock_provider, archive_provider = node_artifact("pcl_robot_provider", provider, args.version)

    sys.path[:0] = [str(ADAPTER.parent), str(core_source)]
    from data_collection_pcl.contracts import (
        CONTACT_PICK_PROFILES,
        FRANKA_SCENE_TOOLS,
        PROFILES,
        QUANTA_SCENE_TOOLS,
        R1_SCENE_TOOLS,
        tool_spec,
        tools_for_backend,
    )
    from data_collection_pcl.contracts import STATE as STATE_TOOL
    from data_collection_pcl.team_plan import CATALOG_TOOL, SIM_TOOL
    from data_collection_pcl.team_plan import TOOL as TEAM_TOOL

    skill_name = SKILL_NAME
    if args.with_fleet:
        from data_collection_pcl.fleet.contracts import SKILL
        skill_name = SKILL
    bundle = work / skill_name
    bundle.mkdir()
    for filename in ("SKILL.md", "start_check.py", "start.sh", "runtime_env.sh"):
        shutil.copyfile(ROOT / filename, bundle / filename)
    shutil.copyfile(ADAPTER / "native_admission.py", bundle / "native_admission.py")
    profiles = {}
    for mode in ("demo", "native"):
        variants = [(profile, False) for profile in sorted(PROFILES)]
        if mode == "native":
            variants.extend((profile, True) for profile in sorted(CONTACT_PICK_PROFILES))
        for profile, contact_pick in variants:
            name = f"{mode}-{profile}" + ("-pick-place" if contact_pick else "")
            directory = bundle / "profiles" / name
            directory.mkdir(parents=True)
            tools = []
            for tool_id in sorted(tools_for_backend(f"isaac-{profile}-only", contact_pick=contact_pick)):
                spec = tool_spec(tool_id)
                spec.update(
                    endpoint_id="a42." + profile,
                    implementation_id="pengcheng-a42-" + profile,
                    readiness=[],
                    robot_frame_profile=dict(
                        robot_id=profile,
                        base_frame="world",
                        directions=dict(forward=dict(frame="base", axis="x", sign=1)),
                    ),
                )
                if mode == "demo":
                    spec["description"] = (
                        "KINEMATIC DEMO ONLY; no Isaac or physics acceptance. "
                        + spec["description"]
                    )
                tools.append(spec)
            config = dict(
                host="127.0.0.1",
                port=args.gateway_port,
                image_input_ids=[],
                readiness=dict(
                    require_proprio_state=False,
                    require_images=False,
                    require_state_client=False,
                    require_image_client=False,
                ),
                tools=dict(
                    enabled=True,
                    lease_ttl_ms=15000,
                    invoke_timeout_ms=180000,
                    providers=[
                        dict(
                            endpoint_id="a42." + profile,
                            input_id="provider/to_gateway",
                            output_id="gateway/to_provider",
                        )
                    ],
                    specs=tools,
                ),
            )
            (directory / "gateway.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
            flow = dict(
                nodes=[
                    dict(
                        id="gateway",
                        path="${FORGE_RUNTIME_BIN}/gateway",
                        args="--config gateway.yaml",
                        inputs={
                            "tick": "dora/timer/millis/100",
                            "provider/to_gateway": {
                                "source": "provider/to_gateway",
                                "queue_size": 256,
                            },
                        },
                        outputs=["gateway/to_provider"],
                    ),
                    dict(
                        id="provider",
                        path="${FORGE_RUNTIME_BIN}/pcl_robot_provider",
                        args=f"--mode {mode} --profile {profile} --private-port 19144"
                        + (" --contact-pick" if contact_pick else ""),
                        inputs={
                            "tick": "dora/timer/millis/100",
                            "from_gateway": {
                                "source": "gateway/gateway/to_provider",
                                "queue_size": 256,
                            },
                        },
                        outputs=["to_gateway"],
                    ),
                ]
            )
            (directory / "dataflow.yaml").write_text(yaml.safe_dump(flow, sort_keys=False))
            profiles[name] = dict(
                dataflow=f"profiles/{name}/dataflow.yaml",
                startup_timeout_s=45 if mode == "demo" else 900,
                required_tools=[row["tool_id"] for row in tools],
                required_binaries=["gateway", "pcl_robot_provider"],
                required_assets=[f"profiles/{name}/gateway.yaml"],
            )
    locks = dict(gateway=lock_gateway, pcl_robot_provider=lock_provider)
    archives = dict(pcl_robot_provider=str(archive_provider))
    if args.with_scenes or args.scene_deployment:
        dependencies = args.scene_node_deps.resolve(strict=True) if args.scene_node_deps else None
        scene_source = ADAPTER / "isaac_scene"
        deployment = json.loads(args.scene_deployment.read_text()) if args.scene_deployment else {}
        real2sim = deployment.get("real2sim")
        node, scene_tools = scene_node(work, scene_source, gateway_source, node_python, dependencies, ROOT,
                                      training=args.with_training,
                                      real2sim_models=real2sim["models"] if real2sim else None)
        if args.with_fleet:
            add_provider(node, "scene")
        scene_lock, scene_archive = node_artifact("pcl_scene_provider", node, args.version)
        locks["pcl_scene_provider"] = scene_lock
        archives["pcl_scene_provider"] = str(scene_archive)
        configured_demo = args.with_scenes or bool(deployment.get("a42_demo"))
        robot_specs = {"franka": [tool_spec(tool) for tool in sorted(FRANKA_SCENE_TOOLS)],
                       "team": [tool_spec(tool) for tool in (CATALOG_TOOL, SIM_TOOL, TEAM_TOOL)],
                       "quanta": [tool_spec(tool) for tool in sorted(QUANTA_SCENE_TOOLS)],
                       "r1pro": [tool_spec(tool) for tool in sorted(R1_SCENE_TOOLS)]}
        scene_profiles = make_profiles(bundle, profiles, scene_tools, robot_specs, configured_demo=configured_demo,
                                       real2sim=bool(real2sim))
        if args.with_fleet:
            scene_profiles += (add_profile(bundle, profiles),)
            doc = bundle / "SKILL.md"
            text = doc.read_text().replace(SKILL_NAME, skill_name)
            text = text.replace("description: Generate", "description: Run A42-008 central corridor fleet tasks or generate", 1)
            doc.write_text(text.replace("# Data Collection-PCL", "# 自然语言驱动仿真场景生成和机器人移动操纵\n\n" +
                                        (ROOT / "FLEET.md").read_text(), 1))
        scene_profiles += (make_contact_profile(bundle, profiles, scene_tools),)
        if args.with_training:
            scene_profiles += (make_training_profile(bundle, profiles, scene_tools),)
        subprocess.run(
            [str(node_python), "-B", "-c",
             "import sys; from forge_gateway.config import load_config; "
             "[load_config(path) for path in sys.argv[1:]]",
             *(str(bundle / "profiles" / name / "gateway.yaml")
               for name in scene_profiles)],
            env={**os.environ, "PYTHONPATH": str(gateway_source / "src")}, check=True,
        )
    description = "Data Collection-PCL robot actions in Isaac Sim through Forge and Dora"
    if args.with_scenes or args.scene_deployment:
        description += ", generated scenes, manipulation and Quanta video export"
    if args.with_training:
        description += ", plus Franka demonstration collection, BC, PPO and held-out evaluation"
    if args.with_fleet:
        description += ", A42 central corridor inspection, clearance and tray delivery"
    manifest = dict(
        manifest_version=2,
        name=skill_name,
        version=args.version,
        description=description,
        skill_document="SKILL.md",
        gateway_url=f"http://127.0.0.1:{args.gateway_port}",
        required_tools=[STATE_TOOL],
        profiles=profiles,
        artifacts=dict(
            resolver=args.resolver, nodes=locks
        ),
    )
    (bundle / "skill.yaml").write_text(yaml.safe_dump(manifest, sort_keys=False))
    spec = importlib.util.spec_from_file_location("_official_package_skill", packager)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    archive = module.package(bundle, STATE / "artifacts")
    receipt = dict(
        skill=str(archive),
        skill_sha256=sha(archive),
        nodes=archives,
        source=str(bundle),
        version=args.version,
        resolver=args.resolver,
        node_locks=locks,
        profiles=list(profiles),
        gateway_commit=GATEWAY_COMMIT,
        dora_cli="0.4.1",
        dora_message="0.7.0",
    )
    config = STATE / "instance/config.json"
    config.parent.mkdir(parents=True, exist_ok=True)
    if not config.exists():
        config.write_text("{}\n")
    (STATE / "evidence/runs").mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [str(node_python), "-m", "pip", "freeze"],
        stdout=(STATE / "node-environment.lock").open("w"),
        check=True,
    )
    (STATE / "build_receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    main()
