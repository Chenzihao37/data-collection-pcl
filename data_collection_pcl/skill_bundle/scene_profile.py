"""Add scene-only and scene/Franka dataflows to the Data Collection-PCL bundle."""

from __future__ import annotations

import json
import os
import shutil
import subprocess

import yaml


def scene_node(work, upstream, gateway_source, node_python, dependencies, scripts, *, training,
               real2sim_models=None):
    node = work / "nodes/pcl_scene_provider"
    source = node / "source"
    shutil.copytree(upstream / "core", source / "core",
                    ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    adapter = source / "adapter"
    adapter.mkdir()
    for name in ("artifact_store", "workcell_variants", "catalog", "contracts", "demo_presets", "demo_video", "drawer_route_query", "lifecycle",
                 "room_plan", "room_surfaces", "room_variants",
                 "node", "scene_scale", "service", "train_franka", "contact_workcell", "worker",
                 "real2sim", "real2sim_geometry", "real2sim_worker"):
        shutil.copyfile(upstream / "adapter" / f"{name}.py", adapter / f"{name}.py")
    shutil.copyfile(upstream / "scripts/smoke.py", adapter / "smoke.py")
    shutil.copytree(upstream / "contact", source / "contact",
                    ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    runtime = source / "a42_adapter"
    runtime.mkdir()
    modules = ["__init__", "behavior_scene", "config", "contracts", "generated_scene",
               "quanta_drawer_route", "quanta_workcell", "team_plan"]
    if training:
        modules += ["arm_backend", "contact_pick_trial", "franka_scene", "scene_recording", "standalone"]
    for name in modules:
        shutil.copyfile(upstream.parent / f"{name}.py", runtime / f"{name}.py")
    shared = runtime / "isaac_scene/adapter/artifact_store.py"
    shared.parent.mkdir(parents=True)
    shutil.copyfile(adapter / "artifact_store.py", shared)
    photo = source / "acdc"
    photo.mkdir()
    for name in ("forge_photo", "photo_preview", "local_perception", "observations", "vision_runtime", "visual_match"):
        shutil.copyfile(upstream.parent / "acdc" / f"{name}.py", photo / f"{name}.py")
    if training:
        shutil.copytree(upstream.parent / "learning", runtime / "learning",
                        ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    renderer = source / "render"
    renderer.mkdir()
    for name in ("render_native_actions.py", "drawer_video_shots.py", "render_factory_shell.py", "render_scene_preview.py", "recording_io.py",
                 "viewport_capture.py", "measured_replay_render.kit"):
        shutil.copyfile(scripts / name, renderer / name)
    shutil.copyfile(adapter / "artifact_store.py", renderer / "artifact_store.py")
    protocol = source / "forge"
    shutil.copytree(gateway_source / "src/forge_tool", protocol / "forge_tool",
                    ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    shutil.copyfile(gateway_source / "LICENSE", node / "LICENSE.forge-tool")
    for name in ("LICENSE", "NOTICE", "core.lock.json", "upstream.lock.json", "SOURCE.md"):
        shutil.copyfile(upstream / name, node / name)
    launcher = node / "pcl_scene_provider"
    shutil.copyfile(scripts / "runtime_env.sh", node / "runtime_env.sh")
    launcher.write_text(
        "#!/usr/bin/env bash\nset -euo pipefail\n"
        'TASK="$(dirname -- "$(readlink -f -- "${BASH_SOURCE[0]}")")"\n'
        'source "$TASK/runtime_env.sh"\n'
        "export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1\n"
        'export PYTHONPATH="$TASK/source/forge"\n'
        'exec "${A42_NODE_PYTHON:?Set A42_NODE_PYTHON}" "$TASK/source/adapter/node.py" "$@"\n'
    )
    launcher.chmod(0o755)
    paths = [str(adapter)]
    if dependencies:
        paths.append(str(dependencies))
    environment = {**os.environ, "PYTHONPATH": os.pathsep.join(paths)}
    tool_yaml = subprocess.check_output(
        [str(node_python), "-B", "-c",
         "import json, sys, yaml; from contracts import tool_specs; "
         "print(yaml.safe_dump(tool_specs(include_demo=True, include_training=True, include_quanta_route=True, "
         "include_contact=True, include_photo=True, include_real2sim=True, "
         "real2sim_models=json.loads(sys.argv[1]))))",
         json.dumps(list(real2sim_models or ()))],
        env=environment, text=True,
    )
    return node, yaml.safe_load(tool_yaml)


def make_profiles(bundle, profiles, scene_tools, robot_specs, *, configured_demo, real2sim=False):
    scene_endpoint = scene_tools[0]["endpoint_id"]
    from_names = [("scene-review", None), *((f"native-{robot}-scene", robot) for robot in robot_specs)]
    if real2sim:
        from_names.append(("real2sim-scene", None))
    for name, profile in from_names:
        with_real2sim = name == "real2sim-scene"
        with_robot = profile is not None
        with_demo = configured_demo and profile == "quanta"
        base_name = "native-franka-pick-place" if profile in {None, "team"} else f"native-{profile}-pick-place"
        if base_name not in profiles:
            base_name = f"native-{profile}"
        base_path = bundle / "profiles" / base_name
        base = profiles[base_name]
        directory = bundle / "profiles" / name
        directory.mkdir(parents=True)
        config = yaml.safe_load((base_path / "gateway.yaml").read_text())
        config["tools"]["invoke_timeout_ms"] = 900000
        robot_tools = [
            spec for spec in config["tools"]["specs"] if spec["operation"] == "get_state"
        ] + (robot_specs[profile] if with_robot else [])
        if profile == "team":
            robot_tools[0].update(endpoint_id="a42.team", implementation_id="data-collection-pcl-team-scene")
            robot_tools[0].pop("robot_frame_profile", None)
            config["tools"]["providers"][0]["endpoint_id"] = "a42.team"
        routing = {"endpoint_id": scene_endpoint, "input_id": "scene/to_gateway", "output_id": "gateway/to_scene"}
        tools = config["tools"]
        tools["specs"] = (robot_tools if with_robot else []) + [
            spec for spec in scene_tools if not spec["tool_id"].startswith(("a42.learning.", "a42.contact."))
            and (with_demo or not spec["tool_id"].startswith("a42.demo."))
            and (profile == "quanta" or spec["tool_id"] != "a42.quanta.inspect_drawer_route")
            and (profile in {None, "team"} or spec["tool_id"] != "isaac.photo.match")
            and (with_real2sim or spec["operation"] not in {
                "geometry_single_view", "geometry_multi_view", "geometry_process", "asset_image_to_3d",
                "asset_texture", "asset_procedural", "asset_convert", "asset_register",
            })
        ]
        tools["providers"] = (tools["providers"] if with_robot else []) + [routing]
        (directory / "gateway.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
        flow = yaml.safe_load((base_path / "dataflow.yaml").read_text())
        gateway, robot = flow["nodes"]
        if not with_robot:
            gateway["inputs"].pop("provider/to_gateway")
            gateway["outputs"].remove("gateway/to_provider")
        gateway["inputs"]["scene/to_gateway"] = {"source": "scene/to_gateway", "queue_size": 256}
        gateway["outputs"].append("gateway/to_scene")
        scene = {
            "id": "scene", "path": "${FORGE_RUNTIME_BIN}/pcl_scene_provider",
            "inputs": {"from_gateway": {"source": "gateway/gateway/to_scene", "queue_size": 256},
                       "heartbeat": "dora/timer/millis/2000"},
            "outputs": ["to_gateway"],
        }
        if profile == "quanta":
            scene["args"] = "--quanta-route-tools" + (" --demo-tools" if with_demo else "")
        if profile in {None, "team"}:
            scene["args"] = "--photo-tools"
        if with_real2sim:
            scene["args"] += " --real2sim-tools"
        if with_robot:
            port = {"franka": 19144, "quanta": 19145, "r1pro": 19146, "team": 19147}[profile]
            robot["args"] = f"--mode native --profile {profile} --private-port {port} --scene-pick"
        flow["nodes"] = [gateway, *([robot] if with_robot else []), scene]
        (directory / "dataflow.yaml").write_text(yaml.safe_dump(flow, sort_keys=False))
        binaries = ["gateway", "pcl_scene_provider"]
        if with_robot:
            binaries.append("pcl_robot_provider")
        profiles[name] = {
            **base, "dataflow": f"profiles/{name}/dataflow.yaml",
            "startup_timeout_s": 120 if with_robot else 60,
            "required_tools": [spec["tool_id"] for spec in tools["specs"]],
            "required_binaries": binaries, "required_assets": [f"profiles/{name}/gateway.yaml"],
        }
    return tuple(name for name, _ in from_names)


def make_training_profile(bundle, profiles, scene_tools):
    name = "franka-learning"
    source = bundle / "profiles/scene-review"
    directory = bundle / "profiles" / name
    directory.mkdir()
    config = yaml.safe_load((source / "gateway.yaml").read_text())
    tool_ids = {"a42.learning.train_franka", "isaac.artifact.read"}
    config["tools"]["specs"] = [spec for spec in scene_tools if spec["tool_id"] in tool_ids]
    config["tools"]["invoke_timeout_ms"] = 2400000
    (directory / "gateway.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
    flow = yaml.safe_load((source / "dataflow.yaml").read_text())
    scene = flow["nodes"][1]
    scene["args"] = "--training-tools"
    (directory / "dataflow.yaml").write_text(yaml.safe_dump(flow, sort_keys=False))
    profiles[name] = {
        **profiles["scene-review"], "dataflow": f"profiles/{name}/dataflow.yaml",
        "required_tools": sorted(tool_ids), "required_assets": [f"profiles/{name}/gateway.yaml"],
    }
    return name


def make_contact_profile(bundle, profiles, scene_tools):
    name = "contact-workcell"
    directory = bundle / "profiles" / name
    directory.mkdir()
    source = bundle / "profiles/scene-review"
    config = yaml.safe_load((source / "gateway.yaml").read_text())
    tool_ids = {"a42.contact.run_workcell", "isaac.artifact.read"}
    config["tools"]["specs"] = [spec for spec in scene_tools if spec["tool_id"] in tool_ids]
    (directory / "gateway.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
    flow = yaml.safe_load((source / "dataflow.yaml").read_text())
    scene = flow["nodes"][1]
    scene["args"] = "--contact-tools"
    (directory / "dataflow.yaml").write_text(yaml.safe_dump(flow, sort_keys=False))
    profiles[name] = {
        **profiles["scene-review"], "dataflow": f"profiles/{name}/dataflow.yaml",
        "required_tools": sorted(tool_ids), "required_assets": [f"profiles/{name}/gateway.yaml"],
    }
    return name
