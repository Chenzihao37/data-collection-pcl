"""Write host-specific Data Collection-PCL deployment JSON and check external files."""

import argparse
import json
import os
from pathlib import Path
import shlex
import sys
from string import Template
import subprocess
import tempfile


def render(value, environment):
    if isinstance(value, dict):
        return {key: render(item, environment) for key, item in value.items()}
    if isinstance(value, list):
        return [render(item, environment) for item in value]
    if isinstance(value, str):
        return Template(value).substitute(environment)
    return value


def adapter_source():
    root = Path(__file__).resolve().parents[1]
    if (root / "data_collection_pcl").is_dir():
        return root / "data_collection_pcl"
    return root / "example/data-collection-pcl/data_collection_pcl"


def photo_configuration(environment, state, native):
    if not environment.get("PCL_PHOTO_WORKSPACE"):
        return None, []
    sys.path.insert(0, str(adapter_source() / "acdc"))
    from visual_match import DINO_REVISION

    root = Path(environment["PCL_ACDC_ROOT"]).expanduser().resolve(strict=True)
    workspace = Path(environment["PCL_PHOTO_WORKSPACE"]).expanduser().resolve()
    photo = {
        "root": str(root),
        "source": environment.get("PCL_ACDC_SOURCE", str(root / "src/digital-cousins")),
        "python": environment.get("PCL_ACDC_PYTHON", str(root / "envs/acdc-isaac51/bin/python")),
        "data": environment.get("PCL_ACDC_OG_DATA", str(root / "datasets/omnigibson")),
        "archive": environment.get("PCL_ACDC_ARCHIVE", str(root / "datasets/acdc_assets.zip")),
        "behavior_archive": environment.get("PCL_BEHAVIOR_ARCHIVE", str(root / "datasets/behavior-1k-assets-3.9.0.zip")),
        "dino_source": environment.get("PCL_DINOV2_SOURCE", str(root / f"src/dinov2-{DINO_REVISION}")),
        "dino_weights": str(root / "cache/torch/hub/checkpoints/dinov2_vits14_pretrain.pth"),
        "preview_index": environment.get("PCL_PHOTO_PREVIEW_INDEX", str(root / "catalog/pcl-previews.json")),
        "asset_map": environment.get("PCL_ACDC_ASSET_MAP"),
        "extra_imports": environment.get("PCL_ACDC_EXTRA_PYTHONPATH", ""),
        "library_path": environment.get("PCL_ACDC_LIBRARY_PATH", ""),
        "og_python_env": native["og_python_env"],
        "isaacsim": native["isaacsim"],
        "registry": str(state / "photo-assets"),
        "uploads": str(workspace / "uploads"),
        "results": str(workspace / "results"),
    }
    for name in ("uploads", "results"):
        path = Path(photo[name])
        path.mkdir(parents=True, exist_ok=True, mode=0o700)
        if path.resolve() != path:
            raise ValueError(f"The photo workspace {name} directory must not be a symlink")
    required = [photo[name] for name in ("source", "python", "archive", "behavior_archive", "dino_source", "dino_weights")]
    required.extend(str(Path(photo["data"]) / name) for name in (
        "omnigibson.key", "behavior-1k-assets/VERSION", "behavior-1k-assets/objects"))
    required.extend(str(Path(photo["source"]) / "checkpoints" / name) for name in (
        "groundingdino_swint_ogc.pth", "sam2_hiera_large.pt"))
    required.extend(photo[name] for name in ("asset_map",) if photo[name])
    return photo, required


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("profile", choices=("contact", "full"))
    args = parser.parse_args()
    templates = Path(__file__).resolve().parent
    state = Path(os.environ["A42_STATE_DIR"])
    deployment = state / "instance/deployments/data-collection-pcl"
    environment = {**os.environ, "PCL_RUNTIME": str(state)}
    native_template = templates / f"native.{args.profile}.json"
    scene_template = templates / f"scene.{args.profile}.json"
    try:
        native = render(json.loads(native_template.read_text()), environment)
        scene = render(json.loads(scene_template.read_text()), environment)
    except KeyError as exc:
        parser.exit(2, f"Set {exc.args[0]} in portable/host.env\n")
    if catalog_path := environment.get("PCL_SCENE_CATALOG_OVERLAY"):
        overlay = render(json.loads(Path(catalog_path).read_text()), environment)
        scene.setdefault("catalogs", {}).update(overlay.get("catalogs", {}))
        scene["assets"].update(overlay.get("assets", {}))
        scene["asset_tags"] = overlay.get("asset_tags", {})
        if overlay.get("behavior"):
            scene["behavior"] = overlay["behavior"]
    photo, photo_required = photo_configuration(environment, state, native) if args.profile == "full" else (None, [])
    if photo:
        scene["photo_runtime"] = photo

    required = [value for key, value in native.items() if key in
                {"source_root", "isaacsim", "python_env", "candidate", "project", "recording",
                 "legacy_runtime", "og_python_env"}]
    required += [
        str(Path(native["isaacsim"]) / "setup_conda_env.sh"),
        str(Path(native["python_env"]) / "bin/python"),
        str(Path(native["source_root"]) / "action2/isaacsim_physics_headless.kit"),
        str(Path(native["source_root"]) / "asserts/robots/franka/franka.usd"),
        str(Path(native["source_root"]) /
            "og51_datasets/omnigibson-robot-assets/models/r1pro/usd/r1pro.usda"),
        str(Path(native["candidate"]) / "assets/quanta_ex001_candidate.usdc"),
        scene["isaac_python"], os.environ["A42_NODE_PYTHON"], str(state / "bin/dora"),
    ]
    required += [asset["path"] for asset in scene["assets"].values()]
    required += photo_required
    for catalog in scene.get("catalogs", {}).values():
        required.extend([catalog["path"], *catalog["entrypoint_roots"]])
    for section in ("a42_demo", "a42_scene_preview", "a42_learning"):
        entries = scene.get(section, {})
        required.extend(value for value in entries.values() if isinstance(value, str))
        required.extend(entries.get("resources", {}).values())
    missing = sorted({path for path in required if not Path(path).is_absolute() or not Path(path).exists()})
    if missing:
        parser.exit(2, "Missing or non-absolute deployment paths:\n" + "\n".join(missing) + "\n")
    if args.profile == "full":
        assets_script = adapter_source() / "isaac_scene/contact/scene_assets.py"
        with tempfile.NamedTemporaryFile(mode="r", dir=state) as generated:
            subprocess.run(
                [scene["isaac_python"], str(assets_script), str(state / "contact-assets"), generated.name],
                input=json.dumps(scene), text=True, check=True,
            )
            scene = json.load(generated)
    subprocess.run([os.environ["A42_NODE_PYTHON"], "-c",
                    'import sys, dora, jsonschema; assert sys.version_info[:2] == (3, 12)'],
                   check=True)
    subprocess.run([str(state / "bin/dora"), "--version"], check=True)
    deployment.mkdir(parents=True, exist_ok=True)
    for name, value in (("native", native), ("scene", scene)):
        path = deployment / f"{name}.json"
        path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")
    values = {"A42_NODE_PYTHON": os.environ["A42_NODE_PYTHON"], "A42_RUN_ROOT": str(state / "runs"),
              "A42_NATIVE_CONFIG": str(deployment / "native.json"),
              "ISAAC_SCENE_DEPLOYMENT": str(deployment / "scene.json")}
    if environment.get("PCL_TEAM_PYTHON_DEPS"):
        values["A42_TEAM_PYTHON_DEPS"] = environment["PCL_TEAM_PYTHON_DEPS"]
    if port := environment.get("PCL_TEAM_PRIVATE_PORT"):
        if not port.isascii() or not port.isdecimal() or not 1024 <= int(port) <= 65535:
            parser.exit(2, "PCL_TEAM_PRIVATE_PORT must be a TCP port between 1024 and 65535\n")
        values["A42_TEAM_PRIVATE_PORT"] = port
    (deployment / "runtime.env").write_text(
        "".join(f"export {key}={shlex.quote(value)}\n" for key, value in values.items())
    )
    print(deployment)


if __name__ == "__main__":
    main()
