"""Register placement bounds and load matching BEHAVIOR assets inside OmniGibson."""

import argparse
import json
import math
import re
import uuid
from pathlib import Path, PurePosixPath
from zipfile import ZipFile


DATASET = "behavior-1k-assets"
MODEL_KEY = re.compile(r"[a-z0-9_]+/[a-z0-9_]+")


def catalog_id(key):
    if not MODEL_KEY.fullmatch(key):
        raise ValueError(f"Invalid BEHAVIOR model identifier: {key!r}")
    return "behavior_" + key.replace("/", "_")


def write_placement_envelope(path, dimensions):
    x, y, z = map(float, dimensions)
    xmin, ymin, xmax, ymax = -x/2, -y/2, x/2, y/2
    points = [(a, b, h) for h in (0., z)
              for a, b in ((xmin, ymin), (xmax, ymin), (xmax, ymax), (xmin, ymax))]
    temporary = path.with_suffix(f".{uuid.uuid4().hex}.pending")
    temporary.write_text(
        '#usda 1.0\n(\n    defaultPrim = "Placement"\n    metersPerUnit = 1\n    upAxis = "Z"\n)\n'
        'def Xform "Placement" {\n    def Mesh "Bounds" {\n'
        f'        float3[] extent = [{(xmin, ymin, 0.)}, {(xmax, ymax, z)}]\n'
        f'        point3f[] points = {points}\n'
        '        int[] faceVertexCounts = [4, 4, 4, 4, 4, 4]\n'
        '        int[] faceVertexIndices = [3, 2, 1, 0, 4, 5, 6, 7, 0, 1, 5, 4, '
        '1, 2, 6, 5, 2, 3, 7, 6, 3, 0, 4, 7]\n'
        '        uniform token subdivisionScheme = "none"\n    }\n}\n'
    )
    temporary.replace(path)


def prepare_catalog(report, catalog, archive_path, licensed_data, directory, support):
    """Create a host-local catalog from the visual results and stage the encrypted models."""
    linked = {}
    for observation in report["objects"]:
        for candidate in (observation.get("behavior_best"), *observation["top_acdc"]):
            if candidate and candidate.get("behavior_asset"):
                linked[candidate["candidate_id"]] = candidate["behavior_asset"]
    if not linked:
        raise ValueError("The photo report has no candidates with corresponding BEHAVIOR geometry")
    keys = {key: catalog_id(key) for key in linked}
    directory.mkdir(parents=True, exist_ok=False, mode=0o700)
    directory.chmod(0o700)
    data = directory / "data"
    dataset = data / DATASET
    dataset.mkdir(parents=True)
    for name in ("omnigibson.key", "omnigibson-robot-assets"):
        (data / name).symlink_to((licensed_data / name).resolve(strict=True))
    envelopes = directory / "placement"
    envelopes.mkdir()
    assets = catalog.setdefault("assets", {})
    selected = {}
    with ZipFile(archive_path) as archive:
        version = archive.read("VERSION").decode().strip()
        if version != report.get("behavior_version"):
            raise ValueError("The BEHAVIOR archive differs from the one used in photo matching")
        for member in archive.infolist():
            parts = PurePosixPath(member.filename).parts
            if not parts or ".." in parts:
                continue
            model = "/".join(parts[1:3])
            if parts[0] in {"VERSION", "metadata"} or (parts[0] == "objects" and model in keys):
                archive.extract(member, dataset)
        for key, asset_id in keys.items():
            category, model = key.split("/")
            model_root = dataset / "objects" / category / model
            if not (model_root / "usd" / f"{model}.encrypted.usd").is_file():
                raise ValueError(f"Missing encrypted BEHAVIOR model {key}")
            dimensions = json.loads((model_root / "misc/metadata.json").read_text())["bbox_size"]
            if len(dimensions) != 3 or not all(math.isfinite(x) and x > 0 for x in dimensions):
                raise ValueError(f"Invalid model bounds for {key}")
            asset_path = envelopes / f"{asset_id}.usda"
            write_placement_envelope(asset_path, dimensions)
            assets[asset_id] = {
                "path": str(asset_path), "label": category.replace("_", " "),
                "tags": ["BEHAVIOR-1K", category.replace("_", " ")], "metadata": {"size_m": dimensions},
                "support_mode": support, "provenance": {
                    "source_asset_id": key, "license_status": "BEHAVIOR-1K dataset license",
                    "allowed_use_scope": "OmniGibson non-commercial academic research",
                    "attribution": "Stanford BEHAVIOR-1K",
                },
            }
            selected[asset_id] = {"category": category, "model": model}
    catalog["behavior"] = {"data_path": str(data), "models": selected, "version": version}
    for observation in report["objects"]:
        for candidate in (observation.get("appearance_best"), observation.get("behavior_best"),
                          *observation["top_acdc"]):
            if candidate and candidate["candidate_id"] in keys:
                candidate["behavior_forge_id"] = keys[candidate["candidate_id"]]
    return catalog, report


def register_photo_candidates(report, support_by_label, data, registry):
    """Admit models from the local licensed library without exporting its geometry."""
    data, registry = Path(data), Path(registry)
    dataset = data / DATASET
    if (dataset / "VERSION").read_text().strip() != report["behavior_version"]:
        raise ValueError("The installed BEHAVIOR version differs from the matching index")
    registry.mkdir(parents=True, exist_ok=True, mode=0o700)
    for observation in report["objects"]:
        support = support_by_label[observation["label"]]
        candidates = (observation["appearance_best"], observation["behavior_best"], *observation["top_acdc"])
        for candidate in candidates:
            model = candidate.get("behavior_asset") if candidate else None
            if not model:
                continue
            key = f'{model["category"]}/{model["model"]}'
            asset_id = f"{catalog_id(key)}_{support}"
            model_root = dataset / "objects" / key
            if not (model_root / "usd" / f'{model["model"]}.encrypted.usd').is_file():
                continue
            dimensions = json.loads((model_root / "misc/metadata.json").read_text())["bbox_size"]
            if len(dimensions) != 3 or not all(math.isfinite(x) and x > 0 for x in dimensions):
                raise ValueError(f"Invalid model bounds for {key}")
            record_path = registry / f"{asset_id}.json"
            if not record_path.is_file():
                envelope = registry / f"{asset_id}.usda"
                write_placement_envelope(envelope, dimensions)
                label = model["category"].replace("_", " ")
                record = {"model": {"category": model["category"], "model": model["model"]}, "asset": {
                    "path": str(envelope), "label": label, "tags": ["BEHAVIOR-1K", label],
                    "metadata": {"size_m": dimensions}, "support_mode": support, "provenance": {
                        "source_asset_id": key, "license_status": "BEHAVIOR-1K dataset license",
                        "allowed_use_scope": "OmniGibson non-commercial academic research",
                        "attribution": "Stanford BEHAVIOR-1K",
                    },
                }}
                temporary = registry / f".{uuid.uuid4().hex}.pending"
                temporary.write_text(json.dumps(record, indent=2, allow_nan=False))
                temporary.replace(record_path)
            candidate.update(behavior_forge_id=asset_id, size_m=dimensions)


def selected_models(configuration, layout):
    behavior = configuration.get("behavior") or {}
    selected = {entity["id"]: behavior["models"][entity["asset_id"]]
                for entity in layout["entities"] if entity["asset_id"] in behavior.get("models", {})}
    photo = configuration.get("photo_runtime")
    if photo:
        for entity in layout["entities"]:
            asset_id = entity["asset_id"]
            if not re.fullmatch(r"behavior_[a-z0-9_]+_(floor|surface)", asset_id):
                continue
            record = Path(photo["registry"]) / f"{asset_id}.json"
            if record.is_file():
                selected[entity["id"]] = json.loads(record.read_text())["model"]
    if not selected:
        return None
    data = Path(photo["data"] if photo else behavior["data_path"])
    if not (data / "omnigibson.key").is_file():
        raise ValueError("The OmniGibson data license is unavailable for the chosen scene")
    for model in selected.values():
        category, name = model["category"], model["model"]
        catalog_id(f"{category}/{name}")
        if not (data / DATASET / "objects" / category / name / "usd" / f"{name}.encrypted.usd").is_file():
            raise ValueError(f"Missing BEHAVIOR geometry for {category}/{name}")
    return {"data_path": str(data), "version": (data / DATASET / "VERSION").read_text().strip(),
            "objects": selected}


def mount(sim, cell, models, *, fixed_base=False):
    import torch
    from omnigibson.objects.dataset_object import DatasetObject

    objects = {}
    for name, model in models.items():
        path = cell.path(name)
        with sim.editing_usd():
            sim.stage.GetPrimAtPath(path).SetActive(False)
        item = cell.entities[name]
        scale = item.get("asset_scale", 1.)
        body = DatasetObject(name=f"pcl_behavior_{name}", dataset_name=DATASET, scale=scale,
                             include_default_states=False, fixed_base=fixed_base, **model)
        sim.scenes[0].add_object(body)
        low, high = cell.obstacles[path]
        center = (low + high) / 2
        if not fixed_base:
            center[2] += .006
        yaw = math.radians(item["yaw_deg"]) / 2
        body.set_bbox_center_position_orientation(
            position=torch.tensor(center, dtype=torch.float32),
            orientation=torch.tensor([0., 0., math.sin(yaw), math.cos(yaw)]),
        )
        print(f"Loaded BEHAVIOR DatasetObject {body.category}/{body.model} as {name}", flush=True)
        objects[name] = body
    return objects


def prepare_preview(sim, camera_spec):
    """Set up the review camera while physics is stopped."""
    from pxr import Gf, UsdLux
    import torch

    eye = Gf.Vec3d(*camera_spec["position_m"])
    target = Gf.Vec3d(*camera_spec["look_at_m"])
    overhead = abs(eye[0] - target[0]) + abs(eye[1] - target[1]) <= 1e-8
    up = Gf.Vec3d(0., 1., 0.) if overhead else Gf.Vec3d(0., 0., 1.)
    view = Gf.Matrix4d().SetLookAt(eye, target, up)
    rotation = view.GetInverse().ExtractRotationQuat()
    camera = sim.viewer_camera
    camera.set_position_orientation(
        position=torch.tensor(tuple(eye), dtype=torch.float32),
        orientation=torch.tensor((*rotation.GetImaginary(), rotation.GetReal()), dtype=torch.float32),
    )
    camera.focal_length = camera_spec.get("focal_length_mm", 28.)
    # The scene generator's area light can sit between a high camera and the
    # room. Remove it from the review stage before creating the PhysX views.
    key = sim.stage.GetPrimAtPath("/World/Lights/Key")
    if key.IsValid() and key.IsActive() and key.IsA(UsdLux.RectLight):
        with sim.editing_usd():
            key.SetActive(False)


def capture(sim, output):
    import numpy as np
    from PIL import Image

    for _ in range(8):
        sim.render()
    observation, _ = sim.viewer_camera.get_obs()
    rgb = np.asarray(observation["rgb"].cpu())[:, :, :3]
    if not rgb.size or rgb.std() < 2.:
        raise RuntimeError("The OmniGibson camera did not render a scene")
    Image.fromarray(rgb).save(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--catalog", type=Path, required=True)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--licensed-data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--support", choices=("floor", "surface"), required=True)
    args = parser.parse_args()
    read = lambda path: json.loads(path.read_text())
    catalog, report = prepare_catalog(read(args.report), read(args.catalog), args.archive,
                                      args.licensed_data, args.output.resolve(), args.support)
    for filename, data in (("catalog.json", catalog), ("photo-matches.json", report)):
        (args.output / filename).write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
