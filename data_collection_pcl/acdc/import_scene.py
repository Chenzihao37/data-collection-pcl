"""Convert an ACDC Step 3 scene and support graph to Forge scene-build arguments."""

import argparse
import json
import math
from pathlib import Path
import re

ASSET_ID = re.compile(r"[A-Za-z][A-Za-z0-9_.:-]{0,159}")


def rotation(quat):
    norm = math.hypot(*quat)
    if len(quat) != 4 or not math.isfinite(norm) or norm < 1e-9:
        raise ValueError("expected a finite, nonzero [x, y, z, w] camera quaternion")
    x, y, z, w = (v / norm for v in quat)
    return (
        (1 - 2*(y*y + z*z), 2*(x*y - z*w), 2*(x*z + y*w)),
        (2*(x*y + z*w), 1 - 2*(x*x + z*z), 2*(y*z - x*w)),
        (2*(x*z - y*w), 2*(y*z + x*w), 1 - 2*(x*x + y*y)),
    )


def vector(values, length):
    if len(values) != length or not all(
        type(value) in (int, float) and math.isfinite(value) for value in values
    ):
        raise ValueError(f"expected {length} finite numbers")
    return values


def convert(scene, graph, assets, floor_size):
    """Use ACDC camera-to-world pose and ACDC support graph without loading Isaac."""
    position, quat = scene["cam_pose"]
    vector(position, 3)
    camera = rotation(vector(quat, 4))
    objects = scene["objects"]
    if not 1 <= len(objects) <= 32:
        raise ValueError("a PCL scene imports between 1 and 32 objects")
    names = {name: f"cousin_{i}" for i, name in enumerate(objects, 1)}
    parents = {}
    unmapped = set()
    for name, info in objects.items():
        key = f'{info["category"]}/{info["model"]}'
        if key not in assets and f'{info["category"]}/*' not in assets:
            unmapped.add(key)
    if unmapped:
        raise ValueError("add registered PCL asset mappings for: " + ", ".join(sorted(unmapped)))
    for name in objects:
        record = graph.get(name, {})
        parent = record.get("objBeneath")
        if (record.get("mount") or {}).get("wall") or parent not in {*names, "floor"}:
            raise ValueError(f"{name}: missing floor/object support or wall mount")
        parents[name] = parent
    for name in objects:
        seen = set()
        parent = name
        while parent != "floor":
            if parent in seen:
                raise ValueError(f"{name}: cycle in the ACDC support graph")
            seen.add(parent)
            parent = parents[parent]

    entities, provenance = [], []
    for name, info in objects.items():
        key = f'{info["category"]}/{info["model"]}'
        mapping_key = key if key in assets else f'{info["category"]}/*'
        asset = assets[mapping_key]
        if not isinstance(asset, str) or not ASSET_ID.fullmatch(asset):
            raise ValueError(f"{key}: expected a registered asset ID")
        transform = info["tf_from_cam"]
        if len(transform) != 4:
            raise ValueError(f"{name}: expected a 4 x 4 transform")
        for row in transform:
            vector(row, 4)
        if any(abs(a-b) > 1e-5 for a, b in zip(transform[3], [0, 0, 0, 1], strict=True)):
            raise ValueError(f"{name}: expected a homogeneous transform")
        world = [
            [sum(row[k] * transform[k][j] for k in range(3)) for j in range(4)]
            for row in camera
        ]
        if world[2][2] < math.cos(math.radians(5)):
            raise ValueError(f"{name}: tilt exceeds the floor/object placement model")
        xyz = [world[i][3] + position[i] for i in range(3)]
        if any(abs(x) >= size/2 for x, size in zip(xyz[:2], floor_size, strict=True)):
            raise ValueError(f"{name}: center outside requested floor {floor_size}")
        if abs(xyz[2]) > 100:
            raise ValueError(f"{name}: height outside Forge coordinate range")
        parent = parents[name]
        entities.append({"id": names[name], "asset_id": asset, "position_m": xyz,
                         "yaw_deg": math.degrees(math.atan2(world[1][0], world[0][0])),
                         "support_id": "floor" if parent == "floor" else names[parent]})
        provenance.append({"entity_id": names[name], "acdc_object": name, "acdc_asset": key,
                           "mapping_key": mapping_key, "pcl_asset_id": asset,
                           "acdc_scale": info.get("scale"), "acdc_bbox_extent": info.get("bbox_extent")})

    center = [sum(e["position_m"][i] for e in entities)/len(entities) for i in range(3)]
    camera_center = [center[0]+.35*floor_size[0], center[1]-.60*floor_size[1], 4.5]
    layout = {"floor_size_m": floor_size, "entities": entities,
              "camera": {"position_m": camera_center, "look_at_m": center, "focal_length_mm": 27}}
    return {"layout": layout}, provenance


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", type=Path, required=True, help="ACDC scene_<id>_info.json")
    parser.add_argument("--graph", type=Path, required=True, help="ACDC scene_<id>_graph.json")
    parser.add_argument("--asset-map", type=Path, required=True, help="JSON category/model to registered asset ID")
    parser.add_argument("--floor-size", type=float, nargs=2, required=True)
    parser.add_argument("--output", type=Path, required=True, help="New Forge arguments JSON")
    parser.add_argument("--provenance", type=Path, help="Optional JSON mapping original objects and scales")
    args = parser.parse_args()
    try:
        if not all(2 <= size <= 30 for size in args.floor_size):
            raise ValueError("floor width and length must be 2–30 metres")
        files = (args.scene, args.graph, args.asset_map)
        payload, provenance = convert(*(json.loads(file.read_text()) for file in files), args.floor_size)
        with args.output.open("x") as stream:
            json.dump(payload, stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.write("\n")
        if args.provenance:
            with args.provenance.open("x") as stream:
                json.dump(provenance, stream, ensure_ascii=False, indent=2, allow_nan=False)
                stream.write("\n")
    except (OSError, KeyError, TypeError, ValueError) as exc:
        parser.exit(2, f"ACDC import: {exc}\n")


if __name__ == "__main__":
    main()
