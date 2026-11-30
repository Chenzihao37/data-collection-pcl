"""Author a small compatible fixture library outside the Skill repository."""

import argparse
import copy
import json
from pathlib import Path

from pxr import Gf, Usd, UsdGeom

DRAWER = "franka_compact_drawer"
SOCKET = "franka_keyed_socket"
PEG = "franka_keyed_peg"
CUBE = "bench_grasp_cube"
NFS_PROPS = [
    "synthesis28_objects:bf3a76f1ea46c739",  # wooden pallet
    "synthesis28_objects:f3f7c3abb3507ce2",  # potted plant
]


def variant(assets, approved, folder, source_id, suffix, label, recolor, transform):
    base = assets[source_id]
    name = f"{source_id}_{suffix}"
    path = folder / f"{name}.usda"
    if path.exists():
        raise FileExistsError(path)
    initial = Usd.Stage.Open(base["path"])
    if not initial.GetRootLayer().Export(str(path)):
        raise RuntimeError(f"Could not write {path}")
    stage = Usd.Stage.Open(str(path))
    for prim in stage.Traverse():
        mesh = UsdGeom.Mesh(prim)
        if not mesh:
            continue
        if color := recolor(prim):
            mesh.CreateDisplayColorAttr([Gf.Vec3f(*color)])
        attr = mesh.GetPointsAttr()
        points = [Gf.Vec3f(*transform(prim, p)) for p in attr.Get()]
        attr.Set(points)
        mesh.CreateExtentAttr().Set(UsdGeom.PointBased.ComputeExtent(points))
    stage.GetRootLayer().Save()
    bbox = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "render"])
    size = bbox.ComputeWorldBound(stage.GetDefaultPrim()).ComputeAlignedRange().GetSize()
    row = copy.deepcopy(base)
    row.update(path=str(path), label=label, tags=label.lower().split(), metadata={"size_m": list(size)})
    assets[name] = row
    approved[name] = approved[source_id]
    return name


def variant_drawer_point(prim, point):
    x, y, z = point
    # Add a thicker housing cap while keeping the slide and grasp geometry.
    return x, y, z + .006 if prim.GetName() == "Cap" and z > .134 else z


def variant_socket_point(prim, point):
    x, y, z = point
    if prim.GetName().endswith("Guide"):
        x += -.0016 if x > 0 else .0016
    return x, y, z


def color_drawer(prim):
    path = str(prim.GetPath())
    if "/Handle" in path:
        return .88, .65, .28
    if "/Moving/" in path:
        return .54, .20, .37
    return .26, .26, .37


def prepare(config, folder):
    folder.mkdir(parents=True, exist_ok=True)
    assets, approved = config["assets"], config["a42_pick_assets"]
    drawer = variant(assets, approved, folder, DRAWER, "plum", "Plum compact stock drawer",
                     color_drawer, variant_drawer_point)
    cube = variant(assets, approved, folder, CUBE, "blue_short", "Blue low grasp block",
                   lambda _: (.12, .43, .82), lambda _, p: (1.04 * p[0], .94 * p[1], .94 * p[2]))
    socket = variant(assets, approved, folder, SOCKET, "narrow", "Blue narrow keyed socket",
                     lambda _: (.12, .38, .62), variant_socket_point)
    peg = variant(assets, approved, folder, PEG, "lime_narrow", "Lime narrow keyed peg",
                  lambda _: (.31, .73, .16), lambda _, p: (.886 * p[0], p[1], p[2]))
    config["a42_franka_variants"] = {
        "load_drawer": [{"fixture": DRAWER, "part": CUBE}, {"fixture": drawer, "part": cube}],
        "insert_peg": [
            {"fixture": SOCKET, "part": PEG, "placement_shift_bounds_m": [-.026, -.025]},
            {"fixture": socket, "part": peg, "placement_shift_bounds_m": [-.0174, -.0166]},
        ],
        "floor_props": NFS_PROPS,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source_deployment", type=Path)
    parser.add_argument("output_deployment", type=Path)
    parser.add_argument("--assets", type=Path, required=True)
    parser.add_argument("--job-root", type=Path, required=True)
    args = parser.parse_args()
    if args.output_deployment.exists():
        raise FileExistsError(args.output_deployment)
    config = json.loads(args.source_deployment.read_text())
    prepare(config, args.assets.resolve())
    job_root = args.job_root.resolve()
    config.update(work_root=str(job_root), gpu_lock=str(job_root.parent / "scene-gpu.lock"))
    with args.output_deployment.open("x") as file:
        json.dump(config, file, indent=2, ensure_ascii=False)
        file.write("\n")
    args.output_deployment.chmod(0o600)


if __name__ == "__main__":
    main()
