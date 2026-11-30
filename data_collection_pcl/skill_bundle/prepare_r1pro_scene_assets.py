"""Register the R1Pro station primitives in an external deployment asset directory."""

import argparse
import json
from pathlib import Path

from pxr import Gf, Usd, UsdGeom

ROWS = {
    "r1pro_pick_pedestal": ("R1Pro source pedestal", "pickup", (.075, .072, 1.348), (.27, .38, .48)),
    "r1pro_receive_pedestal": ("R1Pro receiving pedestal", "receiving", (.10, .10, 1.348), (.16, .63, .39)),
    "r1pro_transfer_block": ("R1Pro orange workpiece", "block", (.046, .042, .044), (.94, .43, .12)),
    "r1pro_stack_base": ("R1Pro green stack base", "stack_base", (.082, .082, .040), (.16, .61, .26)),
    "r1pro_transfer_peg": ("R1Pro golden rectangular peg", "peg", (.046, .042, .062), (.94, .71, .12)),
    "r1pro_source_riser": ("R1Pro narrow tabletop pickup riser", "pickup_riser", (.075, .072, .108), (.26, .44, .65)),
    "r1pro_target_riser": ("R1Pro tabletop target riser", "target_riser", (.144, .141, .108), (.22, .36, .44)),
}


def box(stage, name, center, size, color):
    mesh = UsdGeom.Mesh.Define(stage, "/Model/" + name)
    x, y, z = size
    cx, cy, bottom = center
    points = [Gf.Vec3f(cx + i*x/2, cy + j*y/2, bottom + height)
              for height in (0., z) for i, j in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
    mesh.CreatePointsAttr(points)
    mesh.CreateFaceVertexCountsAttr([4] * 6)
    mesh.CreateFaceVertexIndicesAttr([3,2,1,0,4,5,6,7,0,1,5,4,1,2,6,5,2,3,7,6,3,0,4,7])
    mesh.CreateExtentAttr(UsdGeom.PointBased.ComputeExtent(points))
    mesh.CreateSubdivisionSchemeAttr("none")
    mesh.CreateDisplayColorAttr([Gf.Vec3f(*color)])


def table(stage, height):
    box(stage, "Top", (0., 0., height - .044), (.28, .31, .044), (.29, .37, .44))
    for i, x in enumerate((-.109, .109)):
        for j, y in enumerate((-.125, .125)):
            box(stage, f"Leg{i}{j}", (x, y, 0.), (.034, .034, height - .044), (.72, .53, .15))


def socket(stage):
    box(stage, "Seat", (0., 0., 0.), (.115, .109, .013), (.14, .54, .59))
    for suffix, sign in (("Left", -1), ("Right", 1)):
        box(stage, "Guide" + suffix, (sign*.042, 0., .013), (.020, .106, .032), (.13, .43, .55))
        box(stage, "Stop" + suffix, (0., sign*.040, .013), (.064, .017, .032), (.13, .43, .55))


def register(config, assets):
    assets.mkdir(parents=True, exist_ok=True)
    approved = config.setdefault("a42_r1pro_assets", {})
    if config.get("a42_pick_assets", {}).get("franka_compact_drawer") == "fixture_drawer":
        approved["franka_compact_drawer"] = "drawer"
    composed = {
        "r1pro_low_station_table": ("R1Pro compact assembly table", "station_table",
                                    lambda stage: table(stage, 1.24)),
        "r1pro_station_table": ("R1Pro tall assembly table", "station_table",
                                lambda stage: table(stage, 1.348)),
        "r1pro_guide_socket": ("R1Pro assembly peg guide socket", "socket", socket),
    }
    for name, (label, role, size, color) in ROWS.items():
        def primitive(stage, size=size, color=color):
            box(stage, "Box", (0., 0., 0.), size, color)
        composed[name] = label, role, primitive

    for name, (label, role, build) in composed.items():
        path = assets / (name + ".usda")
        stage = Usd.Stage.CreateNew(str(path))
        stage.SetDefaultPrim(UsdGeom.Xform.Define(stage, "/Model").GetPrim())
        UsdGeom.SetStageMetersPerUnit(stage, 1.)
        UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
        build(stage)
        stage.GetRootLayer().Save()
        bbox = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "render"])
        size = bbox.ComputeWorldBound(stage.GetDefaultPrim()).ComputeAlignedRange().GetSize()
        config["assets"][name] = {"label": label, "path": str(path), "tags": label.lower().split(),
            "metadata": {"size_m": list(size)}, "front_axis": "not_applicable",
            "support_mode": "floor" if role in {"pickup", "receiving", "station_table"} else "surface"}
        approved[name] = role


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source_deployment", type=Path)
    parser.add_argument("output_deployment", type=Path)
    parser.add_argument("--assets", type=Path, required=True)
    parser.add_argument("--job-root", type=Path, required=True)
    args = parser.parse_args()
    config = json.loads(args.source_deployment.read_text())
    register(config, args.assets.resolve())
    config.update(work_root=str(args.job_root.resolve()), gpu_lock=str(args.job_root.parent.resolve() / "scene-gpu.lock"))
    with args.output_deployment.open("x") as stream:
        json.dump(config, stream, indent=2, ensure_ascii=False)
        stream.write("\n")
    args.output_deployment.chmod(0o600)


if __name__ == "__main__":
    main()
