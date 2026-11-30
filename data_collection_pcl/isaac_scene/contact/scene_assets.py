"""Procedural props for running the native contact skills in generated scenes."""

import argparse
import hashlib
import json
import sys
import tempfile
from pathlib import Path

if __package__:
    from .fixtures import rope_fixture, screw_fixture, static_box
else:
    from fixtures import rope_fixture, screw_fixture, static_box


ROPE_ASSET = "pcl_deformable_rope"
GOAL_ASSET = "pcl_rope_goal"
SCREW_ASSET = "pcl_helical_fastener"
CONTACT_ASSETS = (ROPE_ASSET, GOAL_ASSET, SCREW_ASSET)
ROPE_GOAL_SIZE = (.140, .220, .00036)
HEAD_HEIGHT = .248
HEAD_FROM_STAND_X = -.125
ROPE_HOME_XY = {"franka": (.307, 0.), "quanta": (.399, -.320), "r1pro": (.296, -.372)}
ROPE_TOP = {"franka": .818, "quanta": .666, "r1pro": 1.188}
HEAD_Z = {"franka": .832, "quanta": .680, "r1pro": 1.179}
HEAD_YAW = {"franka": 0., "quanta": -21., "r1pro": 18.}
ROPE_FRICTION = {"franka": (.55, .42), "quanta": (.23, .16), "r1pro": (.23, .16)}


def bench(stage, top, depth, width):
    static_box(stage, "/Model/Top", (0., 0., top - .025), (depth, width, .05), (.32, .38, .43), False)
    for ix, x in enumerate((-.34 * depth, .34 * depth)):
        for iy, y in enumerate((-.39 * width, .39 * width)):
            static_box(stage, f"/Model/Leg{ix}{iy}", (x, y, (top - .05) / 2),
                       (.048, .048, top - .05), (.29, .33, .39), False)


def mount(stage, path, head, *, collide):
    x, y, z = head
    static_box(stage, path + "/Stand", (x + .125, y, z - .148),
               (.034, .048, .20), (.39, .42, .45), collide)
    static_box(stage, path + "/Shelf", (x + .060, y, z - .056),
               (.148, .034, .017), (.39, .42, .45), collide)


def specs():
    yield ROPE_ASSET, "Deformable orange rope for native gripper pushing", "surface", lambda stage: rope_fixture(
        stage, (0., 0.), 0., friction=ROPE_FRICTION["franka"], path="/Model/Rope", visible_only=True)
    yield GOAL_ASSET, "Green target region for pushing a rope", "surface", lambda stage: static_box(
        stage, "/Model/Goal", (0., 0., ROPE_GOAL_SIZE[2] / 2), ROPE_GOAL_SIZE, (.24, .68, .41), False)

    def fastener(stage):
        head = (HEAD_FROM_STAND_X, 0., HEAD_HEIGHT)
        mount(stage, "/Model", head, collide=False)
        screw_fixture(stage, head, group="/Model/Fastener", visible_only=True)

    yield SCREW_ASSET, "Seated hex head screw fixture for native gripper fastening", "surface", fastener
    for model, top in ROPE_TOP.items():
        yield f"pcl_{model}_rope_bench", f"{model} bench for deformable rope pushing", "floor", (
            lambda stage, top=top, model=model: bench(stage, top, .26 if model == "r1pro" else .39, .36))
        yield f"pcl_{model}_screw_bench", f"{model} bench for tightening a hex head screw", "floor", (
            lambda stage, top=HEAD_Z[model] - HEAD_HEIGHT: bench(stage, top, .39, .36))


def register(config, directory):
    from pxr import Usd, UsdGeom

    directory.mkdir(parents=True, exist_ok=True)
    assets = config.setdefault("assets", {})
    for name, label, support, author in specs():
        stage = Usd.Stage.CreateInMemory()
        model = UsdGeom.Xform.Define(stage, "/Model").GetPrim()
        stage.SetDefaultPrim(model)
        UsdGeom.SetStageMetersPerUnit(stage, 1.)
        UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
        author(stage)
        body = stage.GetRootLayer().ExportToString()
        suffix = hashlib.sha256(body.encode()).hexdigest()[:12]
        path = directory / f"{name}-{suffix}.usda"
        if not path.is_file():
            with tempfile.NamedTemporaryFile(mode="w", dir=directory, delete=False) as stream:
                stream.write(body)
            Path(stream.name).replace(path)
        bbox = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "render"])
        size = bbox.ComputeWorldBound(model).ComputeAlignedRange().GetSize()
        assets[name] = {
            "label": label, "path": str(path), "tags": label.lower().split(),
            "metadata": {"size_m": list(size)}, "front_axis": "not_applicable", "support_mode": support,
        }
    config["a42_contact_assets"] = list(CONTACT_ASSETS)
    return config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("assets_dir", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    config = register(json.load(sys.stdin), args.assets_dir.resolve())
    args.output.write_text(json.dumps(config))


if __name__ == "__main__":
    main()
