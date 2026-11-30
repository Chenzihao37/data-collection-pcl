"""Register calibrated Quanta workcell fixtures outside the skill repository."""

import argparse
import json
from pathlib import Path

from prepare_r1pro_scene_assets import box
from pxr import Usd, UsdGeom


def table(stage):
    box(stage, "Deck", (0., 0., .773), (.68, .63, .05), (.19, .25, .32))
    for index, offset in enumerate((-.23, .23)):
        box(stage, f"Leg{index}", (.015, offset, 0.), (.09, .09, .773), (.92, .55, .11))


def register(config, assets):
    assets.mkdir(parents=True, exist_ok=True)
    approval = config.setdefault("a42_quanta_assets", {})
    if config.get("a42_pick_assets", {}).get("franka_compact_drawer") == "fixture_drawer":
        approval["franka_compact_drawer"] = "drawer"
    specifications = {
        "quanta_station_table": ("Quanta low assembly station", "station_table", table),
        "quanta_transfer_block": ("Quanta orange transfer block", "block",
            lambda stage: box(stage, "Body", (0., 0., 0.), (.050, .036, .054), (.93, .27, .07))),
        "quanta_stack_base": ("Quanta blue stack base", "stack_base",
            lambda stage: box(stage, "Body", (0., 0., 0.), (.075, .074, .037), (.14, .55, .71))),
    }
    for name, (label, role, author) in specifications.items():
        path = assets / (name + ".usda")
        stage = Usd.Stage.CreateNew(str(path))
        stage.SetDefaultPrim(UsdGeom.Xform.Define(stage, "/Model").GetPrim())
        UsdGeom.SetStageMetersPerUnit(stage, 1.)
        UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
        author(stage)
        stage.GetRootLayer().Save()
        cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "render"])
        size = cache.ComputeWorldBound(stage.GetDefaultPrim()).ComputeAlignedRange().GetSize()
        config["assets"][name] = {
            "label": label, "path": str(path), "tags": label.lower().split(),
            "metadata": {"size_m": list(size)}, "front_axis": "not_applicable",
            "support_mode": "floor" if role == "station_table" else "surface",
        }
        approval[name] = role


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source_deployment", type=Path)
    parser.add_argument("output_deployment", type=Path)
    parser.add_argument("--assets", type=Path, required=True)
    parser.add_argument("--job-root", type=Path, required=True)
    args = parser.parse_args()
    config = json.loads(args.source_deployment.read_text())
    register(config, args.assets.resolve())
    config.update(work_root=str(args.job_root.resolve()),
                  gpu_lock=str(args.job_root.parent.resolve() / "scene-gpu.lock"))
    with args.output_deployment.open("x") as stream:
        json.dump(config, stream, indent=2, ensure_ascii=False)
        stream.write("\n")
    args.output_deployment.chmod(0o600)


if __name__ == "__main__":
    main()
