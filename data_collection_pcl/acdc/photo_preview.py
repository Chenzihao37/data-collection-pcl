"""Render the solved scene with protected BEHAVIOR objects inside OmniGibson."""

import argparse
import hashlib
import json
import os
from pathlib import Path
from types import SimpleNamespace

from a42_adapter.behavior_scene import capture, mount, prepare_preview, selected_models
from a42_adapter.generated_scene import bounds


def render(configuration, request):
    source, job = Path(request["source_dir"]), Path(request["job_dir"])
    layout = json.loads((source / "layout.json").read_text())
    behavior = selected_models(configuration, layout)
    os.environ["OMNIGIBSON_DATA_PATH"] = behavior["data_path"]
    import omnigibson as og
    from omnigibson.macros import gm
    from omnigibson.simulator import _launch_app

    gm.USE_GPU_DYNAMICS = False
    gm.ENABLE_OBJECT_STATES = False
    gm.ENABLE_TRANSITION_RULES = False
    gm.DEFAULT_VIEWER_WIDTH = 1280
    gm.DEFAULT_VIEWER_HEIGHT = 900
    og.app = _launch_app()
    from pxr import UsdPhysics

    try:
        og.Environment(configs={
            "scene": {"type": "Scene", "use_floor_plane": False},
            "robots": [], "objects": [],
        })
        sim = og.sim
        sim.stop()
        scene = source / "scene.usda"
        stage = sim.stage
        with sim.editing_usd():
            existing = {prim.GetPath() for prim in stage.Traverse() if prim.IsA(UsdPhysics.Scene)}
            stage.GetPrimAtPath("/World").GetReferences().AddReference(str(scene), "/World")
            imported = [prim for prim in stage.Traverse()
                        if prim.IsA(UsdPhysics.Scene) and prim.GetPath() not in existing]
            for prim in imported:
                prim.SetActive(False)

        def entity_path(name):
            return f"/World/Objects/{name}"

        cell = SimpleNamespace(entities={row["id"]: row for row in layout["entities"]},
                               path=entity_path, obstacles={entity_path(name): bounds(stage, entity_path(name))
                                                            for name in behavior["objects"]})
        mount(sim, cell, behavior["objects"], fixed_base=True)
        prepare_preview(sim, layout["camera"])
        sim.play()
        capture(sim, job / "image.png")
        scene_id = request["arguments"]["scene_id"]
        (job / "summary.json").write_text(json.dumps({
            "source_scene_id": scene_id, "scene_sha256": hashlib.sha256(scene.read_bytes()).hexdigest(),
            "render_profile": request["arguments"]["profile"], "physics": "not_run",
            "behavior_models": behavior["objects"], "renderer": "OmniGibson DatasetObject",
        }))
        (job / "result.json").write_text(json.dumps({"scene_id": scene_id}))
    finally:
        og.shutdown()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--request", type=Path, required=True)
    args = parser.parse_args()
    render(json.loads(args.config.read_text()), json.loads(args.request.read_text()))
