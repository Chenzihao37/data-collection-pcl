"""Prepare a synthetic deployment or verify two scene-to-Franka transfers through Forge."""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import sys
import uuid
from pathlib import Path

from demo import STATE, query_state
from native_demo import wait_result

from data_collection_pcl.config import write_json
from data_collection_pcl.contracts import SCENE_PICK
from PhyAgentOS.forge.tool_client import ForgeToolClient


def prepare(output, isaac_python):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "isaac_scene/scripts"))
    from smoke import box_mesh

    output.mkdir(mode=0o700)
    assets = {}
    roles = {}
    for name, size, mode, role, color in (
        ("pick_stand", [0.054, 0.055, 0.775], "floor", "support", "0.24,0.48,0.65"),
        ("place_stand", [0.083, 0.072, 0.775], "floor", "support", "0.22,0.69,0.34"),
        ("grasp_cube", [0.028, 0.034, 0.048], "surface", "box", "0.96,0.34,0.11"),
    ):
        asset = output / (name + ".usda")
        asset.write_text(box_mesh(size).replace("0.24,0.48,0.65", color))
        assets[name] = {"path": str(asset), "label": name, "tags": name.split("_"),
                        "support_mode": mode, "metadata": {"size_m": size},
                        "provenance": {"source_asset_id": name, "license_status": "synthetic",
                                       "allowed_use_scope": "synthetic_test", "attribution": "A42"}}
        roles[name] = role
    write_json(output / "deployment.json", {
        "isaac_python": str(isaac_python), "work_root": str(output / "jobs"),
        "gpu_lock": str(output / "gpu.lock"), "gpu_index": 0, "job_timeout_s": 480,
        "assets": assets, "a42_pick_assets": roles,
    })


def layout(x, y, target_y):
    def entity(name, asset, position, support):
        return dict(id=name, asset_id=asset, position_m=position, yaw_deg=0, support_id=support)

    return {
        "floor_size_m": [3.2, 3.0],
        "camera": {"position_m": [1.2, -1.3, 1.55],
                   "look_at_m": [0.31, 0.03, 0.74], "focal_length_mm": 30},
        "entities": [
            entity("pickup", "pick_stand", [x, y, 0], "floor"),
            entity("destination", "place_stand", [x, target_y, 0], "floor"),
            entity("part", "grasp_cube", [x, y, 0.775], "pickup"),
        ],
    }


async def execute(output, layouts):
    runtime = json.loads((STATE / "instance/run/skills/data-collection-pcl.json").read_text())
    if runtime["status"] != "running" or runtime["profile"] != "native-franka-scene":
        raise RuntimeError("Start the native-franka-scene profile before running this demo")
    output.mkdir()
    async with ForgeToolClient(runtime["gateway_url"]) as client:
        async def action(tool, arguments, expected="succeeded"):
            submission = await client.invoke_action(
                tool, arguments, caller_id=f"a42-scene-{uuid.uuid4().hex}", timeout_ms=180000,
            )
            result = await wait_result(client, submission["data"]["invocation_id"])
            with (output / "calls.jsonl").open("a") as stream:
                stream.write(json.dumps(dict(tool=tool, arguments=arguments, result=result)) + "\n")
            print(tool, result["status"], result.get("error") or "", flush=True)
            if result["status"] != expected:
                raise RuntimeError(f"{tool}: {result['status']} {result.get('error')}")
            return result["outputs"] if expected == "succeeded" else result

        async def scene(value):
            built = await action("isaac.scene.build", {"layout": value})
            solved = await action("isaac.scene.solve", {"scene_id": built["scene_id"]})
            if solved["placement"]["status"] != "pass" or solved["placement"]["pending_ids"]:
                raise RuntimeError(f"Scene solve failed: {solved}")
            revision = solved["scene_id"]
            validated = await action("isaac.scene.validate", {"scene_id": revision})
            if any(validated["checks"][key] != "pass" for key in ("dependencies", "support")):
                raise RuntimeError(f"Scene validation failed: {validated}")
            return revision

        measured = []
        for x, y, target_y in layouts:
            revision = await scene(layout(x, y, target_y))
            outputs = await action(SCENE_PICK, {"scene_id": revision, "object_id": "part",
                                                "target_id": "destination"})
            evidence = outputs["execution"]
            if not outputs["stopped"] or not evidence["contact_grasp_validated"]:
                raise RuntimeError("Contact transfer or stopped state not confirmed")
            measured.append(evidence)
        far = await scene(layout(1.2, 0, 0.11))
        before = query_state(await client.invoke_query_tool("a42.get_state", {}))["state"]
        rejected = await action(SCENE_PICK, {"scene_id": far, "object_id": "part",
                                            "target_id": "destination"}, expected="failed")
        if "outside the verified Franka workcell" not in str(rejected["error"]):
            raise RuntimeError(f"Unexpected rejection: {rejected}")
        after = rejected["outputs"]["final_state"]
        drift = math.dist(before["position_xyz_m"], after["position_xyz_m"])
        if not rejected["outputs"]["stopped"] or drift > 0.003:
            raise RuntimeError(f"Expected a stationary preflight rejection, measured {drift:.5f} m drift")
        write_json(output / "summary.json", {"passed": True, "runtime": runtime,
                                           "measured": measured, "unreachable": rejected,
                                           "rejection_tcp_drift_m": drift})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--prepare-with-isaac", type=Path)
    args = parser.parse_args()
    output = args.output.resolve()
    if args.prepare_with_isaac:
        prepare(output, args.prepare_with_isaac.absolute())
    else:
        asyncio.run(execute(output, [(0.307, 0, 0.11), (0.335, -0.055, 0.062)]))


if __name__ == "__main__":
    main()
