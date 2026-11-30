"""Verify the managed Quanta scene, motion, and MP4 tools over Forge."""

from __future__ import annotations

import argparse
import asyncio
import base64
import hashlib
import uuid
from pathlib import Path

from demo import STATE, query_state
from native_demo import wait_result
from render_native_quanta import read

from data_collection_pcl.config import write_json
from data_collection_pcl.contracts import QUANTA_SCENE_PICK
from PhyAgentOS.forge.tool_client import ForgeToolClient


async def run(output, *, home_preview=False):
    runtime = read(STATE / "instance/run/skills/data-collection-pcl.json")
    if runtime["status"] != "running" or runtime["profile"] != "native-quanta-scene":
        raise RuntimeError("Start a fresh native-quanta-scene profile with demo tools")
    output.mkdir()
    evidence = {"runtime": runtime, "queries": [], "actions": [], "passed": False}
    receipt = output / "workflow.json"
    async with ForgeToolClient(runtime["gateway_url"]) as client:
        async def query(tool, arguments):
            result = query_state(await client.invoke_query_tool(tool, arguments))
            evidence["queries"].append({"tool": tool, "arguments": arguments, "result": result})
            write_json(receipt, evidence)
            return result

        async def action(tool, arguments):
            reply = await client.invoke_action(tool, arguments, caller_id=f"factory-workflow-{uuid.uuid4().hex}",
                                               timeout_ms=180000)
            result = await wait_result(client, reply["data"]["invocation_id"])
            evidence["actions"].append({"tool": tool, "arguments": arguments, "admission": reply, "result": result})
            write_json(receipt, evidence)
            print(tool, result["status"], result.get("error") or "", flush=True)
            if result["status"] != "succeeded":
                raise RuntimeError(f"{tool} failed: {result.get('error')}")
            return result["outputs"]

        async def export(args):
            rendered = await action("a42.demo.export_video", args)
            media = next(item for item in rendered["artifacts"] if item["role"] == "video")
            path = Path(rendered["video_path"])
            with path.open("rb") as file:
                if hashlib.file_digest(file, "sha256").hexdigest() != media["sha256"]:
                    raise RuntimeError("MP4 differs from the published artifact")
            first = await query("isaac.artifact.read", {"artifact_id": media["artifact_id"], "length": 32})
            if b"ftyp" not in base64.b64decode(first["base64"], validate=True):
                raise RuntimeError("Forge returned an invalid MP4 header")
            print(path, flush=True)
            return rendered

        presets = await query("a42.demo.presets", {})
        layout = await query("a42.demo.factory_layout", {})
        built = await action("isaac.scene.build", {"layout": layout["layout"]})
        solved = await action("isaac.scene.solve", {"scene_id": built["scene_id"]})
        if solved["placement"]["status"] != "pass" or solved["placement"]["pending_ids"]:
            raise RuntimeError("Factory placement has unresolved objects")
        scene_id = solved["scene_id"]
        validation = await action("isaac.scene.validate", {"scene_id": scene_id})
        if any(validation["checks"][key] != "pass" for key in ("dependencies", "support")):
            raise RuntimeError("Factory dependency or support check failed")
        await query("a42.get_state", {})
        pick = await action(QUANTA_SCENE_PICK, {"scene_id": scene_id, "object_id": "tray"})
        if not pick["stopped"] or pick["execution"]["tray_owner"] != "quanta_x1":
            raise RuntimeError("Quanta did not stop with the tray")
        args = {"scene_id": scene_id, "recording_id": pick["execution"]["recording_id"]}
        rendered = await export(args)
        if rendered["wall_preset"] != presets["default_wall"] or rendered["floor_preset"] != presets["default_floor"]:
            raise RuntimeError("Default appearance did not match the installed preset catalog")
        evidence["factory_video"] = rendered
        if home_preview:
            evidence["home_appearance_video"] = await export(
                {**args, "wall_preset": "home_plaster", "floor_preset": "home_oak"})
        evidence["passed"] = True
        write_json(receipt, evidence)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--home-preview", action="store_true")
    args = parser.parse_args()
    asyncio.run(run(args.output, home_preview=args.home_preview))


if __name__ == "__main__":
    main()
