"""Run the supported Chinese factory-tray request and export its native video."""

from __future__ import annotations

import argparse
import asyncio
import json
import re
import subprocess
import sys
import uuid
from pathlib import Path

from demo import ROOT, STATE, query_state
from native_demo import wait_result
from record_native_actions import locate_run

from data_collection_pcl.config import write_json
from data_collection_pcl.contracts import QUANTA_SCENE_PICK
from data_collection_pcl.isaac_scene.adapter.demo_presets import (
    ASSET_SEARCHES,
    factory_layout,
    select_floor_asset,
)
from PhyAgentOS.forge.tool_client import ForgeToolClient

FACTORY_REQUEST = re.compile(
    r"(?:请)?(?:构造|生成|创建)一个工厂场景[，,]在里面放入量子一号(?:机器人)?[，,]"
    r"(?:实现|让它)?(?:走|开)过去(?:抓取|拾取)托盘(?:的任务)?[。！!]?"
)
METAL = (0.19, 0.27, 0.33)
AMBER = (0.87, 0.55, 0.10)
USD_HEADER = '#usda 1.0\n(defaultPrim="Model"\nmetersPerUnit=1\nupAxis="Z")\ndef Xform "Model" {'


def prepare(base_deployment, output, *, synthesis_root=None):
    sys.path.insert(0, str(ROOT.parent / "isaac_scene/scripts"))
    from smoke import box_mesh

    source = json.loads(base_deployment.read_text())
    source["work_root"] = str(output / "jobs")
    source["assets"] = source["assets"].copy()
    if synthesis_root is not None:
        library = synthesis_root.resolve(strict=True)
        catalog = library / "catalog/objects.sqlite"
        with catalog.open("rb") as stream:
            if stream.read(16) != b"SQLite format 3\x00":
                raise ValueError("Expected the approved Synthesis objects SQLite catalog")
        entrypoints = library / "entrypoints"
        if not entrypoints.is_dir():
            raise ValueError("Synthesis entrypoints directory was not found")
        source.setdefault("catalogs", {})["synthesis"] = {
            "path": str(catalog), "entrypoint_roots": [str(entrypoints)],
            "allowed_use_scope": "internal_noncommercial_research",
        }
    output.mkdir(mode=0o700, parents=True)
    roles = {}
    for name, size, color, label, role in (
        ("tray_rack", [1.02, 0.75, 0.75], (0.22, 0.37, 0.48), "Tray handling rack", "rack"),
        ("factory_bench", [1.05, 0.66, 0.8], (0.30, 0.38, 0.48), "Factory inspection workbench", None),
        ("tool_cabinet", [0.64, 0.55, 1.48], (0.40, 0.49, 0.55), "Factory tool cabinet", None),
    ):
        asset = output / (name + ".usda")
        asset.write_text(factory_fixture(box_mesh, name, size, color))
        source["assets"][name] = {"path": str(asset), "label": label, "tags": name.split("_"),
                                   "support_mode": "floor", "metadata": {"size_m": size}}
        if role:
            roles[name] = role
    board = mesh_body(box_mesh([0.75, 0.625, 0.012]), "Board")
    handle = mesh_body(box_mesh([0.12, 0.018, 0.018]), "Grip", (0.95, 0.68, 0.15))
    tray = output / "quanta_tray.usda"
    parts = [USD_HEADER, board]
    for side, y in (("left", 0.266), ("right", -0.266)):
        parts.append(translated(side, (-0.4, y, 0.111), handle))
    tray.write_text("\n".join([*parts, "}\n"]))
    source["assets"]["quanta_tray"] = {"path": str(tray), "label": "Quanta dual-hand tray",
                                       "tags": ["quanta", "tray"], "support_mode": "surface"}
    roles["quanta_tray"] = "tray"
    source["a42_quanta_assets"] = roles
    write_json(output / "deployment.json", source)


def mesh_body(box, name, color=None):
    body = box.split('def Xform "Model" {\n', 1)[1].rsplit("}", 1)[0]
    body = body.replace('def Mesh "Body"', f'def Mesh "{name}"', 1)
    if color is not None:
        body = body.replace("0.24,0.48,0.65", ",".join(map(str, color)))
    return body


def translated(name, position, mesh):
    return (f'def Xform "{name}" {{\n double3 xformOp:translate = {position}\n'
            ' uniform token[] xformOpOrder = ["xformOp:translate"]\n' + mesh + "\n}")


def factory_fixture(box_mesh, name, size, color):
    x, y, z = size
    pieces = []

    def add(part, dimensions, offset, paint):
        pieces.append(translated(part, offset, mesh_body(box_mesh(dimensions), "Shape", paint)))

    if name == "tool_cabinet":
        add("Body", (x, y - 0.035, z), (0.0, 0.0175, 0.0), color)
        for i in range(5):
            h = 0.12 + i * 0.245
            add(f"Drawer{i}", (x - 0.04, 0.022, 0.223), (0.0, -y / 2 + 0.024, h), METAL)
            add(f"Pull{i}", (0.22, 0.013, 0.027), (0.0, -y / 2 + 0.0065, h + 0.153), AMBER)
    else:
        deck = 0.045 if name == "tray_rack" else 0.06
        add("Deck", (x, y, deck), (0.0, 0.0, z - deck), color)
        for i, sx, sy in ((0, -1, -1), (1, -1, 1), (2, 1, -1), (3, 1, 1)):
            add(f"Leg{i}", (0.075, 0.075, z - deck),
                (sx * (x / 2 - 0.065), sy * (y / 2 - 0.065), 0.0), METAL)
        add("Brace", (x - 0.07, 0.045, 0.075), (0.0, y / 2 - 0.065, 0.23), color)
        add("FrontEdge", (x - 0.10, 0.033, 0.036), (0.0, -y / 2 + 0.04, z - deck - 0.036), AMBER)
    return "\n".join([USD_HEADER, *pieces, "}\n"])


async def search_factory_assets(client, output):
    selected = {}
    evidence = {}
    try:
        for role, filters in ASSET_SEARCHES.items():
            arguments = {**filters, "source": "synthesis", "limit": 8}
            response = query_state(await client.invoke_query_tool("isaac.asset.search", arguments))
            evidence[role] = {"arguments": arguments, "response": response}
            asset = select_floor_asset(response["assets"], role)
            selected[role] = asset
            evidence[role]["selected_asset_id"] = asset["asset_id"]
            print(f"isaac.asset.search {role} {asset['asset_id']}", flush=True)
        return selected
    finally:
        write_json(output / "asset_search.json", evidence)


async def record(output, request, *, use_synthesis=False, with_walls=False):
    runtime = json.loads((STATE / "instance/run/skills/data-collection-pcl.json").read_text())
    if runtime["status"] != "running" or runtime["profile"] != "native-quanta-scene":
        raise RuntimeError("Expected the native-quanta-scene runtime")
    calls = []
    async with ForgeToolClient(runtime["gateway_url"]) as client:
        async def action(tool, arguments):
            admitted = await client.invoke_action(
                tool, arguments, caller_id=f"quanta-factory-{uuid.uuid4().hex}", timeout_ms=180000,
            )
            result = await wait_result(client, admitted["data"]["invocation_id"])
            row = dict(tool=tool, arguments=arguments, admission=admitted, result=result)
            calls.append(row)
            write_json(output / "forge_calls.json", calls)
            print(tool, result["status"], result.get("error") or "", flush=True)
            if result["status"] != "succeeded":
                raise RuntimeError(f"{tool}: {result.get('error')}")
            return row

        selected = await search_factory_assets(client, output) if use_synthesis else {}
        layout = factory_layout(selected, with_walls=with_walls)
        built = await action("isaac.scene.build", {"layout": layout})
        solved = await action("isaac.scene.solve", {"scene_id": built["result"]["outputs"]["scene_id"]})
        scene = solved["result"]["outputs"]
        if scene["placement"]["status"] != "pass" or scene["placement"]["pending_ids"]:
            raise RuntimeError(f"Cannot execute the generated factory: {scene['placement']}")
        scene_id = scene["scene_id"]
        validation = await action("isaac.scene.validate", {"scene_id": scene_id})
        checks = validation["result"]["outputs"]["checks"]
        if checks["dependencies"] != "pass" or checks["support"] != "pass":
            raise RuntimeError(f"Factory scene checks did not pass: {checks}")
        pick = await action(QUANTA_SCENE_PICK, {"scene_id": scene_id, "object_id": "tray"})
        result = pick["result"]["outputs"]
        if not result["stopped"] or result["execution"]["tray_owner"] != "quanta_x1":
            raise RuntimeError("Expected a stopped Quanta holding the tray")
    native = locate_run("quanta", [pick])
    write_json(output / "native.json", {"native": str(native)})
    write_json(output / "calls.json", {"profile": "quanta", "runtime": runtime,
                                      "actions": [pick], "passed": True})
    write_json(output / "summary.json", {"request": request, "scene_id": scene_id,
                                       "validation": checks, "catalog_assets": selected,
                                       "floor_size_m": layout["floor_size_m"], "walls": layout.get("walls"),
                                       "execution": result["execution"]})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--prepare-from", type=Path)
    parser.add_argument("--synthesis-root", type=Path, help="Reviewed Synthesis object library for deployment preparation")
    parser.add_argument("--use-synthesis", action="store_true", help="Search the installed Synthesis catalog for factory fixtures")
    parser.add_argument("--with-walls", action="store_true", help="Add factory back and side walls")
    parser.add_argument("--request")
    parser.add_argument("--renderer-python", type=Path)
    args = parser.parse_args()
    output = args.output.resolve()
    if args.prepare_from:
        prepare(args.prepare_from, output, synthesis_root=args.synthesis_root)
        return
    if args.synthesis_root:
        parser.error("--synthesis-root requires --prepare-from")
    request = (args.request or "").strip()
    if not FACTORY_REQUEST.fullmatch(request):
        parser.error("The template accepts a factory task for Quanta to pick a tray")
    if not args.renderer_python or not args.renderer_python.is_file():
        parser.error("Set --renderer-python to the local Isaac renderer launcher")
    output.mkdir(mode=0o700)
    paos = ["bash", str(ROOT / "paos.sh")]
    runtime_path = STATE / "instance/run/skills/data-collection-pcl.json"
    previous = json.loads(runtime_path.read_text()) if runtime_path.exists() else {}
    if previous.get("status") not in {None, "stopped", "failed"}:
        raise RuntimeError("Another A42 Skill runtime is active")
    subprocess.run([*paos, "skill", "start", "data-collection-pcl", "--profile", "native-quanta-scene"], check=True)
    try:
        asyncio.run(record(output, request, use_synthesis=args.use_synthesis, with_walls=args.with_walls))
    except BaseException:
        subprocess.run([*paos, "skill", "stop", "data-collection-pcl"], check=False)
        raise
    subprocess.run([*paos, "skill", "stop", "data-collection-pcl"], check=True)
    renderer = args.renderer_python.resolve()
    launcher = ["bash", str(renderer)] if renderer.suffix == ".sh" else [str(renderer)]
    subprocess.run([*launcher, str(ROOT / "render_native_actions.py"),
                    "--recording", str(output), "--output", str(output / "video")], check=True)


if __name__ == "__main__":
    main()
