"""Record each published A42 action through the managed native Skill profiles."""

from __future__ import annotations

import argparse
import asyncio
import fcntl
import json
import subprocess
import uuid
from pathlib import Path

from demo import ROOT, STATE, actions, query_state
from native_demo import wait_result

from data_collection_pcl.config import write_json
from PhyAgentOS.forge.tool_client import ForgeToolClient

PROFILES = ("cart", "quanta", "franka", "ur5e", "aliengo", "g1", "pipergo2", "r1pro", "drone_demo")
RUNTIME_STATE = STATE / "instance/run/skills/data-collection-pcl.json"
CONFIG = ROOT.parent / "local/config.json"


def read(path):
    return json.loads(path.read_text())


async def invoke(profile, runtime, output, *, extended_travel=False, contact_pick=False, long_walk=False):
    profile_name = f"native-{profile}" + ("-pick-place" if contact_pick else "")
    if runtime["status"] != "running" or runtime["profile"] != profile_name:
        raise RuntimeError("Wrong managed Runtime")
    report = dict(profile=profile, runtime=runtime, passed=False, actions=[])
    async with ForgeToolClient(runtime["gateway_url"]) as client:
        report["tools"] = await client.list_tools()

        async def state():
            value = query_state(await client.invoke_query_tool("a42.get_state", {}))
            if not value["ready"] or value["backend"] != f"isaac-{profile}-only":
                raise RuntimeError("Gateway did not resolve the expected native profile")
            return value["state"]

        before = await state()
        try:
            if contact_pick:
                params = [{"arm": "right"}, {"arm": "left"}] if profile == "r1pro" else [{}]
                plan = [(f"a42.{profile}.pick_place", choice) for choice in params]
            else:
                plan = actions(profile)
                if long_walk and profile == "g1":
                    plan = [*plan[:1], ("a42.g1.move_forward", {"distance_m": 0.40}),
                            ("a42.g1.move_forward", {"distance_m": 0.40})]
            for tool, parameters in plan:
                if long_walk and profile in {"aliengo", "pipergo2"} and tool.endswith(".move_forward"):
                    parameters = dict(distance_m={"aliengo": 0.75, "pipergo2": 0.90}[profile])
                elif extended_travel and profile in {"aliengo", "g1", "pipergo2", "r1pro"} and tool.endswith(".move_forward"):
                    parameters = dict(distance_m=0.30 if profile == "aliengo" else 0.50)
                elif extended_travel and profile == "drone_demo" and tool.endswith(".move_relative"):
                    parameters = dict(dx_m=0.35, dy_m=0.0, dz_m=0.20)
                if tool == "a42.cart.goto_xy":
                    x, y, _ = before["position_xyz_m"]
                    parameters = dict(x_m=x, y_m=y + 0.25)
                admitted = await client.invoke_action(
                    tool, parameters, caller_id=f"native-video-{uuid.uuid4().hex}", timeout_ms=180000
                )
                row = dict(tool=tool, arguments=parameters, admission=admitted, before=before)
                report["actions"].append(row)
                write_json(output, report)
                result = await wait_result(client, admitted["data"]["invocation_id"])
                row["result"] = result
                if result["status"] != "succeeded" or not result["outputs"]["stopped"]:
                    raise RuntimeError(f"{tool} failed: {result.get('error')} {result.get('status')}")
                before = await state()
                row["after"] = before
                print(f"{profile} {tool} completed at tick {before['world_step']}", flush=True)
            report["passed"] = True
        finally:
            write_json(output, report)
    return report


def cli(arguments, log, timeout):
    with log.open("wb") as stream:
        subprocess.run(["bash", str(ROOT / "paos.sh"), *arguments],
                       stdout=stream, stderr=subprocess.STDOUT, check=True, timeout=timeout)


def locate_run(profile, calls):
    first = calls[0]["admission"]["data"]
    expected = f"{first['invocation_id']}/{first['attempt_id']}"
    pattern = f"native-{profile}-*/native_runs/native/invocations.json"
    for path in (STATE / "evidence/runs").glob(pattern):
        if any(row["caller_id"] == expected for row in read(path).values()):
            return path.parent
    raise RuntimeError("Could not identify the private Runtime recording")


def record(profile, output, *, extended_travel=False, contact_pick=False, long_walk=False):
    output.mkdir()
    name = f"native-{profile}" + ("-pick-place" if contact_pick else "")
    command = ["skill", "start", "data-collection-pcl", "--profile", name]
    previous = read(RUNTIME_STATE) if RUNTIME_STATE.exists() else {}
    if previous.get("status") not in {None, "stopped", "failed"}:
        raise RuntimeError(f"Another Skill Runtime is {previous['status']}")
    try:
        print(f"Starting native-{profile}", flush=True)
        cli(command, output / "skill_start.log", 950)
        runtime = read(RUNTIME_STATE)
        result = asyncio.run(invoke(profile, runtime, output / "calls.json", extended_travel=extended_travel,
                                    contact_pick=contact_pick, long_walk=long_walk))
        native = locate_run(profile, result["actions"])
        write_json(output / "native.json", dict(profile=profile, native=str(native)))
    finally:
        active = read(RUNTIME_STATE)
        if active.get("status") == "running" and active.get("runtime_instance_id") != previous.get("runtime_instance_id"):
            cli(["skill", "stop", "data-collection-pcl"], output / "skill_stop.log", 80)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--profiles", nargs="+", choices=PROFILES, default=PROFILES)
    travel = parser.add_mutually_exclusive_group()
    travel.add_argument("--extended-travel", action="store_true")
    travel.add_argument("--long-walk", action="store_true")
    parser.add_argument("--contact-pick", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    failures = {}
    with (CONFIG.parent / "native-video-recording.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        before = CONFIG.read_bytes()
        configuration = json.loads(before)
        configuration["record_native_video"] = True
        try:
            write_json(CONFIG, configuration)
            for profile in args.profiles:
                try:
                    record(profile, args.output / profile, extended_travel=args.extended_travel,
                           contact_pick=args.contact_pick, long_walk=args.long_walk)
                except Exception as error:
                    print(f"{profile}: {error!r}", flush=True)
                    failures[profile] = str(error)
        finally:
            restored = CONFIG.with_suffix(".restoring")
            restored.write_bytes(before)
            restored.replace(CONFIG)
    write_json(args.output / "summary.json", dict(profiles=args.profiles, failures=failures))
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
