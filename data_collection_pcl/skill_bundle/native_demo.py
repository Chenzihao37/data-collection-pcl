"""Run Quanta pick and place through an already running native Skill profile."""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import time
import uuid
from pathlib import Path

from data_collection_pcl.config import write_json
from data_collection_pcl.contracts import PICK, PLACE, STATE
from PhyAgentOS.forge.tool_client import ForgeToolClient


async def wait_result(client, invocation):
    deadline = time.monotonic() + 190
    while time.monotonic() < deadline:
        result = await client.invocation_result(invocation)
        if result["data"].get("result") is not None:
            return result["data"]["result"]
        await asyncio.sleep(0.25)
    await client.cancel_invocation(invocation)
    raise TimeoutError(f"No terminal result for {invocation}; cancellation requested")


async def run(runtime_state, output):
    if runtime_state["status"] != "running" or runtime_state["profile"] != "native-quanta":
        raise ValueError("The managed native-quanta profile must be running")
    report = {"passed": False, "runtime": runtime_state, "actions": []}

    async with ForgeToolClient(runtime_state["gateway_url"]) as client:
        async def state():
            response = await client.invoke_query_tool(STATE, {})
            current = response["data"]["response"]["result"]["outputs"]
            if not current["ready"] or current["backend"] != "isaac-quanta-only":
                raise RuntimeError("The Gateway did not resolve a ready native Quanta backend")
            return current["state"]

        report["tools"] = await client.list_tools()
        initial = await state()
        if initial["has_tray"] or initial["tray_owner"] != "rack" or initial["physics_hz"] != 240:
            raise RuntimeError("Unexpected initial tray custody or physics rate")
        report["initial_state"] = initial
        before = initial
        try:
            for tool, arguments in ((PICK, {"lift_m": 0.08}), (PLACE, {})):
                admitted = await client.invoke_action(
                    tool, arguments, caller_id=f"native-demo-{uuid.uuid4().hex}", timeout_ms=180000
                )
                row = {"tool": tool, "arguments": arguments, "admission": admitted, "before": before}
                report["actions"].append(row)
                write_json(output, report)
                invocation = admitted["data"]["invocation_id"]
                print(f"Submitted {tool} {invocation}", flush=True)
                result = await wait_result(client, invocation)
                row["result"] = result
                if result["status"] != "succeeded" or not result["outputs"]["stopped"]:
                    raise RuntimeError(f"{tool} did not succeed with a measured stop: {result}")
                before = await state()
                row["after"] = before
                print(f"Completed {tool} at tick {before['world_step']}", flush=True)
                if tool == PICK:
                    rise = before["tray_pose"][2][3] - initial["tray_pose"][2][3]
                    if not before["has_tray"] or before["tray_owner"] != "quanta_x1" or not (
                        0.055 <= rise <= 0.105
                    ):
                        raise RuntimeError("Measured tray height or custody outside the pick gate")
                    report["measured_lift_m"] = rise
                else:
                    error = math.dist(
                        [row[3] for row in initial["tray_pose"][:3]],
                        [row[3] for row in before["tray_pose"][:3]],
                    )
                    if before["has_tray"] or before["tray_owner"] != "rack" or error > 0.018:
                        raise RuntimeError("Tray release or fixture position outside the place gate")
                    report["measured_place_error_m"] = error
            report["passed"] = True
        finally:
            write_json(output, report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runtime-state", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    asyncio.run(run(json.loads(args.runtime_state.read_text()), args.output))


if __name__ == "__main__":
    main()
