"""Exercise the real managed Skill and Gateway using unchanged Core clients."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import subprocess
import time
import uuid
from pathlib import Path

from data_collection_pcl.contracts import tools_for_backend
from PhyAgentOS.forge.tool_client import ForgeToolClient

ROOT = Path(__file__).resolve().parent
STATE = Path(os.environ.get("A42_STATE_DIR", ROOT / "local")).resolve(strict=True)


def actions(profile):
    prefix = "a42." + profile + "."
    if profile == "cart":
        return [
            (prefix + "move_forward", {"distance_m": 0.25}),
            (prefix + "goto_xy", {"x_m": 0.10, "y_m": 0.10}),
        ]
    if profile == "quanta":
        return [(prefix + "pick_tray", {"lift_m": 0.08}), (prefix + "place_tray", {})]
    if profile in ("franka", "ur5e"):
        return [
            (
                prefix + "move_joints",
                {"delta_rad": [0.05] + [0.0] * (6 if profile == "franka" else 5)},
            ),
            (prefix + "home", {}),
            (prefix + "move_eef", {"dx_m": 0.0, "dy_m": 0.0, "dz_m": 0.01}),
            (prefix + "set_gripper", {"opened": False}),
            (prefix + "set_gripper", {"opened": True}),
        ]
    if profile in ("aliengo", "g1", "pipergo2"):
        result = [(prefix + "stand", {}), (prefix + "move_forward", {"distance_m": 0.2})]
        if profile != "g1":
            result.append((prefix + "turn", {"angle_rad": 0.1}))
        return result
    if profile == "r1pro":
        result = [
            (prefix + "move_forward", {"distance_m": 0.15}),
            (prefix + "turn", {"angle_rad": 0.1}),
        ]
        for arm in ("left", "right"):
            result.extend(
                [
                    (prefix + "move_eef", {"arm": arm, "dx_m": 0.0, "dy_m": 0.0, "dz_m": 0.03}),
                    (prefix + "set_gripper", {"arm": arm, "opened": False}),
                    (prefix + "set_gripper", {"arm": arm, "opened": True}),
                ]
            )
        return result
    return [(prefix + "move_relative", {"dx_m": 0.1, "dy_m": 0.0, "dz_m": 0.1})]


def cli(*arguments):
    result = subprocess.run(
        ["bash", str(ROOT / "paos.sh"), *arguments], capture_output=True, text=True, timeout=70
    )
    print(result.stdout, end="", flush=True)
    if result.returncode:
        raise RuntimeError(result.stdout + result.stderr)
    return dict(arguments=list(arguments), stdout=result.stdout, stderr=result.stderr)


async def terminal(client, ident):
    deadline = time.monotonic() + 20
    while time.monotonic() < deadline:
        value = await client.invocation_result(ident)
        if value["data"].get("result") is not None:
            return value["data"]["result"]
        await asyncio.sleep(0.05)
    raise TimeoutError("Gateway action did not reach a terminal result: " + ident)


def query_state(value):
    return value["data"]["response"]["result"]["outputs"]


async def exercise(profile, cancel_test=False, quanta_cycles=1):
    evidence = dict(
        profile=profile,
        passed=False,
        execution_mode="kinematic_demo",
        physics_validated=False,
        actions=[],
    )
    async with ForgeToolClient("http://127.0.0.1:19143") as client:
        evidence["tools"] = await client.list_tools()
        found = {row["tool_id"] for row in evidence["tools"]["data"]["tools"]}
        assert found == tools_for_backend(f"isaac-{profile}-only"), (profile, found)
        evidence["state_before"] = query_state(await client.invoke_query_tool("a42.get_state", {}))
        assert evidence["state_before"]["state"]["physics_validated"] is False
        plan = actions(profile) * (quanta_cycles if profile == "quanta" else 1)
        for tool_id, arguments in plan:
            started = time.time()
            admitted = await client.invoke_action(
                tool_id, arguments, caller_id="demo-" + uuid.uuid4().hex, timeout_ms=10000
            )
            result = await terminal(client, admitted["data"]["invocation_id"])
            assert result["status"] == "succeeded", result
            assert result["outputs"]["stopped"] is True
            state = query_state(await client.invoke_query_tool("a42.get_state", {}))
            assert state["state"]["execution_mode"] == "kinematic_demo"
            evidence["actions"].append(
                dict(
                    tool_id=tool_id,
                    arguments=arguments,
                    admitted=admitted,
                    result=result,
                    state_after=state,
                    started=started,
                    completed=time.time(),
                )
            )
        if cancel_test:
            admitted = await client.invoke_action(
                "a42.cart.move_forward",
                {"distance_m": 0.2},
                caller_id="cancel-" + uuid.uuid4().hex,
                timeout_ms=10000,
            )
            ident = admitted["data"]["invocation_id"]
            await asyncio.sleep(0.15)
            control = await client.cancel_invocation(ident)
            result = await terminal(client, ident)
            assert result["status"] == "cancelled" and result["outputs"]["stopped"], result
            evidence["cancellation"] = dict(control=control, result=result)
        evidence["state_after"] = query_state(await client.invoke_query_tool("a42.get_state", {}))
        evidence["passed"] = True
    return evidence


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--profiles",
        nargs="+",
        default=[
            "cart",
            "quanta",
            "franka",
            "ur5e",
            "aliengo",
            "g1",
            "pipergo2",
            "r1pro",
            "drone_demo",
        ],
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--quanta-cycles", type=int, default=1)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    receipt = dict(
        passed=False,
        runtime_manager="unchanged Core",
        gateway="official upstream 1.1.1",
        dora_cli="0.4.1",
        physics_validated=False,
        profiles=[],
        cli=[],
    )
    state_file = STATE / "instance/run/skills/data-collection-pcl.json"
    if state_file.exists() and json.loads(state_file.read_text())["status"] != "stopped":
        receipt["cli"].append(cli("skill", "stop", "data-collection-pcl"))
    try:
        for profile in args.profiles:
            receipt["cli"].append(
                cli("skill", "start", "data-collection-pcl", "--profile", "demo-" + profile)
            )
            runtime_state = json.loads(state_file.read_text())
            assert (
                runtime_state["status"] == "running"
                and runtime_state["profile"] == "demo-" + profile
            )
            result = asyncio.run(
                exercise(profile, cancel_test=profile == "cart", quanta_cycles=args.quanta_cycles)
            )
            result["runtime_state"] = runtime_state
            receipt["cli"].append(cli("skill", "status", "data-collection-pcl"))
            receipt["cli"].append(cli("skill", "stop", "data-collection-pcl"))
            stopped = json.loads(state_file.read_text())
            assert stopped["status"] == "stopped", stopped
            result["stopped_state"] = stopped
            receipt["profiles"].append(result)
            args.output.write_text(json.dumps(receipt, indent=2) + "\n")
        receipt["passed"] = True
    finally:
        if state_file.exists() and json.loads(state_file.read_text())["status"] == "running":
            receipt["cli"].append(cli("skill", "stop", "data-collection-pcl"))
        args.output.write_text(json.dumps(receipt, indent=2) + "\n")
    print(
        json.dumps(
            dict(
                passed=receipt["passed"], profiles=len(receipt["profiles"]), report=str(args.output)
            )
        )
    )


if __name__ == "__main__":
    main()
