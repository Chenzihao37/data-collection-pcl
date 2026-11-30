"""Native acceptance of the additional isolated profiles through Core's client."""

from __future__ import annotations

import argparse
import asyncio
import time
import uuid
from pathlib import Path

from data_collection_pcl.config import write_json
from PhyAgentOS.forge.tool_client import ForgeToolClient


async def accept(profile: str, url: str, output: Path) -> None:
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    report = {
        "profile": profile,
        "passed": False,
        "scope": "Isolated original robot stack via Core HTTP client",
        "actions": [],
    }
    token = uuid.uuid4().hex
    async with ForgeToolClient(url) as client:
        try:
            info = await client.invoke_query_tool("a42.get_state", {})
            report["initial_state"] = info["data"]["response"]
            if (
                info["data"]["response"]["backend"] != f"isaac-{profile}-only"
                or not info["data"]["response"]["ready"]
            ):
                raise RuntimeError("Wrong or unready native robot profile")
            if profile in {"franka", "ur5e"}:
                operations = [
                    (
                        "move_joints",
                        {"delta_rad": [0.05] + [0.0] * (6 if profile == "franka" else 5)},
                    ),
                    ("home", {}),
                    ("move_eef", {"dx_m": 0.0, "dy_m": 0.0, "dz_m": 0.01}),
                    ("set_gripper", {"opened": False}),
                    ("set_gripper", {"opened": True}),
                ]
            elif profile in {"aliengo", "g1", "pipergo2"}:
                operations = [
                    ("stand", {}),
                    ("move_forward", {"distance_m": 0.2}),
                    ("turn", {"angle_rad": 0.1}),
                ]
                if profile == "g1":
                    operations = [entry for entry in operations if entry[0] != "turn"]
            elif profile == "r1pro":
                operations = [
                    ("move_forward", {"distance_m": 0.15}),
                    ("turn", {"angle_rad": 0.1}),
                    ("move_eef", {"arm": "left", "dx_m": 0.0, "dy_m": 0.0, "dz_m": 0.03}),
                    ("set_gripper", {"arm": "left", "opened": False}),
                    ("set_gripper", {"arm": "left", "opened": True}),
                    ("move_eef", {"arm": "right", "dx_m": 0.0, "dy_m": 0.0, "dz_m": 0.03}),
                    ("set_gripper", {"arm": "right", "opened": False}),
                    ("set_gripper", {"arm": "right", "opened": True}),
                ]
            else:
                operations = [("move_relative", {"dx_m": 0.1, "dy_m": 0.0, "dz_m": 0.1})]
            for index, (operation, arguments) in enumerate(operations):
                row = {"operation": operation, "arguments": arguments}
                report["actions"].append(row)
                admission = await client.invoke_action(
                    f"a42.{profile}.{operation}",
                    arguments,
                    caller_id=f"native-{token}-{index}",
                    timeout_ms=120000,
                )
                row["admission"] = admission
                write_json(output, report)
                ident = admission["data"]["invocation_id"]
                deadline = time.monotonic() + 140
                while time.monotonic() < deadline:
                    status = await client.invocation_status(ident)
                    if status["data"]["phase"] in {"completed", "failed", "cancelled", "unknown"}:
                        response = await client.invocation_result(ident)
                        row["result"] = response["data"]["result"]
                        break
                    await asyncio.sleep(0.1)
                else:
                    await client.cancel_invocation(ident)
                    raise TimeoutError("No terminal result; cancelled without retrying motion")
                write_json(output, report)
                if (
                    row["result"]["status"] != "succeeded"
                    or not row["result"]["outputs"]["stopped"]
                ):
                    raise RuntimeError(f"Native {operation} failed: {row['result']}")
            report["final_state"] = (await client.invoke_query_tool("a42.get_state", {}))["data"][
                "response"
            ]
            report["passed"] = True
        except BaseException as error:
            report["error"] = f"{type(error).__name__}: {error}"
            raise
        finally:
            write_json(output, report)
            print(
                {"profile": profile, "passed": report["passed"], "report": str(output)}, flush=True
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--profile",
        required=True,
        choices=["franka", "ur5e", "aliengo", "g1", "pipergo2", "r1pro", "drone_demo"],
    )
    parser.add_argument("--url", default="http://127.0.0.1:19142")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    asyncio.run(accept(args.profile, args.url, args.output))
