"""Explicit native acceptance; requires the real, already-started A42 service.

Moves the isolated cart, checks request deduplication and resource exclusivity,
then verifies measured stop after cancellation and deadline. Never retries motion.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import time
import uuid
from pathlib import Path

from data_collection_pcl.config import write_json
from PhyAgentOS.forge.tool_client import ForgeToolAPIError, ForgeToolClient


async def accept(url: str, destination: Path) -> None:
    if destination.exists():
        raise FileExistsError(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    report = {
        "passed": False,
        "scope": "Isolated native cart via original Core client",
        "checks": {},
    }
    prefix = "native-accept-" + uuid.uuid4().hex

    async with ForgeToolClient(url) as client:

        async def state() -> dict:
            response = await client.invoke_query_tool("a42.get_state", {})
            return response["data"]["response"]

        async def terminal(ident: str, timeout: float = 140) -> dict:
            deadline = time.monotonic() + timeout
            while time.monotonic() < deadline:
                response = await client.invocation_status(ident)
                if response["data"]["phase"] in {"completed", "failed", "cancelled", "unknown"}:
                    result = await client.invocation_result(ident)
                    return result["data"]["result"]
                await asyncio.sleep(0.05)
            await client.cancel_invocation(ident)
            raise TimeoutError("Result unknown; cancel requested without repeating motion")

        try:
            initial = await state()
            if initial["backend"] != "isaac-cart-only" or not initial["ready"]:
                raise RuntimeError("Expected a ready native Isaac cart service")
            report["initial_state"] = initial
            forward_args = {"distance_m": 0.25}
            started = await client.invoke_action(
                "a42.cart.move_forward",
                forward_args,
                caller_id=prefix + "-forward",
                timeout_ms=120000,
            )
            ident = started["data"]["invocation_id"]
            result = await terminal(ident)
            report["checks"]["forward"] = result
            write_json(destination, report)
            if result["status"] != "succeeded" or not result["outputs"]["stopped"]:
                raise RuntimeError(f"Forward failed: {result}")
            after = await state()
            replay = await client.invoke_action(
                "a42.cart.move_forward",
                forward_args,
                caller_id=prefix + "-forward",
                timeout_ms=120000,
            )
            after_replay = await state()
            deduplicated = replay["data"] == started["data"] and (
                after_replay["state"]["world_step"] == after["state"]["world_step"]
            )
            report["checks"]["idempotency_no_extra_physics"] = deduplicated
            if not deduplicated:
                raise RuntimeError("Retry did not preserve the invocation or advanced physics")

            measured = after["state"]
            xy, yaw = measured["position_xyz_m"][:2], measured["yaw_rad"]
            started = await client.invoke_action(
                "a42.cart.goto_xy",
                {"x_m": xy[0] + 0.15 * math.cos(yaw), "y_m": xy[1] + 0.15 * math.sin(yaw)},
                caller_id=prefix + "-goto",
                timeout_ms=120000,
            )
            result = await terminal(started["data"]["invocation_id"])
            report["checks"]["goto_xy"] = result
            write_json(destination, report)
            if result["status"] != "succeeded":
                raise RuntimeError(f"goto_xy failed: {result}")

            before_cancel = await state()
            started = await client.invoke_action(
                "a42.cart.move_forward",
                {"distance_m": 0.5},
                caller_id=prefix + "-cancel",
                timeout_ms=120000,
            )
            ident = started["data"]["invocation_id"]
            rejected = False
            try:
                await client.invoke_action(
                    "a42.cart.move_forward",
                    {"distance_m": 0.1},
                    caller_id=prefix + "-busy",
                )
            except ForgeToolAPIError as error:
                rejected = error.status_code == 409
            report["checks"]["resource_busy_rejected"] = rejected
            if not rejected:
                raise RuntimeError("Overlapping motion was not rejected")
            deadline = time.monotonic() + 10
            while time.monotonic() < deadline:
                current = await state()
                if current["state"]["world_step"] > before_cancel["state"]["world_step"] + 12:
                    break
                await asyncio.sleep(0.01)
            else:
                await client.cancel_invocation(ident)
                raise RuntimeError("No physical progress was observed before cancellation")
            report["cancel_admission"] = await client.cancel_invocation(ident)
            result = await terminal(ident, 30)
            report["checks"]["cancel_running"] = result
            write_json(destination, report)
            if result["status"] != "cancelled" or not result["outputs"]["stopped"]:
                raise RuntimeError(f"Cancellation did not confirm stop: {result}")

            started = await client.invoke_action(
                "a42.cart.move_forward",
                {"distance_m": 0.25},
                caller_id=prefix + "-deadline",
                timeout_ms=100,
            )
            result = await terminal(started["data"]["invocation_id"], 30)
            report["checks"]["deadline"] = result
            if (
                result["status"] != "failed"
                or result["error"] != "deadline_exceeded"
                or not result["outputs"]["stopped"]
            ):
                raise RuntimeError(f"Deadline did not confirm stop: {result}")
            report["final_state"] = await state()
            report["passed"] = True
        except BaseException as error:
            report["error"] = f"{type(error).__name__}: {error}"
            raise
        finally:
            write_json(destination, report)
            print(json.dumps({"passed": report["passed"], "report": str(destination)}), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:19142")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    asyncio.run(accept(args.url, args.output))
