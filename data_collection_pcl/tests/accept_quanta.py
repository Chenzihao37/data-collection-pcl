"""Explicit native Quanta acceptance through the unchanged Core client.

Default: pick, measured lift, and return/release at the declared tray fixture.
--interrupt-place additionally cancels a second held-tray placement and checks
that custody is retained and further automatic motion is blocked.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import time
import uuid
from pathlib import Path

from data_collection_pcl.config import write_json
from data_collection_pcl.contracts import PICK, PLACE, STATE
from PhyAgentOS.forge.tool_client import ForgeToolAPIError, ForgeToolClient


async def accept(url: str, destination: Path, *, interrupt_place: bool = False) -> None:
    if destination.exists():
        raise FileExistsError(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    report = {
        "passed": False,
        "scope": "Native Quanta and empty assisted tray fixture",
        "contact_grasp_validated": False,
        "checks": {},
    }
    prefix = "quanta-accept-" + uuid.uuid4().hex
    async with ForgeToolClient(url) as client:

        async def state() -> dict:
            response = await client.invoke_query_tool(STATE, {})
            return response["data"]["response"]

        async def terminal(ident: str, timeout: float = 200) -> dict:
            deadline = time.monotonic() + timeout
            while time.monotonic() < deadline:
                response = await client.invocation_status(ident)
                if response["data"]["phase"] in {"completed", "failed", "cancelled", "unknown"}:
                    result = await client.invocation_result(ident)
                    return result["data"]["result"]
                await asyncio.sleep(0.1)
            await client.cancel_invocation(ident)
            raise TimeoutError("Unknown remote result; cancel requested, no motion re-POST")

        async def action(tool: str, label: str) -> tuple[dict, dict]:
            admission = await client.invoke_action(
                tool,
                {"lift_m": 0.08} if tool == PICK else {},
                caller_id=prefix + label,
                timeout_ms=180000,
            )
            report[label + "_admission"] = admission
            write_json(destination, report)
            result = await terminal(admission["data"]["invocation_id"])
            report["checks"][label] = result
            write_json(destination, report)
            if result["status"] != "succeeded" or not result["outputs"]["stopped"]:
                raise RuntimeError(f"{label} failed: {result}")
            return admission, result

        try:
            initial = await state()
            if initial["backend"] != "isaac-quanta-only" or not initial["ready"]:
                raise RuntimeError("Expected a ready native Quanta profile")
            report["initial_state"] = initial
            try:
                await client.invoke_action(PLACE, {}, caller_id=prefix + "-empty-place")
            except ForgeToolAPIError as error:
                report["checks"]["empty_place_rejected"] = error.status_code == 409
            if report["checks"].get("empty_place_rejected") is not True:
                raise RuntimeError("Empty-hand placement was not rejected")
            started, picked = await action(PICK, "pick")
            held = picked["outputs"]["final_state"]
            rise = held["tray_pose"][2][3] - initial["state"]["tray_pose"][2][3]
            report["measured_lift_m"] = rise
            if (
                not held["has_tray"]
                or held["tray_owner"] != "quanta_x1"
                or not 0.055 <= rise <= 0.105
            ):
                raise RuntimeError(
                    "Measured lift or custody did not match the original acceptance bounds"
                )
            before = await state()
            replay = await client.invoke_action(
                PICK,
                {"lift_m": 0.08},
                caller_id=prefix + "pick",
                timeout_ms=180000,
            )
            after = await state()
            deduplicated = replay["data"] == started["data"] and (
                before["state"]["world_step"] == after["state"]["world_step"]
            )
            report["checks"]["pick_deduplicated_without_physics"] = deduplicated
            if not deduplicated:
                raise RuntimeError("Duplicate pickup advanced physics or changed identity")
            try:
                await client.invoke_action(
                    PICK, {"lift_m": 0.08}, caller_id=prefix + "-double-pick"
                )
            except ForgeToolAPIError as error:
                report["checks"]["double_pick_rejected"] = error.status_code == 409
            if report["checks"].get("double_pick_rejected") is not True:
                raise RuntimeError("Pickup with occupied hands was not rejected")
            _, placed = await action(PLACE, "place")
            measured = placed["outputs"]["manipulation"]
            final = placed["outputs"]["final_state"]
            if (
                final["has_tray"]
                or final["tray_owner"] != "rack"
                or measured["measured_position_error_m"] > 0.018
                or measured["measured_orientation_error_rad"] > 0.12
            ):
                raise RuntimeError("Measured placement/release did not pass the original gates")
            if interrupt_place:
                await action(PICK, "pick_for_cancel")
                before = await state()
                started = await client.invoke_action(
                    PLACE,
                    {},
                    caller_id=prefix + "-cancel-place",
                    timeout_ms=180000,
                )
                ident = started["data"]["invocation_id"]
                report["cancelled_place_admission"] = started
                deadline = time.monotonic() + 20
                while time.monotonic() < deadline:
                    current = await state()
                    if current["state"]["world_step"] > before["state"]["world_step"] + 2:
                        break
                    await asyncio.sleep(0.01)
                else:
                    await client.cancel_invocation(ident)
                    raise RuntimeError("No physical progress observed before cancellation")
                report["cancel_request"] = await client.cancel_invocation(ident)
                cancelled = await terminal(ident, 45)
                report["checks"]["held_place_cancelled"] = cancelled
                held = cancelled["outputs"]["final_state"]
                if (
                    cancelled["status"] != "cancelled"
                    or not cancelled["outputs"]["stopped"]
                    or not held["has_tray"]
                    or held["tray_owner"] != "quanta_x1"
                ):
                    raise RuntimeError("Cancelled placement did not stop with retained custody")
                blocked = await state()
                if blocked["ready"] or not blocked["state"]["recovery_required"]:
                    raise RuntimeError(
                        "Interrupted manipulation did not block automatic continuation"
                    )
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
    parser.add_argument("--interrupt-place", action="store_true")
    args = parser.parse_args()
    asyncio.run(accept(args.url, args.output, interrupt_place=args.interrupt_place))
