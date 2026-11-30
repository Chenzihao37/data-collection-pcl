"""Single-owner action queue, durable intent and measured-stop lifecycle.

HTTP threads only enqueue/read/cancel. The main thread alone calls the backend.
No simulation dependency is imported here, so lifecycle tests use a fake plant.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
import threading
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Protocol, cast

from .config import write_json
from .contracts import (
    CART_TOOLS,
    GOTO,
    MAX_ACTION_MS,
    PICK,
    PLACE,
    QUANTA_TOOLS,
    RequestError,
    arguments,
    tools_for_backend,
)
from .recording_artifact import publish_recording


def timestamp() -> str:
    return datetime.now(timezone.utc).isoformat()


class MotionInterruptedError(RuntimeError):
    """Cooperative cancellation/deadline at a physical step boundary."""


class Backend(Protocol):
    def measure(self) -> dict[str, Any]: ...

    def stop(self) -> dict[str, Any]: ...


class NavigationBackend(Backend, Protocol):
    def move(self, target: list[float], checkpoint: Any) -> dict[str, Any]: ...


class ManipulationBackend(Backend, Protocol):
    def perform(
        self, tool_id: str, params: dict[str, float], checkpoint: Any
    ) -> dict[str, Any]: ...


class ActionRuntime:
    """One active robot profile with no overlapping actions or blind POST retries."""

    def __init__(self, output: Path, backend_kind: str = "isaac-cart-only", *,
                 contact_pick=False, recording_root: Path | None = None):
        self.output = output
        self.backend_kind = backend_kind
        self.tool_ids = tools_for_backend(backend_kind, contact_pick=contact_pick)
        self.path = output / "invocations.json"
        self.recording_root = recording_root
        self.lock = threading.RLock()
        self.identity = "a42-" + uuid.uuid4().hex
        self.records: dict[str, dict[str, Any]] = {}
        self.cancel_events: dict[str, threading.Event] = {}
        self.active: str | None = None
        self.ready = False
        self.fault: str | None = None
        self.state: dict[str, Any] = {}
        self.shutdown = threading.Event()
        if self.path.exists():
            self.records = json.loads(self.path.read_text())
            for record in self.records.values():
                if record["phase"] not in {"completed", "failed", "cancelled", "unknown"}:
                    record.update(phase="unknown", finished_at=timestamp())
                    record["result"] = {
                        "status": "unknown",
                        "outputs": {},
                        "error": "Process restarted during an unfinished action; physical state unknown",
                    }
                if record["phase"] == "unknown":
                    self.fault = (
                        "Unreconciled previous invocation; use an inspected, fresh run directory"
                    )
            self._save()

    def _save(self) -> None:
        write_json(self.path, self.records)

    def set_ready(self, state: dict[str, Any]) -> None:
        with self.lock:
            self.state = copy.deepcopy(state)
            self.ready = self.fault is None

    def snapshot(self) -> dict[str, Any]:
        with self.lock:
            return {
                "runtime_instance_id": self.identity,
                "ready": self.ready,
                "busy": self.active is not None,
                "active_invocation_id": self.active,
                "binding_error": self.fault,
                "backend": self.backend_kind,
                "paused_between_actions": True,
                "state": copy.deepcopy(self.state),
                "scope": "Isolated robot profile; no whole-workflow or contact-grasp claim",
            }

    def admit(self, tool_id: str, payload: Any) -> dict[str, Any]:
        if tool_id not in self.tool_ids or tool_id == "a42.get_state":
            raise RequestError("Not an Action tool", "unknown_tool", 404)
        if not isinstance(payload, dict) or set(payload) - {"arguments", "caller_id", "timeout_ms"}:
            raise RequestError("Unexpected invocation envelope fields")
        params = arguments(tool_id, payload.get("arguments", {}))
        caller = payload.get("caller_id")
        if not isinstance(caller, str) or not 1 <= len(caller) <= 200:
            raise RequestError("A non-empty caller_id (at most 200 chars) is required")
        timeout = payload.get("timeout_ms", 120000)
        timeout_limit = MAX_ACTION_MS.get(tool_id, 180000)
        if type(timeout) is not int or not 100 <= timeout <= timeout_limit:
            raise RequestError(f"timeout_ms must be an integer in [100, {timeout_limit}]")
        fingerprint = hashlib.sha256(
            json.dumps(
                [tool_id, params, timeout],
                sort_keys=True,
                allow_nan=False,
            ).encode()
        ).hexdigest()
        with self.lock:
            for record in self.records.values():
                if record["caller_id"] == caller:
                    if record["fingerprint"] != fingerprint:
                        raise RequestError(
                            "caller_id was used for a different request", "conflict", 409
                        )
                    return self._admission(record)
            if not self.ready or self.shutdown.is_set():
                raise RequestError(self.fault or "Runtime is not ready", "not_ready", 503)
            if self.active is not None:
                raise RequestError("The robot already has an active action", "resource_busy", 409)
            target = None
            if tool_id in CART_TOOLS:
                xy = self.state["position_xyz_m"][:2]
            if tool_id == GOTO:
                target = [params["x_m"], params["y_m"]]
                distance = math.hypot(target[0] - xy[0], target[1] - xy[1])
                if not 0.05 <= distance <= 0.5:
                    raise RequestError("Target must be 0.05–0.5 m from the measured cart position")
            elif tool_id in CART_TOOLS:
                yaw = self.state["yaw_rad"]
                target = [
                    xy[0] + params["distance_m"] * math.cos(yaw),
                    xy[1] + params["distance_m"] * math.sin(yaw),
                ]
            elif tool_id == PICK:
                if self.state.get("has_tray") or self.state.get("tray_owner") != "rack":
                    raise RequestError(
                        "Pick requires empty hands and a tray on its fixture", "precondition", 409
                    )
            elif tool_id == PLACE and not self.state.get("has_tray"):
                raise RequestError("Place requires an attached tray", "precondition", 409)
            record = {
                "invocation_id": "inv-" + uuid.uuid4().hex,
                "attempt_id": "attempt-" + uuid.uuid4().hex,
                "caller_id": caller,
                "fingerprint": fingerprint,
                "tool_id": tool_id,
                "arguments": params,
                "target_xy_m": target,
                "timeout_ms": timeout,
                "phase": "queued",
                "admitted_at": timestamp(),
                "result": None,
                "admitted_monotonic": time.monotonic(),
            }
            ident = record["invocation_id"]
            self.records[ident] = record
            try:
                self._save()  # Persist the accepted intent before motion can be queued.
            except BaseException:
                del self.records[ident]
                raise
            self.active = ident
            self.cancel_events[ident] = threading.Event()
            return self._admission(record)

    @staticmethod
    def _admission(record: dict[str, Any]) -> dict[str, Any]:
        return {key: record[key] for key in ("invocation_id", "attempt_id")}

    def get(self, ident: str) -> dict[str, Any]:
        with self.lock:
            if ident not in self.records:
                raise RequestError("Unknown invocation", "unknown_invocation", 404)
            return copy.deepcopy(self.records[ident])

    def cancel(self, ident: str) -> dict[str, Any]:
        with self.lock:
            record = self.get(ident)
            if record["phase"] in {"queued", "running", "cancelling"}:
                self.cancel_events[ident].set()
                self.records[ident]["phase"] = "cancelling"
                self._save()
                return {"invocation_id": ident, "cancel_status": "requested", "stopped": False}
            return {
                "invocation_id": ident,
                "cancel_status": "already_terminal",
                "stopped": bool((record.get("result") or {}).get("outputs", {}).get("stopped")),
            }

    def execute_next(self, backend: Backend, *, recorder=None) -> bool:
        """Run one action on the simulator owner thread. No HTTP thread calls this."""
        with self.lock:
            if self.active is None:
                return False
            ident = self.active
            record = self.records[ident]
            event = self.cancel_events[ident]
            deadline = record["admitted_monotonic"] + record["timeout_ms"] / 1000
            record["started_at"] = timestamp()
            record["phase"] = "running"
            self._save()

        def checkpoint(state: dict[str, Any]) -> None:
            with self.lock:
                self.state = copy.deepcopy(state)
            if event.is_set() or self.shutdown.is_set():
                raise MotionInterruptedError("cancelled")
            if time.monotonic() >= deadline:
                raise MotionInterruptedError("deadline_exceeded")
            if recorder is not None:
                recorder.sample(state)

        phase, status, error = "completed", "succeeded", None
        outputs: dict[str, Any] = {}
        try:
            if recorder is not None:
                recorder.begin(record)
            checkpoint(backend.measure())
            if record["tool_id"] in CART_TOOLS:
                navigator = cast(NavigationBackend, backend)
                outputs["navigation"] = navigator.move(record["target_xy_m"], checkpoint)
                if outputs["navigation"].get("success") is not True:
                    raise RuntimeError("Backend did not confirm measured arrival")
            else:
                provider = cast(ManipulationBackend, backend)
                key = "manipulation" if record["tool_id"] in QUANTA_TOOLS else "execution"
                outputs[key] = provider.perform(record["tool_id"], record["arguments"], checkpoint)
                if outputs[key].get("passed") is not True:
                    raise RuntimeError("Backend did not confirm measured execution")
            # A cancel arriving on the final motion tick is still reconciled below.
            measured = backend.measure()
            checkpoint(measured)
            if recorder is not None:
                recorder.sample(measured, force=True)
        except MotionInterruptedError as exc:
            error = str(exc)
            phase = "cancelled" if error == "cancelled" else "failed"
            status = "cancelled" if error == "cancelled" else "failed"
        except Exception as exc:
            phase, status = "failed", "failed"
            error = f"{type(exc).__name__}: {exc}"
        try:
            outputs["stop"] = backend.stop()
            outputs["stopped"] = outputs["stop"].get("stopped") is True
            if not outputs["stopped"]:
                raise RuntimeError("Measured stop was not confirmed")
            final = backend.measure()
            outputs["final_state"] = final
            if recorder is not None:
                recorder.finish(final)
            if status == "succeeded" and record["tool_id"] in CART_TOOLS:
                xy = final["position_xyz_m"][:2]
                error_m = math.hypot(
                    xy[0] - record["target_xy_m"][0], xy[1] - record["target_xy_m"][1]
                )
                outputs["final_position_error_m"] = error_m
                if error_m > 0.02:
                    phase, status = "failed", "failed"
                    error = "Cart drifted beyond the original 20 mm final position gate"
        except Exception as exc:
            phase, status = "unknown", "unknown"
            error = f"{error or ''}; stop reconciliation failed: {type(exc).__name__}: {exc}"
            outputs["stopped"] = False
            final = None
            try:
                outputs["last_observed_state"] = backend.measure()
            except Exception:
                pass
        outcome = {"status": status, "outputs": outputs, "error": error}
        execution = outputs.get("execution", {})
        if status == "succeeded" and self.recording_root is not None and execution.get("recording_name"):
            execution["recording_artifact_status"] = "ready"
            try:
                publish_recording(self.recording_root, self.output, {**record, "result": outcome})
            except (KeyError, OSError, TypeError, ValueError) as exc:
                # Publication can be retried from the journal without repeating physical motion.
                execution["recording_artifact_status"] = "unavailable"
                print(f"Recording publication failed: {type(exc).__name__}: {exc}", flush=True)
        with self.lock:
            record.update(
                phase=phase,
                finished_at=timestamp(),
                result=outcome,
            )
            if final is not None:
                self.state = final
                if final.get("recovery_required"):
                    self.ready = False
                    self.fault = (
                        "Manipulation interrupted; inspect payload custody before a fresh run"
                    )
            elif outputs.get("last_observed_state") is not None:
                self.state = outputs["last_observed_state"]
            if phase == "unknown":
                self.fault = error
                self.ready = False
            self._save()  # A write failure propagates and stops the process; never re-admit.
            self.active = None
            del self.cancel_events[ident]
        return True
