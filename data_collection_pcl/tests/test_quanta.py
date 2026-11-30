"""Custody and interruption tests; the fake plant exists only in this test."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from data_collection_pcl.contracts import (
    FORWARD,
    PICK,
    PLACE,
    QUANTA_SCENE_DRAWER,
    QUANTA_SCENE_STACK,
    RequestError,
    arguments,
    tool_spec,
)
from data_collection_pcl.runtime import ActionRuntime


class Manipulator:
    def __init__(self):
        self.state = {
            "position_xyz_m": [0.0, 0.0, 0.0],
            "has_tray": False,
            "tray_owner": "rack",
            "recovery_required": False,
        }
        self.on_attach = None
        self.calls = []

    def measure(self):
        return json.loads(json.dumps(self.state))

    def perform(self, tool, params, checkpoint):
        self.calls.append(tool)
        try:
            if tool == PICK:
                self.state.update(has_tray=True, tray_owner="quanta_x1")
                if self.on_attach:
                    self.on_attach()
            else:
                self.state.update(has_tray=False, tray_owner="rack")
            checkpoint(self.measure())
            return {"passed": True, "contact_grasp_validated": False}
        except BaseException:
            self.state["recovery_required"] = True
            raise

    def stop(self):
        return {"stopped": True, "custody_preserved": True}


class QuantaTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.runtime = ActionRuntime(Path(self.temp.name), "isaac-quanta-only")
        self.robot = Manipulator()
        self.runtime.set_ready(self.robot.measure())

    def admit(self, tool, caller):
        return self.runtime.admit(
            tool, {"caller_id": caller, "arguments": {"lift_m": 0.08} if tool == PICK else {}}
        )["invocation_id"]

    def test_pick_place_tracks_custody_and_rejects_impossible_transitions(self):
        with self.assertRaises(RequestError) as rejected:
            self.admit(PLACE, "empty-place")
        self.assertEqual(rejected.exception.status, 409)
        ident = self.admit(PICK, "pick")
        self.runtime.execute_next(self.robot)
        result = self.runtime.get(ident)["result"]
        self.assertEqual(result["status"], "succeeded")
        self.assertTrue(result["outputs"]["final_state"]["has_tray"])
        with self.assertRaises(RequestError):
            self.admit(PICK, "double-pick")
        self.assertEqual(self.admit(PICK, "pick"), ident)
        self.assertEqual(self.robot.calls, [PICK])
        ident = self.admit(PLACE, "place")
        self.runtime.execute_next(self.robot)
        state = self.runtime.get(ident)["result"]["outputs"]["final_state"]
        self.assertFalse(state["has_tray"])
        self.assertEqual(state["tray_owner"], "rack")

    def test_cancel_after_attachment_preserves_custody_and_requires_inspection(self):
        ident = self.admit(PICK, "cancel-with-load")
        self.robot.on_attach = lambda: self.runtime.cancel(ident)
        self.runtime.execute_next(self.robot)
        result = self.runtime.get(ident)["result"]
        self.assertEqual(result["status"], "cancelled")
        self.assertTrue(result["outputs"]["stopped"])
        self.assertTrue(result["outputs"]["final_state"]["has_tray"])
        self.assertEqual(result["outputs"]["final_state"]["tray_owner"], "quanta_x1")
        self.assertFalse(self.runtime.snapshot()["ready"])
        with self.assertRaises(RequestError) as rejected:
            self.admit(PLACE, "automatic-recovery")
        self.assertEqual(rejected.exception.status, 503)

    def test_queued_cancel_never_changes_payload_custody(self):
        ident = self.admit(PICK, "cancel-before-pick")
        self.runtime.cancel(ident)
        self.runtime.execute_next(self.robot)
        self.assertEqual(self.robot.calls, [])
        self.assertFalse(self.runtime.snapshot()["state"]["has_tray"])
        self.assertTrue(self.runtime.snapshot()["ready"])

    def test_profile_does_not_expose_cart_actions(self):
        with self.assertRaises(RequestError) as rejected:
            self.runtime.admit(
                FORWARD, {"caller_id": "wrong-profile", "arguments": {"distance_m": 0.1}}
            )
        self.assertEqual(rejected.exception.status, 404)

    def test_deadline_after_attachment_stops_without_releasing_or_retrying(self):
        ident = self.admit(PICK, "deadline-with-load")
        admitted = self.runtime.get(ident)["admitted_monotonic"]

        def clock():
            return admitted + (1000 if self.robot.state["has_tray"] else 0)

        with patch("data_collection_pcl.runtime.time.monotonic", side_effect=clock):
            self.runtime.execute_next(self.robot)
        result = self.runtime.get(ident)["result"]
        self.assertEqual(result["status"], "failed")
        self.assertEqual(result["error"], "deadline_exceeded")
        self.assertTrue(result["outputs"]["stopped"])
        self.assertTrue(result["outputs"]["final_state"]["has_tray"])
        self.assertFalse(self.runtime.snapshot()["ready"])
        self.assertEqual(self.robot.calls, [PICK])

    def test_lift_bounds_and_place_arguments_are_strict(self):
        for value in [True, float("nan"), 0.0, 0.2, "0.08"]:
            with self.subTest(value=value), self.assertRaises(RequestError):
                arguments(PICK, {"lift_m": value})
        with self.assertRaises(RequestError):
            arguments(PLACE, {"pose": []})

    def test_drawer_route_is_optional_and_scoped_to_the_drawer(self):
        scene = {"scene_id": "9" * 32, "object_id": "part", "target_id": "drawer"}
        path = [[-1.75, -2.65], [-1.75, 0], [-.15, 0], [-.15, 2.4]]
        self.assertEqual(arguments(QUANTA_SCENE_DRAWER, scene), scene)
        self.assertEqual(arguments(QUANTA_SCENE_DRAWER, {**scene, "route_xy_m": path})["route_xy_m"], path)
        schema = tool_spec(QUANTA_SCENE_DRAWER)["input_schema"]
        self.assertIn("route_xy_m", schema["properties"])
        self.assertNotIn("route_xy_m", schema["required"])
        with self.assertRaises(RequestError):
            arguments(QUANTA_SCENE_STACK, {**scene, "route_xy_m": path})
        for invalid in ([], [[True, 1], [0, 0]], [[-1.75], [1, 2]], [[0, float("inf")], [1, 2]]):
            with self.subTest(route=invalid), self.assertRaises(RequestError):
                arguments(QUANTA_SCENE_DRAWER, {**scene, "route_xy_m": invalid})


if __name__ == "__main__":
    unittest.main()
