"""Retry lifecycle coverage without loading Isaac Sim."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from data_collection_pcl.config import digest
from data_collection_pcl.runtime import MotionInterruptedError
from data_collection_pcl.team_plan import SIM_TOOL, TOOL, arguments, bind_scene_plan, catalog
from data_collection_pcl.team_runtime import ATTEMPTS, TeamRuntime


class TeamRetryTests(unittest.TestCase):
    def setUp(self):
        self.work = Path(self.enterContext(tempfile.TemporaryDirectory()))
        scene = self.work / "scene.usda"
        scene.write_text("#usda 1.0\n")
        self.runtime = TeamRuntime(self.work / "config.json", self.work)
        self.enterContext(patch.object(self.runtime, "prepare", return_value={
            "scene_id": "a" * 32, "source": str(scene), "scene_sha256": digest(scene),
        }))
        self.host = self.enterContext(patch("data_collection_pcl.team_runtime.host_blockers", return_value=[]))

    def report(self):
        path, = (self.work / "team_runs").glob("*/team_result.json")
        return json.loads(path.read_text())

    def test_stops_retrying_when_an_attempt_passes(self):
        with patch.object(self.runtime, "run_attempt", side_effect=[
            {"passed": False, "error": "grasp missed"}, {"passed": True, "measured_stop": True},
        ]) as attempt:
            result = self.runtime.perform(TOOL, {}, lambda state: None)
        self.assertEqual([call.args[1] for call in attempt.call_args_list], [1, 2])
        self.assertTrue(result["passed"])
        self.assertEqual(result["attempts"][0]["error"], "grasp missed")
        self.assertEqual(result, self.report())

    def test_stops_after_three_failed_attempts(self):
        with patch.object(self.runtime, "run_attempt", return_value={"passed": False}) as attempt:
            result = self.runtime.perform(TOOL, {}, lambda state: None)
        self.assertFalse(result["passed"])
        self.assertEqual(attempt.call_count, ATTEMPTS)
        self.assertEqual(len(self.report()["attempts"]), ATTEMPTS)

    def test_upright_support_loss_retries_with_level_contact_plane(self):
        with patch.object(self.runtime, "run_attempt", side_effect=[
            {"passed": False, "error": "RuntimeError: Quanta lost upright ground support: up=0.748"},
            {"passed": True, "measured_stop": True},
        ]) as attempt:
            result = self.runtime.perform(TOOL, {}, lambda state: None)
        self.assertTrue(result["passed"])
        self.assertEqual([call.kwargs["floor_contact"] for call in attempt.call_args_list], ["authored", "level_plane"])

    def test_cancellation_never_retries(self):
        with patch.object(self.runtime, "run_attempt", side_effect=MotionInterruptedError("cancelled")) as attempt:
            with self.assertRaisesRegex(MotionInterruptedError, "cancelled"):
                self.runtime.perform(TOOL, {}, lambda state: None)
        attempt.assert_called_once()
        self.assertIn("cancelled", self.report()["attempts"][0]["error"])

    def test_unavailable_host_cannot_start_a_worker(self):
        self.host.return_value = [{"reason": "existing_native_workflow"}]
        with patch.object(self.runtime, "run_attempt") as attempt:
            with self.assertRaisesRegex(RuntimeError, "existing_native_workflow"):
                self.runtime.perform(TOOL, {}, lambda state: None)
        attempt.assert_not_called()
        self.assertEqual(self.report()["attempts"], [])


class TeamContactTests(unittest.TestCase):
    def test_all_three_robots_use_the_shared_plan_schema(self):
        for model, tasks in catalog()["robots"].items():
            with self.subTest(robot=model):
                actions = {task["action"]: task["parameters"] for task in tasks}
                self.assertEqual(actions["push_rope"], ["object_id", "target_id"])
                self.assertEqual(actions["fasten_screw"], ["fixture_id"])
                layout = {"entities": [], "robots": [{"id": "arm", "model": model, "spawn_xy_m": [0, 0]}]}
                payload = {"scene_id": "a" * 32, "steps": [
                    {"id": "push", "robot_id": "arm", "action": "push_rope", "object_id": "cord", "target_id": "pad"},
                    {"id": "turn", "robot_id": "arm", "action": "fasten_screw", "fixture_id": "fastener",
                     "depends_on": ["push"]},
                ]}
                plan, _ = bind_scene_plan(arguments(payload, SIM_TOOL), layout)
                self.assertEqual([step["action"] for step in plan["steps"]],
                                 [model + ".push_rope", model + ".fasten_screw"])
                self.assertEqual(plan["steps"][1]["depends_on"], ["push"])
