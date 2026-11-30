from __future__ import annotations

import json
import tarfile
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from data_collection_pcl.cli import package
from data_collection_pcl.contracts import FORWARD, GOTO, QUANTA_SCENE_BACKEND, QUANTA_SCENE_PICK, RequestError
from data_collection_pcl.http_api import create_server
from data_collection_pcl.isaac_scene.adapter.artifact_store import read_artifact
from data_collection_pcl.runtime import ActionRuntime


class Plant:
    """Test-only plant. Production always uses IsaacCartBackend."""

    def __init__(self):
        self.state = {"position_xyz_m": [0.0, 0.0, 0.08], "yaw_rad": 0.0}
        self.moves = 0
        self.stops = 0
        self.stop_confirmed = True
        self.fail_motion = False
        self.on_step = None

    def measure(self):
        return json.loads(json.dumps(self.state))

    def move(self, target, checkpoint):
        self.moves += 1
        if self.fail_motion:
            raise RuntimeError("controller guard failed")
        if self.on_step:
            self.on_step()
        checkpoint(self.measure())
        self.state["position_xyz_m"][:2] = target
        checkpoint(self.measure())
        return {"success": True}

    def stop(self):
        self.stops += 1
        return {"stopped": self.stop_confirmed}


class RuntimeTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.output = Path(self.temp.name)
        self.runtime = ActionRuntime(self.output)
        self.plant = Plant()
        self.runtime.set_ready(self.plant.measure())

    def admit(self, caller="test", **extra):
        return self.runtime.admit(
            FORWARD,
            {
                "arguments": {"distance_m": 0.25},
                "caller_id": caller,
                **extra,
            },
        )["invocation_id"]

    def test_retries_share_durable_identity_and_do_not_reexecute(self):
        ident = self.admit()
        self.assertEqual(self.admit(), ident)
        self.runtime.execute_next(self.plant)
        self.assertEqual(self.admit(), ident)
        self.assertFalse(self.runtime.execute_next(self.plant))
        self.assertEqual(self.plant.moves, 1)
        saved = json.loads((self.output / "invocations.json").read_text())[ident]
        self.assertEqual(saved["result"]["status"], "succeeded")
        self.assertLess(saved["result"]["outputs"]["final_position_error_m"], 1e-6)

    def test_concurrent_action_and_changed_retry_are_rejected(self):
        self.admit()
        with self.assertRaises(RequestError) as busy:
            self.admit("other")
        self.assertEqual(busy.exception.status, 409)
        with self.assertRaises(RequestError):
            self.runtime.admit(GOTO, {"arguments": {"x_m": 0.2, "y_m": 0}, "caller_id": "test"})

    def test_recording_publication_preserves_terminal_motion_outcome(self):
        scene_id = "c" * 32
        recording_id = "native-quanta-abc"
        for expected in ("ready", "unavailable"):
            with self.subTest(recording_status=expected):
                run = self.output / expected
                capture = run / "native_scene"
                capture.mkdir(parents=True)
                store = run / "recordings"
                if expected == "ready":
                    for name in ("scene.usdc", "scene.json", "scene-walk-pick.jsonl"):
                        (capture / name).write_text("test payload", encoding="utf-8")
                runtime = ActionRuntime(run, QUANTA_SCENE_BACKEND, recording_root=store)
                self.plant.perform = Mock(return_value={
                    "passed": True, "scene_id": scene_id, "scene_sha256": "d" * 64,
                    "recording_id": recording_id, "recording_name": "scene-walk-pick",
                })
                runtime.set_ready(self.plant.measure())
                receipt = runtime.admit(QUANTA_SCENE_PICK, {
                    "arguments": {"scene_id": scene_id, "object_id": "tray"},
                    "caller_id": "gateway-invocation/attempt",
                })
                runtime.execute_next(self.plant)
                row = json.loads(runtime.path.read_text())[receipt["invocation_id"]]
                self.assertEqual(row["result"]["status"], "succeeded")
                outputs = row["result"]["outputs"]
                self.assertTrue(outputs["stopped"])
                self.assertEqual(outputs["execution"]["recording_artifact_status"], expected)
                self.assertEqual((store / recording_id).is_dir(), expected == "ready")
                if expected == "ready":
                    _, artifact = read_artifact(store, recording_id, "recording")
                    self.assertEqual(artifact["data"]["record"]["result"], row["result"])

    def test_cancel_admission_does_not_claim_physical_stop(self):
        ident = self.admit()
        response = self.runtime.cancel(ident)
        self.assertFalse(response["stopped"])
        self.assertIsNone(self.runtime.get(ident)["result"])
        self.runtime.execute_next(self.plant)
        self.assertEqual(self.plant.moves, 0)
        self.assertEqual(self.plant.stops, 1)
        self.assertEqual(self.runtime.get(ident)["result"]["status"], "cancelled")

    def test_cancel_running_reconciles_stop(self):
        ident = self.admit()
        self.plant.on_step = lambda: self.runtime.cancel(ident)
        self.runtime.execute_next(self.plant)
        result = self.runtime.get(ident)["result"]
        self.assertEqual(result["status"], "cancelled")
        self.assertTrue(result["outputs"]["stopped"])

    def test_deadline_stops_without_dispatching_expired_motion(self):
        ident = self.admit(timeout_ms=100)
        now = self.runtime.get(ident)["admitted_monotonic"]
        with patch("data_collection_pcl.runtime.time.monotonic", return_value=now + 1):
            self.runtime.execute_next(self.plant)
        result = self.runtime.get(ident)["result"]
        self.assertEqual(result["error"], "deadline_exceeded")
        self.assertTrue(result["outputs"]["stopped"])
        self.assertEqual(self.plant.moves, 0)

    def test_stop_failure_is_unknown_and_blocks_further_motion(self):
        ident = self.admit()
        self.plant.stop_confirmed = False
        self.runtime.execute_next(self.plant)
        self.assertEqual(self.runtime.get(ident)["phase"], "unknown")
        self.assertFalse(self.runtime.snapshot()["ready"])
        with self.assertRaises(RequestError):
            self.admit("next")

    def test_controller_failure_remains_failed_after_successful_stop(self):
        ident = self.admit()
        self.plant.fail_motion = True
        self.runtime.execute_next(self.plant)
        result = self.runtime.get(ident)["result"]
        self.assertEqual(result["status"], "failed")
        self.assertTrue(result["outputs"]["stopped"])

    def test_restart_preserves_unknown_intent_instead_of_replaying(self):
        ident = self.admit()
        restarted = ActionRuntime(self.output)
        restarted.set_ready(self.plant.measure())
        self.assertEqual(restarted.get(ident)["phase"], "unknown")
        self.assertFalse(restarted.snapshot()["ready"])
        self.assertFalse(restarted.execute_next(self.plant))

    def test_invalid_numbers_fields_and_far_targets_are_rejected(self):
        for value in [True, float("nan"), float("inf"), "0.25", -0.1, 1.0]:
            with self.subTest(value=value), self.assertRaises(RequestError):
                self.runtime.admit(FORWARD, {"arguments": {"distance_m": value}, "caller_id": "x"})
        with self.assertRaises(RequestError):
            self.runtime.admit(GOTO, {"arguments": {"x_m": 1.0, "y_m": 0.0}, "caller_id": "far"})

    def test_package_contains_code_without_local_links_or_outputs(self):
        archive = self.output / "a42.tar.gz"
        package(archive)
        with tarfile.open(archive) as bundle:
            names = bundle.getnames()
            self.assertIn("data_collection_pcl/isaac_backend.py", names)
            self.assertTrue(
                all(not member.issym() and not member.islnk() for member in bundle.getmembers())
            )
            self.assertTrue(all("local" not in Path(name).parts for name in names))


class CoreClientTests(unittest.IsolatedAsyncioTestCase):
    async def test_real_core_client_discovery_action_pending_cancel_and_result(self):
        from PhyAgentOS.forge.tool_client import ForgeToolAPIError, ForgeToolClient

        with tempfile.TemporaryDirectory() as tmp:
            runtime = ActionRuntime(Path(tmp))
            plant = Plant()
            runtime.set_ready(plant.measure())
            server = create_server(runtime, "127.0.0.1", 0)
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                async with ForgeToolClient(f"http://127.0.0.1:{server.server_port}") as client:
                    tools = await client.list_tools()
                    self.assertEqual(len(tools["data"]["tools"]), 3)
                    info = await client.invoke_query_tool("a42.get_state", {})
                    self.assertTrue(info["data"]["response"]["ready"])
                    action = await client.invoke_action(
                        FORWARD,
                        {"distance_m": 0.25},
                        caller_id="client-test",
                    )
                    ident = action["data"]["invocation_id"]
                    pending = await client.invocation_result(ident)
                    self.assertIsNone(pending["data"]["result"])
                    with self.assertRaises(ForgeToolAPIError):
                        await client.invoke_action(FORWARD, {"distance_m": 0.25}, caller_id="busy")
                    cancellation = await client.cancel_invocation(ident)
                    self.assertFalse(cancellation["data"]["stopped"])
                    runtime.execute_next(plant)
                    result = await client.invocation_result(ident)
                    self.assertEqual(result["data"]["result"]["status"], "cancelled")
                    action = await client.invoke_action(
                        FORWARD,
                        {"distance_m": 0.25},
                        caller_id="client-success",
                    )
                    runtime.execute_next(plant)
                    result = await client.invocation_result(action["data"]["invocation_id"])
                    self.assertEqual(result["data"]["result"]["status"], "succeeded")
            finally:
                server.shutdown()
                server.server_close()
                thread.join(timeout=2)


if __name__ == "__main__":
    unittest.main()
