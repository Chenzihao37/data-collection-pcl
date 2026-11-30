"""Benign contract/lifecycle tests. Run in the pinned provider environment."""
import asyncio
import copy
import hashlib
import json
import os
import sqlite3
import sys
import tarfile
import tempfile
import time
import unittest
import uuid
from argparse import Namespace
from pathlib import Path
from unittest.mock import AsyncMock, patch

import build_release
from build_release import portable_member
from artifact_store import publish_artifact
from catalog import Catalog
from contracts import ENDPOINT, IMPLEMENTATION, output_schema, tool_specs, validate
from demo_video import prepare_video
from forge_msgs import ToolMessage
from forge_tool import (
    ToolContext,
    ToolEndpointError,
    ToolExecutionKey,
    ToolRequest,
    make_invoke_request_envelope,
)
from forge_tool.dora import tool_envelope_to_message, tool_message_to_envelope
from jsonschema import Draft202012Validator, ValidationError
from lifecycle import JOB_MARKER, JobProcesses, identity
from node import SceneBinding, make_handler, write_profile
from room_plan import wall_colliders
from room_variants import plan, signature
from scene_scale import normalize_layout
from service import Operation, SceneService, worker_environment

LAYOUT = {"floor_size_m": [5, 5], "camera": {"position_m": [3, -4, 3], "look_at_m": [0, 0, 1], "focal_length_mm": 28},
          "entities": [{"id": "bench", "asset_id": "bench", "position_m": [0, 0, 0], "yaw_deg": 0, "support_id": "floor"}]}


class Events:
    async def emit(self, event):
        pass


def context(op, identity="invocation"):
    return ToolContext(execution_key=ToolExecutionKey(identity, "attempt"), tool_id="isaac." + op.replace("_", ".", 1),
                       implementation_id=IMPLEMENTATION, endpoint_id=ENDPOINT, operation=op)


class ContractTests(unittest.TestCase):
    def test_uniform_room_scale_is_consumed_once_and_preserves_supports(self):
        original = {**copy.deepcopy(LAYOUT), "scene_scale": {"factor": .8},
                    "walls": {"height_m": 3., "sides": ["back"]},
                    "rooms": [{"id": "west", "bounds_m": [-2.5, -2.5, 0., 2.5]},
                              {"id": "east", "bounds_m": [0., -2.5, 2.5, 2.5]}],
                    "doorways": [{"rooms": ["west", "east"], "center_m": [0., 1.], "width_m": 1., "height_m": 2.4}]}
        original["entities"][0].update(position_m=[1., -2., 0.], asset_scale=1.25)
        validate("scene_build", {"layout": original})
        scaled, factor = normalize_layout(original)
        validate("scene_build", {"layout": scaled})
        self.assertEqual(factor, .8)
        self.assertIn("scene_scale", original)
        self.assertEqual(scaled["floor_size_m"], [4., 4.])
        self.assertAlmostEqual(scaled["floor_thickness_m"], .08)
        self.assertAlmostEqual(scaled["walls"]["thickness_m"], .096)
        self.assertEqual(scaled["entities"][0]["asset_scale"], 1.)
        self.assertEqual(scaled["entities"][0]["support_id"], "floor")
        self.assertEqual(scaled["entities"][0]["position_m"], [.8, -1.6, 0.])
        self.assertTrue(wall_colliders(scaled))
        self.assertEqual(normalize_layout(scaled), (scaled, None))

    def test_fit_scale_needs_a_common_height_range_and_a_robot_free_layout(self):
        rows = [{"height_m": 1.035, "target_min_m": .73, "target_max_m": .78}]
        original = {**LAYOUT, "scene_scale": {"height_targets": rows}}
        _, factor = normalize_layout(original)
        self.assertAlmostEqual(factor, .78 / 1.035)
        rows.append({"height_m": .725, "target_min_m": 1.25, "target_max_m": 1.45})
        with self.assertRaisesRegex(ValueError, "No uniform scale"):
            normalize_layout(original)
        with self.assertRaisesRegex(ValueError, "before adding robots"):
            normalize_layout({**original, "robots": [{"id": "arm", "model": "franka", "spawn_xy_m": [0., 0.]}]})

    def test_drawer_video_requires_successful_native_recording_and_matching_trace(self):
        from tempfile import TemporaryDirectory

        from data_collection_pcl.recording_artifact import publish_recording

        scene_id = "a" * 32
        scene_sha = "c" * 64
        recording_id = "native-quanta-" + "b" * 12
        arguments = {"scene_id": scene_id, "recording_id": recording_id, "camera_profile": "operation_detail"}
        validate("demo_export_video", arguments)
        with TemporaryDirectory() as directory:
            root = Path(directory)
            native = root / recording_id / "native_runs/native"
            capture = native / "native_scene"
            capture.mkdir(parents=True)
            (capture / "scene.usdc").touch()
            (capture / "scene.json").write_text("{}")
            trace = capture / "scene-cross-table-drawer.jsonl"
            trace.write_bytes(b"measured pose bytes")
            execution = {"recording_name": "scene-cross-table-drawer", "recording_id": recording_id,
                         "scene_id": scene_id, "scene_sha256": scene_sha,
                         "closure_m": .004, "support_after_close_frames": 50,
                         "passed": True, "contact_grasp_validated": True, "object_attachment_created": False,
                         "runtime_object_pose_writes": 0, "recording_sha256": hashlib.sha256(trace.read_bytes()).hexdigest()}
            record = {"tool_id": "a42.quanta.load_drawer_between_stations", "caller_id": "source/attempt",
                      "arguments": {"scene_id": scene_id}, "result": {"status": "succeeded",
                          "outputs": {"stopped": True, "execution": execution}}}
            config = {name: str(root) for name in ("renderer_python", "renderer_runtime", "ffmpeg")}
            store = root / "published"
            artifact = publish_recording(store, native, record)
            execution["support_after_close_frames"] = 0
            rejected = root / "insufficient-support"
            publish_recording(rejected, native, record)
            native.rename(root / "offline-source")
            spec = prepare_video(arguments, config, store, {"style": {"floor_preset": "factory_blue"}},
                                 scene_sha=scene_sha)
            self.assertEqual(spec["camera_profile"], "operation_detail")
            self.assertEqual(spec["record"]["admission"]["data"]["invocation_id"], "source")
            with self.assertRaisesRegex(ValueError, "scene revision"):
                prepare_video(arguments, config, store, {}, scene_sha="d" * 64)
            (artifact / "native_scene" / trace.name).write_bytes(b"other pose bytes")
            with self.assertRaisesRegex(ValueError, "differs from manifest"):
                prepare_video(arguments, config, store, {}, scene_sha=scene_sha)
            with self.assertRaisesRegex(ValueError, "final support"):
                prepare_video(arguments, config, rejected, {}, scene_sha=scene_sha)

    def test_quanta_drawer_route_is_a_read_only_optional_waypoint_query(self):
        self.assertNotIn("a42.quanta.inspect_drawer_route", {x["tool_id"] for x in tool_specs()})
        spec = next(x for x in tool_specs(include_quanta_route=True) if x["tool_id"] == "a42.quanta.inspect_drawer_route")
        self.assertEqual(spec["semantics"], "query")
        operation = spec["operation"]
        scene = {"scene_id": "a" * 32, "object_id": "part", "target_id": "drawer"}
        validate(operation, scene)
        validate(operation, {**scene, "route_xy_m": [[-1.3, -1.5], [-1.3, 1.5]]})
        with self.assertRaises(ValidationError):
            validate(operation, {**scene, "route_xy_m": [[-1.3, -1.5, .2], [-1.3, 1.5]]})

    def test_room_plan_shares_walls_and_preserves_a_real_opening(self):
        layout = {**LAYOUT, "entities": [], "floor_size_m": [8, 6],
                  "walls": {"height_m": 3.2, "sides": ["back"]},
                  "style": {"wall_preset": "factory_steel"},
                  "rooms": [{"id": "assembly", "bounds_m": [-4, -3, 0, 3]},
                            {"id": "storage", "bounds_m": [0, -3, 4, 3]}],
                  "doorways": [{"rooms": ["assembly", "storage"], "center_m": [0, .5],
                                "width_m": 2., "height_m": 2.2}]}
        validate("scene_build", {"layout": layout})
        walls = wall_colliders(layout)
        interior = [row for row in walls if row["translate"][0] == 0 and row["size"][0] == .12]
        self.assertEqual(len(interior), 3)
        self.assertAlmostEqual(min(row["translate"][2] - row["size"][2] / 2
                                   for row in interior if row["translate"][1] == .5), 2.2)
        layout["rooms"][1]["bounds_m"][0] = -.5
        with self.assertRaisesRegex(ValueError, "overlap"):
            wall_colliders(layout)

    def test_release_provenance_requires_clean_tagged_source(self):
        commit = "a" * 40
        with patch.object(build_release, "VERSION", "0.4.1"), patch.object(
                build_release, "git", side_effect=[commit, "", commit]):
            self.assertEqual(build_release.provenance("https://github.com/example/scene", "v0.4.1")["commit"], commit)
        with patch.object(build_release, "VERSION", "0.4.1"), patch.object(
                build_release, "git", side_effect=[commit, " M worker.py"]):
            with self.assertRaisesRegex(ValueError, "Commit"):
                build_release.provenance("https://github.com/example/scene", "v0.4.1")

    def test_development_version_is_not_a_release(self):
        with patch.object(build_release, "VERSION", "0.4.1-dev"):
            with self.assertRaisesRegex(ValueError, "development"):
                build_release.provenance("https://github.com/example/scene", "v0.4.1-dev")

    def test_catalog_filters_and_solve_contract(self):
        validate("asset_search", {"query": "computer", "source": "synthesis", "canonical_class": "electronics", "max_size_m": [1, 1, 1]})
        validate("scene_solve", {"scene_id": "a" * 32, "entity_ids": ["bench"]})
        with self.assertRaises(ValueError):
            validate("scene_build", {"layout": {**LAYOUT, "camera": {**LAYOUT["camera"], "focal_length_mm": float("nan")}}})

    def test_archive_headers_omit_builder_identity(self):
        info = tarfile.TarInfo("provider/library.so")
        info.uid, info.gid, info.uname, info.gname = 1000, 1000, "builder", "staff"
        info.mtime, info.mode, info.pax_headers = 123, 0o775, {"mtime": "123"}
        cleaned = portable_member(info)
        self.assertEqual((cleaned.uid, cleaned.gid, cleaned.mtime), (0, 0, 0))
        self.assertEqual((cleaned.uname, cleaned.gname, cleaned.pax_headers), ("", "", {}))
        self.assertEqual(cleaned.mode, 0o755)

    def test_external_worker_environment(self):
        original = {"PATH": "/usr/bin", "LD_LIBRARY_PATH": "/bundle/libraries",
                    "LD_LIBRARY_PATH_ORIG": "/runtime/libraries", "PAOS_RUNTIME_INSTANCE_ID": "fixture-run"}
        frozen = worker_environment(original, frozen=True)
        self.assertEqual(frozen["LD_LIBRARY_PATH"], "/runtime/libraries")
        self.assertEqual(frozen["PAOS_RUNTIME_INSTANCE_ID"], "fixture-run")
        self.assertNotIn("LD_LIBRARY_PATH_ORIG", frozen)
        self.assertEqual(worker_environment(original, frozen=False)["LD_LIBRARY_PATH"], "/bundle/libraries")
        self.assertNotIn("LD_LIBRARY_PATH", worker_environment({"LD_LIBRARY_PATH": "/bundle"}, frozen=True))

    def test_all_specs_have_strict_schemas(self):
        specs = tool_specs()
        self.assertEqual(len(specs), 10)
        workcell = next(spec for spec in specs if spec["tool_id"] == "a42.franka.sample_workcell")
        self.assertEqual(workcell["semantics"], "query")
        for spec in specs:
            self.assertFalse(spec["input_schema"]["additionalProperties"])
            self.assertFalse(spec["output_schema"]["additionalProperties"])

    def test_source_profile_uses_bounded_tool_queues_and_loopback(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            write_profile(Namespace(write_profile=root / "profile", config=root / "deployment.json",
                python=Path(sys.executable), gateway=root / "gateway.py", port=19042))
            dataflow = json.loads((root / "profile/dataflow.yaml").read_text())
            for node in dataflow["nodes"]:
                tool_inputs = [v for k, v in node["inputs"].items() if k != "heartbeat"]
                self.assertEqual(tool_inputs[0]["queue_size"], 128)
            self.assertEqual(json.loads((root / "profile/gateway.yaml").read_text())["host"], "127.0.0.1")
            zenoh = json.loads((root / "profile/zenoh.json").read_text())
            self.assertFalse(zenoh["scouting"]["multicast"]["enabled"])

    def test_metres_camera_and_layout(self):
        validate("scene_build", {"layout": LAYOUT})

    def test_validation_warning_is_not_execution_failure(self):
        Draft202012Validator(output_schema("scene_validate")).validate({
            "scene_id": "a" * 32, "artifacts": [], "delivery_scope": "review_scene",
            "checks": {"dependencies": "warn", "support": "pass", "physics": "not_run", "reachability": "not_run"}})

    def test_mistyped_units_are_rejected(self):
        value = copy.deepcopy(LAYOUT)
        value["entities"][0]["position_m"] = ["one", 0, 0]
        with self.assertRaises(ValidationError):
            validate("scene_build", {"layout": value})

    def test_limits_are_enforced(self):
        with self.assertRaises(ValidationError):
            validate("asset_search", {"query": "bench", "limit": 21})
        with self.assertRaises(ValidationError):
            validate("scene_render", {"scene_id": "a" * 32, "profile": "final"})


class ServiceTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.temp = tempfile.TemporaryDirectory()
        root = Path(self.temp.name)
        fixture = root / "bench.usda"
        fixture.write_text('#usda 1.0\n(defaultPrim="Bench"\nmetersPerUnit=1\nupAxis="Z")\ndef Xform "Bench" {}\n')
        self.config_path = root / "deployment.json"
        self.config_path.write_text(json.dumps({"work_root": str(root / "jobs"), "isaac_python": sys.executable,
            "gpu_lock": str(root / "gpu.lock"), "assets": {"bench": {"path": str(fixture), "label": "Bench", "tags": ["table"]}}}))
        self.service = SceneService(self.config_path)

    async def asyncTearDown(self):
        await self.service.close()
        self.temp.cleanup()

    async def test_search_only_public_fields(self):
        result = self.service.query("asset_search", {"query": "table"})
        self.assertEqual(result["assets"][0]["asset_id"], "bench")
        self.assertNotIn("path", result["assets"][0])

    async def test_video_admission_uses_artifacts_without_the_source_ledger(self):
        from data_collection_pcl.recording_artifact import publish_recording

        root = Path(self.temp.name)
        scene_id = "a" * 32
        recording_id = "native-quanta-" + "b" * 12
        stage, layout = root / "bench.usda", root / "layout.json"
        layout.write_text(json.dumps(LAYOUT))
        publish_artifact(self.service.scene_artifacts, scene_id, "scene",
                         {"state": "solved", "checks": {"dependencies": "pass", "support": "pass"}},
                         {"scene.usda": stage, "layout.json": layout})
        capture = root / "measured" / "native_scene"
        capture.mkdir(parents=True)
        (capture / "scene.usdc").touch()
        (capture / "scene.json").write_text("{}")
        trace = b"measured pose bytes"
        (capture / "scene-cross-table-drawer.jsonl").write_bytes(trace)
        execution = {"recording_name": "scene-cross-table-drawer", "recording_id": recording_id,
                     "scene_id": scene_id, "scene_sha256": hashlib.sha256(stage.read_bytes()).hexdigest(),
                     "closure_m": .004, "support_after_close_frames": 50,
                     "passed": True, "contact_grasp_validated": True, "object_attachment_created": False,
                     "runtime_object_pose_writes": 0, "recording_sha256": hashlib.sha256(trace).hexdigest()}
        record = {"tool_id": "a42.quanta.load_drawer_between_stations", "caller_id": "source/attempt",
                  "arguments": {"scene_id": scene_id}, "result": {"status": "succeeded",
                      "outputs": {"stopped": True, "execution": execution}}}
        publish_recording(self.service.recording_artifacts, capture.parent, record)
        capture.rename(root / "offline-capture")
        self.service.config["a42_demo"] = {name: str(root) for name in (
            "renderer_python", "renderer_runtime", "ffmpeg")}
        arguments = {"scene_id": scene_id, "recording_id": recording_id}
        ctx = context("demo_export_video")
        with patch.object(self.service, "run", new_callable=AsyncMock):
            accepted = await Operation(self.service, "demo_export_video").start(ToolRequest(arguments), ctx, Events())
            await self.service.tasks[accepted.details["job_id"]]
        data = json.loads((self.service.root / accepted.details["job_id"] / "request.json").read_text())
        self.assertEqual(self.service.db.execute("SELECT COUNT(*) FROM scenes").fetchone()[0], 0)
        self.assertNotIn("source_dir", data)
        self.assertEqual(data["video"]["trace_sha256"], execution["recording_sha256"])

    async def test_restyle_replays_zero_seed_and_reserves_distinct_automatic_draws(self):
        source = {**LAYOUT, "walls": {"height_m": 2.8, "sides": ["back"]},
                  "style": {"wall_preset": "factory_steel", "floor_preset": "factory_blue"}}
        template = "a" * 32
        self.service.db.execute("INSERT INTO scenes VALUES (?,?,?,?)",
                                (template, None, json.dumps(source), "fixture"))
        self.service.db.commit()
        await self.service.slots.acquire()
        await self.service.slots.acquire()
        args = {"scene_id": template, "family": "industrial"}
        op = Operation(self.service, "scene_restyle")
        rows = []
        for i, request in enumerate(({**args, "seed": 0}, args, args)):
            ctx = context("scene_restyle", f"appearance-{i}")
            accepted = await op.start(ToolRequest(request), ctx, Events())
            duplicate = await op.start(ToolRequest(request), ctx, Events())
            job = accepted.details["job_id"]
            self.assertEqual(duplicate.details["job_id"], job)
            data = json.loads((self.service.root / job / "request.json").read_text())
            revised, recipe = plan(source, template, "industrial", data["appearance_variant"]["seed"])
            self.assertEqual(data["appearance_variant"], recipe)
            self.assertEqual(data["restyled_layout"], revised)
            self.assertEqual(revised["entities"], source["entities"])
            self.assertNotEqual(revised["style"]["wall_preset"], source["style"]["wall_preset"])
            rows.append(recipe)
        self.assertEqual(rows[0]["seed"], 0)
        for before, after in zip(rows, rows[1:]):
            self.assertTrue(all(a != b for a, b in zip(signature(before), signature(after))))

    async def test_support_graph_and_asset_identity(self):
        value = copy.deepcopy(LAYOUT)
        value["entities"][0]["support_id"] = "bench"
        with self.assertRaises(ValueError):
            self.service.validate_request("scene_build", {"layout": value})
        value["entities"][0]["asset_id"] = "unregistered_bench"
        with self.assertRaises(ValueError):
            self.service.validate_request("scene_build", {"layout": value})


    async def test_solver_rejects_unknown_support_mode(self):
        self.service.db.execute("INSERT INTO scenes VALUES (?,?,?,?)", ("a" * 32, None, json.dumps(LAYOUT), "fixture"))
        self.service.db.commit()
        with self.assertRaisesRegex(ValueError, "UNSUPPORTED_MOUNT_MODE"):
            self.service.validate_request("scene_solve", {"scene_id": "a" * 32})
        with self.assertRaisesRegex(ValueError, "INVALID_SOLVE_SELECTION"):
            self.service.validate_request("scene_solve", {"scene_id": "a" * 32, "entity_ids": ["absent"]})

    async def test_single_owner(self):
        with self.assertRaises(BlockingIOError):
            SceneService(self.config_path)

    async def test_arrow_query_contract(self):
        handler = make_handler(self.service)
        binding = SceneBinding(handler, self.service)
        envelope = make_invoke_request_envelope(ToolRequest({"query": "bench"}), context("asset_search"),
            request_id="query-one", endpoint_instance_id=handler.endpoint_instance_id)
        replies = await binding.dispatch_input(tool_envelope_to_message(envelope).to_arrow())
        reply = tool_message_to_envelope(ToolMessage.from_arrow(replies[0]))
        self.assertEqual(reply.message_type, "tool.invoke.response")
        self.assertEqual(reply.payload["result"]["status"], "succeeded")

    async def test_queued_cancel_and_idempotent_acceptance(self):
        await self.service.slots.acquire()
        await self.service.slots.acquire()
        op = Operation(self.service, "scene_build")
        ctx = context("scene_build")
        request = ToolRequest({"layout": LAYOUT})
        first = await op.start(request, ctx, Events())
        second = await op.start(request, ctx, Events())
        self.assertEqual(first.details["job_id"], second.details["job_id"])
        self.assertTrue(second.details["reused"])
        self.assertEqual((await op.cancel(ctx.execution_key)).status, "accepted")
        await asyncio.gather(*list(self.service.tasks.values()))
        self.assertEqual((await op.status(ctx.execution_key)).phase, "cancelled")
        self.assertEqual((await op.result(ctx.execution_key)).result.status, "cancelled")
        self.assertFalse((self.service.root / first.details["job_id"] / "process.json").exists())
        self.service.slots.release()
        self.service.slots.release()

    async def test_argument_identity(self):
        key = context("scene_build").execution_key
        fingerprint, _ = self.service.check_identity("scene_build", {"layout": LAYOUT}, key)
        self.service.db.execute("INSERT INTO jobs VALUES ('job',?,?,?,?, 'cancelled',NULL,NULL)",
            (key.invocation_id, key.attempt_id, fingerprint, "scene_build"))
        self.service.db.commit()
        updated = copy.deepcopy(LAYOUT)
        updated["floor_size_m"] = [6, 6]
        with self.assertRaises(ToolEndpointError):
            self.service.check_identity("scene_build", {"layout": updated}, key)

    async def test_restart_keeps_unknown_without_rerun(self):
        self.service.db.execute("INSERT INTO jobs VALUES ('job','previous','attempt','hash','scene_build','running',NULL,NULL)")
        self.service.db.commit()
        await self.service.close()
        self.service = SceneService(self.config_path)
        row = self.service.row(ToolExecutionKey("previous", "attempt"))
        self.assertEqual(row["phase"], "unknown")
        self.assertFalse(self.service.tasks)

    async def test_expired_job_does_not_start_worker(self):
        ctx = ToolContext(execution_key=ToolExecutionKey("expired", "attempt"), tool_id="isaac.scene.build",
            implementation_id=IMPLEMENTATION, endpoint_id=ENDPOINT, operation="scene_build",
            deadline_ms=int(time.time() * 1000) - 100)
        op = Operation(self.service, "scene_build")
        result = await op.start(ToolRequest({"layout": LAYOUT}), ctx, Events())
        await asyncio.gather(*list(self.service.tasks.values()))
        self.assertEqual((await op.status(ctx.execution_key)).error.code, "JOB_DEADLINE_EXCEEDED")
        self.assertFalse((self.service.root / result.details["job_id"] / "process.json").exists())

    async def test_cleanup_failure_blocks_new_work(self):
        ctx = context("scene_build")
        await self.service.slots.acquire()
        await self.service.slots.acquire()
        with patch("service.JobProcesses.terminate", new=AsyncMock(return_value={123: "fixture"})):
            op = Operation(self.service, "scene_build")
            await op.start(ToolRequest({"layout": LAYOUT}), ctx, Events())
            await op.cancel(ctx.execution_key)
            await asyncio.gather(*list(self.service.tasks.values()))
            self.assertEqual((await op.status(ctx.execution_key)).error.code, "PROCESS_CLEANUP_FAILED")
            with self.assertRaises(ToolEndpointError):
                await op.start(ToolRequest({"layout": LAYOUT}), context("scene_build", "next"), Events())
        self.service.slots.release()
        self.service.slots.release()

    async def test_running_cancel_reaps_detached_child_and_releases_gpu(self):
        """Ordinary renderer stand-in: a worker with a detached helper."""
        real_spawn = asyncio.create_subprocess_exec
        fixture = Path(self.temp.name) / "helper.pid"
        program = ("import os, subprocess, sys, time; from pathlib import Path; "
                   "p=subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'], "
                   "start_new_session=True); Path(sys.argv[1]).write_text(str(p.pid)); time.sleep(60)")

        async def spawn(*args, **kwargs):
            return await real_spawn(sys.executable, "-c", program, str(fixture), **kwargs)

        self.service.db.execute("INSERT INTO scenes VALUES (?,?,?,?)", ("a" * 32, None, "{}", "fixture"))
        self.service.db.commit()
        op = Operation(self.service, "scene_render")
        ctx = context("scene_render")
        try:
            with patch("service.asyncio.create_subprocess_exec", side_effect=spawn):
                result = await op.start(ToolRequest({"scene_id": "a" * 32, "profile": "review"}), ctx, Events())
                deadline = time.monotonic() + 5
                while not fixture.exists():
                    self.assertLess(time.monotonic(), deadline)
                    await asyncio.sleep(.05)
                pid = int(fixture.read_text())
                self.assertIsNotNone(identity(pid))
                await op.cancel(ctx.execution_key)
                await asyncio.gather(*list(self.service.tasks.values()))
                self.assertIsNone(identity(pid))
                self.assertEqual((await op.status(ctx.execution_key)).phase, "cancelled")
                report = json.loads((self.service.root / result.details["job_id"] / "cleanup.private.json").read_text())
                self.assertEqual(report["status"], "pass")
                self.assertIn(pid, [r["pid"] for r in report["observed"]])
                import fcntl
                with Path(self.service.config["gpu_lock"]).open("a+") as lock:
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        finally:
            self.service.cancelled.update(self.service.tasks)
            await asyncio.gather(*list(self.service.tasks.values()), return_exceptions=True)


class CatalogTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.asset = self.root / "object.usda"
        self.asset.write_text('#usda 1.0\n')
        self.path = self.root / "objects.sqlite"
        self.db = sqlite3.connect(self.path)
        self.db.execute("""CREATE TABLE objects (logical_id TEXT, model_id TEXT, callable INT,
            qa_status TEXT, license_review_status TEXT, allowed_use_scope TEXT, asset_scopes_json TEXT,
            review_report_json TEXT, bbox_m_json TEXT, semantic_name TEXT, aliases_json TEXT,
            canonical_class TEXT, subtype TEXT, front_axis TEXT, front_axis_status TEXT,
            attribution_text TEXT, wrapper_path TEXT)""")
        self.db.execute("INSERT INTO objects VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)", (
            "synthesis28_objects:example", "example", 1, "ready", "verified", "research",
            '["independent_object"]', '{"support_mode":"surface"}', '{"size":[0.3,0.2,0.1]}',
            "laptop", '[]', "electronics/computer", "laptop", "+Y", "verified", "Fixture author", str(self.asset)))
        self.db.commit()
        self.catalog = Catalog({"catalogs": {"synthesis": {"path": str(self.path),
            "allowed_use_scope": "research", "entrypoint_roots": [str(self.root)]}}})

    def tearDown(self):
        self.db.close()
        self.temp.cleanup()

    def test_controlled_retrieval_has_provenance_and_no_paths(self):
        result = self.catalog.search({"query": "laptop", "source": "synthesis"})
        Draft202012Validator(output_schema("asset_search")).validate(result)
        self.assertEqual(len(result["assets"]), 1)
        self.assertNotIn(str(self.root), json.dumps(result))
        self.assertEqual(result["assets"][0]["provenance"]["attribution"], "Fixture author")

    def test_filters_and_live_revocation(self):
        self.assertFalse(self.catalog.search({"query": "laptop", "max_size_m": [.1, .1, .1]})["assets"])
        self.assertFalse(self.catalog.search({"query": "laptop", "canonical_class": "industrial"})["assets"])
        self.catalog.resolve("synthesis28_objects:example")
        self.db.execute("UPDATE objects SET callable=0")
        self.db.commit()
        self.assertFalse(self.catalog.search({"query": "laptop"})["assets"])
        with self.assertRaises(ValueError):
            self.catalog.resolve("synthesis28_objects:example")

    def test_non_object_scope_and_missing_entrypoint_are_not_candidates(self):
        self.db.execute("UPDATE objects SET asset_scopes_json='[\"scene_root\"]'")
        self.db.commit()
        self.assertFalse(self.catalog.search({"query": "laptop"})["assets"])
        self.db.execute("UPDATE objects SET asset_scopes_json='[\"independent_object\"]'")
        self.db.commit()
        self.asset.rename(self.root / "unavailable.usda")
        self.assertFalse(self.catalog.search({"query": "laptop"})["assets"])

    def test_fixed_mount_is_visible_but_not_surface_solvable(self):
        self.db.execute("UPDATE objects SET review_report_json='{\"support_mode\":\"ceiling\"}'")
        self.db.commit()
        result = self.catalog.search({"query": "laptop"})["assets"][0]
        self.assertFalse(result["placement_supported"])

    def test_tagged_variants_respect_support_and_exclusions(self):
        assets = {f"table_{index}": {"path": str(self.asset), "label": "table", "tags": ["wood"],
                                     "support_mode": "floor"} for index in range(4)}
        assets["table_3"]["support_mode"] = "surface"
        catalog = Catalog({"assets": assets, "asset_tags": {key: ["Warm Grey"] for key in assets}})
        query = {"query": "table", "support_mode": "floor", "required_tags": ["warm   GREY", "wood"]}
        original = catalog.search(query)["assets"]
        self.assertEqual([row["asset_id"] for row in original], ["table_0", "table_1", "table_2"])
        first_choices = set()
        for seed in range(16):
            seeded = {**query, "variant_seed": seed, "limit": 1}
            validate("asset_search", seeded)
            result = catalog.search(seeded)
            self.assertEqual(result, catalog.search(seeded))
            first_choices.add(result["assets"][0]["asset_id"])
        self.assertEqual(first_choices, {"table_0", "table_1", "table_2"})
        excluded = catalog.search({**query, "exclude_asset_ids": ["table_0"]})["assets"]
        self.assertEqual([row["asset_id"] for row in excluded], ["table_1", "table_2"])
        self.assertFalse(catalog.search({**query, "required_tags": ["metal"]})["assets"])

    def test_semantic_catalog_requires_exact_reviewed_identity(self):
        self.db.execute("""CREATE TABLE semantic_assets (logical_id TEXT, callable INT, availability TEXT,
            source_library TEXT, license_status TEXT, bbox_json TEXT, semantic_name TEXT, aliases_json TEXT,
            canonical_class TEXT, subtype TEXT, front_axis TEXT, source_asset_id TEXT, source_path TEXT)""")
        self.db.execute("INSERT INTO semantic_assets VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)", (
            "indexed:bench", 1, "local", "example_library", "existing_local_asset", '{"size":[2,1,1]}',
            "bench", '[]', "furniture/surface/workbench", "bench", "+Y", "bench", str(self.asset)))
        self.db.commit()
        policy = {"path": str(self.path), "entrypoint_roots": [str(self.root)], "approved_assets": {}}
        catalog = Catalog({"catalogs": {"semantic": policy}})
        self.assertFalse(catalog.search({"query": "bench"})["assets"])
        policy["approved_assets"]["indexed:bench"] = {"asset_scope": "independent_object",
            "source_library": "example_library", "license_status": "existing_local_asset",
            "support_mode": "floor", "allowed_use_scope": "research", "attribution": "Fixture"}
        self.assertEqual(catalog.resolve("indexed:bench")["support_mode"], "floor")
        self.db.execute("ALTER TABLE semantic_assets ADD COLUMN style_tags_json TEXT")
        self.db.execute("UPDATE semantic_assets SET style_tags_json='[\"modern\"]'")
        self.db.commit()
        policy["approved_assets"]["indexed:bench"]["asset_id"] = "external:bench"
        policy["approved_assets"]["indexed:bench"]["size_m"] = [2, .9, 1]
        policy["approved_assets"]["indexed:bench"]["meters_per_unit"] = .01
        result = catalog.search({"query": "bench", "required_tags": ["modern"]})
        Draft202012Validator(output_schema("asset_search")).validate(result)
        self.assertEqual(result["assets"][0]["asset_id"], "external:bench")
        self.assertEqual(result["assets"][0]["metadata"]["size_m"], [2, .9, 1])
        self.assertEqual(catalog.resolve("external:bench")["provenance"]["source_asset_id"], "bench")
        self.assertEqual(catalog.resolve("external:bench")["meters_per_unit"], .01)
        self.db.execute("UPDATE semantic_assets SET availability='native_usd_scene'")
        self.db.commit()
        self.assertFalse(catalog.search({"query": "bench"})["assets"])

    def test_catalog_is_opened_read_only(self):
        before = self.path.read_bytes()
        self.catalog.search({"query": "laptop"})
        self.catalog.resolve("synthesis28_objects:example")
        self.assertEqual(before, self.path.read_bytes())


@unittest.skipUnless(sys.platform.startswith("linux"), "Linux process ownership")
class LifecycleTests(unittest.IsolatedAsyncioTestCase):
    async def test_detached_helper_cleanup_keeps_other_job_alive(self):
        tracker = JobProcesses(uuid.uuid4().hex)
        unrelated = JobProcesses(uuid.uuid4().hex)
        processes = []
        try:
            for owner in (tracker, unrelated):
                env = {**os.environ, JOB_MARKER: owner.marker.decode().split("=", 1)[1]}
                process = await asyncio.create_subprocess_exec(sys.executable, "-c", "import time; time.sleep(60)",
                    env=env, start_new_session=True)
                processes.append(process)
            self.assertIn(processes[0].pid, tracker.snapshot())
            self.assertNotIn(processes[1].pid, tracker.snapshot())
            self.assertEqual(await tracker.terminate(), {})
            self.assertIsNone(identity(processes[0].pid))
            self.assertIsNotNone(identity(processes[1].pid))
        finally:
            await tracker.terminate()
            await unrelated.terminate()
            for process in processes:
                await process.wait()

    async def test_term_then_kill_and_no_stale_identity_signal(self):
        tracker = JobProcesses(uuid.uuid4().hex)
        env = {**os.environ, JOB_MARKER: tracker.marker.decode().split("=", 1)[1]}
        process = await asyncio.create_subprocess_exec(sys.executable, "-c",
            "import signal,time; signal.signal(signal.SIGTERM, signal.SIG_IGN); print('ready',flush=True); time.sleep(60)",
            env=env, stdout=asyncio.subprocess.PIPE, start_new_session=True)
        try:
            self.assertEqual(await process.stdout.readline(), b"ready\n")
            tracker.send(process.pid, "different-start-time", 15)
            self.assertIsNotNone(identity(process.pid))
            self.assertEqual(await tracker.terminate(grace_s=.1), {})
            await process.wait()
            self.assertEqual(process.returncode, -9)
        finally:
            await tracker.terminate()
            await process.wait()


if __name__ == "__main__":
    unittest.main(verbosity=2)
