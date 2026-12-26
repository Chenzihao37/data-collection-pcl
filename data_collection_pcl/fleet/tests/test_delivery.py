"""Fast contract tests with no GPU, model, network or original project paths."""
import io
import json
import os
from pathlib import Path
import tarfile
import tempfile
import unittest
from unittest.mock import patch

from data_collection_pcl.fleet import assets, contracts, runner


class Delivery(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.base = Path(work.name)
        env = patch.dict(os.environ, A42_RUN_ROOT=str(self.base))
        env.start()
        self.addCleanup(env.stop)

    def test_kit_round_trip_and_tamper(self):
        inventory = self.base / "inventory.json"
        file = self.base / "mesh"
        file.write_bytes(b"mesh")
        inventory.write_text(json.dumps({"home/mesh": [4, assets.sha(file)]}))
        archive = self.base / "fixture.tar.gz"
        with tarfile.open(archive, "w:gz") as tar:
            tar.add(inventory, "inventory.json")
            tar.add(file, "home/mesh")
        pin = dict(files=1, bytes=archive.stat().st_size, expanded_bytes=4,
                   sha256=assets.sha(archive), inventory_sha256=assets.sha(inventory))
        installed = self.base / "kit"
        with patch.object(assets, "lock", return_value=pin):
            self.assertEqual(assets.prepare(archive, installed), pin)
            self.assertEqual(assets.prepare(archive, installed), pin)
            (installed / "home/mesh").write_bytes(b"fake")
            with self.assertRaises(ValueError):
                assets.verify(installed)
            with self.assertRaises(ValueError):
                assets.prepare(file, self.base / "second")
            self.assertFalse((self.base / "second").exists())

    def test_archive_boundaries(self):
        for name, kind, count in (("../bad", tarfile.REGTYPE, 1), ("/bad", tarfile.REGTYPE, 1),
                                  ("link", tarfile.SYMTYPE, 1), ("dup", tarfile.REGTYPE, 2)):
            with self.subTest(name=name), tempfile.TemporaryDirectory() as tmp:
                archive = Path(tmp) / "case.tar.gz"
                with tarfile.open(archive, "w:gz") as tar:
                    for _ in range(count):
                        info = tarfile.TarInfo(name)
                        info.type = kind
                        tar.addfile(info, io.BytesIO())
                with self.assertRaises(ValueError):
                    assets.unpack(archive, Path(tmp), dict(files=5, expanded_bytes=0))

    def test_no_arbitrary_paths_or_offline_fallback(self):
        for unsafe in ("../run", "x", "fleet_" + "a"*17, "/tmp/example"):
            with self.assertRaises(ValueError):
                runner.job_dir(unsafe)
        name = "fleet_" + "a"*16
        with self.assertRaises(ValueError):
            runner.submit(name, "wrong", "run")
        with self.assertRaises(ValueError):
            runner.submit(name, assets.lock()["inventory_sha256"], "offline")
        args = runner.native_arguments(name)
        self.assertIn("--paos-config", args)
        self.assertNotIn("--rsi-offline-policy", args)
        self.assertEqual(args[args.index("--through-action") + 1], "12")
        self.assertEqual(set(runner.PATROL.split(",")), set(assets.ROBOTS))

    def test_lease_recovery_and_idempotent_submission(self):
        name = "fleet_" + "1"*16
        scene = assets.lock()["inventory_sha256"]
        with patch.object(runner.subprocess, "Popen") as popen:
            self.assertEqual(runner.submit(name, scene, "check")["phase"], "queued")
            # The mock did not inherit the lease, simulating an interrupted supervisor.
            self.assertEqual(runner.submit(name, scene, "check")["phase"], "interrupted")
            self.assertEqual(popen.call_count, 1)
            with self.assertRaises(ValueError):
                runner.submit(name, scene, "run")

    def test_actual_evidence_required(self):
        trace = self.base / "calls.jsonl"
        trace.write_text("".join(json.dumps({"action": k, "ok": True})+"\n"
                                 for k in ["dispatch"]*5 + ["inspect"]*3))
        (self.base / "report.json").write_text(json.dumps(dict(
            status="passed", success=True, protected_sources_unchanged=True, physics_steps=131796)))
        summary = dict(status="passed", goal_reached=True, actions_completed=12, failures=0, tray_owner="work")
        path = self.base / "composable_summary.json"
        for key, value in [("tray_owner", "cart"), ("failures", 1), ("actions_completed", 11)]:
            path.write_text(json.dumps({**summary, key: value}))
            with self.assertRaises(RuntimeError):
                runner.outcome(self.base, trace)
        path.write_text(json.dumps(summary))
        self.assertTrue(runner.outcome(self.base, trace)["physics_validated"])
        trace.write_text("")
        with self.assertRaises(RuntimeError):
            runner.outcome(self.base, trace)

    def test_provider_roles(self):
        self.assertEqual({s["endpoint_id"] for s in contracts.specs()}, {"isaac.scene", "a42.team"})
        self.assertEqual([s["tool_id"] for s in contracts.specs() if s["semantics"] == "action"],
                         [contracts.SUBMIT])
