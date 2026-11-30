"""Run each team simulation attempt in a fresh, supervised Isaac process."""

from __future__ import annotations

import argparse
import ctypes
import json
import os
import shutil
import signal
import subprocess
import sys
import time
import traceback
import uuid
from pathlib import Path

from .behavior_scene import selected_models
from .config import Config, digest, write_json
from .generated_scene import ValidatedScenes
from .native_admission import host_blockers
from .team_plan import SIM_TOOL, TOOL, arguments, bind_scene_plan
from .team_schedule import compile_plan

ATTEMPTS = 3
PR_SET_PDEATHSIG = 1


def stop_worker(worker):
    """Reap the simulator and its process group before another attempt can start."""
    if worker.poll() is None:
        try:
            os.killpg(worker.pid, signal.SIGINT)
        except ProcessLookupError:
            pass
        try:
            worker.wait(timeout=5)
        except subprocess.TimeoutExpired:
            pass
    try:
        os.killpg(worker.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    worker.wait(timeout=5)


class TeamRuntime:
    def __init__(self, config_path, output):
        self.config_path = config_path
        self.output = output
        self.scene_configuration = {}
        self.state = {"scene_loaded": False, "scene_id": None, "world_step": 0, "physics_hz": 240}
        self.worker = None
        self.last_measured_stop = None

    def initialize(self):
        from greenlet import greenlet  # noqa: F401 - dependency required by the native worker

        deployment = os.environ["ISAAC_SCENE_DEPLOYMENT"]
        self.scene_configuration = json.loads(Path(deployment).read_text())
        self.scenes = ValidatedScenes(deployment, approval_key="a42_quanta_assets")
        self.r1_approvals = ValidatedScenes(deployment, approval_key="a42_r1pro_assets").assets
        self.franka_approvals = ValidatedScenes(deployment).assets

    def measure(self):
        return self.state

    def stop(self):
        self.close()
        return {"stopped": True, "scope": "simulation_worker_exited",
                "last_measured_stop": self.last_measured_stop, "measured_state": self.state}

    def close(self):
        if self.worker is not None:
            stop_worker(self.worker)
            self.worker = None
            self.state = {**self.state, "simulation_running": False}

    def prepare(self, params, directory, *, tool=TOOL):
        from .team_geometry import Inventory

        params = arguments(params, tool)
        source, sha, layout = self.scenes.read(params["scene_id"], include_layout=True, allow_empty_layout=True)
        actors = None
        if tool == SIM_TOOL:
            params, actors = bind_scene_plan(params, layout)
        inventory = Inventory(layout, self.scenes.assets, self.r1_approvals, self.franka_approvals)
        plan = compile_plan(params["steps"], inventory.describe)
        request = {**params, "source": str(source), "scene_sha256": sha, "layout": layout,
                   "approved": inventory.approved}
        if behavior := selected_models(self.scene_configuration, layout):
            request["behavior"] = behavior
        if actors is not None:
            request["robots"] = actors
        # The parent and geometry subprocess never load Kit or share the worker's USD bindings.
        checked = subprocess.run(
            [sys.executable, "-B", "-m", f"{__package__}.team_geometry"],
            input=json.dumps(request), text=True, stdout=subprocess.PIPE, check=True, timeout=60,
        )
        route = json.loads(checked.stdout)
        write_json(directory / "team_preflight.json", {
            "scene_id": params["scene_id"], "scene_sha256": sha, "spawn_xy_m": params["spawn_xy_m"],
            "plan": [{"id": job.id, "action": job.action, "parameters": job.parameters,
                      "depends_on": job.dependencies, "resources": sorted(job.resources)} for job in plan],
            **route,
        })
        if "route_error" in route:
            raise ValueError(route["route_error"])
        write_json(directory / "request.json", request)
        return request

    def run_attempt(self, directory, index, checkpoint, *, floor_contact="authored"):
        started = time.monotonic()
        attempt = directory / f"attempt_{index:02d}"
        attempt.mkdir()
        request_path = directory / "request.json"
        if floor_contact != "authored":
            request = json.loads(request_path.read_text())
            request_path = attempt / "request.json"
            write_json(request_path, {**request, "floor_contact": floor_contact})
        command = [sys.executable, "-B", "-m", f"{__package__}.team_runtime",
                   "--config", str(self.config_path), "--request", str(request_path),
                   "--output", str(attempt), "--parent-pid", str(os.getpid())]
        with (attempt / "worker.log").open("wb") as log:
            self.worker = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT,
                                           stdin=subprocess.DEVNULL, start_new_session=True)
        live = attempt / "live_state.json"
        receipt = attempt / "attempt_result.json"
        try:
            while self.worker.poll() is None:
                if live.is_file():
                    self.state = {**json.loads(live.read_text()), "attempt": index, "simulation_running": True}
                checkpoint(self.state)
                time.sleep(.25)
            code = self.worker.returncode
        finally:
            self.close()
        data = json.loads(receipt.read_text()) if receipt.is_file() else {
            "passed": False, "error": f"Isaac worker exited ({code}) before an attempt receipt"
        }
        if live.is_file():
            self.state = {**json.loads(live.read_text()), "attempt": index, "simulation_running": False}
        if code != 0 and data.get("passed"):
            data.update(passed=False, error=f"Isaac worker exited with status {code} during shutdown")
        self.last_measured_stop = data.get("measured_stop")
        return {**data, "attempt": index, "worker_returncode": code, "worker_exit_confirmed": True,
                "evidence_dir": attempt.name, "floor_contact": floor_contact,
                "attempt_wall_s": round(time.monotonic() - started, 3)}

    def perform(self, tool, params, checkpoint):
        if tool not in {TOOL, SIM_TOOL}:
            raise ValueError("Unsupported team action")
        self.last_measured_stop = None
        self.state = {"scene_loaded": False, "scene_id": None, "world_step": 0, "physics_hz": 240}
        directory = self.output / "team_runs" / uuid.uuid4().hex
        directory.mkdir(parents=True)
        started = time.monotonic()
        report = {"passed": False, "run_id": directory.name, "maximum_attempts": ATTEMPTS, "attempts": []}
        try:
            request = self.prepare(params, directory, tool=tool)
            report.update(scene_id=request["scene_id"], scene_sha256=request["scene_sha256"],
                          preflight_wall_s=round(time.monotonic() - started, 3))
            if "robots" in request:
                report["robots"] = request["robots"]
            floor_contact = "authored"
            for index in range(1, ATTEMPTS + 1):
                checkpoint(self.state)
                if digest(Path(request["source"])) != request["scene_sha256"]:
                    raise ValueError("Validated scene changed before an attempt")
                blocked = host_blockers(self.output, 18)
                if blocked:
                    report["host_blockers"] = blocked
                    reasons = ", ".join(sorted({item["reason"] for item in blocked}))
                    raise RuntimeError(f"Native execution blocked by {reasons}")
                self.state = {"scene_loaded": False, "scene_id": request["scene_id"], "world_step": 0,
                              "physics_hz": 240, "attempt": index}
                try:
                    result = self.run_attempt(directory, index, checkpoint, floor_contact=floor_contact)
                except Exception as exc:
                    report["attempts"].append({"attempt": index, "passed": False,
                                               "error": f"{type(exc).__name__}: {exc}"})
                    raise
                report["attempts"].append(result)
                if result["passed"]:
                    break
                if any(gate in (result.get("error") or "") for gate in
                       ("Quanta lost upright ground support", "Quanta in-place turn drift guard")):
                    floor_contact = "level_plane"
            # Keep the terminal physical evidence directly accessible to Forge callers.
            report.update(report["attempts"][-1])
            report["execution_wall_s"] = round(time.monotonic() - started, 3)
            photo = self.scene_configuration.get("photo_runtime")
            if photo and report["passed"]:
                destination = Path(photo["results"]) / directory.name
                destination.mkdir(parents=True, exist_ok=True, mode=0o700)
                attempt = directory / report["evidence_dir"]
                report["preview_paths"] = {
                    phase: str(shutil.copyfile(attempt / name, destination / name))
                    for phase, name in (("before", "behavior_before.png"), ("after", "behavior_after.png"))
                    if (attempt / name).is_file()
                }
                report["report_path"] = str(destination / "execution.json")
                write_json(destination / "execution.json", report)
            return report
        except Exception as exc:
            report["error"] = f"{type(exc).__name__}: {exc}"
            raise
        finally:
            write_json(directory / "team_result.json", report)


def save_live(path, state):
    pending = path.with_suffix(".pending")
    pending.write_text(json.dumps(state, allow_nan=False))
    pending.replace(path)


def run_native_attempt(args):
    # If the supervising service is killed, Linux also terminates its Isaac worker.
    if ctypes.CDLL(None, use_errno=True).prctl(PR_SET_PDEATHSIG, signal.SIGKILL, 0, 0, 0) != 0:
        raise OSError(ctypes.get_errno(), "Cannot link Isaac worker to its supervisor")
    if os.getppid() != args.parent_pid:
        raise RuntimeError("Isaac supervisor exited before worker startup")
    from .team_backend import TeamScene

    request = json.loads(args.request.read_text())
    if "behavior" in request:
        os.environ["OMNIGIBSON_DATA_PATH"] = request["behavior"]["data_path"]
    scene = TeamScene(Config.load(args.config), args.output)
    receipt = {"passed": False}
    live = args.output / "live_state.json"
    try:
        receipt.update(scene.execute(request, lambda state: save_live(live, state)))
    except Exception as exc:
        physical_report = args.output / "team_result.json"
        if physical_report.is_file():
            receipt.update(json.loads(physical_report.read_text()))
        receipt.update(passed=False, error=f"{type(exc).__name__}: {exc}", traceback=traceback.format_exc())
    finally:
        try:
            stop = scene.stop()
            receipt["measured_stop"] = stop["stopped"] and scene.initialized
            if receipt["passed"] and not receipt["measured_stop"]:
                receipt.update(passed=False, error="Measured stop was not confirmed")
            save_live(live, scene.measure())
        except Exception as exc:
            receipt.update(passed=False, measured_stop=False, stop_error=f"{type(exc).__name__}: {exc}")
            receipt.setdefault("error", "Measured stop failed")
        finally:
            try:
                scene.finish_video_recording(receipt)
                write_json(args.output / "attempt_result.json", receipt)
            finally:
                scene.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--request", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--parent-pid", required=True, type=int)
    run_native_attempt(parser.parse_args())
