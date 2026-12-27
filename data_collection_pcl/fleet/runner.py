"""Supervise a single native 008 run. No software from a previous job is loaded."""
from __future__ import annotations

import contextlib
import fcntl
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import tempfile
import time

from . import assets, isolation
from .contracts import PROFILE

PATROL = "aliengo,r1pro,t1_quanta_assembly,zm_cart,pipergo2"
TERMINAL = ("checked", "passed", "failed", "interrupted")


def runs():
    root = Path(os.environ["A42_RUN_ROOT"]).resolve() / PROFILE
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    return root


def job_dir(run_id):
    if not isinstance(run_id, str) or not re.fullmatch(r"fleet_[0-9a-f]{16}", run_id):
        raise ValueError("Expected fleet_ and 16 lower-case hex digits")
    path = runs() / run_id
    if path.is_symlink():
        raise ValueError("Unexpected job symlink")
    return path


def write(path, row):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(row, ensure_ascii=False, indent=2) + "\n")
    os.replace(tmp, path)


def status(run_id=None):
    if run_id is None:
        latest = runs() / "latest.json"
        if not latest.exists():
            return {"phase": "idle", "physics_validated": False}
        run_id = json.loads(latest.read_text())["run_id"]
    job = job_dir(run_id)
    record = job / "status.json"
    if not record.is_file():
        return {"run_id": run_id, "phase": "absent", "physics_validated": False}
    row = json.loads(record.read_text())
    if row["phase"] not in TERMINAL:
        lock = job / "active.lock"
        with lock.open("a") as handle:
            try:
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                pass
            else:
                row.update(phase="interrupted", physics_validated=False)
    if row["phase"] == "running":
        trace = job / "runs/core/paos_calls.jsonl"
        if trace.exists():
            with trace.open("rb") as calls:
                row["core_calls"] = sum(1 for line in calls if line.endswith(b"\n"))
        report = job / "evidence" / run_id / "report.json"
        if report.exists() and report.stat().st_size < 8 * 1024**2:
            try:
                data = json.loads(report.read_text())
            except (OSError, json.JSONDecodeError):
                pass  # A checkpoint may be in flight.
            else:
                for key in ("native_stage", "initialization_stage07", "physics_steps"):
                    if key in data:
                        row[key] = data[key]
    return row


def submit(run_id, scene_id, mode):
    if mode not in ("check", "run") or scene_id != assets.lock()["inventory_sha256"]:
        raise ValueError("Inspect the deployed 008 scene first and supply its scene_id")
    job = job_dir(run_id)
    with (runs() / "provider.lock").open("a") as lease:
        if job.exists():
            row = status(run_id)
            if row.get("mode") != mode or row.get("scene_id") != scene_id:
                raise ValueError("Job identifier was already used for another request")
            return row
        try:
            fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError("A fleet job is active; query a42.get_state") from None
        job.mkdir(mode=0o700)
        row = dict(run_id=run_id, scene_id=scene_id, mode=mode, phase="queued",
                   physics_validated=False)
        with (job / "active.lock").open("a") as active, (job / "worker.log").open("xb") as log:
            fcntl.flock(active, fcntl.LOCK_EX)
            write(job / "status.json", row)
            write(runs() / "latest.json", {"run_id": run_id})
            # The detached worker owns both leases until the native process exits.
            subprocess.Popen([sys.executable, "-B", "-u", "-m", __spec__.name, run_id],
                             stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                             pass_fds=(lease.fileno(), active.fileno()), start_new_session=True,
                             cwd=isolation.HERE.parent)
        return row


@contextlib.contextmanager
def dispatch(job, folder):
    sock = folder / "dispatch.sock"
    cfg = job / "runs" / "paos.json"
    env = dict(os.environ, PYTHONPATH=os.environ.get("A42_FLEET_CORE_SOURCE", ""))
    argv = [env["A42_CORE_PYTHON"], "-u", "-B", str(isolation.HERE / "native/paos_dispatch_server.py"),
            "--socket", str(sock), "--config", str(cfg), "--workspace", str(job / "runs/core"),
            "--model", env.get("A42_FLEET_MODEL", "gpt-6.3-astra"),
            "--effort", env.get("A42_FLEET_EFFORT", "high")]
    with (job / "runs/core.log").open("xb") as log:
        service = subprocess.Popen(argv, env=env, cwd=job, stdout=log, stderr=subprocess.STDOUT)
        try:
            deadline = time.monotonic() + 100
            while not (cfg.is_file() and cfg.stat().st_size and sock.is_socket()):
                if service.poll() is not None or time.monotonic() > deadline:
                    raise RuntimeError("PhyAgentOS failed to start; see runs/core.log")
                time.sleep(0.2)
            yield sock
        finally:
            if service.poll() is None:
                service.terminate()
                try:
                    service.wait(10)
                except subprocess.TimeoutExpired:
                    service.kill()
                    service.wait()


def native_arguments(name):
    return [isolation.PYTHON, "-u", "-B", "src/run.py", "start", "--name", name,
            "--through-action", "12", "--enable-r1pro-rsi", "--composable-mode",
            "--enable-pipergo2", "--pipergo2-central-demo", "--patrol-priority", PATROL,
            "--skip-entry-camera-review", "--paos-config", "/sim/runs/paos.json",
            "--rsi-episode", name, "--rsi-memory", "/sim/evidence/PAOS_V3_Memory/" + name + ".json",
            "--wait"]


def outcome(directory, trace):
    summary = json.loads((directory / "composable_summary.json").read_text())
    report = json.loads((directory / "report.json").read_text())
    calls = [json.loads(line) for line in trace.read_text().splitlines() if line.strip()]
    counts = {kind: sum(c.get("ok") is True and c["action"] == kind for c in calls)
              for kind in ("dispatch", "inspect")}
    if not (summary.get("status") == report.get("status") == "passed"
            and summary.get("goal_reached") is True and summary.get("actions_completed") == 12
            and summary.get("failures") == 0 and summary.get("tray_owner") == "work"
            and report.get("success") is True and report.get("physics_steps", 0) > 0
            and report.get("protected_sources_unchanged") is True
            and counts["dispatch"] >= 5 and counts["inspect"] >= 3):
        raise RuntimeError("Missing live evidence or incomplete 008 acceptance")
    return dict(physics_validated=True, physics_steps=report["physics_steps"], actions=12,
                tray_owner="work", successful_calls=counts)


def check_resources(job):
    if __package__ == "fleet":
        from a42_adapter.native_admission import host_blockers
    else:
        from ..native_admission import host_blockers
    blocked = host_blockers(job, 15)
    fs = os.statvfs(job)
    if fs.f_bavail * fs.f_frsize < 35 * 1024**3:
        blocked.append(dict(reason="requires_35GiB_disk_space"))
    if blocked:
        raise RuntimeError("Native admission blocked: " + str(blocked))


def execute(job):
    os.umask(0o077)
    current = job / "status.json"
    row = json.loads(current.read_text())

    def update(phase, **values):
        row.update(phase=phase, **values)
        write(current, row)

    def terminate(signum, frame):
        raise InterruptedError("Stopped by signal")

    signal.signal(signal.SIGTERM, terminate)
    try:
        if row["mode"] == "run":
            check_resources(job)
        update("validating")
        kit = assets.kit()
        assets.verify(kit)
        isolation.initialize(job)
        inspection = isolation.probe(job, kit)
        update("starting_core", inspection=inspection)
        with tempfile.TemporaryDirectory(prefix="pcl008-", dir="/tmp") as private:
            with dispatch(job, Path(private)) as sock:
                cmd = isolation.command(job, kit, sockdir=Path(private))
                isolation.check_socket(cmd, sock)
                if row["mode"] == "run":
                    check_resources(job)
                    update("running", model=os.environ.get("A42_FLEET_MODEL", "gpt-6.3-astra"))
                    with (job / "runs/native_launch.log").open("xb") as log:
                        subprocess.run(cmd + native_arguments(job.name), check=True,
                                       stdout=log, stderr=subprocess.STDOUT)
        if row["mode"] == "check":
            update("checked", core_socket=True)
        else:
            update("passed", **outcome(job / "evidence" / job.name, job / "runs/core/paos_calls.jsonl"))
    except Exception as exc:
        update("failed", failure=type(exc).__name__, stage=row["phase"], log="worker.log")
        raise


if __name__ == "__main__":
    execute(job_dir(sys.argv[1]))
