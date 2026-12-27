"""Run, queue, and inspect the revised native prefix without touching the export."""

import argparse
import datetime
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

if __package__:
    from .native_entry import BINDINGS, COMPONENTS, OUTPUTS, ROOT, RUNS as STATE, approved_geometry, approved_post_geometry, compose, verify_baseline
    from .tail_routes import TAIL_ENDS
    from .render_paths import reference_binding
    from .agent_schedule import context as scheduling_context, fingerprint, load_plan, provider_parameters, read_env, strict_json, validate_plan
else:
    from native_entry import BINDINGS, COMPONENTS, OUTPUTS, ROOT, RUNS as STATE, approved_geometry, approved_post_geometry, compose, verify_baseline
    from tail_routes import TAIL_ENDS
    from render_paths import reference_binding
    from agent_schedule import context as scheduling_context, fingerprint, load_plan, provider_parameters, read_env, strict_json, validate_plan

if __package__:
    from .r1pro_options import add_options, options
else:
    from r1pro_options import add_options, options

EXPORT = Path("/home/user/work/a42_full_export_20261116_01")


class ResourcesUnavailable(RuntimeError):
    """The host dropped below the admission budget before launch."""


def atomic_json(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def identity(agent_plan=None):
    sources = fingerprint()
    if agent_plan:
        sources["agent_plan_input"] = hashlib.sha256(Path(agent_plan).read_bytes()).hexdigest()
    return sources


def freeze_agent_plan(path, name, expected_context):
    data = Path(path).read_bytes()
    validate_plan(strict_json(data), expected_context)
    directory = STATE / "agent_plans"
    directory.mkdir(parents=True, exist_ok=True)
    frozen = directory / (name + ".json")
    with frozen.open("xb") as stream:
        stream.write(data)
    return frozen


def process_alive(pid, marker):
    try:
        return marker.encode() in (Path("/proc") / str(pid) / "cmdline").read_bytes()
    except OSError:
        return False


def export_active():
    for path in Path("/proc").glob("[0-9]*/cmdline"):
        try:
            command = path.read_bytes().split(b"\0")
        except OSError:
            continue
        if any(str(EXPORT / name).encode() in command for name in ("render_full.py", "job.py")):
            return True
    return False


def resources(mode="workflow"):
    memory = dict(line.split(":", 1) for line in Path("/proc/meminfo").read_text().splitlines())
    available = int(memory["MemAvailable"].split()[0]) * 1024
    gpu_dynamics = os.environ.get("A42_GPU_DYNAMICS", "0") == "1"
    minimum_memory_gib = 32
    if mode == "tail119":
        minimum_memory_gib = 28 if gpu_dynamics else 24
    elif mode == "workflow" and not gpu_dynamics:
        minimum_memory_gib = 15
    return dict(
        export_active=export_active(),
        available_memory_bytes=available,
        # Admission is separate from the native checks for 6 GiB headroom.
        required_memory_bytes=minimum_memory_gib * 1024**3,
        gpu_dynamics_requested=gpu_dynamics,
        free_disk_bytes=shutil.disk_usage(STATE).free,
        required_disk_bytes=(8 if mode=="tail119" else 35) * 1024**3,
    )


def ready(row):
    return (
        not row["export_active"]
        and row["available_memory_bytes"] >= row["required_memory_bytes"]
        and row["free_disk_bytes"] >= row["required_disk_bytes"]
    )


def preflight():
    result = verify_baseline()
    result["baseline_evidence_root"] = result["persistent_output_root"]
    result.update(
        persistent_output_root=str(OUTPUTS),
        scope="Baseline dependency integrity and certified single-robot routes. Native acceptance is per recording.",
        controller_or_motion_parameters_changed=True,
        revised_native_accepted=False,
        revision_sources=identity(),
    )
    wheel = BINDINGS / "deps/site-packages/greenlet/__init__.py"
    if not wheel.is_file():
        raise RuntimeError("Missing local greenlet 3.1.1 dependency")
    source, original = compose()
    compile(source, str(original), "exec")
    for _, path, transform in COMPONENTS:
        compile(transform(path.read_text()), str(path), "exec")
    result["certified_geometry"] = approved_geometry()["status"]
    result["certified_post_geometry"] = approved_post_geometry()["status"]
    result["isaac_version"] = Path("/home/user/isaacsim-5.1.0/VERSION").read_text().strip()
    if not result["isaac_version"].startswith("5.1.0-"):
        raise RuntimeError("Expected installed Isaac Sim 5.1.0")
    result["output_bindings"] = dict(evidence=str(OUTPUTS), runs=str(STATE),
                                     tmp=str(ROOT.parent / "tmp"), cache=str(ROOT.parent / "cache"))
    if any(Path(p).resolve() != Path(p) for p in result["output_bindings"].values()):
        raise ValueError("Revision output directories must stay in this workspace")
    paths, _, _ = reference_binding("path_check")
    result["reference_render_path_check"] = {name: str(p) for name, p in paths.items()}
    result["presentation_entry"] = str(ROOT/"render_presentation.py")
    result["presentation_default_output"] = str(OUTPUTS/"video_export")
    return result


def launch(name, through, *, mode="workflow", seed_run=None, tail_end="stay", skip_dog=False,
           parent_queue=None, agent_plan=None, agent_env=None, rsi_args=()):
    inspection_only = through in (2,4) and "--enable-r1pro-rsi" in rsi_args
    if inspection_only and (mode != "workflow" or skip_dog or agent_plan or agent_env):
        raise ValueError("The inspection prefix requires the RSI workflow provider")
    ctx = None if inspection_only else scheduling_context(mode, through, skip_dog, tail_end)
    if agent_env:
        if agent_plan:
            raise ValueError("Choose either --agent-env or --agent-plan")
        agent_env = Path(agent_env).resolve(strict=True)
        provider_parameters(read_env(agent_env, use_environment=False))
    if agent_plan:
        load_plan(agent_plan, ctx)
    for path in Path("/proc").glob("[0-9]*/cmdline"):
        try:
            command = path.read_bytes().split(b"\0")
        except OSError:
            continue
        if str(ROOT / "native_entry.py").encode() in command:
            raise RuntimeError("A revised native run is already active")
    evidence = preflight()
    resource_state = resources(mode)
    if not ready(resource_state):
        raise ResourcesUnavailable(
            "Native resources are not yet ready; existing jobs were left running: " + repr(resource_state)
        )
    if not name.replace("_", "").isalnum() or (OUTPUTS / name).exists() or (STATE / name).exists():
        raise ValueError("A fresh simple run name is required")
    if through not in ((2,4,7,12,121) if rsi_args else (7,12,121)) or (through == 121 and skip_dog):
        raise ValueError("Full workflow requires the two inspection actions")
    frozen_plan = freeze_agent_plan(agent_plan, name, ctx) if agent_plan else None
    OUTPUTS.mkdir(parents=True, exist_ok=True)
    (STATE / "launches").mkdir(parents=True, exist_ok=True)
    log = STATE / (name + ".stdout.log.gz")
    with log.open("xb") as stream:
        compressor = subprocess.Popen(
            ["gzip", "-1", "-c"],
            stdin=subprocess.PIPE,
            stdout=stream,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
        )
        try:
            child = subprocess.Popen(
                [
                    "bash",
                    str(ROOT / "native.sh"),
                    "--name",
                    name,
                    "--mode",mode, "--tail-end",tail_end,
                    *(["--agent-plan",str(frozen_plan)] if frozen_plan else []),
                    *(["--agent-env", str(agent_env)] if agent_env else []),
                    *(["--seed-run",str(seed_run)] if seed_run else []),
                    *rsi_args,
                    "--hz",
                    "240",
                    "--warmup-steps",
                    "240",
                    "--through-action",
                    str(through),
                    *(["--skip-dog"] if skip_dog else []),
                ],
                stdin=subprocess.DEVNULL,
                stdout=compressor.stdin,
                stderr=subprocess.STDOUT,
                cwd=ROOT,
                start_new_session=True,
            )
        finally:
            compressor.stdin.close()
    receipt = dict(
        run=name,
        mode=mode, tail_end=tail_end, seed_run=str(seed_run) if seed_run else None,
        pid=child.pid,
        output=str(OUTPUTS / name),
        log=str(log),
        through_action=through,
        skip_dog=skip_dog,
        agent_plan=str(frozen_plan) if frozen_plan else None,
        agent_scheduling_mode="next_skill" if agent_env else "sealed_flow" if frozen_plan else None,
        started=datetime.datetime.now().astimezone().isoformat(),
        preflight=evidence,
        parent_queue=parent_queue,
    )
    (STATE / name).symlink_to(OUTPUTS / name, target_is_directory=True)
    atomic_json(STATE / "current_run.json", receipt)
    atomic_json(STATE / "launches" / (name + ".json"), receipt)
    return receipt


def queue_worker(name, through, expected_sources, *, mode="workflow", seed_run=None, tail_end="stay",
                 skip_dog=False, agent_plan=None, agent_env=None, rsi_args=()):
    deadline = time.monotonic() + 24 * 3600
    while True:
        if identity(agent_plan) != expected_sources:
            raise RuntimeError(
                "Revision code changed while queued; run tests and queue the updated version"
            )
        row = resources(mode)
        status = dict(
            status="waiting_for_export_and_resources",
            run=name,
            pid=os.getpid(),
            through_action=through,
            resources=row,
            updated=datetime.datetime.now().astimezone().isoformat(),
        )
        atomic_json(STATE / "queue_status.json", status)
        print(json.dumps(status), flush=True)
        if ready(row):
            try:
                receipt = launch(name, through, mode=mode, seed_run=seed_run, tail_end=tail_end, skip_dog=skip_dog,
                                 parent_queue=os.getpid(), agent_plan=agent_plan, agent_env=agent_env, rsi_args=rsi_args)
            except ResourcesUnavailable as exc:
                status.update(resources=resources(mode), launch_deferred=str(exc))
                atomic_json(STATE / "queue_status.json", status)
            else:
                atomic_json(STATE / "queue_status.json", dict(status="native_started", **receipt))
                print(json.dumps(receipt), flush=True)
                return
        if time.monotonic() > deadline:
            raise TimeoutError("Queue expired after 24 hours; existing export was left running")
        time.sleep(20)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("preflight", "start", "queue", "status", "_worker"))
    parser.add_argument("--mode", choices=("workflow","post","tail119"), default="workflow")
    parser.add_argument("--tail-end", choices=TAIL_ENDS, default="stay")
    parser.add_argument("--seed-run",type=Path)
    parser.add_argument("--name")
    parser.add_argument("--through-action", type=int, choices=(2, 4, 7, 12, 121), default=None)
    parser.add_argument("--wait",action="store_true",help="Keep the launcher attached through native completion")
    parser.add_argument("--skip-dog", action="store_true", help="Explicitly omit actions 1 and 2")
    scheduling = parser.add_mutually_exclusive_group()
    scheduling.add_argument("--agent-plan", type=Path, help="Validated A42 MultiAgentOS Flow schedule")
    scheduling.add_argument("--agent-env", type=Path, help="Provider settings for live next-skill selection")
    add_options(parser)
    args = parser.parse_args()
    if args.mode=="tail119":
        if args.composable_mode and args.seed_run is None:
            parser.error("Composable tail119 requires --seed-run")
        args.seed_run = (args.seed_run or OUTPUTS/"G4_full_03").resolve(strict=True)
    elif args.seed_run:
        parser.error("--seed-run requires --mode tail119")
    if args.mode != "workflow" and args.through_action not in (None,121):
        parser.error("Post-only runs cover actions 115 through 121")
    args.through_action = args.through_action or (121 if args.mode != "workflow" else 12)
    rsi_args = options(args)
    if args.agent_plan:
        args.agent_plan = args.agent_plan.resolve(strict=True)
        load_plan(args.agent_plan, scheduling_context(args.mode, args.through_action, args.skip_dog, args.tail_end))
    if args.agent_env:
        args.agent_env = args.agent_env.resolve(strict=True)
        provider_parameters(read_env(args.agent_env, use_environment=False))
    if args.command == "status":
        result = dict(resources=resources())
        if (STATE / "queue_status.json").exists():
            result["queue"] = json.loads((STATE / "queue_status.json").read_text())
        if (STATE / "current_run.json").exists():
            run = json.loads((STATE / "current_run.json").read_text())
            path = Path(run["output"]) / "report.json"
            report = json.loads(path.read_text()) if path.exists() else {}
            result["native"] = dict(
                run=run["run"],
                alive=process_alive(run["pid"], str(ROOT / "native_entry.py")),
                status=report.get("status"),
                phase=report.get("phase"),
                physics_steps=report.get("physics_steps"),
                actions=[dict(id=a["id"], status=a["status"]) for a in report.get("actions", [])],
                dock_audit=report.get("cart_motion_audit"),
                agent_scheduling=report.get("agent_scheduling"),
                error=report.get("error"),
                output=run["output"],
                log=run["log"],
            )
        print(json.dumps(result, ensure_ascii=False))
        return
    if args.command == "_worker":
        queued = json.loads((STATE / "queued_sources.json").read_text())
        try:
            queue_worker(args.name, args.through_action, queued, mode=args.mode, seed_run=args.seed_run,
                         tail_end=args.tail_end, skip_dog=args.skip_dog, agent_plan=args.agent_plan, agent_env=args.agent_env, rsi_args=rsi_args)
        except BaseException as exc:
            atomic_json(
                STATE / "queue_status.json",
                dict(status="queue_failed", error=str(exc), pid=os.getpid()),
            )
            raise
        return
    evidence = preflight()
    if args.command == "preflight":
        print(json.dumps(evidence))
        return
    prefix = "G4_tail119" if args.mode == "tail119" else "G3_post" if args.mode == "post" else "G4_full" if args.through_action == 121 else f"G2_pre{args.through_action}"
    name = args.name or prefix + "_" + datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    if args.command == "start":
        receipt = launch(name, args.through_action, mode=args.mode, seed_run=args.seed_run,
                         tail_end=args.tail_end, skip_dog=args.skip_dog, agent_plan=args.agent_plan, agent_env=args.agent_env, rsi_args=rsi_args)
        print(json.dumps(receipt),flush=True)
        if args.wait:
            _, status = os.waitpid(receipt["pid"],0)
            raise SystemExit(os.waitstatus_to_exitcode(status))
        return
    previous = STATE / "queue_status.json"
    if previous.exists():
        old = json.loads(previous.read_text())
        if process_alive(old.get("pid", -1), str(ROOT / "run.py")):
            raise RuntimeError("A revision queue worker is already running")
    atomic_json(STATE / "queued_sources.json", identity(args.agent_plan))
    with (STATE / "queue.log").open("a") as log:
        child = subprocess.Popen(
            [
                sys.executable,
                "-B",
                str(ROOT / "run.py"),
                "_worker",*rsi_args,"--mode",args.mode,"--tail-end",args.tail_end,
                *(["--agent-plan",str(args.agent_plan)] if args.agent_plan else []),
                *(["--agent-env", str(args.agent_env)] if args.agent_env else []),
                *(["--seed-run",str(args.seed_run)] if args.seed_run else []),
                "--name",
                name,
                "--through-action",
                str(args.through_action),
                *(["--skip-dog"] if args.skip_dog else []),
            ],
            stdin=subprocess.DEVNULL,
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
            cwd=ROOT,
        )
    print(json.dumps(dict(status="queued", pid=child.pid, run=name, log=str(STATE / "queue.log"))))


if __name__ == "__main__":
    main()
