"""Explicit configure/check/serve/demo/package commands for the A42 adapter."""

from __future__ import annotations

import argparse
import asyncio
import io
import json
import os
import re
import signal
import tarfile
import threading
import time
import traceback
import uuid
from datetime import datetime, timezone
from pathlib import Path

from . import __version__
from .config import (
    DEFAULT_CONFIG,
    PACKAGE,
    Config,
    configure,
    configure_legacy,
    configure_quanta,
    digest,
    write_json,
)
from .contracts import PROFILES, QUANTA_SCENE_BACKEND, R1_SCENE_BACKEND, SCENE_BACKENDS
from .team_plan import BACKEND as TEAM_SCENE_BACKEND


def serve(config: Config, run_name: str, max_seconds: int, profile: str = "cart", *,
          contact_pick=False, scene_pick=False, config_path=DEFAULT_CONFIG) -> None:
    from .http_api import create_server
    from .isaac_backend import IsaacCartBackend
    from .isaac_scene.adapter.artifact_store import artifact_root
    from .runtime import ActionRuntime

    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,79}", run_name):
        raise ValueError("run-name must contain 1–80 letters, digits, hyphens or underscores")
    if max_seconds <= 0:
        raise ValueError("max-runtime-seconds must be positive")
    if scene_pick and (profile not in SCENE_BACKENDS or contact_pick):
        raise ValueError("Scene pick requires a supported native robot")
    kind = f"isaac-{profile}-only"
    if scene_pick:
        kind = SCENE_BACKENDS[profile]
    if kind not in {QUANTA_SCENE_BACKEND, TEAM_SCENE_BACKEND}:
        config.preflight(profile)
    output = config.output / run_name
    output.mkdir(parents=True, exist_ok=False)
    recording_root = None
    if scene_pick:
        deployment = json.loads(Path(os.environ["ISAAC_SCENE_DEPLOYMENT"]).read_text())
        recording_root = artifact_root(deployment, "recording")
    runtime = ActionRuntime(output, backend_kind=kind, contact_pick=contact_pick, recording_root=recording_root)
    server = create_server(runtime, config.host, config.port)
    thread = threading.Thread(target=server.serve_forever, name="a42-http", daemon=True)
    if kind == TEAM_SCENE_BACKEND:
        from .team_runtime import TeamRuntime

        backend = TeamRuntime(config_path, output)
    elif kind == QUANTA_SCENE_BACKEND:
        from .quanta_scene import QuantaSceneBackend

        backend = QuantaSceneBackend(config, output)
    elif kind == R1_SCENE_BACKEND:
        from .r1pro_scene import R1SceneBackend

        backend = R1SceneBackend(config, output, profile)
    elif scene_pick:
        from .franka_scene import FrankaSceneBackend

        backend = FrankaSceneBackend(config, output, profile)
    elif contact_pick and profile == "r1pro":
        from .r1pro_pick_place import R1ContactPick

        backend = R1ContactPick(config, output, profile)
    elif contact_pick:
        from .contact_pick_trial import ContactPickArm

        backend = ContactPickArm(config, output, profile)
    elif profile == "quanta":
        from .quanta_backend import IsaacQuantaBackend

        backend = IsaacQuantaBackend(config, output)
    elif profile in {"franka", "ur5e"}:
        from .arm_backend import ArmBackend

        backend = ArmBackend(config, output, profile)
    elif profile in {"aliengo", "g1", "pipergo2"}:
        from .legged_backend import LeggedBackend

        backend = LeggedBackend(config, output, profile)
    elif profile == "drone_demo":
        from .drone_backend import DroneDemoBackend

        backend = DroneDemoBackend(config, output, profile)
    elif profile == "r1pro":
        from .r1pro_backend import R1ProBackend

        backend = R1ProBackend(config, output, profile)
    else:
        backend = IsaacCartBackend(config, output)
    for signum in (signal.SIGINT, signal.SIGTERM):
        signal.signal(signum, lambda *_args: runtime.shutdown.set())
    thread.start()
    started = time.monotonic()
    report = {
        "run_name": run_name,
        "pid": os.getpid(),
        "runtime_instance_id": os.environ.get("PAOS_RUNTIME_INSTANCE_ID"),
        "module_version": __version__,
        "output": str(output),
        "status": "initializing",
        "gateway_url": f"http://{config.host}:{config.port}",
        "integration_stage": f"Core HTTP client / native {profile}, not managed Dora Skill",
        "started_at": datetime.now(timezone.utc).isoformat(),
    }
    write_json(output / "launch.json", report)
    try:
        backend.initialize()
        recorder = None
        if config.record_native_video and not scene_pick:
            from .scene_recording import NativeSceneRecorder

            recorder = NativeSceneRecorder(backend, profile, output,
                                           extra_paths=getattr(backend, "recording_paths", ()))
        runtime.set_ready(backend.measure())
        report["status"] = "ready"
        write_json(output / "launch.json", report)
        print(json.dumps(report), flush=True)
        while not runtime.shutdown.is_set():
            if time.monotonic() - started >= max_seconds:
                runtime.shutdown.set()
                break
            if not runtime.execute_next(backend, recorder=recorder):
                time.sleep(0.01)
        if runtime.active is not None:
            runtime.execute_next(backend, recorder=recorder)
        report["status"] = "stopped"
    except BaseException as exc:
        report.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        report["traceback"] = traceback.format_exc()
        write_json(output / "launch.json", report)
        traceback.print_exc()
        raise
    finally:
        with runtime.lock:
            runtime.ready = False
        report["completed_at"] = datetime.now(timezone.utc).isoformat()
        write_json(output / "launch.json", report)
        try:
            backend.close()
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=5)


async def demo(url: str, distance: float, output: Path) -> None:
    # Import the actual, unchanged Core client, not a replacement HTTP client.
    from PhyAgentOS.forge.tool_client import ForgeToolClient

    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    report: dict = {"passed": False, "scope": "Native cart via unchanged Core ForgeToolClient"}
    async with ForgeToolClient(url) as client:
        try:
            report["tools"] = await client.list_tools()
            report["state_before"] = await client.invoke_query_tool("a42.get_state", {})
            context = await client.get_tool_context("a42.cart.move_forward")
            if context["data"]["ready"] is not True:
                raise RuntimeError("A42 runtime is not ready; wait for launch.json status=ready")
            admission = await client.invoke_action(
                "a42.cart.move_forward",
                {"distance_m": distance},
                caller_id="a42-demo-" + uuid.uuid4().hex,
                timeout_ms=120000,
            )
            report["admission"] = admission
            write_json(output, report)
            ident = admission["data"]["invocation_id"]
            deadline = time.monotonic() + 140
            while time.monotonic() < deadline:
                status = await client.invocation_status(ident)
                if status["data"]["phase"] in {"completed", "failed", "cancelled", "unknown"}:
                    report["result"] = await client.invocation_result(ident)
                    break
                await asyncio.sleep(0.25)
            else:
                report["cancel_request"] = await client.cancel_invocation(ident)
                raise TimeoutError("No terminal result; cancellation requested, no motion re-POST")
            result = report["result"]["data"]["result"]
            report["passed"] = result["status"] == "succeeded" and result["outputs"]["stopped"]
            report["state_after"] = await client.invoke_query_tool("a42.get_state", {})
            if not report["passed"]:
                raise RuntimeError(f"Native cart Action failed: {result}")
        finally:
            write_json(output, report)
            print(json.dumps({"passed": report["passed"], "report": str(output)}), flush=True)


def package(destination: Path) -> None:
    """Export this integration only; never follow local dependency links."""
    destination = destination.resolve()
    if destination.exists():
        raise FileExistsError(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    manifest = {"schema": "a42-code-bundle.v1", "version": __version__, "files": {}}
    with tarfile.open(destination, "x:gz", dereference=False) as archive:
        for root, directories, filenames in os.walk(PACKAGE, followlinks=False):
            directories[:] = sorted(
                name
                for name in directories
                if name not in {"local", "__pycache__"} and not (Path(root) / name).is_symlink()
            )
            for name in sorted(filenames):
                path = Path(root) / name
                relative = path.relative_to(PACKAGE)
                if not path.is_symlink() and (
                    path.suffix in {".py", ".json", ".md", ".sh"} or path.name == ".gitignore"
                ):
                    archive.add(path, arcname=str(Path("data_collection_pcl") / relative), recursive=False)
                    manifest["files"][relative.as_posix()] = {
                        "bytes": path.stat().st_size,
                        "sha256": digest(path),
                    }
        encoded = (json.dumps(manifest, sort_keys=True, indent=2) + "\n").encode()
        entry = tarfile.TarInfo("data_collection_pcl/MANIFEST.json")
        entry.size = len(encoded)
        entry.mode = 0o644
        archive.addfile(entry, io.BytesIO(encoded))
    print(destination)


def main() -> None:
    parser = argparse.ArgumentParser(description="Pengcheng A42 isolated robot atomic-action integration")
    commands = parser.add_subparsers(dest="command", required=True)
    setup = commands.add_parser("configure", help="Create ignored local dependency links")
    for name in ("project", "source-root", "recording", "isaacsim", "python-env", "output"):
        setup.add_argument("--" + name, type=Path, required=True)
    setup.add_argument("--port", type=int, default=19142)
    check = commands.add_parser("check", help="Read-only files/hash preflight; no physics")
    check.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    check.add_argument("--backend", choices=sorted(PROFILES), default="cart")
    inventory = commands.add_parser(
        "inventory", help="Read-only inventory of local robot prerequisites"
    )
    inventory.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    legacy_setup = commands.add_parser(
        "configure-legacy", help="Link policy packages and OmniGibson Python"
    )
    legacy_setup.add_argument("--runtime", type=Path, required=True)
    legacy_setup.add_argument("--og-python-env", type=Path, required=True)
    quanta_setup = commands.add_parser(
        "configure-quanta", help="Link optional Quanta controller and asset"
    )
    quanta_setup.add_argument("--candidate", type=Path, required=True)
    start = commands.add_parser("serve", help="Run real Isaac backend on the main thread")
    start.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    start.add_argument("--run-name", required=True)
    start.add_argument("--max-runtime-seconds", type=int, default=1800)
    start.add_argument("--backend", choices=sorted(PROFILES | {"team"}), default="cart")
    variants = start.add_mutually_exclusive_group()
    variants.add_argument("--contact-pick", action="store_true")
    variants.add_argument("--scene-pick", action="store_true")
    test = commands.add_parser("demo", help="Submit one measured forward Action through Core")
    test.add_argument("--url", default="http://127.0.0.1:19142")
    test.add_argument("--distance", type=float, default=0.25)
    test.add_argument("--output", type=Path, required=True)
    export = commands.add_parser("package", help="Export code-only tar.gz with no local links")
    export.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "configure":
        targets = {
            name: getattr(args, name)
            for name in ("project", "source_root", "recording", "isaacsim", "python_env")
        }
        print(configure(targets, args.output, args.port))
    elif args.command == "check":
        print(json.dumps(Config.load(args.config).preflight(args.backend), indent=2))
    elif args.command == "configure-quanta":
        print(configure_quanta(args.candidate))
    elif args.command == "configure-legacy":
        print(configure_legacy(args.runtime, args.og_python_env))
    elif args.command == "inventory":
        config = Config.load(args.config)
        rows = []
        for profile in sorted(PROFILES):
            try:
                config.preflight(profile)
                rows.append(
                    {
                        "profile": profile,
                        "inputs_available": True,
                        "native_motion_validated_by_preflight": False,
                    }
                )
            except (ValueError, OSError) as error:
                rows.append({"profile": profile, "inputs_available": False, "error": str(error)})
        print(
            json.dumps(
                {
                    "robots": rows,
                    "A42_arm_aliases": "franka_left/right are UR5eRobot in migrated_configuration.json",
                },
                indent=2,
            )
        )
    elif args.command == "serve":
        serve(Config.load(args.config), args.run_name, args.max_runtime_seconds, args.backend,
              contact_pick=args.contact_pick, scene_pick=args.scene_pick, config_path=args.config)
    elif args.command == "demo":
        asyncio.run(demo(args.url, args.distance, args.output))
    elif args.command == "package":
        package(args.output)
