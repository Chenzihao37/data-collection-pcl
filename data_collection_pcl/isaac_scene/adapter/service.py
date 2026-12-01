"""Durable, single-owner executor; transport stays in node.py, USD stays in worker.py.

Trusted single-user local deployment, not an OS sandbox. SQLite records public IDs;
private jobs contain actual paths and logs. Only uniquely marked job processes may
be cancelled. A per-workspace owner lock prevents competing providers.
"""
import asyncio
import base64
import contextlib
import fcntl
import hashlib
import json
import os
import shutil
import sqlite3
import sys
import time
import uuid
from pathlib import Path

from artifact_store import MANIFEST, artifact_root, publish_artifact, read_scene
from catalog import Catalog
from contact_workcell import command as contact_command
from contracts import output_schema, validate
from demo_presets import (
    ASSET_SEARCHES,
    factory_layout,
    preset_catalog,
    resolve_appearance,
    select_floor_asset,
)
from demo_video import prepare_video
from forge_tool import (
    ToolAccepted,
    ToolControlResponse,
    ToolEndpointError,
    ToolError,
    ToolEvent,
    ToolExecutionStatus,
    ToolResult,
    ToolResultResponse,
)
from jsonschema import Draft202012Validator
from lifecycle import JOB_MARKER, JobProcesses
from real2sim import ASSET_PREFIX, GPU_OPERATIONS, TOOLS as REAL2SIM_TOOLS, InputError, resolve_inputs
from room_plan import room_plan
from room_variants import sample as sample_appearance
from scene_scale import SceneScaleError, normalize_layout
from train_franka import FILES as TRAINING_FILES
from train_franka import command as training_command
from workcell_variants import check_layout as check_variant_layout
from workcell_variants import sample as sample_workcell


def dump(path, data):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(data, stream, ensure_ascii=False, indent=2, allow_nan=False)


def error(code):
    return ToolError(code=code, message=code.replace("_", " ").lower(), retryable=False)


def worker_environment(environ=None, *, frozen=None):
    """Allowlist child environment; preserve ownership, restore external libraries."""
    environ = os.environ if environ is None else environ
    frozen = getattr(sys, "frozen", False) if frozen is None else frozen
    env = {k: environ[k] for k in ("PATH", "HOME", "LANG", "LC_ALL",
                                  "PAOS_RUNTIME_INSTANCE_ID") if k in environ}
    library_path = environ.get("LD_LIBRARY_PATH_ORIG" if frozen else "LD_LIBRARY_PATH", "")
    if library_path:
        env["LD_LIBRARY_PATH"] = library_path
    return env


def deliver_files(directory, target, names):
    target.mkdir(parents=True, exist_ok=True, mode=0o700)
    return {name: str(shutil.copyfile(directory / name, target / name))
            for name in names if (directory / name).is_file()}


REAL2SIM_OPERATIONS = {*REAL2SIM_TOOLS, "asset_texture"}
GPU_ACTIONS = {"photo_match", "scene_render", "demo_export_video", "train_franka", "contact_workcell", *GPU_OPERATIONS}
NO_CRASH_UPLOAD = {"OMNI_CRASHREPORTER_ENABLED": "0", "OMNI_CRASHREPORTER_SKIPOLDDUMPUPLOAD": "1",
                   "OMNI_CRASHREPORTER_URL": ""}


class SceneService:
    def __init__(self, config_path):
        self.config_path = Path(config_path).resolve()
        self.config = json.loads(self.config_path.read_text())
        self.root = Path(self.config["work_root"]).resolve()
        self.scene_artifacts = artifact_root(self.config, "scene")
        self.recording_artifacts = artifact_root(self.config, "recording")
        self.root.mkdir(parents=True, exist_ok=True, mode=0o700)
        self.owner = (self.root / "owner.lock").open("a+")
        try:
            fcntl.flock(self.owner, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except Exception:
            self.owner.close()
            raise
        self.db = sqlite3.connect(self.root / "ledger.sqlite")
        self.db.row_factory = sqlite3.Row
        self.db.executescript("""
          CREATE TABLE IF NOT EXISTS jobs (id TEXT PRIMARY KEY, invocation TEXT UNIQUE,
            attempt TEXT, fingerprint TEXT, operation TEXT, phase TEXT, output TEXT, error TEXT);
          CREATE TABLE IF NOT EXISTS scenes (id TEXT PRIMARY KEY, parent TEXT, layout TEXT, job TEXT);
          CREATE TABLE IF NOT EXISTS artifacts (id TEXT PRIMARY KEY, job TEXT, name TEXT, role TEXT, size INT, sha TEXT);
          CREATE TABLE IF NOT EXISTS appearance_draws (job TEXT PRIMARY KEY, template TEXT, family TEXT, recipe TEXT);
          CREATE TABLE IF NOT EXISTS real2sim_assets (id TEXT PRIMARY KEY, job TEXT NOT NULL, asset TEXT NOT NULL);
        """)
        # Never rerun an interrupted job implicitly. Old provider instance cannot
        # attest that a previous side effect completed; reconcile as unknown.
        self.db.execute("UPDATE jobs SET phase='unknown', error='OUTCOME_UNKNOWN' WHERE phase IN ('accepted','running','stopping')")
        self.db.commit()
        self.tasks = {}
        self.cancelled = set()
        self.pending_cleanup = {}
        self.slots = asyncio.Semaphore(2)
        self.assets = self.config["assets"]
        self.catalog = Catalog(self.config)
        for asset_id, asset in self.assets.items():
            validate("scene_build", {"layout": {"entities": [{"id": "object", "asset_id": asset_id,
                "position_m": [0, 0, 0], "yaw_deg": 0, "support_id": "floor"}],
                "floor_size_m": [4, 4], "camera": {"position_m": [3, -4, 3], "look_at_m": [0, 0, 1], "focal_length_mm": 28}}})
            if not Path(asset["path"]).is_file():
                raise ValueError("registered asset is unavailable")
        self.restore_scene_artifacts()

    def restore_scene_artifacts(self):
        """Export pre-existing accepted revisions on the producer side."""
        rows = self.db.execute(
            """SELECT id, output FROM jobs WHERE phase='completed' AND operation='scene_validate'
               AND json_extract(output, '$.checks.dependencies')='pass'
               AND json_extract(output, '$.checks.support')='pass' ORDER BY rowid DESC"""
        ).fetchall()
        for row in rows:
            scene_id = json.loads(row["output"])["scene_id"]
            if (self.scene_artifacts / scene_id / MANIFEST).is_file():
                continue
            try:
                self.publish_validated_scene(scene_id, self.root / row["id"])
            except (KeyError, OSError, TypeError, ValueError):
                print(f"Scene {scene_id} needs fresh validation before export", file=sys.stderr, flush=True)

    def publish_validated_scene(self, scene_id, validation_dir):
        revision = self.db.execute(
            """SELECT scenes.job, scenes.layout, jobs.operation, jobs.output
               FROM scenes JOIN jobs ON scenes.job=jobs.id
               WHERE scenes.id=? AND jobs.phase='completed'""", (scene_id,)
        ).fetchone()
        if revision is None:
            raise ValueError("Validated scene has no committed source revision")
        layout = json.loads(revision["layout"])
        if revision["operation"] == "scene_solve" and json.loads(revision["output"])["placement"]["status"] == "pass":
            state = "solved"
        elif revision["operation"] in {"scene_build", "scene_edit", "scene_restyle"} and layout["entities"] == []:
            state = "shell"
        else:
            return
        source = self.root / revision["job"]
        layout_file = source / "layout.json"
        if json.loads(layout_file.read_text(encoding="utf-8")) != layout:
            raise ValueError("Scene layout differs from the committed revision")
        validation = json.loads((validation_dir / "a42-validation.private.json").read_text(encoding="utf-8"))
        if validation.get("scene_id") != scene_id:
            raise ValueError("Validation receipt belongs to a different scene")
        publish_artifact(self.scene_artifacts, scene_id, "scene",
                         {"state": state, "checks": {"dependencies": "pass", "support": "pass"}},
                         {"scene.usda": source / "scene.usda", "layout.json": layout_file},
                         expected_hashes={"scene.usda": validation["usd_sha256"]})

    def check_identity(self, op, arguments, key):
        fingerprint = hashlib.sha256(json.dumps([op, arguments], sort_keys=True, allow_nan=False).encode()).hexdigest()
        old = self.db.execute("SELECT * FROM jobs WHERE invocation=?", (key.invocation_id,)).fetchone()
        if old and (old["attempt"] != key.attempt_id or old["fingerprint"] != fingerprint):
            raise ToolEndpointError(error("INVOCATION_CONFLICT"))
        return fingerprint, old

    def row(self, key):
        row = self.db.execute("SELECT * FROM jobs WHERE invocation=? AND attempt=?",
                              (key.invocation_id, key.attempt_id)).fetchone()
        if not row:
            raise ToolEndpointError(error("INVOCATION_NOT_FOUND"))
        return row

    def scene(self, scene_id):
        row = self.db.execute("SELECT * FROM scenes WHERE id=?", (scene_id,)).fetchone()
        if not row:
            raise ValueError("SCENE_NOT_FOUND")
        return row

    def validate_request(self, op, arguments):
        validate(op, arguments)
        if "scene_id" in arguments and op != "demo_export_video":
            self.scene(arguments["scene_id"])
        if "layout" in arguments:
            layout, factor = normalize_layout(arguments["layout"])
            if factor is not None:
                validate(op, {**arguments, "layout": layout})
            if "variant" in layout:
                check_variant_layout(self.config, self.catalog, layout)
            entities = layout["entities"]
            if not entities and not ("rooms" in layout or "walls" in layout):
                raise ValueError("A scene needs entities, outer walls or a room plan")
            room_plan(layout)
            ids = [e["id"] for e in entities]
            robot_ids = [robot["id"] for robot in layout.get("robots", [])]
            all_ids = [*ids, *robot_ids, "floor"]
            if len(all_ids) != len(set(all_ids)):
                raise ValueError("DUPLICATE_OBJECT_ID")
            for robot in layout.get("robots", []):
                if any(abs(xy) >= size / 2 for xy, size in zip(robot["spawn_xy_m"], layout["floor_size_m"], strict=True)):
                    raise ValueError(f"Robot {robot['id']} must start inside the scene floor")
            calibrated = set().union(*(self.config.get(key, ()) for key in
                                      ("a42_pick_assets", "a42_r1pro_assets", "a42_quanta_assets",
                                       "a42_contact_assets")))
            for entity in entities:
                asset = self.catalog.resolve(entity["asset_id"])
                if asset["source"] != "operator_registry" and not asset["placement_supported"]:
                    raise ValueError("UNSUPPORTED_MOUNT_MODE")
                if entity["asset_id"] in calibrated and entity.get("asset_scale", 1.) != 1.:
                    raise SceneScaleError("Calibrated manipulation assets must keep their registered dimensions")
            parents = {e["id"]: e["support_id"] for e in entities}
            for row in entities:
                container = row.get("initial_container_id")
                if container is not None and (container == row["id"] or container not in parents
                                              or row["support_id"] not in {container, parents[container]}):
                    raise ValueError(f"Invalid initial container for {row['id']}")
            for entity in ids:
                seen = set()
                while entity != "floor":
                    if entity not in parents or entity in seen:
                        raise ValueError("INVALID_SUPPORT_GRAPH")
                    seen.add(entity)
                    entity = parents[entity]
            camera = arguments["layout"]["camera"]
            if camera["position_m"] == camera["look_at_m"]:
                raise ValueError("INVALID_CAMERA")
        if op == "scene_solve":
            layout = json.loads(self.scene(arguments["scene_id"])["layout"])
            if not layout["entities"] or set(arguments.get("entity_ids", [])) - {e["id"] for e in layout["entities"]}:
                raise ValueError("INVALID_SOLVE_SELECTION")
            for entity in layout["entities"]:
                if not self.catalog.resolve(entity["asset_id"])["placement_supported"]:
                    raise ValueError("UNSUPPORTED_MOUNT_MODE")

    def query(self, op, arguments):
        self.validate_request(op, arguments)
        if op == "sample_workcell":
            recent = self.db.execute(
                """SELECT scenes.layout FROM scenes JOIN jobs ON scenes.job=jobs.id
                   WHERE jobs.operation='scene_build' AND jobs.phase='completed'
                     AND json_extract(scenes.layout, '$.variant.task')=?
                   ORDER BY scenes.rowid DESC LIMIT 1""",
                (arguments["task"],),
            ).fetchone()
            return sample_workcell(self.config, self.catalog, arguments, json.loads(recent[0]) if recent else None)
        if op == "asset_search":
            return self.catalog.search(arguments)
        if op == "demo_presets":
            return preset_catalog(self.config["a42_demo"])
        if op == "demo_factory_layout":
            _, wall, floor = resolve_appearance(self.config["a42_demo"], arguments)
            selected = {}
            for role, filters in ASSET_SEARCHES.items():
                found = self.catalog.search({**filters, "source": "synthesis", "limit": 8})
                selected[role] = select_floor_asset(found["assets"], role)
            return {"layout": factory_layout(selected, with_walls=True),
                    "wall_preset": wall, "floor_preset": floor}
        if op == "scene_inspect":
            row = self.scene(arguments["scene_id"])
            directory = self.root / row["job"]
            result = {"scene_id": row["id"], "parent_scene_id": row["parent"],
                      "layout": json.loads(row["layout"]),
                      "pending_ids": json.loads((directory / "pending.json").read_text()),
                      "delivery_scope": "review_scene"}
            bounds_path = directory / "entity-bounds.json"
            if bounds_path.is_file():
                result["entity_bounds_m"] = json.loads(bounds_path.read_text())
            draw = self.db.execute("SELECT recipe FROM appearance_draws WHERE job=?", (row["job"],)).fetchone()
            if draw:
                result["appearance_variant"] = json.loads(draw["recipe"])
            return result
        row = self.db.execute("SELECT * FROM artifacts WHERE id=?", (arguments["artifact_id"],)).fetchone()
        if not row:
            raise ValueError("ARTIFACT_NOT_FOUND")
        offset, length = arguments.get("offset", 0), arguments.get("length", 32768)
        with (self.root / row["job"] / row["name"]).open("rb") as stream:
            stream.seek(offset)
            data = stream.read(length)
        return {"artifact_id": row["id"], "offset": offset, "total_bytes": row["size"],
                "eof": offset + len(data) >= row["size"], "base64": base64.b64encode(data).decode()}

    async def drawer_route(self, arguments):
        self.validate_request("quanta_drawer_route", arguments)
        async with self.slots:
            worker = await asyncio.create_subprocess_exec(
                self.config["isaac_python"], str(Path(__file__).with_name("drawer_route_query.py")),
                str(self.config_path), env=worker_environment(), stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE,
            )
            try:
                stdout, stderr = await asyncio.wait_for(worker.communicate(json.dumps(arguments).encode()), 15)
            finally:
                if worker.returncode is None:
                    with contextlib.suppress(ProcessLookupError):
                        worker.kill()
                    await worker.wait()
            if worker.returncode:
                print(stderr.decode(errors="replace")[-2500:], file=sys.stderr, flush=True)
                raise RuntimeError("Quanta route geometry worker failed")
            return json.loads(stdout)

    async def start(self, op, request, context, events):
        if self.pending_cleanup:
            raise ToolEndpointError(error("PROCESS_CLEANUP_REQUIRED"))
        photo = self.config.get("photo_runtime")
        if op == "photo_match" and photo is None:
            raise ToolEndpointError(error("PHOTO_WORKSPACE_NOT_CONFIGURED"))
        real2sim = self.config.get("real2sim")
        if op in REAL2SIM_OPERATIONS and real2sim is None:
            raise ToolEndpointError(error("REAL2SIM_WORKSPACE_NOT_CONFIGURED"))
        try:
            self.validate_request(op, request.arguments)
            source = None
            video = None
            if op == "demo_export_video":
                _, scene_sha, layout = read_scene(self.scene_artifacts, request.arguments["scene_id"])
                video = prepare_video(request.arguments, self.config["a42_demo"],
                                      self.recording_artifacts, layout, scene_sha=scene_sha)
            elif "scene_id" in request.arguments:
                source = self.scene(request.arguments["scene_id"])
            if op == "photo_match":
                uploads = Path(photo["uploads"])
                image = (uploads / request.arguments["image"]).resolve(strict=True)
                if image.parent != uploads or not image.is_file() or not 8 <= image.stat().st_size <= 32 * 1024**2:
                    raise ValueError("Invalid uploaded image")
        except SceneScaleError as exc:
            raise ToolEndpointError(ToolError(code="INCOMPATIBLE_SCENE_SCALE", message=str(exc), retryable=False)) from None
        except Exception:
            raise ToolEndpointError(error("INVALID_ARGUMENTS")) from None
        fingerprint, old = self.check_identity(op, request.arguments, context.execution_key)
        if old:
            return ToolAccepted(details={"job_id": old["id"], "reused": True})
        if op in REAL2SIM_OPERATIONS:
            try:
                files = resolve_inputs(op, request.arguments, real2sim, self.db, self.root)
            except InputError as exc:
                raise ToolEndpointError(error(str(exc))) from None
            except (OSError, KeyError, ValueError):
                raise ToolEndpointError(error("REAL2SIM_INPUT_UNAVAILABLE")) from None
        if len(self.tasks) >= 8:
            raise ToolEndpointError(error("QUEUE_FULL"))
        if op == "scene_restyle":
            family = request.arguments["family"]
            prior = self.db.execute("SELECT template FROM appearance_draws WHERE job=?", (source["job"],)).fetchone()
            if prior:
                source = self.scene(prior["template"])
            previous = self.db.execute(
                """SELECT recipe FROM appearance_draws JOIN jobs ON appearance_draws.job=jobs.id
                   WHERE template=? AND family=? AND jobs.phase IN ('accepted','running','completed')
                   ORDER BY appearance_draws.rowid DESC LIMIT 1""", (source["id"], family)
            ).fetchone()
            layout = json.loads(source["layout"])
            if family == "industrial" and not ("rooms" in layout or "walls" in layout):
                raise ToolEndpointError(error("SCENE_HAS_NO_WALLS"))
            revised, recipe = sample_appearance(layout, source["id"], family,
                                                request.arguments.get("seed"), json.loads(previous[0]) if previous else None)
        job = uuid.uuid4().hex
        directory = self.root / job
        directory.mkdir(mode=0o700)
        data = {"operation": op, "arguments": request.arguments, "job_dir": str(directory)}
        if op == "photo_match":
            data["photo"] = str(shutil.copyfile(image, directory / f"reference{image.suffix}"))
            if real2sim:
                with Path(data["photo"]).open("rb") as image_copy:
                    data["photo_sha256"] = hashlib.file_digest(image_copy, "sha256").hexdigest()
        if op in REAL2SIM_OPERATIONS:
            data["real2sim_files"] = files
        if video is not None:
            data["video"] = video
        if source is not None:
            data["source_dir"] = str(self.root / source["job"])
        if op == "scene_restyle":
            data.update(restyled_layout=revised, appearance_variant=recipe)
        dump(directory / "request.json", data)
        self.db.execute("INSERT INTO jobs VALUES (?,?,?,?,?,'accepted',NULL,NULL)",
                        (job, context.invocation_id, context.attempt_id, fingerprint, op))
        if op == "scene_restyle":
            self.db.execute("INSERT INTO appearance_draws VALUES (?,?,?,?)",
                            (job, source["id"], family, json.dumps(recipe, ensure_ascii=False)))
        self.db.commit()
        task = asyncio.create_task(self.run(job, op, context, events))
        self.tasks[job] = task
        task.add_done_callback(lambda _: self.tasks.pop(job, None))
        return ToolAccepted(details={"job_id": job})

    def set_phase(self, job, phase, output=None, code=None):
        self.db.execute("UPDATE jobs SET phase=?, output=?, error=? WHERE id=?",
                        (phase, json.dumps(output) if output is not None else None, code, job))
        self.db.commit()

    async def run(self, job, op, context, events):
        directory = self.root / job
        process = None
        gpu = None
        processes = JobProcesses(job)
        phase, code, outputs = "failed", "EXECUTION_FAILED", None
        result = None
        max_seconds = 2400 if op == "train_franka" else min(900, int(self.config.get("job_timeout_s", 600)))
        deadline = time.monotonic() + max_seconds
        if context.deadline_ms is not None:
            deadline = min(deadline, time.monotonic() + context.deadline_ms / 1000 - time.time())
        try:
            # Queue waiting counts toward the deadline and remains cancellable.
            while self.slots.locked():
                await self.checkpoint(job, deadline)
            async with self.slots:
                await self.checkpoint(job, deadline, delay=0)
                if op in GPU_ACTIONS:
                    gpu = Path(self.config["gpu_lock"]).open("a+")
                    while True:
                        try:
                            fcntl.flock(gpu, fcntl.LOCK_EX | fcntl.LOCK_NB)
                            break
                        except BlockingIOError:
                            await self.checkpoint(job, deadline)
                self.set_phase(job, "running")
                await events.emit(ToolEvent(type="progress", data={"stage": "executing"}))
                argv = [self.config["isaac_python"], str(Path(__file__).with_name("worker.py")),
                        "--config", str(self.config_path), "--request", str(directory / "request.json")]
                if op == "demo_export_video":
                    argv = [sys.executable, "-B", str(Path(__file__).with_name("demo_video.py")),
                            str(directory / "request.json")]
                # Do not pass provider routing, proxy or credentials into Isaac.
                env = worker_environment()
                env.update({"PYTHONNOUSERSITE": "1", "CUDA_VISIBLE_DEVICES": str(self.config.get("gpu_index", 0)),
                            JOB_MARKER: job})
                if self.config.get("real2sim"):
                    env.update(NO_CRASH_UPLOAD)
                if op in REAL2SIM_OPERATIONS:
                    runtime = self.config["real2sim"]
                    argv = [runtime["geometry_python"], "-B", str(Path(__file__).with_name("real2sim_worker.py")),
                            "--config", str(self.config_path), "--request", str(directory / "request.json")]
                    env.update(OMP_NUM_THREADS="2", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="2")
                photo = self.config.get("photo_runtime")
                if op == "photo_match":
                    source = Path(__file__).resolve().parents[1]
                    root = Path(photo["root"])
                    argv = [photo["python"], "-B", str(source / "acdc/forge_photo.py"), "--config",
                            str(self.config_path), "--request", str(directory / "request.json")]
                    env.update(PYTHONPATH=os.pathsep.join(filter(None, (
                        str(source / "adapter"), str(source / "a42_adapter"), photo["source"], photo["extra_imports"],
                    ))), TORCH_HOME=str(root / "cache/torch"), HF_HOME=str(root / "cache/huggingface"),
                        XDG_CACHE_HOME=str(root / "cache"), TMPDIR=str(root / "tmp"),
                        OMP_NUM_THREADS="4", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
                    if photo["library_path"]:
                        env["LD_LIBRARY_PATH"] = os.pathsep.join(filter(None, (
                            photo["library_path"], env.get("LD_LIBRARY_PATH"),
                        )))
                if op == "scene_render" and photo:
                    source = Path(__file__).resolve().parents[1]
                    request = json.loads((directory / "request.json").read_text())
                    layout = json.loads((Path(request["source_dir"]) / "layout.json").read_text())
                    if any(self.catalog.resolve(item["asset_id"])["provenance"]["license_status"]
                           == "BEHAVIOR-1K dataset license" for item in layout["entities"]):
                        og_env = Path(photo["og_python_env"])
                        argv = ["bash", str(Path(photo["isaacsim"]) / "python.sh"), "-B",
                                str(source / "acdc/photo_preview.py"), "--config", str(self.config_path),
                                "--request", str(directory / "request.json")]
                        env.update(PYTHONPATH=str(source), PYTHONEXE=str(og_env / "bin/python"),
                                   CONDA_PREFIX=str(og_env), ISAAC_SIM_ROOT=photo["isaacsim"],
                                   OMNIGIBSON_HEADLESS="1", TORCH_COMPILE_DISABLE="1",
                                   GIT_PYTHON_REFRESH="quiet",
                                   PATH=os.pathsep.join((str(og_env / "bin"), env.get("PATH", "/usr/bin:/bin"))))
                if op == "train_franka":
                    argv, training_env = training_command(directory, self.config["a42_learning"])
                    env.update(training_env)
                if op == "contact_workcell":
                    parameters = json.loads((directory / "request.json").read_text())["arguments"]
                    argv, native_env = contact_command(directory, parameters)
                    env.update(native_env)
                leases = (self.owner.fileno(),) + ((gpu.fileno(),) if gpu else ())
                env["ISAAC_SCENE_LEASE_FDS"] = ",".join(map(str, leases))
                with (directory / "worker.log").open("xb") as log:
                    process = await asyncio.create_subprocess_exec(*argv, cwd=directory, env=env,
                        stdout=log, stderr=asyncio.subprocess.STDOUT, start_new_session=True, pass_fds=leases)
                    dump(directory / "process.json", {"pid": process.pid, "created_at": time.time()})
                    while process.returncode is None:
                        await self.checkpoint(job, deadline)
                    await process.wait()
                await self.checkpoint(job, deadline, delay=0)
                if process.returncode != 0:
                    raise RuntimeError("worker failed; see private job log")
                result = json.loads((directory / "result.json").read_text())
                if op in REAL2SIM_OPERATIONS and "error" in result:
                    phase, code = "failed", result["error"]
                else:
                    phase, code = "completed", None
        except asyncio.CancelledError:
            phase, code = "cancelled", None
        except TimeoutError:
            phase, code = "failed", "JOB_DEADLINE_EXCEEDED"
        except Exception:
            import traceback
            (directory / "adapter-error.log").write_text(traceback.format_exc())
        finally:
            cleanup_ok = False
            try:
                # Renderers can start detached helpers in another process group.
                # The per-job marker, not executable names, proves ownership.
                remaining = await processes.terminate()
                cleanup_ok = not remaining
                if cleanup_ok and process is not None:
                    await asyncio.wait_for(process.wait(), 1)
                dump(directory / "cleanup.private.json", {"status": "pass" if cleanup_ok else "fail",
                     "observed": list(processes.observed.values()), "remaining": remaining})
            except Exception:
                import traceback
                (directory / "cleanup-error.log").write_text(traceback.format_exc())
                cleanup_ok = False
            if gpu and cleanup_ok:
                gpu.close()
            if not cleanup_ok:
                self.pending_cleanup[job] = (gpu, processes)
            if job in self.cancelled:
                phase, code, outputs = "cancelled", None, None
            if not cleanup_ok:
                phase, code, outputs = "failed", "PROCESS_CLEANUP_FAILED", None
            if phase == "completed":
                try:
                    outputs = self.publish(job, op, result)
                except Exception:
                    import traceback
                    (directory / "publication-error.log").write_text(traceback.format_exc())
                    self.db.rollback()
                    phase, code, outputs = "failed", "RESULT_PUBLICATION_FAILED", None
            self.set_phase(job, phase, outputs if phase == "completed" else None, code)
            self.cancelled.discard(job)
            event = {"completed": "executor_completed", "failed": "executor_failed", "cancelled": "cancelled"}[phase]
            with contextlib.suppress(Exception):
                await events.emit(ToolEvent(type=event, data={"job_id": job}))

    def publish(self, job, op, result):
        """Commit identities, artifacts and result together, without yielding."""
        directory = self.root / job
        if op in REAL2SIM_OPERATIONS:
            return self.publish_real2sim(job, op, directory, result)
        scene_id = result.get("scene_id") or uuid.uuid4().hex
        if op in {"scene_build", "scene_edit", "scene_restyle", "scene_solve"}:
            request = json.loads((directory / "request.json").read_text())["arguments"]
            self.db.execute("INSERT INTO scenes VALUES (?,?,?,?)", (scene_id, request.get("scene_id"),
                (directory / "layout.json").read_text(), job))
        artifacts = []
        # Neither USD nor detailed dependency/renderer reports are public.
        entries = [("image.png", "image"), ("summary.json", "summary")]
        if op == "photo_match":
            entries = [("match-preview.png", "image"), ("summary.json", "summary")]
        if op == "demo_export_video":
            entries.append(("video/quanta.mp4", "video"))
        if op == "train_franka":
            entries = [(name, role) for role, name in TRAINING_FILES.items()]
        if op == "contact_workcell":
            entries = [("result.json", "summary"), ("trace.npz", "trace")]
        for name, role in entries:
            path = directory / name
            if path.is_file():
                artifacts.append(self.record_artifact(job, directory, name, role))
        outputs = {"scene_id": scene_id, "artifacts": artifacts, "delivery_scope": "review_scene"}
        if op in {"photo_match", "scene_render"} and (photo := self.config.get("photo_runtime")):
            destination = Path(photo["results"]) / job
            if op == "photo_match":
                delivered = deliver_files(directory, destination, ["summary.json", "match-preview.png"])
                if self.config.get("real2sim"):
                    self.publish_photo_masks(job, directory, result["objects"])
                outputs = {**result, "artifacts": artifacts, "report_path": delivered["summary.json"],
                           "preview_path": delivered.get("match-preview.png")}
            else:
                delivered = deliver_files(directory, destination, ["image.png"])
                outputs["preview_path"] = delivered["image.png"]
        if op == "scene_validate":
            outputs["checks"] = result["checks"]
            if outputs["checks"]["dependencies"] == outputs["checks"]["support"] == "pass":
                self.publish_validated_scene(scene_id, directory)
        if op == "scene_solve":
            outputs["placement"] = result["placement"]
        if op == "scene_restyle":
            outputs["appearance_variant"] = result["appearance_variant"]
        if op == "demo_export_video":
            outputs = {**result, "artifacts": artifacts, "video_path": str(directory / "video/quanta.mp4")}
        if op == "train_franka":
            outputs = {**result, "artifacts": artifacts,
                       **{f"{role}_path": str(directory / name) for role, name in TRAINING_FILES.items()}}
        if op == "contact_workcell":
            outputs = {"run_id": job, "artifacts": artifacts,
                       **{key: result[key] for key in ("robot", "task", "passed")},
                       "measurements": {key: value for key, value in result.items()
                                        if key not in {"robot", "task", "passed"}}}
        Draft202012Validator(output_schema(op)).validate(outputs)
        return outputs

    def record_artifact(self, job, directory, name, role):
        path = (directory / name).resolve(strict=True)
        if not path.is_relative_to(directory) or not path.is_file():
            raise ValueError("Artifact escapes its job directory")
        with path.open("rb") as content:
            digest = hashlib.file_digest(content, "sha256").hexdigest()
        item = {"artifact_id": uuid.uuid4().hex, "role": role, "size_bytes": path.stat().st_size, "sha256": digest}
        self.db.execute("INSERT INTO artifacts VALUES (?,?,?,?,?,?)", (item["artifact_id"], job,
                        name, role, item["size_bytes"], digest))
        return item

    def publish_photo_masks(self, job, directory, objects):
        masks = json.loads((directory / "acdc_output/pcl_masks.json").read_text())["objects"]
        by_label = {row["label"]: row["mask"] for row in masks}
        for item in objects:
            mask = by_label[item["label"]]
            if Path(mask).name != mask:
                raise ValueError("Invalid mask filename")
            artifact = self.record_artifact(job, directory, f"acdc_output/{mask}", "segment_mask")
            item["mask_artifact_id"] = artifact["artifact_id"]

    def publish_real2sim(self, job, op, directory, result):
        files = result["file_roles"]
        artifacts = [{**self.record_artifact(job, directory, name, role), "name": name,
                      "path": str(directory / name)} for name, role in files.items()]
        outputs = {key: value for key, value in result.items() if key != "file_roles"}
        outputs["artifacts"] = artifacts
        if op == "asset_register":
            asset_id = ASSET_PREFIX + job
            receipt = json.loads((directory / "receipt.json").read_text())
            metrics = receipt["metrics"]
            source = Path(metrics["usd_path"]).resolve(strict=True)
            if not source.is_relative_to(self.root):
                raise ValueError("Converted asset escapes the registry workspace")
            asset = {"path": str(source), "label": result["label"], "tags": metrics["tags"],
                     "support_mode": result["support_mode"], "metadata": {"size_m": result["size_m"], "bottom_z_m": 0.},
                     "provenance": {"source_asset_id": metrics["conversion_run_id"],
                                    "license_status": "operator_supplied_or_generated",
                                    "allowed_use_scope": "operator_local_review",
                                    "attribution": "Real2Sim conversion receipt " + metrics["conversion_run_id"]}}
            self.db.execute("INSERT INTO real2sim_assets VALUES (?,?,?)", (asset_id, job, json.dumps(asset)))
            outputs["asset_id"] = asset_id
        Draft202012Validator(output_schema(op)).validate(outputs)
        return outputs

    async def checkpoint(self, job, deadline, delay=.1):
        if job in self.cancelled:
            raise asyncio.CancelledError
        if time.monotonic() >= deadline:
            raise TimeoutError
        await asyncio.sleep(delay)

    async def close(self):
        self.cancelled.update(self.tasks)
        if self.tasks:
            await asyncio.gather(*list(self.tasks.values()), return_exceptions=True)
        for job, (lease, processes) in list(self.pending_cleanup.items()):
            if not await processes.terminate():
                if lease:
                    lease.close()
                self.pending_cleanup.pop(job)
        if self.pending_cleanup:
            raise RuntimeError("owned processes remain; operator cleanup required")
        self.db.close()
        self.owner.close()


class Operation:
    def __init__(self, service, name):
        self.service, self.name = service, name

    async def query(self, request, context):
        try:
            if self.name == "quanta_drawer_route":
                outputs = await self.service.drawer_route(request.arguments)
            else:
                outputs = self.service.query(self.name, request.arguments)
            Draft202012Validator(output_schema(self.name)).validate(outputs)
            return ToolResult(status="succeeded", outputs=outputs)
        except (RuntimeError, TimeoutError):
            if self.name == "quanta_drawer_route":
                return ToolResult(status="failed", error=error("QUANTA_ROUTE_QUERY_FAILED"))
            return ToolResult(status="failed", error=error("INVALID_ARGUMENTS"))
        except Exception:
            return ToolResult(status="failed", error=error("INVALID_ARGUMENTS"))

    async def start(self, request, context, events):
        return await self.service.start(self.name, request, context, events)

    async def cancel(self, key, reason=None):
        row = self.service.row(key)
        if row["phase"] not in {"accepted", "running", "stopping"}:
            return ToolControlResponse(command="cancel", status="terminal")
        self.service.cancelled.add(row["id"])
        self.service.set_phase(row["id"], "stopping")
        return ToolControlResponse(command="cancel", status="accepted")

    async def status(self, key):
        row = self.service.row(key)
        return ToolExecutionStatus(phase=row["phase"], error=error(row["error"]) if row["error"] else None)

    async def result(self, key):
        row = self.service.row(key)
        if row["phase"] in {"accepted", "running", "stopping"}:
            return ToolResultResponse(status="pending")
        status = "succeeded" if row["phase"] == "completed" else row["phase"]
        return ToolResultResponse(status="available", result=ToolResult(status=status,
            outputs=json.loads(row["output"]) if row["output"] else {}, error=error(row["error"]) if row["error"] else None))
