"""Single-world Quanta CAD pick/place adapter with explicit fixture semantics.

The original controller is loaded from the linked tree. Only the clear-rack
approach is adapted in a local subclass, matching the bounded A42 pickup probe.
"""

from __future__ import annotations

import importlib
import importlib.util
import json
import math
import sys
import threading
from pathlib import Path
from typing import Any, Callable

from .config import Config, digest, write_json
from .contracts import PICK, PLACE


class IsaacQuantaBackend:
    """One Quanta and one empty tray fixture; no full A42 assembly claim."""

    def __init__(self, config: Config, output: Path, *, generated=False):
        self.config, self.output = config, output
        self.owner = threading.get_ident()
        self.app = self.q = self.world = self.tray = self.trace = None
        self.initialized = False
        self.checkpoint: Callable | None = None
        self.steps = 0
        self.action_start = 0
        self.action_step_limit = 60000
        self.checkpoint_interval = 1
        self.recovery_required = False
        self.report = config.quanta_generated_preflight() if generated else config.preflight("quanta")
        self.report.update(
            scope="Original CAD Quanta, isolated empty tray fixture, measured-TCP assisted pick/place",
            assembly_executed=False,
            full_workflow_tested=False,
            contact_grasp_validated=False,
            payload_dynamics_validated=False,
        )

    def _owner(self) -> None:
        if threading.get_ident() != self.owner:
            raise RuntimeError("Only the simulator owner thread may access physics")

    def start_app(self) -> None:
        self._owner()
        from isaacsim import SimulationApp

        self.app = SimulationApp(
            {
                "headless": True,
                "renderer": "RaytracedLighting",
                "create_new_stage": False,
                "disable_viewport_updates": True,
                "limit_cpu_threads": 8,
                "active_gpu": 0,
                "multi_gpu": False,
                "extra_args": [
                    "--portable-root",
                    str(self.output / "kit_runtime"),
                    "--/app/settings/persistent=false",
                ],
            }
        )

    def initialize(self) -> None:
        self.start_app()
        import omni.usd
        from pxr import Sdf, UsdUtils

        sys.path.insert(0, str(self.config.project))
        initial, session = self.config.snapshot_files()
        context = omni.usd.get_context()
        if not context.open_stage(str(initial)):
            raise RuntimeError("Cannot open the linked factory snapshot")
        stage = context.get_stage()
        stage.GetSessionLayer().subLayerPaths = [str(session)]
        stage.SetEditTarget(stage.GetSessionLayer())
        for source in (initial, session):
            _, _, unresolved = UsdUtils.ComputeAllDependencies(Sdf.AssetPath(str(source)))
            if unresolved:
                raise RuntimeError(f"Unresolved factory dependencies: {list(unresolved)}")
        for layer in stage.GetUsedLayers():
            if layer.realPath:
                self.report["source_files"][layer.realPath] = digest(Path(layer.realPath))
        disabled = []
        for path in (
            "/World/env_0/episode_000000/robots",
            "/World/env_0/episode_000000/objects",
            "/World/T1Task",
            "/World/T1Quanta",
            "/World/T1QuantaAssembly",
            "/World/T1QuantaFinished",
            "/World/T1NativeNavigation",
        ):
            prim = stage.GetPrimAtPath(path)
            if prim:
                prim.SetActive(False)
                disabled.append(path)
        graph_paths = [
            str(p.GetPath())
            for p in stage.Traverse()
            if p.GetTypeName().startswith(("OmniGraph", "ActionGraph"))
        ]
        for path in graph_paths:
            prim = stage.GetPrimAtPath(path)
            if prim and prim.IsActive():
                prim.SetActive(False)
        self.report["isolated_mobile_roots"] = disabled
        self.report["fixture"] = {
            "empty_tray_dimensions_m": [0.75, 0.625, 0.012],
            "initial_pose_xyz_m": [3.4, -2.1, 0.75],
            "initial_yaw_rad": 0.0,
            "robot_spawn_xyz_m": [2.15, -2.1, 0.015],
            "robot_spawn_yaw_rad": 0.0,
            "local_handles_m": {"left": [-0.4, 0.266, 0.12], "right": [-0.4, -0.266, 0.12]},
            "scope": "Declared empty tray fixture, not the full five-part A42 carrier",
        }
        self.start_workcell(stage)

    def start_workcell(self, stage: Any) -> None:
        import numpy as np
        from isaacsim.core.api import World
        from pxr import UsdPhysics

        scenes = [p for p in stage.Traverse() if p.IsA(UsdPhysics.Scene)]
        if len(scenes) != 1:
            raise RuntimeError("Quanta requires exactly one physical scene")
        self.world = World(physics_dt=1 / 240, rendering_dt=1 / 240,
                           stage_units_in_meters=1.0, physics_prim_path=str(scenes[0].GetPath()))
        source = self.config.candidate / "scripts/candidate_quanta_atomic.py"
        spec = importlib.util.spec_from_file_location("a42_original_quanta_candidate", source)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        from provenance import TraceRecorder

        backend = self

        class ClearApproachQuanta(module.QuantaAtomic):
            def prepare_rack_pick(self, tray, *, setback_m=0.30, approach_m=0.08):
                return backend._clear_rack(self, tray, approach_m)

        self.tray = self._make_fixture(stage)
        self.initial_tray_pose = None if self.tray is None else np.asarray(self.tray.initial_pose).copy()
        self.q = ClearApproachQuanta(
            self.world,
            self.report,
            self.config.project,
            source_root=str(self.config.source_root),
            step_fn=self._step,
            position=self.report["fixture"]["robot_spawn_xyz_m"],
            yaw=self.report["fixture"]["robot_spawn_yaw_rad"],
            prim_path="/World/A42Integration/Quanta",
            instance_name="a42_quanta_api",
            asset_override=str(self.config.candidate / "assets/quanta_ex001_candidate.usdc"),
            use_authored_supports=True,
            caster_clearance_m=0.0,
            trace=TraceRecorder(self.output / "source_calls.jsonl"),
        )
        self.world.reset()
        self.q.initialize()
        self.initialized = True
        self.trace = (self.output / "quanta_measurements.jsonl").open("x", encoding="utf-8")
        self._step(1200)  # Original bounded-probe 3 s settle + 2 s stationary hold.
        self.report["initial_stop"] = self.stop()
        if not self.report["initial_stop"]["stopped"]:
            raise RuntimeError("Quanta did not meet measured startup stationary gates")
        self.report["startup_state"] = self.measure()
        write_json(self.output / "backend.json", self.report)

    def _make_fixture(self, stage: Any) -> Any:
        """Use original scene helpers, with a declared kinematic empty tray."""
        import numpy as np
        from pxr import UsdPhysics

        scene = importlib.import_module("task_scene")
        if Path(scene.__file__).resolve() != self.config.project / "task_scene.py":
            raise RuntimeError("task_scene resolved outside the linked source")
        matrix = scene.pose([3.4, -2.1, 0.75])
        root = "/World/A42Integration/Tray"
        frame = scene.SceneFrame(stage, root, matrix)
        body = scene.box(
            stage, root + "/Board", [0.75, 0.625, 0.012], [0, 0, 0.006], [0.25, 0.45, 0.65]
        )
        UsdPhysics.CollisionAPI.Apply(body.GetPrim())
        handles = {
            side: np.asarray(point)
            for side, point in self.report["fixture"]["local_handles_m"].items()
        }
        for side, point in handles.items():
            scene.box(
                stage, root + "/Handle_" + side, [0.12, 0.018, 0.018], point, [0.08, 0.12, 0.15]
            )
        stand = scene.box(
            stage,
            "/World/A42Integration/Stand",
            [1.02, 0.72, 0.025],
            [3.4, -2.1, 0.7275],
            [0.34, 0.39, 0.43],
        )
        UsdPhysics.CollisionAPI.Apply(stand.GetPrim())

        self.fixture_frame = frame
        return self.bind_tray(stage, root, matrix, handles)

    def bind_tray(self, stage, root, matrix, handles):
        import numpy as np
        from isaacsim.core.prims import SingleRigidPrim
        from pxr import UsdPhysics

        scene = importlib.import_module("task_scene")
        physics = UsdPhysics.RigidBodyAPI.Apply(stage.GetPrimAtPath(root))
        physics.CreateRigidBodyEnabledAttr(True)
        physics.CreateKinematicEnabledAttr(True)
        native = self.world.scene.add(
            SingleRigidPrim(root, name="a42_fixture_tray", reset_xform_properties=False)
        )
        class FixtureTray:
            owner = "rack"
            local_handle_points = handles
            initial_pose = matrix.copy()

            def get_pose(self):
                position, quat = native.get_world_pose()
                return scene.pose_from_wxyz(position, quat)

            def set_pose(self, value):
                # This moves only the declared kinematic fixture from measured
                # hand TCPs. No robot or dynamic part pose is written.
                from scipy.spatial.transform import Rotation

                pose = np.asarray(value)
                native.set_world_pose(
                    pose[:3, 3], Rotation.from_matrix(pose[:3, :3]).as_quat()[[3, 0, 1, 2]]
                )

        return FixtureTray()

    def _clear_rack(self, robot: Any, tray: Any, approach_m: float) -> dict[str, Any]:
        import numpy as np

        if robot.carry is not None:
            raise RuntimeError("Rack preparation requires empty hands")
        initial = robot.measure()
        pose = np.asarray(tray.get_pose())
        handles = robot._world_handles(pose, robot._handles(tray))
        forward = np.array([math.cos(initial["yaw"]), math.sin(initial["yaw"])])
        center = np.mean([point[:2] for point in handles.values()], axis=0)
        displacement = center - 0.45 * forward - initial["position"][:2]
        distance = float(displacement @ forward)
        lateral = float(np.linalg.norm(displacement - distance * forward))
        if lateral > 0.01 or not (-0.02 <= distance <= 0.6):
            raise RuntimeError("Quanta is outside the declared clear-rack approach bounds")
        staging = {
            side: point + [-displacement[0], -displacement[1], approach_m]
            for side, point in handles.items()
        }
        lift = float(
            initial["joint_positions"][robot.indices["lift_joint"]]
            + np.mean([staging[side][2] - initial["tcp"][side][2, 3] for side in handles])
        )
        if not robot.model.lower[0] <= lift <= robot.model.upper[0]:
            raise RuntimeError("Clear-rack lift exceeds original joint limits")
        result = {
            "kind": "bounded-probe clear-rack approach",
            "distance_m": distance,
            "lift": robot._lift_only(lift),
        }
        result["shape"] = robot._move_tcp(
            staging, initial["base_pose"][:3, :3], label="api_clear_rack"
        )
        if distance > 0.02:
            result["advance"] = robot.move_straight(distance, tolerance=0.01, max_steps=8000)
        result["passed"] = True
        self.report["clear_rack_preparation"] = result
        return result

    def _step(self, count: int = 1, *, steps: int | None = None, render: bool = False) -> None:
        self._owner()
        for _ in range(count if steps is None else steps):
            if self.checkpoint is not None:
                if self.steps - self.action_start >= self.action_step_limit:
                    raise TimeoutError(f"Quanta action exceeded {self.action_step_limit} physical steps")
                if self.steps % self.checkpoint_interval == 0:
                    self.checkpoint(self.measure())
            self.q.control_tick()
            self.world.step(render=False)
            self.steps += 1
            self.q.sync_payload()
            trace_tick = self.trace is not None and self.steps % 12 == 0
            check_tick = self.checkpoint is not None and self.steps % self.checkpoint_interval == 0
            if trace_tick or check_tick:
                state = self.measure()
            if trace_tick:
                # Sample the physical links for replay without changing the stage or clock.
                transforms = self.q.robot._physics_view.get_link_transforms()[0]
                replay_state = {
                    **state,
                    "link_world_poses_xyzw": dict(zip(self.q.robot.body_names, transforms.tolist(), strict=True)),
                }
                self.trace.write(json.dumps(replay_state, allow_nan=False) + "\n")
            if check_tick:
                self.checkpoint(state)

    def measure(self) -> dict[str, Any]:
        self._owner()
        import numpy as np

        state = self.q.measure()
        tray = None if self.tray is None else np.asarray(self.tray.get_pose())
        if not np.isfinite(state["joint_velocities"]).all() or (tray is not None and not np.isfinite(tray).all()):
            raise RuntimeError("Non-finite Quanta or tray measurement")
        finger_speed = max(
            abs(row["gearing_m_per_rad"] * state["joint_velocities"][self.q.indices[row["motor"]]])
            for row in self.q.gripper_mimics.values()
        )
        return {
            "position_xyz_m": state["position"].tolist(),
            "yaw_rad": float(state["yaw"]),
            "linear_speed_m_s": float(np.linalg.norm(state["root_velocity"][:3])),
            "angular_speed_rad_s": float(np.linalg.norm(state["root_velocity"][3:])),
            "ik_max_velocity_mixed": float(
                np.max(np.abs(state["joint_velocities"][self.q.ik_indices]))
            ),
            "finger_equivalent_speed_m_s": float(finger_speed),
            "tilt_deg": math.degrees(
                math.acos(float(np.clip(state["base_pose"][2, 2], -1.0, 1.0)))
            ),
            "tcp_world_matrices": {side: value.tolist() for side, value in state["tcp"].items()},
            "tray_pose": None if tray is None else tray.tolist(),
            "tray_owner": None if self.tray is None else self.tray.owner,
            "has_tray": self.q.carry is not None,
            "recovery_required": self.recovery_required,
            "world_step": int(self.world.current_time_step_index),
            "physics_hz": 240,
            "contact_grasp_validated": False,
            "attachment_semantics": None if self.tray is None else "measured-TCP assisted",
        }

    def perform(
        self, tool_id: str, params: dict[str, float], checkpoint: Callable
    ) -> dict[str, Any]:
        self._owner()
        import numpy as np

        self.action_start = self.steps
        self.checkpoint = checkpoint
        try:
            if tool_id == PICK:
                result = self.q.pick_tray(self.tray, lift_m=params["lift_m"])
                if self.q.carry is None or self.tray.owner != "quanta_x1":
                    raise RuntimeError("Pick returned without measured tray custody")
            elif tool_id == PLACE:
                result = self.q.place_tray(self.initial_tray_pose)
                error = float(
                    np.linalg.norm(
                        np.asarray(self.tray.get_pose())[:3, 3] - self.initial_tray_pose[:3, 3]
                    )
                )
                if self.q.carry is not None or error > 0.018:
                    raise RuntimeError("Place did not release at the measured fixture pose")
                self.tray.owner = "rack"  # Ownership only; do not snap the tray pose.
            else:
                raise ValueError("Unknown Quanta operation")
            return result
        except BaseException:
            # An interrupted manipulation has no automatic rollback. Stop/hold
            # the actual custody state, then require inspection before a new run.
            self.recovery_required = True
            raise
        finally:
            self.checkpoint = None
            self.trace.flush()
            write_json(self.output / "backend.json", self.report)

    def stop(self) -> dict[str, Any]:
        self._owner()
        self.checkpoint = None
        self.q._velocity(0.0, 0.0)
        if self.recovery_required:
            # Freeze drive targets at the measured configuration, not robot state.
            measured = self.q.measure()["joint_positions"]
            self.q.target_q = measured.copy()
            self.q.command_q = measured.copy()
        stable = 0
        for index in range(720):
            self._step()
            state = self.measure()
            stationary = (
                state["linear_speed_m_s"] < 0.01
                and state["angular_speed_rad_s"] < 0.02
                and state["ik_max_velocity_mixed"] < 0.06
                and state["finger_equivalent_speed_m_s"] < 0.003
                and state["tilt_deg"] <= 0.5
            )
            stable = stable + 1 if stationary else 0
            if stable >= 36:
                return {
                    "stopped": True,
                    "stop_steps": index + 1,
                    "measured_state": state,
                    "custody_preserved": True,
                }
        return {"stopped": False, "stop_steps": 720, "measured_state": state}

    def close(self) -> None:
        self._owner()
        try:
            if self.initialized:
                try:
                    self.report["shutdown_stop"] = self.stop()
                except Exception as error:
                    self.report["shutdown_stop"] = {"stopped": False, "error": str(error)}
            changed = [
                name
                for name, expected in self.report["source_files"].items()
                if digest(Path(name)) != expected
            ]
            self.report.update(
                source_files_unchanged=not changed, changed_files=changed, physics_steps=self.steps
            )
            write_json(self.output / "backend.json", self.report)
        finally:
            if self.trace is not None:
                self.trace.close()
            if self.app is not None:
                self.app.close()
