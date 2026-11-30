"""Native cart backend. All Kit calls stay on the constructing main thread."""

from __future__ import annotations

import importlib
import json
import sys
import threading
from pathlib import Path
from typing import Any, Callable

from .config import Config, digest, write_json


class IsaacCartBackend:
    """Reuse the original wheel controller in an unsaved, cart-only session."""

    def __init__(self, config: Config, output: Path):
        self.config, self.output = config, output
        self.owner = threading.get_ident()
        self.app = None
        self.actor = None
        self.report = config.preflight()
        self.report.update(
            scope="A42 isolated cart Tool API integration; no assembly or grasp test",
            native_motion_tested=False,
        )
        self.trace = None

    def _owner(self) -> None:
        if threading.get_ident() != self.owner:
            raise RuntimeError("Only the simulator owner thread may access physics")

    def initialize(self) -> None:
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
        import omni.usd
        from isaacsim.core.api import World
        from pxr import Sdf, UsdPhysics, UsdUtils

        sys.path.insert(0, str(self.config.project))
        navigation = importlib.import_module("native_navigation")
        if Path(navigation.__file__).resolve() != self.config.project / "native_navigation.py":
            raise RuntimeError("native_navigation resolved outside the linked controller tree")
        # Set the documented process-local timestep, never edit upstream source.
        navigation.PHYSICS_DT = 1 / 240
        self.navigation = navigation
        initial, session = self.config.snapshot_files()
        context = omni.usd.get_context()
        if not context.open_stage(str(initial)):
            raise RuntimeError("Cannot open linked factory snapshot")
        stage = context.get_stage()
        stage.GetSessionLayer().subLayerPaths = [str(session)]
        stage.SetEditTarget(stage.GetSessionLayer())
        for source in (initial, session):
            _, _, unresolved = UsdUtils.ComputeAllDependencies(Sdf.AssetPath(str(source)))
            if unresolved:
                raise RuntimeError(f"Unresolved snapshot dependencies: {list(unresolved)}")
        # Hash all composed disk-backed layers, not only their entry layers.
        for layer in stage.GetUsedLayers():
            if layer.realPath:
                path = Path(layer.realPath)
                self.report["source_files"][str(path)] = digest(path)
        cart_path = "/World/T1NativeNavigation/zm_robot"
        prim = stage.GetPrimAtPath(cart_path)
        if not prim:
            raise RuntimeError("Snapshot contains no original cart")
        # USD articulation-root transforms in the saved scene are not measured
        # base-link poses. Use the explicit, original south-staging cart fixture
        # (cart_probe32) before the only world reset, never a runtime pose write.
        spawn = list(self.config.cart_spawn_xyz_m)
        heading = self.config.cart_spawn_yaw_rad
        disabled = []
        for path in (
            "/World/env_0/episode_000000/robots",
            "/World/env_0/episode_000000/objects",
            "/World/T1Task",
            "/World/T1Quanta",
            "/World/T1QuantaAssembly",
            "/World/T1QuantaFinished",
        ):
            prim = stage.GetPrimAtPath(path)
            if prim:
                prim.SetActive(False)
                disabled.append(path)
        # Recomposition can invalidate child handles. Capture paths before edits
        # and resolve each path again instead of retaining USD prim handles.
        navigation_root = stage.GetPrimAtPath("/World/T1NativeNavigation")
        mobile_paths = [str(prim.GetPath()) for prim in navigation_root.GetChildren()]
        for path in mobile_paths:
            prim = stage.GetPrimAtPath(path)
            if path != cart_path and prim:
                prim.SetActive(False)
                disabled.append(path)
        graph_paths = [
            str(p.GetPath())
            for p in stage.Traverse()
            if p.GetTypeName().startswith(("OmniGraph", "ActionGraph"))
        ]
        for path in graph_paths:
            prim = stage.GetPrimAtPath(path)
            # Disabling a parent graph can remove its descendant graph prims.
            if prim and prim.IsActive():
                prim.SetActive(False)
        scenes = [p for p in stage.Traverse() if p.IsA(UsdPhysics.Scene)]
        if len(scenes) != 1:
            raise RuntimeError(f"Expected one physical world, got {len(scenes)} scenes")
        world = World(
            physics_dt=1 / 240,
            rendering_dt=1 / 240,
            stage_units_in_meters=1.0,
            physics_prim_path=str(scenes[0].GetPath()),
        )
        actor_report: dict[str, Any] = {}
        self.report.update(
            isolated_mobile_roots=disabled,
            original_controller=actor_report,
            source_files_modified=False,
            stage_saved=False,
        )
        self.actor = navigation.NativeNavigationRobot(
            world,
            "zm_robot",
            actor_report,
            self.config.project,
            source_root=str(self.config.source_root),
            start=spawn,
            initial_yaw=heading,
            budget=navigation.PhysicsBudget(8000, 180),
        )
        self.actor.settle(240)
        self.original_tick = self.actor.tick
        self.report["initial_stop"] = self.stop()
        if not self.report["initial_stop"]["stopped"]:
            raise RuntimeError("Initial cart did not meet measured stationary gates")
        self.trace = (self.output / "cart_measurements.jsonl").open("x", encoding="utf-8")
        self.report["startup_state"] = self.measure()
        write_json(self.output / "backend.json", self.report)

    def measure(self) -> dict[str, Any]:
        self._owner()
        import numpy as np

        position, quaternion, velocity = self.actor.measure()
        if not np.isfinite(np.r_[position, quaternion, velocity]).all():
            raise RuntimeError("Non-finite measured cart state")
        return {
            "position_xyz_m": position.tolist(),
            "orientation_wxyz": quaternion.tolist(),
            "yaw_rad": float(self.actor.zm.yaw(quaternion)),
            "linear_speed_m_s": float(np.linalg.norm(velocity[:2])),
            "angular_speed_rad_s": float(abs(velocity[5])),
            "world_step": int(self.actor.world.current_time_step_index),
            "physics_hz": 240,
        }

    def move(self, target: list[float], checkpoint: Callable) -> dict[str, Any]:
        self._owner()
        self.actor.budget = self.navigation.PhysicsBudget(8000, 180)
        count = 0

        def tick() -> Any:
            nonlocal count
            checkpoint(self.measure())
            value = self.original_tick()
            state = self.measure()
            count += 1
            if count % 12 == 0:
                self.trace.write(json.dumps(state, allow_nan=False) + "\n")
            checkpoint(state)
            return value

        # Adapt only this instance's stepping boundary for cooperative cancellation.
        # Original goto_xy, LineTracker, drive targets and arrival guards stay intact.
        self.actor.tick = tick
        try:
            result = self.actor.goto_xy(target, max_steps=7800)
            self.report["native_motion_tested"] = True
            return result
        finally:
            self.actor.tick = self.original_tick
            self.trace.flush()

    def stop(self) -> dict[str, Any]:
        """Command zero wheel speed and require 20 consecutive stationary samples."""
        self._owner()
        import numpy as np

        stable = 0
        for index in range(240):
            command = self.actor.NativeAction(
                joint_velocities=np.zeros(len(self.actor.wheel_indices)),
                joint_indices=self.actor.wheel_indices,
            )
            self.actor.native.get_articulation_controller().apply_action(command)
            self.actor.world.step(render=False)
            state = self.measure()
            stationary = state["linear_speed_m_s"] < 0.02 and state["angular_speed_rad_s"] < 0.02
            stable = stable + 1 if stationary else 0
            if stable >= 20:
                return {"stopped": True, "stop_steps": index + 1, "measured_state": state}
        return {"stopped": False, "stop_steps": 240, "measured_state": self.measure()}

    def close(self) -> None:
        self._owner()
        try:
            if self.actor is not None:
                self.report["shutdown_stop"] = self.stop()
            changes = [
                name
                for name, expected in self.report["source_files"].items()
                if digest(Path(name)) != expected
            ]
            self.report["source_files_unchanged"] = not changes
            self.report["changed_files"] = changes
            write_json(self.output / "backend.json", self.report)
        finally:
            if self.trace is not None:
                self.trace.close()
            if self.app is not None:
                self.app.close()
