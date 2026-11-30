"""Explicit kinematic presentation adapter, never a flight-control fallback."""

from __future__ import annotations

import sys
from typing import Any

from .config import digest, write_json
from .standalone import StandaloneBackend


class DroneDemoBackend(StandaloneBackend):
    def initialize(self) -> None:
        self.start_app()
        from isaacsim.core.api import World
        from pxr import Gf, PhysxSchema, Usd, UsdGeom, UsdPhysics

        sys.path.insert(0, str(self.config.project))
        from provenance import extract_definition

        self.world = World(physics_dt=1 / 60, rendering_dt=1 / 60, stage_units_in_meters=1.0)
        self.path = "/World/CoherentDrone"
        source = self.config.source_root / "action2/coherent_drone_demo.py"
        function = extract_definition(
            source,
            "add_drone_reference",
            {
                "Usd": Usd,
                "UsdGeom": UsdGeom,
                "UsdPhysics": UsdPhysics,
                "PhysxSchema": PhysxSchema,
                "Gf": Gf,
                "DRONE_PATH": self.path,
            },
            expected_file_sha256=digest(source),
        )
        self.prim, self.translate = function(
            self.world.stage, self.config.source_root / "action2/assets/coherent_crazyflie/cf2x.usd"
        )
        self.translate.Set(Gf.Vec3d(0, 0, 1.8))
        self.world.reset()
        self.initialized = True
        self.protect_layers()
        self.report.update(
            scope="KINEMATIC PRESENTATION ONLY; rigid bodies disabled by the original demo",
            flight_dynamics_validated=False,
            robot_root_transform_writes=True,
        )
        self.report["startup_state"] = self.measure()
        write_json(self.output / "backend.json", self.report)

    def measure(self) -> dict[str, Any]:
        self.owner_only()
        from pxr import Usd, UsdGeom

        matrix = UsdGeom.XformCache(Usd.TimeCode.Default()).GetLocalToWorldTransform(self.prim)
        return {
            "position_xyz_m": list(matrix.ExtractTranslation()),
            "world_step": int(self.world.current_time_step_index),
            "physics_hz": 60,
            "motion_model": "kinematic-presentation",
            "flight_dynamics_validated": False,
            "root_pose_source": "USD transform, not a physical flight-state measurement",
        }

    def perform(self, tool: str, params: dict, checkpoint) -> dict:
        self.owner_only()
        import numpy as np
        from pxr import Gf

        initial = np.asarray(self.measure()["position_xyz_m"])
        target = initial + [params["dx_m"], params["dy_m"], params["dz_m"]]
        if max(abs(target[0]), abs(target[1])) > 2 or not 0.5 <= target[2] <= 3:
            raise ValueError("Presentation target exceeds the declared display volume")
        self.checkpoint = checkpoint
        try:
            for step in range(1, 61):
                checkpoint(self.measure())
                value = initial + (step / 60) * (target - initial)
                self.translate.Set(Gf.Vec3d(*map(float, value)))
                self.world.step(render=False)
                self.observe(self.measure())
            return {
                "passed": True,
                "presentation_complete": True,
                "flight_dynamics_validated": False,
                "final_error_m": float(
                    np.linalg.norm(np.asarray(self.measure()["position_xyz_m"]) - target)
                ),
            }
        finally:
            self.checkpoint = None

    def stop(self) -> dict:
        return {
            "stopped": True,
            "stop_semantics": "presentation paused, not physical flight braking",
            "flight_dynamics_validated": False,
            "measured_state": self.measure(),
        }
