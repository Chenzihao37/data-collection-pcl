"""Original Aliengo/G1/PiperGo2 trained policies behind bounded native actions."""

from __future__ import annotations

import importlib
import math
import os
import sys
from types import ModuleType, SimpleNamespace
from typing import Any

from .config import write_json
from .standalone import StandaloneBackend


class LeggedBackend(StandaloneBackend):
    def initialize(self) -> None:
        self.start_app()
        import numpy as np
        from isaacsim.core.api import World
        from isaacsim.core.api.objects import FixedCuboid
        from isaacsim.core.prims import SingleArticulation
        from isaacsim.core.utils.stage import add_reference_to_stage
        from isaacsim.core.utils.types import ArticulationAction

        root = self.config.source_root
        vendor = root / "PhyAgentOS/rollout/vendor"
        os.environ.update(
            INTERNUTOPIA_ASSETS_PATH=str(root / "asserts"), GIT_PYTHON_REFRESH="quiet"
        )
        sys.path[:0] = [
            str(vendor),
            str(root / "PhyAgentOS"),
        ]
        sys.path.append(str(self.config.legacy_runtime / "deps"))
        import internutopia_extension

        for category in ("controllers", "robots"):
            package = ModuleType("internutopia_extension." + category)
            package.__path__ = [str(vendor / "internutopia_extension" / category)]
            sys.modules[package.__name__] = package
            setattr(internutopia_extension, category, package)
        model = self.profile
        robot_module = importlib.import_module("internutopia_extension.robots." + model)
        cfg_module = importlib.import_module("internutopia_extension.configs.robots." + model)
        control_name = (
            "g1_move_by_speed_controller" if model == "g1" else "aliengo_move_by_speed_controller"
        )
        control = importlib.import_module("internutopia_extension.controllers." + control_name)
        robot_class = getattr(
            robot_module,
            {"g1": "G1Robot", "pipergo2": "PiperGo2Robot", "aliengo": "AliengoRobot"}[model],
        )
        controller_class = getattr(
            control, "G1MoveBySpeedController" if model == "g1" else "AliengoMoveBySpeedController"
        )
        self.world = World(physics_dt=0.005, rendering_dt=0.02, stage_units_in_meters=1.0)
        self.world.scene.add(
            FixedCuboid(
                "/World/Ground",
                name="ground",
                position=np.array([0.0, 0.0, -0.05]),
                scale=np.array([30.0, 30.0, 0.1]),
            )
        )
        self.initial_z = {"g1": 0.80, "aliengo": 0.55, "pipergo2": 0.45}[model]
        asset = {
            "g1": "g1_29dof_color.usd",
            "aliengo": "aliengo_camera.usd",
            "pipergo2": "pipergo2.usd",
        }[model]
        self.path = "/World/Robot"
        add_reference_to_stage(str(root / "asserts/robots" / model / asset), self.path)
        self.robot = self.world.scene.add(
            SingleArticulation(self.path, name=model, position=np.array([0.0, 0.0, self.initial_z]))
        )
        self.world.reset()
        native = self.robot
        native.set_world_pose(position=np.array([0.0, 0.0, self.initial_z]))
        native.set_default_state(
            position=np.array([0.0, 0.0, self.initial_z]),
            orientation=np.array([1.0, 0.0, 0.0, 0.0]),
        )

        class Articulation:
            def __getattr__(self, name):
                return getattr(native, name)

            def set_gains(self, kps, kds, joint_indices=None):
                controller = native.get_articulation_controller()
                kp, kd = (np.asarray(x).copy() for x in controller.get_gains())
                indices = np.arange(native.num_dof) if joint_indices is None else joint_indices
                kp[indices], kd[indices] = kps, kds
                controller.set_gains(kps=kp, kds=kd)

        class Body:
            def __init__(self, index):
                self.index = index

            def get_pose(self):
                row = np.asarray(
                    native._articulation_view._physics_view.get_link_transforms()[0, self.index]
                )
                return row[:3].copy(), row[[6, 3, 4, 5]].copy()

            def get_angular_velocity(self):
                return np.asarray(
                    native._articulation_view._physics_view.get_link_velocities()[0, self.index, 3:]
                ).copy()

            def get_mass(self):
                return float(native._articulation_view.get_body_masses()[0, self.index])

            def set_mass(self, mass):
                masses = native._articulation_view.get_body_masses().copy()
                masses[0, self.index] = mass
                native._articulation_view.set_body_masses(masses)

        class Robot:
            def get_robot_base(self):
                return self._robot_base

            def get_robot_scale(self):
                return np.ones(3)

        proxy = Robot()
        proxy.articulation = Articulation()
        proxy.config = SimpleNamespace(prim_path=self.path, arm_mass_scale=0.25)
        proxy._rigid_body_map = {
            self.path + "/" + n: Body(i) for i, n in enumerate(native._articulation_view.body_names)
        }
        base = {"g1": "pelvis", "pipergo2": "trunk", "aliengo": "base"}[model]
        self.base_index = native._articulation_view.body_names.index(base)
        proxy._robot_base = Body(self.base_index)
        self.proxy = proxy
        if model == "g1":
            proxy._imu_in_torso = proxy._rigid_body_map[self.path + "/imu_link"]
        if model == "pipergo2":
            proxy.ARM_LINK_NAMES = robot_class.ARM_LINK_NAMES
            robot_class._apply_arm_mass_scale(proxy)
        robot_class.set_gains(proxy)
        q = np.asarray(native.get_joint_positions()).copy()
        names = (
            controller_class.joint_names_gym if model == "g1" else controller_class.joint_names_sim
        )
        values = (
            [-0.1, 0, 0, 0.3, -0.2, 0] * 2 + [0] * 15
            if model == "g1"
            else [0] * 4 + [0.8] * 4 + [-1.5] * 4
        )
        for name, value in zip(names, values):
            q[native.get_dof_index(name)] = value
        native.set_joint_positions(q)  # Initial pose only, before any policy step.
        self.Action = ArticulationAction
        self.controller = controller_class(
            config=cfg_module.move_by_speed_cfg.model_copy(deep=True), robot=proxy, scene=None
        )
        self.initialized = True
        self.protect_layers()
        self.report.update(
            physics_hz=200,
            control_hz=200,
            policy_hz=50,
            runtime_robot_pose_writes=0,
            runtime_joint_position_writes=0,
            training=False,
            scope="Original trained policy on an isolated native flat floor",
        )
        self.warming_up = True
        for _ in range(200):
            self.tick(0.0, 0.0)
        self.standing_height = self.measure()["position_xyz_m"][2]
        if self.standing_height < {"aliengo": 0.20, "pipergo2": 0.20, "g1": 0.60}[model]:
            raise RuntimeError("Policy warmup did not establish a physically standing height")
        self.report["standing_reference_height_m"] = self.standing_height
        self.report["minimum_runtime_height_m"] = self.standing_height * 0.70
        self.warming_up = False
        self.measure()  # Enforce the original post-warmup standing gate.
        if not self.stop()["stopped"]:
            raise RuntimeError("Original policy did not establish a measured standing state")
        self.report["startup_state"] = self.measure()
        write_json(self.output / "backend.json", self.report)

    def measure(self) -> dict[str, Any]:
        self.owner_only()
        import numpy as np

        view = self.robot._articulation_view._physics_view
        row = np.asarray(view.get_link_transforms()[0, self.base_index])
        velocity = np.asarray(view.get_link_velocities()[0, self.base_index])
        if not np.isfinite(np.r_[row, velocity]).all():
            raise RuntimeError("Non-finite legged policy state")
        x, y, z, w = row[3:7]
        up = float(1 - 2 * (x * x + y * y))
        if not getattr(self, "warming_up", False) and (
            row[2] < self.standing_height * 0.70 or up < 0.6
        ):
            raise RuntimeError(
                f"Original legged height/upright gate failed: xyz={row[:3].tolist()}, up={up}"
            )
        return {
            "position_xyz_m": row[:3].tolist(),
            "yaw_rad": math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)),
            "linear_speed_m_s": float(np.linalg.norm(velocity[:2])),
            "angular_speed_rad_s": float(abs(velocity[5])),
            "up_dot": up,
            "world_step": int(self.world.current_time_step_index),
            "physics_hz": 200,
            "policy": "original pretrained inference; no training or root velocity writes",
        }

    def tick(self, vx: float, wz: float) -> None:
        import numpy as np

        if self.checkpoint is not None:
            self.checkpoint(self.measure())
        action = self.controller.forward(forward_speed=vx, lateral_speed=0.0, rotation_speed=wz)

        def array(value):
            return (
                None
                if value is None
                else np.asarray(value.detach().cpu().numpy() if hasattr(value, "detach") else value)
            )

        self.robot.get_articulation_controller().apply_action(
            self.Action(
                **{
                    name: array(getattr(action, name, None))
                    for name in (
                        "joint_positions",
                        "joint_velocities",
                        "joint_efforts",
                        "joint_indices",
                    )
                }
            )
        )
        self.world.step(render=False)
        self.observe(self.measure())

    def perform(self, tool: str, params: dict, checkpoint) -> dict:
        self.owner_only()
        import numpy as np

        self.checkpoint = checkpoint
        initial = self.measure()
        operation = tool.rsplit(".", 1)[-1]
        axis = np.array([math.cos(initial["yaw_rad"]), math.sin(initial["yaw_rad"])])
        long_walk = operation == "move_forward" and params["distance_m"] > 0.5
        try:
            if operation == "stand":
                for _ in range(200):
                    self.tick(0.0, 0.0)
                return {"passed": True, "operation": operation, "measured_state": self.measure()}
            for _ in range(4200 if long_walk else 2400):
                state = self.measure()
                if operation == "move_forward":
                    offset = np.array(state["position_xyz_m"][:2]) - initial["position_xyz_m"][:2]
                    progress = float(offset @ axis)
                    remaining = params["distance_m"] - progress
                    if remaining < 0.025:
                        break
                    if long_walk:
                        # Keep the pretrained gait active on the longer route.
                        # The short-action speed floor can stall between steps.
                        cross_track = float(offset @ [-axis[1], axis[0]])
                        correction = math.atan2(cross_track, max(0.45, remaining))
                        heading = initial["yaw_rad"] - max(-0.28, min(0.28, correction))
                        delta = heading - state["yaw_rad"]
                        yaw_error = math.atan2(math.sin(delta), math.cos(delta))
                        self.tick(0.2, max(-0.24, min(0.24, 1.1 * yaw_error)))
                    else:
                        self.tick(min(0.2, max(0.08, 0.8 * remaining)), 0.0)
                else:
                    target = initial["yaw_rad"] + params["angle_rad"]
                    error = math.atan2(
                        math.sin(target - state["yaw_rad"]), math.cos(target - state["yaw_rad"])
                    )
                    if abs(error) < 0.035:
                        break
                    self.tick(0.0, math.copysign(min(0.3, max(0.12, abs(error))), error))
            else:
                raise TimeoutError("Legged measured motion did not reach its bounded goal")
            stopped = self.stop()
            if not stopped["stopped"]:
                raise RuntimeError("Policy could not confirm standing after motion")
            end = self.measure()
            if operation == "move_forward":
                target_xy = np.array(initial["position_xyz_m"][:2]) + params["distance_m"] * axis
                error = float(np.linalg.norm(np.array(end["position_xyz_m"][:2]) - target_xy))
                if error > 0.12:
                    raise RuntimeError("Original 120 mm legged arrival gate failed")
            else:
                error = abs(
                    math.atan2(math.sin(target - end["yaw_rad"]), math.cos(target - end["yaw_rad"]))
                )
                if error > 0.12:
                    raise RuntimeError("Measured turn heading gate failed")
            return {
                "passed": True,
                "operation": operation,
                "measured_error": error,
                "final_state": end,
            }
        finally:
            self.checkpoint = None

    def stop(self) -> dict:
        self.owner_only()
        callback, self.checkpoint = self.checkpoint, None
        try:
            stable = 0
            for index in range(600):
                self.tick(0.0, 0.0)
                state = self.measure()
                stable = (
                    stable + 1
                    if state["linear_speed_m_s"] < 0.08 and state["angular_speed_rad_s"] < 0.12
                    else 0
                )
                if stable >= 40:
                    return {
                        "stopped": True,
                        "stop_steps": index + 1,
                        "balance_policy_active": True,
                        "measured_state": state,
                    }
            return {"stopped": False, "measured_state": self.measure()}
        finally:
            self.checkpoint = callback
