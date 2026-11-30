"""Original OmniGibson R1Pro base/dual-arm primitives in a separate Python profile."""

from __future__ import annotations

import copy
import importlib
import math
import os
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from .config import digest, write_json
from .standalone import StandaloneBackend


def configure_omnigibson_provenance(source_root):
    from omnigibson.utils import asset_utils

    # Read real repository identity with the same restricted PATH as the provider.
    git_dir = source_root / "BEHAVIOR-1K-isaac51/.git"
    head = (git_dir / "HEAD").read_text().strip()
    if head.startswith("ref: "):
        ref = head[5:]
        if (git_dir / ref).is_file():
            head = (git_dir / ref).read_text().strip()
        else:
            head = next(line.split()[0] for line in (git_dir / "packed-refs").read_text().splitlines()
                        if line.endswith(" " + ref))
    if len(head) != 40 or any(char not in "0123456789abcdef" for char in head):
        raise ValueError("Cannot read the real OmniGibson repository commit")
    asset_utils.get_omnigibson_git_hash = lambda: head
    return head


class R1ProBackend(StandaloneBackend):
    def configure_environment(self, config):
        # This profile only exercises the existing isolated primitives.
        config["objects"] = []

    def initialize(self) -> None:
        self.owner_only()
        os.environ.update(OMNIGIBSON_HEADLESS="1", TORCH_COMPILE_DISABLE="1")
        sys.path.insert(0, str(self.config.source_root / "action"))
        import torch

        torch.set_num_threads(1)
        import omnigibson as og
        self.report["omnigibson_git_head"] = configure_omnigibson_provenance(self.config.source_root)

        self.og = og
        self.nav = importlib.import_module("r1pro_flat_scene")
        self.manip = importlib.import_module("r1pro_manipulation_demo")
        sys.path.insert(0, str(self.config.project))
        from provenance import extract_definition

        def environment(configs):
            config = copy.deepcopy(configs)
            self.configure_environment(config)
            return og.Environment(configs=config)

        source = self.config.source_root / "action/r1pro_manipulation_demo.py"
        namespace = dict(self.manip.__dict__)
        namespace["og"] = SimpleNamespace(Environment=environment)
        factory = extract_definition(
            source, "build_environment", namespace, expected_file_sha256=digest(source)
        )
        self.env = factory()
        self.robot = self.env.robots[0]
        self.base = self.nav.R1ProAtomicController(self.robot, linear_speed=0.15, angular_speed=0.2)
        self.arms = self.manip.R1ProManipulationController(self.env)
        self.steps = 0
        self.original_step = self.env.step
        self.env.step = self.step
        self.trace = (self.output / "measurements.jsonl").open("x", encoding="utf-8")
        self.initialized = True
        for layer in og.sim.stage.GetUsedLayers():
            if layer.realPath:
                self.report["source_files"][layer.realPath] = digest(Path(layer.realPath))
        self.report.update(
            scope="Original R1Pro controllers on a clear flat scene; no scripted prop manipulation",
            runtime_robot_pose_writes=0,
            runtime_joint_position_writes=0,
            contact_grasp_validated=False,
            physics_hz=120,
            control_hz=30,
        )
        if not self.stop()["stopped"]:
            raise RuntimeError("R1Pro startup did not confirm measured stop")
        self.report["startup_state"] = self.measure()
        write_json(self.output / "backend.json", self.report)

    def step(self, *args, **kwargs):
        self.owner_only()
        if self.checkpoint is not None:
            self.checkpoint(self.measure())
        result = self.original_step(*args, **kwargs)
        self.steps += 1
        self.observe(self.measure())
        return result

    def measure(self) -> dict[str, Any]:
        self.owner_only()
        import numpy as np

        def array(x):
            return x.detach().cpu().numpy() if hasattr(x, "detach") else np.asarray(x)

        p, q = (array(v) for v in self.robot.get_position_orientation())
        velocity = array(self.robot.get_linear_velocity())
        angular = array(self.robot.get_angular_velocity())
        joints = array(self.robot.get_joint_positions())
        dq = array(self.robot.get_joint_velocities())
        arm_indices = np.concatenate(
            [array(self.robot.arm_control_idx[side]) for side in ("left", "right")]
        ).astype(int)
        if not np.isfinite(np.r_[p, q, velocity, angular, joints, dq]).all():
            raise RuntimeError("Non-finite R1Pro state")
        x, y, z, w = q
        return {
            "position_xyz_m": p.tolist(),
            "yaw_rad": math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)),
            "linear_speed_m_s": float(np.linalg.norm(velocity[:2])),
            "angular_speed_rad_s": float(abs(angular[2])),
            "max_arm_joint_speed_rad_s": float(np.max(np.abs(dq[arm_indices]))),
            "gripper_joint_positions": {
                side: joints[array(self.robot.gripper_control_idx[side]).astype(int)].tolist()
                for side in ("left", "right")
            },
            "eef_world_positions": {
                side: array(self.robot.get_eef_pose(arm=side)[0]).tolist()
                for side in ("left", "right")
            },
            "world_step": self.steps,
            "step_scope": "environment action steps, not individual physical substeps",
            "physics_hz": 120,
            "control_hz": 30,
            "contact_grasp_validated": False,
        }

    def perform(self, tool: str, params: dict, checkpoint) -> dict:
        self.owner_only()
        import numpy as np

        self.checkpoint = checkpoint
        operation = tool.rsplit(".", 1)[-1]
        initial = self.measure()
        try:
            if operation == "set_gripper":
                self.arms.set_gripper(params["arm"], close=not params["opened"])
                return {
                    "passed": True,
                    "operation": operation,
                    "scope": "gripper command, no object grasp claim",
                }
            if operation == "move_eef":
                arm = params["arm"]
                target = np.array(initial["eef_world_positions"][arm]) + [
                    params["dx_m"],
                    params["dy_m"],
                    params["dz_m"],
                ]
                self.arms.move_to(arm, target, max_steps=220, tolerance=0.018)
                error = float(
                    np.linalg.norm(np.array(self.measure()["eef_world_positions"][arm]) - target)
                )
                if error > 0.018:
                    raise RuntimeError("Original R1Pro EEF tolerance failed")
                return {"passed": True, "operation": operation, "final_error_m": error}
            axis = np.array([math.cos(initial["yaw_rad"]), math.sin(initial["yaw_rad"])])
            for _ in range(300):
                state = self.measure()
                if operation == "move_forward":
                    remaining = params["distance_m"] - float(
                        (np.array(state["position_xyz_m"][:2]) - initial["position_xyz_m"][:2])
                        @ axis
                    )
                    if remaining < 0.025:
                        break
                    primitive = "forward"
                else:
                    error = math.atan2(
                        math.sin(initial["yaw_rad"] + params["angle_rad"] - state["yaw_rad"]),
                        math.cos(initial["yaw_rad"] + params["angle_rad"] - state["yaw_rad"]),
                    )
                    if abs(error) < 0.035:
                        break
                    primitive = "turn_left" if error > 0 else "turn_right"
                self.step(self.base.action(primitive))
            else:
                raise TimeoutError("R1Pro bounded base action did not converge")
            return {"passed": True, "operation": operation, "final_state": self.measure()}
        finally:
            self.checkpoint = None

    def stop(self) -> dict:
        self.owner_only()
        self.checkpoint = None
        stable = 0
        for index in range(90):
            self.step(self.base.action("stop"))
            state = self.measure()
            stable = (
                stable + 1
                if state["linear_speed_m_s"] < 0.025
                and state["angular_speed_rad_s"] < 0.04
                and state["max_arm_joint_speed_rad_s"] < 0.08
                else 0
            )
            if stable >= 6:
                return {"stopped": True, "stop_steps": index + 1, "measured_state": state}
        return {"stopped": False, "measured_state": self.measure()}

    def close(self) -> None:
        try:
            if self.initialized:
                self.report["shutdown_stop"] = self.stop()
            from pathlib import Path

            changed = [n for n, h in self.report["source_files"].items() if digest(Path(n)) != h]
            self.report.update(source_files_unchanged=not changed, changed_files=changed)
            write_json(self.output / "backend.json", self.report)
        finally:
            if self.trace is not None:
                self.trace.close()
            if hasattr(self, "og"):
                self.og.shutdown()
