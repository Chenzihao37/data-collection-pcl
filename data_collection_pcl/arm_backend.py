"""Franka and UR5e: measured joint, TCP and gripper primitives on a fixed workbench.

UR5e reuses the project's original scene/controller definitions, without executing
its scripted object teleportation demo. UR5e TCP moves use a measured Jacobian
servo. Franka uses the installed SDK controller.
No object grasp, insertion or force-control success is implied by these tools.
"""

from __future__ import annotations

import importlib
import math
import sys
import xml.etree.ElementTree as ET
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from .config import digest, write_json
from .standalone import StandaloneBackend


class ArmBackend(StandaloneBackend):
    def initialize(self) -> None:
        self.start_app()
        import numpy as np
        import omni.usd
        from isaacsim.core.api import World
        from isaacsim.core.api.objects import DynamicCuboid, FixedCuboid, VisualCuboid
        from isaacsim.core.prims import SingleArticulation, SingleRigidPrim
        from isaacsim.core.utils.extensions import enable_extension
        from isaacsim.core.utils.prims import add_reference_to_stage
        from isaacsim.core.utils.rotations import euler_angles_to_quat, quat_to_rot_matrix
        from isaacsim.core.utils.stage import get_current_stage
        from isaacsim.core.utils.types import ArticulationAction
        from pxr import Gf, PhysxSchema, Sdf, UsdGeom, UsdPhysics

        enable_extension("isaacsim.robot_motion.motion_generation")
        mg = importlib.import_module("isaacsim.robot_motion.motion_generation")
        sys.path.insert(0, str(self.config.project))
        from provenance import extract_definition

        self.Action = ArticulationAction
        root = self.config.source_root

        class FixtureWorld(World):
            def __init__(self, *args, **kwargs):
                super().__init__(*args, **kwargs)
                # The SDK default ground fetches a remote USD. Use the original
                # reviewed reproduction's local fixed floor, without downloads.
                self.scene.add_default_ground_plane = lambda **unused: self.scene.add(
                    FixedCuboid(
                        "/World/Ground",
                        name="ground",
                        position=np.array([0.0, 0.0, -0.05]),
                        scale=np.array([10.0, 10.0, 0.1]),
                    )
                )

        if self.profile == "ur5e":
            source = root / "action2/ur5e_pick_place_demo.py"
            self.dt = 1 / 240
            self.path = "/World/UR5e"
            namespace = dict(
                np=np,
                math=math,
                Path=Path,
                mg=mg,
                omni=SimpleNamespace(usd=omni.usd),
                Gf=Gf,
                PhysxSchema=PhysxSchema,
                Sdf=Sdf,
                UsdGeom=UsdGeom,
                UsdPhysics=UsdPhysics,
                World=FixtureWorld,
                SingleArticulation=SingleArticulation,
                SingleRigidPrim=SingleRigidPrim,
                DynamicCuboid=DynamicCuboid,
                FixedCuboid=FixedCuboid,
                VisualCuboid=VisualCuboid,
                ArticulationAction=ArticulationAction,
                add_reference_to_stage=add_reference_to_stage,
                get_current_stage=get_current_stage,
                euler_angles_to_quat=euler_angles_to_quat,
                quat_to_rot_matrix=quat_to_rot_matrix,
                ROBOT_PATH=self.path,
                GRIPPER_ROOT_PATH=self.path + "/Gripper/Robotiq_2F_85",
                WRIST_PATH=self.path + "/root_joint/wrist_3_link",
                GRIPPER_JOINT_PATH=self.path + "/joints/robot_gripper_joint",
                FINGER_JOINT_PATH=self.path + "/Gripper/Robotiq_2F_85/finger_joint",
                PICK_POSITION=np.array([0.48, -0.2, 0.43]),
                PLACE_POSITION=np.array([0.48, 0.2, 0.43]),
                DEFAULT_ROBOT_USD=root / "action2/assets/ur5e_pick_place/source/ur5e_local.usd",
                MOTION_CONFIG_DIR=root / "action2/ur5e_pick_place_config",
                ARGS=SimpleNamespace(
                    headless=True,
                    robot_usd=str(root / "action2/assets/ur5e_pick_place/source/ur5e_local.usd"),
                    gripper_usd=root
                    / "action2/assets/ur5e_pick_place/source/Robotiq_2F_85_flattened.usd",
                    physics_dt=self.dt,
                ),
            )
            pinned = digest(source)
            for name in (
                "UR5eRMPFlowController",
                "official_ur5e_path",
                "attach_robotiq",
                "create_scene",
                "set_home_pose",
            ):
                namespace[name] = extract_definition(
                    source, name, namespace, expected_file_sha256=pinned
                )
            self.world, self.robot, self.wrist, self.cube = namespace["create_scene"]()
            self.mount_ur5e()
            self.world.reset()
            namespace["set_home_pose"](self.world, self.robot)
            self.robot.set_world_pose(position=np.array([0.0, 0.0, 0.4]))  # Initialization only.
            self.robot.set_default_state(
                position=np.array([0.0, 0.0, 0.4]), orientation=np.array([1.0, 0.0, 0.0, 0.0])
            )
            kp, kd = (
                np.asarray(x).copy() for x in self.robot.get_articulation_controller().get_gains()
            )
            for name in (
                "shoulder_pan_joint",
                "shoulder_lift_joint",
                "elbow_joint",
                "wrist_1_joint",
                "wrist_2_joint",
                "wrist_3_joint",
            ):
                kd[self.robot.get_dof_index(name)] = 50.0 * 180 / math.pi
            for index, name in enumerate(self.robot.dof_names):
                if name not in {
                    "shoulder_pan_joint",
                    "shoulder_lift_joint",
                    "elbow_joint",
                    "wrist_1_joint",
                    "wrist_2_joint",
                    "wrist_3_joint",
                    "finger_joint",
                }:
                    kd[index] = max(kd[index], 2.0)
            self.report["native_damping"] = dict(zip(self.robot.dof_names, kd.tolist()))
            self.robot.get_articulation_controller().set_gains(kps=kp, kds=kd)
            self.robot.set_solver_position_iteration_count(32)
            self.robot.set_solver_velocity_iteration_count(8)
            self.robot.set_joint_velocities(np.zeros(self.robot.num_dof))  # Initial state only.
            self.wrist.initialize()
            self.controller = namespace["UR5eRMPFlowController"](self.robot, self.dt)
            self.arm_names = [
                "shoulder_pan_joint",
                "shoulder_lift_joint",
                "elbow_joint",
                "wrist_1_joint",
                "wrist_2_joint",
                "wrist_3_joint",
            ]
            self.finger_names = ["finger_joint"]
            self.urdf = root / "action2/ur5e_pick_place_config/ur5e_robotiq.urdf"
            self.tcp_body = "wrist_3_link"
            # The URDF fixed tool chain is evaluated from the measured wrist link.
            self.tcp_offset = self.fixed_chain(self.urdf, "wrist_3_link", "robotiq_grasp_frame")
        else:
            self.dt = 1 / 120
            self.path = "/World/Franka"
            self.world = World(physics_dt=self.dt, rendering_dt=self.dt, stage_units_in_meters=1.0)
            self.world.scene.add(
                FixedCuboid(
                    "/World/Ground",
                    name="ground",
                    position=np.array([0.0, 0.0, -0.05]),
                    scale=np.array([10.0, 10.0, 0.1]),
                )
            )
            self.world.scene.add(
                FixedCuboid(
                    "/World/Table",
                    name="table",
                    position=np.array([0.35, 0.0, 0.2]),
                    scale=np.array([0.9, 0.8, 0.4]),
                )
            )
            add_reference_to_stage(str(root / "asserts/robots/franka/franka.usd"), self.path)
            self.robot = self.world.scene.add(
                SingleArticulation(self.path, name="franka", position=np.array([0.0, 0.0, 0.4]))
            )
            self.world.reset()
            home = np.array([0.0, -0.785, 0.0, -2.356, 0.0, 1.571, 0.785, 0.04, 0.04])
            self.robot.set_joints_default_state(positions=home)
            self.world.reset()
            controller_source = (
                self.config.isaacsim
                / "exts/isaacsim.robot.manipulators.examples/isaacsim/robot/manipulators/examples/franka/controllers/rmpflow_controller.py"
            )
            self.report["source_files"][str(controller_source)] = digest(controller_source)
            controller_class = extract_definition(
                controller_source,
                "RMPFlowController",
                {"mg": mg, "SingleArticulation": SingleArticulation},
                expected_file_sha256=digest(controller_source),
            )
            self.controller = controller_class("a42_franka_rmpflow", self.robot, physics_dt=self.dt)
            self.arm_names = [f"panda_joint{i}" for i in range(1, 8)]
            self.finger_names = ["panda_finger_joint1", "panda_finger_joint2"]
            config = mg.interface_config_loader.load_supported_motion_policy_config(
                "Franka", "RMPflow"
            )
            self.urdf = Path(config["urdf_path"])
            for name in ("urdf_path", "robot_description_path", "rmpflow_config_path"):
                path = Path(config[name])
                self.report["source_files"][str(path)] = digest(path)
            self.tcp_body = "panda_link8"
            self.tcp_offset = self.fixed_chain(self.urdf, self.tcp_body, "right_gripper")
        self.arm_indices = np.array([self.robot.get_dof_index(n) for n in self.arm_names])
        self.finger_indices = np.array([self.robot.get_dof_index(n) for n in self.finger_names])
        self.body_index = self.robot._articulation_view.body_names.index(self.tcp_body)
        self.home = np.asarray(self.robot.get_joint_positions()).copy()
        self.target = self.home.copy()
        self.command = self.home.copy()
        self.joint_limits = {
            j.attrib["name"]: [
                float(j.find("limit").get("lower")),
                float(j.find("limit").get("upper")),
            ]
            for j in ET.parse(self.urdf).getroot().findall("joint")
            if j.find("limit") is not None and j.find("limit").get("lower") is not None
        }
        self.initialized = True
        self.protect_layers()
        self.report.update(
            physics_hz=round(1 / self.dt),
            contact_grasp_validated=False,
            scope="Isolated fixed arm joint/TCP/gripper primitives; no object transport or assembly",
            runtime_robot_pose_writes=0,
            runtime_joint_position_writes=0,
        )
        if not self.stop()["stopped"]:
            raise RuntimeError("Arm failed its measured startup stationary gate")
        self.report["startup_state"] = self.measure()
        write_json(self.output / "backend.json", self.report)

    @staticmethod
    def fixed_chain(urdf: Path, parent: str, target: str) -> Any:
        import numpy as np
        from scipy.spatial.transform import Rotation

        children = {
            j.find("child").get("link"): j for j in ET.parse(urdf).getroot().findall("joint")
        }
        result = np.eye(4)
        current = target
        while current != parent:
            joint = children[current]
            if joint.get("type") != "fixed":
                raise RuntimeError("TCP offset crosses a non-fixed joint")
            origin = joint.find("origin")
            transform = np.eye(4)
            if origin is not None:
                transform[:3, 3] = np.fromstring(origin.get("xyz", "0 0 0"), sep=" ")
                transform[:3, :3] = Rotation.from_euler(
                    "xyz", np.fromstring(origin.get("rpy", "0 0 0"), sep=" ")
                ).as_matrix()
            result = transform @ result
            current = joint.find("parent").get("link")
        return result

    def mount_ur5e(self) -> None:
        """Apply the existing native reproduction's initialization-only mount fix."""
        import numpy as np
        from pxr import Gf, UsdGeom, UsdPhysics
        from scipy.spatial.transform import Rotation

        stage = self.world.stage
        root = UsdGeom.Xformable(stage.GetPrimAtPath(self.path))
        for operation in root.GetOrderedXformOps():
            if operation.GetOpType() == UsdGeom.XformOp.TypeTranslate:
                operation.Set(Gf.Vec3d(0, 0, 0))
        rotation = np.eye(3)
        for name in ("wrist_3_flange", "flange_tool0"):
            joint = UsdPhysics.FixedJoint(
                stage.GetPrimAtPath(self.path + "/root_joint/joints/" + name)
            )
            q0, q1 = joint.GetLocalRot0Attr().Get(), joint.GetLocalRot1Attr().Get()
            matrix0 = Rotation.from_quat([*q0.GetImaginary(), q0.GetReal()]).as_matrix()
            matrix1 = Rotation.from_quat([*q1.GetImaginary(), q1.GetReal()]).as_matrix()
            rotation = rotation @ matrix0 @ matrix1.T
        quat = Rotation.from_matrix(rotation).as_quat()
        UsdPhysics.FixedJoint(
            stage.GetPrimAtPath(self.path + "/joints/robot_gripper_joint")
        ).CreateLocalRot0Attr(Gf.Quatf(float(quat[3]), *map(float, quat[:3])))
        cache = UsdGeom.XformCache()
        mounted = []
        for prim in stage.Traverse():
            if str(prim.GetPath()).startswith(self.path + "/") and prim.HasAPI(
                UsdPhysics.RigidBodyAPI
            ):
                matrix = Gf.Matrix4d(cache.GetLocalToWorldTransform(prim))
                matrix.SetTranslateOnly(matrix.ExtractTranslation() + Gf.Vec3d(0, 0, 0.4))
                mounted.append((prim, matrix))
        for prim, matrix in mounted:
            transform = UsdGeom.Xformable(prim)
            transform.ClearXformOpOrder()
            transform.SetResetXformStack(True)
            transform.AddTransformOp(opSuffix="a42InitialMount").Set(matrix)
        UsdPhysics.FixedJoint(
            stage.GetPrimAtPath(self.path + "/root_joint/root_joint")
        ).CreateLocalPos0Attr(Gf.Vec3f(0, 0, 0.4))
        self.report["initial_mount_adapter"] = {
            "rigid_bodies": len(mounted),
            "height_m": 0.4,
            "origin": "existing ur5_pick_place_601_v2 reviewed initialization; no source USD save",
        }

    def tcp(self) -> Any:
        import numpy as np
        from scipy.spatial.transform import Rotation

        row = np.asarray(
            self.robot._articulation_view._physics_view.get_link_transforms()[0, self.body_index]
        )
        transform = np.eye(4)
        transform[:3, 3] = row[:3]
        transform[:3, :3] = Rotation.from_quat(row[3:7]).as_matrix()
        return transform @ self.tcp_offset

    def measure(self) -> dict[str, Any]:
        self.owner_only()
        import numpy as np

        q = np.asarray(self.robot.get_joint_positions())
        dq = np.asarray(self.robot.get_joint_velocities())
        tcp = self.tcp()
        if not np.isfinite(np.r_[q, dq, tcp.reshape(-1)]).all():
            raise RuntimeError("Non-finite physical arm measurement")
        return {
            "joint_names": self.arm_names,
            "joint_positions_rad": q[self.arm_indices].tolist(),
            "finger_positions": q[self.finger_indices].tolist(),
            "tcp_world_matrix": tcp.tolist(),
            "position_xyz_m": tcp[:3, 3].tolist(),
            "joint_velocities_rad_s": dq.tolist(),
            "max_joint_speed_rad_s": float(np.max(np.abs(dq))),
            "world_step": int(self.world.current_time_step_index),
            "physics_hz": round(1 / self.dt),
            "contact_grasp_validated": False,
        }

    def tick(self, tcp_target=None) -> None:
        import numpy as np
        from scipy.spatial.transform import Rotation

        if self.checkpoint is not None:
            self.checkpoint(self.measure())
        if tcp_target is not None and self.profile == "ur5e":
            # The original RMP attraction can settle short of millimetre goals.
            # Use measured PhysX TCP Jacobians for this bounded local servo,
            # retaining the asset drives, limits and physical state.
            current_pose = self.tcp()
            jacobians = np.asarray(self.robot._articulation_view._physics_view.get_jacobians())
            jacobian = jacobians[0, self.body_index - 1][:, self.arm_indices].copy()
            offset = current_pose[:3, :3] @ (self.tcp_offset[:3, :3].T @ self.tcp_offset[:3, 3])
            skew = np.array(
                [[0, -offset[2], offset[1]], [offset[2], 0, -offset[0]], [-offset[1], offset[0], 0]]
            )
            jacobian[:3] -= skew @ jacobian[3:]
            error = np.r_[
                tcp_target[:3, 3] - current_pose[:3, 3],
                Rotation.from_matrix(tcp_target[:3, :3] @ current_pose[:3, :3].T).as_rotvec(),
            ]
            delta = jacobian.T @ np.linalg.solve(jacobian @ jacobian.T + 0.0001 * np.eye(6), error)
            q = np.asarray(self.robot.get_joint_positions()).copy()
            command = q[self.arm_indices] + np.clip(delta, -0.008, 0.008)
            for index, name in enumerate(self.arm_names):
                command[index] = np.clip(command[index], *self.joint_limits[name])
            self.robot.get_articulation_controller().apply_action(
                self.Action(joint_positions=command, joint_indices=self.arm_indices)
            )
            self.robot.get_articulation_controller().apply_action(
                self.Action(
                    joint_positions=self.target[self.finger_indices],
                    joint_indices=self.finger_indices,
                )
            )
        elif tcp_target is not None:
            action = self.controller.forward(
                target_end_effector_position=tcp_target[:3, 3],
                target_end_effector_orientation=Rotation.from_matrix(tcp_target[:3, :3]).as_quat()[
                    [3, 0, 1, 2]
                ],
            )
            self.robot.get_articulation_controller().apply_action(action)
            self.robot.get_articulation_controller().apply_action(
                self.Action(
                    joint_positions=self.target[self.finger_indices],
                    joint_indices=self.finger_indices,
                )
            )
        else:
            current = np.asarray(self.robot.get_joint_positions())
            self.command += np.clip(self.target - self.command, -0.35 * self.dt, 0.35 * self.dt)
            indices = np.r_[self.arm_indices, self.finger_indices]
            command = np.clip(
                self.command[indices], current[indices] - 0.10, current[indices] + 0.10
            )
            self.robot.get_articulation_controller().apply_action(
                self.Action(joint_positions=command, joint_indices=indices)
            )
        self.world.step(render=False)
        self.observe(self.measure())

    def perform(self, tool: str, params: dict, checkpoint) -> dict:
        self.owner_only()
        import numpy as np
        from scipy.spatial.transform import Rotation

        self.checkpoint = checkpoint
        operation = tool.rsplit(".", 1)[-1]
        target_pose = None
        try:
            current = np.asarray(self.robot.get_joint_positions()).copy()
            self.target = current.copy()
            self.command = current.copy()
            if operation == "move_eef":
                self.controller.reset()
                target_pose = self.tcp().copy()
                target_pose[:3, 3] += [params["dx_m"], params["dy_m"], params["dz_m"]]
            elif operation == "set_gripper":
                self.target[self.finger_indices] = (
                    (0.04 if params["opened"] else 0.008)
                    if self.profile == "franka"
                    else (0.0 if params["opened"] else 0.55)
                )
            else:
                self.target[self.arm_indices] = (
                    self.home[self.arm_indices]
                    if operation == "home"
                    else current[self.arm_indices] + params["delta_rad"]
                )
                for name, index in zip(self.arm_names, self.arm_indices):
                    low, high = self.joint_limits[name]
                    if not low <= self.target[index] <= high:
                        raise ValueError("Target violates original URDF joint limit: " + name)
            stable = 0
            for _ in range(round(20 / self.dt)):
                self.tick(target_pose)
                measured = self.measure()
                indices = np.r_[self.arm_indices, self.finger_indices]
                error = (
                    float(np.linalg.norm(self.tcp()[:3, 3] - target_pose[:3, 3]))
                    if target_pose is not None
                    else float(
                        np.max(
                            np.abs(
                                np.asarray(self.robot.get_joint_positions())[indices]
                                - self.target[indices]
                            )
                        )
                    )
                )
                orientation_error = (
                    float(
                        np.linalg.norm(
                            Rotation.from_matrix(
                                target_pose[:3, :3] @ self.tcp()[:3, :3].T
                            ).as_rotvec()
                        )
                    )
                    if target_pose is not None
                    else 0.0
                )
                stable = (
                    stable + 1
                    if error < (0.005 if target_pose is not None else 0.012)
                    and orientation_error < 0.03
                    and measured["max_joint_speed_rad_s"] < 0.06
                    else 0
                )
                if stable >= 15:
                    return {
                        "passed": True,
                        "operation": operation,
                        "measured_error": error,
                        "orientation_error_rad": orientation_error,
                        "error_unit": "m"
                        if target_pose is not None
                        else "rad or finger coordinate",
                        "contact_grasp_validated": False,
                    }
            raise TimeoutError("Arm failed measured convergence without changing its tolerance")
        finally:
            self.checkpoint = None
            # On success or interruption, hold actual configuration, never write joint state.
            self.target = np.asarray(self.robot.get_joint_positions()).copy()
            self.command = self.target.copy()

    def stop(self) -> dict:
        self.owner_only()
        self.checkpoint = None
        stable = 0
        for index in range(round(3 / self.dt)):
            self.tick()
            state = self.measure()
            stable = stable + 1 if state["max_joint_speed_rad_s"] < 0.06 else 0
            if stable >= 15:
                return {"stopped": True, "stop_steps": index + 1, "measured_state": state}
        return {"stopped": False, "measured_state": self.measure()}
