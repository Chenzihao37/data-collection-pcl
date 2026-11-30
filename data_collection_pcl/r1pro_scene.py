"""R1Pro navigates and transports a physically grasped part in a validated workcell."""

from __future__ import annotations

import math
import os
import uuid

import numpy as np

from .config import digest, write_json
from .contact_pick_trial import ContactEvidence, phase_row
from .contracts import (
    R1_SCENE_DRAWER,
    R1_SCENE_INSERT,
    R1_SCENE_SERVICE,
    R1_SCENE_STACK,
    R1_SCENE_TOOLS,
)
from .generated_scene import ValidatedScenes, bounds
from .r1pro_backend import R1ProBackend
from .r1pro_pick_place import R1Block
from .scene_recording import NativeSceneRecorder


class R1SceneBackend(R1ProBackend):
    def initialize(self):
        self.scenes = ValidatedScenes(os.environ["ISAAC_SCENE_DEPLOYMENT"], approval_key="a42_r1pro_assets")
        self.scene_id = None
        self.evidence = None

    def measure(self):
        return super().measure() if self.initialized else {"scene_loaded": False, "world_step": 0, "control_hz": 30}

    def stop(self):
        return super().stop() if self.initialized else {"stopped": True, "measured_state": self.measure()}

    def close(self):
        if hasattr(self, "og"):
            super().close()

    def workcell(self, source, entities, object_id, target_id, tool):
        from pxr import Usd, UsdGeom

        stage = Usd.Stage.Open(str(source))
        if UsdGeom.GetStageUpAxis(stage) != "Z" or abs(UsdGeom.GetStageMetersPerUnit(stage) - 1.) > 1e-8:
            raise ValueError("Expected a validated metre-scale Z-up workcell")
        rows = {row["id"]: row for row in entities}
        pickup_id = rows[object_id]["support_id"]
        if pickup_id == target_id:
            raise ValueError("Use distinct source and destination supports")
        self.stacking = tool == R1_SCENE_STACK
        self.inserting = tool == R1_SCENE_INSERT
        self.compound = self.stacking or self.inserting
        task_entities = {object_id: "block", pickup_id: "pickup", target_id: "receiving"}
        approvals = dict(block="block", pickup="pickup", receiving="receiving")
        if self.compound:
            target_riser_id = rows[target_id]["support_id"]
            source_table_id = rows[pickup_id]["support_id"]
            target_table_id = rows[target_riser_id]["support_id"]
            if source_table_id == target_table_id or target_table_id not in rows or source_table_id not in rows:
                raise ValueError("Use two distinct work tables")
            task_entities.update({source_table_id: "source_table", target_table_id: "target_table",
                                  target_riser_id: "target_riser"})
            approvals.update(pickup="pickup_riser", target_riser="target_riser",
                             source_table="station_table", target_table="station_table",
                             receiving="stack_base" if self.stacking else "socket")
        if self.inserting:
            approvals["block"] = "peg"
        self.boxes = {}
        self.components = {}
        for entity, role in task_entities.items():
            row = rows[entity]
            if self.scenes.assets.get(row["asset_id"]) != approvals[role] or abs(row["yaw_deg"]) > .1:
                raise ValueError("R1Pro requires registered axis-aligned task assets")
            path = f"/World/Objects/{entity}"
            self.boxes[role] = bounds(stage, path)
            meshes = [prim for prim in Usd.PrimRange(stage.GetPrimAtPath(path)) if prim.IsA(UsdGeom.Mesh)]
            if not meshes:
                raise ValueError("The workcell asset has no usable contact geometry")
            self.components[role] = []
            for prim in meshes:
                colors = UsdGeom.Mesh(prim).GetDisplayColorAttr().Get()
                color = [*map(float, colors[0]), 1.] if colors else [.4, .45, .52, 1.]
                shape = bounds(stage, str(prim.GetPath()))
                suffix = str(prim.GetName()).lower() if len(meshes) > 1 else ""
                self.components[role].append((suffix, shape, color))
        self.support_box = self.boxes["receiving"]
        if self.inserting:
            self.support_box = next(shape for name, shape, _ in self.components["receiving"] if name == "seat")
        self.socket_entry_z = self.boxes["receiving"][1][2] if self.inserting else None
        center = np.mean(self.boxes["block"], axis=0)
        target = np.mean(self.boxes["receiving"], axis=0)
        target[2] = self.support_box[1][2] + (self.boxes["block"][1][2] - center[2])
        side = 1. if center[1] >= 0. else -1.
        self.arm = "left" if side > 0 else "right"
        self.dock = center[:2] - [.56, side * .51]
        self.spawn = self.dock - [.34, 0.]
        self.last_dock = self.dock.copy()
        target_height_change = abs(target[2] - center[2])
        if abs(center[2] - 1.37) > .014 or target_height_change > (.054 if self.compound else .012):
            raise ValueError("Support height is outside R1Pro's calibrated grasp band")
        if abs(target[0] - center[0]) > .018:
            raise ValueError("Use receiving and source pedestals on the same front line")
        if tool == R1_SCENE_SERVICE and not .10 <= side * (center[1] - target[1]) <= .16:
            raise ValueError("Choose the adjacent station pad on the inward side")
        if tool != R1_SCENE_SERVICE:
            self.last_dock[1] = target[1] - side * .38
            if not .30 <= abs(self.last_dock[1] - self.dock[1]) <= .72:
                raise ValueError("The receiving pedestal must require a bounded lateral drive")
        route = np.vstack([self.spawn, self.dock, self.last_dock])
        low, high = route.min(axis=0) - [.36, .32], route.max(axis=0) + [.38, .32]
        floor = bounds(stage, "/World/Architecture/Floor")
        if (low < floor[0][:2]).any() or (high > floor[1][:2]).any():
            raise ValueError("The R1Pro lane must fit on the generated floor")
        self.scenery = []
        for entity in rows.keys() - task_entities.keys():
            path = f"/World/Objects/{entity}"
            a, b = bounds(stage, path)
            if (a[:2] < high).all() and (b[:2] > low).all():
                raise ValueError(f"Scenery obstructs the R1Pro lane: {entity}")
            self.scenery.append(path)
        for prim in stage.GetPrimAtPath("/World/Architecture").GetChildren():
            if prim.GetName().endswith("Wall"):
                a, b = bounds(stage, str(prim.GetPath()))
                if (a[:2] < high).all() and (b[:2] > low).all():
                    raise ValueError("A wall obstructs the R1Pro lane")
                self.scenery.append(str(prim.GetPath()))
        return center, target

    def configure_environment(self, config):
        robot = config["robots"][0]
        robot.update(grasping_mode="physical", position=[*self.spawn.tolist(), 0.])
        config["objects"] = []
        for role, shapes in self.components.items():
            for suffix, (low, high), color in shapes:
                name = f"a42_{role}"
                if suffix and (role != "receiving" or suffix != "seat"):
                    name += f"_{suffix}"
                dynamic = role == "block" or (role == "receiving" and self.stacking)
                config["objects"].append(dict(type="PrimitiveObject", name=name,
                    primitive_type="Cube", scale=(high - low).tolist(), position=((high + low) / 2).tolist(),
                    fixed_base=not dynamic, rgba=color))

    def add_scenery(self, source):
        from pxr import Usd, UsdGeom, UsdPhysics

        with self.og.sim.editing_usd():
            stage = self.og.sim.stage
            for path in self.scenery:
                ref = UsdGeom.Xform.Define(stage, "/World/A42Scenery/" + path.rsplit("/", 1)[-1]).GetPrim()
                ref.GetReferences().AddReference(str(source), path)
                # The collision-free lane is verified against the source geometry.
                # Scene objects here preserve their authored materials and transform.
                for prim in Usd.PrimRange(ref):
                    if prim.HasAPI(UsdPhysics.CollisionAPI) and not prim.IsInstanceProxy():
                        UsdPhysics.CollisionAPI(prim).CreateCollisionEnabledAttr(False)
                    if prim.HasAPI(UsdPhysics.RigidBodyAPI) and not prim.IsInstanceProxy():
                        UsdPhysics.RigidBodyAPI(prim).CreateRigidBodyEnabledAttr(False)

    def step(self, *args, **kwargs):
        if self.evidence is not None:
            self.evidence.start_tick()
        result = super().step(*args, **kwargs)
        if self.evidence is not None:
            self.evidence.observe(self.phase)
        return result

    def drive(self, goal, dimension, holding=False):
        import torch

        directions = (("backward", "forward"), ("right", "left"))[dimension]
        stable = 0
        for _ in range(340):
            state = self.measure()
            error = goal[dimension] - state["position_xyz_m"][dimension]
            reached = abs(error) < .013
            primitive = "stop" if reached else directions[error > 0.]
            action = self.base.action(primitive)
            if holding:
                grasp = self.arms._action(self.arm, torch.zeros(6), -1.)
                offset = 0
                for name in self.robot.controllers:
                    width = self.nav.command_dim(self.robot, name)
                    if name != "base":
                        action[offset:offset + width] = grasp[offset:offset + width]
                    offset += width
            self.step(action)
            if holding and self.evidence.position()[2] - self.evidence.center[2] < .03:
                raise RuntimeError("R1Pro lost the lifted workpiece during transport")
            stable = stable + 1 if reached and state["linear_speed_m_s"] < .024 else 0
            if stable >= 6:
                if abs(state["yaw_rad"]) > .05 or abs(goal[1 - dimension] - state["position_xyz_m"][1 - dimension]) > .04:
                    raise RuntimeError("R1Pro drifted outside the checked approach lane")
                return state["position_xyz_m"]
        raise TimeoutError("R1Pro did not reach the docking band")

    @staticmethod
    def launch_kit(*, gpu_dynamics=False):
        # Kit must own the USD bindings before Python imports pxr schemas.
        import omnigibson as og
        from omnigibson.macros import gm
        from omnigibson.simulator import _launch_app

        gm.USE_GPU_DYNAMICS = gpu_dynamics
        gm.ENABLE_FLATCACHE = True
        if not og.app:
            og.app = _launch_app()
        return og

    def start_kit(self):
        self.og = self.launch_kit()

    def perform(self, tool, params, checkpoint):
        self.owner_only()
        if tool not in R1_SCENE_TOOLS or self.scene_id is not None:
            raise ValueError("Use a fresh R1Pro scene runtime for each workcell")
        if tool == R1_SCENE_DRAWER:
            from .r1pro_drawer import perform_drawer_cycle

            return perform_drawer_cycle(self, tool, params, checkpoint)
        source, sha, entities = self.scenes.read(params["scene_id"])
        self.start_kit()
        center, goal = self.workcell(source, entities, params["object_id"], params["target_id"], tool)
        self.scene_id = params["scene_id"]
        checkpoint(self.measure())
        super().initialize()
        self.add_scenery(source)
        from isaacsim.core.api.materials import PhysicsMaterial
        from pxr import PhysxSchema

        block = self.env.scene.object_registry("name", "a42_block")
        receiving = self.env.scene.object_registry("name", "a42_receiving")
        measured = R1Block(block)
        if np.linalg.norm(measured.get_world_pose()[0] - center) > .012:
            raise RuntimeError("R1Pro workpiece did not settle on its source pedestal")
        block.root_link.mass = .025
        actor = block.root_link.prim_path
        with self.og.sim.editing_usd():
            material = PhysicsMaterial(prim_path=f"{block.prim_path}/Looks/contact",
                                       static_friction=1.25, dynamic_friction=1., restitution=0.)
            PhysxSchema.PhysxContactReportAPI.Apply(block.root_link.prim).CreateThresholdAttr(0.)
        for mesh in block.root_link.collision_meshes.values():
            mesh.apply_physics_material(material)
        capture = self.output / f"r1-scene-{uuid.uuid4().hex}"
        capture.mkdir()
        report = {"profile": "r1pro", "tool": tool, **params, "scene_sha256": sha,
                  "recording_id": capture.name, "passed": False, "phases": [], "arm": self.arm}
        stack_base = R1Block(receiving) if self.stacking else None
        base_initial = stack_base.get_world_pose()[0] if stack_base is not None else None
        tracked = [str(actor)]
        if stack_base is not None:
            tracked.append(str(receiving.root_link.prim_path))
        recorder = NativeSceneRecorder(self, "r1pro", capture, extra_paths=tracked)
        recorder.begin({"invocation_id": "mobile"})

        def observe(state):
            checkpoint(state)
            recorder.sample(state)

        self.checkpoint = observe
        self.phase = "approach"
        position = measured.get_world_pose()[0]
        grip = position + [.016, 0., 0.]
        lifted = np.array([0., 0., .085])
        report_file = capture / "execution.json"
        try:
            initial = self.measure()["position_xyz_m"]
            docked = self.drive(self.dock, 0)
            self.evidence = ContactEvidence(measured, position, goal - position,
                [(f"{self.arm}_gripper_finger_link1",), (f"{self.arm}_gripper_finger_link2",)], actor,
                support_path=receiving.root_link.prim_path)
            self.evidence.subscribe()
            self.phase_move("approach", grip + [-.054, 0., .05], 1., report, report_file)
            self.phase_move("descend", grip, 1., report, report_file)
            self.phase_move("close", None, -1., report, report_file)
            self.phase_move("lift", grip + lifted, -1., report, report_file)
            carry_distance = 0.
            if tool != R1_SCENE_SERVICE:
                self.phase = "transfer"
                carried_to = self.drive(self.last_dock, 1, holding=True)
                carry_distance = abs(carried_to[1] - docked[1])
            # One finger may move the part sideways as it closes. Center the
            # measured workpiece over the destination using the observed offset.
            tcp = np.asarray(self.measure()["eef_world_positions"][self.arm])
            place = goal + tcp - self.evidence.position()
            # Keep the part clear at the receiving table, including above a block
            # already on it. For insertion the finger tips release above the seat.
            above_goal = place + [0., 0., .058] if self.compound else place + lifted
            self.phase_move("transfer", above_goal, -1., report, report_file)
            if self.inserting:
                # Recenter after carrying. Release just above the guide so the
                # fingers clear its rim and the peg settles through the opening.
                tcp = np.asarray(self.measure()["eef_world_positions"][self.arm])
                place = goal + tcp - self.evidence.position()
            clearance = .036 if self.inserting else .010
            self.phase_move("lower", place + [0., 0., clearance], -1., report, report_file)
            self.phase_move("release", None, 1., report, report_file)
            self.phase_move("retreat", place + [-.052, 0., .065], 1., report, report_file)
            retained = self.verify_resting_block(measured, stack_base)
            report.update(self.evidence.verdict())
            if stack_base is not None:
                drift = float(np.linalg.norm(stack_base.get_world_pose()[0] - base_initial))
                report["lower_block_drift_m"] = drift
                report["passed"] &= drift <= .008
            if self.inserting:
                final, orientation = measured.get_world_pose()
                half_height = self.part_extent(orientation)[2]
                depth = float(self.socket_entry_z - (final[2] - half_height))
                lateral = float(np.linalg.norm(final[:2] - goal[:2]))
                report["insertion"] = {"depth_m": depth, "lateral_error_m": lateral}
                report["passed"] &= depth >= .024 and lateral <= .006
            report.update(approach_m=docked[0] - initial[0], loaded_travel_m=carry_distance,
                          target_support_contact_samples=self.evidence.support_contact_frames,
                          target_supported_samples=retained, source_revision_unchanged=digest(source) == sha)
            stopped = self.stop()
            report["passed"] &= (report["approach_m"] > .28 and retained >= 12
                and report["source_revision_unchanged"] and stopped["stopped"]
                and (tool == R1_SCENE_SERVICE or carry_distance >= .26))
            report["contact_grasp_validated"] = report["passed"]
            return report
        finally:
            self.checkpoint = None
            if self.evidence is not None:
                self.evidence.subscription = None
                self.evidence = None
            recorder.finish(self.measure())
            report["recording_sha256"] = digest(capture / "native_scene/mobile.jsonl")
            write_json(report_file, report)

    def part_extent(self, quat):
        from scipy.spatial.transform import Rotation

        part_low, part_high = self.boxes["block"]
        return np.abs(Rotation.from_quat(quat).as_matrix()) @ ((part_high - part_low) / 2)

    def verify_resting_block(self, measured, stack_base=None):
        low, high = self.support_box
        supported = 0
        self.phase = "settle"
        for _ in range(18):
            self.step(self.base.action("stop"))
            position, orientation = measured.get_world_pose()
            extent = self.part_extent(orientation)
            offset = 0. if stack_base is None else stack_base.get_world_pose()[0] - (low + high) / 2
            a, b = low + offset, high + offset
            inside = ((position[:2] - extent[:2] >= a[:2] - .001).all()
                      and (position[:2] + extent[:2] <= b[:2] + .001).all())
            on_top = abs(position[2] - extent[2] - b[2]) < .004
            supported += bool(inside and on_top and np.linalg.norm(measured.get_linear_velocity()) < .012)
        return supported

    def phase_move(self, label, point, gripper, report, report_file, *, attitude=None, vertical_clearance_m=0.):
        self.phase = label
        before = self.evidence.total_contact_frames
        tracking = {}
        if point is None:
            self.arms.set_gripper(self.arm, close=gripper < 0, steps=35)
        else:
            start, _ = self.robot.get_eef_pose(arm=self.arm)
            distance = float(np.linalg.norm(np.asarray(point) - np.asarray(start.cpu())))
            # The native primitive's default budget is sized for short
            # workcell moves. Allow longer transfers to settle at the same
            # Cartesian tolerance after crossing between different heights.
            max_steps = min(600, max(220, 120 + math.ceil(distance / .002)))
            tracking = {"tcp_target_xyz": np.asarray(point).tolist(), "move_max_control_steps": max_steps}
            if attitude is None:
                self.arms.move_to(self.arm, point, tolerance=.006, max_steps=max_steps, gripper=gripper)
            else:
                from .r1pro_drawer import step_tool_pose

                for _ in range(max_steps):
                    position_error, angle_error = step_tool_pose(self, point, attitude, gripper)
                    within_grasp_height = False
                    if vertical_clearance_m and position_error < .012 and angle_error < .055:
                        actual, _ = self.robot.get_eef_pose(arm=self.arm)
                        error = np.asarray(actual) - point
                        within_grasp_height = (np.linalg.norm(error[:2]) < .004
                                               and 0. <= error[2] <= vertical_clearance_m)
                    if angle_error < .055 and (position_error < .006 or within_grasp_height):
                        break
                else:
                    raise RuntimeError(f"R1Pro {label} missed its pose: {position_error:.4f} m / {angle_error:.3f} rad")
                tracking.update(tcp_pose_error_m=position_error, tcp_angle_error_rad=angle_error)
        self.arms.settle(14, arm=self.arm, gripper=gripper)
        state = self.measure()
        phase_row(report, report_file, label, self.evidence, before, dict(tick=state["world_step"],
            tcp_world=state["eef_world_positions"][self.arm], finger_positions=state["gripper_joint_positions"][self.arm],
            **tracking))
