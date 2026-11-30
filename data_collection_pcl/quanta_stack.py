"""Contact-based, differential-drive stacking in a validated Quanta workcell."""

from __future__ import annotations

import math

import numpy as np
from scipy.spatial.transform import Rotation

from .contact_pick_trial import ContactEvidence
from .quanta_workcell import BASE_SIZE, PART_SIZE, PICK_DOCK_X
from .scene_recording import NativeSceneRecorder

SIDE = "left"
FINGERS = tuple((f"{SIDE}_arm_gripper_{name}_link",) for name in ("left", "right"))
# Measured from the native CAD finger collision envelopes in the TCP frame.
PAD_OFFSET = np.array([-.016, 0., .002])
STAGING_REVERSE_M = .56


class QuantaStack:
    """Execute one stacking episode with measured contact and release gates."""

    def __init__(self, backend, scene):
        self.backend, self.scene = backend, scene
        self.phase = None
        self.started = False

    def bind(self, stage):
        from isaacsim.core.prims import SingleRigidPrim
        from pxr import Gf, PhysxSchema, Usd, UsdGeom, UsdPhysics, UsdShade

        material = UsdShade.Material.Define(stage, "/World/A42Integration/PartFriction")
        physics = UsdPhysics.MaterialAPI.Apply(material.GetPrim())
        physics.CreateStaticFrictionAttr(1.2)
        physics.CreateDynamicFrictionAttr(1.)
        physics.CreateRestitutionAttr(0.)

        def collision(prim):
            UsdPhysics.CollisionAPI.Apply(prim)
            PhysxSchema.PhysxCollisionAPI.Apply(prim).CreateContactOffsetAttr(.002)
            UsdShade.MaterialBindingAPI.Apply(prim).Bind(
                material, UsdShade.Tokens.weakerThanDescendants, "physics",
            )

        for path in self.scene["tables"]:
            table = stage.GetPrimAtPath(path)
            table.SetInstanceable(False)
            for prim in Usd.PrimRange(table):
                if prim.IsA(UsdGeom.Mesh):
                    collision(prim)
                    UsdPhysics.MeshCollisionAPI.Apply(prim).CreateApproximationAttr("convexHull")

        def bind_part(path, size, mass):
            prim = stage.GetPrimAtPath(path)
            prim.SetInstanceable(False)
            for child in Usd.PrimRange(prim):
                if child.HasAPI(UsdPhysics.CollisionAPI):
                    child.RemoveAPI(UsdPhysics.CollisionAPI)
            UsdPhysics.RigidBodyAPI.Apply(prim)
            mass_api = UsdPhysics.MassAPI.Apply(prim)
            mass_api.CreateMassAttr(mass)
            mass_api.CreateCenterOfMassAttr(Gf.Vec3f(0., 0., float(size[2] / 2)))
            collider = UsdGeom.Cube.Define(stage, path + "/A42Collision")
            collider.CreateSizeAttr(1.)
            collider.AddTranslateOp().Set(Gf.Vec3d(0., 0., float(size[2] / 2)))
            collider.AddScaleOp().Set(Gf.Vec3d(*map(float, size)))
            collider.MakeInvisible()
            collision(collider.GetPrim())
            body = SingleRigidPrim(prim_path=path, name=prim.GetName())
            self.backend.world.scene.add(body)
            return prim, body

        part_path, base_path = self.scene["part_path"], self.scene["base_path"]
        prim, body = bind_part(part_path, PART_SIZE, .022)
        self.bottom, support_path = self.bind_target(stage, bind_part, base_path)
        PhysxSchema.PhysxContactReportAPI.Apply(prim).CreateThresholdAttr(0)

        class MeasuredPart:
            def get_world_pose(self):
                position, orientation = body.get_world_pose()
                w, x, y, z = orientation
                center = Rotation.from_quat([x, y, z, w]).apply([0., 0., PART_SIZE[2] / 2])
                return position + center, orientation

            def get_linear_velocity(self):
                return body.get_linear_velocity()

        start, goal = self.scene["part_center"], self.scene["goal"]
        self.evidence = ContactEvidence(MeasuredPart(), start, goal - start, FINGERS, part_path,
                                        support_path=support_path)
        self.evidence.subscribe()

    def bind_target(self, stage, bind_part, path):
        if self.scene["bare_table"]:
            return None, path
        _, block = bind_part(path, BASE_SIZE, .09)
        return block, path

    def before_tick(self):
        if self.started:
            self.evidence.start_tick()

    def after_tick(self):
        if not self.started:
            return
        q = self.backend.q
        self.evidence.observe(self.phase)
        if q.carry is not None:
            raise RuntimeError("Unexpected Quanta object attachment")
        if self.phase == "transfer" and self.evidence.position()[2] < self.scene["part_center"][2] + .025:
            raise RuntimeError("Quanta lost the carried workpiece")

    def grip(self, half_opening):
        q = self.backend.q
        targets = {}
        for finger, opening in (("left", half_opening), ("right", -half_opening)):
            name = f"{SIDE}_arm_gripper_{finger}_joint"
            mimic = q.gripper_mimics[name]
            motor = mimic["motor"]
            angle = -(opening + mimic["offset_m"]) / mimic["gearing_m_per_rad"]
            if motor in targets and not np.isclose(targets[motor], angle):
                raise RuntimeError("Inconsistent Quanta gripper mimic targets")
            targets[name], targets[motor] = opening, angle
        for name, target in targets.items():
            low, high = q.model.limits[name]
            if not low <= target <= high:
                raise ValueError(f"Gripper target exceeds the CAD joint limit: {name}")
        command_ticks = max(
            abs(target - q.command_q[q.indices[name]]) / (q.rate[q.indices[name]] * q.dt)
            for name, target in targets.items()
        )
        for name, target in targets.items():
            q.target_q[q.indices[name]] = target
        self.backend._step(math.ceil(command_ticks) + 60)

    def execute(self, checkpoint):
        robot, scene = self.backend, self.scene
        q = robot.q
        initial_bottom = np.array(self.bottom.get_world_pose()[0]) if self.bottom is not None else None
        paths = (scene["part_path"],) if scene["bare_table"] else (scene["part_path"], scene["base_path"])
        recorder = NativeSceneRecorder(robot, "quanta", robot.output, extra_paths=paths)
        recording_name = "scene-cross-table-place" if scene["bare_table"] else "scene-cross-table-stack"
        recorder.begin({"invocation_id": recording_name})

        def observe(state):
            recorder.sample(state)
            checkpoint(state)

        def move(goals, label):
            q._move_tcp(goals, np.eye(3), tolerance=.004, max_steps=1500, label=label)

        def drive(distance):
            return q.move_straight(distance, tolerance=.012, max_steps=6500)

        def turn(yaw):
            return q.turn_to_yaw(yaw, yaw_tolerance=.019, max_steps=6500)

        robot.action_start = robot.steps
        robot.checkpoint = observe
        self.started = True
        try:
            observe(robot.measure())
            q._fingers(True)
            lead_in = drive(.36)
            center = self.evidence.position()
            state = q.measure()
            remaining = center[0] - PICK_DOCK_X - state["position"][0]
            lift_joint = state["joint_positions"][q.indices["lift_joint"]]
            q._lift_only(lift_joint + center[2] - PAD_OFFSET[2] - state["tcp"][SIDE][2, 3])
            goals = {
                SIDE: center - PAD_OFFSET,
                "right": center + [-.034, -.532, -.002],
            }
            pregrasp = {side: point - [.067, 0., 0.] for side, point in goals.items()}
            move({side: point - [remaining, 0., 0.] for side, point in pregrasp.items()}, "stack_staging")
            walk = drive(remaining)
            move(pregrasp, "stack_pregrasp")
            move(goals, "stack_grasp_position")
            self.phase = "close"
            self.grip(.004)
            if self.evidence.total_contact_frames < 12:
                raise RuntimeError("No bilateral Quanta contact at workpiece closure")
            self.phase = "lift"
            move({side: point + [0., 0., .077] for side, point in goals.items()}, "stack_lift")
            if self.evidence.max_lift < .042 or self.evidence.lift_contact_frames < 12:
                raise RuntimeError("No sustained bilateral Quanta contact above the source table")

            grip_offset = self.evidence.position() - q.measure()["tcp"][SIDE][:3, 3]
            source_dock = q.measure()["position"].copy()
            target_dock = source_dock[:2] + [scene["goal"][0] - center[0], scene["lateral_m"]]
            self.phase = "transfer"
            navigation = [drive(-STAGING_REVERSE_M), turn(math.pi / 2)]
            navigation.append(drive((target_dock[1] - q.measure()["position"][1]) / 2))
            navigation.append(drive(target_dock[1] - q.measure()["position"][1]))
            navigation.append(turn(0.))
            navigation.append(drive(target_dock[0] - q.measure()["position"][0]))
            destination_dock = q.measure()["position"].copy()
            loaded_travel = float(destination_dock[1] - source_dock[1])
            if loaded_travel < scene["lateral_m"] - .07 or abs(destination_dock[1] - target_dock[1]) > .06:
                raise RuntimeError("Quanta missed the receiving lane")

            goals = {side: pose[:3, 3].copy() for side, pose in q.measure()["tcp"].items()}
            goals[SIDE] = scene["goal"] - grip_offset + [0., 0., .035]
            move(goals, "stack_over_base")
            self.phase = "lower"
            goals[SIDE][2] -= .031
            move(goals, "stack_lower")
            self.phase = "release"
            self.grip(.04)
            self.phase = "retreat"
            goals[SIDE] -= [.083, 0., 0.]
            move(goals, "stack_retreat")
            self.phase = "settle"
            robot._step(120)

            stopped = robot.stop()["stopped"]
            result = self.evidence.verdict()
            upper, upper_q = self.evidence.block.get_world_pose()
            common = {**result, "contact_grasp_validated": True, "loaded_travel_m": loaded_travel,
                      "target_supported_samples": self.evidence.released_support_frames,
                      "approach": [lead_in, walk], "loaded_navigation": navigation,
                      "recording_name": recording_name, "recording_id": robot.output.parent.parent.name}
            supported = result["passed"] and stopped and self.evidence.released_support_frames >= 30
            if scene["bare_table"]:
                height_error = abs(float(upper[2] - scene["goal"][2]))
                if not supported or height_error > .005:
                    raise RuntimeError("Quanta placement did not settle on the receiving tabletop")
                return {**common, "placement_height_error_m": height_error}
            bottom, bottom_q = self.bottom.get_world_pose()
            # Isaac returns a scalar-first quaternion. Dot each local up
            # vector with world up; yaw does not affect an upright stack.
            tilt = max(math.acos(float(np.clip(1 - 2 * (q[1]**2 + q[2]**2), -1., 1.)))
                       for q in (upper_q, bottom_q))
            xy_error = float(np.linalg.norm(upper[:2] - bottom[:2]))
            separation = float(upper[2] - bottom[2])
            lower_drift = float(np.linalg.norm(bottom - initial_bottom))
            if not (supported and xy_error <= .018 and lower_drift <= .008 and tilt <= math.radians(12)
                    and abs(separation - (BASE_SIZE[2] + PART_SIZE[2] / 2)) <= .005):
                raise RuntimeError("Quanta stacking did not meet measured support or final-pose gates")
            return {
                **common,
                "stack_xy_error_m": xy_error, "lower_block_drift_m": lower_drift,
                "stack_max_tilt_deg": math.degrees(tilt),
            }
        finally:
            robot.checkpoint = None
            self.started = False
            recorder.finish(robot.measure())

    def diagnostics(self):
        if not hasattr(self, "evidence"):
            return {"last_phase": self.phase}
        return {
            **self.evidence.verdict(), "last_phase": self.phase,
            "target_supported_samples": self.evidence.released_support_frames,
        }
