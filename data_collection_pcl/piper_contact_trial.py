"""PiperGo2 arm contact trial on a fixed-base fixture using the reviewed IK waypoints."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .config import digest
from .contact_pick_trial import BLOCK, ContactFixture, phase_row
from .scene_recording import NativeSceneRecorder
from .standalone import StandaloneBackend

REPRO = Path("/home/user/work/_reproduce_isaac601_20261014/inventory/piper_pick_result.json")


class PiperArmTrial(StandaloneBackend):
    def __init__(self, config, output):
        super().__init__(config, output, "pipergo2")

    def initialize(self):
        self.start_app()
        from isaacsim.core.api import World
        from isaacsim.core.api.objects import FixedCuboid
        from isaacsim.core.prims import SingleArticulation
        from isaacsim.core.utils.stage import add_reference_to_stage
        from isaacsim.core.utils.types import ArticulationAction
        from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics

        self.Action = ArticulationAction
        self.world = World(physics_dt=1 / 120, rendering_dt=1 / 60, stage_units_in_meters=1)
        world = self.world
        world.scene.add(FixedCuboid("/World/Ground", name="ground", position=np.array([0., 0., -.05]),
                                   scale=np.array([10., 10., .1])))
        self.path = "/World/Piper"
        asset = self.config.source_root / "asserts/robots/pipergo2/pipergo2.usd"
        add_reference_to_stage(str(asset), self.path)
        robot = world.stage.GetPrimAtPath(self.path)
        cache = UsdGeom.XformCache()
        for prim in Usd.PrimRange(robot):
            if not prim.HasAPI(UsdPhysics.RigidBodyAPI):
                continue
            matrix = Gf.Matrix4d(cache.GetLocalToWorldTransform(prim))
            matrix.SetTranslateOnly(matrix.ExtractTranslation() + Gf.Vec3d(0, 0, .35))
            transform = UsdGeom.Xformable(prim)
            transform.ClearXformOpOrder()
            transform.SetResetXformStack(True)
            transform.AddTransformOp(opSuffix="armFixtureMount").Set(matrix)
        joint = UsdPhysics.FixedJoint.Define(world.stage, self.path + "/A42ArmFixture")
        joint.CreateBody1Rel().SetTargets([Sdf.Path(self.path + "/trunk")])
        joint.CreateLocalPos0Attr(Gf.Vec3f(0, 0, .35))
        self.robot = world.scene.add(SingleArticulation(self.path, name="piper", position=np.array([0, 0, .35])))
        world.reset()
        self.arm_idx = np.array([self.robot.get_dof_index(f"piper_j{i}") for i in range(1, 7)])
        self.grip_idx = np.array([self.robot.get_dof_index(f"piper_j{i}") for i in (7, 8)])
        self.leg_idx = []
        self.seed = self.robot.get_joint_positions().copy()
        for part, value in [("hip", 0.), ("thigh", .8), ("calf", -1.5)]:
            for leg in ("FL", "FR", "RL", "RR"):
                index = self.robot.get_dof_index(f"{leg}_{part}_joint")
                self.seed[index] = value
                self.leg_idx.append(index)
        self.seed[self.arm_idx] = [.15, 1.55, -.95, 0., 1.05, 0.]
        self.seed[self.grip_idx] = [.032, -.032]
        self.robot.set_joints_default_state(positions=self.seed, velocities=np.zeros_like(self.seed))
        self.robot.set_joint_positions(self.seed)
        self.robot.set_default_state(position=np.array([0., 0., .35]), orientation=np.array([1., 0., 0., 0.]))
        self.base_index = self.robot._articulation_view.body_names.index("piper_base_link")
        self.eef_index = self.robot._articulation_view.body_names.index("piper_gripper_base")
        self.initialized = True
        self.protect_layers()

    def hold_gains(self):
        controller = self.robot.get_articulation_controller()
        kp, kd = (np.asarray(x).copy() for x in controller.get_gains())
        # These are the existing PiperGo2 profile's gains for the same joints.
        for indices, proportional, derivative in ((self.leg_idx, 40., 2.),
                                                   (self.arm_idx, 120., 8.), (self.grip_idx, 80., 4.)):
            kp[indices], kd[indices] = proportional, derivative
        controller.set_gains(kps=kp, kds=kd)
        self.robot.set_solver_position_iteration_count(8)
        self.robot.set_solver_velocity_iteration_count(0)
        self.robot.set_enabled_self_collisions(True)

    def pose(self, index):
        from scipy.spatial.transform import Rotation

        row = self.robot._articulation_view._physics_view.get_link_transforms()[0, index]
        return np.asarray(row[:3]).copy(), Rotation.from_quat(row[3:]).as_matrix()

    def eef(self):
        position, rotation = self.pose(self.eef_index)
        return position + rotation @ [0., 0., .1358]

    def measure(self):
        base = self.pose(self.base_index)[0]
        return dict(position_xyz_m=base.tolist(), tcp_xyz=self.eef().tolist(),
                    finger_positions=self.robot.get_joint_positions()[self.grip_idx].tolist(),
                    world_step=int(self.world.current_time_step_index), physics_hz=120)

    def tick(self, command):
        self.robot.get_articulation_controller().apply_action(self.Action(joint_positions=command))
        self.world.step(render=False)
        self.observe(self.measure())

    def stop(self):
        command = self.robot.get_joint_positions().copy()
        for _ in range(20):
            self.tick(command)
        return {"stopped": float(np.max(np.abs(self.robot.get_joint_velocities()))) < .1}


def trial_piper(arm, output, report, destination):
    provenance = json.loads(REPRO.read_text())
    for name, sha in (("source", "source_sha256"), ("urdf", "urdf_sha256")):
        if digest(Path(provenance["original_ik"][name])) != provenance["original_ik"][sha]:
            raise RuntimeError("Reviewed Piper IK dependencies changed")
    report.update(fixed_base=True, ik_reference=str(REPRO), ik_reference_sha256=digest(REPRO))
    arm.initialize()
    pos, rotation = arm.pose(arm.base_index)
    solutions = {row["name"]: row for row in provenance["original_ik"]["solutions"]}
    reference_pick = pos + rotation @ solutions["pick"]["target"]
    reference_place = pos + rotation @ solutions["place"]["target"]
    # The original measured TCP stops about 3 mm short in X and Z.
    center = reference_pick + [-.026, 0, -.003]
    fixture = ContactFixture(arm.world, center, [.055, .040, .048], reference_place - reference_pick,
                             [("piper_link7",), ("piper_link8",)], support_size=(.042, .023))
    arm.seed[arm.arm_idx] = solutions["approach"]["joints"]
    arm.robot.set_joints_default_state(positions=arm.seed, velocities=np.zeros_like(arm.seed))
    arm.world.reset()
    arm.robot.set_joint_positions(arm.seed)
    arm.hold_gains()
    fixture.subscribe()
    for _ in range(80):
        arm.tick(arm.seed)
    if np.linalg.norm(fixture.position() - fixture.center) > 0.009:
        raise RuntimeError(f"Piper block did not settle: {fixture.position().tolist()} vs {fixture.center.tolist()}")
    fixture.center = fixture.position()
    recorder = NativeSceneRecorder(arm, "pipergo2", output, extra_paths=[BLOCK])
    recorder.begin({"invocation_id": "trial"})
    arm.checkpoint = recorder.sample
    phases = [("approach", "approach", False), ("descend", "pick", False),
              ("close", "pick", True), ("lift", "lift", True),
              ("transfer", "transfer", True), ("lower", "place", True),
              ("release", "place", False), ("retreat", "retreat", False)]
    try:
        for label, waypoint, closed in phases:
            start = arm.robot.get_joint_positions().copy()
            target = arm.seed.copy()
            target[arm.arm_idx] = solutions[waypoint]["joints"]
            target[arm.grip_idx] = [.012, -.012] if closed else [.032, -.032]
            before = fixture.total_contact_frames
            duration = 360 if label == "transfer" else 240
            for tick in range(duration):
                alpha = min(1.0, (tick + 1) / (duration - 90))
                alpha = alpha * alpha * (3 - 2 * alpha)
                fixture.start_tick()
                arm.tick(start * (1 - alpha) + target * alpha)
                fixture.observe(label)
            error = float(np.linalg.norm(arm.eef() - (pos + rotation @ solutions[waypoint]["target"])))
            phase_row(report, destination, label, fixture, before, dict(tcp_error_m=error,
                finger_positions=arm.measure()["finger_positions"], tick=arm.measure()["world_step"]))
            if error > .03:
                raise RuntimeError(f"Piper grasp probe TCP missed {label}")
        report.update(fixture.verdict())
    finally:
        arm.checkpoint = None
        recorder.finish(arm.measure())
