"""Native contact pick/place probe using the existing robot models and drives."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .arm_backend import ArmBackend
from .config import Config, write_json
from .scene_recording import NativeSceneRecorder

BLOCK = "/World/A42TrialBlock"


class ContactEvidence:
    """Measure the actual object pose and bilateral finger contact."""

    def __init__(self, block, center, transfer, fingers, block_path, *, support_path=None):
        self.block = block
        self.center = np.asarray(center)
        self.transfer = np.asarray(transfer)
        self.fingers = tuple(map(tuple, fingers))
        self.block_path = str(block_path)
        self.contact_window = set()
        self.pairs = None
        self.subscription = None
        self.support_path = support_path
        self.support_contact = False
        self.support_contact_frames = 0
        self.released_support_frames = 0
        self.finger_contact_frames = 0
        self.total_contact_frames = 0
        self.lift_contact_frames = 0
        self.max_lift = 0.0
        self.min_lift = 0.0
        self.lift_trace = []

    def subscribe(self, *, gpu_stage=None):
        if gpu_stage is not None:
            from .isaac_scene.contact.measurement import PairContacts

            self.pairs = PairContacts(gpu_stage, self.block_path, self.fingers, support=self.support_path)
            return
        from omni.physx import get_physx_simulation_interface

        self.subscription = get_physx_simulation_interface().subscribe_contact_report_events(self.contacts)

    def contacts(self, headers, data):
        from pxr import PhysicsSchemaTools

        for header in headers:
            if header.num_contact_data == 0:
                continue
            pair = [str(PhysicsSchemaTools.intToSdfPath(v)) for v in (header.actor0, header.actor1)]
            if self.block_path not in pair:
                continue
            other_index = 1 if pair[0] == self.block_path else 0
            other = pair[other_index]
            indices = range(header.contact_data_offset, header.contact_data_offset + header.num_contact_data)
            if not any(np.linalg.norm(data[index].impulse) > 1e-7 for index in indices):
                continue
            if self.support_path:
                collider = getattr(header, "collider1" if other_index else "collider0", None)
                shape = str(PhysicsSchemaTools.intToSdfPath(collider)) if collider is not None else other
                if any(name == self.support_path or name.startswith(self.support_path + "/")
                       for name in (other, shape)):
                    self.support_contact = True
            for index, group in enumerate(self.fingers):
                if any(part in other for part in group):
                    self.contact_window.add(index)

    def position(self):
        return np.asarray(self.block.get_world_pose()[0], dtype=float)

    def start_tick(self):
        self.contact_window.clear()
        self.support_contact = False

    def read_contacts(self):
        if self.pairs is not None:
            touching = self.pairs.impulses() > 1e-7
            self.contact_window.update(index for index, active in enumerate(touching[:2]) if active)
            self.support_contact = self.support_path is not None and bool(touching[-1])

    def observe(self, name):
        self.read_contacts()
        lift = float(self.position()[2] - self.center[2])
        self.max_lift = max(self.max_lift, lift)
        self.min_lift = min(self.min_lift, lift)
        self.finger_contact_frames += bool(self.contact_window)
        if self.support_contact and name in {"lower", "release", "retreat", "settle", "push"}:
            self.support_contact_frames += 1
            if name in {"retreat", "settle"}:
                self.released_support_frames += 1
        if name in {"close", "lift", "transfer"} and len(self.contact_window) == 2:
            self.total_contact_frames += 1
            if lift > 0.025:
                self.lift_contact_frames += 1
        if name in {"close", "lift", "transfer"}:
            self.lift_trace.append(round(lift, 6))

    def verdict(self):
        actual = self.position()
        target = self.center + self.transfer
        error = float(np.linalg.norm(actual - target))
        moved = float(np.linalg.norm(actual[:2] - self.center[:2]))
        speed = float(np.linalg.norm(self.block.get_linear_velocity()))
        return dict(
            passed=self.max_lift > 0.035 and self.lift_contact_frames >= 8
            and error < 0.022 and moved > 0.05 and speed < 0.025,
            bilateral_contact_frames=self.total_contact_frames,
            bilateral_contact_while_lifted_frames=self.lift_contact_frames,
            measured_lift_m=self.max_lift,
            measured_horizontal_displacement_m=moved,
            final_error_m=error,
            final_pos=actual.tolist(),
            initial_pos=self.center.tolist(),
            target_pos=target.tolist(),
            final_speed_m_s=speed,
            runtime_object_pose_writes=0,
            object_attachment_created=False,
        )


class ContactFixture(ContactEvidence):
    def __init__(self, world, center, dimensions, transfer, fingers, *, support_size, receiving_size=None):
        from isaacsim.core.api.materials import PhysicsMaterial
        from isaacsim.core.api.objects import DynamicCuboid, FixedCuboid, VisualCuboid
        from pxr import PhysxSchema, UsdPhysics, UsdShade

        top = center[2] - dimensions[2] / 2
        block = world.scene.add(DynamicCuboid(
            BLOCK, name="a42_trial_block", position=np.asarray(center), scale=np.asarray(dimensions),
            mass=0.016, color=np.array([0.96, 0.32, 0.10]),
            physics_material=PhysicsMaterial(
                "/World/A42BlockFriction", static_friction=1.1, dynamic_friction=0.9, restitution=0),
        ))
        super().__init__(block, center, transfer, fingers, BLOCK)
        from pxr import Gf

        # USD extents are local-space bounds. The SDK uses the scaled size for
        # these cuboids, so restore the unit bounds for correct viewport culling.
        self.block.geom.GetExtentAttr().Set([Gf.Vec3f(-.5), Gf.Vec3f(.5)])
        # Narrow fixture tips leave clearance below each finger during closure.
        for index, position in enumerate((center, center + self.transfer)):
            size = receiving_size if index == 1 and receiving_size is not None else support_size
            world.scene.add(FixedCuboid(
                f"/World/A42TrialStation{index}", name=f"a42_trial_station_{index}",
                position=np.array([position[0], position[1], top - 0.02]),
                scale=np.array([*size, 0.04]), color=np.array([0.24, 0.35, 0.48]),
            ))
        world.scene.add(VisualCuboid(
            "/World/A42TrialTarget", name="a42_trial_target",
            position=np.array([*(center + self.transfer)[:2], top + 0.0003]),
            scale=np.array([0.058, 0.058, 0.0005]), color=np.array([0.12, 0.76, 0.37]),
        ))
        stage = world.stage
        PhysxSchema.PhysxContactReportAPI.Apply(stage.GetPrimAtPath(BLOCK)).CreateThresholdAttr(0.0)
        # Keep the original finger collision shapes. Use a declared frictional
        # test piece and finger-pad material in this session only.
        pad = PhysicsMaterial("/World/A42TestPadFriction", static_friction=1.15, dynamic_friction=0.85, restitution=0)
        material = UsdShade.Material.Get(stage, pad.prim_path)
        for prim in stage.Traverse():
            if prim.HasAPI(UsdPhysics.CollisionAPI) and any(
                prefix in str(prim.GetPath()) for group in fingers for prefix in group
            ):
                binding = UsdShade.MaterialBindingAPI.Apply(prim)
                binding.Bind(material, UsdShade.Tokens.strongerThanDescendants, "physics")

def phase_row(report, destination, name, fixture, before_contacts, extra=None):
    row = dict(phase=name, block_xyz=fixture.position().tolist(),
               bilateral_contact_frames=fixture.total_contact_frames - before_contacts)
    if extra:
        row.update(extra)
    report["phases"].append(row)
    write_json(destination, report)
    print(json.dumps(row), flush=True)


def prepare_arm_fixture(arm, profile):
    home = arm.tcp().copy()
    home[2, 3] -= 0.085
    if profile == "franka":
        offset, dimensions = [0.0, 0.0, -0.006], [0.028, 0.034, 0.048]
        fingers = [("panda_leftfinger",), ("panda_rightfinger",)]
        opened, closed = 0.04, 0.012
        support_size = (0.032, 0.018)
    else:
        offset, dimensions = [0.0, 0.027, -0.024], [0.042, 0.028, 0.046]
        fingers = [("left_inner_finger", "left_outer_finger"), ("right_inner_finger", "right_outer_finger")]
        opened, closed = 0.0, 0.47
        support_size = (0.025, 0.034)
    transfer = np.array([0, 0.09, 0])
    fixture = ContactFixture(arm.world, home[:3, 3] + offset, dimensions, transfer, fingers,
                             support_size=support_size,
                             receiving_size=(0.096, 0.084) if profile == "ur5e" else None)
    arm.world.reset()
    arm.controller.reset()
    arm.target = arm.robot.get_joint_positions().copy()
    arm.command = arm.target.copy()
    fixture.subscribe()
    for _ in range(round(0.6 / arm.dt)):
        arm.tick()
    if np.linalg.norm(fixture.position() - fixture.center) > 0.009:
        raise RuntimeError(f"Fixture did not settle: {fixture.position().tolist()} vs {fixture.center.tolist()}")
    fixture.center = fixture.position()
    return fixture, home, opened, closed


def pick_phases(profile, transfer, opened, closed, *, placement_clearance_m=0.0, lift_m=0.065):
    clearance = 0.014 if profile == "ur5e" else placement_clearance_m
    release = transfer + [0, 0, clearance] if clearance else transfer
    return [
        ("approach", [0, 0, lift_m], opened), ("descend", [0, 0, 0], opened),
        ("close", [0, 0, 0], closed), ("lift", [0, 0, lift_m], closed),
        ("transfer", transfer + [0, 0, lift_m], closed), ("lower", release, closed),
        ("release", release, opened), ("retreat", transfer + [0, 0, lift_m + 0.020], opened),
    ]


def servo_phase(arm, goal, grip, hold, fixture, phase, *, seconds=2.15, ramp_seconds=0.8):
    start = arm.tcp()[:3, 3].copy()
    initial_joints = arm.robot.get_joint_positions().copy()
    arm.target = initial_joints.copy()
    arm.command = initial_joints.copy()
    for tick in range(round(seconds / arm.dt)):
        alpha = min(1.0, (tick + 1) * arm.dt / ramp_seconds)
        alpha = alpha * alpha * (3 - 2 * alpha)
        target = goal.copy()
        target[:3, 3] = start * (1 - alpha) + goal[:3, 3] * alpha
        arm.target[arm.finger_indices] = initial_joints[arm.finger_indices] * (1 - alpha) + grip * alpha
        fixture.start_tick()
        arm.tick(None if hold else target)
        fixture.observe(phase)


def execute_arm_fixture(arm, profile, setup, report, destination, checkpoint, *,
                        placement_clearance_m=0.0, lift_m=0.065, center_on_target=False):
    from scipy.spatial.transform import Rotation

    fixture, home, opened, closed = setup
    phases = pick_phases(profile, fixture.transfer, opened, closed,
                         placement_clearance_m=placement_clearance_m, lift_m=lift_m)
    arm.checkpoint = checkpoint
    held_pose = None
    placement_correction = np.zeros(2)
    try:
        for label, delta, grip in phases:
            goal = (held_pose if held_pose is not None else home).copy()
            goal[:3, 3] += delta
            if center_on_target and label in {"transfer", "lower"}:
                expected_offset = home[:2, 3] - fixture.center[:2]
                measured_offset = arm.tcp()[:2, 3] - fixture.position()[:2]
                placement_correction = measured_offset - expected_offset
                if np.linalg.norm(placement_correction) > .018:
                    raise RuntimeError("Grasp offset exceeds the calibrated insertion corridor")
                report.setdefault("measured_placement_xy_corrections_m", {})[label] = placement_correction.tolist()
            if label in {"transfer", "lower", "release", "retreat"}:
                goal[:2, 3] += placement_correction
            before = fixture.total_contact_frames
            hold = label in {"close", "release"}
            servo_phase(arm, goal, grip, hold, fixture, label)
            actual = arm.tcp()
            error = float(np.linalg.norm(actual[:3, 3] - goal[:3, 3]))
            orientation = float(Rotation.from_matrix(goal[:3, :3] @ actual[:3, :3].T).magnitude())
            phase_row(report, destination, label, fixture, before, dict(tcp_error_m=error,
                orientation_error_rad=orientation, finger_positions=arm.measure()["finger_positions"],
                tcp_target_xyz_m=goal[:3, 3].tolist(), gripper_target_m=grip,
                hold_joint_pose=hold, tick=arm.measure()["world_step"]))
            if error > 0.023 or orientation > 0.16:
                raise RuntimeError(f"Grasp probe TCP missed {label}")
            if profile == "ur5e" and label == "close":
                held_pose = actual.copy()
        report.update(fixture.verdict())
    finally:
        arm.checkpoint = None
        arm.target = arm.robot.get_joint_positions().copy()
        arm.command = arm.target.copy()


def trial_arm(arm, profile, output, report, destination):
    arm.initialize()
    setup = prepare_arm_fixture(arm, profile)
    recorder = NativeSceneRecorder(arm, profile, output, extra_paths=[BLOCK])
    recorder.begin({"invocation_id": "trial"})
    try:
        execute_arm_fixture(arm, profile, setup, report, destination, recorder.sample)
    finally:
        recorder.finish(arm.measure())


class ContactPickArm(ArmBackend):
    """A managed, single-cycle contact pick/place on a declared fixed fixture."""

    def initialize(self):
        super().initialize()
        self.fixture_used = False
        self.fixture_setup = prepare_arm_fixture(self, self.profile)

    def perform(self, tool, params, checkpoint):
        if tool != f"a42.{self.profile}.pick_place" or params or self.fixture_used:
            raise ValueError("This fixture supports one pick/place cycle per startup")
        self.fixture_used = True
        report = dict(profile=self.profile, passed=False, phases=[])
        destination = self.output / "contact_trial.json"
        try:
            execute_arm_fixture(self, self.profile, self.fixture_setup, report, destination, checkpoint)
            if report["passed"]:
                report["contact_grasp_validated"] = True
            return report
        finally:
            write_json(destination, report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", required=True, choices=("franka", "ur5e", "pipergo2"))
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    config = Config.load()
    report = dict(profile=args.profile, passed=False, phases=[])
    destination = args.output / "contact_trial.json"
    backend = None
    try:
        if args.profile == "pipergo2":
            from .piper_contact_trial import PiperArmTrial, trial_piper
            backend = PiperArmTrial(config, args.output)
            trial_piper(backend, args.output, report, destination)
        else:
            backend = ArmBackend(config, args.output, args.profile)
            trial_arm(backend, args.profile, args.output, report, destination)
    except BaseException as error:
        report["error"] = f"{type(error).__name__}: {error}"
        raise
    finally:
        write_json(destination, report)
        if backend is not None:
            backend.close()
    print(json.dumps({"profile": args.profile, "passed": report["passed"]}), flush=True)


if __name__ == "__main__":
    main()
