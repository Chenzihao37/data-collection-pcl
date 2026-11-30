"""Execute approved articulated fixtures with native Franka contact and measured acceptance."""

from __future__ import annotations

import math
import uuid

import numpy as np
from scipy.spatial.transform import Rotation

from .config import digest, write_json
from .contact_pick_trial import ContactEvidence, execute_arm_fixture, servo_phase
from .contracts import INSERT_PEG, LOAD_DRAWER, OPEN_DOOR, OPEN_DRAWER, PRESS_BUTTON
from .franka_scene import CLOSED, FINGERS, MOUNT, OPENED
from .franka_tabletop import center, extent, settle
from .generated_scene import xyz
from .scene_recording import NativeSceneRecorder

ROLES = {OPEN_DRAWER: "drawer", LOAD_DRAWER: "drawer", OPEN_DOOR: "door",
         PRESS_BUTTON: "button", INSERT_PEG: "socket"}


def path(entity):
    return f"{MOUNT}/Objects/{entity}"


def rotation(quaternion):
    return Rotation.from_quat(quaternion[[1, 2, 3, 0]])


def contact_fixture(stage, root, kind):
    from isaacsim.core.api.materials import PhysicsMaterial
    from pxr import Gf, PhysxSchema, Usd, UsdGeom, UsdPhysics, UsdShade

    moving = stage.GetPrimAtPath(root + "/Moving")
    if not moving:
        raise ValueError("The fixture has no registered moving link")
    material = PhysicsMaterial("/World/A42FixtureContact", static_friction=1.25, dynamic_friction=1.05,
                               restitution=0.0)
    material = UsdShade.Material.Get(stage, material.prim_path)
    UsdPhysics.RigidBodyAPI.Apply(moving).CreateRigidBodyEnabledAttr(True)
    UsdPhysics.MassAPI.Apply(moving).CreateMassAttr({"drawer": 0.24, "door": 0.13, "button": 0.045}[kind])
    PhysxSchema.PhysxContactReportAPI.Apply(moving).CreateThresholdAttr(0.0)
    for prim in Usd.PrimRange(moving):
        if prim.IsA(UsdGeom.Mesh):
            UsdPhysics.CollisionAPI.Apply(prim).CreateCollisionEnabledAttr(True)
            UsdPhysics.MeshCollisionAPI.Apply(prim).CreateApproximationAttr("convexHull")
            UsdShade.MaterialBindingAPI.Apply(prim).Bind(
                material, UsdShade.Tokens.strongerThanDescendants, "physics",
            )

    if kind == "door":
        joint = UsdPhysics.RevoluteJoint.Define(stage, root + "/MotionJoint")
        axis, limits, mode = "Z", (0.0, 65.0), "angular"
        stiffness, damping, force = 0.0, 0.24, 2.5
    else:
        joint = UsdPhysics.PrismaticJoint.Define(stage, root + "/MotionJoint")
        axis, limits, mode = ("Z", (-0.010, 0.0), "linear") if kind == "button" else ("X", (-0.14, 0.0), "linear")
        stiffness, damping, force = (320.0, 9.0, 24.0) if kind == "button" else (0.0, 11.0, 12.0)
    joint.CreateBody1Rel().SetTargets([moving.GetPath()])
    joint.CreateLocalPos0Attr(Gf.Vec3f(*map(float, xyz(stage, root + "/Moving"))))
    joint.CreateLocalPos1Attr(Gf.Vec3f(0))
    joint.CreateAxisAttr(axis)
    joint.CreateLowerLimitAttr(limits[0])
    joint.CreateUpperLimitAttr(limits[1])
    joint.CreateCollisionEnabledAttr(False)
    drive = UsdPhysics.DriveAPI.Apply(joint.GetPrim(), mode)
    drive.CreateStiffnessAttr(stiffness)
    drive.CreateDampingAttr(damping)
    drive.CreateMaxForceAttr(force)
    drive.CreateTargetPositionAttr(0)
    drive.CreateTargetVelocityAttr(0)
    if kind == "button":
        for name in ("IndicatorIdle", "IndicatorActive"):
            for prim in Usd.PrimRange(stage.GetPrimAtPath(root + "/" + name)):
                if prim.HasAPI(UsdPhysics.CollisionAPI):
                    UsdPhysics.CollisionAPI(prim).CreateCollisionEnabledAttr(False)


class FixtureMotion(ContactEvidence):
    """Observe the constrained moving link and its measured contact with the gripper."""

    def __init__(self, link, root, kind, stage, report, closed):
        position, quat = link.get_world_pose()
        super().__init__(link, position, [0, 0, 0], FINGERS, root + "/Moving")
        self.kind = kind
        self.closed = closed
        self.initial_rotation = rotation(quat)
        self.handle_offset = self.initial_rotation.inv().apply(xyz(stage, root + "/Moving/Contact") - position)
        self.peak = 0.0
        self.contact_ticks = 0
        self.signal_tick = None
        self.stage = stage
        self.root = root
        self.report = report

    def handle(self):
        position, quat = self.block.get_world_pose()
        return position + rotation(quat).apply(self.handle_offset)

    def q(self):
        position, quat = self.block.get_world_pose()
        if self.kind == "door":
            return float((rotation(quat) * self.initial_rotation.inv()).as_rotvec()[2])
        axis = 2 if self.kind == "button" else 0
        return float(self.closed[axis] - position[axis])

    def observe(self, name):
        self.read_contacts()
        coordinate = self.q()
        self.peak = max(self.peak, coordinate)
        if self.contact_window:
            self.contact_ticks += 1
        if self.kind == "button" and coordinate >= 0.006 and self.contact_window and self.signal_tick is None:
            from pxr import UsdGeom

            self.signal_tick = self.report["current_tick"]
            UsdGeom.Imageable(self.stage.GetPrimAtPath(self.root + "/IndicatorActive")).MakeVisible()
            UsdGeom.Imageable(self.stage.GetPrimAtPath(self.root + "/IndicatorIdle")).MakeInvisible()


def through(arm, motion, label, point, grip, report, *, hold=False, seconds=1.55, ramp=0.9, yaw=0.0):
    pose = arm.scene_home_tcp.copy()
    pose[:3, 3] = point
    pose[:3, :3] = Rotation.from_euler("z", yaw).as_matrix() @ pose[:3, :3]
    before = motion.contact_ticks
    servo_phase(arm, pose, grip, hold, motion, label, seconds=seconds, ramp_seconds=ramp)
    report["phases"].append({"phase": label, "tick": arm.measure()["world_step"],
                             "tcp_target_m": np.asarray(point).tolist(),
                             "tcp_measured_m": arm.tcp()[:3, 3].tolist(),
                             "joint_position": motion.q(),
                             "finger_contact_frames": motion.contact_ticks - before})


def grasp(arm, motion, obstacle_boxes, excluded, report):
    point = motion.handle() + [0, 0, 0.008]
    approach = point + [0, 0, 0.079]
    arm.check_waypoints(arm.scene_home_tcp, [approach, point], obstacle_boxes, excluded, start=arm.tcp()[:3, 3])
    through(arm, motion, "approach_handle", approach, OPENED, report)
    through(arm, motion, "lower_to_handle", point, OPENED, report)
    through(arm, motion, "grasp_handle", point, CLOSED, report, hold=True)
    if report["phases"][-1]["finger_contact_frames"] < 8:
        raise RuntimeError("No measured finger contact on grasping the handle")
    return point


def open_or_close(arm, motion, obstacle_boxes, excluded, report, *, closing=False):
    grasp(arm, motion, obstacle_boxes, excluded, report)
    start_q = motion.q()
    point = arm.tcp()[:3, 3].copy()
    yaw = 0.0
    if motion.kind == "door":
        pivot = motion.position()
        radius = point - pivot
        angles = np.linspace(0, math.radians(46), 10)[1:]
        targets = [pivot + Rotation.from_euler("z", angle).apply(radius) for angle in angles]
        arm.check_waypoints(arm.scene_home_tcp, targets, obstacle_boxes, excluded, start=point)
        phase = "swing_door"
        for _ in range(19):
            measured = motion.q()
            if measured >= math.radians(41):
                break
            # Keep the next target close to the actual handle rather than
            # accumulating a lead as the gripper slips around its round grip.
            yaw = min(math.radians(46), measured + math.radians(5))
            target = pivot + Rotation.from_euler("z", yaw).apply(radius)
            through(arm, motion, phase, target, CLOSED, report, seconds=.85, ramp=.68, yaw=yaw)
            if np.linalg.norm(arm.tcp()[:3, 3] - target) > .018:
                break
    else:
        q_goal = 0.0 if closing else 0.123
        targets = [point + [start_q - q_goal, 0, 0]]
        arm.check_waypoints(arm.scene_home_tcp, targets, obstacle_boxes, excluded, start=point)
        phase = "slide_closed" if closing else "slide_open"
        through(arm, motion, phase, targets[0], CLOSED, report, seconds=4.05, ramp=3.2)
    contacts = sum(row["finger_contact_frames"] for row in report["phases"] if row["phase"] == phase)
    through(arm, motion, "release_handle", arm.tcp()[:3, 3].copy(), OPENED, report, hold=True)
    through(arm, motion, "retreat", arm.tcp()[:3, 3] + [0, 0, .075], OPENED, report, yaw=yaw)
    value = motion.q()
    acceptable = (value <= 0.008 if closing else
                  math.radians(40) <= value <= math.radians(48) if motion.kind == "door" else value >= 0.118)
    report["actuations"].append({"phase": phase, "initial_joint_position": start_q,
                                 "final_joint_position": value, "finger_contact_frames": contacts,
                                 "passed": bool(acceptable and contacts >= 12)})
    return report["actuations"][-1]["passed"]


def press(arm, motion, obstacle_boxes, excluded, report):
    cap = motion.handle()
    approach = cap + [0, 0, .073]
    near = cap + [0, 0, .021]
    depth_limit = cap[2] + .003
    arm.check_waypoints(arm.scene_home_tcp, [approach, near], obstacle_boxes, excluded, start=arm.tcp()[:3, 3])
    through(arm, motion, "approach_button", approach, CLOSED, report)
    through(arm, motion, "align_above_button", near, CLOSED, report)
    pose = arm.scene_home_tcp.copy()
    pose[:3, 3] = near
    before = motion.contact_ticks
    for tick in range(round(3.0 / arm.dt)):
        pose[2, 3] = max(depth_limit, near[2] - 0.008*arm.dt*(tick + 1))
        motion.start_tick()
        arm.tick(pose)
        motion.observe("press_button")
        if motion.signal_tick is not None:
            break
    report["phases"].append({"phase": "press_button", "tick": arm.measure()["world_step"],
                             "tcp_target_m": pose[:3, 3].tolist(), "tcp_measured_m": arm.tcp()[:3, 3].tolist(),
                             "joint_position": motion.q(), "finger_contact_frames": motion.contact_ticks - before})
    through(arm, motion, "release_button", approach, CLOSED, report)
    report["button"] = {"stroke_m": motion.peak, "residual_m": max(0.0, motion.q()),
                        "finger_contact_frames": motion.contact_ticks, "indicator_on_tick": motion.signal_tick}
    return motion.signal_tick is not None and motion.q() < .0018


def transfer(arm, body, part_id, initial, goal, support, report, destination, observe,
             obstacle_boxes, excluded, *, peg, guided_release=False, object_path=path):
    home = arm.scene_home_tcp.copy()
    home[:3, 3] = initial + [0, 0, .021 if peg else .006]
    # A guided release keeps the finger tips above the socket entry.
    # The drawer rim also needs clearance at release.
    clearance = (.036 if guided_release else .006) if peg else .046
    lift = .09
    arm.check_route(home, initial, goal, obstacle_boxes, excluded, start=arm.tcp()[:3, 3],
                    placement_clearance_m=clearance, lift_m=lift)
    measure = ContactEvidence(body, initial, goal - initial, FINGERS, object_path(part_id), support_path=support)
    measure.subscribe()
    attempt = {"phases": [], "part_id": part_id, "target_m": goal.tolist()}
    report["transfer"] = attempt
    try:
        execute_arm_fixture(arm, "franka", (measure, home, OPENED, CLOSED), attempt, destination, observe,
                            placement_clearance_m=clearance, lift_m=lift, center_on_target=guided_release)
        attempt["support_after_release_frames"] = measure.released_support_frames
        return (attempt["passed"] and measure.released_support_frames >= 8
                and min(arm.measure()["finger_positions"]) > .03)
    finally:
        measure.subscription = None


def geometry(arm, tool, params, entities, boxes):
    fixture = params["fixture_id"]
    kind = ROLES[tool]
    if fixture not in entities or arm.scenes.assets.get(entities[fixture]["asset_id"]) != "fixture_" + kind:
        raise ValueError("The fixture must use the registered geometry for this task")
    row = entities[fixture]
    placement = center(boxes[fixture])
    if abs(row["yaw_deg"]) > .01 or not (.30 <= placement[0] <= .51 and abs(placement[1]) <= .2):
        raise ValueError("The fixture must fit the validated Franka workcell and align with its axes")
    ignored = {fixture, row["support_id"]}
    part = params.get("part_id")
    if part is not None:
        if part not in entities:
            raise ValueError("Missing part in the validated workcell")
        expected_role = "insertion_peg" if tool == INSERT_PEG else "box"
        if arm.scenes.assets.get(entities[part]["asset_id"]) != expected_role or abs(entities[part]["yaw_deg"]) > .1:
            raise ValueError("The part needs an approved grasp geometry at zero yaw")
        ignored.update((part, entities[part]["support_id"]))
    return kind, fixture, part, ignored


def execute_fixture(arm, tool, params, source, sha, rows, checkpoint):
    from isaacsim.core.prims import SingleRigidPrim

    entities = {row["id"]: row for row in rows}
    scene, boxes = arm.read_workcell(source, entities)
    kind, fixture, part, ignored = geometry(arm, tool, params, entities, boxes)
    root = path(fixture)
    centers = {part: center(boxes[part])} if part is not None else {}
    configure = None if kind == "socket" else lambda stage: contact_fixture(stage, root, kind)
    closed = None if kind == "socket" else xyz(scene, f"/World/Objects/{fixture}/Moving")
    bodies = arm.mount_scene(source, scene, centers, checkpoint, configure=configure)
    stage = arm.world.stage
    execution_id = uuid.uuid4().hex
    report = {"profile": "franka", "tool": tool, **params, "scene_sha256": sha, "recording_id": execution_id,
              "passed": False, "phases": [], "actuations": [], "fixture_prim": root,
              "runtime_fixture_or_part_pose_writes": 0, "object_attachment_created": False}
    destination = arm.output / f"fixture_{execution_id}.json"
    motion = None
    if kind != "socket":
        moving = SingleRigidPrim(root + "/Moving", name="franka_fixture_link")
        moving.initialize()
        motion = FixtureMotion(moving, root, kind, stage, report, closed)
        motion.subscribe()
    for _ in range(round(.55 / arm.dt)):
        arm.tick()
        checkpoint(arm.measure())

    recorder = None
    if arm.config.record_native_video:
        output = arm.output / "scene_recordings" / execution_id
        output.mkdir(parents=True)
        recorder = NativeSceneRecorder(arm, "franka", output)
        recorder.begin({"invocation_id": "fixture"})

    def observe(state):
        checkpoint(state)
        report["current_tick"] = state["world_step"]
        if recorder is not None:
            recorder.sample(state)

    arm.checkpoint = observe
    try:
        observe(arm.measure())
        if kind == "button":
            passed = press(arm, motion, boxes, ignored, report)
        elif kind == "door" or tool == OPEN_DRAWER:
            passed = open_or_close(arm, motion, boxes, ignored, report)
        else:
            passed = run_loading(arm, tool, root, part, bodies[part], motion, boxes, ignored,
                                 report, destination, observe)
        arm.target = arm.robot.get_joint_positions().copy()
        arm.command = arm.target.copy()
        arm.checkpoint = observe
        for _ in range(round(.25/arm.dt)):
            arm.tick()
        report["source_revision_unchanged"] = digest(source) == sha
        report["passed"] = bool(passed and report["source_revision_unchanged"])
        return report
    finally:
        arm.checkpoint = None
        if motion is not None:
            motion.subscription = None
        report.pop("current_tick", None)
        try:
            if recorder is not None:
                recorder.finish(arm.measure())
                report["recording_sha256"] = digest(output / "native_scene/fixture.jsonl")
        finally:
            write_json(destination, report)


def run_loading(arm, tool, root, part, body, motion, boxes, ignored, report, destination, observe, *,
                object_path=path, release_above_socket=False):
    peg = tool == INSERT_PEG
    if not peg and not open_or_close(arm, motion, boxes, ignored, report):
        return False
    initial = body.get_world_pose()[0]
    if np.linalg.norm(initial - center(boxes[part])) > .009:
        raise RuntimeError("Part failed to settle before pickup")
    height = extent(boxes[part])[2]
    floor_path = root + ("/Fixed/Seat" if peg else "/Moving/Floor")
    stage = arm.world.stage
    if peg:
        goal = xyz(stage, root + "/Socket")
    else:
        # The tray translates along its joint. Read target from the measured
        # link, since USD xform propagation is not used by the native solver.
        goal = motion.position() + [.065, 0.0, .025]
    goal[2] += height / 2
    guided_release = peg and (release_above_socket or extent(boxes[part])[0] < .0265)
    if not transfer(arm, body, part, initial, goal, floor_path, report, destination, observe,
                    boxes, ignored, peg=peg, guided_release=guided_release, object_path=object_path):
        return False
    arm.checkpoint = observe
    if peg:
        drift = settle(arm, {part: body}, observe)[part]
        position = body.get_world_pose()[0]
        entry = xyz(stage, root + "/Entry")
        depth = float(entry[2] - (position[2] - height / 2))
        lateral = float(np.linalg.norm((position - goal)[:2]))
        report["insertion"] = {"depth_m": depth, "lateral_error_m": lateral,
                               "settled_drift_m": drift, "final_part_m": position.tolist()}
        return depth >= .024 and lateral < .006 and drift < .003
    if not open_or_close(arm, motion, boxes, ignored, report, closing=True):
        return False
    relative = body.get_world_pose()[0] - motion.position()
    expected = np.array([.065, 0.0, .025 + height/2])
    carried = float(np.linalg.norm(relative - expected))
    report["drawer_contents"] = {"part_relative_to_drawer_m": relative.tolist(), "error_m": carried,
                                 "closed_residual_m": max(0., motion.q())}
    return carried < .027 and motion.q() <= .008
