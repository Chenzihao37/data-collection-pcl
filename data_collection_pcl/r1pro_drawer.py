"""R1Pro contact sequence for loading a drawer across two work tables."""
import uuid

import numpy as np
from scipy.spatial.transform import Rotation

from .config import digest, write_json
from .contact_pick_trial import ContactEvidence
from .franka_fixtures import contact_fixture, xyz
from .generated_scene import bounds
from .r1pro_backend import R1ProBackend
from .r1pro_pick_place import R1Block
from .scene_recording import NativeSceneRecorder

DRAWER = "/World/A42Drawer"
PULL = .118


def mesh_boxes(stage, parent):
    from pxr import Usd, UsdGeom

    shapes = []
    for prim in Usd.PrimRange(stage.GetPrimAtPath(parent)):
        if prim.IsA(UsdGeom.Mesh):
            color = UsdGeom.Mesh(prim).GetDisplayColorAttr().Get()
            rgba = [*map(float, color[0]), 1.] if color else [.4, .45, .52, 1.]
            shapes.append((str(prim.GetName()).lower(), bounds(stage, str(prim.GetPath())), rgba))
    return shapes


def fit_drawer(robot, source, target):
    from isaacsim.core.prims import SingleRigidPrim
    from pxr import Usd, UsdGeom, UsdPhysics

    robot.og.sim.stop()
    with robot.og.sim.editing_usd():
        stage = robot.og.sim.stage
        root = UsdGeom.Xform.Define(stage, DRAWER).GetPrim()
        root.GetReferences().AddReference(str(source), f"/World/Objects/{target}")
        for prim in Usd.PrimRange(root):
            if prim.IsA(UsdGeom.Mesh):
                UsdPhysics.CollisionAPI.Apply(prim).CreateCollisionEnabledAttr(True)
                UsdPhysics.MeshCollisionAPI.Apply(prim).CreateApproximationAttr("convexHull")
        contact_fixture(stage, DRAWER, "drawer")
        anchor = xyz(stage, DRAWER + "/Moving")
        offset = xyz(stage, DRAWER + "/Moving/Contact") - anchor
        moving = SingleRigidPrim(DRAWER + "/Moving", name="drawer_probe")
    robot.og.sim.play()
    moving.initialize()
    for _ in range(16):
        robot.step(robot.base.action("stop"))
    return moving, anchor, offset


def drawer_position(drawer):
    point = drawer.get_world_pose()[0]
    if hasattr(point, "detach"):
        point = point.detach().cpu().numpy()
    return np.asarray(point)


def measured_handle(robot, drawer, anchor, offset, report, destination, closing=False, *,
                    actor=DRAWER + "/Moving", attitude=None):
    start = drawer_position(drawer)
    evidence = ContactEvidence(drawer, start, [0, 0, 0], fingers(robot), actor)
    evidence.subscribe()
    robot.evidence = evidence
    def measured_slide():
        return float(anchor[0] - drawer_position(drawer)[0])

    coordinate = measured_slide()
    grip = start + offset + [.014, 0., .004]
    try:
        robot.phase_move("approach", grip + [-.053, .0, .057], 1., report, destination, attitude=attitude)
        robot.phase_move("descend", grip, 1., report, destination, attitude=attitude)
        robot.phase_move("close", None, -1., report, destination)
        tcp = np.asarray(robot.measure()["eef_world_positions"][robot.arm])
        target = .003 if closing else PULL
        robot.phase_move("transfer", tcp + [coordinate - target, 0., 0.], -1., report, destination, attitude=attitude)
        robot.phase_move("release", None, 1., report, destination)
        retreat = np.asarray(robot.measure()["eef_world_positions"][robot.arm]) + [-.048, 0., .060]
        robot.phase_move("retreat", retreat, 1., report, destination, attitude=attitude)
        final = measured_slide()
        report["closure_m" if closing else "opening_m"] = final
        report["close_contact_samples" if closing else "open_contact_samples"] = evidence.total_contact_frames
        write_json(destination, report)
        if evidence.total_contact_frames < 12 or (final > .009 if closing else final < .104):
            raise RuntimeError("Drawer contact or measured slide travel missed its gate")
    finally:
        robot.evidence = None
        evidence.subscription = None


def step_tool_pose(robot, target, attitude, gripper, *, linear_step=.008):
    position, orientation = robot.robot.get_eef_pose(arm=robot.arm)
    error = target - np.asarray(position)
    angular = (attitude * Rotation.from_quat(np.asarray(orientation)).inv()).as_rotvec()
    distance, angle = float(np.linalg.norm(error)), float(np.linalg.norm(angular))
    _, base_rotation = robot.robot.get_position_orientation()
    to_local = Rotation.from_quat(np.asarray(base_rotation)).inv()
    linear = to_local.apply(error) * min(.36, linear_step / max(distance, 1e-6))
    rotation = to_local.apply(angular) * min(.28, .026 / max(angle, 1e-6))
    robot.step(robot.arms._action(robot.arm, np.r_[linear, rotation], gripper))
    return distance, angle


def push_handle_closed(robot, drawer, anchor, offset, report, destination, *, actor):
    """Close the drawer using fingertip contact below its fixed cap."""
    start = drawer_position(drawer)
    handle = start + offset
    evidence = ContactEvidence(drawer, start, anchor - start, fingers(robot), actor)
    evidence.subscribe()
    robot.evidence = evidence
    # The R1Pro tool's +Z axis runs toward the fingertips, and +Y spans
    # the jaws. Pitch the fingertips below the handle's upper edge.
    attitude = Rotation.from_euler("y", 115., degrees=True)

    try:
        robot.phase_move("push_prepare", handle + [-.092, 0., .057], 1., report, destination)
        robot.phase_move("push_fingers_closed", None, -1., report, destination)
        robot.phase = "push_standoff"
        standoff = handle + [-.052, 0., .006]
        for _ in range(260):
            distance, angle = step_tool_pose(robot, standoff, attitude, -1.)
            if distance < .005 and angle < .06:
                break
        else:
            raise RuntimeError(f"R1Pro could not align the drawer push: {distance:.4f} m / {angle:.3f} rad")
        robot.phase = "push"
        before = evidence.finger_contact_frames
        target = anchor + offset + [-.003, 0., .006]
        for step in range(500):
            remaining = float(anchor[0] - drawer_position(drawer)[0])
            if remaining <= .007 and evidence.finger_contact_frames - before >= 12:
                break
            step_tool_pose(robot, target, attitude, -1., linear_step=.0025)
        else:
            raise RuntimeError(f"R1Pro push left the drawer {remaining:.4f} m open")

        touched = evidence.finger_contact_frames - before
        approach = np.asarray(robot.measure()["eef_world_positions"][robot.arm])
        robot.phase_move("push_retreat", approach + [-.065, 0., .050], -1., report, destination)
        final = float(anchor[0] - drawer_position(drawer)[0])
        report.update(closure_m=final, close_contact_samples=touched, close_push_control_steps=step)
        write_json(destination, report)
        if final > .009:
            raise RuntimeError(f"Drawer reopened to {final:.4f} m after the measured push")
    finally:
        robot.evidence = None
        evidence.subscription = None


def fingers(robot):
    return [(f"{robot.arm}_gripper_finger_link1",), (f"{robot.arm}_gripper_finger_link2",)]


def setup_drawer_stations(robot, source, entities, params):
    from pxr import Usd, UsdGeom

    stage = Usd.Stage.Open(str(source))
    if UsdGeom.GetStageUpAxis(stage) != "Z" or abs(UsdGeom.GetStageMetersPerUnit(stage) - 1.) > 1e-8:
        raise ValueError("Expected a validated metre-scale Z-up workcell")
    rows = {row["id"]: row for row in entities}
    part_id, drawer_id = params["object_id"], params["target_id"]
    riser_id = rows[part_id]["support_id"]
    source_id, destination_id = rows[riser_id]["support_id"], rows[drawer_id]["support_id"]
    if len({part_id, drawer_id, riser_id, source_id, destination_id}) != 5:
        raise ValueError("Select distinct A and B work tables, the riser and the workpiece")
    approved = {part_id: "block", drawer_id: "drawer", riser_id: "pickup_riser",
                source_id: "station_table", destination_id: "station_table"}
    for entity, role in approved.items():
        row = rows[entity]
        if robot.scenes.assets.get(row["asset_id"]) != role or abs(row["yaw_deg"]) > .1:
            raise ValueError("Use approved axis-aligned drawer and workcell assets")
    part = bounds(stage, f"/World/Objects/{part_id}")
    center = (part[0] + part[1]) / 2
    drawer_path = f"/World/Objects/{drawer_id}"
    handle = xyz(stage, drawer_path + "/Moving/Contact")
    dock_b = center[:2] - [.56, -.51]
    dock_a = np.array([dock_b[0], handle[1] + .38])
    spawn = dock_a - [.34, 0.]
    if (abs(center[2] - 1.37) > .012 or not 1.43 <= handle[2] <= 1.448
            or not .45 <= handle[0] - dock_a[0] <= .58 or not .46 <= dock_b[1] - dock_a[1] <= .68):
        raise ValueError("Drawer handle, pickup height or docking poses are outside the tested workcell")
    route = np.vstack((spawn, dock_a, dock_b))
    low, high = route.min(axis=0) - [.36, .32], route.max(axis=0) + [.38, .32]
    floor = bounds(stage, "/World/Architecture/Floor")
    if (low < floor[0][:2]).any() or (high > floor[1][:2]).any():
        raise ValueError("The two-table lane must fit the floor")
    scenery = [f"/World/Objects/{entity}" for entity in rows.keys() - approved.keys()]
    scenery.extend(str(prim.GetPath()) for prim in stage.GetPrimAtPath("/World/Architecture").GetChildren()
                   if prim.GetName().endswith("Wall"))
    for path in scenery:
        a, b = bounds(stage, path)
        if (a[:2] < high).all() and (b[:2] > low).all():
            raise ValueError(f"Obstruction in the A-B workcell lane: {path}")
    robot.arm = "right"
    robot.stacking = False
    slots = {"pickup": riser_id, "source_table": source_id, "target_table": destination_id, "block": part_id}
    robot.components = {role: mesh_boxes(stage, f"/World/Objects/{entity}") for role, entity in slots.items()}
    robot.components["block"] = [("", shape, color) for _, shape, color in robot.components["block"]]
    robot.scenery = scenery
    robot.spawn = spawn
    return part, dock_a, dock_b


def perform_drawer_cycle(robot, tool, params, checkpoint):
    source, sha, entities = robot.scenes.read(params["scene_id"])
    robot.start_kit()
    from isaacsim.core.api.materials import PhysicsMaterial
    from pxr import PhysxSchema

    part, dock_a, dock_b = setup_drawer_stations(robot, source, entities, params)
    robot.scene_id = params["scene_id"]
    checkpoint(robot.measure())
    R1ProBackend.initialize(robot)
    robot.add_scenery(source)
    drawer, anchor, handle_offset = fit_drawer(robot, source, params["target_id"])
    obj = robot.env.scene.object_registry("name", "a42_block")
    obj.root_link.mass = .025
    with robot.og.sim.editing_usd():
        material = PhysicsMaterial(prim_path=f"{obj.prim_path}/Looks/contact",
                                   static_friction=1.25, dynamic_friction=1., restitution=0.)
        PhysxSchema.PhysxContactReportAPI.Apply(obj.root_link.prim).CreateThresholdAttr(0.)
    for mesh in obj.root_link.collision_meshes.values():
        mesh.apply_physics_material(material)
    measured = R1Block(obj)
    if np.linalg.norm(measured.get_world_pose()[0] - (part[0] + part[1]) / 2) > .012:
        raise RuntimeError("The workpiece did not settle on the source riser")
    folder = robot.output / f"r1-scene-{uuid.uuid4().hex}"
    folder.mkdir()
    recorder = NativeSceneRecorder(robot, "r1pro", folder,
                                   extra_paths=(obj.root_link.prim_path, DRAWER + "/Moving"))
    recorder.begin({"invocation_id": "mobile"})

    def observe(state):
        checkpoint(state)
        recorder.sample(state)

    robot.checkpoint = observe
    destination = folder / "execution.json"
    report = {"profile": "r1pro", "tool": tool, **params, "scene_sha256": sha,
              "recording_id": folder.name, "passed": False, "phases": [],
              "arm": robot.arm, "runtime_object_pose_writes": 0, "object_attachment_created": False}
    try:
        robot.drive(dock_a, 0)
        measured_handle(robot, drawer, anchor, handle_offset, report, destination)
        docked = robot.drive(dock_b, 1)
        start = measured.get_world_pose()[0]
        goal = drawer_position(drawer) + [.065, 0., .025 + (part[1][2] - part[0][2])/2]
        evidence = ContactEvidence(measured, start, goal - start, fingers(robot), obj.root_link.prim_path,
                                  support_path=DRAWER + "/Moving/Floor")
        evidence.subscribe()
        robot.evidence = evidence
        grip = start + [.016, 0., 0.]
        robot.phase_move("approach", grip + [-.054, 0., .05], 1., report, destination)
        robot.phase_move("descend", grip, 1., report, destination)
        robot.phase_move("close", None, -1., report, destination)
        robot.phase_move("lift", grip + [0., 0., .085], -1., report, destination)
        robot.phase = "transfer"
        arrived = robot.drive(dock_a, 1, holding=True)
        report["loaded_travel_m"] = float(abs(arrived[1] - docked[1]))
        place = goal + np.asarray(robot.measure()["eef_world_positions"][robot.arm]) - evidence.position()
        robot.phase_move("transfer", place + [0., 0., .085], -1., report, destination)
        robot.phase_move("lower", place + [0., 0., .055], -1., report, destination)
        robot.phase_move("release", None, 1., report, destination)
        robot.phase_move("retreat", place + [-.061, 0., .093], 1., report, destination)
        carried = evidence.verdict()
        report["transfer"] = carried
        report["target_support_after_release_frames"] = evidence.released_support_frames
        robot.evidence = None
        evidence.subscription = None
        if not carried["passed"] or evidence.released_support_frames < 8:
            raise RuntimeError("The part was not stable in the open drawer before closure")
        measured_handle(robot, drawer, anchor, handle_offset, report, destination, closing=True)
        relative = measured.get_world_pose()[0] - drawer_position(drawer)
        report["relative_part_m"] = relative.tolist()
        report["stopped"] = robot.stop()["stopped"]
        report["source_revision_unchanged"] = digest(source) == sha
        error = float(np.linalg.norm(relative - [.065, 0., .047]))
        report["final_part_error_m"] = error
        report["passed"] = bool(report["stopped"] and report["source_revision_unchanged"]
                                and error < .024 and report["loaded_travel_m"] > .4
                                and np.linalg.norm(measured.get_linear_velocity()) < .02)
        report["contact_grasp_validated"] = report["passed"]
        return report
    finally:
        robot.checkpoint = None
        if robot.evidence is not None:
            robot.evidence.subscription = None
            robot.evidence = None
        recorder.finish(robot.measure())
        report["recording_sha256"] = digest(folder / "native_scene/mobile.jsonl")
        write_json(destination, report)
