"""Physical sorting, pushing and stacking in an immutable A42 workcell revision."""

from __future__ import annotations

import uuid

import numpy as np

from .config import digest, write_json
from .contact_pick_trial import ContactEvidence, execute_arm_fixture, servo_phase
from .contracts import SCENE_PUSH, SCENE_SORT, SCENE_STACK
from .franka_scene import CLOSED, FINGERS, MOUNT, OPENED, inside_workcell
from .scene_recording import NativeSceneRecorder


def body_path(object_id):
    return f"{MOUNT}/Objects/{object_id}"


def center(box):
    low, high = box
    return (low + high) / 2


def extent(box):
    low, high = box
    return high - low


def transferred_target(box, support):
    target = center(support)
    target[2] = support[1][2] + extent(box)[2] / 2
    return target


def inside_surface(position, box, surface, *, margin=0):
    radius = extent(box)[:2] / 2 + margin
    return bool(((position[:2] - radius >= surface[0][:2])
                 & (position[:2] + radius <= surface[1][:2])).all())


def upright(quaternion):
    _, x, y, _ = quaternion
    return bool(1.0 - 2.0 * (x*x + y*y) > 0.965)


def plan_transfers(tool, params, roles, entities, boxes):
    pairs = params["assignments"] if tool == SCENE_SORT else [params]
    target_role = "stack_base" if tool == SCENE_STACK else "support"
    moves = []
    for pair in pairs:
        object_id, target_id = pair["object_id"], pair["target_id"]
        support_id = entities.get(object_id, {}).get("support_id")
        if [roles.get(key) for key in (object_id, support_id, target_id)] != ["box", "support", target_role]:
            raise ValueError("Expected an approved cube, pickup support and task destination")
        if support_id == target_id:
            raise ValueError("Pickup and destination supports must differ")
        if any(abs((entities[key]["yaw_deg"] + 45) % 90 - 45) > 0.1
               for key in (object_id, support_id, target_id)):
            raise ValueError("Franka requires axis-aligned transfer geometry")
        box = boxes[object_id]
        surface = boxes[target_id]
        initial = center(box)
        size = extent(box)
        goal = transferred_target(box, surface)
        if (size < [0.025, 0.030, 0.039]).any() or (size > [0.036, 0.040, 0.055]).any():
            raise ValueError("The box dimensions are outside the verified grasp envelope")
        source_top = boxes[support_id][1][2]
        height_delta = surface[1][2] - source_top
        height_ok = 0.010 <= height_delta <= 0.050 if tool == SCENE_STACK else abs(height_delta) <= 0.015
        if abs(box[0][2] - source_top) > 0.008 or not height_ok:
            raise ValueError("The transfer surfaces have unsupported heights")
        if not inside_surface(goal, box, surface, margin=0.008):
            raise ValueError("Insufficient destination support margin")
        if (not inside_workcell(initial) or not inside_workcell(goal)
                or not 0.065 <= np.linalg.norm((goal - initial)[:2]) <= 0.19):
            raise ValueError("Transfer is outside the verified Franka workspace")
        moves.append((object_id, support_id, target_id, goal))
    if tool == SCENE_SORT:
        source_ids = {move[1] for move in moves}
        if len(source_ids) != len(moves) or source_ids.intersection(move[2] for move in moves):
            raise ValueError("Use distinct pickup and destination slots for both cubes")
    return moves


def plan_push(params, roles, entities, boxes):
    object_id, target_id = params["object_id"], params["target_id"]
    support_id = entities.get(object_id, {}).get("support_id")
    if (roles.get(object_id) != "push_piece" or roles.get(target_id) != "push_goal"
            or support_id not in boxes or entities[target_id]["support_id"] != support_id):
        raise ValueError("Use an approved push block and goal marker sharing a table")
    box = boxes[object_id]
    surface = boxes[support_id]
    marker = boxes[target_id]
    initial = center(box)
    goal = center(marker)
    goal[2] = initial[2]
    delta = goal - initial
    if (not 0.065 <= delta[0] <= 0.14 or abs(delta[1]) > 0.004
            or abs(box[0][2] - surface[1][2]) > 0.006 or abs(marker[0][2] - surface[1][2]) > 0.006
            or abs((entities[object_id]["yaw_deg"] + 45) % 90 - 45) > 0.1
            or not inside_workcell(initial) or not inside_workcell(goal)
            or not inside_surface(initial, box, surface) or not inside_surface(goal, box, surface)
            or not inside_surface(goal, box, marker, margin=0.004)):
        raise ValueError("Push requires a clear horizontal +X corridor on the shared surface")
    if (extent(box) < [0.036, 0.035, 0.020]).any() or (extent(box) > [0.060, 0.060, 0.045]).any():
        raise ValueError("The push block dimensions are outside the verified envelope")
    return object_id, support_id, target_id, goal


def measured_bounds(boxes, bodies, initials):
    result = dict(boxes)
    for name, body in bodies.items():
        low, high = boxes[name]
        offset = body.get_world_pose()[0] - initials[name]
        result[name] = low + offset, high + offset
    return result


def execute_transfer(arm, move, boxes, bodies, initials, report, destination, observe, *, clearance, lift,
                     object_path=body_path):
    object_id, support_id, target_id, goal = move
    current = measured_bounds(boxes, bodies, initials)
    actual = bodies[object_id].get_world_pose()[0]
    home = arm.scene_home_tcp.copy()
    home[:3, 3] = actual + [0.0, 0.0, 0.006]
    arm.check_route(home, actual, goal, current, {object_id, support_id, target_id},
                    start=arm.tcp()[:3, 3], placement_clearance_m=clearance, lift_m=lift)
    fixture = ContactEvidence(bodies[object_id], actual, goal - actual, FINGERS,
                              object_path(object_id), support_path=object_path(target_id))
    fixture.subscribe()
    event = {"object_id": object_id, "target_id": target_id, "phases": [], "passed": False}
    report["transfers"].append(event)
    try:
        execute_arm_fixture(arm, "franka", (fixture, home, OPENED, CLOSED), event, destination, observe,
                            placement_clearance_m=clearance, lift_m=lift)
        event["target_support_contact_frames"] = fixture.support_contact_frames
        event["target_support_after_release_frames"] = fixture.released_support_frames
        event["passed"] = bool(event["passed"] and fixture.released_support_frames >= 8
                               and min(arm.measure()["finger_positions"]) > 0.03)
    finally:
        fixture.subscription = None
    return event["passed"]


def execute_push(arm, move, boxes, bodies, initials, report, observe, *, object_path=body_path):
    object_id, support_id, target_id, goal = move
    initial = initials[object_id]
    width, _, height = extent(boxes[object_id])
    z = boxes[support_id][1][2] + 0.012 + 0.60*height
    clearance = width / 2
    approach = np.array([initial[0] - clearance - 0.037, initial[1], z])
    endpoint = np.array([goal[0] - clearance - 0.009, initial[1], z])
    up = np.array([0.0, 0.0, 0.078])
    phases = (
        ("approach", approach + up, 1.45, 0.80),
        ("lower", approach, 1.45, 0.80),
        ("push", endpoint, 2.90, 2.20),
        ("withdraw", endpoint + [-0.026, 0, 0], 0.85, 0.60),
        ("retreat", endpoint + [-0.026, 0, up[2]], 1.45, 0.80),
    )
    home = arm.scene_home_tcp.copy()
    arm.check_waypoints(home, [p[1] for p in phases], boxes, {object_id, support_id, target_id},
                        start=arm.tcp()[:3, 3])
    fixture = ContactEvidence(bodies[object_id], initial, goal - initial, FINGERS,
                             object_path(object_id), support_path=object_path(support_id))
    fixture.subscribe()
    arm.checkpoint = observe
    push_frames = 0
    try:
        for label, target, seconds, ramp in phases:
            pose = home.copy()
            pose[:3, 3] = target
            before = fixture.finger_contact_frames
            servo_phase(arm, pose, CLOSED, False, fixture, label, seconds=seconds, ramp_seconds=ramp)
            if label == "push":
                push_frames = fixture.finger_contact_frames - before
            report["phases"].append({
                "phase": label, "tick": arm.measure()["world_step"], "tcp_target_xyz_m": target.tolist(),
                "tcp_xyz_m": arm.tcp()[:3, 3].tolist(), "gripper_target_m": CLOSED, "hold_joint_pose": False,
                "block_xyz": fixture.position().tolist(), "finger_contact_frames": fixture.finger_contact_frames,
            })
    finally:
        arm.checkpoint = None
        fixture.subscription = None
    metrics = fixture.verdict()
    metrics.update(finger_contact_frames=push_frames, table_contact_frames=fixture.support_contact_frames,
                   max_vertical_deviation_m=max(fixture.max_lift, -fixture.min_lift))
    metrics["passed"] = (
        metrics["finger_contact_frames"] >= 8 and metrics["table_contact_frames"] >= 8
        and metrics["measured_horizontal_displacement_m"] >= 0.05
        and metrics["max_vertical_deviation_m"] <= 0.005
    )
    report["push"] = metrics
    return metrics["passed"]


def settle(arm, bodies, observe):
    """Measure drift over a post-action hold with the arm at its final configuration."""
    arm.target = arm.robot.get_joint_positions().copy()
    arm.command = arm.target.copy()
    start = {key: body.get_world_pose()[0] for key, body in bodies.items()}
    drift = dict.fromkeys(bodies, 0.0)
    arm.checkpoint = observe
    try:
        for _ in range(round(0.35 / arm.dt)):
            arm.tick()
            for key, body in bodies.items():
                drift[key] = max(drift[key], float(np.linalg.norm(body.get_world_pose()[0] - start[key])))
    finally:
        arm.checkpoint = None
    return drift


def execute_task(arm, tool, params, source, sha, entities, checkpoint):
    entities = {row["id"]: row for row in entities}
    roles = {key: arm.scenes.assets.get(row["asset_id"]) for key, row in entities.items()}
    scene, boxes = arm.read_workcell(source, entities)
    pushing = tool == SCENE_PUSH
    moves = [plan_push(params, roles, entities, boxes)] if pushing else plan_transfers(tool, params, roles, entities, boxes)
    dynamic_ids = {key for key, role in roles.items() if role == "box" and inside_workcell(center(boxes[key]))}
    dynamic_ids.update(move[0] for move in moves)
    masses = {}
    if tool == SCENE_STACK:
        object_id, _, base_id, _ = moves[0]
        dynamic_ids.add(base_id)
        masses[base_id] = 0.016 * float(np.prod(extent(boxes[base_id])) / np.prod(extent(boxes[object_id])))
    ids = sorted(dynamic_ids)
    nominal = {key: center(boxes[key]) for key in ids}
    bodies = arm.mount_scene(source, scene, nominal, checkpoint, masses=masses,
                             visual_only=(moves[0][2],) if pushing else ())
    for _ in range(round(0.6 / arm.dt)):
        arm.tick()
        checkpoint(arm.measure())
    initials = {key: body.get_world_pose()[0] for key, body in bodies.items()}
    if any(np.linalg.norm(initials[key] - nominal[key]) > 0.008 for key in ids):
        raise RuntimeError("A moving body failed to settle on its initial work surface")

    execution_id = uuid.uuid4().hex
    destination = arm.output / f"tabletop_{execution_id}.json"
    report = {"profile": "franka", "tool": tool, **params, "scene_sha256": sha,
              "passed": False, "transfers": [], "phases": [],
              "runtime_object_pose_writes": 0, "object_attachment_created": False}
    recorder = None
    trace = None
    if arm.config.record_native_video:
        recording = arm.output / "scene_recordings" / execution_id
        recording.mkdir(parents=True)
        recorder = NativeSceneRecorder(arm, "franka", recording, extra_paths=tuple(map(body_path, ids)))
        recorder.begin({"invocation_id": "tabletop"})
        trace = recording / "native_scene/tabletop.jsonl"

    protected = {key: 0.0 for key in dynamic_ids.difference(move[0] for move in moves)}

    def observe(state):
        checkpoint(state)
        if recorder is not None:
            recorder.sample(state)
        for key in protected:
            delta = np.linalg.norm(bodies[key].get_world_pose()[0] - initials[key])
            protected[key] = max(protected[key], float(delta))

    try:
        observe(arm.measure())
        if pushing:
            passed = execute_push(arm, moves[0], boxes, bodies, initials, report, observe)
        else:
            passed = True
            # Release above the dynamic base so the stiff position servo does
            # not press the upper block into the base before opening.
            clearance = 0.020 if tool == SCENE_STACK else 0.0
            lift = 0.090 if tool == SCENE_SORT else 0.065
            for move in moves:
                if not execute_transfer(arm, move, boxes, bodies, initials, report, destination, observe,
                                        clearance=clearance, lift=lift):
                    passed = False
                    break
        drift = settle(arm, bodies, observe)
        final_boxes = measured_bounds(boxes, bodies, nominal)
        report["final_objects"] = poses = {}
        for object_id, _, target_id, goal in moves:
            body = bodies[object_id]
            pos, quat = body.get_world_pose()
            speed = float(np.linalg.norm(body.get_linear_velocity()))
            target = transferred_target(boxes[object_id], final_boxes[target_id]) if tool == SCENE_STACK else goal
            error = float(np.linalg.norm(pos - target))
            stable = drift[object_id] <= 0.003 and speed < 0.025 and upright(quat)
            inside = inside_surface(pos, boxes[object_id], final_boxes[target_id])
            poses[object_id] = {"xyz_m": pos.tolist(), "rotation_wxyz": quat.tolist(),
                                "initial_xyz_m": initials[object_id].tolist(), "target_xyz_m": target.tolist(),
                                "placement_error_m": error, "settling_drift_m": drift[object_id],
                                "settled_speed_m_s": speed, "inside_destination": inside}
            passed = passed and stable and inside and error < 0.022
        report["protected_object_max_drift_m"] = protected
        report["source_revision_unchanged"] = digest(source) == sha
        if tool == SCENE_STACK:
            passed = passed and upright(bodies[moves[0][2]].get_world_pose()[1])
        report["passed"] = bool(passed and all(value <= 0.008 for value in protected.values())
                                and report["source_revision_unchanged"])
        return report
    finally:
        try:
            if recorder is not None:
                recorder.finish(arm.measure())
                report["recording_id"] = execution_id
                report["recording_sha256"] = digest(trace)
        finally:
            write_json(destination, report)
