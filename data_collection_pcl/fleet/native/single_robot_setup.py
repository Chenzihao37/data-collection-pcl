"""Bind the approved spawn frames and the seven original rigid bodies before reset."""

import itertools
import math

import numpy as np


def set_layout(parameters, cad_receipt):
    import layout
    import quanta_stations

    layout.CART_START = [*parameters["cart_start_xy"], layout.CART_START[2]]
    for role, key in (("assembly", "assembly_initial_xy_yaw"), ("parts", "parts_park_xy_yaw")):
        x, y, yaw = parameters[key]
        xyz = [x, y, getattr(layout, role.upper() + "_STANDBY")[2]]
        setattr(layout, role.upper() + "_STANDBY", xyz)
        quanta_stations.STATIONS[role].update(xyz=xyz.copy(), yaw=yaw)
    layout.PARTS_HEADING = parameters["parts_park_xy_yaw"][2]
    quanta_stations.STATIONS["parts"]["role"] = "Parked empty throughout pre-assembly"
    cad_receipt["parts_standby"] = layout.PARTS_STANDBY.copy()


def authored_pose(stage, path):
    from pxr import UsdGeom
    prim = stage.GetPrimAtPath(path)
    if not prim:
        raise RuntimeError("Missing navigation or payload prim " + str(path))
    return np.asarray(UsdGeom.XformCache().GetLocalToWorldTransform(prim).RemoveScaleShear(), float).T.copy()


def cart_spawn_base(host):
    from pxr import UsdGeom
    from task_scene import pose

    actor = host.runtime.robots["zm_robot"]
    path = actor.path + "/base_link"
    prim = host.stage.GetPrimAtPath(path)
    if not prim or str(prim.GetParent().GetPath()) != actor.path:
        raise RuntimeError("Missing original cart base_link under its spawn root")
    local = np.asarray(UsdGeom.Xformable(prim).GetLocalTransformation().RemoveScaleShear(), float).T
    spawn = pose(actor.start, actor.initial_yaw)
    rest = spawn @ local
    # The articulation applies the requested root pose inside World.reset.
    # The certified frame 0 includes the short vertical fall inside this same
    # reset at 240 Hz. Check the prediction against this run's live body below.
    base = rest.copy()
    base[2, 3] = host.report["cart_reference_reset_base_z_m"]
    if abs(base[2, 3] - rest[2, 3]) > .001:
        raise RuntimeError("Source reset height is incompatible with the original cart asset/spawn")
    return base, dict(root_spawn_world=spawn.tolist(), base_link_local=local.tolist(),
                      pre_reset_usd_world=authored_pose(host.stage, path).tolist(),
                      base_at_rest_world=rest.tolist(), reset_height_correction_m=base[2,3]-rest[2,3])


def cart_initial_config(host, config):
    import carrier
    from task_scene import pose

    # PayloadScene owns the reviewed deck transform and its visual geometry.
    # Construct it once with the original navigation articulation already authored.
    class CartPayload(carrier.PayloadScene):
        def cart_target(self):
            return self.cart_pose() @ self.deck_local @ self.cargo_rotation

        def sync(self):
            base = self.cart_pose()
            self.deck.set_pose(base @ self.deck_local)
            if self.tray.owner == "zmrobo":
                self.tray.set_pose(base @ self.tray.cart_relative)

    host.report["beam_payload"] = {}
    host.payload = CartPayload(host, None)
    host.payload.cargo_rotation = pose([0, 0, 0], math.pi)
    base_path = host.runtime.robots["zm_robot"].path + "/base_link"
    tail = host.report.get("tail_initialization")
    if tail:
        from post_seed import matrix7
        base = matrix7(tail["cart_base"])
        spawn_measurements = dict(source_step=tail["source_physics_step"])
    else:
        base, spawn_measurements = cart_spawn_base(host)
    relative = host.payload.deck_local @ host.payload.cargo_rotation
    carrier.BOARD_RACK = base @ relative  # Original initial_config and native support anchors share this frame.
    host.payload.deck.set_pose(base @ host.payload.deck_local)
    host.report["cart_initialization"] = dict(
        source="Original seven bodies placed on cart before shared reset", base_link=base_path,
        base_world=base.tolist(), spawn_measurements=spawn_measurements, deck_local=host.payload.deck_local.tolist(),
        carrier_world=carrier.BOARD_RACK.tolist(), cart_relative=relative.tolist(),
        initial_owner="zmrobo", cart_deck_display=host.report["beam_payload"]["cart_deck_display"])
    if tail:
        carrier.BOARD_RACK = np.asarray(tail["props"]["/World/T1Task/A42Carrier"])
        for obj in config["objects"]:
            if obj["name"] in (*carrier.PARTS, "optical_board", "fabrica_fixture"):
                mat = np.asarray(tail["props"]["/World/env_0/episode_000000/objects/"+obj["name"]])
                obj.update(position=mat[:3,3].tolist(),orientation=carrier.matrix_quaternion(mat).tolist())
        host.report["cart_initialization"].update(source="Measured native product on its original cart",
            carrier_world=carrier.BOARD_RACK.tolist(),cart_relative=(np.linalg.inv(base)@carrier.BOARD_RACK).tolist())
    elif "post_initialization" in host.report:
        from post_seed import configure_objects
        config = configure_objects(host, config, carrier)
        host.report["cart_initialization"].update(source="Measured assembled product registered on WORK before shared reset",
            initial_owner="assembly_support", carrier_world=carrier.BOARD_RACK.tolist())
    else:
        config = carrier.A42Carrier.initial_config(config)
    moved = [obj["name"] for obj in config["objects"]
             if obj["name"] in (*carrier.PARTS, "optical_board", "fabrica_fixture")]
    if len(moved) != 7 or len(set(moved)) != 7:
        raise RuntimeError("Expected one board, one fixture and five individual parts")
    host.report["cart_initialization"]["objects"] = moved
    return config


def bind_payload(host):
    """Retain the baseline's support views and five PhysX fixed-joint anchors."""
    tray = host.carrier
    scene = host.payload
    opening = host.report["cart_initialization"]
    scene.tray = tray
    tray.owner = opening["initial_owner"]
    tray.cart_relative = np.asarray(opening["cart_relative"]) if tray.owner == "zmrobo" else None
    if "post_initialization" in host.report or "tail_initialization" in host.report:
        tray.assembled = True
        tray.assembly_mode = "recorded_product_cold_initialization"
        host.report["beam_payload"].update(assembly_is_preset=True, assembly_executed=False)
    host.report["beam_payload"]["cart_deck_display"] = opening["cart_deck_display"]
    from carrier import PARTS
    if set(tray.transport_joints) != set(PARTS):
        raise RuntimeError("Missing native cart restraints before reset")
    opening["transport_joints"] = dict(tray.transport_joints)
    scene.board_vertices, scene.deck_bounds = support_geometry(host)


def measured_carrier(tray):
    from task_scene import pose_from_wxyz
    return pose_from_wxyz(*tray.native["optical_board"].get_world_pose()) @ np.linalg.inv(tray.targets["optical_board"])


def parked_native_controls(host, role, *, settle_window=None, arrival=None):
    """Suspend redundant drive writes while a settled native articulation sleeps.

    A contact can wake the articulation. Its normal controller then resumes and
    no further sleep request is made. Its prim, colliders and sensors stay live.
    """
    from omni.physx import get_physx_simulation_interface
    from pxr import PhysicsSchemaTools, Usd, UsdPhysics, UsdUtils

    runtime = host.runtime
    records = host.report.setdefault("native_parking", {})
    key = role
    if role in ("parts", "assembly", "finished"):
        robot = host.fleet.robots[role]
        path = robot.evidence["prim_path"]
        velocity = robot.measure()["root_velocity"]
        if robot.carry is not None or np.any(robot.wheel_targets) or (role == "parts" and robot.evidence["actions"]):
            raise RuntimeError("Station parking requires empty hands and zero wheel targets")
    elif role == "aliengo":
        robot = runtime.robots[role]
        path = robot.path
        position, _, velocity = runtime.measure(role)
        if robot.command_mode != "hold":
            raise RuntimeError("Aliengo parking requires its stationary hold command")
        view = robot.native._articulation_view
        foot_indices = [view.body_names.index(leg+"_foot") for leg in ("FL","FR","RL","RR")]
        feet = np.asarray(view._physics_view.get_link_transforms())[0,foot_indices,2]
        if not np.all((feet > 0.) & (feet < .03)):
            raise RuntimeError("Aliengo parking requires all four feet at floor height")
    elif role == "zm_robot":
        robot = runtime.robots[role]
        path = robot.path
        position, _, velocity = runtime.measure(role)
        audit = host.pre_assembly_audit
        if robot.command_mode != "zero":
            raise RuntimeError("Cart parking requires zero wheel targets")
        if arrival is not None:
            key = arrival["key"]
            if (audit.phase != "approach" or any(audit.command) or arrival["zero_drive_ticks"] < 2
                    or np.linalg.norm(position[:2]-arrival["target_xy"]) > .006
                    or not np.array_equal(robot.goal,arrival["target_xy"])):
                raise RuntimeError("Cart must reach its commanded waypoint under zero drive")
        elif audit.phase == "opening":
            key = "opening_cart"
            if np.linalg.norm(position[:2] - audit.params["cart_start_xy"]) > .015:
                raise RuntimeError("Opening cart parking requires the certified spawn")
        elif audit.anchor is None:
            raise RuntimeError("Cart parking requires a latched dock")
        elif role in records and "commanded_wake_step" in records[role]:
            key = "north_dock"
    else:
        raise ValueError(role)
    if key in records:
        raise RuntimeError("Duplicate native parking request for " + role)
    if role == "aliengo":
        if (settle_window is None or settle_window["ticks"] != 24
                or settle_window["translation_m"] > .001 or settle_window["rotation_rad"] > .002
                or np.linalg.norm(velocity[:2]) >= .015):
            raise RuntimeError("Aliengo has not settled on its four feet")
    elif np.linalg.norm(velocity[:3]) >= .01 or np.linalg.norm(velocity[3:]) >= .02:
        raise RuntimeError("Native articulation has not settled before parking: " + role)
    stage = host.stage
    roots = [p.GetPath() for p in Usd.PrimRange(stage.GetPrimAtPath(path)) if p.HasAPI(UsdPhysics.ArticulationRootAPI)]
    if len(roots) != 1:
        raise RuntimeError("Expected one live articulation for " + role)
    simulation = get_physx_simulation_interface()
    args = UsdUtils.StageCache.Get().GetId(stage).ToLongInt(), PhysicsSchemaTools.sdfPathToInt(roots[0])
    simulation.put_to_sleep(*args)
    if not simulation.is_sleeping(*args):
        raise RuntimeError("PhysX did not acknowledge the stationary articulation")
    record = records[key] = dict(articulation=str(roots[0]), entered_step=runtime.budget.steps,
        native_velocity_before_parking=np.asarray(velocity).tolist(), sleep_requests=1, sleeping_ticks=0,
        first_wake_step=None, world_constraints_added=0, root_pose_writes=0, native_drive_writes=0)
    if arrival is not None:
        record.update(arrival=arrival,anchor_xy=position[:2].tolist())
    if key == "opening_cart":
        record.update(anchor_xy=position[:2].tolist(), max_planar_drift_m=0.)

    def sleeping():
        if record["first_wake_step"] is not None:
            return False
        if simulation.is_sleeping(*args):
            record["sleeping_ticks"] += 1
            return True
        record["first_wake_step"] = runtime.budget.steps + 1
        return False

    if role == "aliengo":
        record.update(anchor_xy=position[:2].tolist(), measured_foot_heights_m=feet.tolist(),
                      measured_settle_window=settle_window)
        original = robot.apply_control
        def parked_dog():
            if robot.command_mode != "hold":
                raise RuntimeError("Parked Aliengo received a navigation command")
            if not sleeping():
                record["native_drive_writes"] += 1
                original()
        robot.apply_control = parked_dog
        def restore_dog(*, wake=False):
            robot.apply_control = original
            if wake:
                simulation.wake_up(*args)
        return restore_dog
    if role != "zm_robot":
        key = "quanta_" + role
        original = runtime._before[key]
        def parked_tick():
            if robot.carry is not None or np.any(robot.wheel_targets):
                raise RuntimeError("Parked station received a payload or wheel target")
            if sleeping():
                if role != "parts":
                    # Keep navigation snapshots on the shared clock across parking.
                    # These are parked checks with no native drive calls.
                    robot.evidence["control_ticks"] += 1
            else:
                record["native_drive_writes"] += 1
                original()
        runtime._before[key] = parked_tick
        def restore_station(*, wake=False):
            runtime._before[key] = original
            if wake:
                simulation.wake_up(*args)
                if simulation.is_sleeping(*args):
                    raise RuntimeError("Station failed to wake: "+role)
                record.update(commanded_wake_step=runtime.budget.steps, drives_restored=True)
        return restore_station
    controller = robot.native.get_articulation_controller()
    original = controller.apply_action
    def parked_drive(action):
        if np.any(action.joint_velocities):
            raise RuntimeError("Parked cart received a nonzero native drive target")
        if not sleeping():
            record["native_drive_writes"] += 1
            original(action)
    controller.apply_action = parked_drive
    def restore(*, wake=False):
        controller.apply_action = original
        if wake:
            simulation.wake_up(*args)
            if simulation.is_sleeping(*args):
                raise RuntimeError("Native cart failed to wake")
            record.update(commanded_wake_step=runtime.budget.steps, drives_restored=True)
    return restore


def support_geometry(host):
    from pxr import Usd, UsdGeom
    from scipy.spatial import ConvexHull

    cache = UsdGeom.XformCache()
    def local_vertices(prim, points, frame):
        matrix = np.linalg.inv(frame) @ np.asarray(cache.GetLocalToWorldTransform(prim), float).T
        return np.asarray(points) @ matrix[:3, :3].T + matrix[:3, 3]

    path = host.carrier.native["optical_board"].prim_path
    body = authored_pose(host.stage, path)
    clouds = [local_vertices(p, UsdGeom.Mesh(p).GetPointsAttr().Get(), body)
              for p in Usd.PrimRange(host.stage.GetPrimAtPath(path), Usd.TraverseInstanceProxies())
              if p.IsA(UsdGeom.Mesh)]
    vertices = np.concatenate(clouds)
    # A linear height function has the same extrema on the convex hull.
    plate = vertices[ConvexHull(vertices).vertices]
    scene = host.payload
    top = host.stage.GetPrimAtPath(scene.deck.path + "/Top")
    half = float(UsdGeom.Cube(top).GetSizeAttr().Get()) / 2
    cube = local_vertices(top, list(itertools.product((-half, half), repeat=3)), scene.deck.get_pose())
    return plate, np.array([cube.min(0), cube.max(0)])


def board_deck_measurement(vertices, board, deck, bounds):
    world = vertices @ board[:3, :3].T + board[:3, 3]
    local = (world - deck[:3, 3]) @ deck[:3, :3]
    low, high = local.min(0), local.max(0)
    overlap = bool(np.all(low[:2] <= bounds[1, :2]) and np.all(high[:2] >= bounds[0, :2]))
    return dict(board_bottom_world_z_m=float(world[:, 2].min()),
                deck_top_center_world_z_m=float(deck[2, 3] + deck[2, 2]*bounds[1, 2]),
                footprint_overlaps_deck=overlap,
                board_bottom_to_deck_top_m=float(low[2] - bounds[1, 2]) if overlap else None)


def read_deck(host):
    from task_scene import pose_from_wxyz
    scene = host.payload
    board = pose_from_wxyz(*host.carrier.native["optical_board"].get_world_pose())
    return board_deck_measurement(scene.board_vertices, board, scene.deck.get_pose(), scene.deck_bounds)


def verify_reset_support(host):
    from task_scene import pose_error

    if host.runtime.budget.steps != 0:
        raise RuntimeError("Cart reset binding must precede the first shared step")
    row = host.report["cart_initialization"]
    base = host.payload.cart_pose()
    board = measured_carrier(host.carrier)
    gap = read_deck(host)
    residual = pose_error(base, np.asarray(row["base_world"]))
    support_error = pose_error(board, host.payload.cart_target())
    row["post_reset_verification"] = dict(measured_base=base.tolist(), measured_carrier=board.tolist(),
        physics_step=0, base_prediction_error=residual, native_to_deck_target_error=support_error, **gap)
    if (residual["position_m"] > .0005 or residual["orientation_rad"] > .0005 or
            support_error["position_m"] > .0005 or support_error["orientation_rad"] > .0005 or
            not gap["footprint_overlaps_deck"] or abs(gap["board_bottom_to_deck_top_m"]-.002) > .00025):
        raise RuntimeError("Measured post-reset cart, board and deck differ from their opening registration")


def payload_snapshot(flow, name):
    from task_scene import pose_error
    scene, tray = flow.scene, flow.tray
    native = measured_carrier(tray)
    poses = read_deck(flow.host)
    velocities = {}
    for key in flow.host.report["cart_initialization"]["objects"]:
        body = tray.native[key] if key in tray.native else flow.host.task._resolved_objects[key].unwrap()
        linear = np.asarray(body.get_linear_velocity(), float)
        angular = np.asarray(body.get_angular_velocity(), float)
        if not np.isfinite(np.r_[linear, angular]).all():
            raise RuntimeError("Nonfinite native body velocity " + key)
        velocities[key] = dict(linear_m_s=linear.tolist(), angular_rad_s=angular.tolist())
    row = dict(physics_step=flow.r.budget.steps, owner=tray.owner, native_carrier=native.tolist(),
               logical_to_native_error=pose_error(tray.get_pose(), native),
               cart_base_world=scene.cart_pose().tolist(), deck_world=scene.deck.get_pose().tolist(),
               part_errors=flow.check_parts_on_board(), body_velocities=velocities,
               fixed_joint_count=len(tray.transport_joints), **poses)
    flow.report.setdefault("payload_measurements", {})[name] = row
    if tray.owner == "zmrobo":
        row["native_to_cart_target_error"] = error = pose_error(native, scene.cart_target())
        if (error["position_m"] > .0005 or error["orientation_rad"] > .0005
                or not poses["footprint_overlaps_deck"] or poses["board_bottom_to_deck_top_m"] < 0
                or len(tray.transport_joints) != 5):
            raise RuntimeError("Native load is not seated on its measured cart support")
        if name == "initial" and abs(poses["board_bottom_to_deck_top_m"] - .002) > .00025:
            raise RuntimeError("Initial board/deck height differs from the 2 mm design")
    return row


def work_support_joints(tray):
    """Read the enabled source world joints and match each to its original dynamic body."""
    from carrier import PARTS
    from pxr import UsdPhysics
    task = tray.host.task
    joints = getattr(task, "_assisted_world_joints", {})
    expected = {r["object"]: r["target"] for r in task.phase_specs[0]["lock"] if r["object"] in PARTS}
    if set(joints) != set(PARTS) or dict(task._locked_targets) != expected:
        raise RuntimeError("Source phase 0 has not taken all five measured parts")
    for name, path in joints.items():
        joint = UsdPhysics.FixedJoint.Get(tray.host.stage, path)
        if (not joint or not joint.GetJointEnabledAttr().Get() or joint.GetBody1Rel().GetTargets()
                or list(map(str, joint.GetBody0Rel().GetTargets())) != [task._assisted_body_path(name)[1]]):
            raise RuntimeError("Invalid stationary work support for " + name)
    return dict(joints)


def prepare_work_handoff(tray):
    task = tray.host.task
    observe = task.get_observations
    overlap = {}
    def observe_and_verify(*args, **kwargs):
        result = observe(*args, **kwargs)
        if not overlap:
            overlap.update(work_support_joints(tray))
            if set(tray.transport_joints) != set(overlap):
                raise RuntimeError("Transport restraints lost before stationary work support")
        return result
    task.get_observations = observe_and_verify
    try:
        result = tray.prepare_assembly()
    finally:
        task.get_observations = observe
    if not overlap or work_support_joints(tray) != overlap or tray.transport_joints:
        raise RuntimeError("Stationary work supports changed across the transfer")
    return dict(result, verified_world_support_joints=overlap)
