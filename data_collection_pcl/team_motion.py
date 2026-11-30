"""Compose native contact and navigation primitives in a shared team scene."""

import math

import numpy as np
from scipy.spatial.transform import Rotation

from .config import write_json
from .contact_pick_trial import ContactEvidence
from .franka_fixtures import contact_fixture
from .generated_scene import bounds, xyz
from .quanta_drawer import FINGERS, MAXIMUM_CLOSED_M, MINIMUM_OPEN_M, SIDE, QuantaDrawer
from .quanta_scene import HANDLES
from .r1pro_drawer import fingers, measured_handle, push_handle_closed, step_tool_pose
from .team_contact import TeamContact
from .team_geometry import R1_DRAWER_BACKOFF_M, R1_RECEIVE
from .team_plan import CONTACT_ACTIONS, FRANKA_FIXTURES

# The linked straight-drive primitive accepts at most 1.5 m per call.
# Leave margin for measured pose error after each turn and stop.
QUANTA_DRIVE_SEGMENT_M = 1.4
QUANTA_TRANSIT_YAW_TOLERANCE = math.radians(2.)
R1_WAYPOINT_TOLERANCE_M = .020
R1_TRAVEL_YAW_TOLERANCE = math.radians(1.5)


def r1_travel_heading(delta, yaw):
    """Turn just enough to reach a rear waypoint with forward and lateral motion."""
    error = math.remainder(math.atan2(delta[1], delta[0]) - yaw, math.tau)
    # For a target straight behind the robot, swing the active right arm
    # away from the front of the workcell first.
    if abs(abs(error) - math.pi) < math.radians(3.):
        error = -math.pi
    return yaw + error - math.copysign(math.radians(78.), error)


def turn_quanta_transit(controller, heading):
    anchor = controller.measure()["position"][:2].copy()
    stable = 0
    try:
        for _ in range(6500):
            state = controller.measure()
            drift = np.linalg.norm(state["position"][:2] - anchor)
            if drift > .035:
                raise RuntimeError(f"Quanta in-place turn drift guard: {drift:.4f} m")
            error = math.remainder(heading - state["yaw"], math.tau)
            if abs(error) <= QUANTA_TRANSIT_YAW_TOLERANCE:
                controller._velocity(0., 0.)
                velocity = state["root_velocity"]
                stopped = np.linalg.norm(velocity[:3]) < .035 and np.linalg.norm(velocity[3:]) < .06
                stable = stable + 1 if stopped else 0
                if stable >= 30:
                    return math.degrees(error)
            else:
                stable = 0
                # The linked controller's 0.12 rad/s minimum can stall on the
                # authored floor. Brake on entry to the 2-degree window.
                speed = max(.24, min(.45, 1.5 * abs(error)))
                controller._velocity(0., math.copysign(speed, error))
            controller.step_fn(steps=1, render=False)
        raise RuntimeError(f"Quanta in-place turn timeout: heading={error:.3f} rad")
    finally:
        controller._velocity(0., 0.)


class CenterBody:
    def __init__(self, view, offset):
        self.view, self.offset = view, offset

    def get_world_pose(self):
        p, q = self.view.get_world_pose()
        return p + Rotation.from_quat(q[[1, 2, 3, 0]]).apply(self.offset), q

    def get_linear_velocity(self):
        return self.view.get_linear_velocity()


class AssistedTray:
    local_handle_points = HANDLES

    def __init__(self, view):
        self.view = view
        self.owner = "rack"

    def get_pose(self):
        from task_scene import pose_from_wxyz

        return pose_from_wxyz(*self.view.get_world_pose())

    def set_pose(self, pose):
        quat = Rotation.from_matrix(pose[:3, :3]).as_quat()[[3, 0, 1, 2]]
        self.view.set_world_poses(positions=pose[None, :3, 3], orientations=quat[None, :])


class TeamMotion:
    def __init__(self, team, cell):
        self.team, self.cell = team, cell
        self.q, self.r = team.quanta, team.r1
        self.quanta_action = None
        self.parts, self.drawers, self.fixtures, self.trays = {}, {}, {}, {}
        self.subscriptions = []
        self.held = None
        self.body_views = []
        self.r1_exit_station = ()
        self.r1_pick_attitude = None
        self.r1_drawer_attitudes = {}
        self.quanta_exit_station = ()
        self.contact = TeamContact(self)

    def bind(self, stage, source, plan):
        from pxr import Gf, PhysxSchema, Usd, UsdGeom, UsdPhysics, UsdShade

        simulation_scenes = {prim.GetPath() for prim in stage.Traverse() if prim.IsA(UsdPhysics.Scene)}
        stage.GetPrimAtPath("/World").GetReferences().AddReference(str(source), "/World")
        # Scene files include a default physics scene for standalone use. The
        # team run uses the physics scene that already owns the robot controls.
        imported_scenes = [prim for prim in stage.Traverse()
                           if prim.IsA(UsdPhysics.Scene) and prim.GetPath() not in simulation_scenes]
        for prim in imported_scenes:
            prim.SetActive(False)
        floor = stage.GetPrimAtPath("/World/Architecture/Floor")
        if not floor.HasAPI(UsdPhysics.CollisionAPI) or not UsdPhysics.CollisionAPI(floor).GetCollisionEnabledAttr().Get():
            raise ValueError("The authored team scene needs an enabled floor collider")
        # The generated floor owns route bounds and appearance. Use just one
        # contact surface, even when a level plane is needed by the solver.
        ground = self.team.og.sim.floor_plane
        use_plane = getattr(self.team, "floor_contact", "authored") == "level_plane"
        contact = floor
        if use_plane:
            if ground is None or abs(float(self.cell.floor[1][2])) > .001:
                raise ValueError("A level ground plane requires a generated floor at Z=0")
            planes = [prim for prim in Usd.PrimRange(ground.prim)
                      if prim.GetTypeName() == "Plane" and prim.HasAPI(UsdPhysics.CollisionAPI)]
            if len(planes) != 1:
                raise ValueError("Expected one analytic collider under the simulator ground plane")
            contact = planes[0]
            UsdPhysics.CollisionAPI(floor).CreateCollisionEnabledAttr(False)
        disabled = []
        if ground is not None:
            for prim in Usd.PrimRange(ground.prim):
                if prim.HasAPI(UsdPhysics.CollisionAPI):
                    enabled = prim == contact
                    UsdPhysics.CollisionAPI(prim).CreateCollisionEnabledAttr(enabled)
                    if not enabled:
                        disabled.append(str(prim.GetPath()))
        material = UsdShade.Material.Define(stage, "/World/PCLTeam/PartContact")
        physics = UsdPhysics.MaterialAPI.Apply(material.GetPrim())
        physics.CreateStaticFrictionAttr(1.25)
        physics.CreateDynamicFrictionAttr(1.0)
        physics.CreateRestitutionAttr(0.)

        def collider(prim):
            UsdPhysics.CollisionAPI.Apply(prim).CreateCollisionEnabledAttr(True)
            PhysxSchema.PhysxCollisionAPI.Apply(prim).CreateContactOffsetAttr(.002)
            UsdShade.MaterialBindingAPI.Apply(prim).Bind(material, UsdShade.Tokens.weakerThanDescendants, "physics")

        definitions, fixtures, visual_only, trays = {}, {}, set(), set()
        for job in plan:
            model, action = job.action.split(".")
            args = job.parameters
            drawer = args.get("drawer_id")
            if drawer:
                fixtures[drawer] = "drawer"
            if model == "franka" and action in FRANKA_FIXTURES:
                kind, _ = FRANKA_FIXTURES[action]
                if kind != "socket":
                    fixtures[args["fixture_id"]] = kind
            if action in {"pick_part", "pick_peg", "unload_drawer", "pick_place", "push", "stack"} or (
                model == "quanta" and action == "load_drawer"
            ):
                obj = args["object_id"]
                definitions.setdefault(obj, self.cell.entities[obj].get(
                    "initial_container_id", drawer if action == "unload_drawer" else None))
            if action == "sort":
                definitions.update((pair["object_id"], None) for pair in args["assignments"])
            if action == "stack":
                definitions.setdefault(args["target_id"], None)
            if action == "push":
                visual_only.add(args["target_id"])
            if action in {"pick_tray", "deliver_tray"}:
                trays.add(args["object_id"])
            if "part_id" in args:
                definitions.setdefault(args["part_id"], None)
        for fixture, kind in fixtures.items():
            path = self.cell.path(fixture)
            stage.GetPrimAtPath(path).SetInstanceable(False)
            for prim in Usd.PrimRange(stage.GetPrimAtPath(path + "/Fixed")):
                if prim.IsA(UsdGeom.Mesh):
                    collider(prim)
                    UsdPhysics.MeshCollisionAPI.Apply(prim).CreateApproximationAttr("convexHull")
            contact_fixture(stage, path, kind)
            moving = path + "/Moving"
            anchor = xyz(stage, moving)
            self.fixtures[fixture] = (self.body(moving, fixture), anchor)
            if kind == "drawer":
                self.drawers[fixture] = (*self.fixtures[fixture], xyz(stage, moving + "/Contact") - anchor)
        contact_props = self.contact.bind(stage, plan)
        for key in self.cell.entities.keys() - definitions.keys() - fixtures.keys() - contact_props:
            root = stage.GetPrimAtPath(self.cell.path(key))
            root.SetInstanceable(False)
            for prim in Usd.PrimRange(root):
                if prim.IsA(UsdGeom.Mesh):
                    # Assisted trays follow the measured hand frame. Keep the
                    # original rack colliders and avoid pushing on the hands
                    # with the position-driven kinematic tray.
                    if key in visual_only or key in trays:
                        UsdPhysics.CollisionAPI.Apply(prim).CreateCollisionEnabledAttr(False)
                    else:
                        collider(prim)
                        UsdPhysics.MeshCollisionAPI.Apply(prim).CreateApproximationAttr("convexHull")
            if key in trays:
                physics = UsdPhysics.RigidBodyAPI.Apply(root)
                physics.CreateRigidBodyEnabledAttr(True)
                physics.CreateKinematicEnabledAttr(True)
                self.trays[key] = AssistedTray(self.body(self.cell.path(key), key))
        for part, drawer in definitions.items():
            path = self.cell.path(part)
            prim = stage.GetPrimAtPath(path)
            prim.SetInstanceable(False)
            low, high = self.cell.obstacles[path]
            center, size = (low + high) / 2, high - low
            if not (.014 <= size).all() or not (size <= .083).all():
                raise ValueError(f"Part {part} exceeds the calibrated gripper dimensions")
            offset = center - xyz(stage, path)
            if drawer is not None:
                drawer_path = self.cell.path(drawer)
                floor_low, floor_high = bounds(stage, drawer_path + "/Moving/Floor")
                desired = (floor_low + floor_high) / 2
                desired[2] = floor_high[2] + size[2] / 2 + .001
                translate = next(op for op in UsdGeom.Xformable(prim).GetOrderedXformOps()
                                 if op.GetOpType() == UsdGeom.XformOp.TypeTranslate)
                translate.Set(Gf.Vec3d(*map(float, np.asarray(translate.Get()) + desired - center)))
            for child in Usd.PrimRange(prim):
                if child.HasAPI(UsdPhysics.CollisionAPI):
                    UsdPhysics.CollisionAPI(child).CreateCollisionEnabledAttr(False)
            UsdPhysics.RigidBodyAPI.Apply(prim)
            mass = UsdPhysics.MassAPI.Apply(prim)
            mass.CreateMassAttr(.016 if any(approval.get(self.cell.entities[part]["asset_id"]) == "stack_base"
                                            for approval in self.cell.approved.values()) else .024)
            mass.CreateCenterOfMassAttr(Gf.Vec3f(*map(float, offset)))
            marker = UsdGeom.Cube.Define(stage, path + "/PCLCollision")
            marker.CreateSizeAttr(1.)
            marker.AddTranslateOp().Set(Gf.Vec3d(*map(float, offset)))
            marker.AddScaleOp().Set(Gf.Vec3d(*map(float, size)))
            marker.MakeInvisible()
            collider(marker.GetPrim())
            PhysxSchema.PhysxContactReportAPI.Apply(prim).CreateThresholdAttr(0.)
            self.parts[part] = CenterBody(self.body(path, part), offset)
        report = {"authored_floor": str(floor.GetPath()), "active_collider": str(contact.GetPath()),
                  "mode": "level_plane" if use_plane else "authored", "disabled_fallback_colliders": disabled}
        if not use_plane:
            report["active_authored_floor"] = str(floor.GetPath())
        return report

    def body(self, path, name):
        view = self.team.rigid_type(prim_paths_expr=path, name=f"team_{name}")
        self.body_views.append(view)
        return view

    def initialize(self):
        for view in self.body_views:
            view.initialize()

    def track(self, *args, **kwargs):
        evidence = ContactEvidence(*args, **kwargs)
        evidence.subscribe(gpu_stage=self.team.contact_stage)
        self.subscriptions.append(evidence)
        return evidence

    def clear_subscriptions(self):
        for evidence in self.subscriptions:
            evidence.subscription = None
            evidence.pairs = None
        self.quanta_action = None
        if self.r is not None:
            self.r.evidence = None

    def slide(self, drawer):
        body, anchor, _ = self.drawers[drawer]
        return float(anchor[0] - body.get_world_pose()[0][0])

    def update_placed_obstacle(self, object_id):
        path = self.cell.path(object_id)
        low, high = self.cell.obstacles[path]
        center, quat = self.parts[object_id].get_world_pose()
        attitude = Rotation.from_quat(quat[[1, 2, 3, 0]]).as_matrix()
        extent = np.abs(attitude) @ ((high - low) / 2)
        self.cell.obstacles[path] = (center - extent, center + extent)

    def execute(self, job):
        robot, action = job.action.split(".")
        fields = job.parameters
        if action == "navigate":
            if robot == "quanta":
                return self.navigate_quanta(fields["waypoints_xy_m"], transit=True)
            return self.navigate_r1(fields["waypoints_xy_m"])
        if job.action == "quanta.unload_drawer":
            return self.unload(**fields)
        if action in CONTACT_ACTIONS:
            return self.contact.execute(job)
        report_file = self.team.output / f"team_step_{job.id}.json"
        if robot == "franka":
            return self.team.franka.perform_shared(self, action, fields, report_file)
        if robot == "quanta":
            if action == "load_drawer":
                return self.load_quanta(**fields)
            if action in {"pick_tray", "deliver_tray"}:
                return self.quanta_tray(**fields)
            return self.transfer_quanta(action, **fields)
        if action == "open_drawer":
            return self.open_r1(**fields, report_file=report_file)
        if action in {"pick_part", "pick_peg"}:
            return self.pick_r1(fields["object_id"], report_file)
        if action in R1_RECEIVE:
            return self.place_r1(action, **fields, report_file=report_file)
        return self.load_r1(**fields, report_file=report_file)

    def navigate_quanta(self, waypoints, *, ignore=(), transit=False):
        q = self.q.q
        points = [np.asarray(point) for point in waypoints]
        start = q.measure()["position"][:2]
        turn_errors = []
        first_station, self.quanta_exit_station = self.quanta_exit_station, ()
        if first_station:
            self.cell.check_route("quanta", [start, points[0]], ignore=(*first_station, *ignore))
            self.cell.check_route("quanta", points, ignore=ignore)
        else:
            self.cell.check_route("quanta", [start, *points], ignore=ignore)
        for index, goal in enumerate(points):
            leg_start = q.measure()["position"][:2]
            span = float(np.linalg.norm(goal - leg_start))
            count = max(1, math.ceil(span / QUANTA_DRIVE_SEGMENT_M))
            for point in np.linspace(leg_start, goal, count + 1)[1:]:
                delta = point - q.measure()["position"][:2]
                if np.linalg.norm(delta) > .024:
                    heading = math.atan2(delta[1], delta[0])
                    if transit:
                        turn_errors.append(turn_quanta_transit(q, heading))
                    else:
                        q.turn_to_yaw(heading, yaw_tolerance=.017, max_steps=6500)
                    actual = q.measure()["position"][:2]
                    self.cell.check_route("quanta", [actual, point],
                                          ignore=(*first_station, *ignore) if index == 0 else ignore)
                    distance = float(np.linalg.norm(point - actual))
                    if distance > .024:
                        q.move_straight(distance, tolerance=.012, max_steps=8500)
                if np.linalg.norm(q.measure()["position"][:2] - point) > .065:
                    raise RuntimeError("Quanta did not reach its checked waypoint")
        q._velocity(0., 0.)
        result = {"passed": True, "start_xy_m": start.tolist(), "end_xy_m": q.measure()["position"][:2].tolist()}
        if transit:
            result["turn_heading_errors_deg"] = turn_errors
        return result

    def navigate_r1(self, waypoints, *, ignore=(), dock=False):
        import torch

        r = self.r
        start = np.asarray(r.measure()["position_xyz_m"][:2])
        points = [np.asarray(point) for point in waypoints]
        departure = (*self.r1_exit_station, *ignore)
        self.cell.check_route("r1pro", [start, points[0]], ignore=departure)
        self.cell.check_route("r1pro", points, ignore=ignore)
        self.r1_exit_station = ()
        controls = list(r.robot.controllers)
        base_index = sum(r.nav.command_dim(r.robot, name) for name in controls[:controls.index("base")])
        arm_command = torch.zeros(6)

        def command(forward=0., lateral=0., angular=0.):
            action = (r.arms._action(r.arm, arm_command, -1.) if self.held is not None
                      else r.base.action("stop"))
            action[base_index:base_index + 3] = torch.tensor(
                [max(0., forward), lateral, angular], dtype=action.dtype)
            r.step(action)
            if self.held is not None and r.evidence.position()[2] < r.evidence.center[2] + .028:
                raise RuntimeError("R1Pro lost the held object during navigation")

        turn_errors = []

        def turn(heading):
            stable = 0
            for _ in range(420):
                state = r.measure()
                error = math.remainder(heading - state["yaw_rad"], math.tau)
                aligned = abs(error) <= R1_TRAVEL_YAW_TOLERANCE
                stopped = state["linear_speed_m_s"] < .024 and state["angular_speed_rad_s"] < .04
                stable = stable + 1 if aligned and stopped else 0
                if stable >= 4:
                    turn_errors.append(math.degrees(error))
                    return
                command(angular=0. if aligned else float(np.clip(2. * error, -.42, .42)))
            raise TimeoutError("R1Pro did not settle at its in-place turn heading")

        for index, goal in enumerate(points):
            heading = r.measure()["yaw_rad"]
            for _ in range(1300):
                state = r.measure()
                delta = goal - state["position_xyz_m"][:2]
                distance = float(np.linalg.norm(delta))
                if distance < R1_WAYPOINT_TOLERANCE_M:
                    if state["linear_speed_m_s"] < .024:
                        break
                    command()
                    continue
                yaw = state["yaw_rad"]
                transform = np.array([[math.cos(yaw), math.sin(yaw)], [-math.sin(yaw), math.cos(yaw)]])
                local = transform @ delta
                if local[0] < -.012:
                    heading = r1_travel_heading(delta, yaw)
                    turn(heading)
                    actual = r.measure()["position_xyz_m"][:2]
                    self.cell.check_route("r1pro", [actual, goal], ignore=departure if index == 0 else ignore)
                    continue
                velocity = local * min(1.4, .17 / distance)
                yaw_error = math.remainder(heading - yaw, math.tau)
                command(*velocity, angular=float(np.clip(yaw_error, -.18, .18)))
            else:
                raise TimeoutError("R1Pro did not reach its checked waypoint")
        if dock:
            turn(0.)
            if np.linalg.norm(points[-1] - r.measure()["position_xyz_m"][:2]) >= .030:
                raise RuntimeError("R1Pro drifted outside the workcell docking band during the final turn")
        command()
        state = r.measure()
        return {"passed": True, "start_xy_m": start.tolist(), "end_xy_m": state["position_xyz_m"][:2],
                "end_yaw_rad": state["yaw_rad"], "turn_heading_errors_deg": turn_errors}

    def leave_quanta_station(self, task, clearance_x, *, turn_side, ignore):
        q = self.q.q
        if q.carry is not None:
            q.raise_carry_to(max(.94, self.q.tray.get_pose()[2, 3]))
        else:
            state = q.measure()
            goals = {side: matrix[:3, 3].copy() for side, matrix in state["tcp"].items()}
            for point in goals.values():
                point[2] = max(point[2], state["position"][2] + 1.15)
            task._move(goals, "team_departure_raise")
        # Turn away from the other workcell and keep wheel speed low close
        # to the tabletop. Both the pivot and the drive retain their gates.
        q.station_turn_speed = .25
        try:
            q.turn_to_yaw(turn_side * math.pi / 2, yaw_tolerance=.017, max_steps=6500)
            self.navigate_quanta([[clearance_x, q.measure()["position"][1]]], ignore=ignore)
        finally:
            q.station_turn_speed = None

    def quanta_drawer(self, drawer_id, ignore):
        q, cell = self.q.q, self.cell
        body, anchor, offset = self.drawers[drawer_id]
        dock = cell.drawer_dock("quanta", drawer_id)
        pre = dock - [.66, 0.]
        self.navigate_quanta([pre], ignore=ignore)
        q.turn_to_yaw(0., yaw_tolerance=.014, max_steps=6500)
        cell.check_route("quanta", [pre, dock], ignore=ignore)
        task = QuantaDrawer(self.q, {})
        task.shared_dock_x = dock[0]
        task.bottom, task.drawer_anchor, task.handle_offset = body, anchor, offset
        task.closed_reference_x = float(anchor[0])
        task.evidence = self.track(body, anchor, [0., 0., 0.], FINGERS, cell.path(drawer_id) + "/Moving")
        task.part = None
        return task, dock

    def quanta_place(self, task, goal):
        q = self.q.q
        goals = {side: matrix[:3, 3].copy() for side, matrix in q.measure()["tcp"].items()}
        grip = task.part.position() - goals[SIDE]
        drop = goal - grip + [0., 0., .005]
        hover_z = max(goals[SIDE][2], drop[2] + .070)
        goals[SIDE] = np.array([drop[0], drop[1], hover_z])
        task._move(goals, "team_over_table")
        task.phase = "lower"
        goals[SIDE] = drop
        task._move(goals, "team_lower")
        task.phase = "release"
        task.grip(.04)
        task.phase = "retreat"
        goals[SIDE][0] -= .08
        task._move(goals, "team_retreat")
        task.phase = "settle"
        self.team.quanta_step(120)
        result = task.part.verdict()
        if not result["passed"] or task.part.released_support_frames < 25:
            raise RuntimeError(f"Quanta missed its placement or support gate: {result}")
        return {**result, "table_support_samples": task.part.released_support_frames}

    def unload(self, object_id, drawer_id, target_id):
        q, cell = self.q.q, self.cell
        drawer_path, part_path, target = (cell.path(key) for key in (drawer_id, object_id, target_id))
        ignore = (*cell.source_station(drawer_id), part_path)
        task, dock = self.quanta_drawer(drawer_id, ignore)
        self.quanta_action = task
        try:
            _, opening, touch = task._open()
            block = self.parts[object_id]
            center = block.get_world_pose()[0]
            part_size = cell.obstacles[part_path][1] - cell.obstacles[part_path][0]
            goal = cell.receive_target(target_id, part_size[2] / 2)
            task.part = self.track(block, center, goal - center, FINGERS, part_path, support_path=target)
            task.minimum_carry_height = min(center[2], goal[2]) + .036
            fixture = {name: np.array(bounds(cell.stage, drawer_path + "/Moving/" + name))
                       for name in ("Front", "Floor", "LeftTray", "RightTray")}
            _, extraction = task._extract(fixture, part_size)
            task.phase = "transfer"
            target_dock = cell.quanta_dock(goal, target_id)
            clearance_x = cell.clearance_x(dock, target_dock)
            leave_source_side = math.copysign(1., dock[1] - target_dock[1])
            self.leave_quanta_station(task, clearance_x, turn_side=leave_source_side, ignore=ignore)
            self.navigate_quanta([[clearance_x, target_dock[1]], target_dock],
                                 ignore=(*ignore, target))
            q.turn_to_yaw(0., yaw_tolerance=.014, max_steps=6500)
            result = self.quanta_place(task, goal)
            if self.slide(drawer_id) < MINIMUM_OPEN_M:
                raise RuntimeError("Quanta drawer did not remain open")
            self.leave_quanta_station(task, clearance_x, turn_side=-leave_source_side, ignore=(target,))
            self.update_placed_obstacle(object_id)
            return {**result, "opening_m": opening, "opening_contact_frames": touch,
                    "drawer_left_open_m": self.slide(drawer_id), "extraction": extraction}
        finally:
            self.quanta_action = None

    def transfer_quanta(self, action, object_id, target_id):
        q, cell = self.q.q, self.cell
        (dock, _), target_dock, goal = cell.quanta_transfer(action, object_id, target_id)
        source, destination = cell.source_station(object_id), cell.source_station(target_id)
        clearance_x = cell.clearance_x(dock, target_dock)
        side = math.copysign(1., dock[1] - target_dock[1])
        self.navigate_quanta([dock - [.34, 0.]], ignore=source)
        q.turn_to_yaw(0., yaw_tolerance=.014, max_steps=6500)
        block = self.parts[object_id]
        center = block.get_world_pose()[0]
        base = self.parts[target_id] if action == "stack" else None
        base_start = base.get_world_pose()[0].copy() if base is not None else None
        task = QuantaDrawer(self.q, {})
        task.part = self.track(block, center, goal - center, FINGERS, cell.path(object_id),
                               support_path=cell.path(target_id))
        task.minimum_carry_height = min(center[2], goal[2]) + .036
        self.quanta_action = task
        try:
            task._pick(dock_x=dock[0])
            task.phase = "transfer"
            self.leave_quanta_station(task, clearance_x, turn_side=side, ignore=source)
            self.navigate_quanta([[clearance_x, target_dock[1]], target_dock], ignore=destination)
            q.turn_to_yaw(0., yaw_tolerance=.014, max_steps=6500)
            result = self.quanta_place(task, goal)
            if base is not None:
                result["lower_block_drift_m"] = float(np.linalg.norm(base.get_world_pose()[0] - base_start))
                result["passed"] &= result["lower_block_drift_m"] <= .008
            self.leave_quanta_station(task, clearance_x, turn_side=-side, ignore=destination)
            self.update_placed_obstacle(object_id)
            return result
        finally:
            self.quanta_action = None

    def load_quanta(self, object_id, drawer_id):
        q, cell = self.q.q, self.cell
        source, drawer = cell.source_station(object_id), cell.source_station(drawer_id)
        task, drawer_dock = self.quanta_drawer(drawer_id, drawer)
        handle = task.evidence
        block = self.parts[object_id]
        start = block.get_world_pose()[0]
        source_dock = cell.quanta_dock(start, cell.entities[object_id]["support_id"])
        clearance = cell.clearance_x(source_dock, drawer_dock)
        side = math.copysign(1., drawer_dock[1] - source_dock[1])
        self.quanta_action = task
        try:
            palm, opening, open_touch = task._open()
            goal = task.bottom.get_world_pose()[0] + [.065, 0., .047]
            task.part = self.track(block, start, goal - start, FINGERS, cell.path(object_id),
                                   support_path=cell.path(drawer_id) + "/Moving/Floor")
            task.minimum_carry_height = min(start[2], goal[2]) + .036
            self.leave_quanta_station(task, clearance, turn_side=side, ignore=drawer)
            self.navigate_quanta([[clearance, source_dock[1]], source_dock - [.34, 0.]], ignore=source)
            q.turn_to_yaw(0., yaw_tolerance=.014, max_steps=6500)
            task._pick(dock_x=source_dock[0])
            task.phase = "transfer"
            self.leave_quanta_station(task, clearance, turn_side=-side, ignore=source)
            self.navigate_quanta([[clearance, drawer_dock[1]], drawer_dock], ignore=drawer)
            q.turn_to_yaw(0., yaw_tolerance=.014, max_steps=6500)
            grip = task.part.position() - q.measure()["tcp"][SIDE][:3, 3]
            _, support_before = task._load(grip)
            close_touch = task._close(palm, handle)
            task.evidence = task.part
            task.phase = "settle"
            prior = task.part.released_support_frames
            self.team.quanta_step(220)
            support_after = task.part.released_support_frames - prior
            closure = task.slide()
            inside, local = task._containment()
            stable = np.linalg.norm(block.get_linear_velocity()) < .025
            passed = inside and stable and closure <= MAXIMUM_CLOSED_M and close_touch >= 12 and support_after >= 25
            if passed:
                self.leave_quanta_station(task, clearance, turn_side=side, ignore=drawer)
                self.update_placed_obstacle(object_id)
            return {"passed": bool(passed), "opening_m": opening, "closure_m": closure,
                    "opening_contact_frames": open_touch, "closing_contact_frames": close_touch,
                    "support_after_release_frames": support_before, "support_after_close_frames": support_after,
                    "part_local_closed_m": local.tolist()}
        finally:
            self.quanta_action = None

    def quanta_tray(self, object_id, target_id=None):
        from task_scene import pose

        q, cell = self.q.q, self.cell
        origin, dock, goal, target_dock = cell.tray_stations(object_id, target_id)
        source = cell.source_station(object_id)
        pre = dock - [.30, 0.]
        self.navigate_quanta([pre], ignore=source)
        q.turn_to_yaw(0., yaw_tolerance=.014, max_steps=6500)
        tray = self.trays[object_id]
        self.q.tray = tray
        handles = q._world_handles(tray.get_pose(), HANDLES)
        state = q.measure()
        orientation = state["base_pose"][:3, :3]
        staging = {side: point + [state["position"][0] - dock[0], 0., .08] for side, point in handles.items()}
        lift = state["joint_positions"][q.indices["lift_joint"]]
        height = lift + np.mean([point[2] - state["tcp"][side][2, 3] for side, point in staging.items()])
        q._lift_only(float(np.clip(height, q.model.lower[0], q.model.upper[0] - .02)))
        q._move_tcp(staging, orientation, label="rack_forward_staging")
        q.move_straight(float(dock[0] - q.measure()["position"][0]), tolerance=.012, max_steps=7000)
        # The linked pick's default rack preparation reverses. This rack has
        # already been approached from an outboard waypoint by forward travel.
        tray.owner = "approach_complete"
        result = q.pick_tray(tray, lift_m=.08)
        self.quanta_exit_station = source
        if target_id is None:
            return {**result, "tray_owner": tray.owner}
        cross_x = min(dock[0], target_dock[0]) - .72
        side = math.copysign(1., origin[1] - goal[1])
        self.leave_quanta_station(None, cross_x, turn_side=side, ignore=source)
        destination = (cell.path(target_id),)
        travel = self.navigate_quanta([[cross_x, goal[1]], target_dock], ignore=destination)
        q.turn_to_yaw(0., yaw_tolerance=.014, max_steps=6500)
        release = q.place_tray(pose(goal), approach_m=.08)
        tray.owner = "receiving_rack"
        self.quanta_exit_station = destination
        return {**result, "release": release, "loaded_travel": travel, "tray_owner": tray.owner}

    def pick_r1(self, object_id, report_file):
        cell, r = self.cell, self.r
        if self.held is not None:
            raise ValueError("R1Pro already holds a workpiece")
        block = self.parts[object_id]
        start = block.get_world_pose()[0]
        dock = start[:2] - [.56, -.51]
        ignored = cell.source_station(object_id)
        self.navigate_r1([dock], ignore=ignored, dock=True)
        r.arm = "right"
        r.evidence = self.track(block, start, [0., 0., 0.], fingers(r), cell.path(object_id))
        grip = start + [.016, 0., 0.]
        report = {"phases": []}
        attitude = self.r1_pick_attitude
        r.phase_move("approach", grip + [-.054, 0., .05], 1., report, report_file, attitude=attitude)
        # A contact-aware approach may stop slightly above the nominal
        # center. The subsequent bilateral pinch and lift still gate grasp.
        r.phase_move("descend", grip, 1., report, report_file, attitude=attitude, vertical_clearance_m=.010)
        r.phase_move("close", None, -1., report, report_file)
        r.phase_move("lift", grip + [0., 0., .085], -1., report, report_file, attitude=attitude)
        if r.evidence.lift_contact_frames < 12 or r.evidence.position()[2] < start[2] + .04:
            raise RuntimeError("R1Pro grip or lift failed the physical contact gate")
        self.held = object_id
        self.r1_pick_attitude = None
        self.r1_exit_station = ignored
        r.phase = "transfer"
        return {"passed": True, "object_id": object_id, "lift_m": r.evidence.max_lift,
                "contact_while_lifted_samples": r.evidence.lift_contact_frames}

    def open_r1(self, drawer_id, report_file):
        cell, r = self.cell, self.r
        if self.held is not None:
            raise ValueError("R1Pro needs an empty gripper to open a drawer")
        station = cell.source_station(drawer_id)
        self.navigate_r1([cell.drawer_dock("r1pro", drawer_id)], ignore=station, dock=True)
        r.arm = "right"
        neutral, orientation = r.robot.get_eef_pose(arm=r.arm)
        neutral = np.asarray(neutral).copy()
        attitude = Rotation.from_quat(np.asarray(orientation))
        body, anchor, offset = self.drawers[drawer_id]
        report = {"phases": []}
        measured_handle(r, body, anchor, offset, report, report_file, actor=cell.path(drawer_id) + "/Moving")
        # Give the wrist room to recover by moving the base away from the drawer.
        current_base = np.asarray(r.measure()["position_xyz_m"][:2])
        departure = self.navigate_r1([current_base - [R1_DRAWER_BACKOFF_M, 0.]], ignore=station, dock=True)
        neutral[:2] += np.asarray(departure["end_xy_m"]) - current_base
        for _ in range(260):
            distance, angle = step_tool_pose(r, neutral, attitude, 1.)
            if distance < .008 and angle < .055:
                break
        else:
            raise RuntimeError(f"R1Pro could not recover the open-gripper pose: {distance:.4f} m / {angle:.3f} rad")
        report["ready_pose_error_m"] = distance
        report["ready_orientation_error_rad"] = angle
        report["after_pull_base_backoff_xy_m"] = departure["end_xy_m"]
        report["opening_after_retraction_m"] = self.slide(drawer_id)
        if report["opening_after_retraction_m"] < MINIMUM_OPEN_M:
            raise RuntimeError("The drawer moved out of its loading aperture during gripper retraction")
        self.r1_pick_attitude = attitude
        self.r1_drawer_attitudes[drawer_id] = attitude
        write_json(report_file, report)
        self.r1_exit_station = station
        return {**report, "passed": True}

    def place_r1(self, action, object_id, target_id, report_file):
        cell, r = self.cell, self.r
        if self.held != object_id:
            raise ValueError(f"R1Pro is not holding {object_id}")
        destination = cell.path(target_id)
        station = cell.source_station(target_id)
        dock, target = cell.r1_receiving(action, object_id, target_id)
        arrival = self.navigate_r1([dock], ignore=station, dock=True)
        stacking = action == "stack"
        inserting = action == "seat_peg"
        base = self.parts[target_id] if stacking else None
        low, high = cell.obstacles[destination]
        if base is not None:
            base_start = base.get_world_pose()[0]
            target += base_start - (low + high) / 2
        evidence = r.evidence
        evidence.support_path = cell.r1_socket_seat(target_id) if inserting else destination
        evidence.transfer = target - evidence.center
        tcp = np.asarray(r.measure()["eef_world_positions"][r.arm])
        place = target + tcp - evidence.position()
        report = {"phases": [], "measured_dock_xy_m": arrival["end_xy_m"], "target_position_m": target.tolist()}
        r.phase_move("transfer", place + [0., 0., .086], -1., report, report_file)
        tcp = np.asarray(r.measure()["eef_world_positions"][r.arm])
        place = target + tcp - evidence.position()
        r.phase_move("lower", place + [0., 0., .036 if inserting else .010], -1., report, report_file)
        r.phase_move("release", None, 1., report, report_file)
        r.phase_move("retreat", place + [-.052, 0., .065], 1., report, report_file)
        self.held = None
        for _ in range(18):
            r.step(r.base.action("stop"))
        report.update(evidence.verdict())
        report["support_after_release"] = evidence.released_support_frames
        position, orientation = evidence.block.get_world_pose()
        part_low, part_high = cell.obstacles[cell.path(object_id)]
        part_extent = np.abs(Rotation.from_quat(orientation[[1, 2, 3, 0]]).as_matrix()) @ ((part_high - part_low) / 2)
        if base is not None:
            drift = float(np.linalg.norm(base.get_world_pose()[0] - base_start))
            report["lower_block_drift_m"] = drift
            report["passed"] &= drift <= .008
        if inserting:
            depth = float(high[2] - (position[2] - part_extent[2]))
            lateral = float(np.linalg.norm(position[:2] - target[:2]))
            report["insertion"] = {"depth_m": depth, "lateral_error_m": lateral}
            report["passed"] &= depth >= .024 and lateral <= .006
        else:
            inside = ((position[:2] - part_extent[:2] >= low[:2] - .001).all()
                      and (position[:2] + part_extent[:2] <= high[:2] + .001).all())
            report["passed"] &= bool(inside and abs(position[2] - part_extent[2] - high[2]) < .004)
        report["passed"] &= bool(evidence.released_support_frames >= 12
                                 and np.linalg.norm(evidence.block.get_linear_velocity()) < .025)
        write_json(report_file, report)
        self.update_placed_obstacle(object_id)
        self.r1_exit_station = (*station, cell.path(object_id))
        evidence.subscription = None
        r.evidence = None
        return report

    def r1_gripper_depth(self):
        """Measure the bottom of the gripper housing relative to the TCP."""
        from pxr import Usd, UsdGeom, UsdPhysics

        r = self.r
        link = r.robot.links[f"{r.arm}_gripper_link"]
        position, orientation = link.get_position_orientation()
        attitude = Rotation.from_quat(np.asarray(orientation))
        cache = UsdGeom.XformCache()
        heights = []
        for prim in Usd.PrimRange(link.prim):
            if prim.IsA(UsdGeom.Mesh) and prim.HasAPI(UsdPhysics.CollisionAPI):
                matrix = cache.ComputeRelativeTransform(prim, link.prim)[0]
                vertices = np.array([matrix.Transform(point) for point in UsdGeom.Mesh(prim).GetPointsAttr().Get()])
                heights.append(float(attitude.apply(vertices)[:, 2].min()))
        if not heights:
            raise RuntimeError("R1Pro gripper housing has no measured collision geometry")
        tcp_z = r.measure()["eef_world_positions"][r.arm][2]
        return max(0., float(tcp_z - position[2]) - min(heights))

    def drawer_containment(self, object_id, drawer_id):
        cell = self.cell
        body, anchor, _ = self.drawers[drawer_id]
        position, quaternion = self.parts[object_id].get_world_pose()
        low, high = cell.obstacles[cell.path(object_id)]
        attitude = Rotation.from_quat(quaternion[[1, 2, 3, 0]]).as_matrix()
        extent = np.abs(attitude) @ ((high - low) / 2)
        drawer_pos = body.get_world_pose()[0]
        center = position - (drawer_pos - anchor)
        moving = cell.path(drawer_id) + "/Moving/"
        inner_low = np.array([bounds(cell.stage, moving + "Front")[1][0],
                              bounds(cell.stage, moving + "LeftTray")[1][1]])
        inner_high = np.array([bounds(cell.stage, moving + "Back")[0][0],
                               bounds(cell.stage, moving + "RightTray")[0][1]])
        margins = np.minimum(center[:2] - extent[:2] - inner_low,
                             inner_high - center[:2] - extent[:2])
        floor = bounds(cell.stage, moving + "Floor")[1][2]
        bottom_error = float(abs(center[2] - extent[2] - floor))
        speed = float(np.linalg.norm(self.parts[object_id].get_linear_velocity()))
        return {"passed": bool((margins >= -.002).all() and bottom_error <= .005 and speed < .020),
                "inner_wall_margins_xy_m": margins.tolist(), "bottom_to_floor_error_m": bottom_error,
                "part_relative_to_drawer_m": (position - drawer_pos).tolist(), "part_speed_m_s": speed}

    def load_r1(self, object_id, drawer_id, report_file):
        cell, r = self.cell, self.r
        if self.held != object_id or drawer_id not in self.drawers or self.slide(drawer_id) < MINIMUM_OPEN_M:
            raise ValueError("R1Pro loading requires the identified held object and an open drawer")
        drawer_path = cell.path(drawer_id)
        table = cell.path(cell.entities[drawer_id]["support_id"])
        dock = cell.drawer_dock("r1pro", drawer_id)
        arrival = self.navigate_r1([dock], ignore=(drawer_path, table), dock=True)
        body, anchor, offset = self.drawers[drawer_id]
        evidence = r.evidence
        object_height = (cell.obstacles[cell.path(object_id)][1][2] - cell.obstacles[cell.path(object_id)][0][2]) / 2
        goal = body.get_world_pose()[0] + [.065, 0., .025 + object_height]
        evidence.transfer = goal - evidence.center
        evidence.support_path = drawer_path + "/Moving/Floor"
        target = goal + np.asarray(r.measure()["eef_world_positions"][r.arm]) - evidence.position()
        drawer_dz = body.get_world_pose()[0][2] - anchor[2]
        handle_top = bounds(cell.stage, drawer_path + "/Moving/Handle")[1][2] + drawer_dz
        hover = target + [0., 0., .085]
        hover[2] = max(hover[2], handle_top + .075)
        opening = self.slide(drawer_id)
        report = {"phases": [], "requested_dock_xy_m": dock.tolist(),
                  "measured_dock_xy_m": arrival["end_xy_m"], "handle_height_m": float(anchor[2] + offset[2]),
                  "handle_top_m": float(handle_top), "opening_before_release_m": opening}
        write_json(report_file, report)
        r.phase_move("transfer", hover, -1., report, report_file)
        depth = self.r1_gripper_depth()
        release = target + [0., 0., .052]
        release[2] = max(release[2], handle_top + depth + .016)
        report.update(gripper_depth_m=depth, release_tcp_xyz_m=release.tolist())
        r.phase_move("lower", release, -1., report, report_file)
        r.phase_move("release", None, 1., report, report_file)
        lift_clear = np.asarray(r.measure()["eef_world_positions"][r.arm]).copy()
        lift_clear[2] = max(hover[2] + .012, release[2] + .043)
        r.phase_move("lift_clear", lift_clear, 1., report, report_file)
        retreat = np.array([target[0] - .061, target[1], lift_clear[2]])
        r.phase_move("retreat", retreat, 1., report, report_file)
        report.update(placement=evidence.verdict(), support_samples=evidence.released_support_frames,
                      opening_after_release_m=self.slide(drawer_id))
        write_json(report_file, report)
        if (not report["placement"]["passed"] or evidence.released_support_frames < 12
                or abs(report["opening_after_release_m"] - opening) > .008):
            raise RuntimeError("R1Pro release did not settle on the drawer floor")
        self.held = None
        attitude = self.r1_drawer_attitudes.pop(drawer_id, None)
        if attitude is None:
            push_handle_closed(r, body, anchor, offset, report, report_file, actor=drawer_path + "/Moving")
        else:
            measured_handle(r, body, anchor, offset, report, report_file, closing=True,
                            actor=drawer_path + "/Moving", attitude=attitude)
        containment = self.drawer_containment(object_id, drawer_id)
        report["closed_containment"] = containment
        write_json(report_file, report)
        if not containment["passed"]:
            raise RuntimeError("The workpiece moved out of containment during drawer closure")
        self.update_placed_obstacle(object_id)
        self.r1_exit_station = (drawer_path, table, cell.path(object_id))
        return {"passed": True, "closure_m": self.slide(drawer_id),
                "part_relative_to_drawer_m": containment["part_relative_to_drawer_m"], "closed_containment": containment,
                "close_contact_samples": report["close_contact_samples"], "support_samples": evidence.released_support_frames,
                "measured_dock_xy_m": arrival["end_xy_m"], "handle_height_m": report["handle_height_m"]}
