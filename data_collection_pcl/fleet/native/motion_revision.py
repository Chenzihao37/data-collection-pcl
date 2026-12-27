"""Single assembly Quanta, northbound loaded cart, bounded native assembly entry."""

from contextlib import nullcontext
import hashlib
import json
import math

import numpy as np
from direct_workflow import DirectWorkflow
from task_scene import pose_error
from workflow import ROOT

from post_assembly import POST_LABELS
from pre_assembly_audit import PreAssemblyAudit
from single_robot_setup import measured_carrier, payload_snapshot, prepare_work_handoff
from agent_dispatch import AgentDispatcher, dispatch_actions


PRE_LABELS = (
    "Loaded cart drives north to dock", "Docked raw inventory [MOCK VQA]",
    "Assembly Quanta raises and opens empty hands", "Assembly Quanta drives east",
    "Assembly Quanta approaches the docked cart from the north", "Measured two-hand pickup alignment",
    "Raw payload on stationary cart [MOCK VQA]", "Assembly Quanta grips, lifts and tucks raw tray",
    "Forward delivery, direct WORK placement and stationary support transfer",
    "Native assembly entry and three camera views [MOCK VQA]",
)


def pickup_target(board, standoff):
    yaw = math.atan2(board[1, 0], board[0, 0])
    return board[:2, 3] - standoff*np.array([math.cos(yaw), math.sin(yaw)]), yaw


class TurnRate:
    """Slew the applied angular command at 240 Hz, including entry and braking."""
    def __init__(self, cap, record):
        self.cap, self.record, self.rate = cap, record, 0.
        record.update(yaw_rate_limit_rad_s=cap, max_yaw_command_rad_s=0.)

    def __call__(self, requested):
        target = max(-self.cap, min(self.cap, requested))
        self.rate += max(-1.2/240, min(1.2/240, target-self.rate))
        self.record["max_yaw_command_rad_s"] = max(self.record["max_yaw_command_rad_s"], abs(self.rate))
        return self.rate


def _is_half_turn(raw_delta):
    # The unwrapped waypoint delta encodes the certified side of the turn.
    return abs(abs(raw_delta) - math.pi) < .5


def _turn_lock_active(error, half_turn):
    # Arrival drift can flip the wrapped error. Allow normal corrections near the goal.
    return abs(error) > (1.2 if half_turn else 2.8)


def _dog_driver(executor, record, limit):
    from dog_forward_navigation import ForwardDogNavigation, turn_in_place
    dog, clock = executor.clock.robots["aliengo"], executor.clock

    class SmoothNavigation(ForwardDogNavigation):
        def __init__(self, yaw):
            super().__init__(yaw)
            self.direction = 0.
            self.half_turn = False

        def hold(self):
            self.half_turn = False
            super().hold()

        def walk(self):
            self.half_turn = False
            super().walk()

        def command(self, *args, **kwargs):
            vx, vy, wz = super().command(*args, **kwargs)
            if self.mode == "turn" and _turn_lock_active(self.last["heading_error_rad"], self.half_turn):
                wz = math.copysign(abs(wz), self.direction)
            wz = limit(wz)
            self.last["yaw_rad_s"] = wz
            return vx, vy, wz

    nav = dog.forward_navigation = SmoothNavigation(dog.zm.yaw(dog.measure()[1]))

    def drive(a, b):
        dog.command_mode = "navigate"
        if a[:2] == b[:2]:
            dog.phase = "central_turn"
            raw_delta = b[2] - a[2]
            nav.half_turn = _is_half_turn(raw_delta)
            nav.direction = raw_delta if nav.half_turn else math.remainder(raw_delta, math.tau)
            turn = turn_in_place(clock, dog, b[2])
            nav.hold()
            return dict(turn=turn)
        dog.phase = "central_walk"
        start, goal = np.asarray(a[:2]), np.asarray(b[:2])
        direction = (goal-start)/np.linalg.norm(goal-start)
        nav.walk()
        stable, cross = 0, 0.
        for _ in range(12000):
            xy = dog.measure()[0][:2]
            remaining = float((goal-xy) @ direction)
            ahead = goal - max(0., remaining-.35)*direction
            dog._set_goal(ahead)
            if remaining <= .035:
                nav.hold()
            clock.step()
            p, _, velocity = dog.measure()
            if nav.last["mode"] == "walk" and (nav.last["forward_m_s"] < 0 or nav.last["lateral_m_s"]):
                raise RuntimeError("Invalid patrol walk command")
            cross = max(cross, abs(float((p[:2]-start) @ [-direction[1], direction[0]])))
            if cross > .16:
                raise RuntimeError("Aliengo left the central approach")
            ready = nav.mode == "hold" and math.dist(p[:2], goal) < .12 and np.linalg.norm(velocity[:2]) < .07
            stable = stable+1 if ready else 0
            if stable >= 24:
                break
        else:
            raise TimeoutError("Aliengo missed its patrol waypoint")
        record["max_cross_track_m"] = max(record["max_cross_track_m"], cross)
        clock.stop("aliengo", hold_position=True)
        return dict(maximum_cross_track_m=cross)

    return drive


def _cart_leg(executor, a, b, limit):
    """Track either heading with the original mecanum drives and a nonnegative forward input."""
    clock = executor.clock
    cart = clock.robots["zm_robot"]
    turning = a[:2] == b[:2]
    raw_delta = b[2] - a[2]
    half_turn = _is_half_turn(raw_delta)
    travel = np.array([math.cos(b[2]), math.sin(b[2])])
    target = np.array(b[:2])
    cart._set_goal(target)
    cart.command_mode = "navigate"
    speed, stable, max_drift = 0., 0, 0.
    try:
        for _ in range(20000):
            pos, quat, velocity = cart.measure()
            yaw = cart.zm.yaw(quat)
            error = math.remainder(b[2]-yaw, math.tau)
            if turning and _turn_lock_active(error, half_turn):
                error = math.copysign(abs(error), raw_delta)
            yaw_request = 1.65*error - .12*velocity[5] if abs(error) > .006 else 0.
            wz = limit(max(-.42, min(.42, yaw_request)))
            delta = target - pos[:2]
            side = np.array([-math.sin(yaw), math.cos(yaw)])
            remain = float(delta @ travel)
            demand = 0. if turning or remain < .005 else min(.22, 1.8*remain)
            speed += max(-.55/240, min(.45/240, demand-speed))
            # Correct cross-track error independently of distance to the goal.
            # A few milliradians of yaw error on the long return leg must not
            # become centimetres of unintended lateral travel.
            cross = delta if turning else delta - remain*travel
            sideways = speed*(travel @ side) + 2.*(cross @ side) - .45*(velocity[:2] @ side)
            lateral = float(np.clip(sideways, -.05, .05))
            drift = float(np.linalg.norm(delta)) if turning else abs(float(delta[0]))
            max_drift = max(max_drift, drift)
            if drift > .035:
                raise RuntimeError("Cart left its screened central path")
            ready = np.linalg.norm(delta) < .008 and abs(error) < .012 and wz == 0. and speed == 0.
            if ready:
                executor.flow.audit.patrol_command = (0., 0., 0.)
                stable = stable+1 if np.linalg.norm(velocity[:3]) < .01 and np.linalg.norm(velocity[3:]) < .02 else 0
            else:
                executor.flow.audit.patrol_command = (speed, lateral, wz)
                stable = 0
            clock.step()
            if stable >= 32:
                executor.flow.check_parts_on_board()
                return dict(maximum_cross_track_m=max_drift)
        raise TimeoutError("Cart failed to settle at patrol waypoint")
    finally:
        clock.stop("zm_robot")


def _quanta_turn(q, clock, a, b, limit):
    raw_delta = b[2] - a[2]
    half_turn = _is_half_turn(raw_delta)
    stable = 0
    try:
        for _ in range(4800):
            state = q.measure()
            error = math.remainder(b[2]-state["yaw"], math.tau)
            if _turn_lock_active(error, half_turn):
                error = math.copysign(abs(error), raw_delta)
            if math.dist(state["position"][:2], b[:2]) > .045:
                raise RuntimeError("Turn drift exceeded the screened approach")
            wz = limit(math.copysign(min(.43, max(.09, 1.6*abs(error))), error) if abs(error) > .006 else 0.)
            q._velocity(0., wz)
            clock.step()
            stable = stable+1 if abs(error) <= .008 and abs(wz) < .01 and abs(state["root_velocity"][5]) < .04 else 0
            if stable >= 30:
                return {}
        raise TimeoutError("Unable to settle patrol heading")
    finally:
        q._velocity(0., 0.)


def central_route(executor, record, sensor, plan):
    """Run the issued SE(2) legs and stop at every certified camera pose."""
    from contextlib import ExitStack
    from unittest.mock import patch
    from central_perception import inspect_stop
    from rsi_scene import ASSEMBLY, CART, DOG, R1
    from composable_scheduler import PIPERGO2

    actor, clock = record["agent_id"], executor.clock
    phase = record["phase"]
    points, scans = plan["waypoints"], plan["inspection_indices"]
    limit = TurnRate(plan["yaw_rate_limit_rad_s"], record)
    record.update(planned_route=points, waypoints=[], max_cross_track_m=0., walking_reverse_commands=0,
                  phase_spans=[], scan_stops=[])

    def span(name):
        if record["phase_spans"]:
            record["phase_spans"][-1]["end"] = executor.step
        start = executor.step if record["phase_spans"] else record["physics_step_start"]
        record["phase_spans"].append(dict(phase=name, start=start))

    span(phase+"_approach")
    with ExitStack() as stack:
        if actor == DOG:
            drive = _dog_driver(executor, record, limit)
            dog = clock.robots["aliengo"]
            def measure_yaw():
                return float(dog.zm.yaw(dog.measure()[1]))
        elif actor == R1:
            executor.status = "busy"
            executor.active = record["skill"]
            def measure_yaw():
                base = executor.transforms()[executor.links.index("base_link")]
                return math.atan2(base[1, 0], base[0, 0])
            def drive(a, b):
                # The quintic blend peaks at 1.875 times its mean velocity.
                seconds = 1.875*max(math.dist(a[:2], b[:2])/.60, abs(b[2]-a[2])/.68)
                ticks = max(240, math.ceil(seconds*240))
                peak = 1.875*abs(b[2]-a[2])*240/ticks
                record["max_yaw_command_rad_s"] = max(record["max_yaw_command_rad_s"], peak)
                return executor._base(b, ticks)
        elif actor == ASSEMBLY:
            q = executor.flow.fleet.select("assembly", 1)
            def measure_yaw():
                return float(q.measure()["yaw"])
            def drive(a, b):
                if a[:2] == b[:2]:
                    return _quanta_turn(q, clock, a, b, limit)
                empty_leg(q, b[:2])
                return {}
        elif actor == CART:
            executor.flow.verify_cart_load()
            audit = executor.flow.audit
            audit.wake_cart()
            audit.phase = "central_patrol"
            audit.patrol_command = (0., 0., 0.)
            def measure_yaw():
                cart = clock.robots["zm_robot"]
                return float(cart.zm.yaw(cart.measure()[1]))
            def drive(a, b):
                return _cart_leg(executor, a, b, limit)
        elif actor == PIPERGO2:
            ctrl = executor.host.pipergo2_ctrl
            executor.pipergo2_active = record["skill"]
            ctrl.phase = "central_patrol"
            def measure_yaw():
                # The control callback measures before advancing physics.
                ctrl._measure()
                return float(ctrl.yaw)
            nav_command = ctrl.nav.command
            def ramped(*args, **kwargs):
                vx, vy, wz = nav_command(*args, **kwargs)
                # Compensate for the central controller's heading gain only
                # during patrol. Its recovery controller remains unchanged.
                gain = (1. if ctrl.holding else 2.2)*ctrl.turn_gain
                return vx, vy, limit(wz*gain)/gain
            stack.enter_context(patch.object(ctrl.nav, "command", ramped))
            def drive(a, b):
                ctrl.follow_route({"waypoints": [a, b]}, clock.step)
                return {}
        else:
            raise ValueError("Missing central route driver")

        for index, (a, b) in enumerate(zip(points, points[1:]), 1):
            start = executor.step
            data = drive(a, b)
            xy = executor.observe().live_poses[actor]["position_xy"]
            tolerance = {DOG: .12, PIPERGO2: .07, ASSEMBLY: .045}.get(actor, .015)
            if math.dist(xy, b[:2]) > tolerance:
                raise RuntimeError("Missed a certified central patrol waypoint")
            if index in scans:
                yaw = measure_yaw()
                if not math.isfinite(yaw):
                    raise RuntimeError("Invalid inspection stop heading")
                if actor in (DOG, PIPERGO2) and abs(math.remainder(b[2]-yaw, math.tau)) > .04:
                    # Reuse the patrol's rate limiter and turn around the measured
                    # pivot. Alignment belongs to this leg, outside the scan ticks.
                    pivot = xy if actor == DOG else list(map(float, ctrl.position[:2]))
                    alignment_start = executor.step
                    turn = drive([*pivot, yaw], [*pivot, b[2]])
                    if actor == DOG:
                        clock.stop("aliengo", hold_position=True)
                    data["alignment"] = dict(start_step=alignment_start, end_step=executor.step,
                                             initial_yaw_rad=yaw, target_yaw_rad=b[2], **turn)
                    xy = executor.observe().live_poses[actor]["position_xy"]
                    if math.dist(xy, b[:2]) > tolerance:
                        raise RuntimeError("Missed a certified central patrol waypoint")
            data.update(target=b, measured_xy=xy, start_step=start, physics_step=executor.step)
            record["waypoints"].append(data)
            if index not in scans:
                continue
            span("inspection_stop")
            start = executor.step
            clock.step(plan["scan_ticks"]-sensor.sustained_ticks)
            for _ in range(sensor.sustained_ticks):
                clock.step()
                sensor.sample(executor.step)
            stopped = executor.observe().live_poses[actor]["position_xy"]
            if math.dist(stopped, b[:2]) > tolerance or executor.step-start != plan["scan_ticks"]:
                raise RuntimeError("Invalid inspection stop or duration")
            yaw = measure_yaw()
            if not math.isfinite(yaw):
                raise RuntimeError("Invalid inspection stop heading")
            error = abs(math.remainder(b[2]-yaw, math.tau))
            record["scan_stops"].append(dict(target=b, measured_xy=stopped, start=start, end=executor.step,
                                             measured_yaw_rad=yaw, yaw_error_rad=error))
            if error > .10:
                raise RuntimeError("Invalid inspection stop heading")
            result = inspect_stop(executor, record, sensor, phase)
            visible = any(t["last_seen_step"] == executor.step for t in sensor.tracks.values())
            if result["hazard_detected"] != visible or (phase == "verification" and not result["corridor_clear"]):
                raise RuntimeError("Onboard vision does not confirm the measured lane")
            span("retreat" if index == scans[-1] else "continue_patrol")

        if actor == DOG:
            executor._park_inspection_dog()
            executor.discovery_hold = executor.flow.audit.restore_parked_controls[-1]
        elif actor == CART:
            audit.global_high_y = audit.high_y = float(clock.measure("zm_robot")[0][1])
            audit.phase = "opening"
            executor.archive_parking("opening_cart")
            audit.enter_parking("zm_robot")
        elif actor == R1:
            executor.status, executor.active = "idle", None
        elif actor == PIPERGO2:
            if not ctrl.in_standby:
                raise RuntimeError("Missing standby after central patrol")
            ctrl.phase = "standby"
            executor.pipergo2_active = None
    record["phase_spans"][-1]["end"] = executor.step
    return sensor.observations()


def empty_leg(q, target):
    """Close the loop on the remaining positive distance for each <=1.5 m atom."""
    if q.carry is not None:
        raise RuntimeError("Empty approach requires released hands")
    target = np.asarray(target, float)
    initial = q.measure()["position"][:2].copy()
    count = max(1, math.ceil(np.linalg.norm(target-initial)/1.2))
    turns, moves = [], []
    for i in range(count):
        delta = target-q.measure()["position"][:2]
        heading = math.atan2(delta[1], delta[0])
        turns.append(q.turn_to_yaw(heading, yaw_tolerance=.006))
        state = q.measure()
        distance = float((target-state["position"][:2]) @ [math.cos(state["yaw"]), math.sin(state["yaw"])])/(count-i)
        if not .005 < distance <= 1.5:
            raise RuntimeError("Empty approach left its forward atom bounds")
        moves.append(q.move_straight(distance, tolerance=.005, stop_margin_m=.002, max_steps=8000))
    end = q.measure()["position"][:2]
    if np.linalg.norm(end-target) > .02:
        raise RuntimeError("Empty approach missed the measured waypoint")
    return dict(start_xy=initial.tolist(), target_xy=target.tolist(), measured_end_xy=end.tolist(), turns=turns, segments=moves)


def move_held(q, target, label):
    from fine_carry import move_finely
    from transport_ik import continuous_docking_ik
    goals = q._world_handles(target, q.carry["handles"])
    rotation = target[:3, :3] @ q.carry["rotation_offset"].T
    with continuous_docking_ik(q) as continuity:
        continuity["scope"] = label
        move = move_finely(q, goals, rotation, label=label, max_total_steps=18000)
    return dict(motion=move, continuity=continuity)


def retract_for_turn(q, distance, mast):
    """Shorten the swept radius at the stopped base before pivoting clear of a support."""
    from transport_ik import continuous_docking_ik
    state = q.measure()
    delta = distance * state["base_pose"][:3, 0]
    if q.carry is not None:
        target = measured_carrier(q.carry["tray"]).copy()
        target[:3, 3] -= delta
        motion = move_held(q, target, "central_pre_turn_retraction")
    else:
        # Start from the measured, opened hands already above the handles.
        # Small axial segments keep the fingertips clear of the deposited load.
        tcp = state["tcp"]
        motion = []
        with continuous_docking_ik(q):
            for t in np.linspace(0., 1., math.ceil(distance/.025)+1)[1:]:
                goals = {s: pose[:3, 3]-t*delta for s, pose in tcp.items()}
                motion.append(q._move_tcp(goals, tcp["left"][:3, :3], label="central_empty_retraction"))
    return dict(retraction=motion, raise_mast=q._lift_only(mast))


def forward_withdrawal(q, target_y, *, west_to=None):
    """Both release sites face south. Turn via east, then leave facing the travel direction."""
    from post_assembly import axis_leg, NORTH, SOUTH
    def turn(yaw):
        return q.turn_to_yaw(yaw, yaw_tolerance=.006)
    motion = [turn(0.), turn(NORTH), axis_leg(q, target_y, 1, NORTH)]
    if west_to is None:
        motion.extend([turn(0.), turn(SOUTH)])
    else:
        motion.extend([turn(math.pi), axis_leg(q, west_to, 0, math.pi), turn(NORTH), turn(0.)])
    return motion


def grip_cart_load(q, tray):
    """Use native measured-TCP pick atoms, calibrating at closure before the first lift tick."""
    from quanta_atomic import _average_rotation
    from grip_continuity07g import calibrated_handles
    if q.carry is not None or tray.owner != "zmrobo" or tray.cart_relative is None:
        raise RuntimeError("Only a seated cart load can transfer to empty hands")
    q.stop()
    nominal = q._handles(tray)
    q._fingers(True)
    pose = measured_carrier(tray)
    rotation = q.measure()["base_pose"][:3, :3]
    goals = q._world_handles(pose, nominal)
    approach = {s: p+[0., 0., .08] for s, p in goals.items()}
    result = dict(approach=q._move_tcp(approach, rotation, label="measured_cart_pick_approach"))
    result["descend"] = q._move_tcp(goals, rotation, label="measured_cart_pick_descend")
    result["close"] = q._fingers(False)
    state, pose = q.measure(), measured_carrier(tray)
    hands = calibrated_handles(q, pose, nominal, state)
    measured = _average_rotation([state["tcp"][s][:3, :3] for s in hands])
    q.carry = dict(tray=tray, handles=hands, rotation_offset=measured.T @ pose[:3, :3])
    tray.owner, tray.cart_relative = "quanta_x1", None
    event = dict(event="measured_cart_to_assembly_grip", physics_step=tray.runtime.budget.steps,
                 pose_at_close=pose.tolist(), measured_local_handles={s: p.tolist() for s,p in hands.items()},
                 contact_force_grasp_validated=False)
    tray.host.report["beam_payload"]["transitions"].append(event)
    target = pose.copy()
    target[2, 3] += .12
    result.update(grip=event, lift=move_held(q, target, "vertical_cart_lift"))
    rise = float(measured_carrier(tray)[2, 3]-pose[2, 3])
    if rise < .095:
        raise RuntimeError("Measured board lift did not clear its support")
    return dict(result, measured_lift_m=rise)


class RevisedWorkflow(DirectWorkflow):
    def __init__(self, host, guard, patrols, save):
        super().__init__(host, guard, patrols, save)
        self.cert = host.gate1
        self.params = self.cert["certified_parameters"]
        self.q = self.fleet.robots["assembly"]
        self.report["motion_revision"] = "single_robot_cart_loaded_pre12"
        for row, label in zip(self.catalog["actions"][2:12], PRE_LABELS):
            row["label"] = label
        self.catalog["pre_assembly"] = dict(material_initial_support="zmrobo", tray_handler="assembly",
                                            parked_station="parts", cutoff=12)
        for row,label in zip(self.catalog["actions"][114:], POST_LABELS):
            row["label"] = label
        self.catalog["pre_assembly"]["cutoff"] = self.report["trajectory_revision"]["through_action"]
        self.report["motion_revision"] = "single_robot_zero_reverse"
        path = self.out / "source_snapshot/full_task_actions.json"
        path.write_text(json.dumps(self.catalog, indent=2) + "\n")
        self.report["task_specification_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
        payload_snapshot(self, "initial")
        self.audit = PreAssemblyAudit(self)
        host.pre_assembly_audit = self.audit
        if "post_initialization" in self.report:
            self.audit.phase = "cold_work"
        revision = self.report["trajectory_revision"]
        plan, agent_env = revision.get("agent_plan"), revision.get("agent_env")
        self.agent_scheduler = AgentDispatcher(self, plan, agent_env=agent_env) if plan or agent_env else None

    def verify_cart_load(self):
        if self.tray.owner != "zmrobo" or self.fleet.check_holder():
            raise RuntimeError("Cart requires the load and released hands before departure")

    def drive_loaded_cart(self, start, dock, action_id, *, parking_key=None):
        route = json.loads((ROOT / "output/geometry/routes05/route_certificate.json").read_text())
        if (route["environment_sha256"] != self.cert["input_geometry"]["environment_layer_sha256"]
                or route["environment_sha256"] != self.report["environment"]["source"]["sha256"]):
            raise RuntimeError("Factory differs from the certified cart route")
        if np.linalg.norm(self.r.measure("zm_robot")[0][:2]-start) > .015:
            raise RuntimeError("Cart starts outside its approved tracking band")
        corridor = dict(route["corridor_constraint"], x_center_m=start[0], y_interval_m=[start[1], dock[1]])
        if self.audit.cart_lock is not None:
            self.audit.wake_cart()
        self.audit.phase = "approach"
        self.audit.high_y = self.r.measure("zm_robot")[0][1]
        arrival = self.audit.stop_at_patrol_waypoint(dock,parking_key) if parking_key else nullcontext()
        with arrival:
            return self.r.goto_xy("zm_robot", dock, max_steps=18000, action_id=action_id,
                                  corridor_constraint=corridor, cross_track_tolerance_m=.015)

    def dock_material_cart(self):
        self.verify_cart_load()
        payload_snapshot(self, "settled_before_drive")
        previous = self.report.get("opening_inspection", {})
        start = self.params["cart_start_xy"]
        resumed = previous.get("agent_id") == "zm_cart" and previous.get("checkpoint_reached")
        if resumed:
            start = previous["waypoints"][-1]["target"][:2]
        dock = self.params["cart_dock_xy"]
        self.focus("navigation", "Loaded cart arrives", actor=self.r.robots["zm_robot"].path, props=[self.tray.path])
        result = self.drive_loaded_cart(start,dock,3,parking_key="inbound_dock_after_inspection" if resumed else None)
        # goto_xy's finally stops the drives in zero mode. Latch this measured point.
        self.audit.latch_dock()
        self.r.step(120)
        if self.audit.cart_lock is None:
            self.audit.enter_parking("zm_robot")
        sample = payload_snapshot(self, "docked")
        return dict(target_xy=dock, navigation=result, arrived_step=sample["physics_step"],
                    native_support_error=sample["native_to_cart_target_error"])

    def vqa_receipt(self, spec):
        receipt = super().vqa_receipt(spec)
        if spec["id"] == 49 and "post_initialization" in self.report:
            receipt["checks"]["workflow_gate"] = dict(passed=bool(self.tray.assembled and self.tray.owner == "assembly_support"),
                measured=self.check_parts_on_board(), criterion="Native product on WORK from verified R15 assembly")
        if spec["id"] in (4, 9):
            error = pose_error(measured_carrier(self.tray), self.scene.cart_target())
            passed = (self.tray.owner == "zmrobo" and not self.fleet.check_holder()
                      and self.audit.anchor is not None and error["position_m"] <= .0005
                      and error["orientation_rad"] <= .0005)
            receipt["checks"]["workflow_gate"] = dict(passed=bool(passed),
                measured=dict(owner=self.tray.owner, support_error=error, part_errors=self.check_parts_on_board()),
                criterion="Five native loose parts on the measured stationary cart deck")
        return receipt

    def raise_empty_hands(self):
        q = self.fleet.select("assembly", 5)
        self.focus_station("assembly")
        if q.carry is not None:
            raise RuntimeError("Receiver must start empty")
        result = dict(lift=q._lift_only(.40), open=q._fingers(True))
        height = min(float(t[2, 3]) for t in q.measure()["tcp"].values())
        if height < .90:
            raise RuntimeError("Raised hands below receiver clearance")
        return dict(result, minimum_tcp_height_m=height)

    def current_pickup_target(self):
        standoff = math.dist(self.params["pickup_xy_yaw"][:2], self.params["cart_dock_xy"])
        return pickup_target(measured_carrier(self.tray), standoff)

    def east_to_cart_lane(self):
        target, _ = self.current_pickup_target()
        return empty_leg(self.q, [target[0], self.params["assembly_initial_xy_yaw"][1]])

    def south_to_pickup(self):
        target, _ = self.current_pickup_target()
        return empty_leg(self.q, target)

    def align_pickup(self):
        target, yaw = self.current_pickup_target()
        turn = self.q.turn_to_yaw(yaw, yaw_tolerance=.006)
        state = self.q.measure()
        xy_error = float(np.linalg.norm(target-state["position"][:2]))
        yaw_error = abs(math.remainder(yaw-state["yaw"], 2*math.pi))
        if xy_error > .020 or yaw_error > .012 or self.audit.anchor is None:
            raise RuntimeError("Measured cart-side pickup alignment failed")
        return dict(turn=turn, target_xy=target.tolist(), target_yaw=yaw,
                    measured_xy=state["position"][:2].tolist(), xy_error_m=xy_error, yaw_error_rad=yaw_error)

    def pick_and_tuck(self):
        q = self.fleet.select("assembly", 10)
        self.focus("manipulation", "Pick from stationary cart", actor=q.evidence["prim_path"], props=[self.tray.path])
        self.audit.phase = "pickup"
        result = grip_cart_load(q, self.tray)
        self.check_parts_on_board()
        self.audit.phase = "tuck"
        relative = np.asarray(self.cert["high_carry"]["carrier_relative_to_base"])
        target = q.measure()["base_pose"] @ relative
        result["high_carry"] = move_held(q, target, "measured_high_carry")
        actual = np.linalg.inv(q.measure()["base_pose"]) @ measured_carrier(self.tray)
        error = pose_error(actual, relative)
        if error["position_m"] > .008 or error["orientation_rad"] > .015:
            raise RuntimeError("Measured tuck differs from the screened high carry")
        result.update(measured_carrier_relative_to_base=actual.tolist(), high_carry_error=error)
        payload_snapshot(self, "held")
        return result

    def dock_board(self):
        from docking import WORK
        from forward_transport08 import forward_axis
        from precise_loaded_turn import turn_loaded_precisely
        from direct_table_transfer import place_on_worktable

        q = self.q
        if (q.carry is None or q.carry["tray"] is not self.tray or self.fleet.check_holder() != ["assembly"]
                or self.audit.anchor is None):
            raise RuntimeError("Direct inbound delivery requires one measured holder and a parked cart")
        self.audit.phase = "loaded_transport"
        self.focus_station("assembly")
        x, y, south = self.params["table_standoff_xy_yaw"]
        legs = []
        self.report["loaded_route_measurements"] = []
        def leg(name, operation):
            before, tick = q.measure(), self.r.budget.steps
            atom = operation()
            after = q.measure()
            measured = dict(name=name, start_step=tick, end_step=self.r.budget.steps,
                            start_xy_yaw=[*before["position"][:2], before["yaw"]],
                            end_xy_yaw=[*after["position"][:2], after["yaw"]])
            self.report["loaded_route_measurements"].append(measured)
            legs.append(dict(measured, motion=atom))
            self.save()
        def turn(yaw):
            return turn_loaded_precisely(q, yaw, yaw_tolerance=.006)
        leg("turn_west_at_dock", lambda: turn(-math.pi))
        leg("turn_north_at_dock", lambda: turn(math.pi/2))
        leg("forward_north", lambda: forward_axis(q, 1, y, heading=math.pi/2))
        leg("turn_west", lambda: turn(math.pi))
        leg("forward_west", lambda: forward_axis(q, 0, x, heading=math.pi))
        leg("face_table", lambda: turn(south))
        endpoint = float(np.linalg.norm(q.measure()["position"][:2]-[x,y]))
        for row in (legs[2], legs[4]):
            distances = [s["requested_distance_m"] for s in row["motion"]["segments"]]
            if len(distances) != 2 or not all(0 < d <= 1.5 for d in distances):
                raise RuntimeError("Expected two positive bounded atoms on each loaded leg")
        if endpoint > .025:
            raise RuntimeError("Missed measured table standoff")
        self.audit.phase = "work_placement"
        self.focus("manipulation", "Place raw tray on WORK", actor=q.evidence["prim_path"], props=[self.tray.path])
        place = place_on_worktable(q, self.tray, WORK)
        if self.tray.owner != "assembly_support" or self.fleet.check_holder():
            raise RuntimeError("Work support must take the board before base withdrawal")
        self.focus_station("assembly")
        if self.report.get("r1pro_rsi", {}).get("central_demo"):
            retreat = dict(tuck=retract_for_turn(q, .52, .57), route=forward_withdrawal(q, y+.35))
        else:
            retreat = q.retreat(.30)
        payload_snapshot(self, "work_before_handoff")
        handoff = prepare_work_handoff(self.tray)
        payload_snapshot(self, "work_after_handoff")
        self.report["incoming_assembly_forward08"] = dict(passed=True, forward_only=True,
            transport_reverse_commands=self.audit.carried["reverse_commands"], measured_standoff_error_m=endpoint,
            source_worktable_target_unchanged=True)
        return dict(legs=legs, place=place, empty_withdrawal=retreat, source_support_handoff=handoff)

    def assembly_entry(self):
        import gate2_shared_views as views
        task = self.host.task
        if (self.tray.owner != "assembly_support" or self.tray.transport_joints or task.failed or task.step_counter != 0
                or not self.report["stationary_support_continuity"]["checked_ticks"]):
            raise RuntimeError("Native support handoff is incomplete at assembly entry")
        board_check = self.check_parts_on_board()
        vqa = self.vqa.evaluate(12, self.vqa_receipt)
        entry = self.guard.prepare_control_entry()
        binding = self.out / "assembly_native_usd_binding.json"
        if not json.loads(binding.read_text())["passed"]:
            raise RuntimeError("Native USD binding failed")
        # The camera warm-up requests zero physical steps. Seal the measured
        # motion stream on its actual final clock before rendering.
        self.audit.finish(12)
        bounded = self.report["trajectory_revision"]["through_action"] == 12
        if bounded:
            self.host.recorder.close(status="closed")
        self.report["physics_steps"] = self.r.budget.steps
        self.report["assembly_entry"] = dict(passed=False, physics_stamp=entry["physics_stamp"],
            binding=binding.name, control_entry="assembly_native_control_entry.json",
            source_assembly_steps=task.step_counter, image_review="awaiting_native_capture")
        self.save()
        if self.report.get("r1pro_rsi", {}).get("skip_camera"):
            self.report["assembly_entry"].update(passed=True, image_review="skipped_headless",
                                                 images=[], camera_review_performed=False)
            return dict(vqa=vqa, part_errors=board_check, **self.report["assembly_entry"])
        directory = self.out / "assembly_entry_review"
        ready = views.capture_for_review(self.host, self.guard, directory, views.SharedCameraEnv(self.host, self.guard))
        names = {"native_third_person_front.png", "native_left_wrist.png", "native_right_wrist.png"}
        if ({r["file"] for r in ready["images"]} != names or ready["physics_stamp"] != entry["physics_stamp"]
                or task.step_counter != 0 or not ready["native_unchanged"]):
            raise RuntimeError("Incomplete assembly entry capture or advanced control clock")
        for row in ready["images"]:
            if hashlib.sha256((directory / row["file"]).read_bytes()).hexdigest() != row["sha256"]:
                raise RuntimeError("Entry image digest mismatch")
        self.report["assembly_entry"] = dict(passed=True, physics_stamp=entry["physics_stamp"],
            binding=binding.name, control_entry="assembly_native_control_entry.json",
            images=[str((directory/r["file"]).relative_to(self.out)) for r in ready["images"]],
            source_assembly_steps=task.step_counter, image_review="awaiting_architect_review" if bounded else "accepted")
        return dict(vqa=vqa, part_errors=board_check, **self.report["assembly_entry"])

    def pre(self, *, skip_dog=False, handoff_probe=False):
        if handoff_probe:
            raise ValueError("Gate 2 starts with the loaded cart at its approved spawn")
        from routes import dog_manhattan
        through = self.report["trajectory_revision"]["through_action"]
        composable = self.report.get("r1pro_rsi", {}).get("composable")
        if through not in ((2, 4, 12, 121) if composable else (2, 4, 12) if "r1pro_rsi" in self.report else (7, 12, 121)):
            raise ValueError("Unsupported action cutoff")
        self.report["bounded_omitted_actions"] = ([1,2] if skip_dog else []) + list(range(through+1,122))
        self.audit.enter_parking("parts")
        operations = []
        if not skip_dog:
            self.audit.enter_parking("zm_robot")
            def inspect():
                self.focus("navigation", "Aliengo inspection", actor=self.r.robots["aliengo"].path)
                return dog_manhattan(self.host)
            operations += [(1, inspect), (2, lambda: self.vqa.evaluate(2, self.vqa_receipt))]
        for aid, operation in enumerate((self.dock_material_cart, lambda: self.vqa.evaluate(4, self.vqa_receipt),
                self.raise_empty_hands, self.east_to_cart_lane, self.south_to_pickup, self.align_pickup,
                lambda: self.vqa.evaluate(9, self.vqa_receipt), self.pick_and_tuck, self.dock_board, self.assembly_entry), 3):
            if aid > min(12, through):
                break
            operations.append((aid, operation))
        if composable and through == 121:
            from r1pro_native import start_composable_full
            start_composable_full(self, dict(operations))
        elif "r1pro_rsi" in self.report:
            from r1pro_native import run_rsi
            run_rsi(self, dict(operations))
        else:
            dispatch_actions(self, "pre", operations, self.action)

    def assert_revision_gates(self):
        through = min(12, self.report["trajectory_revision"]["through_action"])
        if not self.audit.cart["passed"]:
            self.audit.finish(through)
        actions = self.report["actions"]
        expected = [i for i in range(1, through+1) if i not in self.report["bounded_omitted_actions"]]
        if [r["id"] for r in actions] != expected or any(r["status"] != "passed" for r in actions):
            raise RuntimeError("Incomplete bounded action sequence")
        geometry = self.report["complete_transport_geometry_guard07"]
        if geometry["passed"] is not True or geometry["samples"] != self.r.budget.steps // 12:
            raise RuntimeError("Incomplete native transport geometry coverage")
        margins = self.report["pre_assembly_clearance"]
        phases = ("approach", "pickup", "tuck", "loaded_transport", "work_placement") if through == 12 else ("approach",)
        if through == 2 and "r1pro_rsi" in self.report:
            if not self.report["opening_inspection"]["passed"] or not self.report["rsi_corridor_released"]:
                raise RuntimeError("Missing inspected corridor release")
            return
        if margins["passed"] is not True or any(not margins["samples"].get(phase) for phase in phases):
            raise RuntimeError("Missing physical CAD clearance measurements")
        if through == 12 and not all(self.report[key]["passed"] for key in
                ("incoming_assembly_forward08","assembly_entry","assembly_forward_audit")):
            raise RuntimeError("Incomplete forward delivery or native assembly entry")

    def post(self):
        import post_assembly
        post_assembly.execute(self)

    def run_native_assembly(self):
        self.audit.phase = "assembly_control"
        self.report["status"] = "executing_v35_assembly"
        self.save()
        if not self.assembly(review=False) or not self.report.get("carrier_handoff", {}).get("handoff_ready"):
            raise RuntimeError("Missing original native product handoff")

    def execute_post(self, *, cold):
        from post_assembly_audit import PostAudit
        if not cold and getattr(self, "_composable_session", None):
            return self._composable_session.run_post(self)
        if cold and "tail_initialization" in self.report and self.report.get("r1pro_rsi", {}).get("composable"):
            from r1pro_native import run_composable_tail119
            return run_composable_tail119(self)
        if not cold:
            def native_assembly():
                self.run_native_assembly()
                self.action(114,lambda:self.vqa.evaluate(47,self.vqa_receipt))
            if getattr(self, "agent_scheduler", None):
                self.agent_scheduler.run_phase("assembly", {"NativeAssembly": native_assembly})
            else:
                native_assembly()
        self.report["status"] = "executing_post"
        audit = PostAudit(self)
        try:
            self.post()
            self.audit.phase = "post_hold"
            self.r.step(100)
            self.audit.finish(121)
            audit.finish(cold)
            self.r.refresh_report()
        finally:
            audit.close()
