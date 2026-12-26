"""Actions 115–121 on the live single-world controller and its existing wheel drives."""
import json
import math

import numpy as np

from cooperative import CooperativeRuntime
from agent_dispatch import dispatch_actions
from single_robot_setup import measured_carrier, parked_native_controls, read_deck
from tail_routes import (CLEARING, FINISH, SOUTH, TARGETS, TRACK_XY, TRACK_YAW, TRIGGERS,
                         WAIT_MAX, WAIT_MIN, YIELD, SHELF_LINEAR, SHELF_ANGULAR, shelf_speed, route as tail_route)

NORTH = math.pi / 2
Y_CLEAR = TRIGGERS["clearing"]
POST_LABELS = (
    "Stationary cart ready for finished board", "Approach stationary product on WORK [MOCK VQA]",
    "Assembly picks the completed board", "Reload stationary cart and yield west",
    "Northbound cart delivery and receiver readiness", "Finished station picks from stationary cart",
    "Place product on receiving stand with cart parked",
)


def angle(value):
    return math.remainder(value, 2 * math.pi)


def central_demo(flow):
    return getattr(flow, "report", {}).get("r1pro_rsi", {}).get("central_demo", False)


def base_receipt(q, target, *, xy_limit=.025, yaw_limit=.015):
    state = q.measure()
    xy = state["position"][:2]
    error = float(np.linalg.norm(xy - target[:2]))
    yaw_error = abs(angle(state["yaw"] - target[2]))
    v = state["root_velocity"]
    if error > xy_limit or yaw_error > yaw_limit or np.linalg.norm(v[:3]) >= .035 or np.linalg.norm(v[3:]) >= .06:
        raise RuntimeError(f"Stopped base misses pose {target}: {xy}, {state['yaw']}, {v}")
    return dict(xy_yaw=[*xy, state["yaw"]], position_error_m=error, yaw_error_rad=yaw_error,
                root_velocity=v.tolist(), stopped=True)


def axis_leg(q, target, axis, heading):
    """One issued line and one terminal brake, including on legs longer than 1.5 m."""
    from contact_motion09 import move_straight
    state = q.measure()
    goal = state["position"][:2].copy()
    goal[axis] = target
    direction = np.array([math.cos(heading), math.sin(heading)])
    left = np.array([-direction[1], direction[0]])
    if abs(direction[axis]) < .999 or abs(angle(state["yaw"] - heading)) > .018:
        raise RuntimeError("Cart-side leg requires the measured axis heading")
    sign = math.copysign(1., (goal - state["position"][:2]) @ direction)
    row = dict(kind="post straight feedback", target_xy=goal.tolist(), status="running",
               snapshots=[q._navigation_snapshot("start", state=state)])
    q.evidence["navigation_segments"].append(row)

    def follow():
        stable = 0
        for tick in range(14000):
            state = q.measure()
            delta = goal - state["position"][:2]
            remaining, cross = sign * float(delta @ direction), float(delta @ left)
            if abs(cross) > .035 or remaining < -.012:
                raise RuntimeError(f"Departed post-assembly line: {remaining}, {cross}")
            if remaining <= .004:
                q._velocity(0., 0.)
                v = state["root_velocity"]
                stable = stable + 1 if np.linalg.norm(v[:3]) < .035 and np.linalg.norm(v[3:]) < .06 else 0
                if stable >= 30:
                    row.update(status="passed", steps=tick + 1, measured_xy=state["position"][:2].tolist())
                    row["snapshots"].append(q._navigation_snapshot("passed", state=state))
                    return dict(target_xy=row["target_xy"], measured_xy=row["measured_xy"], steps=tick+1)
            else:
                speed = sign * min(.14, max(.08, .7 * remaining))
                yaw_error = angle(heading - state["yaw"]) + sign * math.atan(2 * cross)
                q._velocity(speed, float(np.clip(1.7 * yaw_error, -.25, .25)))
            q.step_fn(steps=1, render=False)
        raise RuntimeError("Post-assembly line timed out")

    return move_straight(q, follow)


def can_return(position, velocity, threshold=Y_CLEAR):
    return abs(position[0] - FINISH[0]) <= .015 and position[1] >= threshold and velocity[1] > 0.


def ready(flow):
    p, quat, v = flow.r.measure("zm_robot")
    yaw = flow.r.robots["zm_robot"].zm.yaw(quat)
    if (flow.audit.anchor is None or "zm_robot" not in flow.report["native_parking"]
            or np.linalg.norm(p[:2]-flow.params["cart_dock_xy"]) > .015
            or abs(angle(yaw-NORTH)) > .015 or np.linalg.norm(v[:3]) >= .01
            or flow.audit.actor.command_mode != "zero" or any(flow.audit.command)
            or flow.audit.cart["reverse_commands"] or not flow.tray.assembled
            or flow.tray.owner != "assembly_support" or flow.fleet.check_holder()):
        raise RuntimeError("Stationary cart or completed WORK product failed readiness")
    return dict(cart_xy_yaw=[*p[:2],yaw], measured_velocity=v.tolist(),
                distance_from_parking_anchor_m=float(np.linalg.norm(p[:2]-flow.audit.anchor)),
                wheel_body_command=list(flow.audit.command), physics_step=flow.r.budget.steps,
                reverse_commands=flow.audit.cart["reverse_commands"], parts=flow.check_parts_on_board())


def approach(flow):
    q = flow.q
    board = measured_carrier(flow.tray)
    start = q.measure()["position"][:2]
    tx,ty,heading = flow.params["table_standoff_xy_yaw"]
    if abs(start[0]-tx) > .025 or not 1.47 <= start[1] <= 1.67:
        raise RuntimeError(f"Measured post-retreat pose outside WORK approach: {start}")
    flow.focus_station("assembly")
    turn = q.turn_to_yaw(heading, yaw_tolerance=.006)
    leg = axis_leg(q,ty,1,heading)
    if np.max(abs(measured_carrier(flow.tray)-board)) > 1e-6 or flow.tray.owner != "assembly_support":
        raise RuntimeError("Worktable board moved before pickup")
    return dict(start_xy=start.tolist(), turn=turn, line=leg, endpoint=base_receipt(q,(tx,ty,heading)),
                stationary_before_contact=True, review=flow.vqa.evaluate(49,flow.vqa_receipt))


def pick_work(flow):
    from direct_table_transfer import pick_from_worktable
    flow.audit.phase = "post_pick"
    q = flow.fleet.select("assembly",117)
    flow.focus("manipulation", "Pick finished worktable board", actor=q.evidence["prim_path"], props=[flow.tray.path])
    if central_demo(flow):
        from motion_revision import retract_for_turn
        if flow.tray.owner != "assembly_support" or q.carry is not None:
            raise RuntimeError("Finished board must still be supported on WORK")
        result = dict(pick=q.pick_tray(flow.tray, lift_m=.12, approach_m=.08))
        if q.carry is None or q.carry["tray"] is not flow.tray:
            raise RuntimeError("Missing measured two-hand pickup at WORK")
        # Turn east at the work standoff, with the load clear of the cabinet.
        result["tuck"] = retract_for_turn(q, .52, .57)
    else:
        result = pick_from_worktable(q,flow.tray)
    if flow.fleet.check_holder() != ["assembly"] or flow.tray.owner != "quanta_x1":
        raise RuntimeError("Assembly failed to take the completed product")
    return dict(pick=result, parts=flow.check_parts_on_board())


def precise_release(flow, q, owner, target):
    from motion_revision import move_held
    from direct_table_transfer import align_held_board_precisely
    from transport_ik import continuous_docking_ik

    q.stop()
    above = target.copy()
    above[2,3] += .085
    up = move_held(q, above, "post_support_approach")
    descent = move_held(q, target, "post_support_descend")
    with continuous_docking_ik(q):
        registration = align_held_board_precisely(q,flow.tray,target)
    gap = read_deck(flow.host)["board_bottom_to_deck_top_m"] if owner == "zmrobo" else None
    if owner == "zmrobo" and (gap is None or gap < 0):
        raise RuntimeError("Missing positive measured cart seating gap")
    handles = q._world_handles(above, q.carry["handles"])
    rotation = target[:3,:3] @ q.carry["rotation_offset"].T
    centering = arm_centering(q) if owner == "finished" else None
    release = flow.scene.release_to(owner)
    q.carry = None
    opening = q._fingers(True)
    clear = q._move_tcp(handles, rotation, label="post_release_hands_clear")
    if flow.fleet.check_holder() or flow.tray.owner != owner:
        raise RuntimeError("Support transfer failed to release both hands")
    return dict(approach=up, descent=descent, registration=registration, transfer=release,
                open=opening, clear_hands=clear, arm_centering=centering, board_to_deck_gap_m=gap, parts=flow.check_parts_on_board())


def reload_and_yield(flow):
    from motion_revision import pickup_target
    from precise_loaded_turn import turn_loaded_precisely
    q = flow.q
    target = flow.scene.cart_target()
    xy, yaw = pickup_target(target, .95)
    flow.audit.phase = "post_carry"
    flow.focus_station("assembly")
    turns = [turn_loaded_precisely(q,0.)]
    east = axis_leg(q,xy[0],0,0.)
    turns.append(turn_loaded_precisely(q,SOUTH))
    south = axis_leg(q,xy[1],1,SOUTH)
    standoff = base_receipt(q,(*xy,yaw))
    flow.audit.phase = "reload"
    flow.focus("manipulation", "Seat finished board on measured deck", actor=q.evidence["prim_path"], props=[flow.tray.path])
    placement = precise_release(flow,q,"zmrobo",flow.scene.cart_target())
    flow.report["post_reload"] = dict(physics_step=flow.r.budget.steps, owner=flow.tray.owner,
        holders=flow.fleet.check_holder(), board_to_deck_gap_m=read_deck(flow.host)["board_bottom_to_deck_top_m"],
        parts=flow.check_parts_on_board(), standoff=standoff)
    flow.audit.phase = "west_yield"
    flow.focus_station("assembly")
    if central_demo(flow):
        from motion_revision import forward_withdrawal, retract_for_turn
        withdrawal = [retract_for_turn(q, .20, .57), *forward_withdrawal(q, YIELD[1], west_to=YIELD[0])]
    else:
        withdrawal = [axis_leg(q,YIELD[1],1,SOUTH), q.turn_to_yaw(0.,yaw_tolerance=.006),
                      axis_leg(q,YIELD[0],0,0.)]
    flow.report["west_yield"] = dict(base_receipt(q,YIELD),physics_step=flow.r.budget.steps)
    return dict(carry_turns=turns,east=east,south=south,place=placement,
                withdrawal=withdrawal,yield_pose=flow.report["west_yield"])


def shelf_steering(cross, heading_error, yaw_rate):
    """Track the line with a bounded heading offset and damp measured base rotation."""
    # Reserve most of the certified yaw band for wheel slip as the casters
    # realign after a turn. The line ahead sets the target, in body-left metres.
    max_offset = .4 * TRACK_YAW
    offset = max_offset * math.tanh(cross / (.6 * max_offset))
    return float(np.clip(16. * (heading_error + offset) - .55 * yaw_rate, -.32, .32))


def shelf_segment(q, start, end):
    """Accelerate the empty base on a single certified straight or in-place turn."""
    turning = start[:2] == end[:2]
    origin, goal = np.array(start[:2]), np.array(end[:2])
    direction = np.array([math.cos(start[2]), math.sin(start[2])])
    left = np.array([-direction[1], direction[0]])
    length = float(np.linalg.norm(goal-origin))
    arc = angle(end[2]-start[2])
    limit, acceleration, tolerance = SHELF_ANGULAR if turning else SHELF_LINEAR
    row = dict(kind="shelf in-place turn" if turning else "shelf straight feedback",
               snapshots=[q._navigation_snapshot("start")],status="running",
               max_route_xy_error_m=0., max_route_yaw_error_rad=0.)
    row.update(dict(target_yaw=end[2]) if turning else dict(target_xy=list(end[:2])))
    q.evidence["navigation_segments"].append(row)
    stable, speed = 0, 0.
    try:
        for tick in range(14000):
            state = q.measure()
            xy, yaw = state["position"][:2], state["yaw"]
            along = float((xy-origin) @ direction)
            nearest = origin+direction*np.clip(along,0.,length)
            turned = angle(yaw-start[2])
            yaw_off = abs(turned-np.clip(turned,min(0.,arc),max(0.,arc)))
            xy_off = float(np.linalg.norm(xy-nearest))
            row["max_route_xy_error_m"] = max(row["max_route_xy_error_m"], xy_off)
            row["max_route_yaw_error_rad"] = max(row["max_route_yaw_error_rad"], yaw_off)
            if xy_off>TRACK_XY or yaw_off>TRACK_YAW:
                raise RuntimeError(f"Empty base left the screened shelf route from {start} to {end}"
                                   f" at {xy.tolist()}, yaw {yaw:.9f}: xy error {xy_off:.9f} m,"
                                   f" yaw error {yaw_off:.9f} rad")
            remaining = angle(end[2]-yaw) if turning else length-along
            if not turning and remaining < -.012:
                raise RuntimeError("Empty base overshot shelf leg")
            if abs(remaining)<=tolerance or (not turning and remaining<0):
                speed = 0.
                q._velocity(0.,0.)
                v = state["root_velocity"]
                stable = stable+1 if np.linalg.norm(v[:3])<.01 and np.linalg.norm(v[3:])<.02 else 0
                if stable>=30:
                    row.update(status="passed",steps=tick+1)
                    row["snapshots"].append(q._navigation_snapshot("passed",state=state))
                    return dict(target=end,steps=tick+1)
            else:
                stable = 0
                speed = shelf_speed(remaining,speed,limit,acceleration,q.dt)
                if turning:
                    q._velocity(0.,speed)
                else:
                    steering = shelf_steering(float((goal-xy) @ left), -turned, state["root_velocity"][5])
                    q._velocity(speed,steering)
            q.step_fn(steps=1,render=False)
        raise RuntimeError("Shelf segment timed out")
    finally:
        q._velocity(0.,0.)


def park_station(flow, role):
    q = flow.fleet.robots[role]
    for _ in range(240):
        v = q.measure()["root_velocity"]
        if np.linalg.norm(v[:3]) < .01 and np.linalg.norm(v[3:]) < .02:
            restore = parked_native_controls(flow.host, role)
            flow.audit.restore_parked_controls.append(restore)
            return restore
        flow.r.step()
    raise RuntimeError("Station did not settle for parking: "+role)


def waiting_pose(q):
    state = q.measure()
    x,y = state["position"][:2]
    if not (WAIT_MIN <= y <= WAIT_MAX and abs(x-FINISH[0])<=.015 and abs(angle(state["yaw"]-SOUTH))<=.020):
        raise RuntimeError("Finished receiver left its screened waiting band")
    return dict(xy_yaw=[float(x),float(y),float(state["yaw"])])


def transit(flow):
    from workflow import ROOT
    q, r = flow.q, flow.r
    interlock = base_receipt(q,YIELD)
    if interlock["xy_yaw"][0] > .25 or flow.tray.owner != "zmrobo" or flow.fleet.check_holder():
        raise RuntimeError("Northbound departure interlock failed")
    end = flow.report["trajectory_revision"]["tail_end"]
    trigger_y = TRIGGERS[end]
    receiver = flow.fleet.robots["finished"]
    route = json.loads((ROOT/"output/geometry/routes05/route_certificate.json").read_bytes())
    corridor = dict(route["corridor_constraint"], x_center_m=FINISH[0], y_interval_m=[flow.params["cart_dock_xy"][1],FINISH[1]])
    departure = flow.report["tail_departure"] = dict(physics_step=r.budget.steps,tail_end=end,
        assembly_wheel_calls=q.evidence["original_wheel_action_calls"],assembly_xy_yaw=interlock["xy_yaw"],
        finished_navigation_start=len(receiver.evidence["navigation_segments"]))
    def stop():
        r.stop("zm_robot")
        receiver._velocity(0.,0.)
        if end != "stay":
            q._velocity(0.,0.)
    clock = CooperativeRuntime(r,journal=flow.out/"cooperative_events.jsonl",emergency_stop=stop)
    previous = {role:robot.step_fn for role,robot in flow.fleet.robots.items()}
    clock.bind_quanta(flow.fleet)

    def drive():
        flow.audit.wake_north(FINISH)
        result = r.goto_xy("zm_robot",list(FINISH),action_id=119,max_steps=36000,
                           corridor_constraint=corridor,cross_track_tolerance_m=.015)
        if prep.state != "passed" or prep.end_step >= result["end_step"]:
            raise RuntimeError("North cart arrived before receiver readiness")
        flow.audit.latch_dock()
        for _ in range(240):
            v = r.measure("zm_robot")[2]
            if np.linalg.norm(v[:3]) < .01 and np.linalg.norm(v[3:]) < .02:
                break
            r.step()
        flow.audit.enter_parking("zm_robot")
        return result

    def prepare():
        result = flow.prepare_cart_receiver("finished")
        result["wait"] = waiting_pose(receiver)
        flow.wake_finished = park_station(flow,"finished")
        return result

    def cleared():
        p,_,v = r.measure("zm_robot")
        return can_return(p,v,trigger_y)

    def walk():
        p,_,v = r.measure("zm_robot")
        flow.report["return_trigger"] = dict(physics_step=r.budget.steps,cart_xy=p[:2].tolist(),
                                              threshold_y=trigger_y,north_speed_m_s=float(v[1]))
        if end == "shelf":
            points = tail_route(end)
            movement = dict(segments=[shelf_segment(q,a,b) for a,b in zip(points,points[1:])])
        else:
            movement = dict(east=axis_leg(q,CLEARING[0],0,0.),
                            turn=q.turn_to_yaw(SOUTH,yaw_tolerance=.006),
                            south=axis_leg(q,CLEARING[1],1,SOUTH))
        movement["arrival"] = base_receipt(q,TARGETS[end])
        if end == "shelf":
            park_station(flow,"assembly")
        return dict(movement,stopped_step=r.budget.steps)

    try:
        scheduler = getattr(flow, "agent_scheduler", None)
        bindings = dict(CartNorth=("cart_north", drive, ("zm_robot",), None),
                        FinishedPrepare=("finished_prepare", prepare, ("finished",), None))
        if end != "stay":
            bindings["AssemblyReturn"] = ("assembly_shelf" if end=="shelf" else "assembly_return", walk, ("assembly",), cleared)
        if scheduler:
            jobs = scheduler.declare_transit(clock, bindings)
        else:
            jobs = {skill: clock.spawn(name, fn, logical_action_id=119, resources=resources, ready=ready)
                    for skill, (name, fn, resources, ready) in bindings.items()}
        cart, prep = jobs["CartNorth"], jobs["FinishedPrepare"]
        assembly = jobs.get("AssemblyReturn")
        clock.pump()  # Both controllers issue their first command at the action boundary.
        flow.focus("navigation","Northbound finished board delivery",actor=r.robots["zm_robot"].path,props=[flow.tray.path])
        flow.host.activity["actor_roots"].append(receiver.evidence["prim_path"])
        if assembly:
            flow.host.activity["actor_roots"].append(q.evidence["prim_path"])
        else:
            park_station(flow,"assembly")
        arrived = clock.wait(cart,maximum_steps=36000,reason="Stationary north berth")
        staging = clock.wait(prep,maximum_steps=1,reason="Raised receiver before docking")
        returned = clock.wait(assembly,maximum_steps=30000,reason="Assembly standby arrival") if assembly else None
        clock.assert_drained()
        if scheduler:
            scheduler.finish_transit(jobs)
        nav = receiver.evidence["navigation_segments"][departure["finished_navigation_start"]:]
        translations = sum("distance_m" in row or "target_xy" in row for row in nav)
        if translations:
            raise RuntimeError("Finished receiver issued a translation during Action 119")
        return dict(tail_end=end,staging=staging,finished_prepare=dict(start_step=prep.start_step,
            end_step=prep.end_step,base_translations=translations),wait_pose=waiting_pose(receiver),
            departure_interlock=interlock,cart=arrived,assembly=returned)
    except BaseException as exc:
        if clock.failed is None:
            clock.abort(exc)
        raise
    finally:
        r.step = clock.original_step
        for role,step in previous.items():
            flow.fleet.robots[role].step_fn = step


def receive(flow):
    from receiver_alignment import align_waiting_receiver
    from motion_revision import pickup_target, grip_cart_load
    flow.audit.phase = "north_pick"
    flow.receiver_trace.capture(flow.r.budget.steps)
    q = flow.fleet.select("finished",120)
    target,yaw = pickup_target(measured_carrier(flow.tray),.90)
    flow.focus_station("finished")
    wait = waiting_pose(q)
    flow.wake_finished(wake=True)
    flow.audit.restore_parked_controls.remove(flow.wake_finished)
    approach = approach_pickup(q,target)
    align = align_waiting_receiver(q,target,yaw)
    endpoint = base_receipt(q,(*target,yaw),xy_limit=.012,yaw_limit=.01)
    flow.focus("manipulation","Pick from stationary north cart",actor=q.evidence["prim_path"],props=[flow.tray.path])
    grip = grip_cart_load(q,flow.tray)
    if flow.fleet.check_holder() != ["finished"]:
        raise RuntimeError("North receiver failed to acquire the board")
    return dict(wait=wait,raised_approach=approach,alignment=align,endpoint=endpoint,pick=grip,parts=flow.check_parts_on_board())


def approach_pickup(q, target):
    """Drive the raised, empty receiver along the chord to the measured board axis."""
    state = q.measure()
    delta = np.asarray(target)-state["position"][:2]
    heading = math.atan2(delta[1],delta[0])
    if (delta[1]>=0 or max(abs(state["position"][0]-FINISH[0]),abs(target[0]-FINISH[0]))>.015
            or abs(angle(heading-SOUTH))>.032):
        raise RuntimeError("Measured pickup chord exceeds the screened raised-receiver path")
    turn = q.turn_to_yaw(heading,yaw_tolerance=.0025)
    state = q.measure()
    direction = np.array([math.cos(state["yaw"]),math.sin(state["yaw"])])
    distance = float((target-state["position"][:2])@direction)
    line = q.move_straight(distance,tolerance=.004,stop_margin_m=.002)
    return dict(target_xy=np.asarray(target).tolist(),heading_rad=heading,turn=turn,line=line)


def arm_centering(q):
    state = q.measure()
    inverse = np.linalg.inv(state["base_pose"])
    left,right = [(inverse @ state["tcp"][side])[:3,3] for side in ("left","right")]
    error = np.abs(left-right*np.array([1.,-1.,1.]))
    return dict(base_xy_yaw=[*state["position"][:2],state["yaw"]],left_tcp_base_m=left.tolist(),
                right_tcp_base_m=right.tolist(),mirror_residual_m=error.tolist(),
                passed=bool(max(error)<.025 and left[1]>0>right[1]))


def unload(flow):
    from precise_loaded_turn import turn_loaded_precisely
    q = flow.fleet.robots["finished"]
    flow.audit.phase = "north_place"
    lift = q._lift_only(.46)
    stand = flow.scene.finished_target.copy()
    stand[2,3] += .0008
    if central_demo(flow):
        from motion_revision import retract_for_turn
        # The extended board would sweep through the east rack on the northward pivot.
        step = dict(tuck=retract_for_turn(q, .15, .46),
                    turns=[turn_loaded_precisely(q, 0.), turn_loaded_precisely(q, NORTH)],
                    line=axis_leg(q, float(stand[1,3]), 1, NORTH))
    else:
        step = axis_leg(q,float(stand[1,3]),1,SOUTH)
    turn = turn_loaded_precisely(q,0.)
    endpoint = base_receipt(q,(FINISH[0],stand[1,3],0.),xy_limit=.015)
    place = precise_release(flow,q,"finished",stand)
    return dict(lift=lift,base_to_stand=step,east_turn=turn,endpoint=endpoint,place=place,
                parts=flow.check_parts_on_board())


def execute(flow):
    from workflow import Workflow
    flow.audit.post_active = True
    flow.audit.phase = "post_work"
    if "tail_initialization" in flow.report:
        seed = flow.report["tail_initialization"]
        flow.report["west_yield"] = dict(base_receipt(flow.q,YIELD),physics_step=flow.r.budget.steps)
        flow.report["post_reload"] = dict(owner=flow.tray.owner,holders=flow.fleet.check_holder(),
            physics_step=flow.r.budget.steps,board_to_deck_gap_m=read_deck(flow.host)["board_bottom_to_deck_top_m"],
            source_reload_step=seed["source_reload"]["physics_step"],parts=flow.check_parts_on_board())
        operations = [(aid, lambda op=op: op(flow)) for aid, op in ((119,transit),(120,receive),(121,unload))]
        dispatch_actions(flow, "post", operations, lambda aid, op: Workflow.action(flow, aid, op))
        return
    if flow.report.get("post_initialization"):
        flow.audit.enter_parking("parts")
        flow.audit.latch_dock()
        flow.audit.enter_parking("zm_robot")
        flow.audit.phase = "post_work"
    operations = [(aid, lambda op=op: op(flow)) for aid, op in
                  enumerate((ready,approach,pick_work,reload_and_yield,transit,receive,unload),115)]
    dispatch_actions(flow, "post", operations, lambda aid, op: Workflow.action(flow, aid, op))
