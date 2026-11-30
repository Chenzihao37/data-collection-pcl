"""Load and close an articulated drawer across two Quanta workstations."""

from __future__ import annotations

import math

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from .contact_pick_trial import ContactEvidence
from .franka_fixtures import contact_fixture, xyz
from .quanta_drawer_route import RETREAT_M
from .quanta_stack import (
    FINGERS,
    PAD_OFFSET,
    PART_SIZE,
    PICK_DOCK_X,
    SIDE,
    STAGING_REVERSE_M,
    QuantaStack,
)
from .scene_recording import NativeSceneRecorder

# Pinch high on the part so the fingers clear the drawer front at release.
PART_GRASP_OFFSET = np.array([-.016, 0., -.016])
MINIMUM_OPEN_M = .102
MAXIMUM_CLOSED_M = .009
PULL_TCP_TOLERANCE_M = .005
# CAD finger collision bounds in the horizontal TCP frame, in metres.
FINGER_REACH = .022
FINGER_HALF_DEPTH = .026
FINGER_INNER_Y = .009
FINGER_OUTER_Y = .036


class QuantaDrawer(QuantaStack):
    """Use contact to actuate the drawer and transfer a part in one episode."""

    def bind_target(self, stage, bind_part, path):
        from isaacsim.core.prims import SingleRigidPrim
        from pxr import Usd, UsdGeom, UsdPhysics

        stage.GetPrimAtPath(path).SetInstanceable(False)
        for prim in Usd.PrimRange(stage.GetPrimAtPath(path + "/Fixed")):
            if prim.IsA(UsdGeom.Mesh):
                UsdPhysics.CollisionAPI.Apply(prim).CreateCollisionEnabledAttr().Set(True)
        contact_fixture(stage, path, "drawer")
        self.drawer_anchor = xyz(stage, path + "/Moving")
        self.handle_offset = xyz(stage, path + "/Moving/Contact") - self.drawer_anchor
        body = self.backend.world.scene.add(SingleRigidPrim(path + "/Moving", "quanta_drawer_slide"))
        return body, path + "/Moving/Floor"

    def slide(self):
        return float(self.closed_reference_x - self.bottom.get_world_pose()[0][0])

    def after_tick(self):
        self.evidence.observe(self.phase)
        if self.backend.q.carry is not None:
            raise RuntimeError("Unexpected Quanta object attachment")
        if self.phase == "transfer" and self.evidence is self.part:
            if self.evidence.position()[2] < self.minimum_carry_height:
                raise RuntimeError("Quanta workpiece fell below the loaded clearance")

    def _move(self, goals, label, *, tolerance=.004):
        self.backend.q._move_tcp(goals, np.eye(3), tolerance=tolerance,
                                 max_steps=getattr(self.backend, "drawer_tcp_max_steps", 1800), label=label)

    def _drive(self, distance):
        return self.backend.q.move_straight(distance, tolerance=.012, max_steps=7000)

    def _observe_passage(self, state):
        crossing = self.active_passage
        if crossing is None:
            return
        portal = crossing.get("portal")
        if portal is None:
            door = self.scene["doorway"]
            axis, plane = 1, door["plane_y_m"]
            low, high, height = door["min_x_m"], door["max_x_m"], door["height_m"]
        else:
            axis, plane = portal["axis"], portal["plane_m"]
            low, high, height = portal["min_m"], portal["max_m"], portal["height_m"]
        positions = {"base": np.asarray(state["position_xyz_m"])}
        if crossing["loaded"]:
            positions["part"] = self.part.position()
        for name, current in positions.items():
            previous = crossing["previous"].get(name, current)
            crossing["previous"][name] = current
            before, after = crossing["direction"] * (np.array([previous[axis], current[axis]]) - plane)
            if before < 0 <= after and name not in crossing["measured"]:
                point = previous + (current - previous) * ((plane - previous[axis]) / (current[axis] - previous[axis]))
                if not (low < point[1 - axis] < high and point[2] < height):
                    raise RuntimeError(f"Quanta {name} did not cross inside the portal")
                crossing["measured"][name] = {"position_xyz_m": point.tolist(), "world_step": state["world_step"]}

    def _cross(self, target_dock, *, loaded=False):
        q = self.backend.q
        start = q.measure()["position"].copy()
        sign = math.copysign(1., target_dock[1] - start[1])
        self._drive(-STAGING_REVERSE_M)
        q.turn_to_yaw(sign * math.pi / 2, yaw_tolerance=.019, max_steps=6500)
        door = self.scene["doorway"]
        if door:
            self.active_passage = {"loaded": loaded, "direction": sign, "measured": {}, "previous": {}}
        try:
            self._drive(sign * (target_dock[1] - q.measure()["position"][1]) / 2)
            self._drive(sign * (target_dock[1] - q.measure()["position"][1]))
            if door:
                measured = self.active_passage["measured"]
                required = {"base", "part"} if loaded else {"base"}
                if set(measured) != required:
                    raise RuntimeError("Quanta did not measure the complete doorway crossing")
                origin, destination = ("source_room", "target_room") if loaded else ("target_room", "source_room")
                self.passage_crossings.append({"from_room": door[origin], "to_room": door[destination],
                                               "loaded": loaded, **measured})
        finally:
            self.active_passage = None
        self._approach(target_dock, loaded)
        return abs(float(q.measure()["position"][1] - start[1]))

    def _approach(self, target_dock, loaded):
        q = self.backend.q
        q.turn_to_yaw(0., yaw_tolerance=.019, max_steps=6500)
        if loaded:
            # Finish turning and straighten at the normal transport height.
            # Stop outside the extended drawer, then lift before entering it.
            self._drive(target_dock[0] - .21 - q.measure()["position"][0])
            self.phase = "lift"
            states = q.measure()["tcp"]
            raise_by = self.drawer_clearance + .017 - self.part.position()[2]
            goals = {side: pose[:3, 3] + [0., 0., raise_by] for side, pose in states.items()}
            self._move(goals, "drawer_loaded_clearance")
            if self.part.position()[2] < self.drawer_clearance:
                raise RuntimeError("Quanta did not clear the open drawer before approach")
            self.minimum_carry_height = self.drawer_clearance
            self.phase = "transfer"
        self._drive(target_dock[0] - q.measure()["position"][0])
        end = q.measure()["position"]
        if abs(end[1] - target_dock[1]) > .06:
            raise RuntimeError("Quanta missed the requested drawer workcell lane")

    def _navigate_leg(self, destination):
        robot, q = self.backend, self.backend.q
        distance, turns = 0., []
        for _ in range(8):
            state = q.measure()
            delta = np.asarray(destination) - state["position"][:2]
            remaining = float(np.linalg.norm(delta))
            if remaining <= .027:
                return distance, turns
            bearing = math.atan2(delta[1], delta[0])
            if abs(math.remainder(bearing - state["yaw"], math.tau)) > .020:
                start = robot.steps
                turn = q.turn_to_yaw(bearing, yaw_tolerance=.019, max_steps=11000)
                turns.append({"start_step": start, "end_step": robot.steps,
                              "angle_rad": turn["measured_unwrapped_turn_rad"],
                              "drift_m": turn["maximum_position_drift_m"]})
            segment = self._drive(min(1.33, remaining))
            distance += segment["measured_projected_distance_m"]
        raise RuntimeError(f"Quanta could not reach route waypoint {destination}")

    def _follow_route(self, target_dock, loaded):
        route = self.scene["route"]
        self._drive(-RETREAT_M)
        distance, travelled = 0., []
        for leg in reversed(route) if loaded else route:
            portal = leg["portal"]
            start = self.backend.steps
            if portal:
                origin, destination = portal["from_room"], portal["to_room"]
                direction = portal["direction"]
                if loaded:
                    origin, destination, direction = destination, origin, -direction
                self.active_passage = {"portal": portal, "loaded": loaded, "direction": direction,
                                       "measured": {}, "previous": {}}
            try:
                stop = leg["from_xy_m"] if loaded else leg["to_xy_m"]
                length, turns = self._navigate_leg(stop)
                travelled.append({"to_xy_m": stop, "start_step": start, "end_step": self.backend.steps,
                                  "distance_m": length, "turns": turns, "loaded": loaded})
                distance += length
                if portal:
                    measured = self.active_passage["measured"]
                    if set(measured) != ({"base", "part"} if loaded else {"base"}):
                        raise RuntimeError(f"Quanta did not measure a complete crossing from {origin} to {destination}")
                    self.passage_crossings.append({"from_room": origin, "to_room": destination, "loaded": loaded,
                                                   "portal": portal, **measured})
            finally:
                self.active_passage = None
        self.route_legs.extend(travelled)
        if loaded and not any(abs(t["angle_rad"]) >= math.radians(175.) for t in travelled[0]["turns"]):
            raise RuntimeError("Quanta did not measure the loaded U-turn at the pickup workcell")
        self._approach(target_dock, loaded)
        return distance

    @staticmethod
    def _goals(palm):
        return {SIDE: palm.copy(), "right": palm + [-.05, -.532, 0.]}

    def _open(self):
        robot = self.backend
        q = robot.q
        q._fingers(True)
        self._drive(.36)
        state = q.measure()
        handle = self.bottom.get_world_pose()[0] + self.handle_offset
        palm = handle - PAD_OFFSET
        goals = self._goals(palm)
        dock_x = getattr(self, "shared_dock_x", handle[0] - PICK_DOCK_X)
        remaining = dock_x - state["position"][0]
        lift = state["joint_positions"][q.indices["lift_joint"]]
        q._lift_only(lift + palm[2] - state["tcp"][SIDE][2, 3])
        pregrasp = {side: point - [.067, 0., 0.] for side, point in goals.items()}
        self._move({side: point - [remaining, 0., 0.] for side, point in pregrasp.items()}, "drawer_staging")
        self._drive(remaining)
        self._move(pregrasp, "drawer_pregrasp")
        self._move(goals, "drawer_handle")
        self.phase = "close"
        self.grip(.003)
        start_touch = self.evidence.total_contact_frames
        if start_touch < 12:
            raise RuntimeError("Quanta did not pinch both sides of the drawer handle")
        self.phase = "transfer"
        # A farther shared dock leaves space for a forward-only departure.
        # Seed the pull from successive measured poses to stay on the same IK branch.
        strokes = np.linspace(0., .118, 7)[1:] if hasattr(self, "shared_dock_x") else (.118,)
        for stroke in strokes:
            goals[SIDE] = palm - [stroke, 0., 0.]
            self._move(goals, "drawer_pull", tolerance=PULL_TCP_TOLERANCE_M)
        opening = self.slide()
        open_touch = self.evidence.total_contact_frames - start_touch
        self.phase = "release"
        self.grip(.04)
        robot._step(60)
        if opening < .104 or self.slide() < MINIMUM_OPEN_M or open_touch < 12:
            raise RuntimeError("Quanta did not leave the drawer open by measured handle contact")
        goals[SIDE] -= [.065, 0., -.033]
        self._move(goals, "drawer_departure")
        return palm, opening, open_touch

    def _pick(self, *, dock_x=None):
        self.evidence = self.part
        goals = self._goals(self.evidence.position() - PART_GRASP_OFFSET)
        pregrasp = {side: point - [.067, 0., 0.] for side, point in goals.items()}
        if dock_x is not None:
            # Shape the wrists and raise the lift outside the table before
            # crossing its edge. The same approach is used for the open drawer.
            q = self.backend.q
            q._fingers(True)
            state = q.measure()
            remaining = dock_x - state["position"][0]
            if remaining < .12:
                raise RuntimeError("Quanta reached the part without enough forward staging clearance")
            lift = state["joint_positions"][q.indices["lift_joint"]]
            q._lift_only(lift + goals[SIDE][2] - state["tcp"][SIDE][2, 3])
            self._move({side: point - [remaining, 0., 0.] for side, point in pregrasp.items()}, "part_staging")
            self._drive(remaining)
        self._move(pregrasp, "drawer_part_pregrasp")
        self._move(goals, "drawer_part_pick")
        self.phase = "close"
        self.grip(.004)
        if self.part.total_contact_frames < 12:
            raise RuntimeError("Quanta did not pinch both sides of the drawer workpiece")
        self.phase = "lift"
        self._move({side: point + [0., 0., .085] for side, point in goals.items()}, "drawer_part_lift")
        if self.part.max_lift < .055 or self.part.lift_contact_frames < 12:
            raise RuntimeError("Quanta did not lift the workpiece above the source table")
        return self.part.position() - self.backend.q.measure()["tcp"][SIDE][:3, 3]

    def _extract(self, fixture_bounds, part_size):
        """Pinch from above in the measured open drawer, then clear its front."""
        q = self.backend.q
        self.evidence = self.part
        center = self.part.position()
        shifted = self.bottom.get_world_pose()[0] - self.drawer_anchor
        front_low, front_high = fixture_bounds["Front"] + shifted
        floor_high = fixture_bounds["Floor"][1] + shifted
        left_edge = fixture_bounds["LeftTray"][1][1] + shifted[1]
        right_edge = fixture_bounds["RightTray"][0][1] + shifted[1]
        radius = np.linalg.norm(part_size / 2)
        orientation = Rotation.from_euler("y", 82, degrees=True).as_matrix()
        pinch = center - orientation @ PAD_OFFSET
        pinch[2] += .32 * part_size[2]
        tip_depth = FINGER_REACH * -orientation[2, 0] + FINGER_HALF_DEPTH * abs(orientation[2, 2])
        pinch[2] = max(pinch[2], floor_high[2] + tip_depth + .006)
        half_opening = max(.008, part_size[1] / 2 + .004 - FINGER_INNER_Y)
        gap = min(center[1] - left_edge, right_edge - center[1])
        if half_opening + FINGER_OUTER_Y + .001 > gap:
            raise RuntimeError("Quanta fingers cannot fit alongside the part in the open drawer")
        if not front_high[0] + part_size[0] / 2 < center[0] < floor_high[0] - part_size[0] / 2:
            raise RuntimeError("Quanta workpiece center is outside the accessible drawer slot")

        safe_z = max(front_high[2] + .105, center[2] + .110)
        start = q.measure()["tcp"]
        retreat_x = min(start[SIDE][0, 3], front_low[0] - radius - .025)
        outside = np.array([retreat_x, pinch[1], safe_z])
        hover = np.array([pinch[0], pinch[1], safe_z])
        wrist_name = f"{SIDE}_arm_joint4"
        arm_names = ("lift_joint", *(f"{SIDE}_arm_joint{i}" for i in range(1, 7)))
        lift_and_arm = [list(q.ik_indices).index(q.indices[name]) for name in arm_names]
        wrist_idx = lift_and_arm[4]
        wrist = float(np.clip(1.30, q.model.lower[wrist_idx] + .02, q.model.upper[wrist_idx] - .02))
        trace = {"wrist_joint": wrist_name, "wrist_target_rad": wrist, "finger_half_opening_m": half_opening,
                 "block_start_xyz_m": center.tolist(), "tcp_pinch_xyz_m": pinch.tolist(), "phases": []}
        q.evidence.setdefault("drawer_extractions", []).append(trace)
        stay_open = max(MINIMUM_OPEN_M, self.slide() - .009)

        def move(target):
            trace["phases"].append(self._move_extraction_tcp(target, orientation, lift_and_arm, wrist,
                                                             stay_open))

        self.phase = "approach"
        self.grip(half_opening)
        staging = {side: pose[:3, 3].copy() for side, pose in start.items()}
        for goal in staging.values():
            goal[2] = max(goal[2], safe_z + .025)
        self._move(staging, "drawer_extract_raise")
        move(outside)
        move(hover)
        self.phase = "descend"
        for z in np.linspace(safe_z, pinch[2], 5)[1:]:
            move(np.array([pinch[0], pinch[1], z]))
        self.phase = "close"
        self.grip(.004)
        if self.part.total_contact_frames < 12 or self.slide() < stay_open:
            raise RuntimeError("Quanta did not pinch the drawer workpiece with both fingers")
        self.phase = "lift"
        for z in np.linspace(pinch[2], safe_z, 5)[1:]:
            move(np.array([pinch[0], pinch[1], z]))
        if self.part.max_lift < .055 or self.part.lift_contact_frames < 12:
            raise RuntimeError("Quanta lost the workpiece during the drawer lift")
        if self.part.position()[2] - radius < front_high[2] + .006:
            raise RuntimeError("Quanta workpiece has not cleared the top of the drawer front")
        self.phase = "transfer"
        move((hover + outside) / 2)
        move(outside)
        trace.update(measured_lift_m=self.part.max_lift, bilateral_lift_samples=self.part.lift_contact_frames,
                     clearance_past_front_m=float(front_low[0] - self.part.position()[0] - radius),
                     drawer_opening_m=self.slide())
        if trace["clearance_past_front_m"] < .008:
            raise RuntimeError("Quanta carried workpiece still overlaps the drawer front")
        # Reset both hand heights at the clear staging point. The right hand
        # rose passively with the common lift during left-arm extraction.
        carry = q.measure()["tcp"][SIDE][:3, 3].copy()
        self._move(self._goals(carry), "drawer_extract_carry")
        if self.slide() < stay_open:
            raise RuntimeError("Quanta disturbed the drawer while withdrawing")
        return self.part.position() - q.measure()["tcp"][SIDE][:3, 3], trace

    def _move_extraction_tcp(self, target, orientation, lift_and_arm, wrist, stay_open):
        q = self.backend.q
        wrist_idx = lift_and_arm[4]
        free = lift_and_arm[:4] + lift_and_arm[5:]
        low, high = q.model.lower[free] + .002, q.model.upper[free] - .002

        def solve(state):
            joints = np.asarray(state["joint_positions"][q.ik_indices], dtype=float)
            joints[wrist_idx] = wrist

            def error(values):
                joints[free] = values
                tcp = q.model.tcp(joints, state["base_pose"])[SIDE]
                angle = Rotation.from_matrix(orientation.T @ tcp[:3, :3]).as_rotvec()
                return np.r_[tcp[:3, 3] - target, .12 * angle]

            # The previous pose can converge to a nearly straight elbow;
            # the folded elbow seed covers the branch used for top-down work.
            folded = [target[2] - state["base_pose"][2, 3] - .53, 0., 1.2, -1.35, 0., 0.]
            for seed in (joints[free], folded):
                fit = least_squares(error, np.clip(seed, low, high), bounds=(low, high), max_nfev=72)
                residual = error(fit.x)
                if np.linalg.norm(residual[:3]) <= .003 and np.linalg.norm(residual[3:]) <= .006:
                    return joints
            raise RuntimeError(f"Quanta constrained wrist cannot reach {target.tolist()}")

        state = q.measure()
        target_joints = solve(state)
        start = q.command_q[q.ik_indices].copy()
        move_ticks = max(1, int(np.ceil(np.max(np.abs(target_joints - start) / (q.rate[q.ik_indices] * q.dt)))))
        stable = 0
        for tick in range(move_ticks + 440):
            if tick < move_ticks:
                q.target_q[q.ik_indices] = start + (target_joints - start) * ((tick + 1) / move_ticks)
            self.backend._step()
            if self.slide() < stay_open:
                raise RuntimeError("Quanta wrist path displaced the drawer during extraction")
            state = q.measure()
            measured = state["joint_positions"][q.ik_indices]
            tcp = state["tcp"][SIDE]
            error_m = float(np.linalg.norm(tcp[:3, 3] - target))
            error_rad = float(Rotation.from_matrix(orientation.T @ tcp[:3, :3]).magnitude())
            speed = np.max(np.abs(state["joint_velocities"][q.ik_indices]))
            settled = speed < .06 and np.max(np.abs(target_joints - measured)) < .024
            if tick >= move_ticks and tick % 48 == 47 and settled and error_m > .004:
                target_joints = solve(state)
                q.target_q[q.ik_indices] = target_joints
            ready = (tick >= move_ticks and settled and error_m <= .006 and error_rad <= .07
                     and abs(measured[wrist_idx] - wrist) < .039)
            stable = stable + 1 if ready else 0
            if stable >= 12:
                return {"phase": self.phase, "target_tcp_xyz_m": target.tolist(),
                        "measured_tcp_xyz_m": tcp[:3, 3].tolist(), "error_m": error_m,
                        "wrist_rad": float(measured[wrist_idx]),
                        "tilt_deg": float(np.rad2deg(np.arcsin(np.clip(-tcp[2, 0], -1., 1.))))}
        raise RuntimeError(f"Quanta constrained wrist stalled at {target.tolist()} (TCP error {error_m:.4f} m)")

    def _containment(self):
        local = self.part.position() - self.bottom.get_world_pose()[0]
        inside = (.043 <= local[0] <= .116 and abs(local[1]) <= .038
                  and abs(local[2] - (.025 + PART_SIZE[2] / 2)) <= .007)
        return bool(inside), local

    def _load(self, grip_offset):
        robot = self.backend
        self.phase = "lift"
        goals = {side: pose[:3, 3].copy() for side, pose in robot.q.measure()["tcp"].items()}
        goals[SIDE] = self.bottom.get_world_pose()[0] + [.060, 0., .130] - grip_offset
        self._move(goals, "drawer_over_opening")
        # The wrist's rear collision envelope reaches the handle during a
        # lower descent. Release over the opening and verify the physical fall.
        self.phase = "release"
        self.grip(.04)
        self.phase = "retreat"
        goals[SIDE] -= [.098, 0., -.032]
        self._move(goals, "drawer_part_released")
        self.phase = "settle"
        robot._step(140)
        inside, local = self._containment()
        touches = self.part.released_support_frames
        if not inside or touches < 25 or self.slide() < MINIMUM_OPEN_M:
            raise RuntimeError(f"Quanta workpiece did not settle on the drawer floor: {local.tolist()}")
        return local, touches

    def _close(self, palm, handle):
        self.evidence = handle
        self.phase = None
        goals = self._goals(self.bottom.get_world_pose()[0] + self.handle_offset - PAD_OFFSET)
        pregrasp = {**goals, SIDE: goals[SIDE] - [.065, 0., 0.]}
        self._move(pregrasp, "drawer_close_pregrasp")
        self._move(goals, "drawer_regrasp")
        self.phase = "close"
        self.grip(.003)
        touched = handle.total_contact_frames
        self.phase = "transfer"
        goals[SIDE] = palm - [.002, 0., 0.]
        self._move(goals, "drawer_push")
        closing_touch = handle.total_contact_frames - touched
        self.phase = "release"
        self.grip(.04)
        goals[SIDE] -= [.070, 0., 0.]
        self._move(goals, "drawer_final_retreat")
        return closing_touch

    def execute(self, checkpoint):
        robot, scene = self.backend, self.scene
        self.active_passage = None
        self.passage_crossings = []
        self.route_legs = []
        self.part = self.evidence
        self.closed_reference_x = float(self.bottom.get_world_pose()[0][0])
        self.drawer_clearance = self.drawer_anchor[2] + .088 + PART_SIZE[2] / 2 + .012
        self.minimum_carry_height = scene["part_center"][2] + .045
        base_path = scene["base_path"] + "/Moving"
        handle = ContactEvidence(self.bottom, self.drawer_anchor, [0., 0., 0.], FINGERS, base_path)
        handle.subscribe()
        self.evidence = handle
        recorder = NativeSceneRecorder(robot, "quanta", robot.output, extra_paths=(base_path, scene["part_path"]))
        recording = "scene-cross-table-drawer"
        recorder.begin({"invocation_id": recording})

        def observe(state):
            recorder.sample(state)
            self._observe_passage(state)
            checkpoint(state)

        ticks = {}
        robot.action_start = robot.steps
        robot.checkpoint = observe
        self.started = True
        try:
            observe(robot.measure())
            palm, opening, opening_touch = self._open()
            ticks["drawer_open"] = robot.steps
            first_dock = robot.q.measure()["position"].copy()
            source_dock = scene["part_center"][:2] - [PICK_DOCK_X, .266]
            self.phase = None
            if scene["route"]:
                outbound_travel = self._follow_route(source_dock, loaded=False)
            else:
                self._cross(source_dock)
            ticks["source_dock"] = robot.steps
            grip_offset = self._pick()
            ticks["part_lifted"] = robot.steps
            self.phase = "transfer"
            if scene["route"]:
                loaded_travel = self._follow_route(first_dock[:2], loaded=True)
                minimum_travel = .96 * outbound_travel
            else:
                loaded_travel = self._cross(first_dock[:2], loaded=True)
                minimum_travel = abs(scene["lateral_m"]) - .07
            ticks["loaded_return"] = robot.steps
            if loaded_travel < minimum_travel or self.slide() < MINIMUM_OPEN_M:
                raise RuntimeError(f"Quanta failed to return to an open drawer: {self.slide():.4f} m")
            local_open, support_before = self._load(grip_offset)
            ticks["part_loaded"] = robot.steps
            closing_touch = self._close(palm, handle)
            self.evidence = self.part
            self.phase = "settle"
            prior = self.part.released_support_frames
            robot._step(220)
            stop = robot.stop()
            closure = self.slide()
            inside, local_closed = self._containment()
            support_after = self.part.released_support_frames - prior
            stable = float(np.linalg.norm(self.part.block.get_linear_velocity())) < .025
            if not (stop["stopped"] and inside and stable and closure <= MAXIMUM_CLOSED_M
                    and closing_touch >= 12 and support_after >= 25):
                raise RuntimeError(f"Quanta drawer closure or containment failed: {closure:.4f} m, {local_closed.tolist()}")
            return {
                "passed": True, "contact_grasp_validated": True, "object_attachment_created": False,
                "runtime_object_pose_writes": 0, "opening_m": opening, "closure_m": closure,
                "loaded_travel_m": loaded_travel, "measured_lift_m": self.part.max_lift,
                "opening_contact_frames": opening_touch, "closing_contact_frames": closing_touch,
                "bilateral_contact_while_lifted_frames": self.part.lift_contact_frames,
                "support_after_release_frames": support_before, "support_after_close_frames": support_after,
                "part_local_open_m": local_open.tolist(), "part_local_closed_m": local_closed.tolist(),
                "doorway": scene["doorway"], "doorway_crossings": self.passage_crossings,
                **({"outbound_travel_m": outbound_travel, "route_legs": self.route_legs} if scene["route"] else {}),
                "phase_ticks": ticks, "recording_name": recording,
                "recording_id": robot.output.parent.parent.name,
            }
        finally:
            self.started = False
            robot.checkpoint = None
            recorder.finish(robot.measure())

    def diagnostics(self):
        result = super().diagnostics()
        if hasattr(self, "closed_reference_x"):
            result["drawer_travel_m"] = self.slide()
        return result
