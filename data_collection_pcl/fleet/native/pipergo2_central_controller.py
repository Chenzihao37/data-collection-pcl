"""Contact-only PiperGo2 control for the certified central corridor.

The owner resets the stage once, calls initialize_after_reset, then supplies a
step function that applies control exactly once and advances PhysX one tick.
All poses read from the tensor views use xyzw quaternions.
"""
import math

import numpy as np
from scipy.spatial.transform import Rotation

import pipergo2_central_geometry as geometry
from pipergo2_controller import (HZ, KP, KD, MAX_WALK_SPEED, PiperGo2Controller,
                                 _blend, _down, _wrap, _yaw, prepare_pipergo2_usd)
from pipergo2_scene_geometry import ARM_TUCKED, CORNERS, PIPERGO2_ROOT, _turn_walk

OPEN = .034
JAW_KP = 1800.
JAW_KD = 18.
JAW_LIMIT_N = 40.
PAD_COMPRESSION_M = .0087
UNLOADED_SPEED = .52
LOADED_SPEED = .48
LOADED_STALL_CAP = .50
LOADED_TURN_CAP = 1.16
LEG_FILTER = .50
HIP_SCALE = .85
FLEXION_GAIN = np.array([.12, .12, .34, .34])
# Same downward grip as the certified carry waypoint, folded back over
# the mount (TCP x=.14, z=.50 at nominal stance). Keep the empty pads apart.
CARRY_TUCKED = (0., 1.098, -.549, 0., 1.108, 0.)
PARK_GAP = .004
MAX_RETRIES = 2


def prepare_central_robot_usd(stage, *, root_path=PIPERGO2_ROOT):
    """Use the same articulation, collision shapes and drive limits as v1."""
    return prepare_pipergo2_usd(stage, {"pipergo2_standby_xy_yaw": geometry.STANDBY},
                               root_path=root_path, arm_mass_scale=1.)


def squeeze_target(width):
    """Prismatic half-gap, with a fixed spring compression on each pad."""
    if not 0. < width < 2*OPEN:
        raise ValueError("Beam width outside the gripper aperture")
    return max(0., width/2 - PAD_COMPRESSION_M)


def tool_heading(beam_yaw, neutral, wrist_limits, wrist=0.):
    """Select the down-pointing tool X axis with the shortest legal j6 travel.

    For this chain, positive j6 turns tool X clockwise when pointing down.
    Its neutral direction is opposite the arm's forward bearing.
    """
    rel = math.remainder(beam_yaw - neutral, math.pi)
    candidates = [rel + k*math.pi for k in (-1, 0, 1)]
    legal = [d for d in candidates if wrist_limits[0] <= -d <= wrist_limits[1]]
    if not legal:
        raise ValueError("Neither jaw direction is within wrist limits")
    return neutral + min(legal, key=lambda d: abs(-d - wrist))


def walk_speed(distance, gain, loaded):
    nominal = LOADED_SPEED if loaded else UNLOADED_SPEED
    cap = LOADED_STALL_CAP if loaded else MAX_WALK_SPEED
    return min(cap, max(0., min(nominal, distance*4.) * gain))


def _ramp(previous, goal, rate):
    return previous + max(-rate/HZ, min(rate/HZ, goal-previous))


def basket_placement(pose, velocity, center, manifest):
    """Transform all eight beam corners into the open, axis-aligned interior."""
    rot = Rotation.from_quat(pose[3:]).as_matrix()
    corners = (CORNERS * (np.array(geometry.BEAM_SIZE)/2)) @ rot.T + pose[:3]
    half = np.asarray(manifest["interior_size_m"][:2])/2
    margins = half - np.max(np.abs(corners[:, :2] - center), axis=0)
    bottom = manifest["floor_z_m"] + manifest["floor_m"]
    gap = float(corners[:, 2].min() - bottom)
    top = float(bottom + manifest["interior_size_m"][2] - corners[:, 2].max())
    # Allow sub-millimetre solver penetration at the supporting face only.
    inside = bool(np.all(margins > 1e-9) and top > 1e-9 and gap >= -.001)
    speed = float(np.linalg.norm(velocity[:3]))
    spin = float(np.linalg.norm(velocity[3:]))
    return dict(final_xyz=pose[:3].tolist(), final_quat_xyzw=pose[3:].tolist(),
                final_speed_m_s=speed, final_angular_speed_rad_s=spin,
                drop_error_xy_m=math.dist(pose[:2], center),
                basket_clearance_xy_m=margins.tolist(), floor_gap_m=gap, rim_clearance_m=top,
                inside_destination_basket=inside, settled=bool(abs(gap) < .002 and speed < .02 and spin < .2))


def relative_beam(pose, tip, wrist):
    return wrist.T @ (pose[:3] - tip), wrist.T @ Rotation.from_quat(pose[3:]).as_matrix()


def carry_slip(reference, relative):
    translation = float(np.linalg.norm(relative[0] - reference[0]))
    angle = math.degrees(Rotation.from_matrix(relative[1] @ reference[1].T).magnitude())
    return translation, angle


def grip_lost(pose, relative):
    return bool(np.linalg.norm(relative[0]) > .08 or pose[2] < .08)


class LostGrip(RuntimeError):
    """Interrupt the route at the first measured loss of the object."""


class PiperGo2CentralController(PiperGo2Controller):
    """Share native registration, IK, contact reports, PPO and navigation with v1."""

    def __init__(self, world, stage, cert, *, root_path=PIPERGO2_ROOT, debris_root=geometry.DEBRIS_ROOT):
        self.manifest = cert["incident_manifest"]
        self.beams = self.manifest["parts"]
        if not self.beams or self.manifest["floor_z_m"] != geometry.FLOOR_Z_M:
            raise ValueError("Expected a grounded, nonempty central incident")
        self.destinations = []
        for part in self.beams:
            name = part["basket"]
            if not cert["baskets"][name]["passed"]:
                raise ValueError(f"Uncertified basket {name}")
            self.destinations.append(np.array(self.manifest["basket_centers_xy"][name]))
        super().__init__(world, stage, dict(pipergo2_standby_xy_yaw=geometry.STANDBY,
                                          scattered_parts=self.beams),
                         root_path=root_path, debris_root=debris_root)
        self.cert = cert
        self.impulses = np.zeros((len(self.beams), 2))
        self.stats.update(phase_spans=[], parts=[], artificial_leg_dither_removed=True,
                          walking_reverse_commands=0, max_loaded_walk_m_s=0.,
                          max_loaded_yaw_rad_s=0., max_unloaded_walk_m_s=0.)
        self.crouch = self.forward_speed = self.yaw_rate = 0.
        self.balance = self.trim = 0.
        self.motion_blend = 0.
        self.leg_target = None
        self.jaw = PARK_GAP
        self.loaded = False
        self.monitor = None

    def initialize_after_reset(self):
        super().initialize_after_reset()
        self.feet = [self.links[name+"_foot"] for name in ("FL", "FR", "RL", "RR")]
        kp, kd = np.empty_like(self.target), np.empty_like(self.target)
        kp[self.idx] = [*KP[:12], *([1000.]*6), JAW_KP, JAW_KP]
        kd[self.idx] = [*KD[:12], *([40.]*6), JAW_KD, JAW_KD]
        self.control.set_gains(kps=kp, kds=kd)
        actual = self.control.get_gains()
        limits = self.view._physics_view.get_dof_max_forces()[0, self.idx[-2:]]
        if (not all(np.allclose(a, b) for a, b in zip(actual, (kp, kd))) or
                not np.allclose(limits, JAW_LIMIT_N)):
            raise RuntimeError("Unexpected drive gains or finger force limit")
        self.stats["runtime_gains"].update(kp=actual[0][self.idx].tolist(), kd=actual[1][self.idx].tolist())
        self.stats.update(jaw_max_force_N=limits.tolist(),
                          policy_decimation=4, policy_inferences=0, leg_filter=LEG_FILTER,
                          carry_tucked_rad=list(CARRY_TUCKED),
                          physx_mass_kg=float(np.sum(self.view._physics_view.get_masses(), dtype=float)))

    def _measure(self):
        super()._measure()
        rot = Rotation.from_quat(self.pose[3:]).as_matrix()
        self.roll = math.atan2(rot[2, 1], rot[2, 2])
        self.pitch = math.atan2(-rot[2, 0], math.hypot(rot[2, 1], rot[2, 2]))

    def _posture(self, label):
        for name, angle in (("roll", self.roll), ("pitch", self.pitch)):
            value = math.degrees(angle)
            limits = self.stats.setdefault(f"{label}_{name}_deg_range", [value, value])
            limits[:] = min(limits[0], value), max(limits[1], value)

    def _command(self):
        delta = self.anchor - self.position[:2]
        c, s = math.cos(self.yaw), math.sin(self.yaw)
        pivot = np.array([[c, s], [-s, c]]) @ (2.5*delta - .30*self.velocity[:2])
        distance = np.linalg.norm(delta)
        # The shared navigator clips requested speed at .25 m/s. Retain its
        # heading hysteresis and pivot feedback, then scale the unit alignment
        # to the central robot's own approach/braking envelope.
        vx, vy, wz = self.nav.command(self.position, self.yaw, self.anchor, .25, pivot_velocity=pivot)
        walking = self.nav.mode == "walk"
        if walking:
            vx *= walk_speed(distance, self.walk_gain, self.loaded)/.25
            if not self.nav.turning:
                vx = _ramp(self.forward_speed, vx, 1.7 if self.loaded else 2.)
            if vx < 0. or vy != 0.:
                self.stats["walking_reverse_commands"] += int(vx < 0.)
                raise RuntimeError("Forward-only walk invariant")
            key = "max_loaded_walk_m_s" if self.loaded else "max_unloaded_walk_m_s"
            self.stats[key] = max(self.stats[key], float(vx))
        self.forward_speed = vx if walking else 0.
        cap = LOADED_TURN_CAP if self.loaded else 1.30
        gain = 1. if self.holding else 2.2
        wz = _ramp(self.yaw_rate, max(-cap, min(cap, gain*self.turn_gain*wz)), 5.)
        if self.loaded:
            self.stats["max_loaded_yaw_rad_s"] = max(self.stats["max_loaded_yaw_rad_s"], abs(wz))
        self.yaw_rate = wz
        return vx, vy, wz

    def _leg_offsets(self):
        """Additional flexion in FL, FR, RL, RR order, in radians."""
        if self.crouch and not self.holding:
            raise RuntimeError("Crouch during locomotion")
        # Flex both front legs equally during the reach. Differential tilt
        # feedback stabilizes the chassis under the moving arm.
        self.balance += max(-1/180, min(1/180, float(np.linalg.norm(self.arm) > .2) - self.balance))
        # The extended drop pose already loads the front legs more than the pick.
        flexion = (.003 if self.loaded else .033)*self.crouch
        error = math.radians(8.)*self.crouch - self.pitch
        if self.crouch == 1.:
            self.trim = np.clip(self.trim + (1.3 if self.loaded else .5)/HZ*error, -.095, .05)
        elif not self.crouch:
            self.trim = 0.
        # A forward reach can load the forelegs before the slow integrator
        # engages. Counter excessive nose-down tilt during that transition.
        reach = self.crouch*max(0., self.pitch-math.radians(11.)) if not self.loaded else 0.
        pitch = np.clip(.22*error + self.crouch*self.trim - .5*reach, -.095, .08)
        roll = np.clip(.16*self.roll, -.032, .032)
        offset = self.balance*np.array([pitch+roll, pitch-roll, -pitch+roll, -pitch-roll])
        offset[:2] += flexion
        # Reduce excess standing height when reaching over the rim.
        gain = 2. if self.loaded else .6
        offset += self.crouch*np.clip(gain*(self.position[2] - .275), 0., .09)
        # After a large turn the policy sometimes stops with the legs fully
        # extended. Recover reach before closing, without pushing j2 past its stop.
        if not self.loaded and self.crouch == 1.:
            offset += np.clip(2.*(self.position[2] - .28), 0., .08)
        # Fade out most of the manipulation trim in motion. Limit excessive
        # knee folding from measured foot heights, independently on each leg.
        self.motion_blend = _ramp(self.motion_blend, float(not self.holding), 4.)
        high = np.clip(2.5*(self.poses[self.feet, 2] - .075), 0., .20)
        flex = -high + offset*(1.-.8*self.motion_blend) + self.motion_blend*(.016 if self.loaded else 0.)
        if self.loaded and self.motion_blend:
            # In a tight pivot the unloaded hind leg can push the trunk up
            # and leave a forefoot pinned. Flex with excess height and let
            # the downhill pair yield in proportion to measured inclination.
            weight = self.motion_blend*min(abs(self.yaw_rate), 1.)
            height = np.clip(1.8*(self.position[2] - .265), -.04, .085)
            tilt = np.clip(.32*self.pitch, -.08, .08)
            flex += weight*(height + np.array([tilt, tilt, -tilt, -tilt]))
        return flex

    def _leg_targets(self, action):
        """Adapt the Aliengo swing to the shorter Go2 links, in simulator order."""
        target = np.array(action.joint_positions).reshape(12).copy()
        # Only amplify flexion the policy itself requested. Counter-rotate
        # the thigh by half the knee change to preserve the limb bearing.
        knees = target[8:]
        bend = np.clip(knees + FLEXION_GAIN*np.minimum(knees+1.77, 0.), -2.13, -1.18)
        target[4:8] += .5*(knees-bend)
        target[8:] = bend
        target[:4] = np.clip(target[:4]*HIP_SCALE, -.36, .36)
        target[4:8] = np.clip(target[4:8], .25, 1.27)
        if self.leg_target is None:
            self.leg_target = target
        else:
            self.leg_target += LEG_FILTER*(target-self.leg_target)
        return self.leg_target.copy()

    def apply_control(self):
        self._measure()
        vx, vy, wz = self._command()
        # The reviewed wrapper advances its six-frame history only once in
        # four calls. Call it every physics tick and filter the held output.
        if self.policy._apply_times_left == 0:
            self.stats["policy_inferences"] += 1
        action = self.policy.forward(forward_speed=vx, lateral_speed=vy, rotation_speed=wz)
        legs = self._leg_targets(action)
        offset = self._leg_offsets()
        legs[4:8] += offset
        legs[8:12] -= 2*offset
        self.target[self.idx] = [*legs, *self.arm, self.jaw, -self.jaw]
        self.control.apply_action(self.action(joint_positions=self.target))
        self.stats["control_calls"] += 1
        spans = self.stats["phase_spans"]
        tick = self.stats["control_calls"]
        if not spans or spans[-1]["phase"] != self.phase:
            spans.append(dict(phase=self.phase, start=tick-1))
        spans[-1]["end"] = tick

    def turn_to(self, yaw, step_fn, yaw_tol=.085):
        # Reserve yaw margin for the final 80 settling ticks at standby.
        if self.phase == "return" and abs(_wrap(yaw-self.standby[2])) < 1e-6 and math.dist(
                self.position[:2], self.standby[:2]) < .10:
            yaw_tol = min(yaw_tol, .055)
        super().turn_to(yaw, step_fn, yaw_tol)

    def goto_xy(self, xy, step_fn, xy_tol=.040):
        if self.loaded and self.monitor is not None:
            index = self.monitor[0]
            # Tighter standoff control for vertical lowering at the basket.
            if math.dist(xy, self.destinations[index]) < geometry.DROP[0] + .01:
                xy_tol = .025
        elif any(math.dist(xy, p["initial_xyz"][:2]) < .46 for p in self.beams):
            xy_tol = .025
        # Bound each v1 walk watchdog separately along the 6.96 m return leg.
        count = math.ceil(math.dist(self.position[:2], xy)/3.5)
        for point in np.linspace(self.position[:2], xy, count + 1)[1:]:
            super().goto_xy(point, step_fn, xy_tol)

    def placement(self, index):
        return basket_placement(*self.part_state(index), self.destinations[index], self.manifest)

    def _tick(self, step_fn):
        step_fn()
        self._measure()
        label = self.phase.rsplit("/", 1)[-1]
        self._posture("mission")
        if label in ("pick_align", "grasp", "lift") and self.holding:
            self._posture("pick")
        if label == "grasp":
            self._posture("grasp")
        if label in ("basket_align", "basket_release"):
            self._posture("basket")
        if self.monitor is not None:
            self._sample_carry()

    def _motion(self, ticks, update):
        for i in range(1, ticks+1):
            update(_blend(i/ticks))
            self.advance()

    def _servo(self, xy, z, heading):
        base, rot, tip, _ = self._arm_frames()
        xyz = np.array([*xy, z])
        xyz += .65*np.clip(xyz - tip, -.015, .015)
        # Compensate the measured vertical spring deflection near floor level.
        xyz[2] += .0034*_blend(max(0., min(1., (.06-z)/.054)))
        self.arm = self.ik.solve(self.arm, rot.T @ (xyz-base), rot.T @ _down(heading), iterations=5)

    def _pose_arm(self, q, gap, crouch, ticks):
        start, opening, bend = self.arm.copy(), self.jaw, self.crouch

        def update(u):
            self.arm = start + u*(np.asarray(q) - start)
            self.jaw = opening + u*(gap-opening)
            self.crouch = bend + u*(crouch-bend)
        self._motion(ticks, update)
        self.crouch = crouch

    def _pick(self, index, attempt):
        part = self.beams[index]
        name = part["name"]
        self.phase = name + "/pick_align"
        for _ in range(HZ):
            pose, _ = self.part_state(index)
            distance = math.dist(pose[:2], self.position[:2])
            if .420 <= distance <= .440:
                break
            self.advance()
        pose, _ = self.part_state(index)
        xy = pose[:2].copy()
        yaw = _yaw(Rotation.from_quat(pose[3:]).as_matrix())
        heading = math.atan2(*(xy - self.position[:2])[::-1])
        neutral = heading + math.pi
        angle = tool_heading(yaw, neutral, (self.ik.lo[5], self.ik.hi[5]), self.arm[5])
        attempt.update(initial_xyz=pose[:3].tolist(), initial_quat_xyzw=pose[3:].tolist(),
                       tool_yaw_rad=angle, standoff_m=math.dist(xy, self.position[:2]))
        self._pose_arm(self.arm, OPEN, 0., 64)
        base, rot, _, _ = self._arm_frames()
        ready = np.array([*xy, .265])
        seed = [0., 2.65, -1.8, 0., .75, neutral-angle]
        q = self.ik.solve(seed, rot.T @ (ready-base), rot.T @ _down(angle), iterations=50)
        self._pose_arm(q, OPEN, 1., 320)
        start = self._arm_frames()[2][2]
        self._motion(150, lambda u: self._servo(xy, start + u*(.165-start), angle))
        low = geometry.ARCH[0][1]
        self._motion(270, lambda u: self._servo(xy, .165 + u*(low-.165), angle))
        self._motion(60, lambda u: self._servo(xy, low, angle))

        for _ in range(2*HZ):
            if 7.5 <= math.degrees(self.pitch) <= 8.5:
                break
            self._servo(xy, low, angle)
            self.advance()
        self.phase = name + "/grasp"
        before = self.impulses[index].copy()
        gap = squeeze_target(geometry.BEAM_SIZE[1])

        def squeeze(u):
            self.jaw = OPEN + u*(gap-OPEN)
            self._servo(xy, low, angle)
        self._motion(100, squeeze)
        self._motion(100, lambda u: self._servo(xy, low, angle))
        _, _, tip, wrist = self._arm_frames()
        clamped = self.part_state(index)[0]
        axis = Rotation.from_quat(clamped[3:]).as_matrix()[:, 0]
        attempt.update(grasp_tcp_xyz=tip.tolist(), grasp_beam_xyz=clamped[:3].tolist(),
                       grasp_pitch_deg=math.degrees(self.pitch), grasp_roll_deg=math.degrees(self.roll),
                       jaw_axis_error_deg=math.degrees(math.asin(np.clip(axis @ wrist[:, 1], -1., 1.))),
                       squeeze_target_m=gap)
        self.phase = name + "/lift"
        direction = np.array([math.cos(heading), math.sin(heading)])
        origin = xy - geometry.ARCH[0][0]*direction
        attempt["arch_samples"] = []
        for k, ticks in enumerate((126, 114, 132, 117, 100, 120)):
            a, b = np.asarray(geometry.ARCH[k:k+2])

            def lift(u):
                x, z, _, pitch, fraction = a + u*(b-a)
                self.crouch = pitch/geometry.ARCH[0][3]
                self._servo(origin + x*direction, z, neutral + fraction*(angle-neutral))
            self._motion(ticks, lift)
            beam = self.part_state(index)[0]
            attempt["arch_samples"].append(dict(tcp_xyz=self._arm_frames()[2].tolist(),
                beam_xyz=beam[:3].tolist(), pitch_deg=math.degrees(self.pitch)))
            height = float(beam[2] - pose[2])
            impulses = self.impulses[index] - before
            attempt.update(measured_lift_m=height, bilateral_finger_impulses_Ns=impulses.tolist())
            if height < .040 or min(impulses) <= 0.:
                raise LostGrip("Unverified contact lift")
        self._pose_arm(CARRY_TUCKED, gap, 0., 120)
        self.settle(self.advance, 80)
        beam = self.part_state(index)[0]
        _, _, tip, wrist = self._arm_frames()
        reference = relative_beam(beam, tip, wrist)
        attempt.update(measured_lift_m=float(beam[2]-pose[2]), lift_end_xyz=beam[:3].tolist(),
                       bilateral_finger_impulses_Ns=(self.impulses[index]-before).tolist(),
                       carry_tcp_offset_m=reference[0].tolist())
        if grip_lost(beam, reference) or attempt["measured_lift_m"] < .040:
            raise LostGrip("Lost contact during transfer to carry")
        return reference

    def _sample_carry(self):
        index, reference, attempt = self.monitor
        self._posture("carry")
        beam, _ = self.part_state(index)
        _, _, tip, wrist = self._arm_frames()
        relative = relative_beam(beam, tip, wrist)
        slip, angle = carry_slip(reference, relative)
        attempt["max_carry_tcp_slip_m"] = max(attempt["max_carry_tcp_slip_m"], slip)
        attempt["max_carry_angle_slip_deg"] = max(attempt["max_carry_angle_slip_deg"], angle)
        attempt["min_carry_z_m"] = min(attempt["min_carry_z_m"], float(beam[2]))
        attempt["carry_ticks"] += 1
        # Sum actual chassis travel on forward walk ticks. Keep separate
        # totals for the certified polyline and for all ticks including pivots.
        distance = math.dist(self.last_xy, self.position[:2])
        attempt["loaded_base_path_m"] += distance
        if self.nav.mode == "walk" and not self.nav.turning:
            attempt["carry_distance_m"] += distance
            attempt["walk_ticks"] += 1
        self.last_xy = self.position[:2].copy()
        impulse = self.impulses[index] - self.last_impulse
        self.last_impulse = self.impulses[index].copy()
        if min(impulse) > 0.:
            attempt["bilateral_contact_ticks"] += 1
        if grip_lost(beam, relative):
            raise LostGrip("Lost beam during loaded locomotion")

    def _carry(self, index, reference, attempt, route):
        self.phase = self.beams[index]["name"] + "/carry_walk"
        self.loaded = True
        self.last_xy = self.position[:2].copy()
        self.last_impulse = before = self.impulses[index].copy()
        points = route["waypoints"] if route else []
        attempt.update(carry_distance_m=0., carry_ticks=0, bilateral_contact_ticks=0,
                       planned_distance_m=sum(math.dist(a[:2], b[:2]) for a, b in zip(points, points[1:])),
                       walk_ticks=0, loaded_base_path_m=0.,
                       max_carry_tcp_slip_m=0., max_carry_angle_slip_deg=0.,
                       min_carry_z_m=float(self.part_state(index)[0][2]))
        self.monitor = index, reference, attempt
        try:
            if route is None:
                self.settle(self.advance, 2*HZ)
            else:
                self.follow_route(route, self.advance)
                self.settle(self.advance, 100)
        finally:
            self.monitor = None
            attempt.update(carry_duration_s=attempt["carry_ticks"]/HZ,
                           carry_finger_impulses_Ns=(self.impulses[index]-before).tolist())
        if min(attempt["carry_finger_impulses_Ns"]) <= 0.:
            raise LostGrip("No bilateral contact in compact carry")

    def _place(self, index, attempt):
        name = self.beams[index]["name"]
        self.phase = name + "/basket_align"
        # Clear the head before the downward approach over the basket rim.
        self._pose_arm(geometry.CARRY_SEED, self.jaw, 0., 150)
        goal = self.destinations[index]
        bearing = math.atan2(*(goal-self.position[:2])[::-1])
        angle = tool_heading(math.pi/2, bearing + math.pi, (self.ik.lo[5], self.ik.hi[5]), self.arm[5])
        _, _, tip, wrist = self._arm_frames()
        turn = _wrap(angle - _yaw(wrist))
        high = .225
        low = geometry.DROP[1]

        def extend(u):
            self.crouch = u
            self._servo(tip[:2]+u*(goal-tip[:2]), tip[2]+u*(high-tip[2]), angle-(1.-u)*turn)
            beam = self.part_state(index)[0]
            if grip_lost(beam, relative_beam(beam, *self._arm_frames()[2:])):
                raise LostGrip("Lost beam over basket")
        self._motion(310, extend)
        self._motion(245, lambda u: self._servo(goal, high+u*(low-high), angle))
        before = self.impulses[index].copy()
        self._motion(72, lambda u: self._servo(goal, low, angle))
        for _ in range(HZ):
            if 7. <= math.degrees(self.pitch) <= 9. and abs(self._arm_frames()[2][2]-low) < .004:
                break
            self._servo(goal, low, angle)
            self.advance()
        if min(self.impulses[index]-before) <= 0.:
            raise LostGrip("Lost contact before release")
        attempt.update(release_tcp_xyz=self._arm_frames()[2].tolist(),
                       release_beam_xyz=self.part_state(index)[0][:3].tolist(),
                       release_pitch_deg=math.degrees(self.pitch), release_roll_deg=math.degrees(self.roll))
        self.phase = name + "/basket_release"
        opening = self.jaw

        def release(u):
            self.jaw = opening + u*(OPEN-opening)
            self._servo(goal, low, angle)
        self._motion(100, release)
        self._motion(150, lambda u: self._servo(goal, low, angle))
        attempt["after_release"] = self.placement(index)
        self.phase = name + "/retract"
        self._motion(210, lambda u: self._servo(goal, low+u*(high-low), angle))
        self._pose_arm(ARM_TUCKED, PARK_GAP, 0., 360)
        self.loaded = False
        self.settle(self.advance, 100)

    def _recover(self, index, attempt, retry):
        """Stop, open, fold and acquire a fresh approach from the settled body."""
        self.phase = self.beams[index]["name"] + "/recover"
        self._hold(self.position[:2], self.yaw)
        self.loaded = False
        self._pose_arm(self.arm, OPEN, self.crouch, 100)
        self._pose_arm(ARM_TUCKED, OPEN, 0., 320)
        stable = 0
        for _ in range(4*HZ):
            self.advance()
            pose, velocity = self.part_state(index)
            quiet = np.linalg.norm(velocity[:3]) < .02 and np.linalg.norm(velocity[3:]) < .2
            stable = stable + 1 if quiet else 0
            if stable >= 80:
                break
        else:
            raise RuntimeError("Dropped beam did not settle")
        attempt["settled_pose_xyzw"] = pose.tolist()
        if retry:
            heading = math.atan2(*(pose[:2]-self.position[:2])[::-1])
            stance = geometry._stance(pose[:2], heading, .43)
            start = [*self.position[:2].tolist(), self.yaw]
            self.follow_route(dict(waypoints=_turn_walk(start, [], stance)), self.advance)

    def clear_part(self, index, gate="mission"):
        part = self.beams[index]
        route = self.cert["recovery_routes"]["to_"+part["basket"]]
        row = dict(name=part["name"], beam_id=part["beam_id"], destination_basket=part["basket"],
                   attempts=0, carry_retries=0, grasp_attempts=[], passed=False)
        self.stats["parts"].append(row)
        for number in range(MAX_RETRIES+1):
            attempt = {}
            row["grasp_attempts"].append(attempt)
            row["attempts"] += 1
            try:
                reference = self._pick(index, attempt)
                if number:
                    # A recovered beam can be anywhere along the loaded leg.
                    # Resume from the measured new stance toward the drop stance.
                    start = [*self.position[:2].tolist(), self.yaw]
                    route = dict(waypoints=_turn_walk(start, [], route["waypoints"][-1]))
                self._carry(index, reference, attempt, None if gate == "stationary" else route)
                if gate == "mission":
                    self._place(index, attempt)
            except LostGrip as exc:
                attempt["loss"] = str(exc)
                retry = number < MAX_RETRIES
                self._recover(index, attempt, retry)
                if not retry:
                    return row
                if "carry_ticks" in attempt:
                    row["carry_retries"] += 1
                continue
            row.update({k: attempt[k] for k in ("measured_lift_m", "bilateral_finger_impulses_Ns",
                       "carry_distance_m", "carry_duration_s", "carry_finger_impulses_Ns",
                       "max_carry_tcp_slip_m", "max_carry_angle_slip_deg")})
            row.update(self.placement(index))
            row["passed"] = (gate == "stationary" or row["carry_distance_m"] > 0.)
            if gate == "mission":
                row["passed"] &= all(s["settled"] and s["inside_destination_basket"]
                                     for s in (attempt["after_release"], row))
            return row

    def _transit(self, previous, index):
        """Use the issued route verbatim for successive manifest entries.

        For a sparse discovery list, splice at the corridor after the previous
        basket's lateral escape. A splice is a new path, not an FCL certificate.
        """
        routes = self.cert["recovery_routes"]
        key = "return" if index is None else "to_"+self.beams[index]["name"]
        route = routes[key]
        successor = 0 if previous is None else previous + 1
        cleared = {row["name"] for row in self.stats["parts"] if row["passed"]}
        if successor == index or (index is None and len(cleared) == len(self.beams)
                                  and successor == len(self.beams)):
            return route
        exit_key = "return" if successor == len(self.beams) else "to_"+self.beams[successor]["name"]
        departure = routes[exit_key]["waypoints"]
        translations = [b[:2] for a, b in zip(departure, departure[1:]) if a[:2] != b[:2]]
        via = translations[:-1] if previous is None else translations[:1]
        end = route["waypoints"][-1]
        # Keep the certified south entry/exit. Cross each skipped beam's row
        # on the opposite side of the aisle, turning outside the beam row.
        tail = []
        if index is None:
            home = route["waypoints"]
            tail = [b[:2] for a, b in zip(home, home[1:]) if a[:2] != b[:2] and b[1] < self.standby[1]]
        else:
            # If coming from beyond the beam, join the certified inbound leg
            # before the stance to avoid a large pivot beside the target.
            entry = (via or [departure[0]])[-1][:2]
            approach = np.subtract(end[:2], entry)
            if approach @ [math.cos(end[2]), math.sin(end[2])] < 0.:
                points = route["waypoints"]
                walks = [a[:2] for a, b in zip(points, points[1:]) if a[:2] != b[:2]]
                if walks and math.dist(walks[-1], end[:2]) < 1.:
                    tail = walks[-1:]
        y0, y1 = (via or [departure[0]])[-1][1], (tail or [end])[0][1]
        direction = 1 if y1 > y0 else -1
        crossings = [part["initial_xyz"][:2] for i, part in enumerate(self.beams)
                     if i != index and part["name"] not in cleared
                     and min(y0, y1) < part["initial_xyz"][1] < max(y0, y1)]
        for x, y in sorted(crossings, key=lambda xy: direction*xy[1]):
            side = geometry.g.X + (.25 if x < geometry.g.X else -.25)
            for offset in (-.55, .55):
                turn_y = y + direction*offset
                if min(y0, y1) < turn_y < max(y0, y1):
                    via.append([side, turn_y])
        via.extend(tail)
        return dict(waypoints=_turn_walk(departure[0], via, end), template="tucked", spliced=True)

    def execute(self, step_fn, observed_indices=None, *, gate="mission"):
        """Run the manifest or an ordered subset, with an optional early gate."""
        indices = list(range(len(self.beams))) if observed_indices is None else list(observed_indices)
        if (gate not in ("mission", "stationary", "carry") or not indices
                or any(type(i) is not int or not 0 <= i < len(self.beams) for i in indices)
                or len(set(indices)) != len(indices)):
            raise ValueError("Invalid central gate or observed indices")
        if gate != "mission":
            indices = indices[:1]
        self.advance = lambda: self._tick(step_fn)
        try:
            return self._run(indices, gate)
        finally:
            self.advance = None

    def _run(self, indices, gate):
        self.stats["observed_indices"] = indices
        rows = []
        self.phase = "approach"
        self.settle(self.advance)
        previous = None
        for i in indices:
            self.phase = "approach" if previous is None else self.beams[i]["name"] + "/pick_align"
            self.follow_route(self._transit(previous, i), self.advance)
            result = self.clear_part(i, gate)
            rows.append(result)
            if not result["passed"]:
                raise RuntimeError(f"{result['name']} failed its physical gate")
            previous = i
        if gate == "mission":
            self.phase = "return"
            self.follow_route(self._transit(previous, None), self.advance)
            for i, row in zip(indices, rows, strict=True):
                row.update(self.placement(i))
                row["passed"] &= row["inside_destination_basket"] and row["settled"]
        return rows
