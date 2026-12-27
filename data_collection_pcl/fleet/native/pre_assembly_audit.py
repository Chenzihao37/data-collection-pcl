"""Measure the actual actuator input and post-step motion on one shared clock."""

import csv
from contextlib import contextmanager
import math
from types import SimpleNamespace

import numpy as np

from single_robot_setup import parked_native_controls, read_deck


def north_component(command, yaw):
    return math.sin(yaw)*command[0] + math.cos(yaw)*command[1]


def govern_forward(command, yaw):
    """Project final tracker feedback onto forward travel, preserving lateral and yaw control."""
    vx, vy, wz = map(float, command)
    if not np.isfinite([vx, vy, wz, yaw]).all() or math.sin(yaw) < .999:
        raise RuntimeError("Cart is outside its north-facing approach")
    return max(vx, 0., -math.cos(yaw)*vy/math.sin(yaw)), vy, wz


class NorthboundApproach:
    """Damp cross-track slip and ease the loaded cart onto its dock."""

    def __init__(self, dock):
        self.dock = np.asarray(dock, float)
        self.lateral = 0.
        self.last_x = None
        self.side_speed = 0.
        self.last_output = (0., 0., 0.)
        self.brake_elapsed = None

    def _center(self, vy, x, dt):
        if self.last_x is not None:
            self.side_speed += -math.expm1(-dt/.045)*((x-self.last_x)/dt-self.side_speed)
        self.last_x = x
        # Body +Y points west, so positive world-X slip needs positive body-Y effort.
        lateral = vy + 3.*(x-self.dock[0]) + .85*self.side_speed
        self.lateral += -math.expm1(-dt/.028)*(lateral-self.lateral)
        return self.lateral

    def command(self, requested, position, heading, north_speed, dt):
        vx, vy, wz = govern_forward(requested, heading)
        if not np.isfinite(north_speed) or not 0. < dt <= .02:
            raise RuntimeError("Invalid cart velocity feedback or physical timestep")
        remaining = float(self.dock[1]-position[1])
        brake_distance = .006
        if self.brake_elapsed is not None or remaining <= brake_distance:
            self.brake_elapsed = (self.brake_elapsed or 0.) + dt
            fraction = max(0., 1.-self.brake_elapsed/.270)
            scale = fraction*fraction*(3.-2.*fraction)
            return tuple(v*scale for v in self.last_output)

        # Ease out of cruise while keeping the rollers moving until the brake plane.
        speed_fraction = min(1., (remaining - brake_distance) / (.240 - brake_distance))
        speed_blend = speed_fraction * (2. - speed_fraction)
        nominal = min(vx, .052 + (.135 - .052) * speed_blend)
        forward = min(.16, nominal + .55 * speed_blend * max(0., nominal - north_speed))

        # Fade the tracker's accumulated correction while retaining feedback from
        # the current offset and lateral slip. A centered cart can unload its rollers.
        steer_fraction = min(1., (remaining - brake_distance) / (.065 - brake_distance))
        steer_blend = steer_fraction * steer_fraction * (3. - 2. * steer_fraction)
        lateral = self._center(steer_blend * vy, float(position[0]), dt)
        lateral_limit = min((.10 + .50 * steer_blend) * forward, max(.018, north_speed + .5 * forward))
        self.last_output = govern_forward((forward, float(np.clip(lateral, -lateral_limit, lateral_limit)), wz), heading)
        return self.last_output


class NorthboundDelivery(NorthboundApproach):
    """Use measured lateral slip and wheel-speed headroom on the long northbound line."""

    def command(self, requested, position, heading, north_speed, dt):
        vx, vy, yaw_rate = govern_forward(requested, heading)
        if not np.isfinite(north_speed) or not 0. < dt <= .02:
            raise RuntimeError("Invalid northbound cart speed or timestep")
        x = float(position[0])
        remaining = float(self.dock[1] - position[1])
        # A roller can produce a brief speed peak just before losing traction.
        # Limit the brake plane to 8.5 mm so that spike cannot stop the cart short.
        brake_distance = float(np.clip(.004 + .105 * max(0., north_speed), .007, .0085))
        if self.brake_elapsed is not None or remaining <= brake_distance:
            self.brake_elapsed = (self.brake_elapsed or 0.) + dt
            fraction = max(0., 1. - self.brake_elapsed/.240)
            return tuple(component*fraction*fraction*(3. - 2.*fraction) for component in self.last_output)

        nominal = min(.16,vx)
        if remaining < .32:
            nominal = max(.085,min(nominal,.85*(remaining-.004)))
            if remaining < .12:
                nominal = max(.045,min(nominal,.040+.72*remaining))
            if remaining < .07:
                nominal = max(.085,nominal)
        forward = min(.16,nominal+.55*max(0.,nominal-north_speed))
        lateral = self._center(vy, x, dt)
        ratio = .74 if remaining < .065 else .49
        # Ordinary roller motion stays within the nominal steering range.
        # Give an outward slide extra authority before its offset peaks, while
        # retaining more forward wheel effort when measured traction is low.
        predicted_x_error = x - self.dock[0] + .065*self.side_speed
        if lateral*predicted_x_error > 0. and remaining > .065:
            correction = float(np.clip((abs(predicted_x_error)-.0095)/.002, 0., 1.))
            traction = float(np.clip((north_speed-.035)/.080, 0., 1.))
            cruise = min(1., (remaining-.065)/.10)
            reverse_relief = float(np.clip((-.005-north_speed)/.010, 0., 1.))
            ratio += (.32+.08*traction)*correction*cruise*(1.-reverse_relief)
            lateral += 4.*predicted_x_error*correction*cruise*(1.-reverse_relief)
        if remaining > .065 and north_speed < -.005:
            # Shed excess lateral ratio during active backward roller slip when
            # centerline margin allows so the slow diagonal wheels regain grip.
            deep_reverse = float(np.clip((-.010-north_speed)/.015, 0., 1.))
            lateral_margin = float(np.clip((.013-abs(x-self.dock[0]))/.003, 0., 1.))
            ratio = max(.34, ratio - .15*deep_reverse*lateral_margin)
        limit = ratio*forward
        self.last_output = govern_forward(
            (forward, float(np.clip(lateral,-limit,limit)), yaw_rate), heading)
        return self.last_output


class PreAssemblyAudit:
    def __init__(self, flow):
        self.flow = flow
        self.r = flow.r
        self.actor = self.r.robots["zm_robot"]
        self.params = flow.params
        self.phase = "opening"
        self.command = None
        self.issued_step = None
        self.raw_command = (0., 0., 0.)
        self.anchor = self.unload_anchor = None
        self.back_ticks = 0
        self.high_y = self.r.measure("zm_robot")[0][1]
        self.global_high_y = float(self.high_y)
        self.dock = self.params["cart_dock_xy"]
        self.approach = NorthboundApproach(self.params["cart_dock_xy"])
        self.parts = flow.fleet.robots["parts"]
        self.parts_initial = self.parts.measure()
        self.cart = flow.report["cart_motion_audit"] = dict(
            passed=False, sampled_ticks=0, approach_ticks=0, reverse_commands=0,
            tracker_forward_clipped_ticks=0, max_lateral_error_m=0., max_yaw_error_rad=0.,
            min_measured_forward_m_s=0., longest_measured_reverse_ticks=0, max_backslide_m=0.,
            dock_hold_ticks=0, max_dock_drift_m=0., max_unloaded_drift_m=0., max_dock_speed_m_s=0.,
            lateral_limit_m=.015, dock_drift_limit_m=.008, dock_target_limit_m=.020,
            approach_controller=("Measured lateral velocity damps cross-track slip. From 240 mm out, the nominal "
                                 "forward limit tapers from 135 to 52 mm/s and slip compensation fades. In the "
                                 "last 65 mm, tracker steering fades while measured centering stays active and "
                                 "lateral effort is capped down to 10% of forward drive. At 6 mm remaining, "
                                 "all wheel targets follow a 270 ms cubic ramp to zero."),
            sustained_reverse_speed_m_s=.005, sustained_reverse_ticks=12, backslide_limit_m=.002,
            min_board_deck_gap_m=None, min_pickup_deck_gap_m=None, pickup_gap_samples=0,
            file="pre_assembly_ticks.csv")
        self.park = flow.report["parked_parts_audit"] = dict(
            sampled_ticks=0, passed=False, max_planar_drift_m=0., max_yaw_drift_rad=0.,
            max_planar_speed_m_s=0., max_settled_speed_m_s=0., max_settled_yaw_rate_rad_s=0.,
            max_tilt_rad=0., assigned_actions=0, native_actions=0)
        self.carried = flow.report["assembly_forward_audit"] = dict(
            nonnegative_command_calls=0, reverse_commands=0, held_ticks=0, passed=False)
        self.stream = (flow.out / self.cart["file"]).open("x", newline="")
        self.rows = csv.writer(self.stream)
        self.rows.writerow(("step","phase","cart_x_m","cart_y_m","cart_yaw_rad",
                            "requested_body_vx","requested_body_vy","requested_wz","issued_body_vx",
                            "issued_body_vy","issued_wz","measured_vx_world","measured_vy_world",
                            "measured_forward_m_s","cross_track_x_m","parked_parts_drift_m",
                            "parked_parts_planar_speed_m_s","held_assembly_vx_command","board_deck_gap_m"))
        self.held_linear = 0.
        self.cart_lock = None
        self.restore_parked_controls = []
        self.bind_commands()
        self.r.register_after_step("pre_assembly_tick_audit", self.sample)

    def bind_commands(self):
        actor = self.actor
        original = actor.zm
        self.original_module = original
        self.original_corridor = actor._corridor_command

        def tracker(start, goal, yaw):
            if self.phase in ("approach", "north_transit") and np.array_equal(goal, self.dock):
                start = np.array(start, copy=True)
                start[0] = self.params["cart_start_xy"][0]
                yaw = self.params["cart_initial_yaw"]
            return original.LineTracker(start, goal, yaw)

        def governed(command, position, yaw):
            if self.phase == "central_patrol":
                self.raw_command = self.patrol_command
                return self.patrol_command
            self.raw_command = tuple(command)
            if self.phase not in ("approach", "north_transit"):
                raise RuntimeError("Cart tracker activated outside northbound transit")
            self.original_corridor(command, position, yaw)
            actor.corridor_speed_adapter.report["use"] = "Baseline speed suggestion. Applied wheel inputs are in pre_assembly_ticks.csv."
            north_speed = float(self.r.measure("zm_robot")[2][1])
            issued = self.approach.command(command, position, yaw, north_speed, self.flow.report["physics_dt"])
            self.cart["tracker_forward_clipped_ticks"] += int(command[0] < 0.)
            return issued

        def wheels(vx, vy, wz):
            # Zero mode goes straight to wheel_speeds without a tracker call.
            self.command = (vx, vy, wz)
            self.issued_step = self.r.budget.steps + 1
            if not np.isfinite(self.command).all() or vx < 0.:
                self.cart["reverse_commands"] += int(vx < 0.)
                raise RuntimeError("Invalid or reverse cart wheel input")
            if actor.command_mode == "zero":
                self.raw_command = (0., 0., 0.)
            if self.phase not in ("approach", "north_transit", "central_patrol") and any(self.command):
                raise RuntimeError("Parked cart received a wheel command")
            return original.wheel_speeds(vx, vy, wz)

        actor.zm = SimpleNamespace(**vars(original))
        actor.zm.LineTracker, actor.zm.wheel_speeds = tracker, wheels
        actor._corridor_command = governed
        robot = self.flow.fleet.robots["assembly"]
        self.original_velocity = robot._velocity

        def assembly_velocity(linear, angular):
            if not getattr(self, "post_active", False) and (self.flow.tray.owner == "quanta_x1" or robot.carry is not None):
                if not np.isfinite([linear, angular]).all() or linear < 0.:
                    self.carried["reverse_commands"] += int(linear < 0.)
                    raise RuntimeError("Held assembly base requested reverse motion")
                self.carried["nonnegative_command_calls"] += 1
            self.held_linear = float(linear)
            return self.original_velocity(linear, angular)
        robot._velocity = assembly_velocity

    def latch_dock(self):
        p, _, _ = self.r.measure("zm_robot")
        if self.actor.command_mode != "zero" or np.linalg.norm(p[:2]-self.dock) > .020:
            raise RuntimeError("Cart must reach its measured dock and stop its wheels")
        self.anchor = p[:2].copy()
        self.phase = "docked"
        self.cart.update(dock_anchor_xy=self.anchor.tolist(), dock_step=self.r.budget.steps)
        self.stream.flush()

    def enter_parking(self, role, **measurements):
        restore = parked_native_controls(self.flow.host, role, **measurements)
        self.restore_parked_controls.append(restore)
        if role == "zm_robot":
            self.cart_lock = restore

    @contextmanager
    def stop_at_patrol_waypoint(self, target, parking_key):
        """Remove drive effort at measured arrival and park a settled loaded cart.

        Keep the original LineTracker goal through its arrival/hold verification.
        Its normal stop() call changes the goal only after that verification.
        """
        target = np.asarray(target, dtype=float)
        previous = None
        zero_ticks = 0

        def settle():
            nonlocal previous, zero_ticks
            if self.cart_lock is not None:
                return
            position, _, velocity = self.r.measure("zm_robot")
            xy = position[:2]
            travel = math.inf if previous is None else float(np.linalg.norm(xy-previous))
            previous = xy.copy()
            if (np.linalg.norm(xy-target) > .006 or self.approach.brake_elapsed is None
                    or np.linalg.norm(velocity[:3]) >= .01 or np.linalg.norm(velocity[3:]) >= .02
                    or travel > .00005 or max(map(abs,self.command)) > .012):
                zero_ticks = 0
                return
            if self.actor.command_mode != "zero":
                self.actor.command_mode = "zero"
                return
            if any(self.command):
                return
            zero_ticks += 1
            if zero_ticks >= 2:
                self.enter_parking("zm_robot", arrival=dict(key=parking_key, target_xy=target.tolist(),
                    zero_drive_ticks=zero_ticks, measured_tick_displacement_m=travel))

        hook = "measured_patrol_waypoint_stop"
        self.r.register_after_step(hook,settle)
        try:
            yield
        finally:
            self.r._after.pop(hook)

    def wake_cart(self):
        if self.cart_lock not in self.restore_parked_controls:
            raise RuntimeError("Missing stationary cart parking lock")
        self.cart_lock(wake=True)
        self.restore_parked_controls.remove(self.cart_lock)
        self.cart_lock = None

    def wake_north(self, destination):
        if self.anchor is None:
            raise RuntimeError("Missing stationary cart dock anchor")
        self.wake_cart()
        self.dock = list(destination)
        self.approach = NorthboundDelivery(self.dock)
        self.cart["north_delivery_controller"] = dict(cruise_target_m_s=.16, drive_limit_m_s=.16,
            terminal_zone_m=.32, wheel_brake_seconds=.240, centerline_x_m=self.dock[0])
        self.high_y = float(self.r.measure("zm_robot")[0][1])
        self.back_ticks = 0
        self.anchor = self.unload_anchor = None
        self.phase = "north_transit"

    def sample(self):
        step = self.r.budget.steps
        if self.issued_step != step or step != self.cart["sampled_ticks"] + 1:
            raise RuntimeError("Missing wheel command or nonconsecutive audit clock")
        p, quat, v = self.r.measure("zm_robot")
        yaw = self.actor.zm.yaw(quat)
        forward = math.cos(yaw)*v[0] + math.sin(yaw)*v[1]
        cross = float(p[0] - self.params["cart_dock_xy"][0])
        error_yaw = abs(math.remainder(yaw-self.params["cart_dock_yaw"], 2*math.pi))
        s = self.parts.measure()
        drift = float(np.linalg.norm(s["position"][:2]-self.parts_initial["position"][:2]))
        speed = float(np.linalg.norm(s["root_velocity"][:2]))
        spin = abs(float(s["root_velocity"][5]))
        if not np.isfinite(np.r_[p, quat, v, s["base_pose"].ravel(), s["root_velocity"]]).all():
            raise RuntimeError("Nonfinite mobile base state")
        self.cart["sampled_ticks"] += 1
        self.park["sampled_ticks"] += 1
        self.park["max_planar_drift_m"] = max(self.park["max_planar_drift_m"], drift)
        self.park["max_planar_speed_m_s"] = max(self.park["max_planar_speed_m_s"], speed)
        yaw_drift = abs(math.remainder(s["yaw"]-self.parts_initial["yaw"], 2*math.pi))
        self.park["max_yaw_drift_rad"] = max(self.park["max_yaw_drift_rad"], yaw_drift)
        self.park["max_tilt_rad"] = max(self.park["max_tilt_rad"], math.acos(float(np.clip(s["base_pose"][2, 2], -1., 1.))))
        owner = self.flow.tray.owner
        gap = None
        if owner in ("zmrobo", "quanta_x1") or self.phase == "pickup":
            gap = read_deck(self.flow.host)["board_bottom_to_deck_top_m"]
            if gap is None and (owner == "zmrobo" or self.phase == "pickup"):
                raise RuntimeError("Board left the deck footprint during cart seating or vertical pickup")
        if gap is not None:
            last = self.cart["min_board_deck_gap_m"]
            self.cart["min_board_deck_gap_m"] = gap if last is None else min(gap, last)
            if self.phase in ("pickup", "tuck"):
                self.cart["pickup_gap_samples"] += 1
                last = self.cart["min_pickup_deck_gap_m"]
                self.cart["min_pickup_deck_gap_m"] = gap if last is None else min(gap, last)
        if owner == "quanta_x1":
            self.carried["held_ticks"] += 1
            if self.unload_anchor is None and self.anchor is not None:
                self.unload_anchor = p[:2].copy()
                self.cart["unload_step"] = step
        self.rows.writerow((step,self.phase,*p[:2],yaw,*self.raw_command,*self.command,*v[:2],forward,
                            cross,drift,speed,self.held_linear if owner == "quanta_x1" else 0.,gap))
        if step % 240 == 0:
            self.stream.flush()
        if gap is not None and (not math.isfinite(gap) or gap < 0.):
            raise RuntimeError(f"Board bottom penetrated the measured cart deck at {step}: {gap} m")
        if self.parts.carry is not None or np.any(self.parts.wheel_targets) or self.parts.evidence["actions"]:
            raise RuntimeError("Parked parts station received an action, payload or wheel target")
        if drift > .015 or yaw_drift > .02:
            raise RuntimeError("Parked parts station drift exceeded tolerance")
        if step >= self.flow.report["trajectory_revision"]["warmup_steps"]:
            self.park["max_settled_speed_m_s"] = max(self.park["max_settled_speed_m_s"], speed)
            self.park["max_settled_yaw_rate_rad_s"] = max(self.park["max_settled_yaw_rate_rad_s"], spin)
            if speed >= .01 or spin >= .02:
                raise RuntimeError("Parked parts station failed settled velocity gate")
        if self.phase == "central_patrol":
            # On patrol the cart turns around and travels south facing south.
            # Keep the forward-only drive gate, but measure in body coordinates.
            self.back_ticks = self.back_ticks+1 if forward < -.005 else 0
            self.cart["longest_measured_reverse_ticks"] = max(self.cart["longest_measured_reverse_ticks"], self.back_ticks)
            if self.back_ticks >= 12 or self.command[0] < 0 or abs(self.command[2]) > .70:
                raise RuntimeError("Invalid forward patrol wheel motion")
            return
        self.global_high_y = max(self.global_high_y,float(p[1]))
        full_slide = self.global_high_y-float(p[1])
        self.cart["max_backslide_m"] = max(self.cart["max_backslide_m"],full_slide)
        if self.phase == "opening" and self.cart_lock is not None:
            opening = self.flow.report["native_parking"]["opening_cart"]
            opening_drift = float(np.linalg.norm(p[:2] - opening["anchor_xy"]))
            opening["max_planar_drift_m"] = max(opening["max_planar_drift_m"], opening_drift)
            if opening_drift >= .0001:
                raise RuntimeError("Parked cart drift reached 0.1 mm during Aliengo inspection")
        if full_slide > .002:
            raise RuntimeError("Cart exceeded measured backslide limit on the shared clock")
        if north_component(self.command, yaw) < -1e-10:
            self.cart["reverse_commands"] += 1
            raise RuntimeError("Cart wheel command drives south")
        if self.phase in ("approach", "north_transit"):
            self.cart["approach_ticks"] += 1
            self.cart["max_lateral_error_m"] = max(self.cart["max_lateral_error_m"], abs(cross))
            self.cart["max_yaw_error_rad"] = max(self.cart["max_yaw_error_rad"], error_yaw)
            self.cart["min_measured_forward_m_s"] = min(self.cart["min_measured_forward_m_s"], float(forward))
            self.back_ticks = self.back_ticks+1 if min(forward, v[1]) < -.005 else 0
            self.high_y = max(self.high_y, p[1])
            slide = float(self.high_y-p[1])
            self.cart["max_backslide_m"] = max(self.cart["max_backslide_m"], slide)
            self.cart["longest_measured_reverse_ticks"] = max(self.cart["longest_measured_reverse_ticks"], self.back_ticks)
            if abs(cross) > .015 or error_yaw > math.radians(1.5) or slide > .002 or self.back_ticks >= 12:
                raise RuntimeError("Cart failed absolute tracking or sustained reverse-motion gate")
        if self.anchor is not None:
            dock_drift = float(np.linalg.norm(p[:2]-self.anchor))
            self.cart["dock_hold_ticks"] += 1
            self.cart["max_dock_drift_m"] = max(self.cart["max_dock_drift_m"], dock_drift)
            self.cart["max_dock_speed_m_s"] = max(self.cart["max_dock_speed_m_s"], float(np.linalg.norm(v[:2])))
            if self.unload_anchor is not None:
                self.cart["max_unloaded_drift_m"] = max(self.cart["max_unloaded_drift_m"],
                                                       float(np.linalg.norm(p[:2]-self.unload_anchor)))
            if (dock_drift > .008 or self.cart["max_unloaded_drift_m"] > .008
                    or abs(cross) > .015 or np.linalg.norm(p[:2]-self.dock) > .020
                    or np.linalg.norm(v[:2]) > .035 or error_yaw > math.radians(1.5)):
                raise RuntimeError("Stationary cart left its measured dock gate")

    def finish(self, through):
        self.stream.flush()
        assignments = self.flow.report["quanta_stations"]["assignments"]
        self.park["assigned_actions"] = sum(a["station"] == "parts" for a in assignments)
        self.park["native_actions"] = len(self.parts.evidence["actions"])
        if (self.park["assigned_actions"] or self.park["native_actions"] or self.cart["reverse_commands"]
                or self.cart["sampled_ticks"] != self.r.budget.steps
                or (through != 2 and (not self.cart["dock_hold_ticks"] or not self.cart["approach_ticks"]))):
            raise RuntimeError("Missing single-robot or cart audit coverage")
        if through == 12:
            if not (self.carried["held_ticks"] and self.carried["nonnegative_command_calls"]
                    and self.cart["pickup_gap_samples"] and self.unload_anchor is not None):
                raise RuntimeError("Missing measured pickup/loaded base coverage")
            self.carried["passed"] = True
        self.cart["passed"] = self.park["passed"] = True

    def close(self):
        for restore in reversed(self.restore_parked_controls):
            restore()
        self.actor.zm = self.original_module
        self.actor._corridor_command = self.original_corridor
        self.flow.fleet.robots["assembly"]._velocity = self.original_velocity
        self.stream.close()
