"""Headless central-corridor PhysX probe for the A42 Isaac Sim 5.1 environment.

Run from the project root in A42's native internutopia311 environment.
Use A42_GPU_DYNAMICS=0 python -B src/verify_pipergo2_central_240hz.py
with --gate stationary or --gate carry for the first beam only. These
shorter gates default to their own output subdirectories.
"""
import argparse
from collections import defaultdict
from contextlib import ExitStack
import json
import math
import os
from pathlib import Path
import sys
import tempfile
import traceback

import numpy as np
from scipy.signal import find_peaks
from scipy.spatial.transform import Rotation

from pipergo2_controller import PORT, HZ, _wrap
from pipergo2_scene_geometry import PIPERGO2_ASSET, PIPERGO2_ROOT
from r1pro_scene_geometry import digest
from verify_pipergo2_240hz import RuntimeAudit

import pipergo2_central_controller as central
import pipergo2_central_geometry as geometry

SCHEMA = "a42.pipergo2-central-240hz-probe.v3"
OUTPUT = geometry.EVIDENCE / "pipergo2_central_240hz_probe"
PROJECT = PORT / "end_to_end/transport_working"
INTEGRATION = PROJECT / "integrations/a42"
COUNTERS = ("runtime_root_pose_writes", "runtime_root_velocity_writes", "runtime_object_pose_writes",
            "runtime_object_velocity_writes", "runtime_joint_state_writes")
FEET = ("FL_foot", "FR_foot", "RL_foot", "RR_foot")
SAMPLE_INTERVAL = 12


def _range(values):
    return [float(values.min()), float(values.max())]


def _spectrum(z, size):
    """Hann spectrum of the vertical residual after removing linear drift."""
    t = np.arange(len(z)) - (len(z)-1)/2
    residual = z - z.mean() - t*((z @ t)/(t @ t))
    window = np.hanning(len(z))
    return np.abs(np.fft.rfft(window*residual, n=size))*2/window.sum()


def _vertical_motion(z, feet, blocks):
    # Never splice the end of a walk to the start of a different one for an FFT.
    size = max(4*HZ, max(map(len, blocks)))
    power = np.zeros(size//2 + 1)
    stationary = bounce = 0
    for block in blocks:
        if len(block) >= 4:
            power += len(block)*_spectrum(z[block], size)**2
        # A full second with every foot at the floor. Check overlapping
        # windows for oscillation above the sub-mm contact solver noise.
        for end in range(HZ, len(block)+1):
            window = block[end-HZ:end]
            heights = feet[window]
            if heights.max() > .023 or np.ptp(heights, axis=0).max() > .003:
                continue
            stationary += 1
            # Zero pad the 1 s transform to locate its maximum between integer Hz bins.
            bins_per_hz = 50
            amplitude = _spectrum(z[window], bins_per_hz*HZ)
            peak = int(np.argmax(amplitude[1:])) + 1
            if peak/bins_per_hz > 2. and amplitude[peak] >= .001:
                bounce += 1
    peak = int(np.argmax(power[1:])) + 1
    return dict(dominant_frequency_hz=peak*HZ/size if power[peak] > 0. else 0.,
                stationary_foot_windows=stationary, stationary_foot_bounce_windows=bounce)


def summarize_gait(ticks, xyz, angles, feet, distance):
    """Summarize live post-step data at 240 Hz. Angles are roll and pitch in degrees."""
    if not len(ticks) or not all(np.isfinite(a).all() for a in (xyz, angles, feet, distance)):
        raise ValueError("Empty or nonfinite gait measurement")
    blocks = np.split(np.arange(len(ticks)), np.flatnonzero(np.diff(ticks) != 1)+1)
    z = xyz[:, 2]
    rms = float(np.std(z))
    duration = len(ticks)/HZ
    travel = float(np.sum(distance))
    lifts = {}
    for name, h in zip(FEET, feet.T, strict=True):
        # Count distinct local peaks within each span. Do not manufacture
        # a peak at the boundary between a turn and a straight leg.
        count = sum(len(find_peaks(h[b], distance=HZ//4, prominence=.010, height=.030)[0])
                    for b in blocks)
        lifts[name] = dict(min_z_m=float(h.min()), max_z_m=float(h.max()),
                           swing_lift_mm=float(np.ptp(h))*1000,
                           swing_peaks=count, swing_peaks_per_s=count/duration)
    # Zero-lag correlation of the measured foot heights, in diagonal pairs.
    centered = feet - feet.mean(axis=0)
    norms = np.linalg.norm(centered, axis=0)
    diagonal = {FEET[i]+"_"+FEET[j]: float(centered[:, i] @ centered[:, j]/(norms[i]*norms[j]))
                if norms[i]*norms[j] > 0. else 0. for i, j in ((0, 3), (1, 2))}
    return dict(ticks=len(ticks), duration_s=duration, distance_m=travel, mean_speed_m_s=travel/duration,
                spans=[[int(ticks[b[0]]), int(ticks[b[-1]])] for b in blocks],
                feet=lifts, diagonal_height_correlation=diagonal, base_z_range_mm=float(np.ptp(z))*1000,
                base_z_rms_m=rms, base_z_rms_mm=rms*1000,
                roll_deg_range=_range(angles[:, 0]), pitch_deg_range=_range(angles[:, 1]),
                **_vertical_motion(z, feet, blocks))


class Trajectory:
    """Record every completed physics step, including slow starts and stops."""

    def __init__(self, ctrl):
        self.links = ctrl.links
        self.masses = ctrl.view._physics_view.get_masses()[0].copy()
        self.com = ctrl.view._physics_view.get_coms()[0, :, :3].copy()
        self.frames = []
        self.parts = []
        self.labels = []
        self.groups = defaultdict(list)
        self.distance = []

    def sample(self, ctrl):
        poses = np.asarray(ctrl.view._physics_view.get_link_transforms())[0].copy()
        beams = np.asarray(ctrl.parts._physics_view.get_transforms())[ctrl.part_idx]
        xy = poses[self.links["base"], :2]
        label = ctrl.phase
        distance = 0.
        if not ctrl.holding:
            walk = ctrl.nav.mode == "walk" and not ctrl.nav.turning
            # Measure progress toward the waypoint. Side sway and backwards
            # steps cannot increase this measure of straight-walk speed.
            if walk:
                distance = math.dist(ctrl.position[:2], ctrl.anchor) - math.dist(xy, ctrl.anchor)
            else:
                distance = math.dist(ctrl.position[:2], xy)
            if label.endswith("/pick_align"):
                label = label.split("/")[0] + "/approach"
            if not walk:
                label = label.removesuffix("_walk") + "_turn"
            group = ("loaded" if ctrl.loaded else "unloaded") + ("_walk" if walk else "_turn")
            self.groups[label].append(len(self.frames))
            self.groups[group].append(len(self.frames))
        else:
            label += "/hold"
        self.labels.append(label)
        self.distance.append(distance)
        self.frames.append(poses)
        self.parts.append(beams)

    def diagnostics(self):
        poses = np.asarray(self.frames, dtype=float)
        base = poses[:, self.links["base"]]
        xyz = base[:, :3]
        angles = Rotation.from_quat(base[:, 3:]).as_euler("xyz", degrees=True)[:, :2]
        feet = poses[:, [self.links[k] for k in FEET], 2]
        distance = np.asarray(self.distance)
        phases = {}
        for name, indices in self.groups.items():
            i = np.asarray(indices)
            phases[name] = summarize_gait(i+1, xyz[i], angles[i], feet[i], distance[i])
        samples = [dict(tick=i+1, phase=self.labels[i], base_xyz=xyz[i].tolist(),
                        roll_deg=float(angles[i, 0]), pitch_deg=float(angles[i, 1]),
                        foot_z_m=dict(zip(FEET, feet[i].tolist())))
                   for i in range(SAMPLE_INTERVAL-1, len(poses), SAMPLE_INTERVAL)]
        return dict(schema="a42.pipergo2-central-gait.v1", physics_hz=HZ, sample_interval_ticks=SAMPLE_INTERVAL,
                    sample_hz=HZ//SAMPLE_INTERVAL, total_physics_steps=len(poses), phases=phases, samples=samples,
                    mission_vertical_motion=_vertical_motion(xyz[:, 2], feet, [np.arange(len(poses))]),
                    method="Post-step world link origins. Inclusive tick spans exclude holds. Walk distance is "
                           "signed progress to each waypoint. Turn distance is XY path length. Foot peaks have "
                           "at least 10 mm prominence, 30 mm world Z and 0.25 s spacing. RMS is about the "
                           "phase mean. Hann spectra are detrended per continuous span and combined by duration. "
                           "Bounce requires a >2 Hz peak of at least 1 mm over 1 s with all feet at or below "
                           "23 mm world Z and each varying by at most 3 mm. Test every possible 240-tick "
                           "window, including holds and phase transitions in the whole-mission check.")

    def clearance(self, stage, cert):
        """Replay measured transforms against the certificate's static triangle meshes.

        The dynamics stage has a flat floor and actual basket colliders. The
        factory is checked independently in FCL, with no pose writes to USD.
        """
        g = geometry.g
        scene, factory, _, _ = geometry._scene()
        if any(scene[key] != cert["scene"][key] for key in ("scene_sha256", "static_meshes")):
            raise ValueError("Factory inventory changed")
        bins = g.combine(*(g.box_item(geometry._basket_path(name)+"/"+side, dims,
                           np.array([*xy, geometry.FLOOR_Z_M])+offset)
                           for name, xy in geometry.BASKETS.items()
                           for side, dims, offset in geometry.basket_boxes()))
        root = stage.GetPrimAtPath(PIPERGO2_ROOT)
        hulls = geometry.v1.link_hulls(stage, root)
        if set(hulls) != set(self.links) or len(hulls) != cert["templates"]["tucked_links"]:
            raise ValueError("Missing link hull")
        meshes = [g.Mesh(dict(prim=PIPERGO2_ROOT+"/"+name, body=name, group="pipergo2",
                              points=p, triangles=f, body_rest=r)) for name, (p, f, r) in hulls.items()]
        indices = [self.links[m.body] for m in meshes]
        joints = geometry.v1.joint_tree(root)
        adjacent = {frozenset((j.parent, j.child)) for j in joints.values()}
        beams = [geometry._beam_hull(stage, p) for p in cert["incident_manifest"]["parts"]]
        # Use solid convex hulls for the articulated links and beams. FCL
        # requires outward winding, which Qhull does not guarantee.
        for mesh in meshes + beams:
            faces = mesh.triangles.copy()
            a, b, c = mesh.points[faces].transpose(1, 0, 2)
            inward = np.einsum("ij,ij->i", np.cross(b-a, c-a), a-mesh.points.mean(axis=0)) < 0.
            faces[inward] = faces[inward, ::-1]
            polygons = np.column_stack((np.full(len(faces), 3), faces))
            mesh.geometry = g.fcl.Convex(mesh.points, len(faces), polygons.ravel())
        checks = {key: g.Minimum() for key in ("factory", "baskets", "arm_body", "arm_self")}

        def skip(a, b):
            return a.body >= b.body or frozenset((a.body, b.body)) in adjacent

        def matrices(poses):
            tf = np.broadcast_to(np.eye(4), poses.shape[:2]+(4, 4)).copy()
            tf[:, :, :3, :3] = Rotation.from_quat(poses[:, :, 3:].reshape(-1, 4)).as_matrix().reshape(
                *poses.shape[:2], 3, 3)
            tf[:, :, :3, 3] = poses[:, :, :3]
            return tf

        links = matrices(np.asarray(self.frames))
        parts = matrices(np.asarray(self.parts))
        floor = math.inf
        for m, i in zip(meshes, indices, strict=True):
            # Calf meshes wrap the foot pads. All other links, including
            # both fingers at pickup, must clear the actual support plane.
            if not m.body.endswith(("_foot", "_calf")):
                for rows in np.array_split(links[:, i, 2], 32):
                    if len(rows):
                        lowest = (rows[:, :3] @ m.points.T).min(axis=1) + rows[:, 3]
                        floor = min(floor, float(lowest.min()) - geometry.FLOOR_Z_M)

        for tick, (poses, label) in enumerate(zip(links, self.labels, strict=True), 1):
            robot = g.Group(meshes, poses[indices])
            # Include the mounting flange in non-adjacent arm self checks.
            # It is fixed to the chassis, so only the moving links face the body test.
            arm = robot.subset(lambda m: m.body.startswith("piper_"))
            moving = arm.subset(lambda m: m.body != "piper_base_link")
            body = robot.subset(lambda m: not m.body.startswith("piper_"))
            checks["arm_self"].check(arm, arm, tick, omit=skip)
            checks["arm_body"].check(moving, body, tick)
            if "/carry_" in label:
                i = int(label.split("/")[0].removeprefix("part_"))
                beam = g.Group([beams[i]], [parts[tick-1, i]])
                checks["arm_body"].check(beam, robot, tick,
                                         omit=lambda a, b: b.body in ("piper_link7", "piper_link8"))
                robot = g.combine(robot, beam)
            for key, obstacles in (("baskets", bins), ("factory", factory)):
                checks[key].check(robot, obstacles, tick)
        # Actual articulation COM relative to the trunk, including the arm.
        centers = (links[:, :, :3, :3] @ self.com[..., None])[..., 0] + links[:, :, :3, 3]
        base = links[:, self.links["base"]]
        delta = np.average(centers, axis=1, weights=self.masses) - base[:, :3, 3]
        local = np.einsum("ni,nij->nj", delta, base[:, :3, :3])
        return dict(fcl_samples=len(links), link_count=len(meshes), static_meshes=scene["static_meshes"],
                    scene_sha256=scene["scene_sha256"],
                    basket_colliders=len(bins.meshes), min_body_arm_floor_gap_m=floor,
                    articulation_com_mean_xyz_in_base_m={name: local[ids].mean(axis=0).tolist()
                        for name, ids in self.groups.items() if name.startswith(("loaded_", "unloaded_"))},
                    **{name: check.result(0.) for name, check in checks.items()})


def _gait_ok(report, parts):
    gait = report["gait"]
    walks = {"approach": .22, "unloaded_walk": .22}
    turns = {"approach_turn", "unloaded_turn"}
    if report["gate"] == "mission":
        walks["return"] = .22
        turns.add("return_turn")
        for p in parts[1:]:
            walks[p["name"]+"/approach"] = .22
            turns.add(p["name"]+"/approach_turn")
    if report["gate"] != "stationary":
        walks["loaded_walk"] = .18
        turns.add("loaded_turn")
        for p in parts:
            walks[p["name"]+"/carry_walk"] = .18
            turns.add(p["name"]+"/carry_turn")
    if set(gait) != walks.keys() | turns:
        return False
    for name, phase in gait.items():
        n = phase["ticks"]
        if not (0 < n <= report["total_physics_steps"] and phase["duration_s"] == n/HZ
                and sum(b-a+1 for a, b in phase["spans"]) == n
                and all(1 <= a <= b <= report["total_physics_steps"] for a, b in phase["spans"])
                and all(b < c for (_, b), (c, _) in zip(phase["spans"], phase["spans"][1:]))
                and math.isclose(phase["mean_speed_m_s"], phase["distance_m"] / phase["duration_s"])
                and 0. <= phase["mean_speed_m_s"] < math.inf
                and phase["mean_speed_m_s"] >= walks.get(name, 0.)
                and 0. <= phase["base_z_range_mm"] < math.inf
                and 0. <= phase["base_z_rms_m"] < math.inf
                and phase["base_z_rms_mm"] == 1000*phase["base_z_rms_m"]
                and all(len(r) == 2 and -180. <= r[0] <= r[1] <= 180.
                        for r in (phase["roll_deg_range"], phase["pitch_deg_range"]))
                and 0. <= phase["dominant_frequency_hz"] <= HZ/2
                and phase["stationary_foot_windows"] >= 0 and phase["stationary_foot_bounce_windows"] == 0
                and set(phase["feet"]) == set(FEET)):
            return False
        for foot in phase["feet"].values():
            lift = foot["swing_lift_mm"]
            if not (0. <= lift < math.inf and math.isclose(lift, 1000*(foot["max_z_m"]-foot["min_z_m"]))
                    and 0 <= foot["swing_peaks"] <= n
                    and foot["swing_peaks_per_s"] == foot["swing_peaks"]/phase["duration_s"]
                    and (name in turns or (lift >= 30. and foot["swing_peaks"] > 0))):
                return False
    # Every recorded active tick must belong to exactly one route phase
    # and its corresponding load/motion aggregate.
    for group in ("unloaded_walk", "unloaded_turn", "loaded_walk", "loaded_turn"):
        if group not in gait:
            continue
        loaded, turn = group.startswith("loaded"), group.endswith("_turn")
        rows = [row for name, row in gait.items() if not name.startswith(("loaded_", "unloaded_"))
                and ("/carry_" in name) == loaded and name.endswith("_turn") == turn]
        if (sorted(span for row in rows for span in row["spans"]) != gait[group]["spans"]
                or sum(r["ticks"] for r in rows) != gait[group]["ticks"]
                or not math.isclose(sum(r["distance_m"] for r in rows), gait[group]["distance_m"])):
            return False
    return True


def qualified(report, manifest):
    """Fail closed on missing, malformed or incomplete evidence."""
    try:
        return _qualified(report, manifest)
    except (KeyError, TypeError, IndexError, ValueError, AttributeError, ArithmeticError):
        return False


def _qualified(report, manifest):
    mission = report["gate"] == "mission"
    parts = manifest["parts"] if mission else manifest["parts"][:1]
    if not (report["gate"] in ("mission", "carry", "stationary") and report["schema"] == SCHEMA
            and report["artificial_leg_dither_removed"] is True and report["physics_hz"] == 240
            and math.isclose(report["physics_dt_s"], 1/240, rel_tol=1e-6)
            and report["floor_z_m"] == geometry.FLOOR_Z_M and report["arm_mass_scale"] == 1.
            and math.isclose(report["authored_mass_kg"], 19.989, abs_tol=.001)
            and math.isclose(report["physx_mass_kg"], 20.989, abs_tol=.001)
            and report["gpu_dynamics_enabled"] is False and report["object_attachment_created"] is False
            and report["runtime_write_events"] == [] and all(report[k] == 0 for k in COUNTERS)
            and report["walking_reverse_commands"] == 0
            and 0 < report["control_calls"] == report["total_physics_steps"] == report["physx_step_index_delta"]
            and report["policy_decimation"] == 4 and report["policy_inferences"] == (report["control_calls"]+3)//4
            and 0 <= report["mission_vertical_motion"]["stationary_foot_windows"] <= report["total_physics_steps"]
            and report["mission_vertical_motion"]["stationary_foot_bounce_windows"] == 0
            and .92 < report["min_up_dot"] <= 1. and .20 < report["min_base_z_m"] < math.inf
            and report["jaw_max_force_N"] == [40., 40.]
            and all(len(r) == 2 and -12. <= r[0] <= r[1] <= 12.
                    for r in (report["pick_roll_deg_range"], report["carry_roll_deg_range"]))
            and all(len(r) == 2 and -15. < r[0] <= r[1] < 15.
                    for r in (report["pick_pitch_deg_range"], report["carry_pitch_deg_range"]))
            and 7. <= report["grasp_pitch_deg_range"][0] <= report["grasp_pitch_deg_range"][1] <= 9.
            and 0. <= report["max_loaded_walk_m_s"] <= central.LOADED_STALL_CAP
            and 0. <= report["max_loaded_yaw_rad_s"] <= central.LOADED_TURN_CAP
            and len(parts) == len(report["parts"]) and _gait_ok(report, parts)):
        return False
    clearance = report["clearance"]
    if not (clearance["fcl_samples"] == report["total_physics_steps"]
            and clearance["link_count"] == 31 and clearance["static_meshes"] > 0
            and clearance["basket_colliders"] == 5*len(geometry.BASKETS) == 30
            and 0. < clearance["min_body_arm_floor_gap_m"] < math.inf
            and all(row["passed"] is True and row["intersects"] is False and 0. < row["min_mm"] < math.inf
                    and row["samples"] >= report["total_physics_steps"]
                    for row in (clearance[k] for k in ("factory", "baskets", "arm_body", "arm_self")))):
        return False
    if mission and not (0. <= report["standby_error_xy_m"] <= .07 and 0. <= report["standby_error_yaw_rad"] <= .10
                        and [(p["name"], p["basket"]) for p in parts] ==
                        [("part_0", "C02"), ("part_1", "C03"), ("part_2", "C04")]):
        return False
    for part, row in zip(parts, report["parts"], strict=True):
        attempt = row["grasp_attempts"][-1]
        if not (row["passed"] is True and row["name"] == part["name"] and row["beam_id"] == part["beam_id"]
                and row["destination_basket"] == part["basket"]
                and len(row["grasp_attempts"]) == row["attempts"] == 1 and row["carry_retries"] == 0
                and .400 <= attempt["standoff_m"] <= .450 and abs(attempt["jaw_axis_error_deg"]) < 5.
                and 7. <= attempt["grasp_pitch_deg"] <= 9.
                and abs(attempt["grasp_tcp_xyz"][2] - geometry.ARCH[0][1]) < .003
                and row["measured_lift_m"] >= .040
                and all(len(values) == 2 and all(0. < x < math.inf for x in values)
                        for values in (row["bilateral_finger_impulses_Ns"], row["carry_finger_impulses_Ns"]))
                and 0 < attempt["carry_ticks"] == attempt["bilateral_contact_ticks"]
                and row["carry_duration_s"] == attempt["carry_ticks"]/HZ
                and 0. <= row["max_carry_tcp_slip_m"] < .01 and 0. <= row["max_carry_angle_slip_deg"] < 5.
                and (report["gate"] == "stationary" or
                     (0 < attempt["walk_ticks"] == report["gait"][part["name"]+"/carry_walk"]["ticks"]
                      and row["carry_distance_m"] > 0.))):
            return False
        if mission and not (row["inside_destination_basket"] is True and row["settled"] is True
                            and 7. <= attempt["release_pitch_deg"] <= 9.
                            and abs(attempt["release_tcp_xyz"][2] - geometry.DROP[1]) < .005
                            and 0. <= row["final_speed_m_s"] < .02 and 0. <= row["drop_error_xy_m"] < .05):
            return False
    return True


def run(stage, cert, report, diagnostics):
    from isaacsim.core.api import World
    from pxr import Gf, Usd, UsdGeom, UsdPhysics
    UsdGeom.SetStageUpAxis(stage, "Z")
    UsdGeom.SetStageMetersPerUnit(stage, 1.)
    world = World(physics_dt=1/HZ, rendering_dt=1/60, backend="numpy", device="cpu", stage_units_in_meters=1.)
    floor = UsdGeom.Plane.Define(stage, "/World/Floor")
    floor.CreateAxisAttr("Z")
    floor.CreateWidthAttr(30.)
    floor.CreateLengthAttr(30.)
    floor.AddTranslateOp().Set(Gf.Vec3d(0., 0., geometry.FLOOR_Z_M))
    UsdPhysics.CollisionAPI.Apply(floor.GetPrim())
    report["floor_z_m"] = floor.ComputeLocalToWorldTransform(Usd.TimeCode.Default()).ExtractTranslation()[2]
    report["arm_mass_scale"] = central.prepare_central_robot_usd(stage)
    report["authored_mass_kg"] = sum(UsdPhysics.MassAPI(p).GetMassAttr().Get() or 0.
        for p in Usd.PrimRange(stage.GetPrimAtPath(PIPERGO2_ROOT)) if p.HasAPI(UsdPhysics.RigidBodyAPI))
    manifest = cert["incident_manifest"]
    assets = geometry.prepare_central_debris_usd(stage, manifest)
    if assets["beams"] != cert["assets"]["beams"]:
        raise ValueError("Beam source or physics differs from the certificate")
    report.update(beam_sources=assets["beams"], basket_interior_size_m=manifest["interior_size_m"],
                  basket_floor_top_z_m=geometry.FLOOR_Z_M + manifest["floor_m"],
                  basket_rim_z_m=geometry.FLOOR_Z_M + manifest["outer_size_m"][2])
    ctrl = central.PiperGo2CentralController(world, stage, cert)
    with ExitStack() as scope:
        world.reset()
        ctrl.initialize_after_reset()
        audit = RuntimeAudit(stage, ctrl, scope)
        trajectory = Trajectory(ctrl)
        initial_step = int(world.current_time_step_index)
        try:
            report.update(physics_dt_s=world.get_physics_dt(),
                          gpu_dynamics_enabled=bool(world.get_physics_context().is_gpu_dynamics_enabled()),
                          spawn_part_xyz=[ctrl.part_state(i)[0][:3].tolist() for i in range(len(ctrl.beams))],
                          spawn_xy_yaw=[*ctrl.position[:2].tolist(), ctrl.yaw])
            if (report["gpu_dynamics_enabled"] or not math.isclose(report["physics_dt_s"], 1/HZ, rel_tol=1e-6)
                    or report["floor_z_m"] != geometry.FLOOR_Z_M
                    or not np.allclose(report["spawn_part_xyz"], [p["initial_xyz"] for p in ctrl.beams], atol=.002)
                    or math.dist(ctrl.position[:2], ctrl.standby[:2]) > .002
                    or abs(_wrap(ctrl.yaw-ctrl.standby[2])) > .002):
                raise RuntimeError("Unexpected initial world, timestep or spawn")
            audit.check()
            last_phase = None

            def step():
                nonlocal last_phase
                if ctrl.phase != last_phase:
                    print(f"step {report['total_physics_steps']}  {ctrl.phase}  base {ctrl.position}", flush=True)
                    last_phase = ctrl.phase
                ctrl.apply_control()
                audit.in_physics_step = True
                try:
                    world.step(render=False)
                finally:
                    audit.in_physics_step = False
                report["total_physics_steps"] += 1
                audit.check()
                trajectory.sample(ctrl)

            ctrl.execute(step, gate=report["gate"])
            audit.check()
        finally:
            report.update(ctrl.stats)
            report["physx_step_index_delta"] = int(world.current_time_step_index) - initial_step
            report["standby_error_xy_m"] = math.dist(ctrl.position[:2], ctrl.standby[:2])
            report["standby_error_yaw_rad"] = abs(_wrap(ctrl.yaw-ctrl.standby[2]))
            ctrl.contacts = None
            if trajectory.frames:
                diagnostics.update(trajectory.diagnostics())
                report["gait"] = diagnostics["phases"]
                report["mission_vertical_motion"] = diagnostics["mission_vertical_motion"]
    print("Auditing measured link and beam trajectories against the factory and baskets", flush=True)
    report["clearance"] = trajectory.clearance(stage, cert)
    report["passed"] = qualified(report, manifest)


def _write(path, data):
    encoded = json.dumps(data, indent=2, allow_nan=False)
    with tempfile.NamedTemporaryFile("w", dir=path.parent, delete=False) as stream:
        stream.write(encoded + "\n")
    Path(stream.name).replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gate", choices=("stationary", "carry", "mission"), default="mission")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    directory = args.output or (OUTPUT if args.gate == "mission" else OUTPUT / args.gate)
    directory.mkdir(parents=True, exist_ok=True)
    diagnostics = {}
    report = dict(schema=SCHEMA, passed=False, gate=args.gate, physics_hz=HZ, total_physics_steps=0,
                  geometry_certificate_sha256=digest(geometry.CERT), asset_sha256=digest(PIPERGO2_ASSET),
                  runtime_audit_sha256=digest(Path(__file__).with_name("verify_pipergo2_240hz.py")),
                  controller_sha256=digest(Path(central.__file__)), probe_sha256=digest(Path(__file__)))
    try:
        if os.environ.setdefault("A42_GPU_DYNAMICS", "0") != "0":
            raise ValueError("The central probe requires A42_GPU_DYNAMICS=0")
        sdk = Path(os.environ.get("ISAAC_SIM_ROOT", "/home/user/isaacsim-5.1.0"))
        report["isaac_sim_version"] = (sdk / "VERSION").read_text().strip()
        if not report["isaac_sim_version"].startswith("5.1.0"):
            raise ValueError("Expected Isaac Sim 5.1.0")
        for folder in (PROJECT, INTEGRATION):
            if str(folder) not in sys.path:
                sys.path.append(str(folder))
        from isaacsim import SimulationApp
        with tempfile.TemporaryDirectory(prefix="central-kit-") as kit_dir:
            app = SimulationApp(dict(headless=True, renderer="", multi_gpu=False, limit_cpu_threads=4,
                enable_crashreporter=False, fast_shutdown=False, extra_args=[
                    "--ext-folder", str(sdk / "extsDeprecated"), "--portable-root", kit_dir,
                    "--/app/settings/persistent=false"]), experience=str(INTEGRATION / "native_physics_51.kit"))
            try:
                import omni.usd
                import torch
                from isaacsim.core.simulation_manager import SimulationManager
                torch.set_num_threads(1)
                SimulationManager.enable_fabric(False)
                run(omni.usd.get_context().get_stage(), geometry.load_certificate(), report, diagnostics)
            finally:
                app.close(wait_for_replicator=False)
    except Exception as exc:
        report.update(passed=False, error=f"{type(exc).__name__}: {exc}")
        traceback.print_exc()
    if diagnostics:
        path = directory / "gait_diagnostics.json"
        diagnostics.update({k: report[k] for k in ("passed", "gate", "controller_sha256", "probe_sha256",
                                                  "artificial_leg_dither_removed", "arm_mass_scale")})
        _write(path, diagnostics)
        report["gait_diagnostics_sha256"] = digest(path)
    output = directory / "probe_report.json"
    _write(output, report)
    print(f"{args.gate} passed={report['passed']} steps={report['total_physics_steps']} {output}", flush=True)
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
