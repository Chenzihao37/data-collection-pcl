"""PiperGo2 controls, measured receipts and collision checks on A42's shared clock."""
from contextlib import ExitStack, contextmanager
import math
from unittest.mock import patch

import numpy as np

if __package__:
    from .composable_scheduler import PIPERGO2
    from .rsi_execution import Receipt
    from .rsi_memory import encode
else:
    from composable_scheduler import PIPERGO2
    from rsi_execution import Receipt
    from rsi_memory import encode


def wxyz_to_xyzw_pose7(positions, orientations_wxyz):
    xyz = np.asarray(positions, dtype=np.float64)
    quat = np.asarray(orientations_wxyz, dtype=np.float64)
    if xyz.shape[-1:] != (3,) or quat.shape != (*xyz.shape[:-1], 4):
        raise ValueError("Expected matching XYZ positions and WXYZ quaternions")
    if not np.isfinite(xyz).all() or not np.isfinite(quat).all():
        raise ValueError("Nonfinite debris world pose")
    if np.any(np.abs(np.linalg.norm(quat, axis=-1) - 1.) > .002):
        raise ValueError("Debris quaternion is not unit length")
    return np.concatenate((xyz, quat[..., [1, 2, 3, 0]]), axis=-1)


class DebrisRecordingView:
    def __init__(self, prim_view):
        self._view = prim_view
        self._physics_view = self
        # RigidPrim's tensor order is authoritative and need not be lexical.
        names = [str(p).rsplit("/", 1)[-1] for p in getattr(prim_view, "prim_paths", ())]
        self.body_names = [f"part_{i}" for i in range(len(names))]
        if set(names) != set(self.body_names):
            raise ValueError("Expected independent, consecutively numbered debris bodies")
        self._order = [names.index(name) for name in self.body_names]

    def get_link_transforms(self):
        valid = getattr(self._view, "is_physics_handle_valid", None)
        if valid is not None and not valid():
            raise RuntimeError("Debris recording requires a live PhysX view")
        poses = wxyz_to_xyzw_pose7(*self._view.get_world_poses())
        if not self.body_names or poses.shape != (len(self.body_names), 7):
            raise ValueError("Incomplete debris pose sample")
        return poses[None, self._order, :]


def prepare_pipergo2(host):
    from pipergo2_scene_geometry import DEBRIS_ROOT, PIPERGO2_ASSET, PIPERGO2_ROOT, load_certificate
    from pipergo2_controller import PiperGo2Controller, prepare_debris_and_tray_usd, prepare_pipergo2_usd

    if host.report.get("r1pro_rsi", {}).get("central_demo"):
        from pxr import Usd, UsdPhysics
        import pipergo2_central_geometry as geometry
        from pipergo2_central_controller import (JAW_KD, JAW_KP, JAW_LIMIT_N, PiperGo2CentralController,
                                                  prepare_central_robot_usd)
        from pipergo2_scene_geometry import JAW_NAMES
        from r1pro_scene_geometry import digest

        cert = host.pipergo2_cert = geometry.load_certificate()
        manifest = cert["incident_manifest"]
        scale = prepare_central_robot_usd(host.stage)
        # Match the qualified post-reset gains on the run stage from spawn.
        jaws = [p for p in Usd.PrimRange(host.stage.GetPrimAtPath(PIPERGO2_ROOT)) if p.GetName() in JAW_NAMES]
        if len(jaws) != 2:
            raise RuntimeError("Missing parallel jaw drives")
        for joint in jaws:
            drive = UsdPhysics.DriveAPI(joint, "linear")
            drive.GetStiffnessAttr().Set(JAW_KP)
            drive.GetDampingAttr().Set(JAW_KD)
            drive.GetMaxForceAttr().Set(JAW_LIMIT_N)
        mass = sum(UsdPhysics.MassAPI(p).GetMassAttr().Get() or 0.
                   for p in Usd.PrimRange(host.stage.GetPrimAtPath(PIPERGO2_ROOT)) if p.HasAPI(UsdPhysics.RigidBodyAPI))
        assets = geometry.prepare_central_debris_usd(host.stage, manifest)
        if assets["beams"] != cert["assets"]["beams"] or scale != 1.:
            raise RuntimeError("Central beam sources or arm mass changed")
        ctrl = host.pipergo2_ctrl = PiperGo2CentralController(host.runtime.world, host.stage, cert)
        host.pipergo2_articulation, host.pipergo2_debris_prim_view = ctrl.native, ctrl.parts
        host.report["pipergo2_native"] = dict(mode="central_beams", root=PIPERGO2_ROOT, debris_root=DEBRIS_ROOT,
            hz=240, asset=str(PIPERGO2_ASSET), arm_mass_scale=scale, authored_mass_kg=mass, standby=geometry.STANDBY,
            certificate_sha256=digest(geometry.CERT), incident_manifest=manifest, baskets=cert["baskets"],
            skills=[], fcl_samples=0, maximum_external_penetration_m=0., minimum_clearance_m_capped_at_0_10={})
        return
    cert = host.pipergo2_cert = load_certificate()
    prepare_pipergo2_usd(host.stage, cert, arm_mass_scale=1.0)
    prepare_debris_and_tray_usd(host.stage, cert)
    # The verified controller registers SingleArticulation at the asset's /base
    # articulation root and a single RigidPrim view over the explicit paths.
    ctrl = host.pipergo2_ctrl = PiperGo2Controller(host.runtime.world, host.stage, cert)
    host.pipergo2_articulation, host.pipergo2_debris_prim_view = ctrl.native, ctrl.parts
    host.report["pipergo2_native"] = dict(root=PIPERGO2_ROOT, debris_root=DEBRIS_ROOT, hz=240,
        asset=str(PIPERGO2_ASSET), arm_mass_scale=1.0, standby=cert["pipergo2_standby_xy_yaw"],
        clearing_stances=cert["clearing_stances"], recovery_tray=cert["recovery_tray"], skills=[],
        fcl_samples=0, maximum_external_penetration_m=0., minimum_clearance_m_capped_at_0_10={})


def initialize_pipergo2(host):
    ctrl = host.pipergo2_ctrl
    ctrl.initialize_after_reset()
    host.pipergo2_view = ctrl.native._articulation_view
    host.pipergo2_debris_view = DebrisRecordingView(ctrl.parts)
    host.report["pipergo2_native"]["control"] = ctrl.stats
    runtime = host.runtime
    native = host.report["pipergo2_native"]
    if native.get("mode") == "central_beams":
        world = runtime.world
        native.update(physics_dt_s=world.get_physics_dt(),
                      gpu_dynamics_enabled=bool(world.get_physics_context().is_gpu_dynamics_enabled()),
                      initial_step_index=int(world.current_time_step_index))
        if (native["gpu_dynamics_enabled"] or not math.isclose(native["physics_dt_s"], 1/240, rel_tol=1e-6)
                or not np.allclose(host.pipergo2_debris_view.get_link_transforms()[0, :, :3],
                                   [p["initial_xyz"] for p in ctrl.beams], atol=.002)):
            raise RuntimeError("Central demo requires the certified CPU spawn and clock")
        ctrl.phase = "standby"
        ctrl.stats["walking_reverse_commands"] = 0
    with ExitStack() as scope:
        runtime.register_before_step("pipergo2_control", ctrl.apply_control)
        scope.callback(runtime._before.pop, "pipergo2_control", None)
        scope.callback(setattr, ctrl, "contacts", None)
        host.pipergo2_control_scope = scope.pop_all()


def arm_pipergo2_runtime_audit(host):
    """Start monitoring after A42 publishes the reset transforms and before warmup."""
    from verify_pipergo2_240hz import RuntimeAudit

    runtime = host.runtime
    if runtime.budget.steps != 0:
        raise RuntimeError("PiperGo2 runtime audit must be armed before the first physics step")
    if getattr(host, "pipergo2_runtime_audit", None) is not None:
        raise RuntimeError("PiperGo2 runtime audit is already armed")
    scope = host.pipergo2_control_scope
    writes = RuntimeAudit(host.stage, host.pipergo2_ctrl, scope)
    world_step = runtime.world.step

    def measured_step(*args, **kwargs):
        # Only the existing world step may mirror PhysX transforms to USD.
        writes.in_physics_step = True
        try:
            return world_step(*args, **kwargs)
        finally:
            writes.in_physics_step = False
            writes.check()

    scope.enter_context(patch.object(runtime.world, "step", measured_step))
    host.pipergo2_runtime_audit = writes


def _convex_object(vertices, triangles):
    """Represent the certified hull as a solid with outward-wound FCL faces."""
    import fcl
    faces = triangles.copy()
    a, b, c = vertices[faces].transpose(1, 0, 2)
    inward = np.einsum("ij,ij->i", np.cross(b-a, c-a), a-vertices.mean(axis=0)) < 0
    faces[inward] = faces[inward, ::-1]
    polygons = np.column_stack((np.full(len(faces), 3), faces))
    return fcl.CollisionObject(fcl.Convex(vertices, len(faces), polygons.ravel()))


def _bounds(vertices, rotation, translation):
    world = vertices @ rotation.T + translation
    return np.array([world.min(axis=0), world.max(axis=0)])


def _near(bounds, boxes, radius=.10):
    gap = np.maximum(np.maximum(bounds[0] - boxes[:, 1], boxes[:, 0] - bounds[1]), 0.)
    return np.flatnonzero(np.einsum("ij,ij->i", gap, gap) <= radius**2)


def _floor_paint_decals(rows, boxes, floor_z):
    """Find disabled, standalone factory sheets flush with the incident floor."""
    result = set()
    for i, row in enumerate(rows):
        prim = row.get("prim")
        if (row.get("collision_enabled") is not False or row.get("group") != "factory_environment"
                or not prim or row.get("body") != prim or row.get("robot")
                or row.get("object") not in (None, "factory_environment")):
            continue
        # Keep equipment even if a static submesh is flat against the floor.
        path = prim.lower()
        if any(name in path for name in ("beam", "basket", "robot", "workstation", "table", "bench",
                                         "/cells/", "/standardcell/", "/pipergo2", "/r1pro/", "/t1nativenavigation/")):
            continue
        z_min, z_max = boxes[i][0][2], boxes[i][1][2]
        # Subtracting two floor heights can round an exact 0.1 mm sheet below the limit.
        if z_min <= z_max < z_min + .0001 and z_max - .001 < floor_z < z_min + .001:
            result.add(i)
    return result


def _clearance(left, right):
    import fcl
    distance = float(fcl.distance(left, right))
    if not math.isfinite(distance):
        raise RuntimeError("Nonfinite PiperGo2 FCL distance")
    if distance > 0.:
        return distance, 0.
    result = fcl.CollisionResult()
    fcl.collide(left, right, fcl.CollisionRequest(num_max_contacts=256, enable_contact=True), result)
    depths = [abs(float(c.penetration_depth)) for c in result.contacts]
    if (distance < 0 and not depths) or not all(map(math.isfinite, depths)):
        raise RuntimeError("Missing or nonfinite FCL contact depth")
    # Negative distance can be FCL's intersection sentinel. Only contact depths
    # are penetration measurements.
    return 0., max(depths, default=0.)


class PiperGo2Audit:
    feet = {"FL_foot", "FR_foot", "RL_foot", "RR_foot"}
    # The USD calf mesh wraps the pad to within 0.3 mm of the sole.
    calves = {"FL_calf", "FR_calf", "RL_calf", "RR_calf"}

    def __init__(self, executor):
        import fcl
        from pipergo2_scene_geometry import DEBRIS_ROOT, PIPERGO2_ROOT, link_hulls, tray_boxes

        self.executor = executor
        host = executor.host
        cert = host.pipergo2_cert
        self.stats = host.report["pipergo2_native"]
        self.central = self.stats.get("mode") == "central_beams"
        self.hulls = link_hulls(host.stage, host.stage.GetPrimAtPath(PIPERGO2_ROOT))
        expected = cert["templates"]["tucked_links"] if self.central else cert["tucked_body_count"]
        if len(self.hulls) != expected or not (self.feet | self.calves) <= self.hulls.keys():
            raise ValueError("PiperGo2 audit hull inventory differs from its certificate")
        self.links = [(name, host.pipergo2_ctrl.links[name], pts, _convex_object(pts, faces))
                      for name, (pts, faces, _) in self.hulls.items()]
        graph = executor.obstacles
        ground = set(executor.flow.cert["input_geometry"]["support_surfaces"])
        sheets = set(graph["floor_decals"]) | set(graph["wheel_floor_sheets"])
        if self.central:
            self.manifest = cert["incident_manifest"]
            floor_paint = _floor_paint_decals(graph["rows"], graph["boxes"], self.manifest["floor_z_m"])
            floor_paint = {i for i in floor_paint - sheets if graph["rows"][i]["prim"] not in ground}
            sheets.update(floor_paint)
            self.stats["excluded_floor_paint_decals"] = sorted(graph["rows"][i]["prim"] for i in floor_paint)
        self.factory_ids = np.array([i for i, row in enumerate(graph["rows"])
            if i not in sheets and row["prim"] not in ground
            and not row["prim"].startswith((PIPERGO2_ROOT + "/", DEBRIS_ROOT + "/", "/World/R1Pro/"))], dtype=int)
        self.paths = [graph["rows"][i]["prim"] for i in self.factory_ids]
        self.objects = [graph["shapes"][i] for i in self.factory_ids]
        self.r1_links = []
        for name, (pts, faces, _) in executor.hulls.items():
            self.r1_links.append((len(self.objects), executor.links.index(name), pts))
            self.objects.append(_convex_object(pts, faces))
            self.paths.append("/World/R1Pro/" + name)
        tray_bounds = {}
        self.basket_start = len(self.objects)
        if self.central:
            import pipergo2_central_geometry as geometry
            self.piper_paths = [PIPERGO2_ROOT + "/" + name for name, *_ in self.links]
            self.parts = self.manifest["parts"]
            self.beams = [geometry._beam_hull(host.stage, part) for part in self.parts]
            colliders = ((f"bins/{basket}/colliders/{name}", dims, np.array([*xy, self.manifest["floor_z_m"]]) + pos)
                         for basket, xy in self.manifest["basket_centers_xy"].items()
                         for name, dims, pos in geometry.basket_boxes())
            from screen_single_robot_noreverse import LOAD
            groups = {"aliengo": {"e2e_logistics:aliengo"},
                      "t1_quanta_assembly": {"e2e_logistics:quanta_assembly"},
                      "zm_cart": LOAD | {"e2e_logistics:zm_robot", "owned_cart_display"}}
            self.actor_indices = {actor: np.array([i for i, k in enumerate(self.factory_ids)
                if graph["rows"][k].get("object") in kinds], dtype=int) for actor, kinds in groups.items()}
            self.actor_indices["r1pro"] = np.array([i for i, _, _ in self.r1_links], dtype=int)
            self.actor_indices[PIPERGO2] = np.array([], dtype=int)
            self.central_patrol = None
            # The shared transport checker publishes shapes every 12 ticks.
            # Between those samples update moving geometry from its live monitor.
            poses = executor.flow.guard.monitor.current_poses()
            self.moving = [(i, graph["rows"][k]) for i, k in enumerate(self.factory_ids)
                           if graph["rows"][k]["body"] in poses]
            self.traffic = np.array([i for i, _ in self.moving] + [i for i, _, _ in self.r1_links], dtype=int)
            self.stats.update(basket_colliders=0, intentional_contacts=0,
                              maximum_intentional_basket_floor_impact_m=0.)
        else:
            self.parts = cert["scattered_parts"]
            colliders = (("tray/" + name, dims, center) for name, dims, center in tray_boxes(cert["recovery_tray"]))
        for name, dims, center in colliders:
            half = np.array(dims) / 2
            tray_bounds[len(self.objects)] = [center - half, center + half]
            self.objects.append(fcl.CollisionObject(fcl.Box(*dims), fcl.Transform(np.array(center))))
            self.paths.append(DEBRIS_ROOT + "/" + name)
        self.part_start = len(self.objects)
        if self.central:
            self.stats["basket_colliders"] = self.part_start - self.basket_start
            if self.stats["basket_colliders"] != cert["assets"]["static_colliders"] or not len(self.actor_indices["aliengo"]):
                raise RuntimeError("Incomplete central audit geometry")
        for i, part in enumerate(self.parts):
            if self.central:
                beam = self.beams[i]
                self.objects.append(_convex_object(beam.points, beam.triangles))
                self.paths.append(beam.path)
            else:
                self.objects.append(fcl.CollisionObject(fcl.Box(*([part["size_m"]]*3))))
                self.paths.append(DEBRIS_ROOT + "/" + part["name"])
        self.boxes = np.empty((len(self.objects), 2, 3))
        for index, box in tray_bounds.items():
            self.boxes[index] = box
        self.stats.update(clearance_trace="pipergo2_clearance.jsonl", audited_links=list(self.hulls),
                          sample_interval_steps=1 if self.central else 12)
        self.stream = (executor.flow.out / self.stats["clearance_trace"]).open("x", buffering=1)
        self.inspection = None
        self.active_part = None

    def close(self):
        self.executor.clock._after.pop("pipergo2_measured_clearance", None)
        self.stream.close()

    def _refresh_obstacles(self):
        import fcl
        from scipy.spatial.transform import Rotation
        executor = self.executor
        self.boxes[:len(self.factory_ids)] = executor.obstacles["boxes"][self.factory_ids]
        if self.central and executor.step % 12:
            graph = executor.obstacles
            poses = executor.flow.guard.monitor.current_poses()
            for i, row in self.moving:
                world = np.asarray(poses[row["body"]])
                self.objects[i].setTransform(fcl.Transform(world[:3, :3], world[:3, 3]))
                self.boxes[i] = graph["bounds"](row, world)
        r1 = executor.transforms()
        for i, link, pts in self.r1_links:
            rot, pos = r1[link, :3, :3], r1[link, :3, 3]
            self.objects[i].setTransform(fcl.Transform(rot, pos))
            self.boxes[i] = _bounds(pts, rot, pos)
        poses = executor.host.pipergo2_debris_view.get_link_transforms()[0]
        for j, (pose, part) in enumerate(zip(poses, self.parts, strict=True)):
            i = self.part_start + j
            rot = Rotation.from_quat(pose[3:]).as_matrix()
            self.objects[i].setTransform(fcl.Transform(rot, pose[:3]))
            if self.central:
                self.boxes[i] = _bounds(self.beams[j].points, rot, pose[:3])
            else:
                half = np.abs(rot).sum(axis=1) * part["size_m"] / 2
                self.boxes[i] = [pose[:3] - half, pose[:3] + half]

    def sight_geometry(self):
        """Add the separately audited arm and body to the live occlusion scene."""
        import fcl
        from scipy.spatial.transform import Rotation
        view = self.executor.host.pipergo2_view
        poses = np.asarray(view._physics_view.get_link_transforms())[0]
        rotations = Rotation.from_quat(poses[:, 3:]).as_matrix()
        boxes, objects = [], list(self.objects)
        for _, index, vertices, shape in self.links:
            rot, pos = rotations[index], poses[index, :3]
            shape.setTransform(fcl.Transform(rot, pos))
            boxes.append(_bounds(vertices, rot, pos))
            objects.append(shape)
        return np.concatenate((self.boxes, boxes)), objects

    def _central_contacts(self, ctrl, contacts):
        """Check free and carried loads too. Allow only contact on the assigned support."""
        self.active_part = None
        self.allowed_walls = set()
        # Fixed against fixed is invariant after reset. Check every moving actor
        # against the floors and rims throughout patrol, logistics and assembly.
        ids = self.traffic if self.executor.step else np.arange(self.basket_start)
        boxes = self.boxes[ids]
        for basket in range(self.basket_start, self.part_start):
            for actor in ids[_near(self.boxes[basket], boxes, 0.)]:
                _, depth = _clearance(self.objects[basket], self.objects[actor])
                if depth:
                    contacts.append(dict(link=self.paths[basket], obstacle=self.paths[actor], depth_m=depth))
        for j, part in enumerate(self.parts):
            i = self.part_start + j
            phase = ctrl.phase.removeprefix(part["name"] + "/")
            if phase != ctrl.phase and phase in ("grasp", "lift", "carry_walk", "basket_align", "basket_release", "retract"):
                self.active_part = j
            basket = "/bins/" + part["basket"] + "/colliders/"
            for other in _near(self.boxes[i], self.boxes, .0):
                if other == i:
                    continue
                _, depth = _clearance(self.objects[i], self.objects[other])
                if not depth:
                    continue
                if self.paths[other].endswith(basket + "floor"):
                    recovered = self.stats.get("debris_clearing", {}).get("passed")
                    if recovered or self.central_patrol is not None:
                        # Previously established resting support. Continue the
                        # penetration audit without grading placement again.
                        if recovered and depth <= .001:
                            self.stats["intentional_contacts"] += 1
                        else:
                            contacts.append(dict(link=part["name"], obstacle=self.paths[other], depth_m=depth))
                        continue
                    placement = ctrl.placement(j)
                    settled_support = placement["inside_destination_basket"] and placement["settled"]
                    # Bound transient compression to half the certified 10 mm floor plate.
                    release_impact = (j == self.active_part and phase in ("basket_release", "retract")
                                      and min(placement["basket_clearance_xy_m"]) > 0.
                                      and placement["rim_clearance_m"] > 0.
                                      and placement["floor_gap_m"] >= -.005 and depth <= .005)
                    if settled_support or release_impact:
                        self.stats["intentional_contacts"] += 1
                        self.stats["maximum_intentional_basket_floor_impact_m"] = max(
                            float(self.stats.get("maximum_intentional_basket_floor_impact_m", 0.0)),
                            float(depth),
                        )
                        continue
                contacts.append(dict(link=part["name"], obstacle=self.paths[other], depth_m=depth))
            if self.active_part == j and phase in ("basket_align", "basket_release"):
                placement = ctrl.placement(j)
                if placement["drop_error_xy_m"] < .05 and min(placement["basket_clearance_xy_m"]) > 0.:
                    self.allowed_walls = {k for k in range(self.basket_start, self.part_start)
                                          if basket in self.paths[k] and not self.paths[k].endswith("/floor")}

    def _patrol_clearance(self, piper_bounds, poses, rotations):
        """One shared-tick audit for the selected actor, including the loaded cart deck."""
        import fcl
        record = self.central_patrol
        if record is None:
            return
        actor = record["agent_id"]
        stopped = (record["phase"] == "discovery" and record["phase_spans"]
                   and record["phase_spans"][-1]["phase"] == "inspection_stop")
        indices = self.actor_indices[actor]
        piper = actor == PIPERGO2
        bounds = piper_bounds if piper else self.boxes[indices]
        if not len(bounds):
            raise RuntimeError("No live patrol geometry")
        cap = .25 if stopped else .10
        nearby = _near([bounds[:, 0].min(0), bounds[:, 1].max(0)], self.boxes, cap)
        others = np.setdiff1d(nearby, indices, assume_unique=True)
        closest, stop_gap = cap, cap
        closest_pair = stop_pair = None

        def piper_link(k):
            _, index, _, shape = self.links[k]
            shape.setTransform(fcl.Transform(rotations[index], poses[index, :3]))
            return shape

        for i, box in enumerate(bounds):
            near = others[_near(box, self.boxes[others], cap)]
            if len(near):
                shape = piper_link(i) if piper else self.objects[indices[i]]
                actor_prim = self.piper_paths[i] if piper else self.paths[indices[i]]
                for k in near:
                    distance = _clearance(shape, self.objects[k])[0]
                    if distance < closest:
                        closest = distance
                        closest_pair = (actor_prim, self.paths[k])
                    if k >= self.part_start and distance < stop_gap:
                        stop_gap = distance
                        stop_pair = (actor_prim, self.paths[k])
            if not piper:
                for k in _near(box, piper_bounds, closest):
                    distance = _clearance(self.objects[indices[i]], piper_link(k))[0]
                    if distance < closest:
                        closest = distance
                        closest_pair = (self.paths[indices[i]], self.piper_paths[k])
        record["fcl_samples"] += 1
        record["minimum_clearance_m"] = min(record["minimum_clearance_m"], closest)
        if stopped:
            record["stop_clearance_m"] = min(record.get("stop_clearance_m", cap), stop_gap)
        if closest < .080 or (stopped and stop_gap < .200):
            record["closest_pair"] = closest_pair
            detail = f"closest_pair={closest_pair}, clearance_m={closest:.6f}"
            if stopped and stop_gap < .200:
                record["stop_pair"] = stop_pair
                detail += f", stop_pair={stop_pair}, stop_clearance_m={stop_gap:.6f}"
            raise RuntimeError(f"Central patrol clearance failed for {actor} at {self.executor.step} ({detail})")

    def step(self):
        import fcl
        from scipy.spatial.transform import Rotation
        from pre_assembly_geometry import inactive_deck_collider

        e = self.executor
        if e.step % self.stats["sample_interval_steps"]:
            return
        self._refresh_obstacles()
        ctrl = e.host.pipergo2_ctrl
        poses = np.asarray(e.host.pipergo2_view._physics_view.get_link_transforms())[0]
        if not np.isfinite(poses).all() or not np.isfinite(self.boxes).all():
            raise RuntimeError("Nonfinite PiperGo2 audit geometry")
        rotations = Rotation.from_quat(poses[:, 3:]).as_matrix()
        bounds = np.array([_bounds(pts, rotations[idx], poses[idx, :3]) for _, idx, pts, _ in self.links])
        nearby = _near([bounds[:, 0].min(axis=0), bounds[:, 1].max(axis=0)], self.boxes)
        closest, deepest = .10, 0.
        foot_z = math.inf
        calf_min = body_arm_min = (math.inf, "")
        contacts = []
        if self.central:
            if ctrl.forward_speed < 0.:
                ctrl.stats["walking_reverse_commands"] += 1
                raise RuntimeError("Reverse PiperGo2 walk")
            if getattr(e, "discovery_hold", None):
                error = math.dist(e.clock.measure("aliengo")[0][:2], (3.85, -1.06))
                self.stats["maximum_dog_wait_error_m"] = max(self.stats.get("maximum_dog_wait_error_m", 0.), error)
                if error > .12:
                    raise RuntimeError("Aliengo left the waiting bay during recovery")
            self._patrol_clearance(bounds, poses, rotations)
            self._central_contacts(ctrl, contacts)
            deepest = max((c["depth_m"] for c in contacts), default=0.)
        for (name, idx, _, shape), box in zip(self.links, bounds):
            z = float(box[0, 2])
            if name in self.feet:
                foot_z = min(foot_z, z)
            elif name in self.calves:
                calf_min = min(calf_min, (z, name))
            else:
                body_arm_min = min(body_arm_min, (z, name))
            near = nearby[_near(box, self.boxes[nearby])]
            if len(near):
                shape.setTransform(fcl.Transform(rotations[idx], poses[idx, :3]))
            for i in near:
                if (i < len(self.factory_ids)
                        and inactive_deck_collider(e.host, e.obstacles["rows"][self.factory_ids[i]])):
                    continue
                if i >= self.part_start and i - self.part_start == self.active_part and name in ("piper_link7", "piper_link8"):
                    continue
                gap, depth = _clearance(shape, self.objects[i])
                if (self.central and i in self.allowed_walls and name in ("piper_link7", "piper_link8")
                        and 0. < depth <= .001):
                    self.stats["intentional_contacts"] += 1
                    continue
                closest, deepest = min(closest, gap), max(deepest, depth)
                if depth:
                    contacts.append(dict(link=name, obstacle=self.paths[i], depth_m=depth))
        calf_z, _ = calf_min
        body_arm_z, lowest_body_arm_link = body_arm_min
        nonfoot_z, lowest_nonfoot_link = min(calf_min, body_arm_min)
        # Preserve raw world Z even where the A42 floor is about 4 mm below zero.
        floor_minima = dict(minimum_foot_floor_z_m=foot_z, minimum_calf_floor_z_m=calf_z,
                            minimum_body_arm_floor_gap_m=body_arm_z, minimum_nonfoot_floor_gap_m=nonfoot_z)
        phase = e.pipergo2_active or "standby"
        sample = dict(physics_step=e.step, phase=phase, controller_phase=ctrl.phase,
                      external_clearance_m_capped_at_0_10=closest, maximum_external_penetration_m=deepest,
                      lowest_nonfoot_link=lowest_nonfoot_link, lowest_body_arm_link=lowest_body_arm_link,
                      contacts=contacts, **floor_minima)
        self.stream.write(encode(sample).decode() + "\n")
        stats = self.stats
        stats["fcl_samples"] += 1
        minima = stats["minimum_clearance_m_capped_at_0_10"]
        minima[phase] = min(minima.get(phase, .10), closest)
        stats["maximum_external_penetration_m"] = max(stats["maximum_external_penetration_m"], deepest)
        for key, z in floor_minima.items():
            stats[key] = min(stats.get(key, z), z)
        stats["maximum_standby_drift_m"] = ctrl.stats["max_standby_drift_m"]
        if deepest > (0. if self.central else .002) or body_arm_z < -.008 or calf_z < -.025:
            stats["failure"] = sample
            raise RuntimeError(f"PiperGo2 clearance gate at tick {e.step}: {sample}")
        patrol = self.inspection
        if patrol is not None:
            patrol["fcl_samples"] += 1
            patrol["minimum_clearance_m"] = min(patrol["minimum_clearance_m"], closest)
            for role, initial in patrol["parked_xy"].items():
                drift = math.dist(e.clock.measure(role)[0][:2], initial)
                patrol["parked_drift_m"][role] = max(patrol["parked_drift_m"][role], drift)
                if drift > .025:
                    raise RuntimeError(f"Parked {role} moved during PiperGo2 patrol")
            if closest < .080:
                raise RuntimeError(f"PiperGo2 patrol clearance below 80 mm at tick {e.step}")


@contextmanager
def _skill(executor, skill):
    record = dict(skill=skill, agent_id=PIPERGO2, physics_step_start=executor.step,
                  source="native_physx_240hz", phase_spans=[], status="running")
    executor.host.report["pipergo2_native"]["skills"].append(record)
    executor.pipergo2_active = skill
    try:
        yield record
        record["status"] = "passed"
        executor.host.pipergo2_ctrl.phase = "standby"
    except Exception as exc:
        record.update(status="failed", error=str(exc))
        raise
    finally:
        record["physics_step_end"] = executor.step
        if record["status"] == "passed":
            executor.pipergo2_active = None


@contextmanager
def _phase(executor, record, name):
    span = dict(phase=name, start=executor.step)
    record["phase_spans"].append(span)
    executor.host.pipergo2_ctrl.phase = name
    try:
        yield
    finally:
        span["end"] = executor.step


def _standby_measurements(ctrl):
    return dict(standby_error_xy_m=math.dist(ctrl.position[:2], ctrl.standby[:2]),
                min_up_dot=ctrl.stats["min_up_dot"], runtime_root_pose_writes=ctrl.stats["runtime_root_pose_writes"],
                runtime_root_velocity_writes=ctrl.stats["runtime_root_velocity_writes"],
                runtime_object_pose_writes=ctrl.stats["runtime_object_pose_writes"],
                object_attachment_created=ctrl.stats["object_attachment_created"])


def _verified_standby(measured):
    return (measured["standby_error_xy_m"] <= .08 and measured["min_up_dot"] >= .80
            and measured["runtime_root_pose_writes"] == measured["runtime_root_velocity_writes"] == 0
            and measured["runtime_object_pose_writes"] == 0 and measured["object_attachment_created"] is False)


def _bilateral_lift(attempt):
    impulses = np.asarray(attempt["finger_impulses_Ns"])
    return (impulses.shape == (2,) and np.isfinite(impulses).all() and np.all(impulses > 0.)
            and math.isfinite(attempt["lift_end_m"]) and attempt["lift_end_m"] >= .040)


def execute_debris_clearing(executor):
    from pipergo2_scene_geometry import PIPERGO2_ROOT
    host, tick = executor.host, executor.clock.step
    ctrl, cert = host.pipergo2_ctrl, host.pipergo2_cert
    native = host.report["pipergo2_native"]
    routes = cert["clearing_route"]
    parts = cert["scattered_parts"]
    details = native["debris_clearing"] = dict(parts=[], passed=False)
    skill = "pipergo2_clear_debris"
    start = executor.step
    try:
        with _skill(executor, skill) as record:
            executor.flow.focus("navigation", skill, actor=PIPERGO2_ROOT)
            with _phase(executor, record, "approach"):
                ctrl.follow_route(routes["approach"], tick)
            with _phase(executor, record, "clear_parts"):
                for index, part in enumerate(parts):
                    if index == 2:
                        ctrl.phase = "between_stances"
                        ctrl.follow_route(routes["between_stances"], tick)
                    executor.pipergo2_audit.active_part = index
                    try:
                        result = ctrl.clear_part(index, part["drop_xy"], tick)
                    finally:
                        executor.pipergo2_audit.active_part = None
                    details["parts"].append(result)
                    if not result["passed"] or not any(_bilateral_lift(a) for a in result["grasp_attempts"]):
                        raise RuntimeError(f"Unverified bilateral lift or placement for {part['name']}")
                    ctrl.fold_arm(tick)
            with _phase(executor, record, "return"):
                ctrl.follow_route(routes["return"], tick)  # Includes endpoint settling and live readback.
            details.update(_standby_measurements(ctrl))
            for i, row in enumerate(details["parts"]):
                final = row["at_mission_end"] = ctrl.placement(i, parts[i]["drop_xy"])
                row["passed"] = (final["inside_recovery_tray"] and final["settled"] and final["drop_error_xy_m"] < .06
                                 and row["runtime_object_pose_writes"] == 0 and row["object_attachment_created"] is False)
            if (len(details["parts"]) != 4 or not all(r["passed"] for r in details["parts"])
                    or not _verified_standby(details)):
                raise RuntimeError("Final debris placement or standby gate failed")
            details["passed"] = executor.scene["corridor_debris_cleared"] = True
    except (ValueError, RuntimeError, TimeoutError) as exc:
        details.update(error=str(exc), **_standby_measurements(ctrl))
        return Receipt(skill, PIPERGO2, "failed", start, executor.step, "native_physx_240hz",
                       dict(corridor_debris_cleared=False, **details), "debris_clearing_not_verified",
                       "散落件清理未通过实测复核，通道保持关闭。")
    feedback = dict(corridor_debris_cleared=True, **_standby_measurements(ctrl),
                    drop_errors_xy_m=[r["at_mission_end"]["drop_error_xy_m"] for r in details["parts"]])
    record["measured_feedback"] = feedback
    return Receipt(skill, PIPERGO2, "passed", start, executor.step, "native_physx_240hz", feedback)


def _inspection_scan(ctrl, tick):
    from pipergo2_scene_geometry import ARM_NAMES
    indices = [ctrl.native.get_dof_index(name) for name in ARM_NAMES]
    readings = []
    for pan in (.55, -.55):
        start = ctrl.arm.copy()
        target = np.array([pan, .55, -.65, .08, .38, -.08])
        for k in range(1, 97):
            u = k / 96
            ctrl.arm = start + (target - start) * (u*u*(3 - 2*u))
            tick()
        ctrl.settle(tick, 36)
        readings.append(np.asarray(ctrl.native.get_joint_positions())[indices].tolist())
    ctrl.fold_arm(tick)
    folded = np.asarray(ctrl.native.get_joint_positions())[indices]
    if (not np.isfinite([*readings, folded]).all() or readings[0][0] - readings[1][0] < .55
            or min(r[4] for r in readings) < .15 or np.max(np.abs(folded)) > .15):
        raise RuntimeError("PiperGo2 inspection scan or refolding missed measured joint targets")
    return dict(joint_names=list(ARM_NAMES), measured_pan_poses_rad=readings, measured_folded_rad=folded.tolist())


def execute_pipergo2_patrol(executor):
    from pipergo2_scene_geometry import PIPERGO2_ROOT
    host, tick = executor.host, executor.clock.step
    ctrl = host.pipergo2_ctrl
    points = host.pipergo2_cert["patrol_route"]["waypoints"]
    # The certified out-and-back route turns around at its northernmost point.
    checkpoint = max(range(len(points)), key=lambda i: points[i][1])
    if not executor.scene["corridor_debris_cleared"] or not 0 < checkpoint < len(points) - 1:
        raise RuntimeError("PiperGo2 patrol needs a cleared corridor and a turnaround checkpoint")
    skill = "pipergo2_inspect_corridor"
    executor.flow.report["actions"][-1].update(label=skill, assigned_agent=PIPERGO2)
    audit = executor.pipergo2_audit
    with _skill(executor, skill) as record:
        patrol = executor.flow.report["opening_inspection"] = dict(agent_id=PIPERGO2, skill=skill,
            operation="corridor_inspection", physics_step_start=executor.step, passed=False, returned_home=False,
            waypoints=[], minimum_clearance_m=.10, clearance_cap_m=.10, fcl_samples=0,
            parked_xy={r: executor.clock.measure(r)[0][:2].tolist() for r in ("zm_robot", "aliengo")},
            parked_drift_m={"zm_robot": 0., "aliengo": 0.})
        audit.inspection = patrol
        try:
            executor.flow.focus("navigation", skill, actor=PIPERGO2_ROOT)
            for phase, route in (("approach", points[:checkpoint+1]), ("return", points[checkpoint:])):
                with _phase(executor, record, phase):
                    if phase == "approach":
                        executor._park_inspection_dog()
                    ctrl.follow_route(dict(waypoints=route), tick)
                    arrival = ctrl.stats["route_arrivals"][-1]
                    patrol["waypoints"].append(dict(target=route[-1], physics_step=executor.step,
                        measured_xy=arrival["measured_xy_yaw"][:2], position_error_m=arrival["xy_error_m"],
                        yaw_error_rad=arrival["yaw_error_rad"]))
                if phase == "approach":
                    with _phase(executor, record, "scan"):
                        patrol.update(checkpoint_reached=True, scan_start_step=executor.step)
                        patrol["arm_scan"] = _inspection_scan(ctrl, tick)
                        patrol["scan_ticks"] = executor.step - patrol["scan_start_step"]
            patrol.update(_standby_measurements(ctrl))
            if not patrol["fcl_samples"] or not _verified_standby(patrol):
                raise RuntimeError("PiperGo2 inspection clearance or standby gate failed")
            patrol.update(passed=True, returned_home=True)
            return patrol
        finally:
            patrol["physics_step_end"] = executor.step
            audit.inspection = None


def _lane_objects(executor):
    from central_perception import intersects_corridor, transform
    ctrl = executor.host.pipergo2_ctrl
    occupied = []
    for i, mesh in enumerate(executor.pipergo2_audit.beams):
        world = transform(ctrl.part_state(i)[0])
        if intersects_corridor(mesh.points @ world[:3, :3].T + world[:3, 3]):
            occupied.append(ctrl.beams[i]["name"])
    return occupied


def _clear_lane(executor):
    occupied = _lane_objects(executor)
    if occupied:
        raise RuntimeError(f"{occupied[0]} remains in the central corridor")


def _standby(executor, actor):
    xy = executor.observe().live_poses[actor]["position_xy"]
    home = executor.host.pipergo2_cert["central_patrollers"][actor]["home"]
    if math.dist(xy, home[:2]) > {"aliengo": .12, PIPERGO2: .08, "t1_quanta_assembly": .045}.get(actor, .015):
        raise RuntimeError("Patroller outside its certified standby")
    return xy


def _prepare_actor(executor, actor):
    """Maintain the physical parked control until the selected actor needs it."""
    _standby(executor, actor)
    hold = getattr(executor, "discovery_hold", None)
    if actor == "aliengo" and hold:
        hold(wake=True)
        executor.flow.audit.restore_parked_controls.remove(hold)
        executor.discovery_hold = None
        executor.archive_parking("aliengo")
    elif actor != "aliengo" and not hold:
        executor._park_inspection_dog()
        executor.discovery_hold = executor.flow.audit.restore_parked_controls[-1]


def run_central_patrol(executor, actor, phase, skill):
    from central_perception import DiscoverySensor, validate_inspections
    from motion_revision import central_route

    host, audit = executor.host, executor.pipergo2_audit
    plan = host.pipergo2_cert["central_patrollers"][actor][phase]
    if not plan["passed"] or executor.scene["corridor_access_owner"] != actor:
        raise RuntimeError("Uncertified or conflicting central patrol")
    if phase == "verification":
        _clear_lane(executor)
    patrols = host.report.setdefault("central_patrols", [])
    record = dict(skill=skill, agent_id=actor, operation="corridor_inspection", phase=phase,
                  patrol_index=len(patrols)+1, status="running", passed=False, source="native_physx_240hz",
                  physics_step_start=executor.step, phase_spans=[], minimum_clearance_m=.10, fcl_samples=0,
                  camera_evidence={}, captures=[], vlm_inspections=[])
    patrols.append(record)
    key = "central_discovery" if phase == "discovery" else "opening_inspection"
    host.report[key] = record
    audit.central_patrol = record
    try:
        _prepare_actor(executor, actor)
        sensor = DiscoverySensor(executor, record["camera_evidence"], actor)
        root = str(sensor.view._physics_view.link_paths[0][list(sensor.view.body_names).index(sensor.camera["link"])])
        executor.flow.focus("navigation", skill, actor=root.rsplit("/", 1)[0])
        observed = central_route(executor, record, sensor, plan)
        validate_inspections(record, offline=host.report["r1pro_rsi"]["offline"])
        home = _standby(executor, actor)
        occupied = _lane_objects(executor)
        if (record["fcl_samples"] != executor.step-record["physics_step_start"]
                or record["max_yaw_command_rad_s"] > plan["yaw_rate_limit_rad_s"] + 1e-8
                or len(record["vlm_inspections"]) != len(plan["inspection_indices"])
                or phase == "discovery" and record.get("stop_clearance_m", 0.) < .20):
            raise RuntimeError("Incomplete central patrol coverage")
        vision = next((v for v in record["vlm_inspections"] if v["hazard_detected"]), record["vlm_inspections"][-1])
        if ({o["name"] for o in observed} != set(occupied)
                or vision["corridor_clear"] is not (not occupied)
                or vision["hazard_detected"] is not bool(occupied)
                or (phase == "verification" and occupied)):
            raise RuntimeError("Lane occupancy, onboard visibility and vision do not agree")
        record.update(status="passed", passed=True, returned_home=True, final_xy=home,
                      patrol_outcome="blocked" if occupied else "clear", detected_debris=observed,
                      lane_clear=not occupied, corridor_clear=vision["corridor_clear"],
                      vlm_inspection=vision, observed_summary=vision["observed_summary"],
                      vlm_image_path=vision["image_path"])
        return record
    except Exception as exc:
        record.update(status="failed", error=str(exc))
        raise
    finally:
        audit.central_patrol = None
        record["physics_step_end"] = executor.step


def patrol_feedback(record):
    return {k: record[k] for k in ("agent_id", "skill", "patrol_outcome", "detected_debris", "returned_home",
            "final_xy", "minimum_clearance_m", "walking_reverse_commands", "lane_clear", "corridor_clear",
            "vlm_inspection", "vlm_inspections", "observed_summary", "vlm_image_path", "captures", "scan_stops")}


def execute_central_discovery_patrol(executor, actor):
    skill, start = f"{actor}_discover_corridor", executor.step
    try:
        record = run_central_patrol(executor, actor, "discovery", skill)
    except (RuntimeError, ValueError, TimeoutError) as exc:
        return Receipt(skill, actor, "failed", start, executor.step, "native_physx_240hz",
                       dict(error=str(exc)), "discovery_unverified", "中央通道巡检未通过实测复核，暂不放行。")
    return Receipt(skill, actor, "passed", start, executor.step, record["source"], patrol_feedback(record))


def verify_central_corridor(executor, *, require_patrol=True):
    """Release requires a completed out-and-back patrol and independent clear observations."""
    from central_perception import validate_inspections
    _clear_lane(executor)
    if not require_patrol:
        return dict(remaining_debris=[], lane_clear=True)
    actor = executor.scene["corridor_access_owner"]
    inspection = executor.host.report["opening_inspection"]
    plan = executor.host.pipergo2_cert["central_patrollers"][actor]["verification"]
    views = inspection.get("vlm_inspections", [])
    if (inspection.get("agent_id") != actor or inspection.get("phase") != "verification"
            or not inspection.get("passed") or not inspection.get("returned_home")
            or inspection.get("walking_reverse_commands") != 0
            or inspection.get("planned_route") != plan["waypoints"]
            or [r["target"] for r in inspection.get("waypoints", [])] != plan["waypoints"][1:]
            or inspection.get("physics_step_end") != executor.step
            or [stop.get("target") for stop in inspection.get("scan_stops", [])]
                != [plan["waypoints"][i] for i in plan["inspection_indices"]]
            or len(views) != len(plan["inspection_indices"])
            or inspection.get("vlm_inspection") != views[-1]
            or any(v.get("corridor_clear") is not True or v.get("hazard_detected") is not False for v in views)
            or inspection.get("corridor_clear") is not True or inspection.get("lane_clear") is not True):
        raise RuntimeError("Independent corridor verification did not confirm clear passage")
    validate_inspections(inspection, offline=executor.host.report["r1pro_rsi"]["offline"])
    _standby(executor, actor)
    inspection.update(remaining_debris=[], verified_step=executor.step)
    return dict(corridor_clear=True, lane_clear=True, remaining_debris=[], returned_home=True,
                vlm_inspection=views[-1], observed_summary=views[-1]["observed_summary"],
                vlm_image_path=views[-1]["image_path"])


def central_mission_failures(measurements, manifest):
    """Report every failed mission gate using the measured field and expected part name."""
    import pipergo2_central_controller as central
    import pipergo2_central_geometry as geometry
    from verify_pipergo2_central_240hz import COUNTERS

    failures = []

    def check(fields, prefix="", **gates):
        for key, valid in gates.items():
            try:
                passed = valid(fields[key])
            except (KeyError, IndexError, TypeError, ValueError):
                # Missing or malformed evidence fails its own gate.
                passed = False
            if not passed:
                failures.append(prefix + key)

    def roll_in_range(angles):
        return len(angles) == 2 and all(abs(angle) < 12. for angle in angles)

    def bilateral(impulses):
        return len(impulses) == 2 and all(impulse > 0. for impulse in impulses)

    def tcp_z_error_mm(xyz, target_z):
        # Subtract in millimetres so .060 m versus .055 m stays exactly at the 5 mm limit.
        return abs(1000. * xyz[2] - 1000. * target_z)

    steps = measurements.get("total_physics_steps")
    check(measurements,
          gate=lambda mode: mode == "mission",
          physics_hz=lambda hz: hz == 240,
          physics_dt_s=lambda dt: math.isclose(dt, 1/240, rel_tol=1e-6),
          floor_z_m=lambda z: z == geometry.FLOOR_Z_M,
          arm_mass_scale=lambda scale: scale == 1.,
          authored_mass_kg=lambda mass: math.isclose(mass, 19.989, abs_tol=.001),
          physx_mass_kg=lambda mass: math.isclose(mass, 20.989, abs_tol=.001),
          gpu_dynamics_enabled=lambda enabled: enabled is False,
          object_attachment_created=lambda created: created is False,
          runtime_write_events=lambda events: events == [],
          total_physics_steps=lambda n: n > 0,
          control_calls=lambda n: n == steps,
          physx_step_index_delta=lambda n: n == steps,
          min_up_dot=lambda dot: dot > .9,
          min_base_z_m=lambda z: z > .16,
          jaw_max_force_N=lambda forces: forces == [40., 40.],
          pick_roll_deg_range=roll_in_range,
          carry_roll_deg_range=roll_in_range,
          grasp_pitch_deg_range=lambda angles: 5. < angles[0] <= angles[1] < 11.,
          max_loaded_walk_m_s=lambda speed: speed <= central.LOADED_STALL_CAP,
          max_loaded_yaw_rad_s=lambda rate: rate <= central.LOADED_TURN_CAP,
          standby_error_xy_m=lambda error: error <= .07,
          standby_error_yaw_rad=lambda error: error <= .10,
          maximum_external_penetration_m=lambda depth: depth == 0.)
    for key in (*COUNTERS, "walking_reverse_commands"):
        if measurements.get(key) != 0:
            failures.append(key)

    parts = manifest["parts"]
    rows = measurements.get("parts")
    if not isinstance(rows, list) or len(rows) != len(parts):
        failures.append("parts")
        return failures
    for part, row in zip(parts, rows, strict=True):
        prefix = f"{part['name']}:"
        attempts = row.get("grasp_attempts") if isinstance(row, dict) else None
        if not isinstance(attempts, list) or not attempts or not isinstance(attempts[-1], dict):
            failures.append(prefix + "grasp_attempts")
            continue
        attempt = attempts[-1]
        check(row, prefix,
              passed=lambda passed: passed is True,
              name=lambda name: name == part["name"],
              beam_id=lambda beam: beam == part["beam_id"],
              destination_basket=lambda basket: basket == part["basket"],
              attempts=lambda n: 1 <= len(attempts) == n <= 1 + central.MAX_RETRIES,
              measured_lift_m=lambda lift: lift >= .040,
              bilateral_finger_impulses_Ns=bilateral,
              carry_finger_impulses_Ns=bilateral,
              carry_duration_s=lambda duration: duration == attempt["carry_ticks"] / central.HZ,
              max_carry_tcp_slip_m=lambda slip: slip < .01,
              max_carry_angle_slip_deg=lambda angle: angle < 5.,
              carry_distance_m=lambda distance: distance > 0.,
              inside_destination_basket=lambda inside: inside is True,
              settled=lambda settled: settled is True,
              final_speed_m_s=lambda speed: speed < .02,
              drop_error_xy_m=lambda error: error < .05)
        # The shared-clock approach adds 40 mm arrival tolerance and pivot settling to the .420–.440 m stance.
        check(attempt, prefix,
              standoff_m=lambda distance: .380 <= distance <= .490,
              grasp_pitch_deg=lambda pitch: 7. <= pitch <= 9.,
              grasp_tcp_xyz=lambda xyz: tcp_z_error_mm(xyz, geometry.ARCH[0][1]) < 3.,
              carry_ticks=lambda ticks: ticks > 0,
              bilateral_contact_ticks=lambda ticks: ticks == attempt["carry_ticks"],
              walk_ticks=lambda ticks: ticks > 0,
              release_pitch_deg=lambda pitch: 7. <= pitch <= 9.,
              release_tcp_xyz=lambda xyz: tcp_z_error_mm(xyz, geometry.DROP[1]) < 5.)
        jaw_error = attempt.get("jaw_axis_error_deg", 0.)
        if not isinstance(jaw_error, (int, float)) or not abs(jaw_error) < 5.:
            failures.append(prefix + "jaw_axis_error_deg")
    return failures


def execute_central_beam_clearing(executor):
    """Run the unmodified central mission with exactly one shared-clock tick per advance."""
    from composable_scheduler import verified_baskets
    from pipergo2_scene_geometry import PIPERGO2_ROOT

    host, clock = executor.host, executor.clock
    ctrl = host.pipergo2_ctrl
    native = host.report["pipergo2_native"]
    skill, start = "pipergo2_clear_central_beams", executor.step
    details = native["debris_clearing"] = dict(passed=False, parts=ctrl.stats["parts"])
    try:
        with _skill(executor, skill) as record:
            _standby(executor, executor.scene["discovery_patroller"])
            seen = {item["name"] for item in executor.scene["detected_debris"]}
            indices = [i for i, part in enumerate(ctrl.beams) if part["name"] in seen]
            if len(indices) != len(ctrl.beams) or len(seen) != len(indices):
                raise RuntimeError("Incomplete observed manifest for the certified recovery route")
            executor.flow.focus("navigation", skill, actor=PIPERGO2_ROOT)
            first_span = len(ctrl.stats["phase_spans"])
            try:
                ctrl.execute(clock.step, observed_indices=indices)
            finally:
                record["phase_spans"] = [dict(s) for s in ctrl.stats["phase_spans"][first_span:]]
            host.pipergo2_runtime_audit.check()
            details.update(_standby_measurements(ctrl),
                           runtime_joint_state_writes=ctrl.stats["runtime_joint_state_writes"],
                           runtime_object_velocity_writes=ctrl.stats["runtime_object_velocity_writes"],
                           walking_reverse_commands=ctrl.stats["walking_reverse_commands"])
            details["standby_error_yaw_rad"] = abs(math.remainder(ctrl.yaw - ctrl.standby[2], math.tau))
            measurements = {**native, **ctrl.stats, **details, "gate": "mission", "physics_hz": native["hz"],
                "floor_z_m": ctrl.manifest["floor_z_m"], "total_physics_steps": executor.step,
                "maximum_external_penetration_m": native["maximum_external_penetration_m"],
                "physx_step_index_delta": int(clock.world.current_time_step_index) - native["initial_step_index"]}
            failures = central_mission_failures(measurements, ctrl.manifest)
            if not verified_baskets(details["parts"]):
                failures.append("verified_baskets")
            if not ctrl.in_standby:
                failures.append("in_standby")
            if not native["fcl_samples"]:
                failures.append("fcl_samples")
            if failures:
                raise RuntimeError(f"Central controller missed measured mission gate(s): {', '.join(failures)}")
            _clear_lane(executor)
            details.update(passed=True, returned_home=True, corridor_debris_cleared=True)
            record["measured_feedback"] = details
    except (ValueError, RuntimeError, TimeoutError) as exc:
        details.update(error=str(exc), corridor_debris_cleared=False)
        return Receipt(skill, PIPERGO2, "failed", start, executor.step, "native_physx_240hz", details,
                       "central_beams_unverified", "梁件入筐或归位未通过复核，暂不放行。")
    return Receipt(skill, PIPERGO2, "passed", start, executor.step, "native_physx_240hz", details)
