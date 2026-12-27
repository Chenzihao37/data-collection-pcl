"""Offline Gate 1 screen against the registered R15 scene and measured link poses.

Lengths are metres, headings are world +X towards +Y, transforms act on columns.
No simulator modules are imported. A failed geometry gate is a valid certificate
and yields process status 2. Distances of contacting meshes are reported as zero.
"""
import hashlib
import json
import math
import os
import sys
from collections import Counter
from pathlib import Path

import fcl
import numpy as np
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation

from compact_geometry07 import load_geometry
from floor_decals import floor_decal_indices
from wheel_floor_support07f import floor_sheet_indices

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "local/baseline/runs/R15_full_20261116_01"
PORT = Path("/home/user/work/_t1_assembly_porting_20261027")
ROUTE = PORT / "end_to_end/transport_working/output/geometry/routes05/route_certificate.json"
CELL = PORT / "evidence/direct_table_clearance02/factory_environment_geometry.json"
NAV = "/World/T1NativeNavigation/"
ASSEMBLY = "/World/T1QuantaAssembly/base_link/base_link"
CARRIER = "/World/T1Task/A42Carrier"
DECK = "/World/T1Task/A42CartDeck"
PARTS = {"fabrica_beam_" + str(i) for i in (0, 1, 2, 3, 6)}
LOAD = PARTS | {"carrier_hardware", "optical_board", "fabrica_fixture"}
NORTH = math.pi / 2
SOUTH = -NORTH
X = 1.48
START = -4.65
END = 5.65
RADIUS = .65
TRACK = .015
H_LO, H_HI = .02, 1.50
WORK_X = -.36000005125999435
CERT = ROOT / "evidence/gate1_geometry_certificate.json"


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def se2(x, y, yaw):
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([[c, -s, 0., x], [s, c, 0., y], [0., 0., 1., 0.], [0., 0., 0., 1.]])


def horizontal(m):
    return se2(*m[:2, 3], math.atan2(m[1, 0], m[0, 0]))


def frame_poses(frame):
    result = {k: np.array(v) for k, v in frame["prop_world_matrix4x4"].items()}
    for path, vec in frame["body_world_pose7_xyzw"].items():
        m = np.eye(4)
        m[:3, :3] = Rotation.from_quat(vec[3:]).as_matrix()
        m[:3, 3] = vec[:3]
        result[path] = m
    return result


def mesh_shape(points, triangles):
    model = fcl.BVHModel()
    model.beginModel(len(triangles), len(points))
    model.addSubModel(np.ascontiguousarray(points), np.ascontiguousarray(triangles, dtype=np.int32))
    model.endModel()
    return model


def transform(m):
    return fcl.Transform(m[:3, :3], m[:3, 3])


class Mesh:
    def __init__(self, row):
        self.path = row["prim"]
        self.body = row["body"]
        self.rest = np.array(row["body_rest"])
        self.kind = row.get("object") or row["group"]
        self.points = row["points"]
        self.triangles = row["triangles"]
        self.analytic = row.get("analytic_primitive")
        self.geometry = None
        lo, hi = self.points.min(0), self.points.max(0)
        if self.analytic:
            radius, height = self.analytic["radius"], self.analytic["height"]
            lo, hi = -np.array([radius, radius, height/2]), np.array([radius, radius, height/2])
        self.center, self.extent = (lo + hi) / 2, (hi - lo) / 2

    def object(self, m):
        if self.geometry is None:
            if self.analytic:
                self.geometry = fcl.Cylinder(self.analytic["radius"], self.analytic["height"])
            else:
                self.geometry = mesh_shape(self.points, self.triangles)
        return fcl.CollisionObject(self.geometry, transform(m))


class Group:
    """A set of component meshes at specified rigid poses, with lazy FCL objects."""
    def __init__(self, meshes, matrices):
        self.meshes = meshes
        self.m = np.asarray(matrices)
        c = np.asarray([r.center for r in meshes])
        e = np.asarray([r.extent for r in meshes])
        center = (self.m[:, :3, :3] @ c[:, :, None])[:, :, 0] + self.m[:, :3, 3]
        extent = (abs(self.m[:, :3, :3]) @ e[:, :, None])[:, :, 0]
        self.lo, self.hi = center - extent, center + extent
        self.objects = {}

    def moved(self, matrix):
        return Group(self.meshes, matrix @ self.m)

    def subset(self, predicate):
        indices = [i for i, r in enumerate(self.meshes) if predicate(r)]
        return Group([self.meshes[i] for i in indices], self.m[indices])

    def at(self, i):
        if i not in self.objects:
            self.objects[i] = self.meshes[i].object(self.m[i])
        return self.objects[i]


def combine(*groups):
    return Group([m for g in groups for m in g.meshes], np.concatenate([g.m for g in groups]))


def measured(meshes, poses, *, stationary=False):
    if stationary:
        return Group(meshes, [poses.get(m.body, m.rest) for m in meshes])
    return Group(meshes, [poses[m.body] for m in meshes])


def partition_static(rows):
    """Spatially index long factory meshes without changing any triangle or pose."""
    result = []
    for mesh in rows:
        if mesh.analytic or mesh.kind != "factory_environment" or max(mesh.extent[:2]) < 1.5:
            result.append(mesh)
            continue
        buckets = np.floor(mesh.points[mesh.triangles].mean(1) / 1.0).astype(int)
        _, membership = np.unique(buckets, axis=0, return_inverse=True)
        order = np.argsort(membership)
        boundaries = np.flatnonzero(np.diff(membership[order])) + 1
        for batch in np.split(order, boundaries):
            indices, faces = np.unique(mesh.triangles[batch], return_inverse=True)
            result.append(Mesh(dict(prim=mesh.path, body=mesh.body, object=mesh.kind,
                                    body_rest=mesh.rest, points=mesh.points[indices],
                                    triangles=faces.reshape(-1, 3))))
    return result


class Minimum:
    """Maintain the global closest mesh pair, pruning only by distance lower bounds."""
    def __init__(self):
        self.distance = math.inf
        self.hit = None
        self.calls = self.samples = 0

    def check(self, a, b, where, omit=None):
        self.samples += 1
        # Any finite cutoff is only a search window. Expand it until a witness
        # exists or a previous exact witness proves all remaining pairs farther.
        radius = min(self.distance, .30)
        while True:
            coarse = np.maximum(np.maximum(a.lo.min(0)-b.hi, b.lo-a.hi.max(0)), 0.)
            js = np.flatnonzero(np.max(coarse, axis=1) <= radius + 1e-10)
            gap = np.maximum(np.maximum(a.lo[:, None]-b.hi[js], b.lo[js]-a.hi[:, None]), 0.)
            d2 = np.einsum("ijk,ijk->ij", gap, gap)
            ii, jj = np.where(d2 <= (radius+1e-10)**2)
            for k in np.argsort(d2[ii, jj]):
                i, j = int(ii[k]), int(js[jj[k]])
                if d2[i, jj[k]] > self.distance**2:
                    break
                left, right = a.meshes[i], b.meshes[j]
                if omit and omit(left, right):
                    continue
                result = fcl.DistanceResult()
                self.calls += 1
                d = fcl.distance(a.at(i), b.at(j), fcl.DistanceRequest(enable_nearest_points=True), result)
                require(np.isfinite(d), "Nonfinite FCL distance")
                if d <= 1e-9:
                    contact = fcl.CollisionResult()
                    hit = fcl.collide(a.at(i), b.at(j), fcl.CollisionRequest(enable_contact=True), contact)
                else:
                    hit = 0
                d = max(float(d), 0.)
                if d < self.distance or (d == self.distance and hit and not self.hit["intersects"]):
                    self.distance = d
                    self.hit = dict(pair=[left.path, right.path], sample=where, intersects=bool(hit))
                    if hit and contact.contacts:
                        self.hit["contact_point_world_m"] = contact.contacts[0].pos.tolist()
                    elif d > 0.:
                        self.hit["points_world_m"] = [np.asarray(x).tolist() for x in result.nearest_points]
            if self.distance <= radius:
                return
            radius = min(2 * radius, self.distance)
            require(radius < 1e4, "No eligible geometry pair")

    def result(self, margin):
        require(self.hit is not None, "No FCL witness")
        return dict(min_mm=1000*self.distance, required_mm=margin*1000,
                    passed=self.distance+1e-12 >= margin and not self.hit["intersects"],
                    samples=self.samples, distance_queries=self.calls, **self.hit)


def segment(a, b, spacing=.035, angle=math.radians(3)):
    a, b = np.array(a), np.array(b)
    n = max(1, math.ceil(np.linalg.norm(b[:2]-a[:2])/spacing), math.ceil(abs(b[2]-a[2])/angle))
    return [tuple(a+(b-a)*k/n) for k in range(n+1)]


def route_samples(points):
    path = [tuple(points[0])]
    for a, b in zip(points, points[1:]):
        path.extend(segment(a, b)[1:])
    return path


def route_minimum(template, path, obstacles, margin, omit=None, *, refine=False):
    result = Minimum()
    for point in path:
        result.check(template.moved(se2(*point)), obstacles, point, omit)
    extent = np.maximum(abs(template.lo[:,:2]),abs(template.hi[:,:2]))
    radius = float(np.linalg.norm(extent,axis=1).max())
    # Bound displacement from a point on the continuous leg to its nearest
    # sample for every triangle, using translation plus the rotation chord.
    while True:
        delta = np.diff(np.array(path),axis=0)
        error = float(np.max(np.linalg.norm(delta[:,:2],axis=1)/2+2*radius*np.sin(abs(delta[:,2])/4)))
        bound = result.distance-error
        if not refine or bound >= margin or result.distance <= margin or error < .0005:
            break
        refined = [path[0]]
        for a,b in zip(path,path[1:]):
            mid = tuple((np.array(a)+b)/2)
            result.check(template.moved(se2(*mid)), obstacles, mid, omit)
            refined.extend((mid,b))
        path = refined
    row = result.result(margin)
    row.update(rigid_continuous_lower_bound_mm=1000*bound, sampling_allowance_mm=1000*error)
    return row


def triangle_slab(vertices, faces):
    """Clip triangles to the actual cart height interval before horizontal distance."""
    t = vertices[faces]
    low, high = t[:, :, 2].min(1), t[:, :, 2].max(1)
    inside = (low >= H_LO) & (high <= H_HI)
    chunks = [t[inside]]
    for triangle in t[(~inside) & (high >= H_LO) & (low <= H_HI)]:
        poly = list(triangle)
        for z, sign in ((H_LO, 1.), (H_HI, -1.)):
            out = []
            for a, b in zip(poly, poly[1:]+poly[:1]):
                ia, ib = sign*(a[2]-z) >= 0, sign*(b[2]-z) >= 0
                if ia:
                    out.append(a)
                if ia != ib:
                    out.append(a+(b-a)*((z-a[2])/(b[2]-a[2])))
            poly = out
        if len(poly) >= 3:
            chunks.append(np.array([[poly[0], poly[k], poly[k+1]] for k in range(1, len(poly)-1)]))
    return np.concatenate(chunks).reshape(-1, 3)


class CartCorridor:
    def __init__(self, environment):
        self.env = environment
        self.clipped = {}

    def slab_object(self, i):
        if i not in self.clipped:
            mesh, m = self.env.meshes[i], self.env.m[i]
            if self.env.lo[i, 2] >= H_LO and self.env.hi[i, 2] <= H_HI:
                obj = self.env.at(i)
            elif mesh.analytic:
                require(np.allclose(abs(m[:3, 2]), [0, 0, 1]), "Tilted analytic slab intersection")
                lo, hi = max(self.env.lo[i, 2], H_LO), min(self.env.hi[i, 2], H_HI)
                obj = fcl.CollisionObject(fcl.Cylinder(mesh.analytic["radius"], hi-lo),
                                          fcl.Transform(np.array([*m[:2, 3], (hi+lo)/2])))
            else:
                vertices = mesh.points @ m[:3, :3].T + m[:3, 3]
                clipped = triangle_slab(vertices, mesh.triangles)
                obj = None
                if len(clipped):
                    obj = fcl.CollisionObject(mesh_shape(clipped, np.arange(len(clipped)).reshape(-1, 3)))
            self.clipped[i] = obj
        return self.clipped[i]

    def check(self, start, stop, only=None):
        require(start < stop, "Cart path must advance north")
        # The Minkowski sum of this tracking strip with a horizontal radius-R
        # disk is the complete continuous swept footprint including both ends.
        strip_tf = fcl.Transform(np.array([X, (start+stop)/2, (H_HI+H_LO)/2]))
        strip = fcl.CollisionObject(fcl.Box(2*TRACK, stop-start, H_HI-H_LO+.002), strip_tf)
        lo, hi = [X-TRACK, start, H_LO], [X+TRACK, stop, H_HI]
        gap = np.maximum(np.maximum(lo-self.env.hi, self.env.lo-hi), 0.)
        lower = np.linalg.norm(gap[:, :2], axis=1)
        best, witness, calls = math.inf, None, 0
        for i in np.argsort(lower):
            if lower[i] > best:
                break
            mesh = self.env.meshes[i]
            if only and only not in mesh.path:
                continue
            if gap[i, 2] > 0:
                continue
            obj = self.slab_object(i)
            if obj is None:
                continue
            res = fcl.DistanceResult()
            calls += 1
            d = max(0., fcl.distance(strip, obj, fcl.DistanceRequest(enable_nearest_points=True), res))
            if d < best:
                best = d
                a, b = (np.asarray(v) for v in res.nearest_points)
                # libFCL can swap the witness order in primitive/BVH dispatch.
                def off_strip(p):
                    return np.linalg.norm(p[:2]-np.clip(p[:2], lo[:2], hi[:2]))
                if off_strip(b) < off_strip(a):
                    a, b = b, a
                require(off_strip(a) < 1e-6, "Invalid cart-strip witness")
                # Query the original, uncut obstacle at the worst strip point.
                center = np.r_[np.clip(a[0], lo[0], hi[0]), np.clip(a[1], start, stop), (H_LO+H_HI)/2]
                cylinder = fcl.CollisionObject(fcl.Cylinder(RADIUS, H_HI-H_LO), fcl.Transform(center))
                hit = fcl.collide(cylinder, self.env.at(i), fcl.CollisionRequest(), fcl.CollisionResult())
                witness = dict(obstacle=mesh.path, envelope_intersects_mesh=bool(hit),
                               tracking_strip_witness_m=a.tolist(), obstacle_witness_m=b.tolist(),
                               cylinder_center_m=center.tolist())
        require(witness is not None, "Empty cart corridor inventory")
        return dict(start_xy=[X, start], end_xy=[X, stop], yaw_rad=NORTH,
                    min_signed_horizontal_mm=1000*(best-RADIUS),
                    fcl_axis_strip_distance_mm=1000*best, required_mm=50, distance_queries=calls,
                    passed=best >= RADIUS+.05, **witness)


def load_scene():
    ready = read(RUN / "scene_geometry_ready.json")
    route = read(ROUTE)
    scene_path = RUN / "scene_geometry.json"
    factory_path = RUN / "factory_environment07.json"
    bindings = {str(p): digest(p) for p in (scene_path, factory_path, CELL, ROUTE)}
    for path, expected in ((scene_path, ready["sha256"]), (factory_path, ready["cache_sha256"]),
                           (CELL, read(CELL.with_name("binding.json"))["sha256"])):
        require(bindings[str(path)] == expected, f"Geometry hash mismatch {path}")
    require(ready["passed"] and ready["complete_factory_environment"], "Incomplete scene export")
    # Source layer identities precede the large mesh array. Read just that field.
    from compact_geometry07 import Reader
    with factory_path.open() as stream:
        stream_reader = Reader(stream)
        stream_reader.expect("{")
        while True:
            key = stream_reader.value()
            stream_reader.expect(":")
            value = stream_reader.value()
            if key == "source_layers_sha256":
                layers = value
                break
            stream_reader.expect(",")
    require(layers[route["environment_file"]] == route["environment_sha256"], "Wrong route factory")
    data = load_geometry(scene_path)
    rows = data["visible_meshes"]
    require(len(rows) == ready["meshes"] and data["factory_environment"]["meshes"] == ready["factory_meshes"]
            and data["factory_environment"]["cache_sha256"] == bindings[str(factory_path)], "Incomplete scene")
    # R15's STATIC_ROOTS excludes /World/T1AssemblyPorting. The corresponding
    # audited active-cell cache includes the same mounting layers and cabinet overlay.
    cell = load_geometry(CELL)
    overlay = cell["direct_handoff_layout_revision"]["overlay"]
    for path in (overlay, *(str(PORT / "scene" / name) for name in (
            "standard_workcell_static04.usda", "standard_workcell_static05.usda", "standard_workcell03.usda"))):
        require(layers[path] == cell["source_layers_sha256"][path] == digest(Path(path)), f"Cell mismatch {path}")
    prefix = "/World/T1AssemblyPorting/StandardCell/"
    require(not any(r["prim"].startswith(prefix) for r in cell["far_meshes"]), "Missing active cell geometry")
    supplement = [r for r in cell["visible_meshes"] if r["prim"].startswith(prefix)]
    present = {r["prim"] for r in rows}
    require(supplement and not present.intersection(r["prim"] for r in supplement), "Active cell duplication")
    rows = [*rows, *supplement]
    # Keep the arm colliders in addition to the visual meshes. For decomposed
    # colliders the hull of all authored vertices is a conservative superset.
    arm_count = 0
    for collider in data["colliders"]:
        if collider["robot"] or collider["approximation"] == "boundingCube":
            vertices = np.asarray(collider["points"])
            if collider["approximation"] == "boundingCube":
                import itertools
                vertices = np.array(list(itertools.product(*zip(vertices.min(0), vertices.max(0)))))
            hull = ConvexHull(vertices)
            indices, faces = np.unique(hull.simplices, return_inverse=True)
            rows.append(dict(collider, object=collider["group"], points=vertices[indices],
                             triangles=faces.reshape(-1, 3), body_rest=data["body_rest"][collider["body"]]))
            arm_count += 1
    meshes = [Mesh(r) for r in rows]
    rest = measured(meshes, {}, stationary=True)
    boxes = np.stack([rest.lo, rest.hi], axis=1)
    ground = floor_decal_indices(rows, boxes) | floor_sheet_indices(rows, boxes)[0]
    # Structural walkways and raised floor features stay in the obstacle set.
    for i, r in enumerate(rows):
        if r["prim"] == "/World/Floor" or ("/Stage/Floor/" in r["prim"] and boxes[i, 1, 2] < .001):
            ground.add(i)
    audit = dict(sha256=bindings, screening_source_sha256=digest(Path(__file__)),
                 factory_rows=ready["factory_meshes"], recorded_rows=ready["meshes"],
                 active_cell_rows=len(supplement), added_authored_collider_hulls=arm_count,
                 active_cell_overlay=overlay, domain_m=data["factory_environment"]["domain_bounds_m"],
                 objects=dict(Counter(m.kind for m in meshes)), support_surfaces=[meshes[i].path for i in sorted(ground)],
                 tracking_tolerance_m=route["corridor_constraint"]["maximum_planned_lateral_error_m"],
                 old_selected_radius_m=route["footprint_radius_m"], cart_envelope_radius_m=RADIUS,
                 cart_height_scope_m=[H_LO, H_HI], environment_layer_sha256=route["environment_sha256"])
    floor = next(i for i,m in enumerate(meshes) if m.path == "/World/Floor")
    audit["physical_floor_bounds_m"] = boxes[floor].tolist()
    require(TRACK == audit["tracking_tolerance_m"], "Corridor tracking specification mismatch")
    return [m for i, m in enumerate(meshes) if i not in ground], audit


# Actual native frames, including the transfer motions at both supports. Motion
# templates are taken from R15, not independent fitted boxes or ideal TCP reach.
GRIP_STEPS = [*range(75864, 76969, 60), 76968]
TUCK_STEPS = [*range(84000, 89161, 120), 89160]
TABLE_PLACE = [*range(114600, 121561, 120), 121560]
TABLE_PICK = [*range(199812, 203233, 60), 203232]
CART_PLACE = [*range(216720, 219121, 60), 219120]
RAISE_STEPS = range(67500, 68701, 60)
DOG_STEPS = range(240, 15745, 12)
# End of the dog action is between captures 15744 and 15756.
FINISH_STEPS = range(268044, 276145, 120)


def load_frames():
    wanted = set(GRIP_STEPS + TUCK_STEPS + TABLE_PLACE + TABLE_PICK + CART_PLACE) | set(FINISH_STEPS) | set(RAISE_STEPS)
    dog_steps = set(DOG_STEPS) | {15756}
    wanted.update([0, 240, 75864, 88200, 89040, 90120, 122208, 203232, 219480, 232824, 268044])
    manifest = read(RUN / "recording_manifest.json")
    frames = {}
    checksum = hashlib.sha256()
    with (RUN / manifest["frames"]["file"]).open("rb") as stream:
        for i, line in enumerate(stream):
            checksum.update(line)
            step = manifest["first_physics_step"] + manifest["capture_stride"] * i
            if step in wanted or step in dog_steps:
                frame = json.loads(line)
                require(frame["physics_step"] == step and frame["frame_index"] == i, "Frame clock mismatch")
                if step == 0:
                    require(not frame["assembly_executed"] and not frame["assembled_preset"], "Expected loose parts")
                if step == 268044:
                    require(frame["tray_owner"] == "zmrobo" and frame["assembly_executed"]
                            and frame["assembly_completed"] and not frame["assembled_preset"], "Expected native product")
                if step not in wanted:
                    frame["body_world_pose7_xyzw"] = {k:v for k,v in frame["body_world_pose7_xyzw"].items()
                                                       if k.startswith(NAV+"aliengo/")}
                    frame["prop_world_matrix4x4"] = {}
                frames[step] = frame_poses(frame)
    require(len(frames) == len(wanted | dog_steps) and i+1 == manifest["frame_count"]
            and checksum.hexdigest() == manifest["frames"]["sha256"], "Missing or changed native pose frames")
    return frames, checksum.hexdigest()


class Scene:
    def __init__(self, meshes, frames):
        self.frames = frames
        self.qrows = [m for m in meshes if m.kind == "e2e_logistics:quanta_assembly"]
        self.loadrows = [m for m in meshes if m.kind in LOAD]
        self.cartrows = [m for m in meshes if m.kind in ("owned_cart_display", "e2e_logistics:zm_robot")]
        self.fixedrows = partition_static([m for m in meshes if not m.kind.startswith("e2e_logistics:") and
                                           m.kind not in LOAD | {"owned_cart_display"}])
        self.pre = measured(self.fixedrows, frames[75864], stationary=True)
        self.post = measured(self.fixedrows, frames[203232], stationary=True)
        self.idle = self.robot(240)
        self.empty = self.robot(219480)
        self.parts = self.actor(meshes, "quanta_parts", "/World/T1Quanta/base_link/base_link", 240)
        self.finished = self.actor(meshes, "quanta_finished", "/World/T1QuantaFinished/base_link/base_link", 240)
        self.finished_ready = self.actor(meshes, "quanta_finished", "/World/T1QuantaFinished/base_link/base_link", 268044)
        self.cart = measured(self.cartrows, frames[75864]).moved(np.linalg.inv(horizontal(frames[75864][NAV+"zm_robot/base_link"])))
        self.cart_frame = frames[75864]
        self.loaded = {}
        for name, step in (("raw", 0), ("finished", 268044)):
            # Carriage and handles retain their reviewed -Y world orientation when
            # the chassis points +Y. Deck has 180-degree symmetry. Initialize at
            # the exact support target; native recording supplies component offsets.
            p = frames[step]
            local = measured(self.loadrows, p).moved(np.linalg.inv(p[CARRIER]))
            cart_ref = np.linalg.inv(horizontal(self.cart_frame[NAV+"zm_robot/base_link"])) @ self.cart_frame[DECK]
            self.loaded[name] = local.moved(cart_ref @ se2(0, 0, math.pi))
        self.qcache = {}

    def actor(self, meshes, kind, root, step):
        rows = [m for m in meshes if m.kind == "e2e_logistics:"+kind]
        return measured(rows, self.frames[step]).moved(np.linalg.inv(horizontal(self.frames[step][root])))

    def robot(self, step):
        p = self.frames[step]
        return measured(self.qrows, p).moved(np.linalg.inv(horizontal(p[ASSEMBLY])))

    def held(self, step):
        if step not in self.qcache:
            p = self.frames[step]
            self.qcache[step] = measured(self.qrows+self.loadrows, p).moved(np.linalg.inv(horizontal(p[ASSEMBLY])))
        return self.qcache[step]

    def cart_at(self, y, load=None):
        g = combine(self.cart, self.loaded[load]) if load else self.cart
        return g.moved(se2(X, y, NORTH))

    def cart_extents(self, load):
        g = combine(self.cart, self.loaded[load])
        radii, heights = [], []
        for mesh,m in zip(g.meshes, g.m):
            vertices = mesh.points @ m[:3,:3].T + m[:3,3]
            radii.append(np.linalg.norm(vertices[:,:2],axis=1).max())
            heights.append(vertices[:,2].max())
        return dict(max_horizontal_radius_m=float(max(radii)), max_z_m=float(max(heights)))


def box_item(name, dims, xyz):
    import itertools
    vertices = np.array(list(itertools.product((-1, 1), repeat=3))) * np.asarray(dims)/2
    row = dict(prim=name, body=name, group="sweep", points=vertices, triangles=ConvexHull(vertices).simplices,
               body_rest=np.eye(4))
    mesh = Mesh(row)
    m = np.eye(4)
    m[:3, 3] = xyz
    mesh.geometry = fcl.Box(*dims)
    return Group([mesh], [m])


def lane_sweep(a, b, radius, label, top, base=-.02):
    """Swept upright disk along an axis-aligned segment: rectangle and two full round caps."""
    a, b = np.array(a), np.array(b)
    length = np.linalg.norm(b-a)
    h, z = top-base, (top+base)/2
    horizontal_leg = abs(a[0]-b[0]) > 1e-10
    require((a[1] == b[1] if horizontal_leg else a[0] == b[0]) and length > 0, "Axis sweep")
    dims = [length, 2*radius, h] if horizontal_leg else [2*radius, length, h]
    middle = box_item(label+"/straight", dims, [*((a+b)/2), z])
    ends = []
    for i, xy in enumerate((a, b)):
        g = box_item(label+f"/end{i}", [2*radius, 2*radius, h], [*xy, z])
        g.meshes[0].geometry = fcl.Cylinder(radius, h)
        ends.append(g)
    return combine(middle, *ends)


def intended_grip(a, b):
    # Four gripper-link meshes of each hand are batched by body; skip only the
    # matching hand with its handle bar. Posts, board, mast and chassis stay tested.
    return (b.path.endswith("/Handle_left") and "/left_arm_gripper" in a.body or
            b.path.endswith("/Handle_right") and "/right_arm_gripper" in a.body)


def simple_pair(a, b, margin, where="fixed", omit=None):
    minimum = Minimum()
    minimum.check(a, b, where, omit)
    return minimum.result(margin)


def stationary_candidate(robot, pose, static, lanes):
    g = robot.moved(se2(*pose))
    return dict(pose=list(pose), static=simple_pair(g, static, .05),
                lanes={name:simple_pair(g, lane, .05) for name, lane in lanes.items()})


def raw_loaded_path(y, standoff, turn_y):
    pickup_y = y+standoff
    if pickup_y >= turn_y-1e-8:
        # Leave the cart directly to the west. The last short south-facing
        # motion is beside the worktable, over 1.8 m west of the dock.
        return [(X, pickup_y, SOUTH), (X, pickup_y, -math.pi),
                (WORK_X, pickup_y, -math.pi), (WORK_X, pickup_y, SOUTH), (WORK_X, 1.22, SOUTH)]
    return [(X, pickup_y, SOUTH), (X, pickup_y, -math.pi), (X, pickup_y, -3*NORTH),
            (X, turn_y, -3*NORTH), (X, turn_y, -math.pi), (WORK_X, turn_y, -math.pi),
            (WORK_X, turn_y, SOUTH), (WORK_X, 1.22, SOUTH)]


def leg_checks(points):
    longitudinal = []
    for a, b in zip(np.array(points[:-1]), np.array(points[1:])):
        delta = b[:2]-a[:2]
        if np.linalg.norm(delta) < 1e-10:
            continue
        h = np.array([math.cos(a[2]), math.sin(a[2])])
        require(abs(a[2]-b[2]) < 1e-9 and abs(delta[0]*h[1]-delta[1]*h[0]) < 1e-8, "Sideways translation")
        longitudinal.append(float(delta@h))
    require(min(longitudinal, default=0) >= -1e-9, "Loaded inbound base would reverse")
    return longitudinal


def prepare_layout(s, meshes):
    # The baseline dog uses a .60 m parking radius, a .16 m cross-track guard
    # and .12 m arrival gates. Cover the turns and both directions of every leg.
    project = PORT / "end_to_end/transport_working/integrations/a42"
    from importlib.util import module_from_spec, spec_from_file_location
    spec = spec_from_file_location("gate1_layout", project/"layout.py")
    layout = module_from_spec(spec)
    spec.loader.exec_module(layout)
    dog_xy = [layout.DOG_START[:2], *layout.DOG_WAYPOINTS]
    dog = combine(*(lane_sweep(a, b, .76, f"Aliengo/leg{i}", 1.50)
                    for i, (a, b) in enumerate(zip(dog_xy, dog_xy[1:]))))
    patrol = combine(*(lane_sweep([p["x"], min(p["ends_y"])], [p["x"], max(p["ends_y"])],
                                  .75, name, 1.50) for name, p in layout.PATROLS.items()))
    corridor = lane_sweep([X, START], [X, END], RADIUS+TRACK, "zm_robot/swept_envelope", H_HI)
    lanes = dict(dog=dog, cart=corridor, patrol=patrol)

    def rank(robot, options):
        trials = [stationary_candidate(robot, point, s.pre, lanes) for point in options]
        for trial in trials:
            trial["minimum_mm"] = min(r["min_mm"] for r in [trial["static"], *trial["lanes"].values()])
        best = max(trials, key=lambda row: row["minimum_mm"])
        return best, trials

    park, parks = rank(s.parts, [(-1.65,-4.65,SOUTH), (-1.60,-4.70,SOUTH), (-1.5,-4.90,NORTH),
                                 (4.65,-4.80,SOUTH), (4.75,-4.85,SOUTH), (5.7,-4.85,0)])
    parts = s.parts.moved(se2(*park["pose"]))
    initial, waits = rank(s.idle, [(-.36,1.55,0.), (-.22,1.48,0.), (-.36,1.50,SOUTH),
                                   (-.20,-4.30,NORTH)])
    dog_meshes = s.actor(meshes, "aliengo", NAV+"aliengo/trunk", 240)
    dog_park = dog_meshes.moved(se2(*layout.DOG_WAYPOINTS[-1], 0.))
    # Include the complete parked-dog waiting envelope even when its final
    # orientation differs from this native frame (up to .20 m position error).
    dog_wait = lane_sweep(layout.DOG_WAYPOINTS[-1], [layout.DOG_WAYPOINTS[-1][0]+.001,
                          layout.DOG_WAYPOINTS[-1][1]], .80, "Aliengo/wait", 1.5)
    bystanders = combine(parts, patrol, dog_park, dog_wait)
    finished = s.finished.moved(se2(X, 6.94, SOUTH))
    ready = s.finished_ready.moved(se2(X, 7.00, SOUTH))
    info = dict(parts_park=park, parts_trials=parks, assembly_standby=initial, standby_trials=waits,
                dog_route_xy=dog_xy, dog_moving_swept_radius_m=.76, patrol_swept_radius_m=.75,
                opening_cart_vs_dog=simple_pair(s.cart_at(START, "raw"), dog, .05),
                original_standby_distance_m=math.dist(initial["pose"][:2], [.5, -2.65]))
    return info, combine(bystanders, finished), combine(bystanders, ready)


def product_path(y, standoff):
    return [(WORK_X,1.60,SOUTH), (WORK_X,1.60,0.), (X,1.60,0.), (X,1.60,SOUTH), (X,y+standoff,SOUTH)]


def handle_diagnostic(s, y, standoff, side):
    yaw = {"north": SOUTH, "east": -math.pi, "west": 0.}[side]
    p = (X-standoff*math.cos(yaw), y-standoff*math.sin(yaw), yaw)
    # Same two-hand native closure branch at each candidate azimuth. The
    # pinching points are the recorded handle centres, expressed in that base.
    # A side grasp would require a different IK solution if these miss.
    frame = s.frames[76524]
    expected = np.linalg.inv(horizontal(frame[ASSEMBLY])) @ frame[CARRIER]
    target = se2(X, y, NORTH) @ np.linalg.inv(horizontal(s.cart_frame[NAV+"zm_robot/base_link"])) @ s.cart_frame[DECK] @ se2(0,0,math.pi)
    err = []
    for sign in (1, -1):
        grasp = np.array([-.40, sign*.266, .12, 1.])
        err.append(float(np.linalg.norm((se2(*p)@expected@grasp-target@grasp)[:2])))
    robot = s.robot(76524).moved(se2(*p))
    load = s.loaded["raw"].moved(se2(X, y, NORTH))
    gaps = []
    for hand in ("left", "right"):
        fingers = robot.subset(lambda m: "/"+hand+"_arm_gripper" in m.body)
        handles = load.subset(lambda m: m.path.endswith("/Handle_"+hand))
        gaps.append(simple_pair(fingers, handles, 0.)["min_mm"])
    return dict(side=side, base_xy_yaw=list(p), handle_xy_residual_mm=np.multiply(err,1000).tolist(),
                hand_handle_fcl_gap_mm=gaps, handle_pair=[CARRIER+"/Handle_left", CARRIER+"/Handle_right"],
                matches_reviewed_branch=max(err) <= .025)


def screened_turn(s, step, y, standoff, world):
    # Include all of the first turn on the dock. Rotate towards the workcell
    # westwards, then face north only where the subsequent route calls for it.
    points = raw_loaded_path(y, standoff, 1.22)
    first = points[:2 if y+standoff >= 1.22-1e-8 else 3]
    samples = [first[0]]
    for a,b in zip(first,first[1:]):
        samples.extend(segment(a,b,angle=math.radians(6))[1:])
    return route_minimum(s.held(step), samples, world, .015)


def search(s, corridor, others):
    standoff = .95
    rows = []
    # Include the old dock, the worktable-aligned pickup, and both endpoints.
    values = sorted({round(float(v), 2) for v in np.arange(-1.3,.401,.10)} | {-1.25,.27,.35})
    for y in values:
        static = combine(s.pre, others, s.cart_at(y))
        incoming, outgoing = corridor.check(START, y), corridor.check(y, END)
        orientations = [handle_diagnostic(s, y, standoff, side) for side in ("north", "east", "west")]
        # Compare real native extended-low, intermediate and tucked-high
        # two-arm/board configurations. Actual payload components follow each.
        poses = []
        for step in (76968, 88200, 89040):
            p = s.frames[step]
            rel = np.linalg.inv(p[ASSEMBLY]) @ p[CARRIER]
            turn = screened_turn(s, step, y, standoff, static)
            poses.append(dict(step=step, carrier_in_base_m=rel[:3,3].tolist(), first_turn=turn))
        rows.append(dict(y_dock=y, inbound_envelope=incoming, outbound_envelope=outgoing,
                         pickup_azimuths=orientations, carry_poses=poses,
                         full_cart_gate_passed=incoming["passed"] and outgoing["passed"]))
    # A diagnostic layout can still be useful after failure of a fixed aisle.
    # Prefer an admissible loaded entry, a clear first turn in the native
    # 0.74 m tuck, and the already exercised 0.95 m north-side handoff.
    def priority(row):
        t = row["carry_poses"][-1]["first_turn"]
        return (row["inbound_envelope"]["passed"], t["passed"],
                min(t["min_mm"], 50), -abs(row["y_dock"]+1.25))
    return max(rows, key=priority), rows


def table_mat(a, b):
    return a.kind == "optical_board" and b.path == "/World/T1AssemblyPorting/StandardCell/Mat"


def work_neighbour(a, b):
    return a.kind == "optical_board" and b.path == "/World/T1AssemblyPorting/StandardCell/Mount1"


def board_deck(a, b):
    return a.kind == "optical_board" and b.path == DECK+"/Top"


def work_neighbours(s, frame, world):
    """Identify the original support assembly's close pairs at registered WORK."""
    p = s.frames[frame]
    load = measured(s.loadrows, p).moved(work_matrix() @ np.linalg.inv(p[CARRIER]))
    prefix = "/World/T1AssemblyPorting/StandardCell/"
    support = world.subset(lambda m: m.path in {prefix+"Mount1", prefix+"ZoneLabel", prefix+"Mat"}
                           or m.path.startswith(prefix+"Bench/"))
    pairs = {}
    for i, a in enumerate(load.meshes):
        for j, b in enumerate(support.meshes):
            if table_mat(a,b) or np.any(np.maximum(load.lo[i]-support.hi[j],support.lo[j]-load.hi[i]) > .015):
                continue
            gap = simple_pair(Group([a],[load.m[i]]), Group([b],[support.m[j]]), 0.)
            if gap["min_mm"] < 15.:
                pairs[(a.path,b.path)] = (gap, Minimum())
    return pairs


def manipulation(s, steps, world, cart, remap, *, support):
    external, cart_min, self_min, supported, neighbour = (Minimum() for _ in range(5))
    support_mesh = (world if support == "table" else cart).subset(lambda m:
        m.path == ("/World/T1AssemblyPorting/StandardCell/Mat" if support == "table" else DECK+"/Top"))
    least_support_gap = math.inf
    adjacency = work_neighbours(s, steps[-1] if steps == TABLE_PLACE else steps[0], world) if support == "table" else {}
    for step in sorted(set(steps)):
        p = s.frames[step]
        g = measured(s.qrows+s.loadrows, p).moved(remap(step))
        q = g.subset(lambda m: m.kind not in LOAD)
        tray = g.subset(lambda m: m.kind in LOAD)
        if support == "table":
            board = tray.subset(lambda m: m.kind == "optical_board")
            mount = world.subset(lambda m: work_neighbour(board.meshes[0], m))
            neighbour.check(board, mount, step)
            for (a,b), (_, closest) in adjacency.items():
                closest.check(tray.subset(lambda m: m.path == a), world.subset(lambda m: m.path == b), step)
            external.check(g, world, step, lambda a,b: table_mat(a,b) or (a.path,b.path) in adjacency)
        else:
            external.check(g, world, step)
        cart_min.check(g, cart, step, board_deck if support == "cart" else None)
        self_min.check(q, tray, step, intended_grip)
        board = tray.subset(lambda m: m.kind == "optical_board")
        supported.check(board, support_mesh, step)
        # Signed height in the support's local frame, including recorded tilt.
        # For the deck and the WORK mat these are horizontal cuboids; the
        # projected board must also overlap the support before using this value.
        relative = np.linalg.inv(support_mesh.m[0]) @ board.m[0]
        vertices = board.meshes[0].points @ relative[:3,:3].T + relative[:3,3]
        top = support_mesh.meshes[0].points
        if np.all(vertices.min(0)[:2] < top.max(0)[:2]) and np.all(vertices.max(0)[:2] > top.min(0)[:2]):
            least_support_gap = min(least_support_gap,float(vertices[:,2].min()-top[:,2].max()))
    adjacent_rows = [dict(nominal=nominal, sampled=minimum.result(max(0., nominal["min_mm"]/1000-.0005)))
                     for nominal, minimum in adjacency.values()]
    return dict(external=external.result(.015), cart=cart_min.result(.015),
                tray_vs_robot=self_min.result(0.), intended_support=supported.result(0.),
                support_vertical_gap_mm=1000*least_support_gap,
                work_board_to_mount1=neighbour.result(0.) if support == "table" else None,
                original_work_adjacencies=adjacent_rows,
                frames=sorted(set(steps)))


def transfer_check(s, step, points, world, cart):
    path = route_samples(points)
    template = s.held(step)
    actor = template.subset(lambda m: m.kind not in LOAD)
    payload = template.subset(lambda m: m.kind in LOAD)
    posts = world.subset(lambda m: "/Structural_Columns/" in m.path or "/StandardCell/Mount" in m.path)
    table = world.subset(lambda m: "/StandardCell/Bench/" in m.path or m.path.endswith("/StandardCell/Mat"))
    chassis = actor.subset(lambda m: m.body.endswith(("/chassis_base_link","/lift_link")))
    return dict(waypoints=[list(p) for p in points], held_frame=step,
                static_and_bystanders=route_minimum(template, path, world, .015, refine=True),
                parked_cart=route_minimum(template, path, cart, .015),
                table=route_minimum(template,path,table,.015),
                columns_and_mounts=route_minimum(template,path,posts,.015),
                tray_vs_chassis_and_mast=simple_pair(chassis,payload,0.),
                tray_vs_robot=simple_pair(actor,payload,0.,omit=intended_grip))


def physical_cart(s, what, a, b, world, margin):
    path = segment((X,a,NORTH), (X,b,NORTH))
    template = combine(s.cart, s.loaded[what])
    measured_min = route_minimum(template,path,world,margin)
    # Rigid translations are 1-Lipschitz. Deduct half a sample and the entire
    # transverse tracking tolerance to bound all times and both offset signs.
    bound = measured_min["min_mm"]-1000*(TRACK+(b-a)/(2*(len(path)-1)))
    measured_min.update(continuous_tracking_lower_bound_mm=bound,
                        continuous_tracking_passed=bound >= 1000*margin)
    return measured_min


def opening_support(s):
    p = s.frames[0]
    # Use the actual initial chassis frame (before settling) for the startup
    # test, then rebind its measured height at every tick during settling.
    delta = se2(X, START, NORTH) @ np.linalg.inv(horizontal(p[NAV+"zm_robot/base_link"]))
    deck = measured([m for m in s.cartrows if m.body == DECK], p).moved(delta)
    target = delta @ p[DECK] @ se2(0,0,math.pi)
    raw = measured(s.loadrows, p).moved(target @ np.linalg.inv(p[CARRIER]))
    board = raw.subset(lambda m: m.kind == "optical_board")
    plate = deck.subset(lambda m: m.path.endswith("/Top"))
    parts = raw.subset(lambda m: m.kind in PARTS)
    body = measured([m for m in s.cartrows if m.body != DECK], p).moved(delta)
    part_gaps = {}
    fixture = raw.subset(lambda m: m.kind == "fabrica_fixture")
    fixture_gaps = {}
    footprint = {}
    board_local = board.moved(np.linalg.inv(target))
    v = board_local.meshes[0].points @ board_local.m[0,:3,:3].T+board_local.m[0,:3,3]
    for part in sorted(PARTS):
        item = raw.subset(lambda m: m.kind == part)
        part_gaps[part] = simple_pair(item, board, 0.)
        fixture_gaps[part] = simple_pair(item, fixture, 0.)
        local = item.moved(np.linalg.inv(target))
        points = local.meshes[0].points @ local.m[0,:3,:3].T + local.m[0,:3,3]
        footprint[part] = float(1000*min(np.min(points.min(0)[:2]-v.min(0)[:2]),
                                          np.min(v.max(0)[:2]-points.max(0)[:2])))
    adjacent = Minimum()
    for i, m in enumerate(parts.meshes):
        for j in range(i):
            adjacent.check(Group([m],parts.m[i:i+1]),Group([parts.meshes[j]],parts.m[j:j+1]),"before_reset")
    return dict(carrier_world_matrix=target.tolist(), carrier_relative_to_measured_cart=(
        np.linalg.inv(delta@p[NAV+"zm_robot/base_link"])@target).tolist(),
        canonical_board_dimensions_m=np.ptp(v,axis=0).tolist(), board_local_bounds_m=[v.min(0).tolist(), v.max(0).tolist()],
        board_to_deck=simple_pair(board,plate,0.), payload_to_chassis=simple_pair(raw,body,0.),
        parts_to_board=part_gaps, parts_to_fixture=fixture_gaps, part_edge_margins_mm=footprint,
        parts_pair_minimum=adjacent.result(0.),
        initial_cart_chassis_z_m=float(p[NAV+"zm_robot/base_link"][2,3]),
        cart_target_settled_z_m=float(s.cart_frame[DECK][2,3]), transport_part_ids=sorted(PARTS))


def work_matrix():
    from importlib.util import module_from_spec, spec_from_file_location
    spec = spec_from_file_location("gate1_docking", PORT/"end_to_end/integration/docking.py")
    docking = module_from_spec(spec)
    spec.loader.exec_module(docking)
    return docking.WORK


def nominal_work(s):
    work = work_matrix()
    p = s.frames[0]
    plate = measured([m for m in s.loadrows if m.kind == "optical_board"], p)
    plate = plate.moved(work @ np.linalg.inv(p[CARRIER]))
    mounting = s.pre.subset(lambda m: m.path == "/World/T1AssemblyPorting/StandardCell/Mount1")
    gap = simple_pair(plate,mounting,0.,"exact_registered_WORK")
    return dict(carrier_matrix=work.tolist(), board_to_mount1=gap)


def dog_and_finished(s, meshes, inventory, params):
    dog_rows = [m for m in meshes if m.kind == "e2e_logistics:aliengo"]
    standby = s.idle.moved(se2(*params["assembly_initial_xy_yaw"]))
    parked = s.parts.moved(se2(*inventory["parts_park"]["pose"]))
    cart = s.cart_at(START,"raw")
    minima = [Minimum() for _ in range(3)]
    for step in (*DOG_STEPS,15756):
        dog = measured(dog_rows,s.frames[step])
        for result,actor in zip(minima, (standby,cart,parked)):
            result.check(dog,actor,step)
    frows = [m for m in meshes if m.kind == "e2e_logistics:quanta_finished"]
    # Keep the northern cart at the issued berth even after pickup; transplant the original
    # loaded receiver leg to find conflicts in the inherited action 121.
    finish = Minimum()
    north_cart = s.cart_at(END)
    for step in FINISH_STEPS:
        if step >= 269592:
            finish.check(measured(frows+s.loadrows,s.frames[step]),north_cart,step)
    return dict(dog_native_samples={k:v.result(.05) for k,v in zip(
                ("assembly_standby","loaded_cart_at_start","parts_park"),minima)},
                original_finished_unload_with_cart_held=finish.result(0.))


def support_floor(group, floor_bounds, domain):
    from wheel_floor_support07f import is_wheel_body
    lo, hi = np.array(floor_bounds)
    domain_lo, domain_hi = np.array(domain)
    wheel = []
    other = []
    inside = True
    for mesh, m in zip(group.meshes,group.m):
        vertices = mesh.points @ m[:3,:3].T + m[:3,3]
        inside &= bool(np.all(vertices.min(0)[:2] >= np.maximum(lo[:2],domain_lo[:2])) and
                       np.all(vertices.max(0)[:2] <= np.minimum(hi[:2],domain_hi[:2])))
        gap = float(vertices[:,2].min()-hi[2])
        (wheel if is_wheel_body({"body":mesh.body}) else other).append((gap,mesh.body))
    return dict(all_vertices_within_floor_and_cache_domain_xy=inside,
                minimum_nonwheel_gap_mm=1000*min(other)[0],lowest_nonwheel_body=min(other)[1],
                wheel_support_gap_mm=1000*min(wheel)[0],lowest_wheel_body=min(wheel)[1])


def scenario(s, layout, north_pre, north_post, candidate):
    y = candidate["y_dock"]
    initial = tuple(layout["assembly_standby"]["pose"])
    pickup = (X, y+.95, SOUTH)
    cart = s.cart_at(y)
    raw_cart, full_cart = s.cart_at(y,"raw"), s.cart_at(y,"finished")
    pre, post = combine(s.pre, north_pre), combine(s.post, north_post)
    inbound = raw_loaded_path(y,.95,1.22)
    outbound = product_path(y,.95)
    # The west pocket is behind the opening handoff in the reference south-facing view.
    approach = [initial,(initial[0],initial[1],0.),(X,initial[1],0.),(X,initial[1],SOUTH),pickup]
    initial_q = s.idle.moved(se2(*initial))
    cart_loose = physical_cart(s,"raw",START,y,pre,.05)
    cart_approach = physical_cart(s,"raw",START,y,initial_q,.05)
    pregrip = s.robot(75864)
    raising = Minimum()
    for step in RAISE_STEPS:
        raising.check(s.robot(step).moved(se2(*initial)),combine(pre,raw_cart),step)
    start_cart_check = route_minimum(pregrip,route_samples(approach),combine(pre,raw_cart),.015,intended_grip)
    raw_lift = manipulation(s, GRIP_STEPS+TUCK_STEPS, pre, cart,
                            lambda step:se2(*pickup)@np.linalg.inv(horizontal(s.frames[step][ASSEMBLY])),
                            support="cart")
    held_in = transfer_check(s,89040,inbound,pre,cart)
    held_in["signed_forward_legs_m"] = leg_checks(inbound)
    table_place = manipulation(s,TABLE_PLACE,pre,cart,lambda step:np.eye(4),support="table")
    table_pick = manipulation(s,TABLE_PICK,post,cart,lambda step:np.eye(4),support="table")
    held_out = transfer_check(s,203232,outbound,post,cart)
    # Original product release is centred on the native cart deck. Translate
    # that whole manipulation, retaining its recorded finger/base withdrawal.
    before_release = s.frames[218520][DECK]
    offset = se2(X-before_release[0,3],y-before_release[1,3],0.)
    place = manipulation(s,CART_PLACE,post,cart,lambda step:offset,support="cart")
    yield_pose = (WORK_X,1.58,0.)
    # After release the empty base may withdraw; the cart stays stationary.
    start_release = offset @ s.frames[CART_PLACE[-1]][ASSEMBLY]
    empty_start = (*start_release[:2,3],math.atan2(start_release[1,0], start_release[0,0]))
    retreat = [empty_start,(*empty_start[:2],SOUTH),(empty_start[0],1.58,SOUTH),
               (empty_start[0],1.58,0.),yield_pose]
    retreat_check = route_minimum(s.empty,route_samples(retreat),combine(post,full_cart),.015)
    parked = s.empty.moved(se2(*yield_pose))
    loaded_yield = physical_cart(s,"finished",y,END,parked,.05)
    cart_finish = physical_cart(s,"finished",y,END,post,.05)
    final = (X,-.30,SOUTH)
    clearing = [yield_pose,(X,1.58,0.),(X,1.58,SOUTH),final]
    samples = route_samples(clearing)
    final_static = route_minimum(s.empty,samples,post,.015)
    thresholds = []
    for trigger in (2.4,2.6,2.8,3.0):
        future = lane_sweep([X,trigger],[X,END],RADIUS+TRACK,"all_future_loaded_cart_centres",H_HI)
        gap = route_minimum(s.empty,samples,future,.05)
        thresholds.append(dict(y_clear=trigger, swept_cart_gap=gap))
    viable = [v for v in thresholds if v["swept_cart_gap"]["passed"]]
    clear = next((v for v in viable if v["y_clear"] == 2.8), min(viable,key=lambda v:v["y_clear"],default=None))
    params = dict(cart_start_xy=[X,START],cart_dock_xy=[X,y],cart_yaw=NORTH,cart_end_xy=[X,END],
                  assembly_initial_xy_yaw=list(initial),pickup_xy_yaw=list(pickup),
                  table_standoff_xy_yaw=[WORK_X,1.22,SOUTH],post_withdrawn_xy_yaw=[WORK_X,1.60,SOUTH],
                  assembly_yield_xy_yaw=list(yield_pose),y_clear=clear["y_clear"] if clear else None,
                  assembly_final_clearing_xy_yaw=list(final))
    return params, dict(cart_in_physical_static=cart_loose,cart_in_physical_standby=cart_approach,
        empty_to_pickup=dict(waypoints=approach,ready_arm_raise=raising.result(.015),clearance=start_cart_check),
        pickup_and_tuck=raw_lift,loaded_to_work=held_in,place_at_work=table_place,
        pick_finished_at_work=table_pick,loaded_to_cart=held_out,place_on_cart=place,
        empty_to_yield=dict(waypoints=retreat,clearance=retreat_check),
        yielded_static=simple_pair(parked,post,.05),northbound_to_yield=loaded_yield,
        northbound_physical_static=physical_cart(s,"finished",y,END,s.post,.05),
        northbound_physical_static_and_receiver=cart_finish,
        empty_to_clearing=dict(waypoints=clearing,clearance=final_static,cart_thresholds=thresholds),
        final_static=simple_pair(s.empty.moved(se2(*final)),post,.05))


def run_screen(meshes, provenance, frames, frame_hash):
    s = Scene(meshes, frames)
    inventory, others_pre, others_post = prepare_layout(s, meshes)
    corridor = CartCorridor(s.pre)
    _, trials = search(s,corridor,others_pre)
    selected = next(row for row in trials if row["y_dock"] == -1.25)
    params, segments = scenario(s,inventory,others_pre,others_post,selected)
    params.update(cart_initial_yaw=NORTH, cart_dock_yaw=NORTH,
                  parts_park_xy_yaw=inventory["parts_park"]["pose"])
    held = frames[89040]
    high_carry = np.linalg.inv(held[ASSEMBLY]) @ held[CARRIER]
    inventory.update(dog_and_finished(s,meshes,inventory,params))
    inventory["ground_support"] = {
        k:support_floor(g,provenance["physical_floor_bounds_m"],provenance["domain_m"])
        for k,g in (("parked_parts",s.parts.moved(se2(*inventory["parts_park"]["pose"]))),
                    ("assembly_standby",s.idle.moved(se2(*params["assembly_initial_xy_yaw"]))),
                    ("assembly_yield",s.empty.moved(se2(*params["assembly_yield_xy_yaw"]))))}
    nominal = nominal_work(s)
    opening = opening_support(s)
    extents = {name:s.cart_extents(name) for name in ("raw","finished")}
    static = dict(full=corridor.check(START,END),inbound=selected["inbound_envelope"],
                  outbound=selected["outbound_envelope"], pinch_points={})
    for part,a,b in (("C02",-.38,.38),("C03",2.12,2.88),("C04",2.12,2.88),
                     ("C05",4.62,5.38),("C06",4.62,5.38)):
        static["pinch_points"][part] = corridor.check(a,b,only="/"+part+"/Bench/")
    static["pinch_points"]["finished_stand"] = corridor.check(selected["y_dock"],END,only="A42FinishedStand/Top")
    # These two fixed benches stand on every outbound route in the search
    # interval. Changing the carried pose, hand side or dock cannot affect them.
    invariant = [static["pinch_points"][k] for k in ("C03","C04","finished_stand")]
    static.update(diagnostic_only=True, radius_m=RADIUS,
                  fixed_obstacle_conflict=any(not v["passed"] for v in invariant))
    cart_sweeps = ("cart_in_physical_static","cart_in_physical_standby","northbound_physical_static",
                   "northbound_physical_static_and_receiver","northbound_to_yield")
    gates = dict(cart_cad_continuous_tracking=all(segments[k]["continuous_tracking_lower_bound_mm"] >= 50.
                                                   for k in cart_sweeps),
                 nominal_work_adjacency=nominal["board_to_mount1"]["passed"],
                 work_mount1_nonintersection=all(segments[k]["work_board_to_mount1"]["passed"]
                                                  for k in ("place_at_work","pick_finished_at_work")),
                 work_support_assembly=all(row["nominal"]["passed"] and row["sampled"]["passed"]
                     for k in ("place_at_work","pick_finished_at_work") for row in segments[k]["original_work_adjacencies"]),
                 work_registration_support_height=all(segments[k]["support_vertical_gap_mm"] >= -.5
                     for k in ("place_at_work","pick_finished_at_work")),
                 ground_support=all(v["all_vertices_within_floor_and_cache_domain_xy"] and
                                    v["minimum_nonwheel_gap_mm"] >= 0 for v in inventory["ground_support"].values()),
                 standby=inventory["assembly_standby"]["minimum_mm"] >= 50,
                 parts_parking=inventory["parts_park"]["minimum_mm"] >= 50,
                 opening=opening["board_to_deck"]["passed"] and opening["payload_to_chassis"]["passed"]
                         and opening["parts_pair_minimum"]["passed"] and min(opening["part_edge_margins_mm"].values()) >= 0,
                 dog=all(row["passed"] for row in inventory["dog_native_samples"].values()),
                 approach=all(segments["empty_to_pickup"][k]["passed"] for k in ("clearance","ready_arm_raise")),
                 yield_path=segments["empty_to_yield"]["clearance"]["passed"],
                 cart_vs_yield=segments["northbound_to_yield"]["continuous_tracking_passed"],
                 return_to_clearing=segments["empty_to_clearing"]["clearance"]["passed"] and params["y_clear"] is not None)
    reference_motion = {"original_finished_unload": inventory["original_finished_unload_with_cart_held"]["passed"]}
    for name in ("pickup_and_tuck","place_at_work","pick_finished_at_work","place_on_cart"):
        gates[name+"_external_and_self"] = segments[name]["external"]["passed"] and segments[name]["tray_vs_robot"]["passed"]
        gates[name+"_cart_nonintersection"] = not segments[name]["cart"]["intersects"]
        reference_motion[name] = (all(segments[name][key]["passed"] for key in ("external","cart","tray_vs_robot"))
                       and segments[name]["support_vertical_gap_mm"] >= -.001)
    for name in ("loaded_to_work","loaded_to_cart"):
        gates[name] = (segments[name]["tray_vs_robot"]["passed"] and all(
            segments[name][key]["rigid_continuous_lower_bound_mm"] >= 15. for key in ("static_and_bystanders","parked_cart")))
    passed = all(gates.values())
    status = "CERTIFIED_PARAMETERS" if passed else "FAIL_GEOMETRY"
    return dict(schema="a42.gate1.geometry.v2",status=status,passed=passed,certified_parameters=params if passed else None,
        gates=gates,nominal_work=nominal,
        certification_scope="Locked station coordinates and rigid transport corridors. Live pickup, support handoffs and northern unloading require native verification.",
        reference_motion_checks=reference_motion, full_native_route_verified=False,
        high_carry=dict(source_step=89040, carrier_relative_to_base=high_carry.tolist()),
        native_physics_executed=False, input_geometry=provenance,
        measured_poses=dict(run=RUN.name,file="physics_frames.jsonl",sha256=frame_hash,
                            encoding="body pose7 xyzw and column-vector prop matrices"),
        method=dict(fcl_version=fcl.__version__,python=sys.executable,
            cart="Loaded 3D CAD swept on the locked +Y centerline with a 15 mm tracking allowance and a 50 mm continuous clearance gate.",
            robot="Recorded link transforms and USD meshes; piecewise fixed-posture SE(2) base sweeps <=35 mm/3 deg; trial turns <=6 deg. Manipulations use the listed measured steps.",
            meshes="Factory triangles, native task meshes, original per-component enclosing CAD hull batches, four handle cubes, physical and display cart geometry. Active cell supplemented from matching cabinet/mount layers.",
            supports="Ground and planar markings omitted from obstacle clearance. Optical board vs deck top/table mat logged separately only during transfer; only matching grippers vs handle bars omitted from tray/self.",
            physical_cart="Nominal mesh distance with a separate continuous lower bound subtracting half sample spacing and 15 mm tracking. Prescribed cylindrical envelope tested independently.",
            meaning="min_mm is unsigned FCL distance. min_signed_horizontal_mm is available horizontal radius minus required radius, not mesh penetration depth.",
            limitations=["Articulation templates are measured poses of the reference run. No new IK, contact-force, retention-under-acceleration or controller execution is inferred.",
                         "Diagnostic robot motion uses finite pose samples. It is not a continuous per-joint CCD certificate.",
                         "Raw reference seam penetrations remain reported. At WORK, original close pairs on the support assembly retain a nonintersection check and the 0.5 mm registration tolerance."]),
        cart_envelope=static,physical_loaded_cart_extents=extents,opening_payload=opening,layout=inventory,
        dock_search=dict(candidate_count=len(trials),disk_diagnostic_admissible=sum(r["full_cart_gate_passed"] for r in trials),
                         selected_locked_y_m=-1.25, trial_gate_basis="legacy disk diagnostic",
                         trials=trials),segments=segments)


def main():
    meshes, provenance = load_scene()
    frames, frame_hash = load_frames()
    result = run_screen(meshes,provenance,frames,frame_hash)
    CERT.parent.mkdir(exist_ok=True)
    import tempfile
    with tempfile.NamedTemporaryFile(mode="w",dir=CERT.parent,prefix=".gate1-",suffix=".tmp",delete=False) as stream:
        tmp = Path(stream.name)
        try:
            json.dump(result,stream,indent=2,allow_nan=False)
            stream.write("\n")
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise
    os.replace(tmp,CERT)
    print(json.dumps(dict(status=result["status"],certificate=str(CERT),
                          candidates=result["dock_search"]["candidate_count"],
                          min_cad_corridor_mm=min(result["segments"][key]["continuous_tracking_lower_bound_mm"]
                              for key in ("cart_in_physical_static","northbound_physical_static_and_receiver","northbound_to_yield")))))
    return 0 if result["passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
