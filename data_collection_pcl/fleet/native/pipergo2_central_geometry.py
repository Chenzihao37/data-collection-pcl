"""Central-corridor incident, self-contained USD assets and offline A42 geometry gate.

Run with bash src/screen_post_geometry.sh --pipergo2-central. Metres, radians,
column transforms. Recorded traffic is measured at capture times. Continuous
bounds apply to rigid transit only, not gait, friction or articulated dynamics.
"""
import hashlib
import json
import math
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
from scipy.optimize import brentq
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation

import pipergo2_controller as ctrl
import pipergo2_scene_geometry as v1
import r1pro_scene_geometry as r1
import screen_single_robot_noreverse as g
import screen_tail_variants as tail
import tail_routes

ROOT = v1.ROOT
EVIDENCE = ROOT / "evidence"
CERT = EVIDENCE / "pipergo2_central_geometry_certificate.json"
SCHEMA = "a42.pipergo2-central-geometry.v3"
PRE12 = EVIDENCE / "A42_PiperGo2_Pre12_Live"
FULL121 = EVIDENCE / "A42_Composable_V2_Full121_R1_Merged"
FULL_SOURCE = EVIDENCE / "A42_Composable_V2_Full121_Round1_Live"
ALIEN_ASSET = Path("/home/user/work/asserts/robots/aliengo/aliengo_camera.usd")
TRUNK = g.NAV + "aliengo/trunk"
BEAM_DIR = (g.PORT / "beam_runtime/roboassemblybench/assets/Fabrica/canonical_7_bundles"
            / "task_bundles/fabrica_official_beam_fixture_pickup_sdf512_v1/assets/fabrica_parts/beam")
DEBRIS_ROOT = v1.DEBRIS_ROOT
FLOOR_Z_M = -.003951
BEAM_SCALE = 2.
BEAM_SIZE = (.1524, .0254, .03048)
BEAM_MASS = .080
BEAM_Z = FLOOR_Z_M + BEAM_SIZE[2] / 2
BEAM_COLORS = ((.66, .74, .83), (.86, .62, .42))
BASKET_SIZE = (.240, .320, .090)
WALL = BASE = .010
BASKETS = {"C01": (-1.10, .91), "C02": (2.47, .89), "C03": (.51, 3.39),
           "C04": (2.45, 3.39), "C05": (.51, 5.89), "C06": (2.45, 5.89)}
STANDBY = [3.80, -2.75, math.pi]
# ID, x, y, long-axis yaw (degrees), destination
SCATTER = ((0, 1.640, .670, 8., "C02"), (1, 1.240, 2.280, -32., "C03"),
           (0, 1.730, 3.510, 38., "C04"))


def central_incident_manifest(scatter=SCATTER):
    """Build the incident independently of the route for this particular layout."""
    parts = []
    for i, (beam_id, x, y, yaw, destination) in enumerate(scatter):
        if (beam_id not in (0, 1) or destination not in BASKETS
                or not np.isfinite([x, y, yaw]).all()):
            raise ValueError(f"Invalid beam or basket for part_{i}")
        parts.append(dict(name=f"part_{i}", beam_id=beam_id, initial_xyz=[x, y, BEAM_Z],
                          yaw_deg=yaw, basket=destination))
    if not parts:
        raise ValueError("An incident needs at least one beam")
    return dict(floor_z_m=FLOOR_Z_M, parts=parts,
                basket_centers_xy={k: list(v) for k, v in BASKETS.items()},
                outer_size_m=list(BASKET_SIZE), wall_m=WALL, floor_m=BASE,
                interior_size_m=[BASKET_SIZE[0]-2*WALL, BASKET_SIZE[1]-2*WALL, BASKET_SIZE[2]-BASE])


def _inertia():
    squared = np.square(BEAM_SIZE)
    return (BEAM_MASS / 12 * (squared.sum() - squared)).tolist()


def _beam_source(beam_id):
    from pxr import Usd, UsdGeom as G
    path = BEAM_DIR / f"fabrica_beam_{beam_id}.usd"
    stage = Usd.Stage.Open(str(path))
    mesh = G.Mesh(stage.GetDefaultPrim().GetChild("mesh"))
    tf = np.asarray(mesh.ComputeLocalToWorldTransform(0)).T
    pts = np.asarray(mesh.GetPointsAttr().Get(), dtype=float) @ tf[:3, :3].T + tf[:3, 3]
    center = (pts.min(0) + pts.max(0)) / 2
    # A proper -90 degree Z rotation preserves the source winding and holes.
    pts = ((pts - center)[:, [1, 0, 2]] * [1., -1., 1.] * BEAM_SCALE).astype(np.float32)
    counts = mesh.GetFaceVertexCountsAttr().Get()
    indices = mesh.GetFaceVertexIndicesAttr().Get()
    color, = mesh.GetDisplayColorAttr().Get()
    g.require(G.GetStageMetersPerUnit(stage) == 1. and G.GetStageUpAxis(stage) == "Z"
              and mesh.GetOrientationAttr().Get() == "rightHanded"
              and np.allclose(color, BEAM_COLORS[beam_id])
              and np.allclose(np.ptp(pts, axis=0), BEAM_SIZE, atol=.0001, rtol=0.)
              and len(pts) == 3502 and set(counts) == {3}, "Unexpected Fabrica source geometry")
    record = dict(path=str(path), sha256=r1.digest(path), mesh=str(mesh.GetPath()),
                  original_bbox_center_m=center.tolist(), rotation_z_deg=-90., scale=BEAM_SCALE,
                  measured_size_m=np.ptp(pts, axis=0).tolist(), vertices=len(pts), faces=len(counts),
                  color_rgb=list(BEAM_COLORS[beam_id]), mass_kg=BEAM_MASS,
                  diagonal_inertia_kg_m2=_inertia(), approximation="convexHull")
    return pts, counts, indices, record


def _mesh(stage, path, points, counts, indices, material=None):
    from pxr import UsdGeom as G, UsdShade, Vt
    mesh = G.Mesh.Define(stage, path)
    pts = Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(points, dtype=np.float32))
    mesh.CreatePointsAttr(pts)
    mesh.CreateFaceVertexCountsAttr(counts)
    mesh.CreateFaceVertexIndicesAttr(indices)
    mesh.CreateExtentAttr(G.PointBased.ComputeExtent(pts))
    mesh.CreateOrientationAttr(G.Tokens.rightHanded)
    mesh.CreateSubdivisionSchemeAttr(G.Tokens.none)
    if material:
        UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(material)
        shader = material.ComputeSurfaceSource()[0]
        mesh.CreateDisplayColorAttr([shader.GetInput("diffuseColor").Get()])
    else:
        mesh.MakeInvisible()
    return mesh.GetPrim()


def _beam(stage, part, source, surface, grip):
    from pxr import Gf, Sdf, UsdGeom as G, UsdPhysics as P
    path = DEBRIS_ROOT + "/" + part["name"]
    body = G.Xform.Define(stage, path)
    body.AddTranslateOp().Set(Gf.Vec3d(*part["initial_xyz"]))
    body.AddRotateZOp().Set(part["yaw_deg"])
    root = body.GetPrim()
    rigid = P.RigidBodyAPI.Apply(root)
    rigid.CreateRigidBodyEnabledAttr(True)
    rigid.CreateKinematicEnabledAttr(False)
    mass = P.MassAPI.Apply(root)
    mass.CreateMassAttr(BEAM_MASS)
    mass.CreateCenterOfMassAttr(Gf.Vec3f(0.))
    mass.CreateDiagonalInertiaAttr(Gf.Vec3f(*_inertia()))
    mass.CreatePrincipalAxesAttr(Gf.Quatf(1.))
    types = Sdf.ValueTypeNames
    ctrl._physx(root, "PhysxRigidBodyAPI", [
        ("physxRigidBody:solverPositionIterationCount", types.Int, 16),
        ("physxRigidBody:solverVelocityIterationCount", types.Int, 4),
        ("physxRigidBody:sleepThreshold", types.Float, 0.),
        ("physxRigidBody:stabilizationThreshold", types.Float, .001)])
    prim = _mesh(stage, path + "/mesh", *source[:3], surface)
    P.MeshCollisionAPI.Apply(prim).CreateApproximationAttr("convexHull")
    ctrl._collider(prim, grip)


def basket_boxes():
    """Disjoint local floor and four wall solids, shared by USD and rim FCL."""
    x, y, h = BASKET_SIZE
    yield "floor", (x, y, BASE), (0., 0., BASE/2)
    for sign, side in ((-1, "west"), (1, "east")):
        yield side, (WALL, y, h-BASE), (sign*(x-WALL)/2, 0., (h+BASE)/2)
    for sign, side in ((-1, "south"), (1, "north")):
        yield side, (x-2*WALL, WALL, h-BASE), (0., sign*(y-WALL)/2, (h+BASE)/2)


def _profile(stage, path, sections, material, *, loop=False, offset=(0., 0., 0.), axes=(0, 1, 2)):
    """Loft CCW rounded rectangles. A closed profile forms an open-centred ring."""
    rings = []
    for width, length, radius, z in sections:
        ring = []
        for i, (sx, sy) in enumerate(((1, 1), (-1, 1), (-1, -1), (1, -1))):
            for theta in np.linspace(i*math.pi/2, (i+1)*math.pi/2, 5):
                ring.append((sx*(width/2-radius) + radius*math.cos(theta),
                             sy*(length/2-radius) + radius*math.sin(theta), z))
        rings.append(ring)
    pts = np.vstack(rings)[:, axes] + offset
    n = len(rings[0])
    faces = []
    for start in range(0, len(pts) if loop else len(pts)-n, n):
        end = (start+n) % len(pts)
        for i in range(n):
            j = (i+1) % n
            faces.append([start+i, start+j, end+j, end+i])
    if not loop:
        faces.extend([list(reversed(range(n))), list(range(len(pts)-n, len(pts)))])
    _mesh(stage, path, pts, [len(f) for f in faces], [i for f in faces for i in f], material)


def _basket(stage, name, xy, plastic, trim, recess):
    from pxr import Gf, UsdGeom as G, UsdPhysics as P
    path = DEBRIS_ROOT + "/bins/" + name
    G.Xform.Define(stage, path).AddTranslateOp().Set(Gf.Vec3d(*xy, FLOOR_Z_M))
    # Tapered foot, moulded sidewalls, and a separate rolled lip with a real opening.
    _profile(stage, path + "/base", [(.226,.306,.008,0.), (.232,.312,.011,.003),
                                    (.232,.312,.011,BASE)], plastic)
    _profile(stage, path + "/shell", [(.232,.312,.011,BASE), (.234,.314,.012,.081),
                                      (.220,.300,.005,.081), (.220,.300,.005,BASE)], plastic, loop=True)
    _profile(stage, path + "/lip", [(.234,.314,.012,.078), (.240,.320,.015,.080),
                                    (.240,.320,.015,.088), (.236,.316,.013,.090),
                                    (.222,.302,.006,.090), (.220,.300,.005,.089),
                                    (.220,.300,.005,.081)], trim, loop=True)
    for sign, side in ((-1, "L"), (1, "R")):
        for i, y in enumerate((-.125, -.075, -.025, .025, .075, .125)):
            _profile(stage, f"{path}/rib_{side}{i}", [(.004,.006,.001,.007), (.006,.008,.002,.015),
                     (.006,.008,.002,.079)], plastic, offset=(sign*.117, y, 0.))
        for i, x in enumerate((-.09, -.061, .061, .09)):
            _profile(stage, f"{path}/end_rib_{side}{i}", [(.006,.004,.001,.007), (.008,.006,.002,.015),
                     (.008,.006,.002,.079)], plastic, offset=(x, sign*.157, 0.))
        # Extrude along Y with a cyclic axis permutation to preserve winding.
        _profile(stage, path + "/grip_" + side, [(.029,.108,.009,-.002), (.029,.108,.009,.002),
                 (.017,.094,.006,.002), (.017,.094,.006,-.002)], trim,
                 offset=(0., sign*.158, .059), axes=(1, 2, 0), loop=True)
        _profile(stage, path + "/pocket_" + side, [(.018,.095,.006,-.0005), (.018,.095,.006,.0005)],
                 recess, offset=(0., sign*.157, .059), axes=(1, 2, 0))
    # Invisible rectangular meshes keep renderers and geometry exporters cube-free.
    G.Scope.Define(stage, path + "/colliders")
    faces = [0,1,3,2, 4,6,7,5, 0,4,5,1, 2,3,7,6, 0,2,6,4, 1,5,7,3]
    for label, dims, center in basket_boxes():
        pts = v1.CORNERS * np.asarray(dims)/2 + center
        prim = _mesh(stage, path + "/colliders/" + label, pts, [4]*6, faces)
        P.MeshCollisionAPI.Apply(prim).CreateApproximationAttr("convexHull")
        ctrl._collider(prim)


def prepare_central_debris_usd(stage, manifest=None):
    """Embed all geometry and materials in a fresh debris subtree. No USD references."""
    from physics_recording import resolve_body_paths
    from pxr import UsdGeom as G
    if manifest is None:
        manifest = central_incident_manifest()
    if manifest != central_incident_manifest((p["beam_id"], *p["initial_xyz"][:2],
                                              p["yaw_deg"], p["basket"]) for p in manifest["parts"]):
        raise ValueError("Inconsistent incident dimensions, grounding or body names")
    if stage.GetPrimAtPath(DEBRIS_ROOT):
        raise ValueError("Debris subtree already exists")
    # A fresh OpenUSD stage defaults to centimetres and Y up. Preserve authored
    # stage metadata when installing the subtree into the A42 scene.
    if not stage.HasAuthoredMetadata("metersPerUnit"):
        G.SetStageMetersPerUnit(stage, 1.)
    if not stage.HasAuthoredMetadata("upAxis"):
        G.SetStageUpAxis(stage, G.Tokens.z)
    G.Xform.Define(stage, DEBRIS_ROOT)
    G.Scope.Define(stage, DEBRIS_ROOT + "/bins")
    materials = DEBRIS_ROOT + "/materials/"
    G.Scope.Define(stage, materials[:-1])
    grip = ctrl._friction(stage, materials + "beam_contact")
    sources, surfaces = {}, {}
    for part in manifest["parts"]:
        key = part["beam_id"]
        if key not in sources:
            sources[key] = _beam_source(key)
            surface = ctrl._surface(stage, materials + f"beam_{key}", BEAM_COLORS[key], 0.)
            surface.ComputeSurfaceSource()[0].GetInput("roughness").Set(.55)
            surfaces[key] = surface
        _beam(stage, part, sources[key], surfaces[key], grip)
    plastic = ctrl._surface(stage, materials + "molded_teal", (.028,.105,.139), 0.)
    trim = ctrl._surface(stage, materials + "edge", (.070,.215,.255), 0.)
    recess = ctrl._surface(stage, materials + "recess", (.012,.037,.049), 0.)
    for name, xy in manifest["basket_centers_xy"].items():
        _basket(stage, name, xy, plastic, trim, recess)
    names = [p["name"] for p in manifest["parts"]]
    paths = resolve_body_paths(stage, DEBRIS_ROOT, names)
    g.require(paths == [DEBRIS_ROOT + "/" + name for name in names], "Unexpected replay paths")
    return dict(resolved_body_paths=paths, beams={str(i): s[3] for i, s in sources.items()},
                grip=dict(static_friction=1.6, dynamic_friction=1.4, restitution=0., combine="max"),
                contact_offset_m=.002, rest_offset_m=0.,
                collider_scope="Convex hull fills beam recesses. Each basket uses five static boxes.")


# The nominal corridor route uses body +X as forward. Pitch is positive nose down.
PICK_HEADINGS = (67., 116., -20.)
# TCP forward, world Z, base Z, pitch degrees, fraction of the initial wrist yaw.
ARCH = ((.420,.006,.280,9.,1.), (.425,.068,.280,9.,1.), (.463,.163,.280,8.,1.),
        (.475,.290,.285,6.,1.), (.460,.393,.295,3.,.65), (.418,.450,.300,0.,.25),
        (.320,.460,.300,0.,0.))
DROP = (.500, .055, .270, 9., 1.)
GRASP_OFFSET = BEAM_Z - ARCH[0][1]
CARRY_SEED = (0., 1.807, -1.096, 0., .947, 0.)
HELD_SIZE = (.153, .026, .031)


def _stance(xy, yaw, reach):
    return [xy[0]-reach*math.cos(yaw), xy[1]-reach*math.sin(yaw), yaw]


def _stances(part, heading):
    pick = _stance(part["initial_xyz"], math.radians(heading), ARCH[0][0])
    xy = BASKETS[part["basket"]]
    drop = _stance(xy, 0. if xy[0] > g.X else math.pi, DROP[0])
    return pick, drop


def _basket_path(name):
    return DEBRIS_ROOT + "/bins/" + name


def _rim(name):
    center = np.array([*BASKETS[name], FLOOR_Z_M])
    return g.combine(*(g.box_item(_basket_path(name) + "/colliders/" + label, dims, center + pos)
                       for label, dims, pos in basket_boxes() if label != "floor"))


def _beam_hull(stage, part):
    """Use the same point cloud as the authored convex collision approximation."""
    path = DEBRIS_ROOT + "/" + part["name"] + "/mesh"
    pts = np.asarray(stage.GetPrimAtPath(path).GetAttribute("points").Get(), dtype=float)
    hull = ConvexHull(pts)
    ids, faces = np.unique(hull.simplices, return_inverse=True)
    return g.Mesh(dict(prim=path, body=part["name"], group="beam", body_rest=np.eye(4),
                       points=pts[ids], triangles=faces.reshape(-1, 3)))


def _initial_beam(mesh, part):
    pose = g.se2(*part["initial_xyz"][:2], math.radians(part["yaw_deg"]))
    pose[2, 3] = part["initial_xyz"][2]
    return g.Group([mesh], [pose])


class PiperKinematics:
    """Actual USD link frames, joint limits and conservative visual + collision hulls."""

    def __init__(self):
        from pxr import Usd
        stage = Usd.Stage.Open(str(v1.PIPERGO2_ASSET))
        root = stage.GetDefaultPrim()
        self.ik = ctrl.PiperArmIK(root)
        self.ik.position_tolerance_m = 1e-6
        self.ik.angle_tolerance_rad = 1e-5
        self.tree = v1.joint_tree(root)
        self.by_child = {j.child: (name, j) for name, j in self.tree.items()}
        self.links = {name: g.Mesh(dict(prim=v1.PIPERGO2_ROOT + "/" + name, body=name,
            group="pipergo2", points=pts, triangles=faces, body_rest=rest))
            for name, (pts, faces, rest) in v1.link_hulls(stage, root).items()}
        g.require({"Head_upper", "Head_lower", "trunk", "base"} <= self.links.keys(),
                  "Missing head or torso hull")
        self.chassis = {}

    def _pose(self, z, pitch):
        # As in the v1 walking template, set the lowest foot hull at +5 mm.
        # Solve front and rear flexion independently when pitching the chassis.
        if (z, pitch) in self.chassis:
            return self.chassis[z, pitch]
        base = np.eye(4)
        base[2, 3] = z
        base[:3, :3] = Rotation.from_euler("y", pitch, degrees=True).as_matrix()
        poses = {"base": base}
        for leg in ("FL", "FR", "RL", "RR"):
            def sole(flexion):
                tf = base
                for link, value in zip(("hip", "thigh", "calf", "foot"),
                                       (0., flexion + .05, -2*flexion, 0.)):
                    name = leg + "_" + link
                    tf = tf @ self.tree[name + "_joint"].relative(value)
                    poses[name] = tf
                return np.min(self.links[name].points @ tf[2, :3] + tf[2, 3]) - .005
            sole(brentq(sole, .42, 1.36))
        for name in ("trunk", "Head_upper", "Head_lower", "box", "piper_base_link"):
            joint = self.by_child[name][1]
            poses[name] = poses[joint.parent] @ joint.relative()
        self.chassis[z, pitch] = poses
        return poses

    def robot(self, z, pitch, q, gap):
        poses = self._pose(z, pitch).copy()
        for key, value in zip((*v1.ARM_NAMES, "piper_j6_to_gripper_base", *v1.JAW_NAMES),
                              (*q, 0., gap/2, -gap/2)):
            joint = self.tree[key]
            g.require(joint.limits[0] <= value <= joint.limits[1], "Joint outside limits " + key)
            poses[joint.child] = poses[joint.parent] @ joint.relative(value)
        return g.Group(list(self.links.values()), [poses[n] for n in self.links])

    def solve(self, target, yaw, seed):
        x, z, base_z, pitch, fraction = target
        mount = self._pose(base_z, pitch)["piper_base_link"]
        goal = np.eye(4)
        goal[:3, 3] = [x, 0., z]
        # Tool Y closes across the narrow width. Use the equivalent tool X
        # heading nearest the neutral wrist.
        goal[:3, :3] = ctrl._down(math.pi + yaw*fraction)
        rel = np.linalg.inv(mount) @ goal
        q = self.ik.solve(seed, rel[:3, 3], rel[:3, :3], iterations=90)
        tcp = mount @ self.ik.forward(q)[0]
        dp = 1000*float(np.linalg.norm(tcp[:3, 3] - goal[:3, 3]))
        da = math.degrees(Rotation.from_matrix(tcp[:3, :3] @ goal[:3, :3].T).magnitude())
        return q, tcp, dict(tcp_target_local_xy_world_z_m=goal[:3, 3].tolist(),
            tool_yaw_relative_deg=math.degrees(yaw*fraction), base_z_m=float(base_z),
            nose_down_deg=float(pitch), arm_rad=q.tolist(), position_error_mm=dp,
            angle_error_deg=da, passed=dp < 1. and da < 1.)

    def waypoint(self, target, solution, stance, mesh, grasp, *, basket=None, carry=False):
        q, tcp, ik = solution
        gap = .068 if basket else BEAM_SIZE[1]
        transform = g.se2(*stance)
        robot = self.robot(*target[2:4], q, gap).moved(transform)
        # Exclude the fixed mounting flange from the moving arm. Include both
        # fingers, the entire wrist, all leg links, head, trunk and mount box.
        arm = robot.subset(lambda m: m.body.startswith(("piper_link", "piper_gripper")))
        body = robot.subset(lambda m: not m.body.startswith("piper_"))
        checks = dict(arm_body=g.simple_pair(arm, body, .040 if basket else .020))
        beam = g.Group([mesh], [transform @ tcp @ grasp])
        if basket:
            rim = _rim(basket)
            checks["arm_rim"] = g.simple_pair(arm, rim, .035)
            checks["beam_rim"] = g.simple_pair(beam, rim, .035)
        else:
            checks["beam_body"] = g.simple_pair(beam, body, .050 if carry else .035)
        return dict(ik, jaw_gap_m=gap, **checks,
                    passed=ik["passed"] and all(r["passed"] for r in checks.values()))

    def manipulation(self, initial, part, heading):
        mesh, = initial.meshes
        pick, drop = _stances(part, heading)
        yaw = math.remainder(math.radians(part["yaw_deg"]) - pick[2], math.pi)
        solution = self.solve(ARCH[0], yaw, [0., 3., -1.9, 0., .35, -yaw])
        # The jaws permit a half-turn, but the actual beam hull need not be
        # symmetric. Freeze the full beam-to-TCP transform at the solved pick.
        grasp = np.linalg.inv(g.se2(*pick) @ solution[1]) @ initial.m[0]
        samples = [self.waypoint(ARCH[0], solution, pick, mesh, grasp)]
        for i, (a, b) in enumerate(zip(ARCH, ARCH[1:])):
            for j in range(1, 11):
                target = np.asarray(a) + (np.subtract(b, a) * (j/10))
                last = i == len(ARCH)-2 and j == 10
                solution = self.solve(target, yaw, CARRY_SEED if last else solution[0])
                samples.append(self.waypoint(target, solution, pick, mesh, grasp, carry=last))
        tcp = solution[1]
        local = np.linalg.inv(_held_pose(tcp)) @ tcp @ grasp
        extent = np.max(abs(mesh.points @ local[:3,:3].T + local[:3,3]), axis=0)
        slack = 1000*(np.asarray(HELD_SIZE)/2 - extent)
        g.require(np.all(slack >= 0.), "Carried hull outside transit envelope")
        # The two wrist directions differ by pi, and both place the long axis along Y.
        basket_yaw = math.pi/2 - drop[2]
        solution = self.solve(DROP, basket_yaw, [0., 3., -2., 0., .7, -basket_yaw])
        release = self.waypoint(DROP, solution, drop, mesh, grasp, basket=part["basket"])
        return dict(passed=all(r["passed"] for r in [*samples, release]),
                    pick_xy_yaw=pick, drop_xy_yaw=drop, basket=part["basket"],
                    beam_to_tcp=grasp.tolist(), envelope_slack_xyz_mm=slack.tolist(),
                    pick=samples[0], lift=samples[1:-1], carry=samples[-1], drop=release)

    def templates(self):
        tucked = self.robot(.30, 0., v1.ARM_TUCKED, 0.)
        q, tcp, ik = self.solve(ARCH[-1], 0., CARRY_SEED)
        g.require(ik["passed"], "Invalid loaded template")
        raised = self.robot(.30, 0., q, BEAM_SIZE[1])
        envelope = g.box_item(DEBRIS_ROOT + "/held_beam_envelope", HELD_SIZE, (0.,0.,0.))
        return tucked, g.combine(raised, envelope.moved(_held_pose(tcp))), ik


def _held_pose(tcp):
    # Carry the offset measured at the floor pick through the *solved* TCP.
    return tcp @ np.array([[-1.,0.,0.,0.], [0.,1.,0.,0.], [0.,0.,-1.,-GRASP_OFFSET], [0.,0.,0.,1.]])


def _basket_envelopes():
    # A full outer box is conservative for unrelated traffic. It is not the USD collider.
    return {name: g.box_item(_basket_path(name), BASKET_SIZE, [*xy, FLOOR_Z_M+BASKET_SIZE[2]/2])
            for name, xy in BASKETS.items()}


def _recordings():
    yield PRE12, 8120
    if FULL121.exists():
        yield FULL121, 16638


def _read_traffic(run, count, meshes, piper, r1robot):
    """Validate every capture, then gather the matrices actually used by the mesh inventory."""
    manifest = g.read(run / "recording_manifest.json")
    g.require(manifest["status"] == "closed" and manifest["capture_stride"] == 12
              and manifest["frame_count"] == count, "Incomplete recording " + run.name)
    owners = {path: actor["actor"] for actor in manifest["actors"] for path in actor["body_paths"]}
    props = manifest["prop_paths"]
    # The 2,720-row export predates the extra robots. Bind their USD hulls by
    # absolute link path, never by a suffix or the rest pose of a moving body.
    extra = r1robot.meshes + (piper.meshes if run == PRE12 else [])
    links = [m.body for m in meshes] + [m.path for m in extra]
    body = sorted(set(links) - set(props))
    actors = {owners[k] for k in body}
    g.require(actors == set(owners.values()) - {"pipergo2_debris"} and set(props) <= set(links),
              "Missing traffic geometry")
    owners.update(dict.fromkeys(props, "payload_and_deck"))
    steps = np.empty(count, dtype=np.int64)
    pose = np.empty((count, len(body), 7))
    matrices = np.empty((len(body)+len(props), count, 4, 4))
    digest = hashlib.sha256()
    with (run / manifest["frames"]["file"]).open("rb") as stream:
        for i, line in enumerate(stream):
            digest.update(line)
            f = json.loads(line)
            g.require(i < count and f["frame_index"] == i and
                      (0 < f["physics_step"]-steps[i-1] <= 12 if i else f["physics_step"] == 0),
                      "Invalid capture clock")
            steps[i] = f["physics_step"]
            b, p = f["body_world_pose7_xyzw"], f["prop_world_matrix4x4"]
            pose[i] = [b[k] for k in body]
            matrices[len(body):, i] = [p[k] for k in props]
    g.require(i+1 == count and steps[-1] == manifest["last_physics_step"]
              and digest.hexdigest() == manifest["frames"]["sha256"], "Recording digest or count")
    for i, vectors in enumerate(pose.transpose(1, 0, 2)):
        matrices[i, :, :3, :3] = Rotation.from_quat(vectors[:, 3:]).as_matrix()
        matrices[i, :, :3, 3] = vectors[:, :3]
        matrices[i, :, 3] = [0., 0., 0., 1.]
    g.require(np.isfinite(matrices).all(), "Nonfinite traffic pose")
    info = dict(directory=run.name, frames=count, capture_stride=12,
                last_physics_step=int(steps[-1]), frames_sha256=digest.hexdigest(),
                meshes=len(links), actor_meshes={a: sum(owners[k] == a for k in links)
                                                for a in sorted(actors | {"payload_and_deck"})})
    return info, steps, dict(zip(body + props, matrices)), meshes + extra, links, owners


def _traffic_minimum(box, meshes, transforms, links, owners, steps, bounds):
    """Global minimum over mesh x capture. Prune only using proven AABB lower bounds."""
    minima = bounds.min(axis=1)
    closest = g.Minimum()
    for i in np.argsort(minima):
        if minima[i] > closest.distance + 1e-10:
            break
        mesh, link = meshes[i], links[i]
        # A parked rigid body often repeats the exact same transform for many frames.
        frames = np.flatnonzero(bounds[i] <= closest.distance + 1e-10)
        poses = transforms[link]
        _, unique = np.unique(poses[frames, :3].reshape(len(frames), 12), axis=0, return_index=True)
        frames = frames[unique]
        for j in frames[np.argsort(bounds[i, frames])]:
            if bounds[i, j] > closest.distance + 1e-10:
                break
            sample = dict(frame_index=int(j), physics_step=int(steps[j]), actor=owners[link], body=link)
            closest.check(g.Group([mesh], poses[j:j+1]), box, sample)
    row = closest.result(.080)
    row["actor_aabb_lower_mm"] = {
        actor: 1000*float(min(d for d, k in zip(minima, links) if owners[k] == actor))
        for actor in sorted({owners[k] for k in links})}
    return row


def _traffic(info, steps, transforms, meshes, links, owners):
    # Rotate each mesh's *local* bounding box at every measured pose. Keep
    # the full frame dimension until FCL has eliminated all possible closer pairs.
    bins = _basket_envelopes()
    centers = np.array([b.m[0, :3, 3] for b in bins.values()])
    bounds = np.empty((len(bins), len(meshes), len(steps)))
    for i, (mesh, key) in enumerate(zip(meshes, links)):
        tf = transforms[key]
        center = tf[:, :3, :3] @ mesh.center + tf[:, :3, 3]
        extent = abs(tf[:, :3, :3]) @ mesh.extent + np.asarray(BASKET_SIZE)/2
        gap = np.maximum(abs(center - centers[:, None]) - extent, 0.)
        bounds[:, i] = np.sqrt(np.einsum("ijk,ijk->ij", gap, gap))
    result = {name: _traffic_minimum(box, meshes, transforms, links, owners, steps, b)
              for (name, box), b in zip(bins.items(), bounds)}
    return dict(info, baskets=result, passed=all(r["passed"] for r in result.values()))


def _scene_rows(folder):
    ready = g.read(folder / "scene_geometry_ready.json")
    path = folder / "scene_geometry.json"
    g.require(ready["passed"] and ready["complete_factory_environment"] and
              r1.digest(path) == ready["sha256"], "Unverified scene " + folder.name)
    rows = g.load_geometry(path)["visible_meshes"]
    g.require(len(rows) == ready["meshes"] == 2720, "Incomplete factory mesh inventory")
    return rows, ready["sha256"]


def _scene():
    rows, digest = _scene_rows(PRE12)
    sources = {PRE12.name: digest}
    if FULL121.exists():
        # The merged presentation uses the prefix scene and measured link poses
        # before and after the seam. Its own directory has no geometry JSON.
        source = g.read(FULL_SOURCE / "recording_manifest.json")["initial_scene"]
        g.require(g.read(FULL121 / "recording_manifest.json")["initial_scene"] == source and
                  r1.digest(FULL121 / source["file"]) == source["sha256"], "Wrong Full121 scene")
        other, sources[FULL_SOURCE.name] = _scene_rows(FULL_SOURCE)
        for a, b in zip(rows, other, strict=True):
            for key in ("prim", "body", "group", "object", "body_rest", "points",
                        "triangles", "analytic_primitive"):
                g.require(np.array_equal(a.get(key), b.get(key)), "Full121 geometry changed " + a["prim"])
        del other
    with (PRE12 / "physics_frames.jsonl").open("rb") as stream:
        for line in stream:
            f = json.loads(line)
            if f["physics_step"] >= 240:
                break
    g.require(f["physics_step"] == 240 and f["tray_owner"] == "zmrobo", "Missing opening pose")
    poses = g.frame_poses(f)
    meshes = [g.Mesh(row) for row in rows]
    world = g.measured(meshes, poses, stationary=True)
    boxes = np.stack([world.lo, world.hi], axis=1)
    ground = g.floor_decal_indices(rows, boxes) | g.floor_sheet_indices(rows, boxes)[0]
    ground.update(i for i, m in enumerate(meshes) if m.path == "/World/Floor"
                  or "/Stage/Floor/" in m.path and boxes[i, 1, 2] < .001)
    floor, = [world.hi[i, 2] for i in ground if meshes[i].path == "/World/Floor"]
    g.require(abs(floor-FLOOR_Z_M) < 1e-6, "Floor height changed")
    fixed = [m for i, m in enumerate(meshes) if i not in ground and m.body not in poses]
    moving = [m for m in meshes if m.body in poses]
    cables = [m.path for m in fixed if m.path.endswith(("/Cable1", "/Cable2"))]
    g.require(len(cables) == 12 and any("/Bench/" in m.path for m in fixed)
              and any("ControlCabinet" in m.path for m in fixed), "Incomplete industrial cells")
    info = dict(scene_sha256=sources, scene_meshes=len(meshes), static_meshes=len(fixed),
                support_exclusions=[meshes[i].path for i in sorted(ground)], cables=cables,
                measured_floor_z_m=float(floor), opening_step=f["physics_step"],
                opening_sha256=hashlib.sha256(line).hexdigest())
    return info, g.measured(g.partition_static(fixed), {}, stationary=True), g.measured(moving, poses), poses


def _lanes(assembly):
    from layout import PATROLS
    gate = g.read(g.CERT)
    params, layout = gate["certified_parameters"], gate["layout"]
    start = params["assembly_initial_xy_yaw"]
    pickup = params["pickup_xy_yaw"][:2]
    # Same empty-approach allowance as r1pro_scene_geometry.obstacles.
    reach = max(.75, tail.radius(assembly.moved(np.linalg.inv(g.se2(*start))))) + .02
    paths = dict(aliengo=(layout["dog_route_xy"], layout["dog_moving_swept_radius_m"], 1.65),
                 cart=([params["cart_start_xy"], params["cart_end_xy"]], g.RADIUS+g.TRACK, g.H_HI),
                 assembly=([start[:2], [pickup[0], start[1]], pickup], reach, 2.2))
    for name, p in PATROLS.items():
        paths[name] = ([[p["x"], y] for y in sorted(p["ends_y"])], layout["patrol_swept_radius_m"], 1.65)
    obstacles, checks = {}, {}
    for label, (xy, radius, top) in paths.items():
        legs = list(zip(xy, xy[1:]))
        obstacles[label] = g.combine(*(g.lane_sweep(a, b, radius, f"{label}/leg{i}", top)
                                       for i, (a, b) in enumerate(legs)))
        results = {}
        for name, box in _basket_envelopes().items():
            result = g.simple_pair(box, obstacles[label], .080)
            # Cross-check GJK round caps with exact XY segment-to-box distance.
            gaps = [np.maximum(np.maximum(box.lo[0,:2]-np.maximum(a,b),
                                          np.minimum(a,b)-box.hi[0,:2]), 0.) for a,b in legs]
            exact = 1000*(min(np.linalg.norm(d) for d in gaps)-radius)
            result.update(analytic_clearance_mm=float(exact),
                          passed=bool(result["passed"] and exact >= 80.))
            results[name] = result
        checks[label] = dict(radius_m=radius, waypoints_xy=xy, baskets=results,
                             passed=all(r["passed"] for r in results.values()))
    return checks, g.combine(*(obstacles[k] for k in PATROLS))


def _tail_template(assembly):
    # Use the measured post-release links from the existing Gate 3 screen.
    ref = g.read(EVIDENCE / "gate3_post_geometry_certificate.json")["tail_screen"]
    frames = tail.SEED / "physics_frames.jsonl"
    g.require(r1.digest(frames) == ref["source_frames_sha256"], "Tail seed recording changed")
    with frames.open("rb") as stream:
        for i, line in enumerate(stream):
            if i*12 == ref["source_step"]:
                break
    f = json.loads(line)
    g.require(f["physics_step"] == ref["source_step"], "Missing Action 119 seed")
    poses = g.frame_poses(f)
    robot = g.measured(assembly.meshes, poses).moved(np.linalg.inv(g.horizontal(poses[g.ASSEMBLY])))
    return robot, dict(source_step=f["physics_step"], frames_sha256=ref["source_frames_sha256"])


def _alternative_routes(parked, assembly, r1robot, tucked, bins):
    ref = r1.load_certificate()
    routes = ref["opening_inspection"]["routes"]
    cart = parked.subset(lambda m: m.kind in g.LOAD | {"e2e_logistics:zm_robot", "owned_cart_display"})
    lift = np.eye(4)
    lift[2, 3] = ref["base_z_m"]
    inspections = {}
    for skill, actor in (("cart_inspect_corridor", cart), ("assembly_inspect_corridor", assembly),
                         ("r1pro_inspect_corridor", r1robot.moved(lift))):
        path = routes[skill]["waypoints"]
        if skill != "r1pro_inspect_corridor":
            actor = actor.moved(np.linalg.inv(g.se2(*path[0])))
        inspections[skill] = v1._sweep(actor, path, bins, .080)
    patrol = v1.load_certificate()["patrol_route"]["waypoints"]
    inspections["pipergo2_inspect_corridor"] = v1._sweep(tucked, patrol, bins, .080)
    robot, seed = _tail_template(assembly)
    allowance = tail.tracking(robot, tail_routes.TRACK_XY, tail_routes.TRACK_YAW)
    variants = {}
    for mode in tail_routes.TAIL_ENDS:
        route = tail_routes.route(mode)
        if mode == "stay":
            row = g.simple_pair(robot.moved(g.se2(*route[0])), bins, .080)
            row.update(rigid_continuous_lower_bound_mm=row["min_mm"], sampling_allowance_mm=0.)
        else:
            row = v1._sweep(robot, route, bins, .080)
        corrected = row["rigid_continuous_lower_bound_mm"] - allowance*1000
        row.update(waypoints=route, tracking_allowance_mm=allowance*1000, corrected_lower_bound_mm=corrected,
                   passed=row["passed"] and corrected >= 80.)
        variants[mode] = row
    return dict(opening=inspections, tail119=variants, tail_seed=seed)


def _sweep(template, path, world, margin):
    # Tighter than v1 spacing, particularly for the turn approaching part_1.
    samples = [tuple(path[0])]
    for a, b in zip(path, path[1:]):
        samples.extend(g.segment(a, b, spacing=.020, angle=math.radians(2.))[1:])
    row = g.route_minimum(template, samples, world, margin, refine=True)
    return dict(row, waypoints=path, passed=row["passed"] and
                row["rigid_continuous_lower_bound_mm"] >= margin*1000)


def _itinerary(parts):
    """Seven legs for this incident. Escape parallel to each rim before turning away."""
    south = [(3.20, -3.05), (g.X, -3.05)]
    approaches = [south, [(1.97, 1.48)], [(1.01, 3.84)]]
    loaded_via = [(g.X, .89), (1.15, 3.39), (g.X, 3.39)]
    start = STANDBY
    for i, (part, heading, via, turn) in enumerate(zip(parts, PICK_HEADINGS, approaches, loaded_via,
                                                      strict=True)):
        pick, drop = _stances(part, heading)
        yield "to_" + part["name"], "tucked", i, v1._turn_walk(start, via, pick)
        yield "to_" + part["basket"], "loaded", i+1, v1._turn_walk(pick, [turn], drop)
        start = drop
    retreat = [(1.95, 3.91), (g.X, 3.91), *reversed(south)]
    yield "return", "tucked", len(parts), v1._turn_walk(start, retreat, STANDBY)


def _recovery_routes(parts, beams, world, tucked, loaded):
    routes = {}
    for label, mode, count, path in _itinerary(parts):
        # Collected parts lie wholly inside the six conservative outer solids.
        obstacles = g.combine(world, *beams[count:])
        result = _sweep(loaded if mode == "loaded" else tucked, path, obstacles, .060)
        routes[label] = dict(result, template=mode, uncollected=[p["name"] for p in parts[count:]])
    return routes


DETECTION_WINDOW = (-1.06, -.75)


def _camera(steps, trunk, stage, part):
    from pxr import Usd, UsdGeom as G
    source = Usd.Stage.Open(str(ALIEN_ASSET))
    camera = G.Camera(source.GetDefaultPrim().GetChild("trunk").GetChild("Camera"))
    intrinsics = camera.GetCamera(0)
    mount = np.asarray(camera.GetLocalTransformation()).T
    near, far = camera.GetClippingRangeAttr().Get()
    window = intrinsics.frustum.window
    g.require(near == 1. and camera.GetProjectionAttr().Get() == "perspective", "Changed camera")
    mesh = G.Mesh.Get(stage, DEBRIS_ROOT + "/" + part["name"] + "/mesh")
    world = np.asarray(mesh.ComputeLocalToWorldTransform(0)).T
    pts = np.asarray(mesh.GetPointsAttr().Get(), dtype=float) @ world[:3,:3].T + world[:3,3]
    pts = np.vstack([part["initial_xyz"], pts])

    def project(base):
        view = np.linalg.inv(base @ mount)
        p = pts @ view[:3,:3].T + view[:3,3]
        d = -p[:,2]
        uv = p[:,:2] / d[:,None]
        # Positive slack for each of the six linear frustum half-spaces.
        gaps = np.column_stack((d-near, far-d, p[:,:2]-d[:,None]*window.min,
                                d[:,None]*window.max-p[:,:2]))
        inside = np.min(gaps, axis=1) >= 0.
        return dict(y_m=float(base[1,3]), center_depth_m=float(d[0]), center_xy_over_depth=uv[0].tolist(),
                    center_inside=bool(inside[0]), vertices_inside=int(inside[1:].sum()),
                    depth_range_m=[float(d.min()), float(d.max())],
                    min_plane_slack_m=gaps.min(axis=0).tolist())

    start, end = DETECTION_WINDOW
    # Every Pre12 frame on the +Y approach within the lane and facing within 10 degrees.
    ix = np.flatnonzero((abs(trunk[:,0,3]-g.X) <= .16) & (trunk[:,1,3] >= start)
                        & (trunk[:,1,3] <= end) & (trunk[:,1,0] >= math.cos(math.radians(10))))
    g.require(len(ix) > 1 and np.all(np.diff(ix) == 1), "No contiguous outbound patrol evidence")
    captures = [dict(project(trunk[i]), physics_step=int(steps[i])) for i in ix]
    # Lock the measured mid-window height and roll/pitch, align to the nominal
    # lane, and translate. Each plane inequality is affine in y for every vertex.
    # Thus the two endpoint tests prove inclusion throughout the closed interval.
    mid = ix[np.argmin(abs(trunk[ix,1,3] - (start+end)/2))]
    attitude = np.linalg.inv(g.horizontal(trunk[mid])) @ trunk[mid]
    endpoints = [project(g.se2(g.X, y, math.pi/2) @ attitude) for y in DETECTION_WINDOW]
    count = len(pts)-1
    passed = all(r["vertices_inside"] == count and r["center_inside"] for r in endpoints + captures)
    return dict(passed=passed, prim=TRUNK + "/Camera", asset=str(ALIEN_ASSET), near_clip_m=near,
                far_clip_m=far, focal_length_mm=intrinsics.focalLength,
                aperture_mm=[intrinsics.horizontalAperture, intrinsics.verticalAperture],
                fov_deg=[intrinsics.horizontalFieldOfView, intrinsics.verticalFieldOfView],
                camera_to_trunk=mount.tolist(), detection_window_y_m=list(DETECTION_WINDOW),
                target=part["name"], vertices=count, nominal_attitude_step=int(steps[mid]),
                nominal_attitude=attitude.tolist(), nominal_endpoints=endpoints,
                measured_frames=captures,
                scope="All vertices at fixed measured mid-window attitude along +Y. "
                      "Pre12 also tests all vertices at each measured outbound attitude. "
                      "Geometric frustum only, without occlusion or pixel detection.")


# Routes include the final reorientation at home. Unwrapped angles specify
# which half of a turn is safe near the west cabinet and the east parking pad.
HOMES = {"aliengo": [3.85, -1.06, math.pi], "r1pro": [2.62, -2.27, math.pi],
         "t1_quanta_assembly": [-.22, 1.48, 0.], "zm_cart": [1.48, -4.65, math.pi/2],
         "pipergo2": STANDBY}


def patrol_plan(actor, phase):
    """Return the same heading-first itinerary used by the native executor."""
    home = HOMES[actor]
    pi, x = math.pi, g.X
    discovery = phase == "discovery"
    if actor == "t1_quanta_assembly":
        # Enter from the west between the first two possible obstructions.
        # Inspect both directions without ever stepping across either one.
        y = 1.38 if discovery else -1.06
        path = [home, [x, 1.48, 0.], [x, 1.48, -pi/2], [x, y, -pi/2], [x, y, pi/2]]
        if discovery:
            path.append([x, 1.48, pi/2])
            scans = [3, 5]
        else:
            path += [[x, -.22, pi/2], [x, 3.6, pi/2], [x, 3.6, 3*pi/2], [x, 1.48, 3*pi/2]]
            scans = [5, 7]
        path += [[x, 1.48, pi], [home[0], home[1], pi], home]
    else:
        y = {"aliengo": -.22, "r1pro": -.22, "zm_cart": -.72, "pipergo2": -.22}[actor]
        if actor == "pipergo2":
            approach = [[3.20, -3.05], [x, -3.05]]
        elif actor == "zm_cart":
            # The loaded deck corners sweep into a table at the deep pivot.
            approach = []
        else:
            approach = [[x, home[1]]]
        via = approach + [[x, y] if discovery else [x, -.22]]
        if not discovery:
            via.append([x, 3.60])
        path = v1._turn_walk(home, via + approach[::-1], home)
        first = next(i for i, p in enumerate(path) if p[:2] == via[len(approach)])
        scans = [first] if discovery else [first, first+2]
        if actor == "aliengo":
            path[-1][2] = -pi
        if actor == "r1pro":
            # Keep the virtual yaw coordinate within +/- pi of the spawn.
            for point in path[first + (1 if discovery else 2):-1]:
                point[2] += 2*pi
    return dict(waypoints=path, inspection_indices=scans, scan_ticks=360,
                yaw_rate_limit_rad_s=.60 if actor == "aliengo" else .70)


def _patrols(parked, factory, outer, r1park, tucked, bins, beams):
    groups = {"aliengo": {"e2e_logistics:aliengo"},
              "t1_quanta_assembly": {"e2e_logistics:quanta_assembly"},
              "zm_cart": g.LOAD | {"e2e_logistics:zm_robot", "owned_cart_display"}}
    bodies = {actor: parked.subset(lambda m: m.kind in kinds) for actor, kinds in groups.items()}
    # The deck/prop recorder stores float32 matrices, not unit quaternions.
    # Restore SO(3) before FCL distance queries so inverse transforms are rigid.
    cart = bodies["zm_cart"]
    matrices = cart.m.copy()
    rotation = Rotation.from_matrix(matrices[:, :3, :3]).as_matrix()
    g.require(np.max(abs(rotation-matrices[:, :3, :3])) < 1e-6, "Non-rigid cart prop transform")
    matrices[:, :3, :3] = rotation
    bodies.update(zm_cart=g.Group(cart.meshes, matrices), r1pro=r1park, pipergo2=tucked.moved(g.se2(*STANDBY)))
    others = parked.subset(lambda m: not any(m.kind in s for s in groups.values()))
    results = {}
    for actor, home in HOMES.items():
        print("Checking both patrols for", actor, flush=True)
        robot = bodies[actor].moved(np.linalg.inv(g.se2(*home)))
        bystanders = g.combine(outer, others, *(b for k,b in bodies.items() if k != actor))
        routes = {}
        for phase in ("discovery", "verification"):
            plan = patrol_plan(actor, phase)
            path = plan["waypoints"]
            checks = dict(factory=_sweep(robot, path, factory, .080),
                          bystanders=_sweep(robot, path, bystanders, .080),
                          baskets=_sweep(robot, path, bins, .080))
            stops = []
            if phase == "discovery":
                checks["uncollected"] = _sweep(robot, path, g.combine(*beams), .080)
                for index in plan["inspection_indices"]:
                    pose = robot.moved(g.se2(*path[index]))
                    stops.append({f"part_{i}": g.simple_pair(pose, beam, .200) for i, beam in enumerate(beams)})
            bound = min(r["rigid_continuous_lower_bound_mm"] for r in checks.values())
            routes[phase] = dict(**plan, **checks, stop_clearances=stops,
                                 rigid_continuous_lower_bound_mm=bound, passed=_passed([checks, stops]))
            g.require(routes[phase]["passed"], f"{actor} {phase} failed: {routes[phase]}")
        results[actor] = dict(**routes, passed=True, home=home, meshes=len(robot.meshes),
                              parked_meshes=len(bystanders.meshes), basket_ids=list(BASKETS))
    return results


def _validate_patrols(patrols, parts):
    g.require(patrols.keys() == HOMES.keys(), "Missing central patroller")
    for actor, home in HOMES.items():
        entry = patrols[actor]
        g.require(entry["home"] == home and entry["basket_ids"] == list(BASKETS)
                  and entry["meshes"] > 0 and entry["parked_meshes"] > 0 and entry["passed"], "Patrol inventory")
        for phase in ("discovery", "verification"):
            row = entry[phase]
            plan = patrol_plan(actor, phase)
            g.require(all(row[k] == v for k,v in plan.items()), "Changed patrol plan")
            keys = ["factory", "bystanders", "baskets"]
            if phase == "discovery":
                keys.append("uncollected")
                g.require(len(row["stop_clearances"]) == len(plan["inspection_indices"]), "Missing inspection stop")
                for stop in row["stop_clearances"]:
                    g.require(set(stop) == {p["name"] for p in parts}, "Incomplete discovery stop coverage")
                    for name, measurement in stop.items():
                        _clearance(measurement, 200)
                        g.require(measurement["pair"][1] == f"{DEBRIS_ROOT}/{name}/mesh", "Wrong stop witness")
            for key in keys:
                _clearance(row[key], 80, sweep=True)
                g.require(row[key]["waypoints"] == plan["waypoints"], "Wrong patrol sweep")
            g.require(row["passed"] and row["rigid_continuous_lower_bound_mm"] ==
                      min(row[k]["rigid_continuous_lower_bound_mm"] for k in keys), "Invalid patrol bound")


def _bindings():
    import layout
    import physics_recording
    sources = [Path(__file__), Path(ctrl.__file__), Path(r1.__file__), Path(tail.__file__), Path(tail_routes.__file__),
               Path(layout.__file__), Path(physics_recording.__file__), r1.ASSET, ALIEN_ASSET,
               EVIDENCE / "gate3_post_geometry_certificate.json", v1.CERT]
    return dict(v1=v1._bindings(), files={p.name: r1.digest(p) for p in sources},
                manifests={run.name: r1.digest(run / "recording_manifest.json") for run, _ in _recordings()})


def _authored_scene(incident):
    from pxr import Usd, UsdGeom as G, UsdPhysics as P
    stage = Usd.Stage.CreateInMemory()
    G.Xform.Define(stage, "/World")
    assets = prepare_central_debris_usd(stage, incident)
    meshes = [G.Mesh(p) for p in stage.Traverse() if p.IsA(G.Mesh)]
    visible = sum(m.ComputeVisibility() != G.Tokens.invisible for m in meshes)
    static = sum(m.GetPrim().HasAPI(P.CollisionAPI) and "/bins/" in str(m.GetPath()) for m in meshes)
    g.require(visible > len(incident["parts"]) and static == 5*len(BASKETS), "USD mesh inventory")
    assets.update(visible_meshes=visible, static_colliders=static, passed=True)
    return stage, assets


def screen():
    bindings = _bindings()
    g.require(bindings["v1"]["asset_sha256"] == v1.ASSET_HASH, "Changed PiperGo2 USD")
    incident = central_incident_manifest()
    stage, assets = _authored_scene(incident)
    parts = incident["parts"]
    beams = [_initial_beam(_beam_hull(stage, p), p) for p in parts]
    kin = PiperKinematics()
    tucked, loaded, carry = kin.templates()
    sole = min(float(np.min(m.points @ tf[2, :3] + tf[2, 3]))
               for m, tf in zip(tucked.meshes, tucked.m) if m.body.endswith("_foot"))
    manipulation = {p["name"]: kin.manipulation(beam, p, heading)
                    for p, beam, heading in zip(parts, beams, PICK_HEADINGS, strict=True)}
    print("Checking factory mesh inventories and opening poses", flush=True)
    scene, factory, parked, poses = _scene()
    r1robot = r1.robot_template()
    r1park = g.Group(r1robot.meshes, [poses[m.path] for m in r1robot.meshes])
    assembly = parked.subset(lambda m: m.kind == "e2e_logistics:quanta_assembly")
    envelopes, outer = _lanes(assembly)
    boxes = _basket_envelopes()
    bins = g.combine(*boxes.values())
    baskets = {name: dict(static=g.simple_pair(factory, box, .080), envelopes={}, traffic={})
               for name, box in boxes.items()}
    for label, lane in envelopes.items():
        for name, result in lane.pop("baskets").items():
            baskets[name]["envelopes"][label] = result
    recordings = {}
    for folder, count in _recordings():
        print(f"Checking {folder.name} across {count} captures", flush=True)
        stream = _read_traffic(folder, count, parked.meshes, tucked, r1robot)
        if folder == PRE12:
            camera = _camera(stream[1], stream[2][TRUNK], stage, parts[0])
        record = _traffic(*stream)
        del stream
        for name, row in record.pop("baskets").items():
            baskets[name]["traffic"][folder.name] = row
        recordings[folder.name] = record
    for basket in baskets.values():
        basket["passed"] = all(r["passed"] for r in
                               [basket["static"], *basket["envelopes"].values(), *basket["traffic"].values()])
    print("Sweeping inspection, tail, recovery and central patrol routes", flush=True)
    alternatives = _alternative_routes(parked, assembly, r1robot, tucked, bins)
    fixed = g.combine(factory, outer, r1park)
    recovery = _recovery_routes(parts, beams, g.combine(fixed, parked, bins), tucked, loaded)
    patrols = _patrols(parked, factory, outer, r1park, tucked, bins, beams)
    data = dict(schema=SCHEMA, bindings=bindings, incident_manifest=incident, assets=assets, scene=scene,
                baskets=baskets, recordings=recordings, envelopes=envelopes, alternatives=alternatives,
                manipulation=manipulation, recovery_routes=recovery,
                templates=dict(tucked_links=len(tucked.meshes), loaded_shapes=len(loaded.meshes),
                               carry_ik=carry, held_envelope_m=list(HELD_SIZE),
                               standing_base_z_m=.300, lowest_foot_z_m=sole),
                aliengo=dict(camera=camera), central_patrollers=patrols,
                scope="FCL outer basket envelopes except open rim at release. Recorded traffic at capture "
                      "times only. Rigid SE(2) sweeps use opening poses, parked robots and outer patrol "
                      "reservations. IK and self-distances are sampled. No dynamic grasp or gait guarantee.")
    data["passed"] = _passed(data)
    data["certificate_sha256"] = v1._payload_hash(data)
    return validate(data)


def _passed(value):
    if isinstance(value, dict):
        return value.get("passed", True) is True and all(_passed(x) for x in value.values())
    if isinstance(value, list):
        return all(_passed(x) for x in value)
    return True


def _clearance(row, mm, *, sweep=False):
    g.require(row["passed"] is True and row["intersects"] is False and row["required_mm"] == mm
              and row["min_mm"] >= mm and row["distance_queries"] > 0 and len(row["pair"]) == 2
              and math.isclose(row["min_mm"], 1000*math.dist(*row["points_world_m"]), abs_tol=1e-5),
              f"Failed {mm} mm FCL clearance {row}")
    if sweep:
        bound = row["rigid_continuous_lower_bound_mm"]
        g.require(mm <= bound <= row["min_mm"] and len(row["waypoints"]) >= 1
                  and math.isclose(bound, row["min_mm"]-row["sampling_allowance_mm"], abs_tol=1e-8),
                  f"Invalid continuous bound {row}")


def _check_ik(row):
    g.require(row["passed"] is True and len(row["arm_rad"]) == 6 and
              0. <= row["position_error_mm"] < 1. and 0. <= row["angle_error_deg"] < 1.,
              f"IK residual {row}")


def _check_manipulation(part, heading, task):
    pick, drop = _stances(part, heading)
    g.require(task["pick_xy_yaw"] == pick and task["drop_xy_yaw"] == drop and
              task["basket"] == part["basket"] and len(task["lift"]) == 10*(len(ARCH)-1)-1
              and min(task["envelope_slack_xyz_mm"]) >= 0.,
              "Changed manipulation schedule")
    for label in ("pick", "lift", "carry", "drop"):
        for row in task[label] if label == "lift" else [task[label]]:
            _check_ik(row)
            _clearance(row["arm_body"], 40 if label == "drop" else 20)
            if label == "drop":
                _clearance(row["arm_rim"], 35)
                _clearance(row["beam_rim"], 35)
                g.require(row["jaw_gap_m"] == .068, "Drop requires open jaws")
            else:
                _clearance(row["beam_body"], 50 if label == "carry" else 35)
    for label, settings, stance, axis in (("pick", ARCH[0], pick, math.radians(part["yaw_deg"])),
                                          ("carry", ARCH[-1], pick, pick[2]),
                                          ("drop", DROP, drop, math.pi/2)):
        row = task[label]
        angle = stance[2] + math.radians(row["tool_yaw_relative_deg"])
        g.require(abs(math.sin(angle-axis)) < 1e-8 and row["nose_down_deg"] == settings[3] and
                  row["base_z_m"] == settings[2] and row["tcp_target_local_xy_world_z_m"] ==
                  [settings[0], 0., settings[1]], "Changed TCP or beam alignment")


def validate(data):
    """Fail closed on missing gates or margins even for a re-hashed document."""
    g.require(data["schema"] == SCHEMA and data["certificate_sha256"] == v1._payload_hash(data),
              "Central certificate schema or checksum")
    incident = central_incident_manifest()
    assets = data["assets"]
    parts = incident["parts"]
    g.require(data["incident_manifest"] == incident and assets["resolved_body_paths"] ==
              [DEBRIS_ROOT + "/" + p["name"] for p in parts] and assets["static_colliders"] == 30 and
              assets["visible_meshes"] > len(parts) and len(data["scene"]["cables"]) == 12, "Asset inventory")
    for i in (0, 1):
        g.require(assets["beams"][str(i)] == _beam_source(i)[3], "Beam provenance or physics")
    sources = [PRE12, FULL_SOURCE] if FULL121.exists() else [PRE12]
    g.require(data["scene"]["scene_sha256"] == {
        folder.name: g.read(folder / "scene_geometry_ready.json")["sha256"] for folder in sources
    }, "Changed factory scene")
    recordings = data["recordings"]
    g.require(set(recordings) == {path.name for path, _ in _recordings()}, "Traffic inventory")
    for folder, count in _recordings():
        meta = recordings[folder.name]
        manifest = g.read(folder / "recording_manifest.json")
        actors = {a["actor"] for a in manifest["actors"]} - {"pipergo2_debris"}
        g.require(meta["frames"] == count and meta["capture_stride"] == 12 and
                  set(meta["actor_meshes"]) == actors | {"payload_and_deck"} and
                  meta["frames_sha256"] == manifest["frames"]["sha256"], "Traffic inputs")
    lanes = {"aliengo", "cart", "assembly", "patrol_upper", "patrol_lower"}
    g.require(data["baskets"].keys() == BASKETS.keys() and set(data["envelopes"]) == lanes, "Basket layout")
    for name, b in data["baskets"].items():
        g.require(b["traffic"].keys() == recordings.keys() and set(b["envelopes"]) == lanes, "Coverage")
        for row in [b["static"], *b["traffic"].values(), *b["envelopes"].values()]:
            _clearance(row, 80)
            g.require(_basket_path(name) in row["pair"], "Wrong basket witness")
        for row in b["envelopes"].values():
            g.require(row["analytic_clearance_mm"] >= 80., "Lane clearance")
    alt = data["alternatives"]
    g.require(set(alt["opening"]) == {s+"_inspect_corridor" for s in ("pipergo2","r1pro","cart","assembly")}
              and set(alt["tail119"]) == set(tail_routes.TAIL_ENDS), "Missing alternate route")
    for row in [*alt["opening"].values(), *alt["tail119"].values()]:
        _clearance(row, 80, sweep=True)
    for row in alt["tail119"].values():
        g.require(row["corrected_lower_bound_mm"] >= 80. and math.isclose(row["corrected_lower_bound_mm"],
                  row["rigid_continuous_lower_bound_mm"] - row["tracking_allowance_mm"]), "Tail allowance")
    templates = data["templates"]
    _check_ik(templates["carry_ik"])
    g.require(templates["loaded_shapes"] == templates["tucked_links"]+1 >= 29 and
              math.isclose(templates["lowest_foot_z_m"], .005, abs_tol=1e-8) and
              templates["held_envelope_m"] == list(HELD_SIZE), "Missing loaded template")
    for p, heading in zip(parts, PICK_HEADINGS, strict=True):
        task = data["manipulation"][p["name"]]
        _check_manipulation(p, heading, task)
        g.require(task["carry"]["arm_rad"] == templates["carry_ik"]["arm_rad"], "Changed carry joints")
    routes = data["recovery_routes"]
    g.require(len(routes) == 2*len(parts)+1, "Missing route leg")
    for label, mode, count, path in _itinerary(parts):
        row = routes[label]
        _clearance(row, 60, sweep=True)
        g.require(row["template"] == mode and row["waypoints"] == path and row["uncollected"] ==
                  [p["name"] for p in parts[count:]], "Wrong recovery route or beam inventory")
    _validate_patrols(data["central_patrollers"], parts)
    cam = data["aliengo"]["camera"]
    g.require(cam["near_clip_m"] == 1. and cam["detection_window_y_m"] == list(DETECTION_WINDOW) and
              [r["y_m"] for r in cam["nominal_endpoints"]] == list(DETECTION_WINDOW) and
              len(cam["measured_frames"]) > 1 and cam["vertices"] == assets["beams"]["0"]["vertices"],
              "Invalid camera window")
    for row in cam["nominal_endpoints"] + cam["measured_frames"]:
        g.require(row["center_inside"] and row["vertices_inside"] == cam["vertices"]
                  and min(row["min_plane_slack_m"]) >= 0. and row["depth_range_m"][0] >= 1.,
                  "Camera clipping")
    g.require(data["passed"] is True and _passed(data), "Failed central geometry gate")
    return data


def load_certificate(path=CERT):
    data = g.read(Path(path))
    g.require(data["bindings"] == _bindings(), "Central geometry input changed")
    return validate(data)


def main():
    result = screen()
    stream = NamedTemporaryFile("w", dir=CERT.parent, delete=False)
    tmp = Path(stream.name)
    try:
        with stream:
            json.dump(result, stream, indent=2, allow_nan=False)
            stream.write("\n")
        load_certificate(tmp)
        tmp.replace(CERT)
    finally:
        tmp.unlink(missing_ok=True)
    print(json.dumps(dict(passed=result["passed"], certificate=str(CERT),
        baskets_mm={k: dict(static=v["static"]["min_mm"], **{run: r["min_mm"] for run, r in v["traffic"].items()})
                    for k,v in result["baskets"].items()},
        route_lower_mm={k:v["rigid_continuous_lower_bound_mm"] for k,v in result["recovery_routes"].items()},
        patrol_lower_mm={k:{p:v[p]["rigid_continuous_lower_bound_mm"] for p in ("discovery","verification")}
                         for k,v in result["central_patrollers"].items()})))


if __name__ == "__main__":
    main()
