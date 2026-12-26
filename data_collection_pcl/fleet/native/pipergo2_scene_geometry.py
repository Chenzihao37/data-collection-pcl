"""Rigid, tucked PiperGo2 FCL sweeps against measured A42 factory geometry (metres)."""
from dataclasses import dataclass
import hashlib
import itertools
import json
import math
from tempfile import NamedTemporaryFile
from pathlib import Path

import numpy as np
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation

import r1pro_scene_geometry as r1

ROOT = Path(__file__).resolve().parents[1]
PIPERGO2_ASSET = Path("/home/user/result/20261205_机器狗USD/01_PiperGo2/pipergo2.usd")
ASSET_HASH = "d0d7802918969cd6cc35a6d08ca2f03efb12be4f17bbfd1bb05e71b88bb18c79"
PIPERGO2_ROOT = "/World/PiperGo2"
DEBRIS_ROOT = "/World/PiperGo2Debris"
CERT = ROOT / "evidence/pipergo2_geometry_certificate.json"
SCHEMA = "a42.pipergo2-geometry.v1"
LEG_NAMES = tuple(f"{leg}_{joint}_joint" for joint in ("hip", "thigh", "calf")
                  for leg in ("FL", "FR", "RL", "RR"))
ARM_NAMES = tuple(f"piper_j{i}" for i in range(1, 7))
JAW_NAMES = ("piper_j7", "piper_j8")
ARM_TUCKED = (0., 0., 0., 0., 0., 0.)
CORNERS = np.array(list(itertools.product((-1., 1.), repeat=3)))
PART_COLORS = ((1., .26, .025), (1., .82, .035), (.025, .80, .95), (.90, .045, .06))
TRAY = dict(center_xy=[.50, -2.80], outer_size_xyz=[.30, .88, .024],
            floor_thickness_m=.010, wall_thickness_m=.015)
PART_SIZE = .046
PART_MASS = .060


def _matrix(pos, quat):
    m = np.eye(4)
    m[:3, :3] = Rotation.from_quat([*quat.GetImaginary(), quat.GetReal()]).as_matrix()
    m[:3, 3] = pos
    return m


@dataclass
class Joint:
    parent: str
    child: str
    frame0: np.ndarray
    inv_frame1: np.ndarray
    axis: np.ndarray
    limits: tuple
    linear: bool

    def relative(self, q=0.):
        motion = np.eye(4)
        if self.linear:
            motion[:3, 3] = self.axis * q
        else:
            motion[:3, :3] = Rotation.from_rotvec(self.axis * q).as_matrix()
        return self.frame0 @ motion @ self.inv_frame1


def joint_tree(root):
    """Joint frames expressed in rigid body coordinates, with radian/metre limits."""
    from pxr import Usd, UsdPhysics as P
    tree = {}
    for prim in Usd.PrimRange(root, Usd.TraverseInstanceProxies()):
        if not prim.IsA(P.Joint):
            continue
        j = P.Joint(prim)
        parent, = j.GetBody0Rel().GetTargets()
        child, = j.GetBody1Rel().GetTargets()
        axis = prim.GetAttribute("physics:axis").Get()
        linear = prim.IsA(P.PrismaticJoint)
        limits = (0., 0.)
        if axis:
            unit = 1. if linear else math.pi / 180
            limits = tuple(unit * prim.GetAttribute("physics:" + end + "Limit").Get()
                           for end in ("lower", "upper"))
        tree[prim.GetName()] = Joint(parent.name, child.name,
            _matrix(j.GetLocalPos0Attr().Get(), j.GetLocalRot0Attr().Get()),
            np.linalg.inv(_matrix(j.GetLocalPos1Attr().Get(), j.GetLocalRot1Attr().Get())),
            np.eye(3)["XYZ".index(axis)] if axis else np.zeros(3), limits, linear)
    return tree


def _vertices(prim):
    from pxr import UsdGeom as G
    if prim.IsA(G.Mesh):
        return np.asarray(G.Mesh(prim).GetPointsAttr().Get(), dtype=float)
    if prim.IsA(G.Cube):
        return CORNERS * (G.Cube(prim).GetSizeAttr().Get() / 2)
    if prim.IsA(G.Sphere):
        return CORNERS * G.Sphere(prim).GetRadiusAttr().Get()
    if prim.IsA(G.Cylinder):
        shape = G.Cylinder(prim)
        # Circumscribe the analytic surface. An inscribed polygon loses clearance.
        theta = 2 * math.pi * (np.arange(32) + .5) / 32
        radius = shape.GetRadiusAttr().Get() / math.cos(math.pi / 32)
        ring = np.column_stack((radius * np.cos(theta), radius * np.sin(theta)))
        h = shape.GetHeightAttr().Get() / 2
        pts = np.vstack([np.column_stack((ring, np.full(32, z))) for z in (-h, h)])
        return np.roll(pts, "ZXY".index(shape.GetAxisAttr().Get()), axis=1)
    return None


def link_hulls(stage, root):
    from pxr import Usd, UsdGeom, UsdPhysics
    cache = UsdGeom.XformCache()
    hulls = {}
    for body in Usd.PrimRange(root, Usd.TraverseInstanceProxies()):
        if not body.HasAPI(UsdPhysics.RigidBodyAPI):
            continue
        rest = np.asarray(cache.GetLocalToWorldTransform(body)).T.copy()
        inv = np.linalg.inv(rest)
        vertices = []
        descendants = iter(Usd.PrimRange(body, Usd.TraverseInstanceProxies()))
        for prim in descendants:
            if prim != body and prim.HasAPI(UsdPhysics.RigidBodyAPI):
                descendants.PruneChildren()
                continue
            pts = _vertices(prim)
            if pts is None or not len(pts):
                continue
            m = inv @ np.asarray(cache.GetLocalToWorldTransform(prim)).T
            vertices.append(pts @ m[:3, :3].T + m[:3, 3])
        if vertices:
            pts = np.vstack(vertices)
            hull = ConvexHull(pts)
            ids, faces = np.unique(hull.simplices, return_inverse=True)
            hulls[body.GetName()] = pts[ids], faces.reshape(-1, 3), rest
    if len(hulls) < 28 or not {"trunk", "piper_link7", "piper_link8"} <= hulls.keys():
        raise ValueError("Incomplete PiperGo2 rigid body hull inventory")
    return hulls


def robot_template(standing_base_z=.30):
    import screen_single_robot_noreverse as g
    from pxr import Usd
    from scipy.optimize import brentq
    stage = Usd.Stage.Open(str(PIPERGO2_ASSET))
    root = stage.GetDefaultPrim()
    hulls = link_hulls(stage, root)
    tree = joint_tree(root)
    by_child = {j.child: (name, j) for name, j in tree.items()}

    def configuration(flexion):
        # Symmetric dog crouch with the same 0.05 rad thigh offset as the policy seed.
        q = dict(zip(LEG_NAMES, [0.] * 4 + [flexion + .05] * 4 + [-2 * flexion] * 4))
        q.update(zip(ARM_NAMES, ARM_TUCKED))
        poses = {"base": g.se2(0, 0, 0)}
        poses["base"][2, 3] = standing_base_z

        def place(link):
            if link not in poses:
                name, joint = by_child[link]
                poses[link] = place(joint.parent) @ joint.relative(q.get(name, 0.))
            return poses[link]

        return {name: place(name) for name in hulls}

    def sole_height(flexion):
        poses = configuration(flexion)
        return min(float(np.min(hulls[n][0] @ m[2, :3] + m[2, 3]))
                   for n, m in poses.items() if n.endswith("_foot"))

    poses = configuration(brentq(lambda f: sole_height(f) - .005, .2, 1.4))
    meshes, matrices = [], []
    for name, (pts, faces, rest) in hulls.items():
        meshes.append(g.Mesh(dict(prim=PIPERGO2_ROOT + "/" + name, body=name, group="pipergo2",
                                  points=pts, triangles=faces, body_rest=rest)))
        matrices.append(poses[name])
    return g.Group(meshes, matrices)


def tray_boxes(tray):
    """The same floor and four rim solids are used by FCL and USD."""
    x, y = tray["center_xy"]
    w, l, h = tray["outer_size_xyz"]
    f, t = tray["floor_thickness_m"], tray["wall_thickness_m"]
    yield "floor", (w, l, f), (x, y, f / 2)
    for sign, label in ((-1, "west"), (1, "east")):
        yield label, (t, l, h), (x + sign * (w - t) / 2, y, h / 2)
    for sign, label in ((-1, "south"), (1, "north")):
        yield label, (w - 2 * t, t, h), (x, y + sign * (l - t) / 2, h / 2)


def reach(stance, xy):
    dx, dy = np.subtract(xy, stance[:2])
    yaw = math.atan2(dy, dx) - stance[2]
    return dict(radius_m=math.hypot(dx, dy),
                local_yaw_deg=math.degrees(math.atan2(math.sin(yaw), math.cos(yaw))))


def _opening_snapshot(reference):
    scene = r1.RECORDING / "scene_geometry.json"
    ready = json.loads(scene.with_name("scene_geometry_ready.json").read_bytes())
    if (ready["passed"] is not True or ready["complete_factory_environment"] is not True
            or r1.digest(scene) != ready["sha256"]):
        raise ValueError("Opening geometry digest or inventory mismatch")
    with scene.with_name("physics_frames.jsonl").open("rb") as stream:
        for line in stream:
            frame = json.loads(line)
            if frame["physics_step"] >= 240:
                break
        else:
            raise ValueError("Missing opening frame")
    snapshot = dict(physics_step=frame["physics_step"], geometry_sha256=ready["sha256"],
                    scene_meshes=ready["meshes"], opening_frame_sha256=hashlib.sha256(line).hexdigest())
    if (frame["physics_step"] != 240 or frame["tray_owner"] != "zmrobo"
            or any(reference[k] != v for k, v in snapshot.items())):
        raise ValueError("Opening snapshot does not match the R1Pro patrol screen")
    return scene, frame, snapshot


def _opening_world(parked_r1, operating, reference):
    """Bind the opening poses and complete mesh inventory used for the R1Pro patrols."""
    import screen_single_robot_noreverse as g
    scene, frame, snapshot = _opening_snapshot(reference)
    poses = g.frame_poses(frame)
    rows = g.load_geometry(scene)["visible_meshes"]
    if len(rows) != snapshot["scene_meshes"]:
        raise ValueError("Incomplete opening mesh inventory")
    meshes = [g.Mesh(row) for row in rows]
    measured = g.measured(meshes, poses, stationary=True)
    boxes = np.stack([measured.lo, measured.hi], axis=1)
    ground = g.floor_decal_indices(rows, boxes) | g.floor_sheet_indices(rows, boxes)[0]
    ground.update(i for i, m in enumerate(meshes) if m.path == "/World/Floor"
                  or "/Stage/Floor/" in m.path and boxes[i, 1, 2] < .001)
    fixed = g.measured(g.partition_static([m for i, m in enumerate(meshes) if i not in ground]),
                       poses, stationary=True)
    patrols = operating.subset(lambda m: m.kind == "sweep")
    return g.combine(fixed, parked_r1, patrols), snapshot


def _turn_walk(start, via, end):
    """Expand the actual heading-first motion into translations and in-place turns."""
    pose = list(start)
    route = [pose]
    for xy in [*via, end[:2]]:
        dx, dy = np.subtract(xy, pose[:2])
        if math.hypot(dx, dy) < 1e-8:
            continue
        angle = math.atan2(dy, dx) - pose[2]
        heading = pose[2] + math.atan2(math.sin(angle), math.cos(angle))
        if abs(heading - pose[2]) > 1e-8:
            route.append([*pose[:2], heading])
        pose = [*xy, heading]
        route.append(pose)
    delta = end[2] - pose[2]
    final = [*end[:2], pose[2] + math.atan2(math.sin(delta), math.cos(delta))]
    if abs(final[2] - pose[2]) > 1e-8:
        route.append(final)
    return route


def _sweep(robot, route, world, margin):
    import screen_single_robot_noreverse as g
    row = g.route_minimum(robot, g.route_samples(route), world, margin, refine=True)
    row.update(waypoints=route, passed=not row["intersects"] and
               row["rigid_continuous_lower_bound_mm"] >= margin * 1000)
    return row


def _checked(row, label):
    if row["passed"] is not True:
        raise ValueError(f"{label} failed: {json.dumps(row)}")
    return row


def _bindings():
    config = PIPERGO2_ASSET.parent / "configuration"
    return dict(asset_sha256=r1.digest(PIPERGO2_ASSET), screen_sha256=r1.digest(Path(__file__)),
                gate1_sha256=r1.digest(ROOT / "evidence/gate1_geometry_certificate.json"),
                fcl_screen_sha256=r1.digest(ROOT / "src/screen_single_robot_noreverse.py"),
                r1pro_cert_sha256=r1.digest(r1.CERT),
                asset_layer_sha256={p.name: r1.digest(p) for p in sorted(config.glob("*.usd"))})


def _payload_hash(data):
    payload = {k: v for k, v in data.items() if k != "certificate_sha256"}
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":"),
                                      allow_nan=False).encode()).hexdigest()


def screen():
    import screen_single_robot_noreverse as g
    r1cert = r1.load_certificate()
    bindings = _bindings()
    if bindings["asset_sha256"] != ASSET_HASH:
        raise ValueError("Unexpected PiperGo2 asset")
    robot = robot_template()
    r1pose = g.se2(*r1cert["r1pro_standby_xy_yaw"])
    r1pose[2, 3] = r1cert["base_z_m"]
    parked_r1 = r1.robot_template().moved(r1pose)
    operating, corridors, _ = r1.obstacles()
    opening, snapshot = _opening_world(parked_r1, operating, r1cert["opening_inspection"])
    gate = g.read(g.CERT)
    params = gate["certified_parameters"]
    lane = dict(start_xy=params["cart_start_xy"], end_xy=params["cart_dock_xy"],
                radius_m=g.RADIUS + g.TRACK)
    if not gate["passed"] or lane["start_xy"] != [1.48, -4.65] or lane["end_xy"] != [1.48, -1.25]:
        raise ValueError("Unexpected inbound cart lane")
    permanent = g.combine(operating, parked_r1, corridors, opening)
    for x, y in itertools.product((3.80, 3.85, 3.75, 3.95, 3.65), (-2.75, -2.85, -2.65, -2.90)):
        standby = [x, y, math.pi]
        bay = g.simple_pair(robot.moved(g.se2(*standby)), permanent, .080)
        if bay["passed"]:
            break
    _checked(bay, "standby")
    tray = dict(TRAY)
    tray_group = g.combine(*(g.box_item(DEBRIS_ROOT + "/tray/" + n, d, p)
                             for n, d, p in tray_boxes(tray)))
    tray["clearance"] = _checked(g.simple_pair(tray_group, permanent, .080), "tray")
    cart = opening.subset(lambda m: m.kind == "e2e_logistics:zm_robot")
    static = opening.subset(lambda m: m.kind != "e2e_logistics:zm_robot")
    stances = [[.96, -3., math.pi / 2], [.96, -2.60, math.pi / 2]]
    parts, initial, placed = [], [], []
    for i, (x, y) in enumerate(((1.36, -3.10), (1.40, -2.90), (1.36, -2.70), (1.40, -2.50))):
        name = f"part_{i}"
        size = [PART_SIZE] * 3
        xyz = [x, y, PART_SIZE / 2]
        drop = [tray["center_xy"][0], y]
        box = g.box_item(DEBRIS_ROOT + "/" + name, size, xyz)
        slot = g.box_item(DEBRIS_ROOT + "/" + name, size,
                          [*drop, PART_SIZE / 2 + tray["floor_thickness_m"]])
        initial.append(box)
        placed.append(slot)
        parts.append(dict(name=name, size_m=PART_SIZE, mass_kg=PART_MASS, color_rgb=PART_COLORS[i],
            initial_lane_edge_margin_m=lane["radius_m"] - abs(x - lane["start_xy"][0]) - PART_SIZE / 2,
            initial_xyz=xyz, drop_xy=drop, stance_index=i // 2, pick_reach=reach(stances[i // 2], xyz[:2]),
            drop_reach=reach(stances[i // 2], drop),
            initial_clearance=_checked(g.simple_pair(box, static, .08), name),
            cart_origin_clearance=_checked(g.simple_pair(box, cart, .08), name),
            placed_clearance=_checked(g.simple_pair(slot, permanent, .08), name)))
    around_rack = [(3.20, -3.05), (1.98, -3.05), (1.98, -3.62)]
    south_gate = (.96, -3.62)
    # The body pivots outside the tray before returning east. At a stance even a
    # tucked footprint rotated by 180 degrees would sweep over the tray rim.
    approach = _turn_walk(standby, [*around_rack, south_gate], stances[0])
    advance = _turn_walk(stances[0], [], stances[1])
    # First move forward out of the work area, then face south beyond the rim.
    returning = _turn_walk(stances[1], [(.96, -2.02), south_gate, *reversed(around_rack)], standby)
    fixed = g.combine(opening, tray_group)
    route = {}
    for label, waypoints, debris in (
            ("approach", approach, initial), ("between_stances", advance, [*placed[:2], *initial[2:]]),
            ("return", returning, placed)):
        route[label] = _checked(_sweep(robot, waypoints, g.combine(fixed, *debris), .060), label)
    patrol_turn = (1.81, -1.97)
    way = [*around_rack, (1.81, -3.62), patrol_turn, (1.81, -3.62), *reversed(around_rack)]
    patrol = _checked(_sweep(robot, _turn_walk(standby, way, standby),
                             g.combine(fixed, *initial), .080), "opening patrol")
    patrol["skill"] = "pipergo2_inspect_corridor"
    data = dict(schema=SCHEMA, passed=True, **bindings, opening_snapshot=snapshot,
        inbound_lane=lane, r1pro_standby_xy_yaw=r1cert["r1pro_standby_xy_yaw"],
        pipergo2_standby_xy_yaw=standby, standby=bay, recovery_tray=tray,
        scattered_parts=parts, clearing_stances=stances, clearing_route=route, patrol_route=patrol,
        tucked_body_count=len(robot.meshes), standing_base_z_m=.30,
        lowest_foot_z_m=min(float(np.min(m.points @ tf[2, :3] + tf[2, 3]))
                            for m, tf in zip(robot.meshes, robot.m) if m.body.endswith("_foot")))
    data["certificate_sha256"] = _payload_hash(data)
    validate(data)
    return data


def validate(data):
    def require(ok, reason):
        if not ok:
            raise ValueError("Invalid PiperGo2 certificate: " + reason)

    def clearance(row, mm, sweep=False):
        require(row["passed"] is True and row["intersects"] is False and row["required_mm"] == mm
                and math.isfinite(row["min_mm"]) and row["min_mm"] >= mm, "FCL clearance")
        if sweep:
            lower = row["rigid_continuous_lower_bound_mm"]
            require(len(row["waypoints"]) >= 2 and row["samples"] >= 2 and
                    mm <= lower <= row["min_mm"], "continuous sweep")

    require(data["schema"] == SCHEMA and data["passed"] is True, "schema or status")
    require(data["certificate_sha256"] == _payload_hash(data), "payload checksum")
    require(data["tucked_body_count"] >= 28 and abs(data["lowest_foot_z_m"] - .005) < 1e-6,
            "standing hulls")
    require(data["opening_snapshot"]["physics_step"] == 240, "opening frame")
    clearance(data["standby"], 80)
    tray = data["recovery_tray"]
    clearance(tray["clearance"], 80)
    require(all(tray[k] == v for k, v in TRAY.items()), "tray dimensions")
    parts, stances = data["scattered_parts"], data["clearing_stances"]
    lane = data["inbound_lane"]
    require(lane["start_xy"] == [1.48, -4.65] and lane["end_xy"] == [1.48, -1.25]
            and math.isclose(lane["radius_m"], .665), "inbound lane")
    require(len(parts) == 4 and len(stances) == 2, "part or stance inventory")
    for i, part in enumerate(parts):
        x, y, z = part["initial_xyz"]
        require(part["name"] == f"part_{i}" and part["stance_index"] == i // 2 and
                part["size_m"] == PART_SIZE and part["mass_kg"] == PART_MASS and
                1.32 <= x <= 1.44 and -3.10 <= y <= -2.50 and z == PART_SIZE / 2, "initial part")
        edge = lane["radius_m"] - abs(x - lane["start_xy"][0]) - PART_SIZE / 2
        require(0 < edge == part["initial_lane_edge_margin_m"] and
                lane["start_xy"][1] + PART_SIZE / 2 < y < lane["end_xy"][1] - PART_SIZE / 2,
                "complete part inside inbound lane")
        inner = np.array(tray["outer_size_xyz"][:2]) / 2 - tray["wall_thickness_m"]
        require(np.all(abs(np.subtract(part["drop_xy"], tray["center_xy"])) + PART_SIZE / 2 < inner),
                "tray slot")
        for key in ("initial_clearance", "cart_origin_clearance", "placed_clearance"):
            clearance(part[key], 80)
        for key, xy in (("pick_reach", (x, y)), ("drop_reach", part["drop_xy"])):
            r = reach(stances[i // 2], xy)
            require(r == part[key] and .34 <= r["radius_m"] <= .50 and
                    abs(r["local_yaw_deg"]) <= 135, "top-down reach")
    standby = data["pipergo2_standby_xy_yaw"]
    for label, a, b in (("approach", standby, stances[0]), ("between_stances", *stances),
                        ("return", stances[1], standby), ("patrol", standby, standby)):
        row = data["patrol_route"] if label == "patrol" else data["clearing_route"][label]
        clearance(row, 80 if label == "patrol" else 60, sweep=True)
        for point, target in ((row["waypoints"][0], a), (row["waypoints"][-1], b)):
            require(np.allclose(point[:2], target[:2]) and math.cos(point[2] - target[2]) > .999999,
                    "route endpoint")
    return data


def load_certificate(path=None):
    data = json.loads((CERT if path is None else Path(path)).read_bytes())
    if data.get("asset_sha256") != ASSET_HASH or any(data.get(k) != v for k, v in _bindings().items()):
        raise ValueError("PiperGo2 certificate input digest changed")
    reference = r1.load_certificate()
    _, _, opening = _opening_snapshot(reference["opening_inspection"])
    if data["opening_snapshot"] != opening or data["r1pro_standby_xy_yaw"] != reference["r1pro_standby_xy_yaw"]:
        raise ValueError("PiperGo2 opening snapshot or R1Pro standby changed")
    return validate(data)


if __name__ == "__main__":
    result = screen()
    with NamedTemporaryFile("w", dir=CERT.parent, delete=False) as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")
    Path(stream.name).replace(CERT)
    print(json.dumps(dict(passed=True, certificate=str(CERT), standby_mm=result["standby"]["min_mm"],
        tray_mm=result["recovery_tray"]["clearance"]["min_mm"],
        clearing_lower_bounds_mm={k: v["rigid_continuous_lower_bound_mm"]
                                  for k, v in result["clearing_route"].items()},
        patrol_lower_bound_mm=result["patrol_route"]["rigid_continuous_lower_bound_mm"])))
