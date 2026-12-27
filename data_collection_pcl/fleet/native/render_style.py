"""Reference cameras and Chinese annotations on the single-robot measured timeline."""
import importlib.util
import math
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from render_paths import REFERENCE

ROUTES = Path("/home/user/work/_t1_assembly_porting_20261027/visual_direct_export_20261030/route_catalog.py")


def helper(name,path):
    spec = importlib.util.spec_from_file_location(name,path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


reference = helper("gate3_reference_style",REFERENCE/"full_style.py")
ROOTS = {role:path for role,path in reference.ROOTS.items() if role != "parts"}
COLORS = {role:reference.COLORS[role] for role in ROOTS}
PROFILES = {k:reference.PROFILES[k] for k in
            ("overview","handoff","forward_inbound","assembly_close","mechanical_arm_third","finished")}
PIPERGO2_PROFILES = dict(
    debris_transit=dict(eye=[2.65, -5.55, 3.15], target=[1.75, -2.85, .30], up=[0, 0, 1], focal=28),
    debris_clear=dict(eye=[1.12, -4.18, 1.38], target=[.95, -2.80, .22], up=[0, 0, 1], focal=34))


def _oblique(eye, target, focal):
    return dict(eye=list(eye), target=list(target), up=[0, 0, 1], focal=focal)


# Fixed views avoid tracking the vertical motion of the walking base.
def _aisle(eye, target, focal):
    return dict(eye=list(eye), target=list(target), up=[1, 0, 0], focal=focal)


CENTRAL_PROFILES = dict(
    central_discovery_overview=_aisle((1.48, 1.41, 9.30), (1.48, 1.41, 0.), 34),
    central_south=_aisle((2.38, -3.50, 8.60), (2.23, -1.80, .3), 34),
    central_west=_aisle((-.22, 1.48, 6.60), (.70, 1.48, .50), 29),
    central_lane=_aisle((1.48, -.50, 11.60), (1.48, -.50, .40), 34),
    central_discovery_stop=_oblique((1.77, -1.78, 3.45), (1.48, .10, .75), 25),
    central_cart_stop=_oblique((1.48, -2.16, 3.45), (1.48, -.34, .30), 27),
    central_verification_stop=_oblique((1.83, 1.91, 3.65), (1.48, 3.60, .75), 25),
    central_transfer_1=_aisle((1.48, 1.48, 4.6), (1.75, 1.44, .30), 34),
    central_transfer_2=_aisle((1.48, 3.50, 4.6), (1.12, 3.58, .30), 34),
    central_transit=_aisle((1.48, 3.40, 8.50), (1.48, 1.12, .15), 36),
    central_pick_0=_oblique((.98, 1.75, 1.88), (1.54, .40, .35), 26),
    central_pick_1=_oblique((1.96, 2.98, 2.16), (1.36, 2.02, .35), 25),
    central_pick_2=_oblique((1.90, 4.93, 1.98), (1.46, 3.60, .35), 26),
    central_carry_0=_aisle((1.32, .66, 3.65), (1.81, .66, .32), 31),
    central_carry_1=_aisle((1.77, 2.67, 3.40), (1.12, 2.67, .35), 30),
    central_carry_2=_aisle((1.24, 3.85, 3.65), (1.72, 3.50, .32), 30),
    central_drop_0=_oblique((2.04, 2.08, 1.89), (2.14, .89, .37), 28),
    central_drop_1=_oblique((1.00, 4.57, 1.89), (.86, 3.39, .37), 28),
    central_drop_2=_oblique((2.04, 4.58, 1.89), (2.12, 3.39, .37), 28))


def _stop_view(actor, phase, y):
    if phase == "discovery":
        if actor == "t1_quanta_assembly":
            return "central_west"
        if actor == "zm_cart":
            return "central_cart_stop"
    return "central_verification_stop" if y > 3. else "central_discovery_stop"


def _leg_view(actor, a, b):
    # The west entrance is transverse. Keep the long, unbroken return to the
    # loaded cart's parking space in frame, including its final turn.
    if min(a[0], b[0]) < 1.:
        return "central_west"
    if max(a[0], b[0]) > 2.:
        return "central_south"
    if min(a[1], b[1]) < -1.5 or actor == "zm_cart":
        return "central_lane"
    return "central_discovery_overview"


def _transit_view(y):
    # Cut on the straight, monotone section, well outside either turn.
    return "central_south" if y < -1.5 else "central_transit"


def _patrol_view(record, phase, step):
    actor = record["agent_id"]
    stops = record.get("scan_stops", ())
    legs = record.get("waypoints", ())
    # Stay on the stopped robot through the actual pivot, even if the sensor
    # just switched to retreat. Do not cut to a wide view mid-turn.
    for stop in stops:
        end = stop["end"]
        for leg in legs:
            if leg["start_step"] == end and leg["target"][:2] == stop["target"][:2]:
                end = leg["physics_step"]
                break
        if stop["start"] <= step < end:
            return _stop_view(actor, phase, stop["target"][1])
    for a, leg in zip(record.get("planned_route", ()), legs):
        if leg["start_step"] <= step < leg["physics_step"]:
            return _leg_view(actor, a, leg["target"])
    return "central_discovery_overview"


def _central_scene(geometry, cert):
    """Use the same measured factory, ground exclusions and actors as the route gate."""
    import hashlib
    import json
    g = geometry.g
    rows, digest = geometry._scene_rows(geometry.PRE12)
    if digest != cert["scene"]["scene_sha256"][geometry.PRE12.name]:
        raise ValueError("Factory differs from the central certificate")
    with (geometry.PRE12 / "physics_frames.jsonl").open("rb") as stream:
        line = next(line for line in stream if json.loads(line)["physics_step"] == 240)
    if hashlib.sha256(line).hexdigest() != cert["scene"]["opening_sha256"]:
        raise ValueError("Factory poses differ from the central certificate")
    poses = g.frame_poses(json.loads(line))
    supports = set(cert["scene"]["support_exclusions"])
    scene = g.measured([g.Mesh(row) for row in rows if row["prim"] not in supports], poses, stationary=True)
    groups = {"aliengo": {"e2e_logistics:aliengo"}, "t1_quanta_assembly": {"e2e_logistics:quanta_assembly"},
              "zm_cart": g.LOAD | {"e2e_logistics:zm_robot", "owned_cart_display"}}
    bodies = {key: scene.subset(lambda m: m.kind in kinds) for key, kinds in groups.items()}
    r1 = geometry.r1.robot_template()
    bodies["r1pro"] = g.Group(r1.meshes, [poses[m.path] for m in r1.meshes])
    # Remove only the active robot from its own rays. The benches, Frankas,
    # cabinets, cables, parked robots and loaded cart all remain occluders.
    mobile = set.union(*groups.values())
    other = scene.subset(lambda m: m.kind not in mobile)
    return other, bodies


def _route_samples(a, b):
    # Include both sides of every camera cut and intermediate headings of
    # unwrapped pivots. Sampling only the endpoints misses the widest AABB.
    count = max(1, math.ceil(math.dist(a[:2], b[:2]) / .15),
                math.ceil(abs(b[2]-a[2]) / math.radians(10)))
    return np.linspace(a, b, count + 1)


def _central_subjects(geo, cert, bodies, kin):
    g = geo.g
    parts = cert["incident_manifest"]["parts"]
    stage, _ = geo._authored_scene(cert["incident_manifest"])
    beams = [geo._initial_beam(geo._beam_hull(stage, p), p) for p in parts]
    bins = geo._basket_envelopes()
    for actor, data in cert["central_patrollers"].items():
        robot = bodies[actor].moved(np.linalg.inv(g.se2(*data["home"])))
        if len(robot.meshes) != data["meshes"]:
            raise ValueError("Incomplete patrol geometry for " + actor)
        for phase in ("discovery", "verification"):
            plan = data[phase]
            path, scans = plan["waypoints"], plan["inspection_indices"]
            for i, (a, b) in enumerate(zip(path, path[1:])):
                key = _leg_view(actor, a, b)
                if i in scans and a[:2] == b[:2]:
                    key = _stop_view(actor, phase, a[1])
                for pose in _route_samples(a, b):
                    yield key, actor, phase, robot.moved(g.se2(*pose))
            for i in scans:
                key = _stop_view(actor, phase, path[i][1])
                yield key, actor, phase + "_stop", robot.moved(g.se2(*path[i]))
                if phase == "discovery":
                    yield key, actor, "beam", beams[0]
    actor = "pipergo2"
    tucked, loaded, _ = kin.templates()
    walking = loaded.subset(lambda m: m.kind == actor)
    held = loaded.subset(lambda m: m.kind != actor)
    routes = cert["recovery_routes"]
    for i, (part, beam) in enumerate(zip(parts, beams)):
        task = cert["manipulation"][part["name"]]
        basket = bins[part["basket"]]
        pick, carry, drop = (f"central_{shot}_{i}" for shot in ("pick", "carry", "drop"))
        yield "central_discovery_overview", actor, "beam", beam
        yield "central_discovery_overview", actor, "basket", basket
        yield pick, actor, "beam", beam
        yield drop, actor, "basket", basket
        yield carry, actor, "basket", basket
        for key, stance, poses in (
                (pick, task["pick_xy_yaw"], [task["pick"], *task["lift"], task["carry"]]),
                (drop, task["drop_xy_yaw"], [task["carry"], task["drop"]])):
            world = g.se2(*stance)
            yield key, actor, "robot", tucked.moved(world)
            for sample in poses:
                z, pitch, q = sample["base_z_m"], sample["nose_down_deg"], sample["arm_rad"]
                robot = kin.robot(z, pitch, q, sample["jaw_gap_m"])
                yield key, actor, "robot", robot.moved(world)
                tcp = kin._pose(z, pitch)["piper_base_link"] @ kin.ik.forward(q)[0]
                yield key, actor, "beam", g.Group(beam.meshes, [world @ tcp @ task["beam_to_tcp"]])
        path = routes["to_" + part["basket"]]["waypoints"]
        for a, b in zip(path, path[1:]):
            for pose in _route_samples(a, b):
                world = g.se2(*pose)
                yield carry, actor, "robot", walking.moved(world)
                yield carry, actor, "beam", held.moved(world)
    for name, route in routes.items():
        if route["template"] == "tucked":
            for a, b in zip(route["waypoints"], route["waypoints"][1:]):
                for pose in _route_samples(a, b):
                    key = _transit_view(pose[1]) if name in ("to_part_0", "return") else "central_transfer_" + name[-1]
                    yield key, actor, "robot", tucked.moved(g.se2(*pose))


def _aabb_points(group):
    from itertools import product
    # Transform the geometry itself. Rotating a link's local bounding box
    # introduces fictitious corners at the cart and arm's tightest pivots.
    bounds = []
    for mesh, pose in zip(group.meshes, group.m):
        if mesh.analytic:
            axis = pose[:3, 2]
            extent = (mesh.analytic["radius"] * np.sqrt(np.maximum(0., 1. - axis**2))
                      + mesh.analytic["height"] * np.abs(axis) / 2)
            bounds.extend((pose[:3, 3] - extent, pose[:3, 3] + extent))
        else:
            vertices = mesh.points @ pose[:3, :3].T + pose[:3, 3]
            bounds.extend((vertices.min(0), vertices.max(0)))
    lo, hi = np.min(bounds, axis=0), np.max(bounds, axis=0)
    return np.array([*product(*zip(lo, hi)), (lo + hi) / 2])


def _sight_volume_blocker(eye, corners, boxes, object_at):
    """Also catch thin legs or arm links between the nine sample rays."""
    import fcl
    from scipy.spatial import ConvexHull

    # Split the exterior sight volume into pyramids over the facing box
    # faces. A tight turn can put a table edge *inside* empty AABB space.
    # All nine rays still run through to their actual endpoints.
    for axis in range(3):
        lo, hi = corners[0, axis], corners[-1, axis]
        if lo <= eye[axis] <= hi:
            continue
        plane = lo if eye[axis] < lo else hi
        points = np.vstack([eye, corners[corners[:, axis] == plane]])
        possible = np.all((boxes[:, 0] <= points.max(0)) & (boxes[:, 1] >= points.min(0)), axis=1)
        hull = ConvexHull(points)
        # FCL requires counterclockwise faces looking from outside the hull.
        triangles = hull.simplices.copy()
        a, b, c = points[triangles].transpose(1, 0, 2)
        inward = (np.cross(b-a, c-a) * hull.equations[:, :3]).sum(axis=1) < 0
        triangles[inward] = triangles[inward, ::-1]
        faces = np.column_stack([np.full(len(triangles), 3), triangles])
        volume = fcl.CollisionObject(fcl.Convex(points, len(faces), faces.ravel()))
        for i in np.flatnonzero(possible):
            if fcl.collide(volume, object_at(i), fcl.CollisionRequest(), fcl.CollisionResult()):
                return i
    return None


def central_camera_blockers(*, coverage=None):
    """Trace the eight world AABB corners and centre of every subject against FCL meshes."""
    import pipergo2_central_geometry as geo
    from central_perception import sight_blocker

    cert = geo.load_certificate()
    other, bodies = _central_scene(geo, cert)
    kin = geo.PiperKinematics()
    bodies["pipergo2"] = kin.templates()[0].moved(geo.g.se2(*geo.STANDBY))
    result = {}
    active = None
    for key, actor, subject, group in _central_subjects(geo, cert, bodies, kin):
        if actor != active:
            active = actor
            scene = geo.g.combine(other, *(body for name, body in bodies.items() if name != actor))
            boxes = np.stack([scene.lo, scene.hi], axis=1)
        view = CENTRAL_PROFILES[key]
        points = _aabb_points(group)
        pixels = reference.project(points, dict(view, focal_length=view["focal"]), 960, 540)
        if not np.all((pixels >= 8) & (pixels < [952, 532])):
            result.setdefault(key + " framing", (actor, subject, pixels.min(0).tolist(), pixels.max(0).tolist()))
        for point in points:
            hit = sight_blocker(view["eye"], point, boxes, scene.at)
            if hit is not None:
                result.setdefault(key, (actor, subject, point.tolist(), scene.meshes[hit].path))
            if coverage is not None:
                coverage[key, actor, subject] += 1
        hit = _sight_volume_blocker(view["eye"], points[:8], boxes, scene.at)
        if hit is not None:
            result.setdefault(key, (actor, subject, "volume", points[0].tolist(), points[7].tolist(), scene.meshes[hit].path))
    return result


def navigation_plans(report):
    # Parked control ticks stop accumulating at native sleep. Only controllers
    # that actually issued segments have an active navigation clock.
    stations = report["quanta_stations"]
    active = {k:v for k,v in stations["robots"].items() if k in ROOTS and v.get("navigation_segments")}
    compatible = dict(report,quanta_stations=dict(stations,robots=active),
                      dog_inspection=report.get("dog_inspection",{"segments":[],"planned_route":[]}))
    seed = report.get("tail_initialization")
    if seed:
        # The reference catalog assumes patrols depart their original endpoints
        # after the full run's warmup. Resume the measured, already active legs.
        compatible["inspection_patrols"] = {"configuration":{}}
    routes = helper("gate3_reference_routes", ROUTES)
    rows = routes.navigation_plans(compatible)
    discovery = report.get("dog_discovery") or report.get("pipergo2_native", {}).get("dog_discovery")
    if discovery:
        prefix = routes.navigation_plans(dict(dog_inspection=discovery, quanta_stations={"robots": {}},
            inspection_patrols={"configuration": {}}, multi_robot_runtime={"navigation_actions": []}))
        for row in prefix:
            row["provenance"] = row["provenance"].replace("dog_inspection", "dog_discovery")
        rows.extend(prefix)
        reset = compatible["dog_inspection"].get("reset_heading")
        if reset:
            rows.append(dict(actor="aliengo", root=ROOTS["aliengo"], kind="turn", start=reset["start_step"],
                end=reset["end_step"], yaw=reset["target_yaw_rad"], start_yaw=reset["initial_yaw_rad"],
                provenance="dog_inspection.reset_heading"))
    if seed:
        patrols = report["inspection_patrols"]
        for name,config in patrols["configuration"].items():
            state = seed["actors"][name]
            end, start, origin = state["target_end"], 0, state["pose"][:2]
            arrivals = patrols["robots"][name]["arrivals"]
            for arrival in [*arrivals,None]:
                goal = [config["x"], config["ends_y"][end]]
                stop = arrival["physics_step"] if arrival else report["multi_robot_runtime"]["physics_steps"]
                if arrival and arrival["target"]!=goal:
                    raise ValueError("Patrol command differs from the resumed leg")
                rows.append(dict(actor=name,root=ROOTS[name],kind="line",start=start,end=stop,
                                 origin=origin,goal=goal,provenance="restored patrol target and measured arrivals"))
                start,origin,end = stop,goal,1-end
    last = {}
    for row in sorted(rows,key=lambda p:(p["actor"],p["start"],p["end"])):
        if row["start"] > row["end"] or row["start"] < last.get(row["actor"],0):
            raise ValueError(f"Overlapping issued navigation commands for {row['actor']} at {row['start']}")
        last[row["actor"]] = row["end"]
    return rows


PATROL_NAMES = {"zm_cart":"移动小车", "aliengo":"机器狗", "r1pro":"R1Pro",
                "t1_quanta_assembly":"量子一号-1", "pipergo2":"四足机械臂"}
INSPECTION_BADGES = {"r1pro_inspect_corridor":"R1Pro 通道巡检",
                    "pipergo2_inspect_corridor":"四足机械臂 通道巡检",
                    "assembly_inspect_corridor":"量子一号 通道巡检",
                    "aliengo_inspect_corridor":"机器狗巡检"}


def inspection_badge(timeline, aid):
    inspection = timeline.get("opening_inspection") or {}
    if aid not in (1,2):
        return None
    if timeline.get("pipergo2_mode") == "central_beams":
        return PATROL_NAMES[inspection["agent_id"]]+" · 通道复核" if aid == 1 else "通道放行"
    if timeline.get("composable"):
        if inspection.get("agent_id") == "pipergo2":
            return INSPECTION_BADGES["pipergo2_inspect_corridor"]
        actor = PATROL_NAMES.get(inspection.get("agent_id"))
        return actor+" · 通道巡检" if actor else None
    return INSPECTION_BADGES.get(inspection.get("skill"))


def phase_title(aid, owner=None):
    if aid <= 2: return "机器狗巡检"
    if aid <= 4: return "物料转运"
    if aid <= 10: return "托盘交接"
    if aid == 11: return "物料搬运"
    if aid <= 114: return "装配作业"
    if aid == 115: return "成品准备"
    if aid == 118 and owner == "zmrobo": return "避让让行"
    if aid <= 118: return "成品交接"
    return "成品转运" if aid == 119 else "成品入库"


CENTRAL_LABELS = {"inspection_stop": "车载相机检查路面", "continue_patrol": "继续检查通行条件",
                  "discovery_approach": "进入中央通道", "verification_approach": "检查中央通道路面",
                  "debris_observed": "前方路面有障碍，减速",
                  "blocked_stop": "安全停车", "retreat": "返回待命点", "approach": "抵近作业区",
                  "pick_align": "俯身对位", "grasp": "夹紧梁件", "lift": "抬升收拢",
                  "carry_walk": "持件行走", "basket_align": "对准放置位置", "basket_release": "放置梁件并松爪",
                  "retract": "收回机械臂", "return": "返回待命点"}


def _central_activity(timeline, step):
    discovery = timeline.get("central_discovery") or timeline["dog_discovery"]
    verification = timeline.get("opening_inspection") or {}
    for hold in timeline.get("central_handoffs", ()):
        if hold["receipt_step"] <= step < hold["next_motion_step"]:
            planning = step < hold["decision_step"]
            actor = hold["previous_robot" if planning else "selected_robot"]
            title = "已回执" if planning else hold["task"]
            key = {"t1_quanta_assembly": "central_west", "zm_cart": "central_lane"}.get(actor, "central_south")
            return key, PATROL_NAMES[actor] + " · " + title, "等待重规划" if planning else "已选定，待出发"
    for record in (discovery, *timeline["pipergo2_skills"], verification):
        if not record.get("phase_spans"):
            continue
        if not record["physics_step_start"] <= step < record["physics_step_end"]:
            continue
        span = next(s for s in record["phase_spans"] if s["start"] <= step < s["end"])
        part, _, phase = span["phase"].rpartition("/")
        if record is discovery or record is verification:
            patrol = "discovery" if record is discovery else "verification"
            task = "通道巡检" if record is discovery else "通道复核"
            key = _patrol_view(record, patrol, step)
            if phase in ("debris_observed", "blocked_stop"):  # Earlier shallow stop
                key = "central_cart_stop"
            return key, PATROL_NAMES[record["agent_id"]] + " · " + task, CENTRAL_LABELS[phase]
        if not part:
            return "central_transit", "四足机械臂 · 清理散落件", CENTRAL_LABELS[phase]
        index = part.removeprefix("part_")
        shot = "pick" if phase in ("pick_align", "grasp", "lift") else "carry" if phase == "carry_walk" else "drop"
        key = f"central_{shot}_{index}"
        # Subsequent alignments include the entire walk from the previous bin.
        if index != "0" and phase == "pick_align" and span["end"] - step > 1104:
            return f"central_transfer_{index}", "四足机械臂 · 清理散落件", "前往下一处"
        return key, "四足机械臂 · 清理散落件", CENTRAL_LABELS[phase]
    return None


def _pipergo2_activity(timeline, step):
    if timeline.get("pipergo2_mode") == "central_beams":
        return _central_activity(timeline, step)
    for skill in timeline.get("pipergo2_skills", ()):
        if skill["physics_step_start"] <= step < skill["physics_step_end"]:
            phase = next((p["phase"] for p in skill.get("phase_spans", ()) if p["start"] <= step < p["end"]), None)
            if skill["skill"] == "pipergo2_clear_debris":
                label = {"clear_parts": "夹取散落件", "return": "归位待命"}.get(phase, "接近散落区")
                return ("debris_clear" if phase == "clear_parts" else "debris_transit",
                        "四足机械臂 · 清理通道散落件", "四足机械臂 · " + label)
            if skill["skill"] == "pipergo2_inspect_corridor":
                label = {"scan": "检查通道", "return": "归位待命"}.get(phase, "前往检查点")
                return "debris_transit", INSPECTION_BADGES[skill["skill"]], "四足机械臂 · " + label
    return None


def _action_camera(frame, timeline):
    aid = 118 if timeline.get("scope")=="tail119" and frame["physics_step"]<timeline["actions"][0]["start"] else reference.action(frame,timeline)
    if timeline.get("pipergo2_mode") == "central_beams" and aid <= 2:
        return "central_discovery_overview"
    if 9 <= aid <= 10 or 115 <= aid <= 118:
        key = "overview" if aid == 118 and frame.get("tray_owner") == "zmrobo" else "handoff"
    elif aid == 11:
        key = "forward_inbound"
    elif 12 <= aid <= 114:
        start = next(r["start"] for r in timeline["actions"] if r["id"] == 12)
        key = "assembly_close" if ((frame["physics_step"]-start)/240)%36 < 24 else "mechanical_arm_third"
    elif aid >= 120:
        key = "finished"
    else:
        key = "overview"
    return key


def camera(frame,timeline,manifest,*,width,height):
    activity = _pipergo2_activity(timeline, frame["physics_step"])
    key = activity[0] if activity else _action_camera(frame, timeline)
    if key == "central_transit" and "body_world_pose7_xyzw" in frame:
        key = _transit_view(frame["body_world_pose7_xyzw"]["/World/PiperGo2/base"][1])
    p = CENTRAL_PROFILES[key] if key in CENTRAL_PROFILES else PIPERGO2_PROFILES[key] if activity else PROFILES[key]
    return dict(phase=key,eye=p["eye"],target=p["target"],up=p["up"],focal_length=p["focal"],
                horizontal_aperture=36.,vertical_aperture=36.*height/width,projection="perspective")


def visible(camera_key):
    if camera_key == "overview": return tuple(ROOTS)
    if camera_key == "finished": return ("zm_robot","finished")
    if camera_key in ("handoff","forward_inbound"): return ("zm_robot","assembly")
    return ()


@lru_cache(maxsize=16)
def font(size):
    return ImageFont.truetype(str(reference.FONT),max(1,size))


def draw(rgb,frame,timeline,plans,*,previous_step=None):
    image = Image.fromarray(rgb).convert("RGBA")
    w,h = image.size
    scale = w/960
    layer = Image.new("RGBA",image.size)
    d = ImageDraw.Draw(layer)
    cp = camera(frame,timeline,None,width=w,height=h)
    aid = 118 if timeline.get("scope")=="tail119" and frame["physics_step"]<timeline["actions"][0]["start"] else reference.action(frame,timeline)
    step = frame["physics_step"]
    activity = _pipergo2_activity(timeline, step)
    waiting = bool(timeline.get("pipergo2_skills") or timeline.get("central_discovery") or timeline.get("dog_discovery")) and step < timeline["actions"][0]["start"]
    # Ready receipts consume zero physics ticks. At 1x, show the north cart's
    # readiness title on the first exported sample that crosses this receipt.
    ready = next((r for r in timeline["actions"] if r["id"] == 115), None)
    if (aid == 116 and previous_step is not None and ready and ready["start"] == ready["end"]
            and previous_step < ready["start"] <= step):
        aid = 115
    inspection = None if waiting else inspection_badge(timeline,aid)
    title = activity[1] if activity else ("待命" if waiting else inspection or phase_title(aid,frame.get("tray_owner")))
    def pill(x,y,label,color,size,center=False):
        f = font(round(size*scale))
        box = d.textbbox((0,0),label,font=f)
        tw,th = box[2]-box[0],box[3]-box[1]
        x = max(6,min(w-tw-8,x-tw/2 if center else x))
        y = max(5,min(h-th-8,y))
        d.rounded_rectangle((x-5,y-4,x+tw+6,y+th+5),radius=4,fill=(13,32,42,225))
        d.text((x,y-box[1]),label,font=f,fill=(*color,255))
    pill(19*scale,18*scale,title,(227,241,244),19)
    if activity and timeline.get("pipergo2_mode") == "central_beams":
        # A fixed caption avoids covering the jaw contact or following base bob.
        pill(19*scale, 51*scale, activity[2], (148,215,238), 14)
    elif activity:
        pos = frame["body_world_pose7_xyzw"]["/World/PiperGo2/base"]
        x,y = reference.project([[*pos[:2], pos[2] + .55]], cp, w, h)[0]
        if np.isfinite([x, y]).all():
            pill(x, y, activity[2], (148,215,238), 14, True)
    for actor in visible(cp["phase"]):
        if timeline.get("pipergo2_mode") == "central_beams" and actor.startswith("patrol_"):
            continue
        if inspection and actor=="aliengo" and timeline["opening_inspection"].get("agent_id") != "aliengo":
            continue
        end = timeline.get("tail_end","clearing")
        if actor=="assembly" and aid==119 and end=="stay":
            continue
        issued = [p for p in plans if p["actor"]==actor and p["start"]<=step<p["end"]]
        active = [p for p in issued if p["kind"]=="line"]
        if len(active)>1:
            raise ValueError("Overlapping issued navigation commands for "+actor)
        pos = reference.position(frame,actor)
        if active:
            a,b = reference.project([[*pos[:2],.06],[*active[0]["goal"],.06]],cp,w,h)
            distance = np.linalg.norm(b-a)
            if np.isfinite(distance) and distance >= 1:
                for t in np.arange(0,distance,12*scale):
                    u = min(t+7*scale,distance)
                    d.line([tuple(a+(b-a)*t/distance),tuple(a+(b-a)*u/distance)],
                           fill=(*COLORS[actor],220),width=max(1,round(3*scale)))
        if actor.startswith("patrol_"): label = "小车巡检"
        elif inspection and {"zm_robot":"zm_cart","assembly":"t1_quanta_assembly","aliengo":"aliengo"}.get(actor)==timeline["opening_inspection"].get("agent_id"):
            label = inspection
        elif actor=="aliengo" and aid<=2 and not waiting: label = "机器狗巡检"
        elif actor=="zm_robot" and aid in (3,4,115,119): label = title
        elif actor=="assembly" and aid==119 and issued and end=="shelf": label = "前往待命位"
        elif actor=="assembly" and aid==119 and active: label = "返回交接位"
        elif actor in ("assembly","finished") and active: label = title
        else: continue
        x,y = reference.project([[*pos[:2],.65]],cp,w,h)[0]
        if 0<x<w and 0<y<h: pill(x,y-27*scale,label,COLORS[actor],14,True)
    if timeline.get("r1pro_skills"):
        labels = {"r1pro_approach_dock":"R1Pro 接近托盘", "r1pro_attempt_grasp_tray":"R1Pro 尝试抓盘",
                  "r1pro_retreat_standby":"抓盘失败 · 退避"}
        for skill in timeline["r1pro_skills"]:
            if skill["physics_step_start"] <= frame["physics_step"] < skill["physics_step_end"]:
                pos = frame["body_world_pose7_xyzw"]["/World/R1Pro/base_link"]
                x,y = reference.project([[*pos[:2],1.45]],cp,w,h)[0]
                pill(min(max(x,100*scale),w-100*scale),min(max(y,40*scale),h-40*scale),
                     labels[skill["skill"]], (221,153,76),14,True)
                break
    return Image.alpha_composite(image,layer).convert("RGB")
