"""Inspect calibrated Quanta stations in a composed scene."""

import numpy as np

from .generated_scene import bounds, xyz

PART_SIZE = np.array([.050, .036, .054])
BASE_SIZE = np.array([.075, .074, .037])
TABLE_SIZE = np.array([.68, .63, .823])
PICK_DOCK_X = .469
DRAWER_PASSAGE_HEIGHT_M = 1.9


def drawer_room_passage(stage, layout, tables, dock_ys, aisle_low, aisle_high):
    """Locate a clear doorway on the calibrated straight crossing."""
    rooms = layout.get("rooms", ())
    if not rooms:
        return None

    def room_for(table):
        low, high = bounds(stage, table)
        for room in rooms:
            x0, y0, x1, y1 = room["bounds_m"]
            if (low[:2] >= [x0, y0]).all() and (high[:2] <= [x1, y1]).all():
                return room
        raise ValueError("Each Quanta table must fit fully inside its room")

    source, target = (room_for(table) for table in tables)
    if source["id"] == target["id"]:
        return None
    plane = source["bounds_m"][1]
    if abs(plane - target["bounds_m"][3]) > 1e-6 or not dock_ys[0] + .56 < plane < dock_ys[1] - .56:
        raise ValueError("Quanta requires adjacent rooms with a shared wall across its straight crossing")
    pair = {source["id"], target["id"]}
    for doorway in layout.get("doorways", ()):
        x, y = doorway["center_m"]
        half = doorway["width_m"] / 2
        if (set(doorway["rooms"]) == pair and abs(y - plane) <= 1e-6
                and x - half <= aisle_low[0] and x + half >= aisle_high[0]
                and doorway["height_m"] >= DRAWER_PASSAGE_HEIGHT_M):
            return {"source_room": source["id"], "target_room": target["id"], "plane_y_m": y,
                    "min_x_m": x - half, "max_x_m": x + half, "height_m": doorway["height_m"]}
    raise ValueError("No doorway clears the Quanta crossing corridor")


def resolve_stack(source, entities, approvals, args):
    return resolve_contact_scene(source, entities, approvals, args)


def resolve_contact_scene(source, entities, approvals, args, *, drawer=False, place=False, layout=None, route_review=False):
    from pxr import Usd, UsdGeom

    stage = Usd.Stage.Open(str(source))
    if not stage or UsdGeom.GetStageUpAxis(stage) != UsdGeom.Tokens.z or (
        abs(UsdGeom.GetStageMetersPerUnit(stage) - 1.) > 1e-9
    ):
        raise ValueError("Expected a validated scene in metres with Z up")
    items = {item["id"]: item for item in entities}

    def approved(key, role, scale):
        item = items.get(key)
        if item is None or approvals.get(item["asset_id"]) != role or abs(item["yaw_deg"]) > .1:
            raise ValueError(f"Expected an approved, axis-aligned Quanta {role}")
        path = "/World/Objects/" + key
        low, high = bounds(stage, path)
        if np.max(np.abs(high - low - scale)) > .002:
            raise ValueError(f"Unexpected geometry for {key}")
        return item, path, low, high

    part, part_path, low, high = approved(args["object_id"], "block", PART_SIZE)
    part_center = (low + high) / 2
    if drawer:
        base, base_path, base_low, _ = approved(args["target_id"], "drawer", [.2045, .168, .141])
        moving = xyz(stage, base_path + "/Moving")
        handle = xyz(stage, base_path + "/Moving/Contact")
        if np.max(np.abs(handle - moving - [-.038, 0., .088])) > .002:
            raise ValueError("The Quanta drawer handle does not match the calibrated geometry")
        goal = handle
    elif place:
        base, base_path, base_low, base_high = approved(args["target_id"], "station_table", TABLE_SIZE)
        goal = np.array([base_low[0] + .114, (base_low[1] + base_high[1]) / 2 + .04,
                         base_high[2] + PART_SIZE[2] / 2])
    else:
        base, base_path, base_low, base_high = approved(args["target_id"], "stack_base", BASE_SIZE)
        base_center = (base_low + base_high) / 2
        goal = np.array([*base_center[:2], base_high[2] + PART_SIZE[2] / 2])
    source_id = part["support_id"]
    target_id = args["target_id"] if place else base["support_id"]
    delta = goal - part_center
    separation = -delta[1] if drawer else delta[1]
    waypoints = args.get("route_xy_m") if drawer else None
    extended_route = drawer and (waypoints or route_review)
    if source_id == target_id:
        raise ValueError("Quanta requires separate station tables")
    if not extended_route and (abs(delta[0]) > .033 or not 1.38 <= separation <= 1.55):
        raise ValueError("Quanta requires separate calibrated station lanes 1.38–1.55 m apart")

    def table(key, xy, bottom, *, min_inset=.088):
        item, path, low, high = approved(key, "station_table", TABLE_SIZE)
        if item.get("support_id") not in {None, "floor"} or abs(low[2]) > .004 or abs(bottom - high[2]) > .003:
            raise ValueError("Both parts must be seated on floor-standing Quanta tables")
        if not min_inset <= xy[0] - low[0] <= .125 or abs(xy[1] - (low[1] + high[1]) / 2) > .10:
            raise ValueError("Keep both parts near the front of their respective table")
        return path

    source_table = table(source_id, part_center[:2], low[2])
    target_table = table(target_id, goal[:2], base_high[2] if place else base_low[2],
                         min_inset=.022 if drawer else .088)
    first_station = goal if drawer else part_center
    dock = first_station[:2] - [PICK_DOCK_X, .266]
    spawn = [dock[0] - .73, dock[1], .015]
    # A continuous conservative corridor includes the initial approach, both
    # turns and the front of both tables. Exclude only the checked stations.
    aisle_low = np.array([spawn[0] - .50, dock[1] - .52])
    aisle_high = np.array([max(part_center[0], goal[0]) - .107, max(goal[1], part_center[1]) - .266 + .51])
    floor_low, floor_high = bounds(stage, "/World/Architecture/Floor")
    if abs(floor_high[2]) > .005 or (not extended_route and (
        (aisle_low < floor_low[:2]).any() or (aisle_high > floor_high[:2]).any()
    )):
        raise ValueError("Quanta approach leaves the generated floor")
    passage = drawer_room_passage(
        stage, layout or {}, (source_table, target_table), (dock[1], part_center[1] - .266),
        aisle_low, aisle_high,
    ) if drawer and not extended_route else None
    walls = {
        str(prim.GetPath()) for prim in stage.GetPrimAtPath("/World/Architecture").GetChildren()
        if prim.GetName().endswith("Wall")
    }
    paths = sorted(walls)
    scenery = {}
    for key in items.keys() - {args["object_id"], args["target_id"], source_id, target_id}:
        path = "/World/Objects/" + key
        paths.append(path)
        if items[key]["asset_id"].startswith("synthesis28_objects:"):
            scenery[key] = bounds(stage, path)
    route = geometry = None
    if extended_route:
        from .quanta_drawer_route import CLEAR_HEIGHT_M, RETREAT_M, plan_route, route_geometry

        tables = (source_table, target_table)
        obstacles = {path: bounds(stage, path) for path in [*paths, *tables]}
        pickup_dock = part_center[:2] - [PICK_DOCK_X, .266]
        for point, table_path in zip((pickup_dock, dock), tables, strict=True):
            approach_low = point - [RETREAT_M + .5, .52]
            approach_high = point + [.36, .52]
            if (approach_low < floor_low[:2]).any() or (approach_high > floor_high[:2]).any():
                raise ValueError("Quanta table approach leaves the generated floor")
            for path, (low, high) in obstacles.items():
                if (path != table_path and low[2] < CLEAR_HEIGHT_M and
                        (low[:2] < approach_high).all() and (high[:2] > approach_low).all()):
                    raise ValueError(f"Obstruction in the Quanta table approach: {path}")
        geometry = route_geometry(layout or {}, dock, pickup_dock, (floor_low, floor_high), obstacles, tables)
        if waypoints:
            route = plan_route(geometry, waypoints)
    else:
        for path in paths:
            low, high = bounds(stage, path)
            if passage and path in walls and low[2] >= DRAWER_PASSAGE_HEIGHT_M:
                continue  # The lintel clears the Quanta travel envelope.
            if (low[:2] < aisle_high).all() and (high[:2] > aisle_low).all():
                raise ValueError(f"Obstruction in the Quanta aisle: {path}")
    return dict(part_path=part_path, base_path=base_path, part_center=part_center, goal=goal,
                tables=(source_table, target_table), scenery=scenery, spawn=spawn, lateral_m=float(delta[1]),
                doorway=passage, route=route, route_geometry=geometry, bare_table=place)

