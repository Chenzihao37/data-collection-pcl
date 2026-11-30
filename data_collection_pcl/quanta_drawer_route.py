"""Check waypoints for a contact drawer transfer through generated rooms."""

import numpy as np

RETREAT_M = .78
CLEARANCE_M = .70
CLEAR_HEIGHT_M = 1.9
MIN_LEG_M = .60
MAX_ROUTE_M = 13.
APPROACH_LANE_TOLERANCE_M = .05


def room_at(rooms, low, high, label):
    for room in rooms:
        rectangle = room["bounds_m"]
        if (low > rectangle[:2]).all() and (high < rectangle[2:]).all():
            return room["id"]
    raise ValueError(f"{label} needs clearance inside a single room")


def route_geometry(layout, drawer_dock, pickup_dock, floor, obstacles, tables):
    """Report the composed geometry and station approaches for route authors."""
    if not layout.get("rooms"):
        raise ValueError("A waypoint route needs a generated room plan")
    rooms = layout["rooms"]
    approach = {}
    for role, dock, table in zip(("drawer", "pickup"), (drawer_dock, pickup_dock), reversed(tables), strict=True):
        low, high = obstacles[table]
        room = room_at(rooms, low[:2], high[:2], f"{role} table")
        stage_xy = dock - [RETREAT_M, 0.]
        if room_at(rooms, stage_xy - CLEARANCE_M, stage_xy + CLEARANCE_M, f"{role} staging point") != room:
            raise ValueError(f"{role} staging point needs to be in its table's room")
        approach[role] = {"room": room, "staging_xy_m": stage_xy.tolist(), "dock_xy_m": dock.tolist()}
    if approach["drawer"]["room"] == approach["pickup"]["room"]:
        raise ValueError("Route must connect two distinct work rooms")
    return {"rooms": rooms, "doorways": layout.get("doorways", []), "stations": approach,
            "floor_bounds_m": [*floor[0][:2].tolist(), *floor[1][:2].tolist()],
            "obstacles": [{"prim": path, "bounds_m": [*low[:2].tolist(), *high[:2].tolist()]}
                          for path, (low, high) in obstacles.items() if low[2] < CLEAR_HEIGHT_M],
            "limits": {"clearance_m": CLEARANCE_M, "min_door_height_m": CLEAR_HEIGHT_M,
                       "min_leg_m": MIN_LEG_M, "max_length_m": MAX_ROUTE_M,
                       "station_lane_tolerance_m": APPROACH_LANE_TOLERANCE_M,
                       "station_waypoint_side": "west"}}


def plan_route(geometry, waypoints):
    """Check Agent-supplied points against the swept aisle and the two approaches."""
    drawer, pickup = (geometry["stations"][role] for role in ("drawer", "pickup"))
    a, b = drawer["staging_xy_m"], pickup["staging_xy_m"]
    points = np.array([a, *waypoints, b])
    deltas = np.diff(points, axis=0)
    lengths = np.linalg.norm(deltas, axis=1)
    if lengths.sum() > MAX_ROUTE_M or (lengths < MIN_LEG_M).any():
        raise ValueError(f"Route needs legs of at least {MIN_LEG_M:g} m and at most {MAX_ROUTE_M:g} m total")
    for point, waypoint, role in ((a, points[1], "first"), (b, points[-2], "last")):
        dx, dy = waypoint - point
        if dx >= -MIN_LEG_M or abs(dy) > APPROACH_LANE_TOLERANCE_M:
            raise ValueError(f"The {role} waypoint must be west of its staging point on the same y lane")

    room_specs = geometry["rooms"]
    rectangles = {room["id"]: room["bounds_m"] for room in room_specs}
    rooms = [drawer["room"], *(room_at(room_specs, point - CLEARANCE_M, point + CLEARANCE_M, f"Waypoint {i}")
                               for i, point in enumerate(points[1:-1], 1)), pickup["room"]]
    floor = geometry["floor_bounds_m"]
    legs = []
    for i, (start, end) in enumerate(zip(points, points[1:])):
        sweep_low = np.minimum(start, end) - CLEARANCE_M
        sweep_high = np.maximum(start, end) + CLEARANCE_M
        if (sweep_low < floor[:2]).any() or (sweep_high > floor[2:]).any():
            raise ValueError(f"Route leg {i + 1} leaves the generated floor")
        for obstacle in geometry["obstacles"]:
            low, high = obstacle["bounds_m"][:2], obstacle["bounds_m"][2:]
            if (low < sweep_high).all() and (high > sweep_low).all():
                raise ValueError(f"Route leg {i + 1} is obstructed by {obstacle['prim']}")
        origin, destination = rooms[i:i + 2]
        portal = None
        if origin != destination:
            portal = shared_portal(geometry["doorways"], rectangles, origin, destination, start, end)
        legs.append({"from_xy_m": start.tolist(), "to_xy_m": end.tolist(), "portal": portal})

    if not any(leg["portal"] for leg in legs):
        raise ValueError("Route does not cross a doorway")
    return legs


def shared_portal(doorways, rectangles, origin, destination, start, end):
    a, b = rectangles[origin], rectangles[destination]
    for door in doorways:
        if set(door["rooms"]) != {origin, destination} or door["height_m"] < CLEAR_HEIGHT_M:
            continue
        for axis, plane in enumerate(door["center_m"]):
            if not ((abs(a[axis + 2] - plane) < 1e-6 and abs(b[axis] - plane) < 1e-6) or
                    (abs(b[axis + 2] - plane) < 1e-6 and abs(a[axis] - plane) < 1e-6)):
                continue
            frac = (plane - start[axis]) / (end[axis] - start[axis])
            lateral = start[1 - axis] + frac * (end[1 - axis] - start[1 - axis])
            center, half = door["center_m"][1 - axis], door["width_m"] / 2
            if 0. < frac < 1. and abs(lateral - center) + CLEARANCE_M < half:
                return {"axis": axis, "plane_m": plane, "min_m": center - half, "max_m": center + half,
                        "height_m": door["height_m"], "direction": 1 if end[axis] > start[axis] else -1,
                        "from_room": origin, "to_room": destination}
    raise ValueError(f"No clear doorway from {origin} to {destination}")
