"""Rectangular same-level room plans and shared wall collision geometry."""

from collections import defaultdict
from itertools import combinations

ARCHITECTURE = "/World/Architecture"
SIDES = ("left", "right", "front", "back")
EPSILON = 1e-6
WALL_THICKNESS_M = .12


def room_plan(layout):
    """Check the plan and return room rectangles and partition strips."""
    rooms = layout.get("rooms")
    if rooms is None:
        if "doorways" in layout:
            raise ValueError("Doorways require a room plan")
        return {}, []
    width, depth = layout["floor_size_m"]
    shell = (-width / 2, -depth / 2, width / 2, depth / 2)
    rectangles = {room["id"]: tuple(round(value, 6) for value in room["bounds_m"]) for room in rooms}
    if len(rectangles) != len(rooms):
        raise ValueError("Room IDs must be distinct")
    for x0, y0, x1, y1 in rectangles.values():
        if (x1 - x0 < 1.2 or y1 - y0 < 1.2 or x0 < shell[0] - EPSILON
                or y0 < shell[1] - EPSILON or x1 > shell[2] + EPSILON or y1 > shell[3] + EPSILON):
            raise ValueError("Room bounds must be on the floor and span at least 1.2 metres on each axis")
    for a, b in combinations(rectangles.values(), 2):
        if all(min(a[i + 2], b[i + 2]) - max(a[i], b[i]) > EPSILON for i in (0, 1)):
            raise ValueError("Room interiors must not overlap")
    area = sum((x1 - x0) * (y1 - y0) for x0, y0, x1, y1 in rectangles.values())
    if abs(area - width * depth) > 1e-4:
        raise ValueError("Room rectangles must cover the declared floor")

    adjacency = {}
    for (name_a, a), (name_b, b) in combinations(rectangles.items(), 2):
        for axis in (0, 1):
            other = 1 - axis
            ends = [(a[axis + 2], b[axis]), (b[axis + 2], a[axis])]
            shared = next((left for left, right in ends if abs(left - right) < EPSILON), None)
            low, high = max(a[other], b[other]), min(a[other + 2], b[other + 2])
            if shared is not None and high - low > EPSILON:
                adjacency[frozenset((name_a, name_b))] = (axis, shared, low, high)

    openings = defaultdict(list)
    wall_height = layout.get("walls", {}).get("height_m", 2.8)
    thickness = layout.get("walls", {}).get("thickness_m", WALL_THICKNESS_M)
    for door in layout.get("doorways", []):
        pair = frozenset(door["rooms"])
        strip = adjacency.get(pair)
        if strip is None:
            raise ValueError("A doorway must join two rooms with a shared edge")
        axis, plane, low, high = strip
        center = door["center_m"]
        start, end = center[1 - axis] - door["width_m"] / 2, center[1 - axis] + door["width_m"] / 2
        if (abs(center[axis] - plane) > EPSILON or start < low + thickness
                or end > high - thickness or door["height_m"] > wall_height + EPSILON):
            raise ValueError("A doorway must fit on the shared wall with clearance at each end")
        openings[pair].append((start, end, door["height_m"]))

    walls = []
    exterior_sides = layout.get("walls", {}).get("sides", SIDES)
    # The outer floor is one continuous slab. Each interior edge is authored
    # once, with two side segments and a lintel wherever a doorway is declared.
    for index, side in enumerate(SIDES):
        if side in exterior_sides:
            axis = index // 2
            other = 1 - axis
            plane = shell[axis + 2 * (index % 2)]
            walls.append((axis, plane, shell[other], shell[other + 2], 0., wall_height))
    for pair, (axis, plane, low, high) in adjacency.items():
        cursor = low
        for start, end, height in sorted(openings[pair]):
            if start < cursor + thickness:
                raise ValueError("Doorways on the same wall require a solid section between them")
            walls.append((axis, plane, cursor, start, 0., wall_height))
            if height < wall_height - EPSILON:
                walls.append((axis, plane, start, end, height, wall_height))
            cursor = end
        walls.append((axis, plane, cursor, high, 0., wall_height))
    return rectangles, walls


def wall_colliders(layout):
    _, strips = room_plan(layout)
    color = layout.get("style", {}).get("wall_rgb", [.70, .71, .68])
    thickness = layout.get("walls", {}).get("thickness_m", WALL_THICKNESS_M)
    rows = []
    for i, (axis, plane, low, high, bottom, top) in enumerate(strips):
        other = 1 - axis
        center, size = [0., 0., (bottom + top) / 2], [0., 0., top - bottom]
        center[axis], center[other] = plane, (low + high) / 2
        size[axis], size[other] = thickness, high - low
        # Ends are named Wall so the existing robot aisle checks see them.
        name = f"Section{i:02d}Wall"
        rows.append({"id": f"room_wall_{i:02d}", "prim": f"{ARCHITECTURE}/{name}", "type": "box",
                     "size": size, "translate": center, "physics": "static", "display_color": color})
    return rows
