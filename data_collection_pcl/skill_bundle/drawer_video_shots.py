"""Place cameras from the solved room layout and the measured drawer run."""

from bisect import bisect_left
from math import degrees

DRAWER_TOOL = "a42.quanta.load_drawer_between_stations"


def contains(rectangle, point, margin=0.):
    return all(rectangle[axis] + margin < point[axis] < rectangle[axis + 2] - margin for axis in (0, 1))


def wide_view(rectangle, wall_height):
    x0, y0, x1, y1 = rectangle
    x, y = (x0 + x1) / 2, (y0 + y1) / 2
    span = max(x1 - x0, 1.45 * (y1 - y0))
    return (x, y, .65), (x - .095 * span, y - .18 * span, wall_height + 1.12 * span), 25


def choose_detail(target, room, offsets, focal, fallback):
    for offset in offsets:
        eye = tuple(a + b for a, b in zip(target, offset, strict=True))
        if contains(room, eye, .10):
            return target, eye, focal
    return fallback


def make_shots(action, frames, metadata, layout, style):
    execution = action["result"]["outputs"]["execution"]
    stages = execution["phase_ticks"]
    paths = metadata["body_paths"]
    base = next(i for i, path in enumerate(paths) if path.endswith("/base_link/base_link"))
    drawer = paths.index("/World/Objects/" + execution["target_id"] + "/Moving")
    part = paths.index("/World/Objects/" + execution["object_id"])
    ticks = [frame["tick"] for frame in frames]
    base_positions = [frame["poses"][base] for frame in frames]
    drawer_start = frames[0]["poses"][drawer][:3]
    part_start = frames[0]["poses"][part][:3]
    width, depth = layout["floor_size_m"]
    floor = (-width / 2, -depth / 2, width / 2, depth / 2)
    wall_height = layout.get("walls", {}).get("height_m", 2.8)
    floor_camera = wide_view(floor, wall_height)
    rooms = {row["id"]: row["bounds_m"] for row in layout.get("rooms", ())}

    def room_for(point):
        return next((rectangle for rectangle in rooms.values() if contains(rectangle, point)), floor)

    def detail(point, *, drawer_view):
        x, y, z = point
        sign = -1 if drawer_view else 1
        target = (x - .07, y - .018, z + (.10 if drawer_view else .04))
        room = room_for(point)
        offsets = ((-.51, sign * .85, .67), (-.51, -sign * .85, .67), (-.77, .12, .74))
        return choose_detail(target, room, offsets, 34, wide_view(room, wall_height))

    windows = []

    def window(name, start, stop, camera, *, priority=1, speed=1):
        first, last = (min(len(ticks) - 1, bisect_left(ticks, step)) for step in (start, stop))
        if first < last:
            windows.append((first, last, name, camera, priority, speed))

    drawer_camera = detail(drawer_start, drawer_view=True)
    pick_camera = detail(part_start, drawer_view=False)
    starts_opening = next((frame["tick"] for frame, position in zip(frames, base_positions, strict=True)
                           if position[0] > drawer_start[0] - .67), stages["drawer_open"] - 800)
    window("Scene overview", ticks[0], ticks[0] + 600, floor_camera, speed=2)
    window("Open drawer", starts_opening, stages["drawer_open"], drawer_camera, priority=3)
    window("Grasp and lift", stages["source_dock"] - 80, stages["part_lifted"], pick_camera, priority=3)
    window("Place in drawer", stages["loaded_return"] - 100, stages["part_loaded"], drawer_camera, priority=3)
    window("Close drawer and stop", stages["part_loaded"], ticks[-1], drawer_camera, priority=3)

    for event in execution["doorway_crossings"]:
        door = event.get("portal")
        axis = door["axis"] if door else 1
        lateral = 1 - axis
        position = event["base"]["position_xyz_m"]
        room = rooms.get(event["from_room"], floor)
        plane = position[axis]
        sign = 1 if (room[axis] + room[axis + 2]) / 2 < plane else -1
        target = [*position[:2], .84]
        target[axis] += sign * .06
        offsets = []
        for distance, sideways in ((1.46, .62), (1.46, -.62), (1.04, .35), (1.04, -.35)):
            offset = [0., 0., 1.19]
            offset[axis], offset[lateral] = -sign * distance, sideways
            offsets.append(tuple(offset))
        view = choose_detail(tuple(target), room, offsets, 24, floor_camera)
        steps = [event[key]["world_step"] for key in ("base", "part") if key in event]
        label = f"Door {event['from_room']} to {event['to_room']}" + (" carrying part" if event["loaded"] else "")
        window(label, min(steps) - 330, max(steps) + 380, view, priority=2)

    for leg in execution.get("route_legs", ()):
        for turn in leg["turns"]:
            if abs(degrees(turn["angle_rad"])) < 150.:
                continue
            x, y = base_positions[bisect_left(ticks, turn["start_step"])][:2]
            room = room_for((x, y))
            sign = 1 if leg["loaded"] else -1
            view = choose_detail((x, y, .81), room, ((.40, sign * 1.03, 1.75), (.40, -sign * 1.03, 1.75),
                                                    (-.65, .60, 1.75)), 22, wide_view(room, wall_height))
            name = "Loaded U-turn" if leg["loaded"] else "Outbound U-turn"
            window(name, turn["start_step"] - 95, turn["end_step"] + 150, view, priority=2)

    cuts = sorted({0, len(frames) - 1} | {index for item in windows for index in item[:2]})
    for start, stop in zip(cuts, cuts[1:]):
        active = [item for item in windows if item[0] <= start and stop <= item[1]]
        if active:
            _, _, name, camera, _, speed = max(active, key=lambda item: item[4])
        else:
            name, speed = "Route transit", 2
            same_room = room_for(base_positions[start])
            camera = (wide_view(same_room, wall_height) if all(contains(same_room, p) for p in base_positions[start:stop + 1])
                      else floor_camera)
        shot = {"shot_name": name, "playback_rate": speed, "native_start_step": ticks[start], "native_end_step": ticks[stop]}
        shots_camera = floor_camera if style == "overview" else camera
        samples = [{**frame, "tick": (frame["tick"] - ticks[start]) / speed} for frame in frames[start:stop + 1]]
        yield {**action, "_drawer_camera": shots_camera, "_drawer_shot": shot}, samples
