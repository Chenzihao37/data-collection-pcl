"""Uniform reference-room scaling before robots and workpieces are added."""

from copy import deepcopy

SCALE_MIN, SCALE_MAX = .25, 4.
SIDES = ("front", "back", "left", "right")


class SceneScaleError(ValueError):
    """A scale request cannot preserve the required scene geometry."""


def height_interval(targets):
    """Intersect the scale intervals required by the requested surface heights."""
    lower, upper = SCALE_MIN, SCALE_MAX
    for row in targets:
        height = row["height_m"]
        minimum, maximum = row["target_min_m"], row["target_max_m"]
        if height <= 0 or minimum > maximum:
            raise SceneScaleError("Each height target needs a positive surface height and an ordered target range")
        lower = max(lower, minimum / height)
        upper = min(upper, maximum / height)
    if lower > upper:
        raise SceneScaleError("No uniform scale satisfies all surface height targets")
    return lower, upper


def normalize_layout(layout):
    request = layout.get("scene_scale")
    if request is None:
        return layout, None
    if layout.get("robots") or "variant" in layout or any(
        item.get("initial_container_id") for item in layout["entities"]
    ):
        raise SceneScaleError("Scale the reference environment before adding robots, workpieces, or calibrated variants")

    scaled = deepcopy(layout)
    del scaled["scene_scale"]
    width, depth = scaled["floor_size_m"]
    walls = scaled.get("walls")
    if "rooms" in scaled and walls is None:
        walls = scaled["walls"] = {"sides": list(SIDES), "height_m": 2.8}
    lower, upper = height_interval(request.get("height_targets", ()))
    limits = [(width, 2., 30.), (depth, 2., 30.)]
    if walls:
        limits.append((walls["height_m"], 2., 8.))
    for door in scaled.get("doorways", ()):
        limits.extend(((door["width_m"], .65, 8.), (door["height_m"], 1.8, 8.)))
    for item in scaled["entities"]:
        limits.append((item.get("asset_scale", 1.), SCALE_MIN, SCALE_MAX))
    for size, minimum, maximum in limits:
        lower, upper = max(lower, minimum / size), min(upper, maximum / size)
    factor = request.get("factor", min(max(1., lower), upper))
    if not lower <= factor <= upper:
        raise SceneScaleError("Uniform scale would put the authored dimensions outside the scene limits")

    def vector(values):
        return [value * factor for value in values]

    scaled["floor_size_m"] = vector((width, depth))
    scaled["floor_thickness_m"] = scaled.get("floor_thickness_m", .1) * factor
    if walls:
        default_thickness = .12 if "rooms" in scaled else min(.12, max(.05, min(width, depth) * .015))
        walls["thickness_m"] = walls.get("thickness_m", default_thickness) * factor
        walls["height_m"] *= factor
    for room in scaled.get("rooms", ()):
        room["bounds_m"] = vector(room["bounds_m"])
    for door in scaled.get("doorways", ()):
        door["center_m"] = vector(door["center_m"])
        door["width_m"] *= factor
        door["height_m"] *= factor
    for field in ("position_m", "look_at_m"):
        scaled["camera"][field] = vector(scaled["camera"][field])
    for item in scaled["entities"]:
        item["position_m"] = vector(item["position_m"])
        item["asset_scale"] = item.get("asset_scale", 1.) * factor
    return scaled, factor
