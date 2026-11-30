"""Deterministic appearance sampling for immutable scene templates."""

import copy
import random
import secrets

from demo_presets import ROOM_FLOORS, ROOM_WALLS

APPEARANCE_VERSION = 1
FAMILIES = ("home", "industrial")


def plan(layout, template_scene_id, family, seed):
    """Return the styled layout and its replay information."""
    rng = random.Random(seed)
    revised = copy.deepcopy(layout)
    style = revised.setdefault("style", {})
    base_floor = style.get("floor_preset")
    floors = [name for name, (_, _, kind) in ROOM_FLOORS.items() if kind == family]

    def choose(choices, current):
        return rng.choice([name for name in choices if name != current])

    style.pop("floor_rgb", None)
    style["floor_preset"] = choose(floors, base_floor)
    if family == "industrial":
        walls = [name for name, (_, _, kind) in ROOM_WALLS.items() if kind == family]
        style["wall_preset"] = choose(walls, style.get("wall_preset"))
        style.pop("wall_rgb", None)
    room_floors = {}
    for room in sorted(revised.get("rooms", ()), key=lambda item: item["id"]):
        room["floor_preset"] = choose(floors, room.get("floor_preset", base_floor))
        room_floors[room["id"]] = room["floor_preset"]

    recipe = {
        "template_scene_id": template_scene_id, "family": family, "seed": seed,
        "version": APPEARANCE_VERSION, "floor_preset": style["floor_preset"], "room_floors": room_floors,
    }
    if "wall_preset" in style:
        recipe["wall_preset"] = style["wall_preset"]
    return revised, recipe


def signature(recipe):
    """Compare visible choices; the default floor is only visible without room overrides."""
    floor = sorted(recipe["room_floors"].items()) or recipe["floor_preset"]
    return recipe.get("wall_preset"), floor


def sample(layout, template_scene_id, family, seed=None, previous=None):
    if seed is not None:
        return plan(layout, template_scene_id, family, seed)
    prior_wall, prior_floor = signature(previous) if previous is not None else (None, None)
    for _ in range(64):
        revised, recipe = plan(layout, template_scene_id, family, secrets.randbits(31))
        wall, floor = signature(recipe)
        if floor != prior_floor and (family == "home" or wall != prior_wall):
            return revised, recipe
    raise ValueError("NO_DISTINCT_APPEARANCE_VARIANT")
