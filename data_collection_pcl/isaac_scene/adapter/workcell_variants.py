"""Sample compatible registered components. The Agent supplies their placements."""

import random
import secrets

TOOL_ID = "a42.franka.sample_workcell"
TASKS = ("load_drawer", "insert_peg")
SEED_MAX = (1 << 31) - 1

# Calibrated for the graphite assembly bench and the native Franka controller.
# The bounds are for the Agent's coarse placement preferences before solving.
FIXTURES = {
    "load_drawer": ("drawer", (.4775, 0., .735), (.362, -.176, .735)),
    "insert_peg": ("socket", (.326, .066, .735), (.326, -.070, .735)),
}
PALETTES = (
    {"floor_rgb": [.31, .35, .40], "wall_rgb": [.53, .60, .66]},
    {"floor_rgb": [.45, .39, .32], "wall_rgb": [.69, .65, .56]},
    {"floor_rgb": [.23, .33, .36], "wall_rgb": [.45, .57, .58]},
)


def plan(config, catalog, task, seed):
    """Return a deterministic selection and constraints for the supplied seed."""
    settings = config.get("a42_franka_variants", {})
    kits = settings.get(task, [])
    props = settings.get("floor_props", [])
    if len(kits) < 2 or len(props) < 2:
        raise ValueError("FRANKA_VARIANTS_NOT_CONFIGURED")
    rng = random.Random(seed)
    kit = rng.choice(kits)
    prop = rng.choice(props)
    style = dict(rng.choice(PALETTES))
    fixture, fixture_origin, pickup_origin = FIXTURES[task]
    roles = config.get("a42_pick_assets", {})
    if roles.get(kit["fixture"]) != ("fixture_drawer" if task == "load_drawer" else "fixture_socket"):
        raise ValueError("INVALID_VARIANT_FIXTURE")
    if roles.get(kit["part"]) != ("box" if task == "load_drawer" else "insertion_peg"):
        raise ValueError("INVALID_VARIANT_PART")

    calibrated_shift = kit.get("placement_shift_bounds_m")
    if calibrated_shift is None:
        shift, spread = rng.choice((-1, 1)) * rng.uniform(.014, .026), .003
    else:
        shift, spread = rng.uniform(*calibrated_shift), .0006
    slots = []

    def add(name, asset, support, point, delta, yaw):
        row = catalog.resolve(asset)
        expected_support = "floor" if support == "floor" else "surface"
        if not row["placement_supported"] or row["support_mode"] != expected_support:
            raise ValueError("INCOMPATIBLE_VARIANT_SUPPORT")
        slots.append({
            "id": name, "asset_id": asset, "label": row["label"], "support_id": support,
            "min_position_m": [round(p - d, 4) for p, d in zip(point, delta)],
            "max_position_m": [round(p + d, 4) for p, d in zip(point, delta)], "yaw_deg": yaw,
        })

    x, y, z = fixture_origin
    pickup_x, pickup_y, pickup_z = pickup_origin
    add("bench", "assembly_workbench", "floor", (.386, 0., 0.), (0., .006, 0.), 90)
    add(fixture, kit["fixture"], "bench", (x, y + shift, z), (spread, spread, 0.), 0)
    add("pickup", "bench_pick_fixture", "bench",
        (pickup_x, pickup_y + shift, pickup_z), (spread, spread, 0.), 0)
    add("part", kit["part"], "pickup",
        (pickup_x, pickup_y + shift, pickup_z + .04), (spread, spread, 0.), 0)
    add("floor_prop", prop, "floor", (1.28, rng.choice((-1.26, 1.26)), 0.), (.10, .09, 0.), 0)
    return {"variant": {"task": task, "seed": seed}, "style": style, "slots": slots}


def sample(config, catalog, arguments, previous=None):
    task = arguments["task"]
    if "seed" in arguments:
        return plan(config, catalog, task, arguments["seed"])

    for _ in range(96):
        candidate = plan(config, catalog, task, secrets.randbits(31))
        if previous is None or is_new(candidate, previous):
            return candidate
    raise ValueError("NO_DISTINCT_WORKCELL_VARIANT")


def is_new(candidate, previous):
    prior = {row["id"]: row["asset_id"] for row in previous["entities"]}
    return (candidate["style"] != previous.get("style") and
            all(slot["asset_id"] != prior.get(slot["id"]) for slot in candidate["slots"]
                if slot["id"] in {"part", "floor_prop"}))


def check_layout(config, catalog, layout):
    """Verify the sample without replacing the model's chosen preferences."""
    hint = plan(config, catalog, **layout["variant"])
    entities = {row["id"]: row for row in layout["entities"]}
    if layout.get("style") != hint["style"]:
        raise ValueError("VARIANT_STYLE_MISMATCH")
    for slot in hint["slots"]:
        row = entities.get(slot["id"])
        if (row is None or any(row[key] != slot[key] for key in ("asset_id", "support_id", "yaw_deg"))
                or row.get("yaw_deltas_deg", [0]) != [0]
                or not all(low <= value <= high for value, low, high in
                           zip(row["position_m"], slot["min_position_m"], slot["max_position_m"]))):
            raise ValueError("VARIANT_PLACEMENT_MISMATCH")
