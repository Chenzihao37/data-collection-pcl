"""Public plan vocabulary for robots in one generated scene."""

import json

TOOL = "a42.team.run_scene_plan"
SIM_TOOL = "a42.sim.run_scene_plan"
CATALOG_TOOL = "a42.sim.list_tasks"
BACKEND = "isaac-team-scene"
POINT = {"type": "array", "minItems": 2, "maxItems": 2,
         "items": {"type": "number", "minimum": -100, "maximum": 100}}
IDENT = {"type": "string", "pattern": r"^[A-Za-z][A-Za-z0-9_]{0,63}$"}
ROLES = {"quanta", "r1pro"}
SHARED_MODELS = ROLES | {"franka"}
TRANSFER = {"object_id": IDENT, "target_id": IDENT}
CONTACT_ACTIONS = {"push_rope": TRANSFER, "fasten_screw": {"fixture_id": IDENT}}
FRANKA_FIXTURES = {
    "open_drawer": ("drawer", {"fixture_id": IDENT}),
    "open_door": ("door", {"fixture_id": IDENT}),
    "press_button": ("button", {"fixture_id": IDENT}),
    "drawer_cycle": ("drawer", {"fixture_id": IDENT, "part_id": IDENT}),
    "insert_peg": ("socket", {"fixture_id": IDENT, "part_id": IDENT}),
}
ACTIONS = {
    "quanta.navigate": {"waypoints_xy_m": {"type": "array", "minItems": 1, "maxItems": 8, "items": POINT}},
    "r1pro.navigate": {"waypoints_xy_m": {"type": "array", "minItems": 1, "maxItems": 8, "items": POINT}},
    "quanta.unload_drawer": {"object_id": IDENT, "drawer_id": IDENT, "target_id": IDENT},
    "r1pro.pick_part": {"object_id": IDENT},
    "r1pro.load_drawer": {"object_id": IDENT, "drawer_id": IDENT},
    "franka.pick_place": TRANSFER,
    "franka.push": TRANSFER,
    "franka.stack": TRANSFER,
    "franka.sort": {"assignments": {"type": "array", "minItems": 2, "maxItems": 2,
                                   "items": {"type": "object", "additionalProperties": False,
                                             "properties": TRANSFER, "required": list(TRANSFER)}}},
    **{f"franka.{action}": fields for action, (_, fields) in FRANKA_FIXTURES.items()},
    "quanta.pick_place": TRANSFER,
    "quanta.stack": TRANSFER,
    "quanta.load_drawer": {"object_id": IDENT, "drawer_id": IDENT},
    "quanta.pick_tray": {"object_id": IDENT},
    "quanta.deliver_tray": TRANSFER,
    "r1pro.open_drawer": {"drawer_id": IDENT},
    "r1pro.place_part": TRANSFER,
    "r1pro.stack": TRANSFER,
    "r1pro.pick_peg": {"object_id": IDENT},
    "r1pro.seat_peg": TRANSFER,
    **{f"{robot}.{action}": fields for robot in sorted(SHARED_MODELS)
       for action, fields in CONTACT_ACTIONS.items()},
}
LEGACY_ACTIONS = {"quanta.navigate", "quanta.unload_drawer", "r1pro.navigate", "r1pro.pick_part", "r1pro.load_drawer"}


def object_schema(fields, optional=()):
    return {"type": "object", "additionalProperties": False, "properties": fields,
            "required": [key for key in fields if key not in optional]}


SCENE_ID = {"type": "string", "pattern": "^[a-f0-9]{32}$"}
INPUT = object_schema({
    "scene_id": SCENE_ID,
    "spawn_xy_m": object_schema({"quanta": POINT, "r1pro": POINT}),
    "steps": {"type": "array", "minItems": 1, "maxItems": 16, "items": {"oneOf": [
        object_schema({"id": IDENT, "action": {"type": "string", "const": action},
                       "depends_on": {"type": "array", "items": IDENT, "uniqueItems": True}, **fields},
                      optional=("depends_on",))
        for action, fields in ACTIONS.items() if action in LEGACY_ACTIONS
    ]}},
})
PUBLIC_ACTIONS = {}
for qualified, fields in ACTIONS.items():
    schemas = PUBLIC_ACTIONS.setdefault(qualified.split(".")[1], [])
    if fields not in schemas:
        schemas.append(fields)
SIM_INPUT = object_schema({
    "scene_id": SCENE_ID,
    "steps": {"type": "array", "minItems": 1, "maxItems": 16, "items": {"oneOf": [
        object_schema({"id": IDENT, "robot_id": IDENT, "action": {"const": action},
                       "depends_on": {"type": "array", "items": IDENT, "uniqueItems": True}, **fields},
                      optional=("depends_on",))
        for action, schemas in PUBLIC_ACTIONS.items() for fields in schemas
    ]}},
})


def arguments(value, tool=TOOL):
    from jsonschema import Draft202012Validator

    json.dumps(value, allow_nan=False)
    schema = SIM_INPUT if tool == SIM_TOOL else INPUT
    error = next(Draft202012Validator(schema).iter_errors(value), None)
    if error is not None:
        raise ValueError(f"Invalid team plan: {error.message}")
    return value


def bind_scene_plan(params, layout):
    """Resolve named robot instances from the exact scene revision being executed."""
    placements = layout.get("robots", [])
    actors = {robot["id"]: robot["model"] for robot in placements}
    models = set(actors.values())
    if not models or len(placements) != len(models) or not models <= SHARED_MODELS:
        raise ValueError("Register one to three robots with distinct IDs and models (quanta, r1pro, franka)")
    if any(robot.get("yaw_deg", 0) != 0 for robot in placements if robot["model"] in ROLES):
        raise ValueError("The mobile robots must start facing world +X")
    entities = {item["id"]: item for item in layout["entities"]}
    steps = []
    for step in params["steps"]:
        model = actors.get(step["robot_id"])
        if model is None:
            raise ValueError(f"Unknown scene robot {step['robot_id']}")
        action = f"{model}.{step['action']}"
        if action not in ACTIONS:
            raise ValueError(f"Robot {step['robot_id']} ({model}) does not support {step['action']}")
        if step.keys() - {"id", "robot_id", "action", "depends_on"} != ACTIONS[action].keys():
            raise ValueError(f"{step['robot_id']} {step['action']} requires {', '.join(ACTIONS[action])}")
        part = entities.get(step.get("object_id"), {})
        if step["action"] == "unload_drawer" and part.get("initial_container_id") != step["drawer_id"]:
            raise ValueError(f"{step['object_id']} must declare initial_container_id={step['drawer_id']} in the scene")
        steps.append({**{key: value for key, value in step.items() if key != "robot_id"}, "action": action})
    return {"scene_id": params["scene_id"], "steps": steps,
            "spawn_xy_m": {robot["model"]: robot["spawn_xy_m"] for robot in placements}}, actors


def catalog():
    notes = {
        "quanta.navigate": "World XY waypoints. Turns before driving forward.",
        "quanta.unload_drawer": "Moves a contained part to an empty table and leaves the drawer open.",
        "quanta.load_drawer": "Opens a drawer, fetches an exposed block from another table, then loads and closes it.",
        "quanta.pick_tray": "Lifts an approved rack tray using measured two-hand TCP assistance.",
        "quanta.deliver_tray": "Picks, carries and releases an approved tray using measured two-hand TCP assistance.",
        "r1pro.navigate": "World XY waypoints. Drives forward or sideways, turning in place before rearward legs. "
                          "Keeps the currently held part in its gripper.",
        "r1pro.place_part": "Releases a held block on an approved receiving support after pick_part.",
        "r1pro.stack": "Places a held block on an approved lower block after pick_part.",
        "r1pro.seat_peg": "Inserts the held peg in an approved socket after pick_peg.",
        "r1pro.load_drawer": "Places a held block in an already opened drawer and closes it.",
        "r1pro.open_drawer": "Opens a compatible drawer with an empty gripper.",
        "franka.drawer_cycle": "Opens the drawer, loads the part and closes the drawer.",
    }
    notes.update({
        f"{robot}.{action}": description
        for robot in SHARED_MODELS
        for action, description in {
            "push_rope": "Pushes pcl_deformable_rope with the native jaws into pcl_rope_goal on the same support.",
            "fasten_screw": "Grips the hex head of pcl_helical_fastener and tightens it to the measured seat.",
        }.items()
    })
    return {
        "robots": {
            model: [{"action": action.split(".")[1], "parameters": list(fields), "description": notes.get(action, "")}
                    for action, fields in ACTIONS.items() if action.startswith(model + ".")]
            for model in sorted(SHARED_MODELS)
        },
        "max_steps": SIM_INPUT["properties"]["steps"]["maxItems"],
        "one_instance_per_model": True,
        "shared_physics": True,
    }


def tool_spec(tool=TOOL):
    if tool == CATALOG_TOOL:
        return {"tool_id": tool, "endpoint_id": "a42.team", "operation": "list_tasks",
                "implementation_id": "data-collection-pcl-team-scene", "semantics": "query",
                "description": "List the operations each robot model supports in the shared scene plan.",
                "input_schema": object_schema({}), "output_schema": {"type": "object"}}
    if tool == SIM_TOOL:
        return {"tool_id": tool, "endpoint_id": "a42.team", "operation": "run_composed_scene",
                "implementation_id": "data-collection-pcl-team-scene", "semantics": "action",
                "description": "Execute a dependency plan in a validated scene revision. Read the robot instance "
                               "IDs and spawn positions previously declared in the scene layout. Declare any one to "
                               "three of Quanta, R1Pro and Franka; each model can appear once. "
                               "Read a42.sim.list_tasks for the live robot-to-operation mapping. "
                               "Use world XY waypoints and depends_on step IDs. Quanta turns before driving "
                               "forward on every leg, including transitions out of a workcell. "
                               "R1Pro turns before rearward legs and translates forward or sideways. "
                               "Independent steps run in one "
                               "physics world. Report measured outcomes, overlap, and stop.",
                "input_schema": SIM_INPUT, "output_schema": {"type": "object"}}
    return {"tool_id": TOOL, "endpoint_id": "a42.team", "operation": "run_scene_plan",
            "implementation_id": "data-collection-pcl-team-scene", "semantics": "action",
            "description": "Execute an explicit compatible dependency plan for Quanta and R1Pro in one "
                           "validated Isaac Sim scene. Both start at the supplied world XY in metres facing +X. "
                           "Run independent steps on the same physics clock and wait for the named dependencies. "
                           "unload_drawer starts with its object in the drawer, places it on the target table, "
                           "and leaves the drawer open. R1Pro can pick an approved part from its station, "
                           "navigate while holding it, then load and close the open drawer. A failed "
                           "simulation is retried from the same validated initial scene, up to three "
                           "total attempts. Report per-attempt results, physics overlap and measured stop.",
            "input_schema": INPUT, "output_schema": {"type": "object"}}
