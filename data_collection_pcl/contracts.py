"""Versioned Tool declarations and strict bounded demo arguments."""

from __future__ import annotations

import math
import re
from typing import Any

from . import team_plan

ENDPOINT = "a42.cart"
STATE = "a42.get_state"
GOTO = "a42.cart.goto_xy"
FORWARD = "a42.cart.move_forward"
PICK = "a42.quanta.pick_tray"
PLACE = "a42.quanta.place_tray"
SCENE_PICK = "a42.franka.pick_place_in_scene"
SCENE_SORT = "a42.franka.sort_in_scene"
SCENE_PUSH = "a42.franka.push_in_scene"
SCENE_STACK = "a42.franka.stack_in_scene"
OPEN_DRAWER = "a42.franka.open_drawer_in_scene"
PRESS_BUTTON = "a42.franka.press_button_in_scene"
OPEN_DOOR = "a42.franka.open_door_in_scene"
INSERT_PEG = "a42.franka.insert_peg_in_scene"
LOAD_DRAWER = "a42.franka.load_drawer_in_scene"
FIXTURE_SCENE_TOOLS = {
    OPEN_DRAWER: ("Physically grasp a drawer handle and open the drawer.", False),
    PRESS_BUTTON: ("Physically press a spring-return button to activate its indicator.", False),
    OPEN_DOOR: ("Physically grasp a handle and follow the cabinet door's hinge arc.", False),
    INSERT_PEG: ("Grasp an approved peg, align it and insert it into the approved socket.", True),
    LOAD_DRAWER: ("Open a drawer, place the part inside, then close the drawer in one episode.", True),
}
FRANKA_SCENE_TOOLS = {SCENE_PICK, SCENE_SORT, SCENE_PUSH, SCENE_STACK, *FIXTURE_SCENE_TOOLS}
SCENE_BACKEND = "isaac-franka-scene"
QUANTA_SCENE_PICK = "a42.quanta.pick_tray_in_scene"
QUANTA_SCENE_DELIVER = "a42.quanta.deliver_tray_in_scene"
QUANTA_SCENE_STACK = "a42.quanta.stack_between_stations"
QUANTA_SCENE_DRAWER = "a42.quanta.load_drawer_between_stations"
QUANTA_SCENE_PLACE = "a42.quanta.pick_place_in_scene"
QUANTA_SCENE_TOOLS = {QUANTA_SCENE_PICK, QUANTA_SCENE_DELIVER, QUANTA_SCENE_STACK, QUANTA_SCENE_DRAWER, QUANTA_SCENE_PLACE}
QUANTA_SCENE_BACKEND = "isaac-quanta-scene"
MAX_ACTION_MS = {tool: 900000 for tool in QUANTA_SCENE_TOOLS - {QUANTA_SCENE_PICK}}
R1_SCENE_SERVICE = "a42.r1pro.service_station_in_scene"
R1_SCENE_DELIVER = "a42.r1pro.deliver_part_in_scene"
R1_SCENE_STACK = "a42.r1pro.stack_between_stations"
R1_SCENE_INSERT = "a42.r1pro.insert_peg_between_stations"
R1_SCENE_DRAWER = "a42.r1pro.load_drawer_between_stations"
R1_SCENE_TOOLS = {R1_SCENE_SERVICE, R1_SCENE_DELIVER, R1_SCENE_STACK, R1_SCENE_INSERT, R1_SCENE_DRAWER}
R1_SCENE_BACKEND = "isaac-r1pro-scene"
SCENE_BACKENDS = {"franka": SCENE_BACKEND, "quanta": QUANTA_SCENE_BACKEND, "r1pro": R1_SCENE_BACKEND,
                  "team": team_plan.BACKEND}
MAX_ACTION_MS[team_plan.TOOL] = 900000
MAX_ACTION_MS[team_plan.SIM_TOOL] = 900000
SCENE_ID_PATTERN = r"^[a-f0-9]{32}$"
ENTITY_ID_PATTERN = r"^[A-Za-z][A-Za-z0-9_]{0,63}$"
SCENE_PICK_FIELDS = {"scene_id": SCENE_ID_PATTERN, "object_id": ENTITY_ID_PATTERN,
                     "target_id": ENTITY_ID_PATTERN}
QUANTA_SCENE_FIELDS = {"scene_id": SCENE_ID_PATTERN, "object_id": ENTITY_ID_PATTERN}
FIXTURE_FIELDS = {"scene_id": SCENE_ID_PATTERN, "fixture_id": ENTITY_ID_PATTERN}
CART_TOOLS = {GOTO, FORWARD}
QUANTA_TOOLS = {PICK, PLACE}
ACTION_TOOLS = CART_TOOLS | QUANTA_TOOLS
ARM_PROFILES = {"franka", "ur5e"}
CONTACT_PICK_PROFILES = {"franka", "ur5e", "r1pro"}
CONTACT_PICK_TOOLS = {f"a42.{name}.pick_place" for name in CONTACT_PICK_PROFILES}
LEGGED_PROFILES = {"aliengo", "g1", "pipergo2"}
EXTRA_PROFILES = ARM_PROFILES | LEGGED_PROFILES | {"r1pro", "drone_demo"}
PROFILES = {"cart", "quanta"} | EXTRA_PROFILES
EXTRA_TOOLS = {
    name: {f"a42.{name}.{op}" for op in operations}
    for name, operations in {
        **{name: ("move_joints", "move_eef", "set_gripper", "home") for name in ARM_PROFILES},
        **{name: ("move_forward", "turn", "stand") for name in LEGGED_PROFILES - {"g1"}},
        "g1": ("move_forward", "stand"),
        "r1pro": ("move_forward", "turn", "move_eef", "set_gripper"),
        "drone_demo": ("move_relative",),
    }.items()
}
ACTION_TOOLS |= set().union(*EXTRA_TOOLS.values())


def tools_for_backend(kind: str, *, contact_pick: bool = False) -> set[str]:
    if kind == team_plan.BACKEND:
        return {STATE, team_plan.TOOL, team_plan.SIM_TOOL, team_plan.CATALOG_TOOL}
    if kind == SCENE_BACKEND:
        return {STATE, *FRANKA_SCENE_TOOLS}
    if kind == QUANTA_SCENE_BACKEND:
        return {STATE, *QUANTA_SCENE_TOOLS}
    if kind == R1_SCENE_BACKEND:
        return {STATE, *R1_SCENE_TOOLS}
    if contact_pick:
        profile = kind.removeprefix("isaac-").removesuffix("-only")
        if profile not in CONTACT_PICK_PROFILES:
            raise ValueError(f"No contact pick/place profile for {kind}")
        return {STATE, f"a42.{profile}.pick_place"}
    if kind == "isaac-cart-only":
        return CART_TOOLS | {STATE}
    if kind == "isaac-quanta-only":
        return QUANTA_TOOLS | {STATE}
    profile = kind.removeprefix("isaac-").removesuffix("-only")
    if profile in EXTRA_TOOLS:
        return EXTRA_TOOLS[profile] | {STATE}
    raise ValueError(f"Unsupported backend: {kind}")


class RequestError(ValueError):
    def __init__(self, message: str, code: str = "invalid_request", status: int = 400):
        super().__init__(message)
        self.code = code
        self.status = status


def finite_number(value: Any, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (float, int)):
        raise RequestError(f"{label} must be a finite number")
    try:
        number = float(value)
    except OverflowError as error:
        raise RequestError(f"{label} is outside the supported numeric range") from error
    if not math.isfinite(number):
        raise RequestError(f"{label} must be finite")
    return number


def arguments(tool_id: str, value: Any) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise RequestError("arguments must be an object")
    if tool_id in {team_plan.TOOL, team_plan.SIM_TOOL}:
        try:
            return team_plan.arguments(value, tool_id)
        except ValueError as exc:
            raise RequestError(str(exc)) from exc
    if tool_id == SCENE_SORT:
        rows = value.get("assignments")
        if set(value) != {"scene_id", "assignments"} or not isinstance(rows, list) or len(rows) != 2:
            raise RequestError("Sort requires a scene and exactly two object-to-slot assignments")
        assignments = []
        for row in rows:
            if not isinstance(row, dict) or set(row) != {"object_id", "target_id"}:
                raise RequestError("Each sort assignment requires object_id and target_id")
            pair = arguments(SCENE_PICK, {**row, "scene_id": value["scene_id"]})
            assignments.append({key: pair[key] for key in ("object_id", "target_id")})
        if len({entry for row in assignments for entry in row.values()}) != 4:
            raise RequestError("Sort requires two distinct objects and two distinct targets")
        return {"scene_id": value["scene_id"], "assignments": assignments}
    if tool_id in FRANKA_SCENE_TOOLS | QUANTA_SCENE_TOOLS | R1_SCENE_TOOLS:
        if tool_id in FIXTURE_SCENE_TOOLS:
            fields = fixture_fields(tool_id)
        else:
            fields = QUANTA_SCENE_FIELDS if tool_id == QUANTA_SCENE_PICK else SCENE_PICK_FIELDS
        route = {"route_xy_m"} if tool_id == QUANTA_SCENE_DRAWER and "route_xy_m" in value else set()
        if set(value) != set(fields) | route or any(
            not isinstance(value[key], str) or not re.fullmatch(pattern, value[key])
            for key, pattern in fields.items()
        ):
            raise RequestError(f"Expected valid scene identifiers for {', '.join(fields)}")
        if "target_id" in fields and value["object_id"] == value["target_id"]:
            raise RequestError("Object and target must be distinct")
        if "part_id" in fields and value["part_id"] == value["fixture_id"]:
            raise RequestError("Fixture and part must be distinct")
        result = dict(value)
        if route:
            points = value["route_xy_m"]
            if not isinstance(points, list) or not 2 <= len(points) <= 8 or any(
                not isinstance(point, list) or len(point) != 2 for point in points
            ):
                raise RequestError("route_xy_m requires two to eight XY waypoints")
            result["route_xy_m"] = [[finite_number(n, "Route coordinate") for n in point] for point in points]
        return result
    if tool_id in CONTACT_PICK_TOOLS:
        return extra_arguments(tool_id, value)
    if tool_id in set().union(*EXTRA_TOOLS.values()):
        return extra_arguments(tool_id, value)
    if tool_id == GOTO:
        if set(value) != {"x_m", "y_m"}:
            raise RequestError("goto_xy requires exactly x_m and y_m in world coordinates")
        return {key: finite_number(item, key) for key, item in value.items()}
    if tool_id == FORWARD:
        if set(value) != {"distance_m"}:
            raise RequestError("move_forward requires exactly distance_m")
        distance = finite_number(value["distance_m"], "distance_m")
        if not 0.05 <= distance <= 0.5:
            raise RequestError("distance_m must be in [0.05, 0.5]")
        return {"distance_m": distance}
    if tool_id == PICK:
        if set(value) != {"lift_m"}:
            raise RequestError("pick_tray requires exactly lift_m")
        lift = finite_number(value["lift_m"], "lift_m")
        if not 0.04 <= lift <= 0.10:
            raise RequestError("lift_m must be in [0.04, 0.10]")
        return {"lift_m": lift}
    if tool_id == PLACE and not value:
        return {}
    if tool_id == STATE and not value:
        return {}
    raise RequestError("Unknown tool or unexpected query arguments", "unknown_tool", 404)


def fixture_fields(tool_id):
    return {**FIXTURE_FIELDS, **({"part_id": ENTITY_ID_PATTERN} if FIXTURE_SCENE_TOOLS[tool_id][1] else {})}


def tool_spec(tool_id: str) -> dict[str, Any]:
    if tool_id in {team_plan.TOOL, team_plan.SIM_TOOL, team_plan.CATALOG_TOOL}:
        return team_plan.tool_spec(tool_id)
    if tool_id in (QUANTA_SCENE_DELIVER, QUANTA_SCENE_STACK, QUANTA_SCENE_DRAWER, QUANTA_SCENE_PLACE, *R1_SCENE_TOOLS):
        robot, operation = tool_id.split(".")[1:]
        description = {
            QUANTA_SCENE_DELIVER: "Approach a source rack, lift the approved tray with measured-TCP assisted custody, "
                "carry it to the separate approved receiving rack, then place and stop.",
            QUANTA_SCENE_STACK: "Lift an approved workpiece by physical gripper contact, drive to the second "
                "table and stack it on a separate dynamic block with measured release and support.",
            QUANTA_SCENE_PLACE: "Pick the approved workpiece by physical gripper contact from its source table, "
                "drive to the approved receiving table (target_id), place it on the bare tabletop and verify "
                "contact support and position after release.",
            QUANTA_SCENE_DRAWER: "Open the approved drawer on table A by gripper contact, fetch the approved "
                "part from table B, return with clearance, place the part inside and close the drawer. "
                "Optional route_xy_m gives outbound waypoints between the calibrated table approaches. "
                "The route is checked against the generated room and doorway geometry, then reversed after pickup.",
            R1_SCENE_SERVICE: "Drive to the approved work station, use the appropriate arm to physically grasp, "
                "lift and set the workpiece on the adjacent pad, then stop.",
            R1_SCENE_DELIVER: "Drive to the source station, physically grasp the approved workpiece, carry it "
                "with the moving holonomic base and place it on the separate receiving pedestal, then stop.",
            R1_SCENE_STACK: "Pick a workpiece by contact at the source table, carry it between stations, "
                "and stack it stably on a second dynamic block at the destination.",
            R1_SCENE_INSERT: "Pick a peg by contact at the source table, carry it between stations, "
                "and seat it in the calibrated guide on the destination table.",
            R1_SCENE_DRAWER: "Open the drawer at table A by contact, drive to table B, grasp the workpiece, "
                "carry it back to A, load and close the drawer, and verify that the workpiece stays inside.",
        }[tool_id]
        properties = {key: {"type": "string", "pattern": pattern} for key, pattern in SCENE_PICK_FIELDS.items()}
        if tool_id == QUANTA_SCENE_DRAWER:
            properties["route_xy_m"] = {"type": "array", "minItems": 2, "maxItems": 8,
                "items": {"type": "array", "minItems": 2, "maxItems": 2, "items": {"type": "number"}}}
        return {
            "tool_id": tool_id, "endpoint_id": f"a42.{robot}",
            "operation": operation, "implementation_id": f"pengcheng-a42-{robot}-scene",
            "semantics": "action", "description": description,
            "input_schema": {"type": "object", "required": list(SCENE_PICK_FIELDS),
                             "properties": properties,
                             "additionalProperties": False},
            "output_schema": {"type": "object"},
        }
    if tool_id == QUANTA_SCENE_PICK:
        return {
            "tool_id": tool_id, "endpoint_id": "a42.quanta", "operation": "pick_tray_in_scene",
            "implementation_id": "pengcheng-a42-quanta-scene", "semantics": "action",
            "description": "Place the CAD Quanta robot in a validated factory revision, drive along "
                           "a checked straight aisle and lift the approved tray using measured-TCP "
                           "assisted custody. One operation per runtime with native recording.",
            "input_schema": {"type": "object", "required": list(QUANTA_SCENE_FIELDS),
                             "properties": {key: {"type": "string", "pattern": pattern}
                                            for key, pattern in QUANTA_SCENE_FIELDS.items()},
                             "additionalProperties": False},
            "output_schema": {"type": "object"},
        }
    if tool_id in FRANKA_SCENE_TOOLS:
        descriptions = {
            SCENE_PICK: "Physically transfer an approved cube to an approved support.",
            SCENE_SORT: "Sort two approved cubes onto distinct approved destination slots in one continuous episode.",
            SCENE_PUSH: "Use finger contact to slide an approved part into a goal region on the same surface.",
            SCENE_STACK: "Pick up an approved cube and leave it supported by a second dynamic block.",
            **{tool: entry[0] for tool, entry in FIXTURE_SCENE_TOOLS.items()},
        }
        identifiers = fixture_fields(tool_id) if tool_id in FIXTURE_SCENE_TOOLS else SCENE_PICK_FIELDS
        fields = {key: {"type": "string", "pattern": pattern} for key, pattern in identifiers.items()}
        if tool_id == SCENE_SORT:
            fields = {"scene_id": fields.pop("scene_id"), "assignments": {
                "type": "array", "minItems": 2, "maxItems": 2,
                "items": {"type": "object", "required": list(fields), "properties": fields,
                          "additionalProperties": False},
            }}
        return {
            "tool_id": tool_id, "endpoint_id": "a42.franka", "operation": tool_id.rsplit(".", 1)[-1],
            "implementation_id": "pengcheng-a42-franka-scene",
            "semantics": "action",
            "description": descriptions[tool_id] + " Use entity IDs from the validated scene revision and "
                           "check the task's measured terminal result.",
            "input_schema": {"type": "object", "required": list(fields), "properties": fields,
                             "additionalProperties": False},
            "output_schema": {"type": "object"},
        }
    if tool_id not in {*ACTION_TOOLS, *CONTACT_PICK_TOOLS, STATE}:
        raise RequestError("Unknown tool", "unknown_tool", 404)
    if tool_id in CONTACT_PICK_TOOLS or tool_id in set().union(*EXTRA_TOOLS.values()):
        return extra_spec(tool_id)
    properties = {
        GOTO: {"x_m": {"type": "number"}, "y_m": {"type": "number"}},
        FORWARD: {"distance_m": {"type": "number", "minimum": 0.05, "maximum": 0.5}},
        STATE: {},
        PICK: {"lift_m": {"type": "number", "minimum": 0.04, "maximum": 0.10}},
        PLACE: {},
    }[tool_id]
    return {
        "tool_id": tool_id,
        "endpoint_id": "a42.quanta" if tool_id in QUANTA_TOOLS else ENDPOINT,
        "operation": {
            GOTO: "goto_xy",
            FORWARD: "move_forward",
            STATE: "get_state",
            PICK: "pick_tray",
            PLACE: "place_tray",
        }[tool_id],
        "semantics": "query" if tool_id == STATE else "action",
        "description": {
            STATE: "Read cached measured robot/payload state; never steps or resets physics.",
            GOTO: "Move the isolated cart up to 0.5 m using the original controller and gates.",
            FORWARD: "Move 0.05–0.5 m along the measured current cart heading.",
            PICK: "Pick and lift the declared tray fixture using measured-TCP assisted attachment.",
            PLACE: "Return the held tray to its measured initial fixture pose and release it.",
        }[tool_id],
        "input_schema": {
            "type": "object",
            "properties": properties,
            "required": list(properties),
            "additionalProperties": False,
        },
        "output_schema": {"type": "object"},
        "robot_frame_profile": {
            "position_frame": "world",
            "up_axis": "Z",
            "position_unit": "m",
            "heading_unit": "rad",
            "forward_reference": "measured_cart_heading",
        },
    }


def extra_arguments(tool_id: str, value: dict) -> dict[str, Any]:
    _, profile, operation = tool_id.split(".")
    props = extra_spec(tool_id)["input_schema"]["properties"]
    if set(value) != set(props):
        raise RequestError(f"{operation} requires exactly {sorted(props)}")
    result = {}
    for key, item in value.items():
        if key == "opened":
            if type(item) is not bool:
                raise RequestError("opened must be a boolean")
            result[key] = item
        elif key == "arm":
            if item not in ("left", "right"):
                raise RequestError("arm must be left or right")
            result[key] = item
        elif key == "delta_rad":
            size = 7 if profile == "franka" else 6
            if not isinstance(item, list) or len(item) != size:
                raise RequestError(f"delta_rad must contain {size} arm joint deltas")
            result[key] = [finite_number(v, key) for v in item]
            if any(abs(v) > 0.15 for v in result[key]):
                raise RequestError("Each joint delta must be within ±0.15 rad")
        else:
            result[key] = finite_number(item, key)
    if operation in {"move_eef", "move_relative"}:
        distance = math.hypot(*(result[k] for k in ("dx_m", "dy_m", "dz_m")))
        if not 0.005 <= distance <= (0.5 if profile == "drone_demo" else 0.05):
            raise RequestError("Relative displacement exceeds this profile's declared bound")
    if operation == "move_forward":
        maximum = 1.0 if profile in {"aliengo", "pipergo2"} else 0.5
        if not 0.1 <= result["distance_m"] <= maximum:
            raise RequestError(f"distance_m must be in [0.1, {maximum}]")
    if operation == "turn" and not 0.05 <= abs(result["angle_rad"]) <= 0.3:
        raise RequestError("Turn angle magnitude must be in [0.05, 0.3] rad")
    return result


def extra_spec(tool_id: str) -> dict[str, Any]:
    _, profile, operation = tool_id.split(".")
    number = {"type": "number"}
    props = {
        "move_joints": {
            "delta_rad": {
                "type": "array",
                "items": {"type": "number", "minimum": -0.15, "maximum": 0.15},
                "minItems": 7 if profile == "franka" else 6,
                "maxItems": 7 if profile == "franka" else 6,
            }
        },
        "move_eef": {"dx_m": number, "dy_m": number, "dz_m": number},
        "set_gripper": {"opened": {"type": "boolean"}},
        "home": {},
        "pick_place": {},
        "stand": {},
        "move_forward": {"distance_m": {"type": "number", "minimum": 0.1,
                                        "maximum": 1.0 if profile in {"aliengo", "pipergo2"} else 0.5}},
        "turn": {"angle_rad": {"type": "number", "minimum": -0.3, "maximum": 0.3}},
        "move_relative": {"dx_m": number, "dy_m": number, "dz_m": number},
    }[operation].copy()
    if profile == "r1pro" and operation in {"move_eef", "set_gripper", "pick_place"}:
        props["arm"] = {"type": "string", "enum": ["left", "right"]}
    return {
        "tool_id": tool_id,
        "endpoint_id": f"a42.{profile}",
        "operation": operation,
        "semantics": "action",
        "description": (
            "KINEMATIC PRESENTATION ONLY; not physical flight. " if profile == "drone_demo" else ""
        )
        + ("One contact pick/place of the declared fixed-fixture test block per arm and startup. "
           if operation == "pick_place" else f"Bounded isolated {profile} {operation}; inspect live context and result."),
        "input_schema": {
            "type": "object",
            "properties": props,
            "required": list(props),
            "additionalProperties": False,
        },
        "output_schema": {"type": "object"},
        "robot_frame_profile": {
            "position_frame": "world",
            "position_unit": "m",
            "angle_unit": "rad",
            "joint_order": "see measured state",
            "relative_targets": True,
        },
    }
