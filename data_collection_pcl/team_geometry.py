"""Conservative clearance and calibrated docking for team plans."""

import json
import math
import sys

import numpy as np

from .contracts import (
    INSERT_PEG,
    LOAD_DRAWER,
    OPEN_DOOR,
    OPEN_DRAWER,
    PRESS_BUTTON,
    SCENE_PUSH,
    SCENE_SORT,
    SCENE_STACK,
)
from .generated_scene import bounds, xyz
from .isaac_scene.contact.scene_assets import (
    GOAL_ASSET, HEAD_FROM_STAND_X, HEAD_HEIGHT, HEAD_Z, ROPE_ASSET, ROPE_HOME_XY, ROPE_TOP, SCREW_ASSET,
)
from .quanta_workcell import PICK_DOCK_X
from .team_plan import CONTACT_ACTIONS, FRANKA_FIXTURES

ROBOT_RADIUS = {"quanta": .54, "r1pro": .43}
TRAVEL_HEIGHT = {"quanta": 1.8, "r1pro": 1.9}
FRANKA_CLEARANCE = "Franka work area"
# The Quanta lift collision box sweeps a 0.416 m radius while turning.
QUANTA_TABLE_TURN_CLEARANCE_M = .45
R1_DRAWER_BACKOFF_M = .22
FRANKA_FIXTURE_TOOLS = {"open_drawer": OPEN_DRAWER, "open_door": OPEN_DOOR, "press_button": PRESS_BUTTON,
                        "drawer_cycle": LOAD_DRAWER, "insert_peg": INSERT_PEG}
FRANKA_TABLETOP_TOOLS = {"push": SCENE_PUSH, "sort": SCENE_SORT, "stack": SCENE_STACK}
R1_RECEIVE = {"place_part": "receiving", "stack": "stack_base", "seat_peg": "socket"}


def franka_frame(spawn):
    angle = math.radians(spawn.get("yaw_deg", 0.0))
    c, s = math.cos(angle), math.sin(angle)
    return np.array([*spawn["spawn_xy_m"], .4]), np.array([[c, -s, 0.], [s, c, 0.], [0., 0., 1.]])


def intersects(start, end, low, high):
    enter, leave = 0., 1.
    for a, b, minimum, maximum in zip(start, end, low, high, strict=True):
        delta = b - a
        if abs(delta) < 1e-9:
            if not minimum <= a <= maximum:
                return False
        else:
            roots = sorted(((minimum - a) / delta, (maximum - a) / delta))
            enter, leave = max(enter, roots[0]), min(leave, roots[1])
            if leave < enter:
                return False
    return True


class Inventory:
    def __init__(self, layout, quanta, r1pro, franka=None):
        self.entities = {item["id"]: item for item in layout["entities"]}
        self.approved = {"quanta": quanta, "r1pro": r1pro, "franka": franka or {}}
        self.franka = next((robot for robot in layout.get("robots", []) if robot["model"] == "franka"), None)

    def path(self, name):
        if name not in self.entities:
            raise ValueError(f"Unknown solved scene entity {name}")
        return f"/World/Objects/{name}"

    def role(self, robot, name, role):
        self.path(name)
        item = self.entities[name]
        if self.approved[robot].get(item["asset_id"]) != role or abs(item["yaw_deg"]) > .1:
            raise ValueError(f"{name} must be an approved axis-aligned {robot} {role}")
        return item

    def describe(self, action, args):
        robot, name = action.split(".")
        resources = {f"robot:{robot}"}
        if name == "navigate":
            return resources
        if name in CONTACT_ACTIONS:
            return resources | self.contact_resources(name, args)
        if robot == "franka":
            return resources | self.franka_resources(name, args)
        if name == "open_drawer":
            drawer = args["drawer_id"]
            self.role(robot, drawer, "drawer")
            return resources | {f"fixture:{drawer}"} | self.support_resources(drawer)
        obj = args["object_id"]
        resources.add(f"part:{obj}")
        if name in {"pick_tray", "deliver_tray"}:
            tray = self.role(robot, obj, "tray")
            source = tray["support_id"]
            self.role(robot, source, "rack")
            resources.add(f"fixture:{source}")
            if name == "deliver_tray":
                target = args["target_id"]
                self.role(robot, target, "rack")
                if source == target:
                    raise ValueError("Tray delivery needs distinct racks")
                resources.add(f"fixture:{target}")
            return resources
        item = self.role(robot, obj, "peg" if name in {"pick_peg", "seat_peg"} else "block")
        if name in {"pick_part", "pick_peg"} or (robot == "quanta" and name in {"pick_place", "stack"}):
            if item.get("initial_container_id") is not None:
                raise ValueError(f"Table pickup needs an exposed part, but {obj} starts in a container")
            resources.update(self.support_resources(obj))
        if name in {"pick_part", "pick_peg"}:
            return resources
        if robot == "r1pro" and name in R1_RECEIVE:
            target = args["target_id"]
            self.role(robot, target, R1_RECEIVE[name])
            return resources | {f"fixture:{target}", f"part:{target}"} | self.support_resources(target)
        if robot == "quanta" and name in {"pick_place", "stack"}:
            target = args["target_id"]
            self.role(robot, target, "stack_base" if name == "stack" else "station_table")
            return resources | {f"fixture:{target}", f"part:{target}"} | self.support_resources(target)
        drawer = args["drawer_id"]
        fixture = self.role(robot, drawer, "drawer")
        self.path(fixture["support_id"])
        resources.update({f"fixture:{drawer}", f"fixture:{fixture['support_id']}"})
        if name == "unload_drawer":
            destination = args["target_id"]
            if (destination == fixture["support_id"] or item["support_id"] not in {drawer, fixture["support_id"]}
                    or item.get("initial_container_id", drawer) != drawer):
                raise ValueError("Unload needs a separate receiving table and a part declared at the drawer station")
            self.role(robot, destination, "station_table")
            resources.add(f"fixture:{destination}")
        elif robot == "quanta":
            table = item["support_id"]
            self.role(robot, table, "station_table")
            if item.get("initial_container_id") or table == fixture["support_id"]:
                raise ValueError("Quanta drawer loading needs an exposed part on a separate source table")
            resources.update(self.support_resources(obj))
        return resources

    def contact_resources(self, action, args):
        required = ({args["object_id"]: ROPE_ASSET, args["target_id"]: GOAL_ASSET}
                    if action == "push_rope" else {args["fixture_id"]: SCREW_ASSET})
        if action == "push_rope" and len(required) != 2:
            raise ValueError("Use distinct rope and target scene entities")
        supports = set()
        resources = set()
        for name, asset in required.items():
            self.path(name)
            entity = self.entities[name]
            if (entity["asset_id"] != asset or abs(entity["yaw_deg"]) > .1
                    or entity.get("asset_scale", 1.) != 1. or entity.get("initial_container_id")):
                raise ValueError(f"{name} must be an exposed, unscaled {asset} with yaw 0")
            supports.add(entity["support_id"])
            resources |= {f"part:{name}", f"fixture:{name}"} | self.support_resources(name)
        if len(supports) != 1 or "floor" in supports:
            raise ValueError("Place the contact equipment on one shared worktop")
        return resources

    def support_resources(self, entity):
        return {f"fixture:{parent}" for parent in self.support_chain(entity)}

    def support_chain(self, entity):
        parents = []
        self.path(entity)
        while True:
            parent = self.entities[entity]["support_id"]
            if parent == "floor":
                return parents
            self.path(parent)
            if parent in parents:
                raise ValueError("Cyclic support hierarchy")
            parents.append(parent)
            entity = parent

    def franka_resources(self, name, args):
        if self.franka is None:
            raise ValueError("Franka requires a named scene placement")
        if name in FRANKA_FIXTURES:
            fixture = args["fixture_id"]
            self.franka_role(fixture, "fixture_" + FRANKA_FIXTURES[name][0])
            resources = {f"fixture:{fixture}"} | self.support_resources(fixture)
            if "part_id" in args:
                part = args["part_id"]
                self.franka_role(part, "insertion_peg" if name == "insert_peg" else "box")
                resources |= {f"part:{part}"} | self.support_resources(part)
            return resources
        resources = set()
        for pair in args["assignments"] if name == "sort" else [args]:
            obj, target = pair["object_id"], pair["target_id"]
            item = self.franka_role(obj, "push_piece" if name == "push" else "box")
            target_role = {"push": "push_goal", "stack": "stack_base"}.get(name, "support")
            self.franka_role(target, target_role)
            if item.get("initial_container_id") or item["support_id"] == target:
                raise ValueError("Franka needs an exposed workpiece and a distinct destination")
            if name != "push":
                self.franka_role(item["support_id"], "support")
            resources |= {f"part:{obj}", f"fixture:{target}", f"part:{target}"}
            resources |= self.support_resources(obj) | self.support_resources(target)
        return resources

    def franka_role(self, entity, role):
        self.path(entity)
        item = self.entities[entity]
        yaw = item["yaw_deg"] - self.franka.get("yaw_deg", 0.0)
        if self.approved["franka"].get(item["asset_id"]) != role or abs((yaw + 45.) % 90 - 45.) > .1:
            raise ValueError(f"{entity} must be an approved Franka {role} aligned to its workcell")
        return item


class Workcell(Inventory):
    def __init__(self, stage, layout, quanta, r1pro, franka=None):
        super().__init__(layout, quanta, r1pro, franka)
        self.stage = stage
        self.floor = bounds(stage, "/World/Architecture/Floor")
        self.obstacles = {self.path(key): bounds(stage, self.path(key)) for key in self.entities}
        for child in stage.GetPrimAtPath("/World/Architecture").GetChildren():
            if child.GetName().endswith("Wall"):
                self.obstacles[str(child.GetPath())] = bounds(stage, str(child.GetPath()))
        if self.franka is not None:
            origin, rotation = franka_frame(self.franka)
            corners = np.array([[x, y, z] for x in (-.25, .70) for y in (-.42, .42) for z in (-.40, 1.)])
            world = origin + corners @ rotation.T
            low, high = world.min(axis=0), world.max(axis=0)
            if (low[:2] < self.floor[0][:2]).any() or (high[:2] > self.floor[1][:2]).any():
                raise ValueError("Franka work area leaves the generated floor")
            for path, (lo, hi) in self.obstacles.items():
                if path.startswith("/World/Architecture/") and (high > lo).all() and (low < hi).all():
                    raise ValueError(f"Franka work area intersects {path}")
            self.obstacles[FRANKA_CLEARANCE] = (low, high)

    def check_route(self, robot, points, *, ignore=()):
        radius = ROBOT_RADIUS[robot]
        points = [np.asarray(point) for point in points]
        low, high = self.floor
        if any((point < low[:2] + radius).any() or (point > high[:2] - radius).any() for point in points):
            raise ValueError(f"{robot} route leaves the floor clearance")
        for start, finish in zip(points, points[1:], strict=False):
            for path, (lo, hi) in self.obstacles.items():
                if path not in ignore and lo[2] < TRAVEL_HEIGHT[robot] and intersects(
                    start, finish, lo[:2] - radius, hi[:2] + radius,
                ):
                    raise ValueError(f"{robot} route {start.tolist()} to {finish.tolist()} conflicts with {path}")

    def drawer_dock(self, robot, drawer):
        handle = xyz(self.stage, self.path(drawer) + "/Moving/Contact")
        if robot == "quanta":
            return self.quanta_dock(handle, self.entities[drawer]["support_id"])
        dock = handle[:2] - [.51, -.38]
        # A lower handle consumes more of the arm's vertical reach. Move
        # the shoulder closer, with clearance for the 0.24 m front envelope
        # of the chassis plus a 0.05 m margin from the support table.
        low_station = float(np.clip((1.35 - handle[2]) / .40, 0., 1.))
        table = self.path(self.entities[drawer]["support_id"])
        available = max(0., self.obstacles[table][0][0] - .29 - dock[0])
        dock += [min(.08 * low_station, available), -.13 * low_station]
        return dock

    def quanta_dock(self, contact, table):
        dock = contact[:2] - [PICK_DOCK_X, .266]
        front = self.obstacles[self.path(table)][0][0]
        dock[0] = min(dock[0], front - QUANTA_TABLE_TURN_CLEARANCE_M)
        return dock

    def source_station(self, part):
        return tuple(self.path(key) for key in (part, *self.support_chain(part)))

    def receive_target(self, target, height):
        low, high = self.obstacles[self.path(target)]
        return np.array([low[0] + .11, (low[1] + high[1]) / 2 + .04, high[2] + height])

    def clearance_x(self, drawer_dock, target_dock):
        return min(drawer_dock[0], target_dock[0]) - .65

    def contact_station(self, robot, action, args):
        """Resolve the authored worktop and the calibrated approach in world metres."""
        name = args["object_id"] if action == "push_rope" else args["fixture_id"]
        path = self.path(name)
        table = self.entities[name]["support_id"]
        low, high = self.obstacles[self.path(table)]
        top = float(high[2])
        origin = xyz(self.stage, path)
        offset = np.array(ROPE_HOME_XY[robot])
        if action == "push_rope":
            goal_bounds = np.array(self.obstacles[self.path(args["target_id"])])
            delta = goal_bounds[:, :2].mean(axis=0) - origin[:2]
            if not .085 <= delta[0] <= .142 or abs(delta[1]) > .021:
                raise ValueError(f"{args['target_id']} must be 8.5–14.2 cm ahead of the rope along +X")
            offset[0] += .022
            height_error = top - ROPE_TOP[robot]
        else:
            offset[0] += .026 if robot == "r1pro" else .008
            origin[0] += HEAD_FROM_STAND_X
            origin[2] += HEAD_HEIGHT
            height_error = origin[2] - HEAD_Z[robot]
        if abs(height_error) > (.085 if robot == "quanta" else .038):
            raise ValueError(f"The {robot} contact worktop is outside the calibrated height range")
        dock = origin[:2] - offset
        station = self.source_station(name)
        if robot == "franka":
            if self.franka is None or abs(self.franka.get("yaw_deg", 0.)) > .1:
                raise ValueError("Franka contact actions need a fixed base facing +X")
            if np.linalg.norm(dock - self.franka["spawn_xy_m"]) > .055:
                raise ValueError(f"{name} is out of the fixed Franka contact workspace")
        elif low[0] - dock[0] < (.245 if robot == "r1pro" else .315):
            raise ValueError(f"The {robot} contact dock overlaps the front edge of the worktop")
        cell = {"name": name, "origin": origin, "top": top, "dock": dock, "table_path": self.path(table),
                "height_error": float(height_error),
                "ignore": station + ((self.path(args["target_id"]),) if action == "push_rope" else ())}
        if action == "push_rope":
            cell["goal"] = goal_bounds[:, :2]
        return cell

    def check_waypoints(self, plan, spawns):
        positions = spawns.copy()
        departures = {}
        held = None
        open_drawers = set()
        contact_parts = set()
        tray_held = False
        for job in plan:
            robot, action = job.action.split(".")
            args = job.parameters
            if robot == "quanta" and tray_held and action != "navigate":
                raise ValueError("Quanta already holds a tray; choose a single deliver_tray action to pick and release")
            if action in CONTACT_ACTIONS:
                cell = self.contact_station(robot, action, args)
                if cell["name"] in contact_parts:
                    raise ValueError(f"Contact workpiece {cell['name']} is used in multiple plan steps")
                contact_parts.add(cell["name"])
                if robot == "r1pro" and held is not None:
                    raise ValueError("R1Pro needs an empty gripper for a contact workcell")
                if robot in ROBOT_RADIUS:
                    dock = cell["dock"]
                    approach = dock - [.32, 0.] if robot == "quanta" else dock
                    self.check_route(robot, [positions[robot], approach, dock],
                                     ignore=(*departures.get(robot, ()), *cell["ignore"]))
                    positions[robot], departures[robot] = dock, cell["ignore"]
                continue
            if job.action == "franka.pick_place":
                self.franka_transfer(args["object_id"], args["target_id"])
            elif robot == "franka":
                self.franka_parameters(action, args)
                if action == "open_drawer":
                    open_drawers.add(args["fixture_id"])
            if action == "navigate":
                points = [np.asarray(point) for point in args["waypoints_xy_m"]]
                self.check_route(robot, [positions[robot], points[0]], ignore=departures.pop(robot, ()))
                self.check_route(robot, points)
                positions[robot] = points[-1]
            elif action in {"pick_part", "pick_peg"}:
                part = args["object_id"]
                if held is not None:
                    raise ValueError(f"R1Pro must release {held} before picking {part}")
                held = part
                low, high = self.obstacles[self.path(part)]
                station = self.source_station(part)
                dock = (low + high)[:2] / 2 - [.56, -.51]
                self.check_route(robot, [positions[robot], dock], ignore=(*departures.get(robot, ()), *station))
                departures[robot], positions[robot] = station, dock
            elif action == "unload_drawer":
                drawer_dock = self.drawer_dock(robot, args["drawer_id"])
                target = self.quanta_dock(self.receive_target(args["target_id"], 0.), args["target_id"])
                positions[robot] = np.array([self.clearance_x(drawer_dock, target), target[1]])
                open_drawers.add(args["drawer_id"])
            elif robot == "r1pro" and action == "open_drawer":
                if held is not None:
                    raise ValueError("R1Pro needs an empty gripper to open a drawer")
                drawer = args["drawer_id"]
                dock = self.drawer_dock(robot, drawer)
                retreat = dock - [R1_DRAWER_BACKOFF_M, 0.]
                station = self.source_station(drawer)
                self.check_route(robot, [positions[robot], dock, retreat], ignore=(*departures.get(robot, ()), *station))
                positions[robot], departures[robot] = retreat, station
                open_drawers.add(drawer)
            elif robot == "r1pro" and action == "load_drawer":
                drawer = args["drawer_id"]
                if held != args["object_id"]:
                    raise ValueError("R1Pro must pick the matching part before loading a drawer")
                if drawer not in open_drawers:
                    raise ValueError("R1Pro needs an upstream step that leaves the destination drawer open")
                open_drawers.remove(drawer)
                held = None
                positions[robot] = self.drawer_dock(robot, drawer)
                departures[robot] = (self.path(drawer), self.path(self.entities[drawer]["support_id"]))
            elif robot == "quanta" and action == "load_drawer":
                drawer = args["drawer_id"]
                source = args["object_id"]
                low, high = self.obstacles[self.path(source)]
                source_dock = self.quanta_dock((low + high) / 2, self.entities[source]["support_id"])
                drawer_dock = self.drawer_dock(robot, drawer)
                positions[robot] = np.array([self.clearance_x(source_dock, drawer_dock), drawer_dock[1]])
            elif robot == "r1pro" and action in R1_RECEIVE:
                if held != args["object_id"]:
                    raise ValueError("R1Pro must pick the matching workpiece before releasing it")
                target = args["target_id"]
                dock = self.r1_receiving(action, args["object_id"], target)[0]
                self.check_route(robot, [positions[robot], dock],
                                 ignore=(*departures.get(robot, ()), *self.source_station(target)))
                departures[robot] = self.source_station(target)
                positions[robot] = dock
                held = None
            elif robot == "quanta" and action in {"pick_place", "stack"}:
                part, destination = args["object_id"], args["target_id"]
                (dock, _), target, _ = self.quanta_transfer(action, part, destination)
                clearance_x = self.clearance_x(dock, target)
                source_exit = np.array([clearance_x, dock[1]])
                target_entry = np.array([clearance_x, target[1]])
                self.check_route(robot, [positions[robot], dock, source_exit], ignore=self.source_station(part))
                self.check_route(robot, [source_exit, target_entry, target], ignore=self.source_station(destination))
                positions[robot] = target_entry
            elif action in {"pick_tray", "deliver_tray"}:
                tray, target = args["object_id"], args.get("target_id")
                origin, dock, goal, target_dock = self.tray_stations(tray, target)
                pre = dock - [.30, 0.]
                self.check_route(robot, [positions[robot], pre, dock], ignore=self.source_station(tray))
                if target is not None:
                    cross_x = min(dock[0], target_dock[0]) - .72
                    self.check_route(robot, [dock, [cross_x, origin[1]], [cross_x, goal[1]], target_dock],
                                     ignore=(*self.source_station(tray), self.path(target)))
                    positions[robot] = target_dock
                    departures[robot] = (self.path(target),)
                else:
                    tray_held = True
                    positions[robot] = dock
                    departures[robot] = self.source_station(tray)

    def tray_stations(self, tray, target):
        origin = xyz(self.stage, self.path(tray))
        source = self.entities[tray]["support_id"]
        a, b = self.obstacles[self.path(source)]
        if abs(origin[2] - .75) > .012 or abs(origin[2] - b[2]) > .008:
            raise ValueError("Quanta tray needs a rack supporting it at about 0.75 m")
        source_dock = origin[:2] - [.88, 0.]
        source_dock[0] = min(source_dock[0], a[0] - QUANTA_TABLE_TURN_CLEARANCE_M)
        if target is None:
            return origin, source_dock, None, None
        low, high = self.obstacles[self.path(target)]
        offset = (low + high - a - b)[:2] / 2
        if abs(offset[0]) > .15 or not 1.25 <= abs(offset[1]) <= 1.70 or abs(high[2] - .75) > .01:
            raise ValueError("Quanta tray delivery requires aligned racks 1.25–1.70 m apart in Y")
        goal = np.array([*(origin[:2] + offset), high[2]])
        target_dock = goal[:2] - [.85, 0.]
        target_dock[0] = min(target_dock[0], low[0] - QUANTA_TABLE_TURN_CLEARANCE_M)
        return origin, source_dock, goal, target_dock

    def franka_parameters(self, action, args):
        from types import SimpleNamespace

        from .franka_fixtures import geometry
        from .franka_tabletop import plan_push, plan_transfers

        if abs(self.franka.get("yaw_deg", 0.)) > .01:
            raise ValueError(f"Franka {action} requires a workcell facing world +X")
        delta = np.array([*self.franka["spawn_xy_m"], 0.])
        local = {key: tuple(point - delta for point in self.obstacles[self.path(key)]) for key in self.entities}
        roles = {key: self.approved["franka"].get(row["asset_id"]) for key, row in self.entities.items()}
        if action in FRANKA_FIXTURE_TOOLS:
            arm = SimpleNamespace(scenes=SimpleNamespace(assets=self.approved["franka"]))
            return geometry(arm, FRANKA_FIXTURE_TOOLS[action], args, self.entities, local)
        tool = FRANKA_TABLETOP_TOOLS[action]
        moves = [plan_push(args, roles, self.entities, local)] if tool == SCENE_PUSH else plan_transfers(
            tool, args, roles, self.entities, local)
        return [(obj, source, target, goal + delta) for obj, source, target, goal in moves]

    def quanta_transfer(self, action, workpiece, target):
        from .franka_tabletop import center, extent, transferred_target

        part, destination = (self.obstacles[self.path(key)] for key in (workpiece, target))
        source_table = self.entities[workpiece]["support_id"]
        target_table = target if action == "pick_place" else self.entities[target]["support_id"]
        self.role("quanta", source_table, "station_table")
        self.role("quanta", target_table, "station_table")
        if source_table == target_table:
            raise ValueError("Quanta transfer requires two separate tables")
        goal = self.receive_target(target, extent(part)[2] / 2) if action == "pick_place" else transferred_target(part, destination)
        pickup = self.quanta_dock(center(part), source_table)
        drop = self.quanta_dock(goal, target_table)
        if abs(pickup[1] - drop[1]) < .8:
            raise ValueError("Quanta needs separate approach lanes for the two tables")
        return (pickup, source_table), drop, goal

    def r1_receiving(self, action, workpiece, target):
        from .franka_tabletop import transferred_target

        part, destination = (self.obstacles[self.path(key)] for key in (workpiece, target))
        goal = transferred_target(part, destination)
        if action == "seat_peg":
            seat = self.r1_socket_seat(target)
            goal = transferred_target(part, bounds(self.stage, seat))
        dock = goal[:2] - [.56, -.51]
        if not 1.27 <= goal[2] <= 1.47:
            raise ValueError("R1Pro target is outside its calibrated receiving height")
        return dock, goal

    def r1_socket_seat(self, target):
        from pxr import Usd, UsdGeom

        root = self.stage.GetPrimAtPath(self.path(target))
        for prim in Usd.PrimRange(root):
            if prim.IsA(UsdGeom.Mesh) and prim.GetName().lower() == "seat":
                return str(prim.GetPath())
        raise ValueError(f"R1Pro socket {target} does not have its calibrated seat")

    def franka_transfer(self, part, target):
        origin, rotation = franka_frame(self.franka)
        low, high = self.obstacles[self.path(part)]
        target_low, target_high = self.obstacles[self.path(target)]
        source = self.entities[part]["support_id"]
        source_height = self.obstacles[self.path(source)][1][2]
        size = high - low
        center = (low + high) / 2
        place = (target_low + target_high) / 2
        place[2] = target_high[2] + size[2] / 2
        local = [(point - origin) @ rotation for point in (center, place)]
        if any(not (.23 <= x <= .47 and abs(y) <= .21 and .33 <= z <= .45) for x, y, z in local):
            raise ValueError("Franka pick or destination lies outside its base-relative workspace")
        if not .065 <= np.linalg.norm((place - center)[:2]) <= .19:
            raise ValueError("Franka supports must be 0.065–0.19 m apart")
        if abs(source_height - low[2]) > .008 or abs(source_height - target_high[2]) > .015:
            raise ValueError("Franka support heights are outside the verified grasp envelope")
        if ((target_high - target_low)[:2] < size[:2] + .016).any():
            raise ValueError("Franka receiving support has insufficient margin")
        return center, place


def preflight():
    """Check the scene with standalone USD in a disposable Python process."""
    from pxr import Usd

    from .team_schedule import compile_plan

    request = json.load(sys.stdin)
    quanta, r1pro = (request["approved"][robot] for robot in ("quanta", "r1pro"))
    try:
        cell = Workcell(Usd.Stage.Open(request["source"]), request["layout"], quanta, r1pro,
                        request["approved"].get("franka"))
        plan = compile_plan(request["steps"], cell.describe)
        positions = {role: np.asarray(point) for role, point in request["spawn_xy_m"].items() if role in ROBOT_RADIUS}
        for role, point in positions.items():
            cell.check_route(role, [point, point])
        cell.check_waypoints(plan, positions)
    except ValueError as exc:
        print(json.dumps({"route_error": str(exc)}))
    else:
        print("{}")


if __name__ == "__main__":
    preflight()
