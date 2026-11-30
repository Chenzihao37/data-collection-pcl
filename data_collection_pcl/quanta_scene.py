"""Drive and lift an approved tray in a generated factory revision."""

from __future__ import annotations

import math
import os
import sys

import numpy as np

from .config import digest, write_json
from .contracts import (
    PICK,
    QUANTA_SCENE_DELIVER,
    QUANTA_SCENE_DRAWER,
    QUANTA_SCENE_PLACE,
    QUANTA_SCENE_STACK,
    QUANTA_SCENE_TOOLS,
    arguments,
)
from .generated_scene import ValidatedScenes, bounds
from .quanta_backend import IsaacQuantaBackend
from .scene_recording import NativeSceneRecorder

WALK_M = 0.37
HANDLES = {"left": [-0.4, 0.266, 0.12], "right": [-0.4, -0.266, 0.12]}


class QuantaSceneBackend(IsaacQuantaBackend):
    def __init__(self, config, output):
        super().__init__(config, output, generated=True)
        self.scene_id = None
        self.contact_task = None

    def initialize(self):
        self.scenes = ValidatedScenes(os.environ["ISAAC_SCENE_DEPLOYMENT"], approval_key="a42_quanta_assets")
        self.report["scope"] = "Generated factory aisle, CAD Quanta and measured-TCP assisted tray pickup"
        self.start_app()

    def measure(self):
        if not self.initialized:
            return {"scene_loaded": False, "world_step": 0}
        return {**super().measure(), "scene_loaded": True, "scene_id": self.scene_id,
                "contact_grasp_validated": self.report["contact_grasp_validated"]}

    def stop(self):
        if not self.initialized:
            return {"stopped": self.q is None, "measured_state": self.measure()}
        return super().stop()

    def workcell(self, source, entities, tray_id):
        from pxr import Usd, UsdGeom

        scene = Usd.Stage.Open(str(source))
        if not scene or UsdGeom.GetStageUpAxis(scene) != UsdGeom.Tokens.z or (
            abs(UsdGeom.GetStageMetersPerUnit(scene) - 1.0) > 1e-9
        ):
            raise ValueError("Expected a validated scene in metres with Z up")
        items = {item["id"]: item for item in entities}
        tray = items.get(tray_id)
        if tray is None or self.scenes.assets.get(tray["asset_id"]) != "tray":
            raise ValueError("Expected the approved Quanta tray")
        rack_id = tray["support_id"]
        rack = items.get(rack_id)
        if rack is None or self.scenes.assets.get(rack["asset_id"]) != "rack":
            raise ValueError("Expected the approved Quanta rack")
        if abs(tray["yaw_deg"]) > 0.1 or abs(rack["yaw_deg"]) > 0.1:
            raise ValueError("This Quanta workcell uses a straight +X approach")
        path = f"/World/Objects/{tray_id}"
        prim = scene.GetPrimAtPath(path)
        if not prim:
            raise ValueError("The approved tray was not composed")
        transform = UsdGeom.XformCache().GetLocalToWorldTransform(prim)
        origin = np.array(transform.ExtractTranslation())
        floor_low, floor_high = bounds(scene, "/World/Architecture/Floor")
        rack_low, rack_high = bounds(scene, f"/World/Objects/{rack_id}")
        if abs(origin[2] - 0.75) > 0.012 or abs(rack_high[2] - origin[2]) > 0.008 or abs(floor_high[2]) > 0.005:
            raise ValueError("Rack and floor heights are outside the verified Quanta workcell")
        x, y, _ = origin
        spawn = np.array([x - 1.25 - WALK_M, y, 0.015])
        corridor_low = spawn[:2] - [0.4, 0.5]
        corridor_high = np.array([x - 0.54, y + 0.5])
        if (corridor_low < floor_low[:2]).any() or (corridor_high > floor_high[:2]).any():
            raise ValueError("The Quanta aisle leaves the generated floor")
        architecture = scene.GetPrimAtPath("/World/Architecture")
        for prim in architecture.GetChildren():
            if prim.GetName().endswith("Wall"):
                low, high = bounds(scene, str(prim.GetPath()))
                if (low[:2] < corridor_high).all() and (high[:2] > corridor_low).all():
                    raise ValueError(f"Generated wall {prim.GetName()} obstructs the Quanta aisle")
        if rack_low[0] < corridor_high[0]:
            raise ValueError("The rack intrudes into the Quanta approach aisle")
        scenery = {}
        for key in items.keys() - {tray_id, rack_id}:
            low, high = bounds(scene, f"/World/Objects/{key}")
            if (low[:2] < corridor_high).all() and (high[:2] > corridor_low).all():
                raise ValueError(f"Generated object {key} obstructs the Quanta aisle")
            if items[key]["asset_id"].startswith("synthesis28_objects:"):
                scenery[key] = (low, high)
        return path, origin, spawn, scenery

    def bind_scenery_collisions(self, stage, scenery):
        """Use the checked world bounds of external background assets for collision."""
        from pxr import Gf, Usd, UsdGeom, UsdPhysics

        for name, (low, high) in scenery.items():
            visual = stage.GetPrimAtPath(f"/World/Objects/{name}")
            # Instance proxies cannot receive local opinions. De-instance only
            # in this run's layer so inherited physical prims can be disabled.
            while instances := [prim for prim in Usd.PrimRange(visual) if prim.IsInstance()]:
                for prim in instances:
                    prim.SetInstanceable(False)
            for prim in Usd.PrimRange(visual):
                if prim.HasAPI(UsdPhysics.CollisionAPI):
                    UsdPhysics.CollisionAPI(prim).CreateCollisionEnabledAttr(False).Set(False)
                if prim.HasAPI(UsdPhysics.RigidBodyAPI):
                    UsdPhysics.RigidBodyAPI(prim).CreateRigidBodyEnabledAttr(False).Set(False)
            proxy = UsdGeom.Cube.Define(stage, f"/World/A42Integration/SceneryCollisions/{name}")
            proxy.CreateSizeAttr(1.0)
            proxy.AddTranslateOp().Set(Gf.Vec3d(*map(float, (low + high) / 2)))
            proxy.AddScaleOp().Set(Gf.Vec3d(*map(float, high - low)))
            proxy.MakeInvisible()
            UsdPhysics.CollisionAPI.Apply(proxy.GetPrim())

    def _make_fixture(self, stage):
        if self.contact_task is not None:
            self.contact_task.bind(stage)
            return None
        import task_scene
        from pxr import Usd, UsdGeom, UsdPhysics

        prim = stage.GetPrimAtPath(self.tray_path)
        for child in Usd.PrimRange(prim):
            if child.IsA(UsdGeom.Mesh):
                UsdPhysics.MeshCollisionAPI.Apply(child).CreateApproximationAttr("convexHull")
        return self.bind_tray(stage, self.tray_path, task_scene.pose(self.tray_origin),
                              {side: np.array(point) for side, point in HANDLES.items()})

    def delivery_goal(self, source, entities, args):
        from pxr import Usd

        stage = Usd.Stage.Open(str(source))
        items = {row["id"]: row for row in entities}
        source_id = items[args["object_id"]]["support_id"]
        target_id = args["target_id"]
        target = items.get(target_id)
        if target_id == source_id or target is None or self.scenes.assets.get(target["asset_id"]) != "rack":
            raise ValueError("Select a distinct approved receiving rack")
        if abs(target["yaw_deg"]) > .1:
            raise ValueError("Both racks must face the same verified approach direction")
        origin = self.tray_origin
        source_box = bounds(stage, f"/World/Objects/{source_id}")
        target_box = bounds(stage, f"/World/Objects/{target_id}")
        offset = np.mean(target_box, axis=0) - np.mean(source_box, axis=0)
        goal = origin + [offset[0], offset[1], target_box[1][2] - origin[2]]
        if abs(offset[0]) > .15 or not 1.25 <= abs(offset[1]) <= 1.7 or abs(goal[2] - .75) > .01:
            raise ValueError("Use aligned receiving racks on opposite sides of the transverse lane")
        cross_x = min(origin[0], goal[0]) - 1.68
        targets = np.array([[cross_x, origin[1]], [cross_x, goal[1]]])
        low = np.min(targets, axis=0) - [.67, .65]
        high = np.max(targets, axis=0) + [.92, .65]
        floor = bounds(stage, "/World/Architecture/Floor")
        if (low < floor[0][:2]).any() or (high > floor[1][:2]).any():
            raise ValueError("The loaded turns and transverse lane must fit on the floor")
        destination_low = np.array([cross_x - .35, goal[1] - .50])
        destination_high = np.array([goal[0] - .54, goal[1] + .50])
        paths = [f"/World/Objects/{entity}" for entity in items.keys() - {
            target_id, source_id, args["object_id"]}]
        paths.extend(str(prim.GetPath()) for prim in stage.GetPrimAtPath("/World/Architecture").GetChildren()
                     if prim.GetName().endswith("Wall"))
        for path in paths:
            a, b = bounds(stage, path)
            if ((a[:2] < high).all() and (b[:2] > low).all() or
                    (a[:2] < destination_high).all() and (b[:2] > destination_low).all()):
                raise ValueError(f"Obstruction in the loaded route: {path}")
        return goal, cross_x

    def carry_to_rack(self, goal, cross_x):
        import task_scene

        position = np.asarray(self.measure()["position_xyz_m"])
        first = self.q.move_straight(cross_x - position[0], tolerance=.012, max_steps=7000)
        yaw = math.copysign(math.pi / 2, goal[1] - self.tray_origin[1])
        turn = self.q.turn_to_yaw(yaw, yaw_tolerance=.014, max_steps=7000)
        sy = math.copysign(1., yaw)
        current = self.measure()["position_xyz_m"]
        traverse = sy * (goal[1] - current[1])
        side_first = self.q.move_straight(traverse / 2, tolerance=.012, max_steps=6200)
        balance = sy * (goal[1] - self.measure()["position_xyz_m"][1])
        side_last = self.q.move_straight(balance, tolerance=.012, max_steps=6200)
        align = self.q.turn_to_yaw(0., yaw_tolerance=.014, max_steps=7000)
        current = self.measure()["position_xyz_m"]
        if abs(current[1] - goal[1]) > .055:
            raise RuntimeError("Quanta missed the receiving rack lane")
        approach = self.q.move_straight(goal[0] - .85 - current[0], tolerance=.012, max_steps=7000)
        release = self.q.place_tray(task_scene.pose(goal), approach_m=.08)
        self.tray.owner = "receiving_rack"
        if self.q.carry is not None:
            raise RuntimeError("Quanta still holds the tray after delivery")
        return {
            "loaded_navigation": [first, turn, side_first, side_last, align, approach],
            "release": release, "target_xyz_m": goal.tolist(),
            "loaded_transverse_travel_m": abs(side_first["measured_projected_distance_m"]
                                                  + side_last["measured_projected_distance_m"]),
        }

    def _step(self, count=1, *, steps=None, render=False):
        if self.contact_task is None or not self.contact_task.started:
            return super()._step(count, steps=steps, render=render)
        for _ in range(count if steps is None else steps):
            self.contact_task.before_tick()
            super()._step(1, render=render)
            self.contact_task.after_tick()

    def _contact_in_scene(self, source, sha, layout, args, checkpoint, *, tool):
        import omni.usd

        from .quanta_drawer import QuantaDrawer
        from .quanta_stack import QuantaStack
        from .quanta_workcell import resolve_contact_scene

        drawer = tool == QUANTA_SCENE_DRAWER
        station = resolve_contact_scene(source, layout["entities"], self.scenes.assets, args,
                                        drawer=drawer, place=tool == QUANTA_SCENE_PLACE, layout=layout)
        operation = QuantaDrawer if drawer else QuantaStack
        self.contact_task = operation(self, station)
        if station["route"]:
            self.action_step_limit = 95000
            self.checkpoint_interval = 5
        self.scene_id = args["scene_id"]
        self.report["source_files"][str(source)] = sha
        self.report["scope"] = "CAD Quanta contact manipulation between two generated tables"
        self.report["fixture"] = {"robot_spawn_xyz_m": station["spawn"], "robot_spawn_yaw_rad": 0.}
        checkpoint(self.measure())
        context = omni.usd.get_context()
        if not context.open_stage(str(source)):
            raise RuntimeError("Cannot attach the validated Quanta workcell scene")
        stage = context.get_stage()
        stage.SetEditTarget(stage.GetSessionLayer())
        self.bind_scenery_collisions(stage, station["scenery"])
        sys.path.insert(0, str(self.config.project))
        try:
            self.start_workcell(stage)
            result = self.contact_task.execute(checkpoint)
            if digest(source) != sha:
                raise RuntimeError("Validated Quanta scene changed during execution")
            self.report["contact_grasp_validated"] = True
            trace = self.output / "native_scene" / (result["recording_name"] + ".jsonl")
            return {**result, "scene_id": self.scene_id, "scene_sha256": sha,
                    "recording_sha256": digest(trace),
                    "object_id": args["object_id"], "target_id": args["target_id"]}
        except BaseException:
            self.recovery_required = True
            if self.initialized:
                write_json(self.output / "contact_diagnostics.json", self.contact_task.diagnostics())
            raise

    def perform(self, tool_id, params, checkpoint):
        self._owner()
        if tool_id not in QUANTA_SCENE_TOOLS or self.scene_id is not None:
            raise ValueError("Start a fresh Quanta scene runtime for each execution")
        args = arguments(tool_id, params)
        source, sha, layout = self.scenes.read(args["scene_id"], include_layout=True)
        if tool_id in {QUANTA_SCENE_STACK, QUANTA_SCENE_DRAWER, QUANTA_SCENE_PLACE}:
            return self._contact_in_scene(source, sha, layout, args, checkpoint, tool=tool_id)
        entities = layout["entities"]
        self.tray_path, self.tray_origin, spawn, scenery = self.workcell(source, entities, args["object_id"])
        delivery = self.delivery_goal(source, entities, args) if tool_id == QUANTA_SCENE_DELIVER else None
        self.scene_id = args["scene_id"]
        self.report["source_files"][str(source)] = sha
        self.report["fixture"] = {
            "initial_pose_xyz_m": self.tray_origin.tolist(), "robot_spawn_xyz_m": spawn.tolist(),
            "robot_spawn_yaw_rad": 0.0, "local_handles_m": HANDLES,
        }
        checkpoint(self.measure())
        import omni.usd

        context = omni.usd.get_context()
        if not context.open_stage(str(source)):
            raise RuntimeError("Cannot attach the generated factory scene")
        stage = context.get_stage()
        stage.SetEditTarget(stage.GetSessionLayer())
        self.bind_scenery_collisions(stage, scenery)
        self.report["external_scenery_collision_proxies"] = {
            name: {"low_m": low.tolist(), "high_m": high.tolist()}
            for name, (low, high) in scenery.items()
        }
        sys.path.insert(0, str(self.config.project))
        self.start_workcell(stage)
        recorder = NativeSceneRecorder(self, "quanta", self.output, extra_paths=(self.tray_path,))
        recording = "scene-walk-pick" if delivery is None else "scene-tray-delivery"
        recorder.begin({"invocation_id": recording})

        def observe(state):
            checkpoint(state)
            recorder.sample(state)

        self.checkpoint = observe
        self.action_start = self.steps
        start = self.measure()
        try:
            observe(start)
            navigation = self.q.move_straight(WALK_M, tolerance=0.008, max_steps=4500)
            self.checkpoint = None
            result = super().perform(PICK, {"lift_m": 0.08}, observe)
            pickup_position = self.measure()["position_xyz_m"]
            delivery_result = {}
            if delivery is not None:
                self.checkpoint = observe
                delivery_result = self.carry_to_rack(*delivery)
            stopped = self.stop()
            final = self.measure()
            travel = float(pickup_position[0] - start["position_xyz_m"][0])
            if travel < 0.65 or not stopped["stopped"] or digest(source) != sha:
                raise RuntimeError("Quanta travel, measured stop or scene identity gate failed")
            return {
                **result, **delivery_result, "scene_id": self.scene_id, "scene_sha256": sha,
                "object_id": args["object_id"], "walk_m": travel, "navigation": navigation,
                "tray_owner": final["tray_owner"], "recording_id": self.output.parent.parent.name,
                "recording_name": recording,
                "external_scenery_collision_proxies": list(scenery),
            }
        except BaseException:
            self.recovery_required = True
            raise
        finally:
            self.checkpoint = None
            recorder.finish(self.measure())

