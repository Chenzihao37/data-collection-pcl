"""Run Franka's measured grasp controller on the shared Isaac physics clock."""

import importlib
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from .config import digest, write_json
from .contact_pick_trial import ContactEvidence, execute_arm_fixture
from .franka_fixtures import FixtureMotion, open_or_close, press, run_loading
from .franka_scene import CLOSED, FINGERS, OPENED, FrankaSceneBackend
from .franka_tabletop import (
    center,
    execute_push,
    execute_transfer,
    inside_surface,
    measured_bounds,
    settle,
    transferred_target,
    upright,
)
from .team_geometry import FRANKA_CLEARANCE, FRANKA_FIXTURE_TOOLS, franka_frame


class SharedFranka(FrankaSceneBackend):
    def __init__(self, team):
        super().__init__(team.config, team.output, "franka")
        self.team = team
        self.path = "/World/PCLTeam/Franka"
        self.dt = 1. / 240

    def mount(self, stage, placement, numpy_articulation):
        from isaacsim.core.prims import SingleArticulation
        from isaacsim.core.utils.extensions import enable_extension
        from isaacsim.core.utils.prims import add_reference_to_stage
        from isaacsim.core.utils.types import ArticulationAction
        from pxr import Gf, UsdGeom, UsdPhysics

        self.Action = ArticulationAction
        self.world = SimpleNamespace(stage=stage, step=lambda **_: self.team.schedule.advance(1))
        enable_extension("isaacsim.robot_motion.motion_generation")
        self.mg = importlib.import_module("isaacsim.robot_motion.motion_generation")
        origin, _ = franka_frame(placement)
        half_yaw = math.radians(placement.get("yaw_deg", 0.)) / 2.
        add_reference_to_stage(str(self.config.source_root / "asserts/robots/franka/franka.usd"), self.path)
        pedestal = UsdGeom.Cube.Define(stage, "/World/PCLTeam/FrankaPedestal")
        pedestal.CreateSizeAttr(1.)
        pedestal.AddTranslateOp().Set(Gf.Vec3d(*origin[:2], .20))
        pedestal.AddScaleOp().Set(Gf.Vec3d(.22, .24, .40))
        pedestal.CreateDisplayColorAttr([Gf.Vec3f(.29, .31, .34)])
        UsdPhysics.CollisionAPI.Apply(pedestal.GetPrim())

        module = importlib.import_module(SingleArticulation.__module__)
        original = module.Articulation
        try:
            module.Articulation = numpy_articulation
            self.robot = SingleArticulation(self.path, name="team_franka", position=origin,
                                            orientation=np.array([math.cos(half_yaw), 0., 0., math.sin(half_yaw)]))
        finally:
            module.Articulation = original

    def initialize_shared(self):
        from isaacsim.core.prims import SingleArticulation
        from provenance import extract_definition

        self.robot.initialize()
        home = np.array([0., -.785, 0., -2.356, 0., 1.571, .785, .04, .04])
        self.robot.set_joints_default_state(positions=home)
        self.robot.post_reset()
        source = self.config.isaacsim / (
            "exts/isaacsim.robot.manipulators.examples/isaacsim/robot/manipulators/examples/"
            "franka/controllers/rmpflow_controller.py")
        controller = extract_definition(source, "RMPFlowController", {"mg": self.mg,
                                        "SingleArticulation": SingleArticulation}, expected_file_sha256=digest(source))
        self.controller = controller("team_franka_rmpflow", self.robot, physics_dt=self.dt)
        self.arm_names = [f"panda_joint{i}" for i in range(1, 8)]
        self.arm_indices = np.array([self.robot.get_dof_index(name) for name in self.arm_names])
        self.finger_indices = np.array([self.robot.get_dof_index(name) for name in
                                        ("panda_finger_joint1", "panda_finger_joint2")])
        self.body_index = self.robot._articulation_view.body_names.index("panda_link8")
        profile = self.mg.interface_config_loader.load_supported_motion_policy_config("Franka", "RMPflow")
        self.tcp_offset = self.fixed_chain(Path(profile["urdf_path"]), "panda_link8", "right_gripper")
        self.home, self.target, self.command = home, home.copy(), home.copy()
        self.initialized = True

    def measure(self):
        self.world.current_time_step_index = self.team.tick_count
        return super().measure()

    def perform_shared(self, motion, action, args, destination):
        if not hasattr(self, "scene_home_tcp"):
            self.scene_home_tcp = self.tcp().copy()
        if action == "pick_place":
            return self.pick_place(motion, **args, report_file=destination)
        plan = motion.cell.franka_parameters(action, args)
        boxes = {key.removeprefix("/World/Objects/"): box for key, box in motion.cell.obstacles.items()
                 if key != FRANKA_CLEARANCE}
        report = {"passed": False, "phases": [], "actuations": [], "transfers": [],
                  "runtime_object_pose_writes": 0, "object_attachment_created": False}
        try:
            if action in FRANKA_FIXTURE_TOOLS:
                self.fixture(motion, action, plan, boxes, report, destination)
            else:
                self.tabletop(motion, action, plan, boxes, report, destination)
            return report
        finally:
            self.checkpoint = None
            report.pop("current_tick", None)
            write_json(destination, report)

    def fixture(self, shared, action, plan, boxes, report, destination):
        kind, fixture, part, ignored = plan
        root = shared.cell.path(fixture)
        measured = None
        if kind != "socket":
            body, anchor = shared.fixtures[fixture]
            measured = FixtureMotion(body, root, kind, self.world.stage, report, anchor)
            measured.subscribe(gpu_stage=self.team.contact_stage)

        def observe(state):
            report["current_tick"] = state["world_step"]

        self.checkpoint = observe
        observe(self.measure())
        try:
            if action == "press_button":
                passed = press(self, measured, boxes, ignored, report)
            elif action in {"open_drawer", "open_door"}:
                passed = open_or_close(self, measured, boxes, ignored, report)
            else:
                passed = run_loading(self, FRANKA_FIXTURE_TOOLS[action], root, part, shared.parts[part], measured,
                                     boxes, ignored, report, destination, observe, object_path=shared.cell.path,
                                     release_above_socket=True)
                if passed:
                    shared.update_placed_obstacle(part)
            self.target = self.robot.get_joint_positions().copy()
            self.command = self.target.copy()
            for _ in range(round(.25 / self.dt)):
                self.tick()
            report["passed"] = bool(passed)
        finally:
            if measured is not None:
                measured.subscription = None

    def tabletop(self, shared, action, moves, boxes, report, destination):
        ids = {move[0] for move in moves}
        base = moves[0][2] if action == "stack" else None
        bodies = {key: shared.parts[key] for key in ids | ({base} if base is not None else set())}
        initials = {key: body.get_world_pose()[0] for key, body in bodies.items()}
        if any(np.linalg.norm(position - center(boxes[key])) > .008 for key, position in initials.items()):
            raise RuntimeError("A Franka workpiece did not settle on its starting support")
        protected_drift = 0.

        def observe(_):
            nonlocal protected_drift
            if base is not None:
                protected_drift = max(protected_drift,
                                      float(np.linalg.norm(bodies[base].get_world_pose()[0] - initials[base])))

        if action == "push":
            passed = execute_push(self, moves[0], boxes, bodies, initials, report, observe, object_path=shared.cell.path)
        else:
            passed = all(execute_transfer(self, move, boxes, bodies, initials, report, destination, observe,
                                          clearance=.020 if base is not None else 0., lift=.095 if base else .065,
                                          object_path=shared.cell.path) for move in moves)
        drift = settle(self, bodies, observe)
        final = measured_bounds(boxes, bodies, initials)
        report["final_parts"] = {}
        for obj, _, target, goal in moves:
            position, rotation = bodies[obj].get_world_pose()
            if base is not None:
                goal = transferred_target(boxes[obj], final[target])
            error = float(np.linalg.norm(position - goal))
            supported = inside_surface(position, boxes[obj], final[target])
            stable = drift[obj] <= .003 and np.linalg.norm(bodies[obj].get_linear_velocity()) < .025 and upright(rotation)
            report["final_parts"][obj] = {"placement_error_m": error, "settling_drift_m": drift[obj],
                                          "inside_destination": supported}
            passed = passed and stable and supported and error < .022
            shared.update_placed_obstacle(obj)
        if base is not None:
            report["lower_block_drift_m"] = protected_drift
            passed = passed and protected_drift <= .008 and upright(bodies[base].get_world_pose()[1])
        report["passed"] = bool(passed)

    def pick_place(self, motion, object_id, target_id, report_file):
        center, place = motion.cell.franka_transfer(object_id, target_id)
        part = motion.parts[object_id]
        measured = part.get_world_pose()[0]
        if np.linalg.norm(measured - center) > .008:
            raise RuntimeError("Franka part did not settle on its starting support")
        start_tcp = self.tcp()
        home = self.scene_home_tcp.copy()
        home[:3, 3] = measured + [0., 0., .006]
        source = motion.cell.entities[object_id]["support_id"]
        participating = {motion.cell.path(item) for item in (source, object_id, target_id)}
        self.check_route(home, measured, place, motion.cell.obstacles,
                         participating | {FRANKA_CLEARANCE}, start=start_tcp[:3, 3])
        contact = ContactEvidence(part, measured, place - measured, FINGERS, motion.cell.path(object_id),
                                  support_path=motion.cell.path(target_id))
        contact.subscribe(gpu_stage=self.team.contact_stage)
        report = {"phases": [], "object_id": object_id, "target_id": target_id}
        try:
            execute_arm_fixture(self, "franka", (contact, home, OPENED, CLOSED), report, report_file, None)
        finally:
            contact.subscription = None
        report["table_support_samples"] = contact.released_support_frames
        report["passed"] = report["passed"] and contact.released_support_frames >= 25
        if report["passed"]:
            motion.update_placed_obstacle(object_id)
        return report
