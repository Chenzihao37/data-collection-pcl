"""Contact-driven dual-arm pick/place for the isolated R1Pro workcell."""

from __future__ import annotations

import numpy as np

from .config import write_json
from .contact_pick_trial import ContactEvidence, phase_row
from .r1pro_backend import R1ProBackend

SIDE_SIGN = {"left": 1, "right": -1}
BLOCK_SIZE = (0.046, 0.042, 0.044)
PICK_X = 0.56
PICK_Y = 0.51
PICK_Z = 1.37
TRANSFER_Y = 0.13


class R1Block:
    def __init__(self, obj):
        self.obj = obj

    def get_world_pose(self):
        return tuple(value.detach().cpu().numpy() for value in self.obj.get_position_orientation())

    def get_linear_velocity(self):
        return self.obj.get_linear_velocity().detach().cpu().numpy()


class R1ContactPick(R1ProBackend):
    """Use the supplied IK/gripper controllers on two physical test fixtures."""

    def configure_environment(self, config):
        robot = config["robots"][0]
        robot["grasping_mode"] = "physical"
        objects = []
        platform_top = PICK_Z - BLOCK_SIZE[2] / 2
        for arm, sign in SIDE_SIGN.items():
            pick_y = sign * PICK_Y
            place_y = pick_y - sign * TRANSFER_Y
            for key, y, size, rgba in (
                ("pickup", pick_y, (0.048, 0.032, platform_top), (0.28, 0.35, 0.44, 1.0)),
                ("receiving", place_y, (0.10, 0.10, platform_top), (0.14, 0.67, 0.33, 1.0)),
            ):
                objects.append(dict(type="PrimitiveObject", name=f"a42_{arm}_{key}",
                    primitive_type="Cube", scale=list(size), position=[PICK_X, y, platform_top / 2],
                    fixed_base=True, rgba=list(rgba)))
            objects.append(dict(type="PrimitiveObject", name=f"a42_{arm}_block", primitive_type="Cube",
                scale=list(BLOCK_SIZE), position=[PICK_X, pick_y, PICK_Z + 0.003], fixed_base=False,
                rgba=[0.94, 0.43, 0.12, 1.0]))
        config["objects"] = objects

    def initialize(self):
        super().initialize()
        from isaacsim.core.api.materials import PhysicsMaterial
        from pxr import PhysxSchema

        self.active_fixture = None
        self.active_phase = None
        self.fixtures = {}
        self.used_arms = set()
        # The native scope records both blocks, including the inactive fixture.
        self.recording_paths = []
        for arm, sign in SIDE_SIGN.items():
            obj = self.env.scene.object_registry("name", f"a42_{arm}_block")
            position = np.asarray(obj.get_position_orientation()[0].detach().cpu(), dtype=float)
            if np.linalg.norm(position - [PICK_X, sign * PICK_Y, PICK_Z]) > 0.012:
                raise RuntimeError(f"{arm} test block did not settle on the fixture: {position.tolist()}")
            obj.root_link.mass = 0.025
            actor = obj.root_link.prim_path
            self.recording_paths.append(str(actor))
            with self.og.sim.editing_usd():
                material = PhysicsMaterial(prim_path=f"{obj.prim_path}/Looks/contact",
                    static_friction=1.25, dynamic_friction=1.0, restitution=0.0)
                PhysxSchema.PhysxContactReportAPI.Apply(obj.root_link.prim).CreateThresholdAttr(0.0)
            for mesh in obj.root_link.collision_meshes.values():
                mesh.apply_physics_material(material)
            evidence = ContactEvidence(R1Block(obj), position, [0.0, -sign * TRANSFER_Y, 0.0],
                [(f"{arm}_gripper_finger_link1",), (f"{arm}_gripper_finger_link2",)], actor)
            evidence.subscribe()
            self.fixtures[arm] = evidence

    def step(self, *args, **kwargs):
        fixture = getattr(self, "active_fixture", None)
        if fixture is not None:
            fixture.start_tick()
        result = super().step(*args, **kwargs)
        if fixture is not None:
            fixture.observe(self.active_phase)
        return result

    def perform(self, tool, params, checkpoint):
        arm = params["arm"]
        if tool != "a42.r1pro.pick_place" or arm in self.used_arms:
            raise ValueError("Each R1Pro fixture supports one cycle per startup")
        fixture = self.fixtures[arm]
        self.used_arms.add(arm)
        self.active_fixture = fixture
        self.checkpoint = checkpoint
        report = dict(profile="r1pro", arm=arm, passed=False, phases=[], grasping_mode="physical")
        destination = self.output / f"contact_trial_{arm}.json"
        grip = fixture.center + [0.016, 0.0, 0.0]
        place = grip + fixture.transfer
        lifted = np.array([0.0, 0.0, 0.085])
        phases = (
            ("approach", grip + [-0.054, 0, 0.05], 1.0),
            ("descend", grip, 1.0),
            ("close", None, -1.0),
            ("lift", grip + lifted, -1.0),
            ("transfer", place + lifted, -1.0),
            ("lower", place + [0.0, 0.0, 0.010], -1.0),
            ("release", None, 1.0),
            ("retreat", place + [-0.052, 0, 0.065], 1.0),
        )
        try:
            for label, target, gripper in phases:
                self.active_phase = label
                before = fixture.total_contact_frames
                if target is None:
                    self.arms.set_gripper(arm, close=gripper < 0, steps=35)
                else:
                    self.arms.move_to(arm, target, tolerance=0.006, gripper=gripper)
                self.arms.settle(14, arm=arm, gripper=gripper)
                state = self.measure()
                phase_row(report, destination, label, fixture, before, dict(
                    tcp_world=state["eef_world_positions"][arm],
                    finger_positions=state["gripper_joint_positions"][arm], tick=state["world_step"]))
            report.update(fixture.verdict())
            report["contact_grasp_validated"] = report["passed"]
            return report
        finally:
            self.checkpoint = None
            self.active_fixture = None
            self.active_phase = None
            write_json(destination, report)
