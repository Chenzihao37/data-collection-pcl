"""Execute a measured Franka transfer in a validated, generated workcell."""

from __future__ import annotations

import os
import uuid

import numpy as np

from .arm_backend import ArmBackend
from .config import digest, write_json
from .contact_pick_trial import ContactEvidence, execute_arm_fixture, pick_phases
from .contracts import FIXTURE_SCENE_TOOLS, FRANKA_SCENE_TOOLS, SCENE_PICK, arguments
from .generated_scene import ValidatedScenes, bounds
from .scene_recording import NativeSceneRecorder

MOUNT = "/World/A42GeneratedScene"
FINGERS = (("panda_leftfinger",), ("panda_rightfinger",))
OPENED, CLOSED = 0.04, 0.012


def inside_workcell(position):
    x, y, z = position
    return 0.23 <= x <= 0.47 and abs(y) <= 0.21 and 0.73 <= z <= 0.85


class MeasuredBox:
    """Convert the USD asset pivot to its physical box centre."""

    def __init__(self, rigid, pivot_offset):
        self.rigid = rigid
        self.pivot_offset = pivot_offset

    def get_world_pose(self):
        from scipy.spatial.transform import Rotation

        pivot, quat = self.rigid.get_world_pose()
        offset = Rotation.from_quat(quat[[1, 2, 3, 0]]).apply(self.pivot_offset)
        return pivot + offset, quat

    def get_linear_velocity(self):
        return self.rigid.get_linear_velocity()


class FrankaSceneBackend(ArmBackend):
    def initialize(self):
        self.scenes = ValidatedScenes(os.environ["ISAAC_SCENE_DEPLOYMENT"])
        super().initialize()
        self.scene_home_tcp = self.tcp().copy()
        self.report["scope"] = "Franka physical transfer of approved box assets in generated scenes"
        write_json(self.output / "backend.json", self.report)

    def perform(self, tool, params, checkpoint):
        if tool not in FRANKA_SCENE_TOOLS:
            raise ValueError("Unsupported Franka scene action")
        self.owner_only()
        params = arguments(tool, params)
        source, sha, entities = self.scenes.read(params["scene_id"])
        if tool in FIXTURE_SCENE_TOOLS:
            from .franka_fixtures import execute_fixture

            return execute_fixture(self, tool, params, source, sha, entities, checkpoint)
        if tool != SCENE_PICK:
            from .franka_tabletop import execute_task

            return execute_task(self, tool, params, source, sha, entities, checkpoint)
        setup, geometry = self.prepare(source, entities, params, checkpoint)
        report = dict(profile="franka", passed=False, phases=[], **params,
                      scene_sha256=sha, geometry=geometry)
        execution_id = uuid.uuid4().hex
        destination = self.output / f"scene_pick_{execution_id}.json"
        recorder = None
        observe = checkpoint
        if self.config.record_native_video:
            recording = self.output / "scene_recordings" / execution_id
            recording.mkdir(parents=True)
            recorder = NativeSceneRecorder(self, "franka", recording, extra_paths=(geometry["box_prim"],))
            recorder.begin({"invocation_id": "pick-place"})

            def observe(state):
                checkpoint(state)
                recorder.sample(state)

        try:
            execute_arm_fixture(self, self.profile, setup, report, destination, observe)
            report["source_revision_unchanged"] = digest(source) == sha
            report["passed"] = report["passed"] and report["source_revision_unchanged"]
            report["contact_grasp_validated"] = report["passed"]
            if recorder is not None:
                recorder.finish(self.measure())
                report["recording_id"] = execution_id
                report["recording_sha256"] = digest(recording / "native_scene/pick-place.jsonl")
            return report
        finally:
            try:
                if recorder is not None and recorder.stream is not None:
                    recorder.finish(self.measure())
            finally:
                write_json(destination, report)

    def prepare(self, source, entities, params, checkpoint):
        by_id = {row["id"]: row for row in entities}
        pick_id, target_id = params["object_id"], params["target_id"]
        pick = by_id.get(pick_id)
        target = by_id.get(target_id)
        if not pick or not target or pick["support_id"] not in by_id:
            raise ValueError("Missing object, pickup surface or target in the scene revision")
        source_id = pick["support_id"]
        if source_id == target_id:
            raise ValueError("Pick and place must use distinct supports")
        approved = self.scenes.assets
        roles = [approved.get(by_id[key]["asset_id"]) for key in (pick_id, source_id, target_id)]
        if roles != ["box", "support", "support"]:
            raise ValueError("The workcell requires an approved box and two approved supports")
        if any(abs((float(by_id[key]["yaw_deg"]) + 45) % 90 - 45) > 0.1
               for key in (pick_id, source_id, target_id)):
            raise ValueError("The workcell requires axis-aligned pickup and support geometry")

        scene, boxes = self.read_workcell(source, by_id)
        low, high = boxes[pick_id]
        center = (low + high) / 2
        size = high - low
        if (size < [0.025, 0.030, 0.039]).any() or (size > [0.036, 0.040, 0.055]).any():
            raise ValueError("The box dimensions are outside the verified grasp envelope")
        target_low, target_high = boxes[target_id]
        source_top = boxes[source_id][1][2]
        if abs(source_top - low[2]) > 0.008 or abs(source_top - target_high[2]) > 0.015:
            raise ValueError("The box and support heights are outside the top-down transfer envelope")
        place = (target_low + target_high) / 2
        place[2] = target_high[2] + size[2] / 2
        if ((target_high - target_low)[:2] < size[:2] + 0.016).any():
            raise ValueError("Target surface has insufficient support margin")
        if (not inside_workcell(center) or not inside_workcell(place)
                or not 0.065 <= np.linalg.norm((place - center)[:2]) <= 0.19):
            raise ValueError("Pick or placement is outside the verified Franka workcell")

        home = self.scene_home_tcp.copy()
        home[:3, 3] = center + [0.0, 0.0, 0.006]
        self.check_route(home, center, place, boxes, {pick_id, source_id, target_id})
        measured = self.mount_scene(source, scene, {pick_id: center}, checkpoint)[pick_id]
        block_path = f"{MOUNT}/Objects/{pick_id}"
        fixture = ContactEvidence(measured, center, place - center, FINGERS, block_path)
        fixture.subscribe()
        for _ in range(round(0.6 / self.dt)):
            self.tick()
            checkpoint(self.measure())
        sampled = fixture.position()
        if np.linalg.norm(sampled - center) > 0.008:
            raise RuntimeError(f"Box did not settle on its scene support: {sampled.tolist()}")
        fixture.center = sampled
        fixture.transfer = place - sampled
        home[:3, 3] += sampled - center
        return (fixture, home, OPENED, CLOSED), {
            "initial_box_xyz": sampled.tolist(), "target_box_xyz": place.tolist(),
            "box_prim": block_path, "pick_support": source_id, "place_support": target_id,
            "scene_file": source.name,
        }

    @staticmethod
    def read_workcell(source, entities):
        from pxr import Usd, UsdGeom

        scene = Usd.Stage.Open(str(source))
        if not scene or UsdGeom.GetStageUpAxis(scene) != UsdGeom.Tokens.z or (
            abs(UsdGeom.GetStageMetersPerUnit(scene) - 1.0) > 1e-9
        ):
            raise ValueError("Expected a validated scene in metres with Z up")
        boxes = {key: bounds(scene, f"/World/Objects/{key}") for key in entities}
        return scene, boxes

    def mount_scene(self, source, scene, centers, checkpoint, *, visual_only=(), masses=None, configure=None):
        """Compose the validated revision, then activate the requested rigid bodies."""
        from isaacsim.core.api.materials import PhysicsMaterial
        from isaacsim.core.prims import SingleRigidPrim
        from pxr import PhysxSchema, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade

        geometry = {}
        cache = UsdGeom.XformCache()
        for object_id, center in centers.items():
            original = scene.GetPrimAtPath(f"/World/Objects/{object_id}")
            meshes = [prim for prim in Usd.PrimRange(original) if prim.IsA(UsdGeom.Mesh)]
            if len(meshes) != 1 or any(
                prim.HasAPI(UsdPhysics.RigidBodyAPI) for prim in Usd.PrimRange(original)
            ):
                raise ValueError("Each approved moving body must compose as one rigid box mesh")
            transform = cache.GetLocalToWorldTransform(original)
            pivot_offset = np.array(transform.RemoveScaleShear().GetInverse().Transform(tuple(center)))
            geometry[object_id] = (MOUNT + str(meshes[0].GetPath()).removeprefix("/World"), pivot_offset)

        checkpoint(self.measure())
        self.world.stop()
        stage = self.world.stage
        with Sdf.ChangeBlock():
            stage.RemovePrim(MOUNT)
        UsdGeom.Xform.Define(stage, MOUNT)
        for child in ("Objects", "Architecture"):
            mounted = stage.DefinePrim(f"{MOUNT}/{child}")
            mounted.GetReferences().AddReference(str(source), f"/World/{child}")
        for object_id in visual_only:
            marker = stage.GetPrimAtPath(f"{MOUNT}/Objects/{object_id}")
            for prim in Usd.PrimRange(marker):
                if prim.HasAPI(UsdPhysics.CollisionAPI):
                    UsdPhysics.CollisionAPI(prim).CreateCollisionEnabledAttr(False)

        block_material = PhysicsMaterial(
            "/World/A42GeneratedBlockFriction", static_friction=1.1, dynamic_friction=0.9, restitution=0.0
        )
        finger_material = PhysicsMaterial(
            "/World/A42GeneratedFingerFriction", static_friction=1.15, dynamic_friction=0.85, restitution=0.0
        )
        colliders = []
        for object_id, (mesh_path, _) in geometry.items():
            block_prim = stage.GetPrimAtPath(f"{MOUNT}/Objects/{object_id}")
            mesh = stage.GetPrimAtPath(mesh_path)
            UsdPhysics.RigidBodyAPI.Apply(block_prim).CreateRigidBodyEnabledAttr(True)
            UsdPhysics.MassAPI.Apply(block_prim).CreateMassAttr((masses or {}).get(object_id, 0.016))
            PhysxSchema.PhysxContactReportAPI.Apply(block_prim).CreateThresholdAttr(0.0)
            UsdPhysics.CollisionAPI.Apply(mesh).CreateCollisionEnabledAttr(True)
            UsdPhysics.MeshCollisionAPI.Apply(mesh).CreateApproximationAttr("convexHull")
            colliders.append((mesh, block_material))
        finger_names = {name for group in FINGERS for name in group}
        for prim in Usd.PrimRange(stage.GetPrimAtPath(self.path)):
            if prim.HasAPI(UsdPhysics.CollisionAPI) and finger_names.intersection(
                path.name for path in prim.GetPath().GetPrefixes()
            ):
                colliders.append((prim, finger_material))
        for collider, material in colliders:
            UsdShade.MaterialBindingAPI.Apply(collider).Bind(
                UsdShade.Material.Get(stage, material.prim_path),
                UsdShade.Tokens.strongerThanDescendants,
                "physics",
            )
        if configure is not None:
            configure(stage)
        self.world.reset()
        self.controller.reset()
        self.target = self.robot.get_joint_positions().copy()
        self.command = self.target.copy()
        measured = {}
        for object_id, (_, pivot_offset) in geometry.items():
            block = SingleRigidPrim(f"{MOUNT}/Objects/{object_id}", name=f"scene_body_{object_id}")
            block.initialize()
            measured[object_id] = MeasuredBox(block, pivot_offset)
        return measured

    def check_route(self, home, center, place, boxes, participating, *,
                    start=None, placement_clearance_m=0.0, lift_m=0.065):
        phases = pick_phases("franka", place - center, OPENED, CLOSED,
                             placement_clearance_m=placement_clearance_m, lift_m=lift_m)
        targets = [home[:3, 3] + delta for _, delta, _ in phases]
        self.check_waypoints(home, targets, boxes, participating, start=start)

    def check_waypoints(self, home, targets, boxes, participating, *, start=None):
        from scipy.spatial.transform import Rotation

        # IK along the commanded TCP route and a conservative gripper envelope
        # against other generated objects. The verified workcell is top-down.
        motion = self.controller.rmp_flow
        solver = motion.get_kinematics_solver()
        base_position, base_rotation = self.robot.get_world_pose()
        solver.set_robot_base_pose(base_position, base_rotation)
        quat = Rotation.from_matrix(home[:3, :3]).as_quat()[[3, 0, 1, 2]]
        q = self.home[self.arm_indices] if start is None else self.robot.get_joint_positions()[self.arm_indices]
        if start is None:
            start = self.scene_home_tcp[:3, 3]
        for end in targets:
            steps = max(1, int(np.ceil(np.linalg.norm(end - start) / 0.025)))
            for i in range(1, steps + 1):
                point = start + (end - start) * i / steps
                for key, (low, high) in boxes.items():
                    if key not in participating and (
                        (point + 0.055 >= low).all() and (point - 0.055 <= high).all()
                    ):
                        raise ValueError(f"Generated object {key} blocks the gripper corridor")
                q, ok = solver.compute_inverse_kinematics(
                    motion.end_effector_frame_name, point, quat, warm_start=q,
                    position_tolerance=0.005, orientation_tolerance=0.08,
                )
                if not ok:
                    raise ValueError("Franka cannot reach the generated transfer route")
            start = end
