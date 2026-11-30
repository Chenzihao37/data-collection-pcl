"""Position control for three native articulations parked at a contact workcell."""

import math

import numpy as np

from scipy.spatial.transform import Rotation


ROBOT = "/World/Robot"
MODELS = {
    "franka": {
        "asset": "asserts/robots/franka/franka.usd", "hand": "panda_hand",
        "joints": tuple(f"panda_joint{i}" for i in range(1, 8)),
        "initial": (0., -.785, 0., -2.356, 0., 1.571, .785),
        "tcp": (0., 0., .104), "axis": (0., 0., 1.), "elevation": .4,
        "fingers": ("panda_leftfinger", "panda_rightfinger"),
        "jaw_drives": {"panda_finger_joint1": 1., "panda_finger_joint2": 1.}, "open_jaw": .026,
    },
    "r1pro": {
        "asset": "og51_datasets/omnigibson-robot-assets/models/r1pro/usd/r1pro.usda",
        "hand": "right_eef_link", "joints": tuple(f"right_arm_joint{i}" for i in range(1, 8)),
        "initial": (.87370, -2.39246, -.47198, -1.60860, -.94687, .58366, .91692),
        "tcp": (0., 0., .011), "axis": (0., 0., 1.), "elevation": .006,
        "fingers": ("right_gripper_finger_link1", "right_gripper_finger_link2"),
        "jaw_drives": {"right_gripper_finger_joint1": 1., "right_gripper_finger_joint2": 1.},
        "open_jaw": .040,
    },
    "quanta": {
        "asset": "assets/quanta_ex001_candidate.usdc", "hand": "right_arm_gripper_base_link",
        "joints": tuple(f"right_arm_joint{i}" for i in range(1, 7)),
        "initial": (-.25365, 1.49866, -.89288, .96415, .00119, -.01719),
        "tcp": (.181, 0., -.015), "axis": (1., 0., 0.), "elevation": .015,
        "fingers": ("right_arm_gripper_left_link", "right_arm_gripper_right_link"),
        "jaw_drives": {"right_arm_gripper_left_joint": 1., "right_arm_gripper_right_joint": -1.}, "open_jaw": .034,
    },
}


def author_robot(stage, model, source_root, candidate):
    from pxr import Gf, PhysxSchema, UsdGeom, UsdPhysics, UsdShade

    spec = MODELS[model]
    root = candidate if model == "quanta" else source_root
    path = (root / spec["asset"]).resolve(strict=True)
    robot = UsdGeom.Xform.Define(stage, ROBOT)
    robot.GetPrim().GetReferences().AddReference(str(path))
    robot.ClearXformOpOrder()
    robot.AddTranslateOp().Set(Gf.Vec3d(0., 0., spec["elevation"]))
    subtree = list(stage.Traverse())
    prims = [p for p in subtree if str(p.GetPath()).startswith(ROBOT)]
    origins = [p for p in prims if p.HasAPI(UsdPhysics.ArticulationRootAPI)]
    if len(origins) != 1:
        raise RuntimeError(f"Expected exactly one {model} articulation")
    articulation = origins[0]
    properties = PhysxSchema.PhysxArticulationAPI.Apply(articulation)
    properties.CreateEnabledSelfCollisionsAttr(False)
    properties.CreateSolverPositionIterationCountAttr(32)
    properties.CreateSolverVelocityIterationCountAttr(4)
    if model != "franka":
        # Station task: the dock constrains the mobile base before motion.
        joint = UsdPhysics.FixedJoint.Define(stage, "/World/RobotDock")
        joint.CreateBody1Rel().AddTarget(articulation.GetPath())
        joint.CreateLocalPos0Attr(Gf.Vec3f(0., 0., spec["elevation"]))
    initial = dict(zip(spec["joints"], spec["initial"]))
    if model == "r1pro":
        for prim in prims:
            name = prim.GetName()
            # Fix the docked torso posture, leaving the seven arm and both jaw DOFs live.
            if prim.IsA(UsdPhysics.Joint) and name.startswith(("base_footprint", "torso_joint")):
                UsdPhysics.FixedJoint.Define(stage, prim.GetPath())
            elif name.startswith("base_footprint") and prim.HasAPI(UsdPhysics.RigidBodyAPI):
                mass = UsdPhysics.MassAPI.Apply(prim)
                mass.CreateMassAttr(.12)
                mass.CreateDiagonalInertiaAttr(Gf.Vec3f(.0004))
        initial.update({f"left_arm_joint{i}": value for i, value in
                        enumerate((-1.57, 1.57, 0., -1.57, 0., 0., 0.), 1)})
    elif model == "quanta":
        initial["lift_joint"] = .38
        initial.update({"left_arm_joint2": .35, "left_arm_joint3": -.68, "left_arm_joint5": .32})
    grip_material = UsdShade.Material.Define(stage, "/World/JawPadMaterial")
    friction = UsdPhysics.MaterialAPI.Apply(grip_material.GetPrim())
    friction.CreateStaticFrictionAttr(1.1)
    friction.CreateDynamicFrictionAttr(.95)
    for prim in prims:
        model_links = str(prim.GetPath()).split("/")
        if any(name in model_links for name in spec["fingers"]) and not prim.IsInstanceProxy():
            if prim.HasAPI(UsdPhysics.CollisionAPI) or prim.GetName() in spec["fingers"]:
                UsdShade.MaterialBindingAPI.Apply(prim).Bind(
                    grip_material, UsdShade.Tokens.strongerThanDescendants, "physics"
                )
        if not prim.IsA(UsdPhysics.RevoluteJoint) and not prim.IsA(UsdPhysics.PrismaticJoint):
            continue
        name = prim.GetName()
        linear = prim.IsA(UsdPhysics.PrismaticJoint)
        if model == "franka" and name == "panda_finger_joint2":
            prim.RemoveAPI(PhysxSchema.PhysxMimicJointAPI, "rotX")
        if model == "quanta" and name in spec["jaw_drives"]:
            prim.RemoveAPI(PhysxSchema.PhysxMimicJointAPI, "rotY")
        if name in spec["jaw_drives"]:
            initial[name] = spec["open_jaw"] * spec["jaw_drives"][name]
            jaw = UsdPhysics.DriveAPI.Apply(prim, "linear" if linear else "angular")
            jaw.CreateTypeAttr("force")
            jaw.CreateStiffnessAttr(2300. if linear else 14.)
            jaw.CreateDampingAttr(25. if linear else 1.0)
            jaw.CreateMaxForceAttr(12. if model == "franka" else 22.)
            jaw.CreateTargetPositionAttr(initial[name] if linear else math.degrees(initial[name]))
            jaw.CreateTargetVelocityAttr(0.)
            continue
        if name in initial or any(marker in name for marker in ("torso", "base_footprint", "steer")):
            drive = UsdPhysics.DriveAPI.Apply(prim, "linear" if linear else "angular")
            value = initial.get(name, 0.)
            drive.CreateTargetPositionAttr(value if linear else math.degrees(value))
            drive.CreateTargetVelocityAttr(0.)
            if model != "franka":
                drive.CreateStiffnessAttr(2300. if linear else 625.)
                drive.CreateDampingAttr(200. if linear else 55.)
                drive.CreateTypeAttr("acceleration")
            if not drive.GetMaxForceAttr().HasAuthoredValueOpinion():
                drive.CreateMaxForceAttr(900. if linear else 35.)
    hand = next(p for p in prims if p.GetName() == spec["hand"])
    return str(articulation.GetPath()), str(hand.GetPath()), initial, path


class ContactArm:
    def __init__(self, simulation, articulation, model, initial=None, *, drive=None):
        import torch

        self.torch = torch
        self.model = model
        self.view = simulation.create_articulation_view(articulation)
        if self.view.count != 1 or not self.view.check():
            raise RuntimeError(f"Cannot read {model} articulation")
        meta = self.view.shared_metatype
        spec = MODELS[model]
        self.hand = meta.link_names.index(spec["hand"])
        self.fixed = bool(meta.fixed_base)
        self.dof_names = meta.dof_names
        self.joints = np.array([meta.dof_names.index(name) for name in spec["joints"]])
        self.targets = self.view.get_dof_positions().clone()
        self.indices = torch.zeros(1, dtype=torch.int32, device=self.targets.device)
        self.drive = drive
        if initial is not None:
            for name, value in initial.items():
                self.targets[0, meta.dof_names.index(name)] = value
            self.view.set_dof_positions(self.targets, self.indices)
            self.view.set_dof_velocities(torch.zeros_like(self.targets), self.indices)
            self.command()
        self.limits = self.view.get_dof_limits()[0].cpu().numpy()[self.joints]
        self.offset = np.array(spec["tcp"], dtype=float)
        self.mount_rotation = np.eye(3)
        self.fingers = spec["fingers"]
        self.finger_links = [meta.link_names.index(name) for name in self.fingers]
        self.jaw_axis = np.asarray(spec["axis"])
        self.jaw_drives = {meta.dof_names.index(name): multiplier
                           for name, multiplier in spec["jaw_drives"].items()}
        self.open_width = spec["open_jaw"]

    def hand_pose(self):
        row = self.view.get_link_transforms()[0, self.hand].cpu().numpy()
        return row[:3], Rotation.from_quat(row[3:7]).as_matrix()

    def tcp(self):
        hand, rotation = self.hand_pose()
        return hand + rotation @ self.offset, rotation @ self.mount_rotation

    def initialize_mount(self, *, vertical=False):
        _, wrist = self.hand_pose()
        if vertical:
            down = np.array([0., 0., -1.])
            wrist = Rotation.align_vectors([down], [wrist @ self.jaw_axis])[0].as_matrix() @ wrist
        self.mount_rotation = wrist.T

    def set_jaws(self, width):
        for index, multiplier in self.jaw_drives.items():
            self.targets[0, index] = multiplier * width
        self.command()

    def command(self):
        if self.drive is None:
            self.view.set_dof_position_targets(self.targets, self.indices)
        else:
            self.drive(self.targets[0])

    def down_angle(self):
        _, rotation = self.hand_pose()
        return float(np.degrees(np.arccos(np.clip(-(rotation @ self.jaw_axis)[2], -1., 1.))))

    def finger_positions(self):
        return self.view.get_link_transforms()[0, self.finger_links].cpu().numpy()

    def control(self, position, orientation):
        actual, current_rotation = self.tcp()
        error = np.r_[position - actual, Rotation.from_matrix(orientation @ current_rotation.T).as_rotvec()]
        data = self.view.get_jacobians().cpu().numpy()
        index = self.hand - int(self.fixed)
        columns = self.joints + (data.shape[3] - self.targets.shape[1])
        jacobian = data[0, index][:, columns].astype(float)
        hand, _ = self.hand_pose()
        x, y, z = actual - hand
        cross = np.array([[0., -z, y], [z, 0., -x], [-y, x, 0.]])
        jacobian[:3] -= cross @ jacobian[3:]
        delta = jacobian.T @ np.linalg.solve(jacobian @ jacobian.T + .0001*np.eye(6), .85*error)
        observed = self.view.get_dof_positions()[0].cpu().numpy()[self.joints]
        command = np.clip(observed + np.clip(delta, -.035, .035), self.limits[:, 0], self.limits[:, 1])
        self.targets[0, self.joints] = self.torch.tensor(command, dtype=self.targets.dtype, device=self.targets.device)
        self.command()

    def finger_axis_xy(self):
        xyz = self.finger_positions()[:, :2]
        direction = xyz[0] - xyz[1]
        return direction / max(np.linalg.norm(direction), 1e-9)

    def stop_speed(self):
        return float(self.view.get_dof_velocities()[0, self.joints].abs().max())
