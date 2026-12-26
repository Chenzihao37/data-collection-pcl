"""Stage setup and measured 240 Hz control for a free-floating PiperGo2."""
import importlib
import math
import os
from pathlib import Path
import sys
import types

import numpy as np
from scipy.spatial.transform import Rotation

from pipergo2_scene_geometry import (ARM_NAMES, ARM_TUCKED, DEBRIS_ROOT, JAW_NAMES, LEG_NAMES,
    PIPERGO2_ASSET, PIPERGO2_ROOT, joint_tree, tray_boxes)

HZ = 240
MAX_WALK_SPEED = .55
PORT = Path("/home/user/work/_t1_assembly_porting_20261027")
DOFS = LEG_NAMES + ARM_NAMES + JAW_NAMES
LEG_SEED = (0.,) * 4 + (.8,) * 4 + (-1.5,) * 4
KP = (40.,) * 12 + (200.,) * 6 + (300.,) * 2
KD = (2.,) * 12 + (16.,) * 6 + (18.,) * 2


def _physx(prim, api, attributes):
    """Author PhysX USD schemas even in the offline OpenUSD geometry interpreter."""
    prim.AddAppliedSchema(api)
    for name, usd_type, value in attributes:
        prim.CreateAttribute(name, usd_type, custom=False).Set(value)


def _surface(stage, path, color, metallic):
    from pxr import Gf, Sdf, UsdShade
    mat = UsdShade.Material.Define(stage, path)
    shader = UsdShade.Shader.Define(stage, path + "/surface")
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*color))
    shader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(metallic)
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(.38)
    mat.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    return mat


def _friction(stage, path):
    from pxr import Sdf, UsdPhysics, UsdShade
    mat = UsdShade.Material.Define(stage, path)
    physics = UsdPhysics.MaterialAPI.Apply(mat.GetPrim())
    physics.CreateStaticFrictionAttr(1.6)
    physics.CreateDynamicFrictionAttr(1.4)
    physics.CreateRestitutionAttr(0.)
    _physx(mat.GetPrim(), "PhysxMaterialAPI", [
        ("physxMaterial:frictionCombineMode", Sdf.ValueTypeNames.Token, "max")])
    return mat


def _collider(prim, material=None):
    from pxr import Sdf, UsdPhysics, UsdShade
    UsdPhysics.CollisionAPI.Apply(prim)
    _physx(prim, "PhysxCollisionAPI", [
        ("physxCollision:restOffset", Sdf.ValueTypeNames.Float, 0.),
        ("physxCollision:contactOffset", Sdf.ValueTypeNames.Float, .002)])
    if material:
        UsdShade.MaterialBindingAPI.Apply(prim).Bind(material, materialPurpose="physics")


def prepare_pipergo2_usd(stage, cert, *, root_path=PIPERGO2_ROOT, arm_mass_scale=1.0):
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics as P
    if not 0 < arm_mass_scale <= 1.:
        raise ValueError("arm_mass_scale must be in (0, 1]")
    scale = float(arm_mass_scale) if arm_mass_scale < .999 else 1.
    x, y, yaw = cert["pipergo2_standby_xy_yaw"]
    root = UsdGeom.Xform.Define(stage, root_path)
    root.GetPrim().GetReferences().AddReference(str(PIPERGO2_ASSET))
    root.ClearXformOpOrder()
    root.AddTranslateOp().Set(Gf.Vec3d(x, y, .42))
    root.AddRotateZOp().Set(math.degrees(yaw))
    for prim in list(Usd.PrimRange(root.GetPrim())):
        if prim.GetTypeName().startswith("OmniGraph"):
            prim.SetActive(False)
        if prim.HasAPI(P.ArticulationRootAPI):
            _physx(prim, "PhysxArticulationAPI", [
                ("physxArticulation:solverPositionIterationCount", Sdf.ValueTypeNames.Int, 32),
                ("physxArticulation:solverVelocityIterationCount", Sdf.ValueTypeNames.Int, 8),
                ("physxArticulation:enabledSelfCollisions", Sdf.ValueTypeNames.Bool, False)])
        name = prim.GetName()
        if name in ARM_NAMES + JAW_NAMES:
            angular = name in ARM_NAMES
            unit = math.pi / 180 if angular else 1.
            drive = P.DriveAPI.Apply(prim, "angular" if angular else "linear")
            drive.CreateTypeAttr("force")
            drive.CreateStiffnessAttr((220. if angular else 300.) * unit)
            drive.CreateDampingAttr((18. if angular else 20.) * unit)
            drive.CreateMaxForceAttr(100. if angular else 40.)
        if scale < 1. and name.startswith("piper_") and prim.HasAPI(P.RigidBodyAPI):
            mass = P.MassAPI(prim)
            mass.CreateMassAttr(mass.GetMassAttr().Get() * scale)
            inertia = mass.GetDiagonalInertiaAttr().Get()
            if inertia is not None:
                mass.CreateDiagonalInertiaAttr(inertia * scale)
    grip_material = _friction(stage, root_path + "/materials/jaw_contact")
    for link in ("piper_link7", "piper_link8"):
        # The source marks an Xform above the triangle mesh as a collider.
        # Author the convex shape on the actual mesh in this stage's override.
        coll = stage.GetPrimAtPath(f"{root_path}/{link}/collisions")
        coll.SetInstanceable(False)
        shapes = []
        for prim in Usd.PrimRange(coll):
            if prim.IsA(UsdGeom.Mesh):
                P.MeshCollisionAPI.Apply(prim).CreateApproximationAttr("convexHull")
                _collider(prim, grip_material)
                shapes.append(prim)
            elif prim.HasAPI(P.CollisionAPI):
                prim.RemoveAPI(P.CollisionAPI)
                prim.RemoveAPI(P.MeshCollisionAPI)
        if len(shapes) != 1:
            raise ValueError(f"Unexpected finger collider inventory for {link}")
    return scale


def prepare_debris_and_tray_usd(stage, cert, *, root_path=DEBRIS_ROOT):
    from pxr import Gf, UsdGeom, UsdPhysics, UsdShade
    UsdGeom.Xform.Define(stage, root_path)
    tray = root_path + "/tray"
    UsdGeom.Xform.Define(stage, tray)
    slate = _surface(stage, root_path + "/materials/slate", (.095, .15, .19), .78)
    grip = _friction(stage, root_path + "/materials/part_contact")
    for name, dims, center in tray_boxes(cert["recovery_tray"]):
        cube = UsdGeom.Cube.Define(stage, tray + "/" + name)
        cube.CreateSizeAttr(1.)
        cube.AddTranslateOp().Set(Gf.Vec3d(*center))
        cube.AddScaleOp().Set(Gf.Vec3f(*dims))
        UsdShade.MaterialBindingAPI.Apply(cube.GetPrim()).Bind(slate)
        _collider(cube.GetPrim())
    for part in cert["scattered_parts"]:
        name = part["name"]
        body = UsdGeom.Xform.Define(stage, root_path + "/" + name)
        body.AddTranslateOp().Set(Gf.Vec3d(*part["initial_xyz"]))
        UsdPhysics.RigidBodyAPI.Apply(body.GetPrim())
        UsdPhysics.MassAPI.Apply(body.GetPrim()).CreateMassAttr(part["mass_kg"])
        cube = UsdGeom.Cube.Define(stage, body.GetPath().AppendChild("mesh"))
        cube.CreateSizeAttr(part["size_m"])
        color = _surface(stage, root_path + "/materials/" + name, part["color_rgb"], .32)
        UsdShade.MaterialBindingAPI.Apply(cube.GetPrim()).Bind(color)
        _collider(cube.GetPrim(), grip)


class PiperArmIK:
    """Geometric Jacobian at the midpoint of the two zero-extension finger tips."""
    position_tolerance_m = .0005
    angle_tolerance_rad = .005
    damping = .008

    def __init__(self, root):
        tree = joint_tree(root)
        joints = [tree[name] for name in ARM_NAMES]
        if (any(j.linear or not np.array_equal(j.axis, [0, 0, 1]) for j in joints)
                or any(a.child != b.parent for a, b in zip(joints, joints[1:]))):
            raise ValueError("Unexpected Piper revolute chain")
        self.fixed = np.stack([j.frame0 for j in joints])
        for i in range(1, 6):
            self.fixed[i] = joints[i-1].inv_frame1 @ self.fixed[i]
        tips = [tree[name].frame0[:3, 3] for name in JAW_NAMES]
        mount = tree["piper_j6_to_gripper_base"].relative()
        self.offset = mount[:3, :3] @ np.mean(tips, axis=0) + mount[:3, 3]
        self.tool = joints[-1].inv_frame1.copy()
        self.tool[:3, 3] += self.tool[:3, :3] @ self.offset
        self.lo, self.hi = np.array([j.limits for j in joints]).T

    def forward(self, q):
        c, s = np.cos(q), np.sin(q)
        motion = np.broadcast_to(np.eye(4), (6, 4, 4)).copy()
        motion[:, 0, 0] = motion[:, 1, 1] = c
        motion[:, 0, 1], motion[:, 1, 0] = -s, s
        frames = self.fixed @ motion
        for i in range(1, 6):
            frames[i] = frames[i - 1] @ frames[i]
        tcp = frames[-1] @ self.tool
        axes = frames[:, :3, 2]
        jac = np.vstack((np.cross(axes, tcp[:3, 3] - frames[:, :3, 3]).T, axes.T))
        return tcp, jac

    def solve(self, seed, position, orientation, iterations=12):
        q = np.clip(seed, self.lo, self.hi)
        for _ in range(iterations):
            tcp, jac = self.forward(q)
            dp = position - tcp[:3, 3]
            dr = Rotation.from_matrix(orientation @ tcp[:3, :3].T).as_rotvec()
            if np.linalg.norm(dp) < self.position_tolerance_m and np.linalg.norm(dr) < self.angle_tolerance_rad:
                break
            jac[3:] *= .10
            err = np.r_[dp, .10 * dr]
            # Freeze outward-pointing updates at an active joint limit, then
            # solve the remaining columns again so the other joints can converge.
            work = jac.copy()
            for _ in range(3):
                dq = work.T @ np.linalg.solve(work @ work.T + self.damping**2 * np.eye(6), err)
                active = ((q <= self.lo + 1e-7) & (dq < 0)) | ((q >= self.hi - 1e-7) & (dq > 0))
                if not np.any(active):
                    break
                work[:, active] = 0.
            next_q = np.clip(q + dq * min(1., .20 / max(1e-8, max(abs(dq)))), self.lo, self.hi)
            if np.max(abs(next_q - q)) < 2e-5:
                break
            q = next_q
        return q


def _policy(native, body, report):
    """Use the A42 copy of the reviewed policy and its native articulation-subset adapter."""
    import torch
    from unittest.mock import patch
    runtime = PORT / "beam_runtime"
    if str(runtime) not in sys.path:
        sys.path.insert(0, str(runtime))
    os.environ.setdefault("INTERNUTOPIA_ASSETS_PATH", "/home/user/work/asserts")
    import internutopia_extension
    name = "internutopia_extension.controllers"
    if name not in sys.modules:
        namespace = types.ModuleType(name)
        namespace.__path__ = [str(runtime / "internutopia_extension/controllers")]
        sys.modules[name] = namespace
        internutopia_extension.controllers = namespace
    cm = importlib.import_module(name + ".aliengo_move_by_speed_controller")
    from internutopia_extension.configs.robots.aliengo import move_by_speed_cfg
    from native_entry import configure_inference_loading
    from r1pro_scene_geometry import digest
    cfg = move_by_speed_cfg.model_copy(deep=True)
    if tuple(cfg.joint_names) != LEG_NAMES or Path(cfg.policy_weights_path).name != "aliengo_loco_model_4000.pt":
        raise ValueError("Unexpected Aliengo policy configuration")
    report.update(policy_weights_sha256=digest(Path(cfg.policy_weights_path)),
                  policy_source_sha256=digest(Path(cm.__file__)))
    class Robot:
        articulation = native

        def get_robot_base(self):
            return body

        def get_robot_scale(self):
            return np.ones(3)

    proxy = Robot()
    # The A42 CPU loader changes only where the original PPO/checkpoint is loaded.
    # Restore it after construction so a shared world can keep using its own loader.
    if (report["policy_weights_sha256"] != "9f642bf892adddc155e79622595bbb8badcf477a4a200fe465c6d064f8fdfb92"
            or report["policy_source_sha256"] != "3907daedfe93cc995db7a11ec89bb406b50d31e5c15c783e5bdc181ea1e74a41"):
        raise ValueError("Aliengo inference inputs differ from the reviewed controller and weights")
    with patch.object(cm.RLPolicy, "load", cm.RLPolicy.load):
        if not torch.cuda.is_available() and cm.RLPolicy.load.__qualname__ == "RLPolicy.load":
            configure_inference_loading(report)
        return proxy, cm.AliengoMoveBySpeedController(config=cfg, robot=proxy, scene=None)


def _blend(t):
    return t**3 * (10 + t * (-15 + 6*t))


def _yaw(matrix):
    return math.atan2(matrix[1, 0], matrix[0, 0])


def _wrap(a):
    return math.atan2(math.sin(a), math.cos(a))


def _down(yaw):
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([[c, s, 0.], [s, -c, 0.], [0., 0., -1.]])


class PiperGo2Controller:
    """Register before reset. The owner supplies one apply_control callback per physical tick."""
    def __init__(self, world, stage, cert, *, root_path=PIPERGO2_ROOT, debris_root=DEBRIS_ROOT):
        from isaacsim.core.prims import RigidPrim, SingleArticulation
        from isaacsim.core.utils.types import ArticulationAction
        self.action = ArticulationAction
        self.cert = cert
        self.ik = PiperArmIK(stage.GetPrimAtPath(root_path))
        self.native = world.scene.add(SingleArticulation(root_path + "/base", name="pipergo2",
                                                        reset_xform_properties=False))
        self.part_paths = [debris_root + "/" + p["name"] for p in cert["scattered_parts"]]
        self.parts = world.scene.add(RigidPrim(self.part_paths, name="pipergo2_debris",
                                               reset_xform_properties=False))
        self.standby = np.array(cert["pipergo2_standby_xy_yaw"])
        self.anchor = self.standby[:2].copy()
        self.arm = np.array(ARM_TUCKED)
        self.jaw = 0.
        self.walk_gain = 1.
        self.turn_gain = 1.
        self.in_standby = True
        self.initialized = False
        self.stats = dict(min_up_dot=1., min_base_z_m=None, max_standby_drift_m=0.,
            max_stance_drift_m=0., control_calls=0, runtime_root_pose_writes=0,
            runtime_root_velocity_writes=0, runtime_object_pose_writes=0, object_attachment_created=False)
        self.stats.update(route_arrivals=[], stalled_turn_corrections=0, stalled_walk_corrections=0)
        self.phase = "spawn"
        from omni.physx import get_physx_simulation_interface
        from pxr import PhysxSchema
        self.fingers = [root_path + f"/piper_link{i}" for i in (7, 8)]
        for path in self.fingers:
            PhysxSchema.PhysxContactReportAPI.Apply(stage.GetPrimAtPath(path)).CreateThresholdAttr(0.)
        self.impulses = np.zeros((4, 2))
        self.contacts = get_physx_simulation_interface().subscribe_contact_report_events(self._contacts)

    def _contacts(self, headers, points):
        from pxr import PhysicsSchemaTools
        for h in headers:
            if not h.num_contact_data:
                continue
            a, b = (str(PhysicsSchemaTools.intToSdfPath(i)) for i in (h.actor0, h.actor1))
            if b in self.fingers:
                a, b = b, a
            if a in self.fingers and b in self.part_paths:
                total = sum(np.linalg.norm(points[i].impulse) for i in
                            range(h.contact_data_offset, h.contact_data_offset + h.num_contact_data))
                self.impulses[self.part_paths.index(b), self.fingers.index(a)] += total

    def initialize_after_reset(self):
        from dog_forward_navigation import ForwardDogNavigation
        if self.initialized or set(self.native.dof_names) != set(DOFS) or self.native.num_dof != 20:
            raise RuntimeError("Expected a fresh 20-DOF PiperGo2")
        self.idx = np.array([self.native.get_dof_index(n) for n in DOFS])
        self.control = self.native.get_articulation_controller()
        self.view = self.native._articulation_view
        self.links = {n: i for i, n in enumerate(self.view.body_names)}
        self.part_idx = [list(self.parts.prim_paths).index(p) for p in self.part_paths]
        self.target = np.empty(20, dtype=np.float32)
        self.target[self.idx] = [*LEG_SEED, *self.arm, 0., 0.]
        self.native.set_joint_positions(self.target)
        kps, kds = np.empty_like(self.target), np.empty_like(self.target)
        kps[self.idx], kds[self.idx] = KP, KD
        self.control.set_gains(kps=kps, kds=kds)
        actual = self.control.get_gains()
        if not all(np.allclose(a, b) for a, b in zip(actual, (kps, kds))):
            raise RuntimeError("PhysX runtime gain readback differs from commanded gains")
        self.stats.update(solver_position_iterations=int(self.native.get_solver_position_iteration_count()),
                          solver_velocity_iterations=int(self.native.get_solver_velocity_iteration_count()),
                          self_collisions_enabled=bool(self.native.get_enabled_self_collisions()))
        if (self.stats["solver_position_iterations"], self.stats["solver_velocity_iterations"],
                self.stats["self_collisions_enabled"]) != (32, 8, False):
            raise RuntimeError("PhysX articulation settings differ from the USD setup")
        self.stats.update(initial_joint_state_writes=1, runtime_gains=dict(
            names=list(DOFS), kp=actual[0][self.idx].tolist(), kd=actual[1][self.idx].tolist()),
            grip_center_offset_m=self.ik.offset.tolist(), ik_position_tolerance_m=self.ik.position_tolerance_m,
            ik_angle_tolerance_rad=self.ik.angle_tolerance_rad, ik_damping=self.ik.damping)
        self.nav = ForwardDogNavigation(self.standby[2])
        body = types.SimpleNamespace(get_pose=lambda: (self.position, self.pose[[6, 3, 4, 5]]),
                                     get_angular_velocity=lambda: self.velocity[3:])
        self.policy_proxy, self.policy = _policy(self.native, body, self.stats)
        self._measure()
        self.initialized = True
        self._hold(self.anchor, self.standby[2])

    def _measure(self):
        self.poses = np.asarray(self.view._physics_view.get_link_transforms())[0].copy()
        base = self.links["base"]
        self.pose = self.poses[base]
        self.position = self.pose[:3]
        self.velocity = np.asarray(self.view._physics_view.get_link_velocities())[0, base].copy()
        rot = Rotation.from_quat(self.pose[3:]).as_matrix()
        self.yaw = _yaw(rot)
        z, up = float(self.position[2]), float(rot[2, 2])
        if not np.isfinite(np.r_[self.pose, self.velocity]).all():
            raise RuntimeError("Nonfinite PiperGo2 base state")
        self.stats["min_base_z_m"] = min(self.stats["min_base_z_m"] or z, z)
        self.stats["min_up_dot"] = min(self.stats["min_up_dot"], up)
        if z <= .16 or up <= .65:
            raise RuntimeError(f"Unhealthy posture during {self.phase}: z={z:.4f}, up={up:.4f}")
        if getattr(self, "holding", False):
            key = "max_standby_drift_m" if self.in_standby else "max_stance_drift_m"
            self.stats[key] = max(self.stats[key], float(np.linalg.norm(self.anchor - self.position[:2])))

    def apply_control(self):
        self._measure()
        delta = self.anchor - self.position[:2]
        c, s = math.cos(self.yaw), math.sin(self.yaw)
        pivot = np.array([[c, s], [-s, c]]) @ (2.5 * delta - .30 * self.velocity[:2])
        vx, vy, wz = self.nav.command(self.position, self.yaw, self.anchor,
                                      min(.24, np.linalg.norm(delta) * 1.5), pivot_velocity=pivot)
        # Leave pivot feedback and in-walk turns untouched by forward recovery.
        if self.nav.mode == "walk" and not self.holding and not self.nav.turning and vx > 0.:
            vx = float(np.clip(self.walk_gain * vx, 0., MAX_WALK_SPEED))
        wz = float(np.clip(self.turn_gain * wz, -.95, .95))
        leg = self.policy.forward(forward_speed=vx, lateral_speed=vy, rotation_speed=wz)
        self.target[self.idx] = [*np.asarray(leg.joint_positions).reshape(12), *self.arm, self.jaw, -self.jaw]
        self.control.apply_action(self.action(joint_positions=self.target))
        self.stats["control_calls"] += 1

    def _hold(self, xy, yaw):
        self.anchor = np.asarray(xy, dtype=float).copy()
        self.holding = True
        self.nav.turn_to(yaw)

    def settle(self, step_fn, ticks=240):
        for _ in range(ticks):
            step_fn()

    def turn_to(self, yaw, step_fn, yaw_tol=.085):
        nominal = self.anchor.copy()
        self.anchor = self.position[:2].copy()  # ForwardDogNavigation's measured turn pivot.
        self.nav.turn_to(yaw)
        self.holding = False
        stable = stalled = 0
        best = abs(_wrap(yaw - self.yaw))
        try:
            for _ in range(4800):
                step_fn()
                error = abs(_wrap(yaw - self.yaw))
                stable = stable + 1 if error < yaw_tol else 0
                if stable >= 12:
                    self._hold(nominal, yaw)
                    return
                stalled += 1
                if error < best - .025:
                    best, stalled = error, 0
                if stalled >= 360:
                    self.turn_gain = min(3., self.turn_gain + .8)
                    self.stats["stalled_turn_corrections"] += 1
                    stalled = 0
        finally:
            self.turn_gain = 1.
        raise TimeoutError(f"Turn to {yaw:.3f} ended at yaw={self.yaw:.3f}, xy={self.position[:2]}")

    def goto_xy(self, xy, step_fn, xy_tol=.040):
        self.holding = False
        self.anchor = np.array(xy, dtype=float)
        self.nav.walk()
        dist = best_dist = float(np.linalg.norm(self.anchor - self.position[:2]))
        best_err = abs(_wrap(self.nav.heading - self.yaw))
        stalled = 0
        try:
            for _ in range(6000):
                if dist <= xy_tol:
                    break
                was_turning = self.nav.turning
                step_fn()
                dist = float(np.linalg.norm(self.anchor - self.position[:2]))
                err = abs(_wrap(self.nav.heading - self.yaw))
                # command() first sets the walk bearing and can re-enter a turn mid-leg.
                if self.nav.turning and not was_turning:
                    best_err = err
                stalled += 1
                if dist < best_dist - .030:
                    best_dist, stalled = dist, 0
                    self.walk_gain = max(1., self.walk_gain - .35)
                    self.turn_gain = max(1., self.turn_gain - .4)
                elif self.nav.turning and err < best_err - .025:
                    best_err, stalled = err, 0
                if stalled >= HZ and dist > xy_tol:
                    if self.nav.turning:
                        self.turn_gain = min(3., self.turn_gain + .8)
                        self.stats["stalled_turn_corrections"] += 1
                    else:
                        self.walk_gain = min(2.6, self.walk_gain + .45)
                        if err > .04:
                            self.turn_gain = min(2.4, self.turn_gain + .4)
                        self.stats["stalled_walk_corrections"] += 1
                    stalled, best_err = 0, err
            if dist <= xy_tol:
                self._hold(self.anchor, self.nav.heading)
                return
        finally:
            self.walk_gain = 1.
            self.turn_gain = 1.
        raise TimeoutError(f"Walk to {xy} ended at {self.position[:2]}")

    def follow_route(self, route, step_fn):
        points = route["waypoints"]
        self.in_standby = False
        for a, b in zip(points, points[1:]):
            if np.linalg.norm(np.subtract(b[:2], a[:2])) < 1e-7:
                self.anchor = np.array(a[:2])
                # Keep the rotation sense of the certified sweep even when the
                # target is pi away and the measured heading straddles the cut.
                pieces = math.ceil(abs(b[2] - a[2]) / (math.pi * .55))
                for heading in np.linspace(a[2], b[2], pieces + 1)[1:]:
                    self.turn_to(heading, step_fn)
            else:
                self.goto_xy(b[:2], step_fn)
        xy, yaw = points[-1][:2], points[-1][2]
        self.anchor = np.array(xy)
        self.turn_to(yaw, step_fn)
        self.in_standby = np.linalg.norm(self.standby[:2] - xy) < 1e-6
        self.settle(step_fn, 80)
        self._measure()
        arrival = dict(phase=self.phase, target_xy_yaw=points[-1],
                       measured_xy_yaw=[*self.position[:2].tolist(), self.yaw],
                       xy_error_m=float(np.linalg.norm(self.position[:2] - xy)),
                       yaw_error_rad=abs(_wrap(yaw - self.yaw)))
        self.stats["route_arrivals"].append(arrival)
        if arrival["xy_error_m"] > .07 or arrival["yaw_error_rad"] > .10:
            raise RuntimeError(f"Route endpoint outside arrival tolerance: {arrival}")

    def part_state(self, index):
        i = self.part_idx[index]
        pose = np.asarray(self.parts._physics_view.get_transforms())[i].copy()
        vel = np.asarray(self.parts._physics_view.get_velocities())[i].copy()
        if not np.isfinite(np.r_[pose, vel]).all():
            raise RuntimeError(f"Nonfinite PhysX state for part_{index}")
        return pose, vel

    def _arm_frames(self):
        poses = np.asarray(self.view._physics_view.get_link_transforms())[0]
        base, wrist = poses[[self.links["piper_base_link"], self.links["piper_link6"]]]
        base_rot, wrist_rot = Rotation.from_quat([base[3:], wrist[3:]]).as_matrix()
        return base[:3], base_rot, wrist[:3] + wrist_rot @ self.ik.offset, wrist_rot

    def fold_arm(self, step_fn, ticks=200):
        self.phase = "fold"
        start, opening = self.arm.copy(), self.jaw
        for k in range(1, ticks + 1):
            u = _blend(k / ticks)
            self.arm = start + u * (np.asarray(ARM_TUCKED) - start)
            self.jaw = (1 - u) * opening
            step_fn()

    def placement(self, index, drop_xy):
        pose, vel = self.part_state(index)
        tray = self.cert["recovery_tray"]
        size = self.cert["scattered_parts"][index]["size_m"]
        ext = abs(Rotation.from_quat(pose[3:]).as_matrix()) @ np.full(3, size / 2)
        inner = np.array(tray["outer_size_xyz"][:2]) / 2 - tray["wall_thickness_m"]
        inside = np.all(abs(pose[:2] - tray["center_xy"]) + ext[:2] < inner)
        floor_error = float(pose[2] - ext[2] - tray["floor_thickness_m"])
        speed = float(np.linalg.norm(vel[:3]))
        error = float(np.linalg.norm(pose[:2] - drop_xy))
        return dict(final_xyz=pose[:3].tolist(), final_speed_m_s=speed, drop_error_xy_m=error,
                    floor_gap_m=floor_error, inside_recovery_tray=bool(inside and abs(floor_error) < .004),
                    settled=bool(speed < .025 and np.linalg.norm(vel[3:]) < .20))

    def clear_part(self, part_index, drop_xy, step_fn):
        """One contact lift plus at most one physical re-grasp. Every pose read is from PhysX."""
        idx = part_index
        initial = self.part_state(idx)[0][:3].copy()
        goal = np.array(drop_xy)
        attempts = []
        peak = float(initial[2])
        for attempt in range(2):
            pose, _ = self.part_state(idx)
            start_z = float(pose[2])
            impulses_before = self.impulses[idx].copy()
            pick_xy = pose[:2].copy()
            pick_bearing = math.atan2(*(pick_xy - self.position[:2])[::-1])
            cube_yaw = _yaw(Rotation.from_quat(pose[3:]).as_matrix())
            face_yaw = cube_yaw + round((pick_bearing + math.pi - cube_yaw) / (math.pi / 2)) * math.pi / 2
            q = np.array([_wrap(pick_bearing - self.yaw), 2.8, -1.7, 0., .6, 0.])
            arm_start = self.arm.copy()

            def servo(xy, z, heading, u=1.):
                nonlocal q
                base, rot, tip, _ = self._arm_frames()
                xyz = np.array([*xy, z])
                # Outer position feedback accounts for PD deflection under gravity
                # and the settling gait. Limit the correction at saturated joints.
                xyz += .65 * u * np.clip(xyz - tip, -.020, .020)
                q = self.ik.solve(q, rot.T @ (xyz - base), rot.T @ _down(heading))
                self.arm = arm_start + u * (q - arm_start)

            def phase(name, ticks, update):
                nonlocal peak
                self.phase = f"part_{idx}/{name}"
                for tick in range(1, ticks + 1):
                    update(_blend(tick / ticks))
                    step_fn()
                    peak = max(peak, float(self.part_state(idx)[0][2]))

            opening = self.jaw
            phase("open", 60, lambda u: setattr(self, "jaw", opening + u * (.034 - opening)))

            def approach(u):
                p = self.part_state(idx)[0]
                servo(p[:2], p[2] + .11, face_yaw, u)

            phase("pre_grasp", 240, approach)

            def descend(u):
                p = self.part_state(idx)[0]
                servo(p[:2], p[2] + .11 * (1 - u), face_yaw)

            phase("descend", 200, descend)
            p = self.part_state(idx)[0][:3].copy()
            pick_xy, pick_z = p[:2], float(p[2])

            def squeeze(u):
                self.jaw = .034 + u * (.012 - .034)
                servo(pick_xy, pick_z, face_yaw)

            phase("close", 60, squeeze)
            phase("grasp_dwell", 100, lambda u: servo(pick_xy, pick_z, face_yaw))
            _, _, grip, wrist_rot = self._arm_frames()
            grasped = self.part_state(idx)[0]
            cube_rot = Rotation.from_quat(grasped[3:]).as_matrix()
            jaw_face_dot = np.max(abs(cube_rot.T @ wrist_rot[:, 1]))
            phase("lift", 240, lambda u: servo(pick_xy, pick_z + u * (.17 - pick_z), face_yaw))
            lift_pose = self.part_state(idx)[0]
            lift = float(lift_pose[2] - start_z)
            impulses = self.impulses[idx] - impulses_before
            attempts.append(dict(initial_xyz=pose[:3].tolist(), lift_end_xyz=lift_pose[:3].tolist(),
                                 lift_end_m=lift, finger_impulses_Ns=impulses.tolist(),
                                 grasp_tcp_xyz=grip.tolist(), grasp_tcp_error_m=float(np.linalg.norm(grip-grasped[:3])),
                                 grasp_down_error_deg=math.degrees(math.acos(np.clip(-wrist_rot[2, 2], -1., 1.))),
                                 jaw_face_error_deg=math.degrees(math.acos(np.clip(jaw_face_dot, -1., 1.)))))
            if lift >= .040 and min(impulses) > 0.:
                break
            # Release, withdraw and return to a compact configuration before retry.
            phase("miss_release", 80, lambda u: setattr(self, "jaw", .012 + .022 * u))
            self.fold_arm(step_fn)
        else:
            return dict(name=f"part_{idx}", initial_xyz=initial.tolist(), peak_z_m=peak,
                        measured_lift_m=peak - initial[2], attempts=len(attempts), grasp_attempts=attempts,
                        **self.placement(idx, goal), runtime_object_pose_writes=self.stats["runtime_object_pose_writes"],
                        object_attachment_created=self.stats["object_attachment_created"], passed=False)

        # Carry around the front of the dog. A chord joining these two slots
        # would pass through the trunk and cross the shoulder yaw singularity.
        pivot = self.position[:2].copy()
        a, b = pick_xy - pivot, goal - pivot
        ra, rb = np.linalg.norm(a), np.linalg.norm(b)
        start = _wrap(math.atan2(a[1], a[0]) - self.yaw)
        end = _wrap(math.atan2(b[1], b[0]) - self.yaw)
        heading = self.yaw
        def carry(u):
            angle = heading + start + u * (end - start)
            xy = pivot + (ra + u * (rb - ra)) * np.array([math.cos(angle), math.sin(angle)])
            servo(xy, .17, face_yaw + u * (end - start))

        phase("carry", 360, carry)
        drop_yaw = face_yaw + end - start
        phase("lower", 200, lambda u: servo(goal, .17 + u * (.048 - .17), drop_yaw))
        def release(u):
            self.jaw = .012 + u * .022
            servo(goal, .048, drop_yaw)
        phase("release", 80, release)
        phase("dwell", 40, lambda u: servo(goal, .048, drop_yaw))
        phase("retract", 160, lambda u: servo(goal, .048 + u * (.17 - .048), drop_yaw))
        self.settle(step_fn, 60)
        final = self.placement(idx, goal)
        return dict(name=f"part_{idx}", initial_xyz=initial.tolist(), peak_z_m=peak,
                    measured_lift_m=float(peak - initial[2]), attempts=len(attempts), grasp_attempts=attempts,
                    **final, runtime_object_pose_writes=self.stats["runtime_object_pose_writes"],
                    object_attachment_created=self.stats["object_attachment_created"],
                    passed=bool(final["inside_recovery_tray"] and final["settled"] and
                                final["drop_error_xy_m"] < .050))
