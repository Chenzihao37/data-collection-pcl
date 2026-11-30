"""Run the native rope and screw controllers on the shared robot instance."""

from contextlib import contextmanager

import numpy as np

from .config import write_json
from .isaac_scene.contact.arm import MODELS, ContactArm
from .isaac_scene.contact.fixtures import rope_fixture, screw_fixture
from .isaac_scene.contact.scene_assets import HEAD_YAW, ROPE_FRICTION, mount
from .isaac_scene.contact.workcell import fasten_screw, push_rope, settle
from .team_plan import CONTACT_ACTIONS


class ContactClock:
    def __init__(self, team):
        self.team = team

    @property
    def current_time_step_index(self):
        return self.team.tick_count

    @property
    def stage(self):
        return self.team.og.sim.stage

    def get_physics_dt(self):
        return self.team.og.sim.get_physics_dt()

    def step(self, *, render=False):
        self.team.schedule.advance(1)


class TeamContact:
    def __init__(self, motion):
        self.motion = motion
        self.team = motion.team
        self.clock = ContactClock(self.team)
        self.cells = {}
        self.articulations = {}

    def bind(self, stage, plan):
        from pxr import PhysxSchema, Usd, UsdGeom, UsdPhysics

        masked, targets, tables = set(), set(), set()
        for job in plan:
            model, action = job.action.split(".")
            if action not in CONTACT_ACTIONS:
                continue
            if model not in self.articulations:
                self.articulations[model] = self.configure_grip(stage, model)
            cell = self.motion.cell.contact_station(model, action, job.parameters)
            tables.add(cell["table_path"])
            name = cell["name"]
            if name in masked:
                raise ValueError(f"Contact workpiece {name} is used in multiple plan steps")
            prop = self.motion.cell.path(name)
            stage.GetPrimAtPath(prop).SetActive(False)
            masked.add(name)
            root = f"/World/PCLTeam/Contact/{name}"
            if action == "push_rope":
                friction = ROPE_FRICTION[model]
                points, tets, stride = rope_fixture(
                    stage, cell["origin"][:2], cell["top"], friction=friction, path=root,
                )
                cell.update(rope_path=root, rope_friction=friction, nodes=len(points), tets=tets, stride=stride)
                targets.add(job.parameters["target_id"])
            else:
                head = cell["origin"]
                # The seat pedestal stays on the solved worktop.
                mount(stage, root, head, collide=True)
                yaw = HEAD_YAW[model]
                screw_fixture(stage, head, head_yaw_deg=yaw, group=root)
                cell.update(bolt_path=root + "/Bolt", screw=head, head_yaw_deg=yaw)
            self.cells[job.id] = cell
        for table in tables:
            for prim in Usd.PrimRange(stage.GetPrimAtPath(table)):
                if prim.IsA(UsdGeom.Cube):
                    UsdPhysics.CollisionAPI.Apply(prim).CreateCollisionEnabledAttr(True)
                    collision = PhysxSchema.PhysxCollisionAPI.Apply(prim)
                    collision.CreateContactOffsetAttr(.0015)
                    collision.CreateRestOffsetAttr(0.)
        for target in targets:
            for prim in Usd.PrimRange(stage.GetPrimAtPath(self.motion.cell.path(target))):
                if prim.HasAPI(UsdPhysics.CollisionAPI):
                    UsdPhysics.CollisionAPI(prim).CreateCollisionEnabledAttr(False)
        return masked | targets

    def configure_grip(self, stage, model):
        from pxr import PhysxSchema, Usd, UsdPhysics, UsdShade

        root = {
            "franka": lambda: self.team.franka.path,
            "quanta": lambda: "/World/PCLTeam/Quanta",
            "r1pro": lambda: self.team.r1.robot.prim_path,
        }[model]()
        prims = list(Usd.PrimRange(stage.GetPrimAtPath(root)))
        articulations = [prim.GetPath() for prim in prims if prim.HasAPI(UsdPhysics.ArticulationRootAPI)]
        if len(articulations) != 1:
            raise RuntimeError(f"Cannot identify the shared {model} articulation")
        material = UsdShade.Material.Define(stage, f"/World/PCLTeam/Contact/{model}JawMaterial")
        friction = UsdPhysics.MaterialAPI.Apply(material.GetPrim())
        friction.CreateStaticFrictionAttr(1.1)
        friction.CreateDynamicFrictionAttr(.95)
        spec = MODELS[model]
        fingers = set(spec["fingers"])
        for prim in prims:
            if not prim.IsInstanceProxy() and fingers.intersection(str(prim.GetPath()).split("/")):
                if prim.HasAPI(UsdPhysics.CollisionAPI) or prim.GetName() in fingers:
                    UsdShade.MaterialBindingAPI.Apply(prim).Bind(
                        material, UsdShade.Tokens.strongerThanDescendants, "physics"
                    )
            name = prim.GetName()
            if model != "quanta" and name in spec["jaw_drives"] and prim.IsA(UsdPhysics.PrismaticJoint):
                if name == "panda_finger_joint2":
                    prim.RemoveAPI(PhysxSchema.PhysxMimicJointAPI, "rotX")
                drive = UsdPhysics.DriveAPI.Apply(prim, "linear")
                drive.CreateTypeAttr("force")
                drive.CreateStiffnessAttr(2300.)
                drive.CreateDampingAttr(25.)
                drive.CreateMaxForceAttr(12. if model == "franka" else 22.)
        return str(articulations[0])

    def drive_quanta(self, arm, targets):
        q = self.team.quanta.q
        for index in (*arm.joints, *arm.jaw_drives):
            name = arm.dof_names[index]
            value = float(targets[index])
            low, high = q.model.limits[name]
            value = float(np.clip(value, low, high))
            q.target_q[q.indices[name]] = value
            if name in q.gripper_mimics:
                coupling = q.gripper_mimics[name]
                motor = coupling["motor"]
                q.target_q[q.indices[motor]] = -(value + coupling["offset_m"]) / coupling["gearing_m_per_rad"]

    def move_joints(self, arm, target, *, duration):
        start = arm.view.get_dof_positions()[0, arm.joints].cpu().numpy().copy()
        if arm.model == "quanta":
            duration = max(duration, 1.6 * float(np.max(np.abs(target - start))) / .60)
        steps = round(duration / self.clock.get_physics_dt())
        for tick in range(0, steps, 3):
            fraction = min((tick + 3) / steps, 1.)
            fraction = fraction**2 * (3 - 2*fraction)
            command = start + fraction * (target - start)
            arm.targets[0, arm.joints] = arm.torch.as_tensor(
                command, device=arm.targets.device, dtype=arm.targets.dtype,
            )
            arm.command()
            self.team.schedule.advance(min(3, steps - tick))
        settle(self.clock, .50)

    @contextmanager
    def arm(self, simulation, model, cell):
        r = self.team.r1 if model == "r1pro" else None
        contact_arm = ContactArm(simulation, self.articulations[model], model)
        if model == "quanta":
            contact_arm.drive = lambda targets: self.drive_quanta(contact_arm, targets)
        if r is not None:
            r.step(r.base.action("stop"))
            r.robot.control_enabled = False
        before = contact_arm.view.get_dof_positions()[0, contact_arm.joints].cpu().numpy().copy()
        try:
            contact_arm.set_jaws(contact_arm.open_width)
            if model == "quanta":
                q = self.team.quanta.q
                q._lift_only(.38 + cell["height_error"])
            self.move_joints(contact_arm, np.asarray(MODELS[model]["initial"]), duration=2.8)
            if model == "quanta":
                distance = float(cell["dock"][0] - q.measure()["position"][0])
                if distance > .024:
                    q.move_straight(distance, tolerance=.01, max_steps=8500)
                self.motion.quanta_exit_station = cell["ignore"]
            contact_arm.initialize_mount(vertical=True)
            cell["home"] = contact_arm.tcp()[0].copy()
            yield contact_arm
            self.move_joints(contact_arm, before, duration=2.8)
        finally:
            if r is not None:
                r.robot.control_enabled = True
                r.robot.apply_action(r.base.action("stop"))

    def execute(self, job):
        from omni.physics import tensors

        model, action = job.action.split(".")
        cell = self.cells[job.id]
        dock = cell["dock"]
        if model == "quanta":
            q = self.team.quanta.q
            self.motion.navigate_quanta([dock - [.32, 0.]], ignore=cell["ignore"], transit=True)
            q.turn_to_yaw(0., yaw_tolerance=.017, max_steps=6500)
        elif model == "r1pro":
            self.motion.navigate_r1([dock], ignore=cell["ignore"], dock=True)
            self.motion.r1_exit_station = cell["ignore"]
        simulation = tensors.create_simulation_view("torch")
        simulation.set_subspace_roots("/")
        trace = self.team.output / f"contact_{job.id}"
        trace.mkdir()
        operation = push_rope if action == "push_rope" else fasten_screw
        with self.arm(simulation, model, cell) as arm:
            result = operation(self.clock, arm, simulation, cell, trace, False)
        result.update(robot=model, task=action, object_id=cell["name"], trace_path=str(trace / "trace.npz"),
                      runtime_workpiece_pose_writes=0)
        write_json(trace / "result.json", result)
        return result
