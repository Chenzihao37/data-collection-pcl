"""Opt-in R1Pro controls on A42's original World, measured clock and recorder."""
from __future__ import annotations

from contextlib import ExitStack
from dataclasses import asdict
import fcntl
import json
import math
from pathlib import Path
import sys

import numpy as np

from a42_workflow import apply_receipt, initial_context
from composable_scheduler import PIPERGO2, central_state
from pre_assembly_geometry import inactive_deck_collider
from r1pro_scene_geometry import ASSET, CONFIG, ROOT, link_hulls, load_certificate
from rsi_execution import Action, Observation, Receipt, SkillExecutor
from rsi_memory import ExperienceMemory, TRAY_CLASS, atomic_write, encode
from rsi_scene import ASSEMBLY, CART, DOG, FINISHED, R1, WORKCELL, INITIAL, INSPECTION_SKILLS, TRAY_GRASP_TASKS, certified_standby, STATION_SERVICE_AREAS
from rsi_scheduler import ModelPolicy, RSIScheduler

ROBOT = '/World/R1Pro'
SIDES = ('left', 'right')
FINGERS = tuple(f'{s}_gripper_finger_joint{i}' for s in SIDES for i in (1,2))


def blend(t):
    return t**3 * (10 + t*(-15 + 6*t))


def classify_grasp(lift, shift, cart_drift, finger_impulses, hand_rise, parts_intact, span, opening):
    """A missed approach, disturbed load or stalled lift is not aperture/slip evidence."""
    values = [lift,shift,cart_drift,span,opening,*finger_impulses,*hand_rise]
    if not np.isfinite(values).all():
        raise ValueError('Nonfinite grasp audit')
    if lift >= .03:
        return 'passed', None, False
    undisturbed = shift <= .005 and cart_drift <= .003 and parts_intact
    if not undisturbed:
        return 'failed', 'tray_or_cart_disturbed', False
    if min(finger_impulses) <= 0 or min(hand_rise) < .09 or span <= opening:
        return 'failed', 'grasp_contact_or_lift_command_unverified', False
    return 'failed', 'tray_grasp_lift_failed_jaw_aperture_and_slip', True


def prepare_r1pro(host):
    """Author only in the run stage before its single reset."""
    import yaml
    from pxr import Gf, PhysxSchema, Usd, UsdGeom, UsdPhysics
    from isaacsim.core.prims import Articulation
    from carrier import matrix_quaternion
    from transport_contacts import TransportContacts
    cert = load_certificate()
    x,y,yaw = cert['r1pro_standby_xy_yaw']
    origin = Gf.Vec3d(x,y,cert['base_z_m'])
    root = UsdGeom.Xform.Define(host.stage,ROBOT)
    root.GetPrim().GetReferences().AddReference(str(ASSET))
    xf = UsdGeom.Xformable(root)
    xf.ClearXformOpOrder()
    xf.AddTranslateOp().Set(origin)
    xf.AddRotateZOp().Set(math.degrees(yaw))
    config = yaml.safe_load(CONFIG.read_bytes())
    for link, other in config['disabled_collision_pairs']:
        first, second = (host.stage.GetPrimAtPath(ROBOT+'/'+n) for n in (link,other))
        if not first or not second:
            raise ValueError('Unknown link in R1Pro collision exclusions')
        UsdPhysics.FilteredPairsAPI.Apply(first).CreateFilteredPairsRel().AddTarget(second.GetPath())
    anchor = UsdPhysics.FixedJoint.Define(host.stage,ROBOT+'/world_anchor')
    anchor.CreateBody1Rel().SetTargets([ROBOT+'/base_footprint_x'])
    anchor.CreateLocalPos0Attr(Gf.Vec3f(*origin))
    anchor.CreateLocalRot0Attr(Gf.Quatf(math.cos(yaw/2),0,0,math.sin(yaw/2)))
    for prim in Usd.PrimRange(root.GetPrim()):
        name = prim.GetName()
        if name.startswith('base_footprint_') and prim.HasAPI(UsdPhysics.RigidBodyAPI):
            # The six virtual coordinates have no collision shapes or usable
            # inertias in the source asset. Condition the numerical base chain.
            mass = UsdPhysics.MassAPI.Apply(prim)
            mass.CreateMassAttr(3.)
            mass.CreateDiagonalInertiaAttr(Gf.Vec3f(.3))
        if prim.HasAPI(UsdPhysics.ArticulationRootAPI):
            solver = PhysxSchema.PhysxArticulationAPI.Apply(prim)
            solver.CreateSolverPositionIterationCountAttr(32)
            solver.CreateSolverVelocityIterationCountAttr(8)
        angular = prim.IsA(UsdPhysics.RevoluteJoint)
        if not angular and not prim.IsA(UsdPhysics.PrismaticJoint):
            continue
        joint = UsdPhysics.RevoluteJoint(prim) if angular else UsdPhysics.PrismaticJoint(prim)
        if name in ('base_footprint_z_joint','base_footprint_rx_joint','base_footprint_ry_joint'):
            # The real holonomic platform has planar X, Y, yaw mobility.
            joint.CreateLowerLimitAttr(0.)
            joint.CreateUpperLimitAttr(0.)
        if name.startswith('base_footprint'):
            stiffness, damping, effort = 40000., 3400., 30000.
        elif name.startswith('torso_'):
            stiffness, damping, effort = 9000., 450., 1200.
        elif 'finger' in name:
            stiffness, damping, effort = 800., 20., 30.
        else:
            stiffness, damping, effort = 1200., 55., 150.
        unit = math.pi/180 if angular else 1.
        drive = UsdPhysics.DriveAPI.Apply(prim,'angular' if angular else 'linear')
        drive.CreateTypeAttr('force')
        drive.CreateStiffnessAttr(stiffness*unit)
        drive.CreateDampingAttr(damping*unit)
        rated = drive.GetMaxForceAttr().Get()
        drive.CreateMaxForceAttr(effort if name.startswith('base_footprint') or rated is None else min(effort,rated))
        drive.CreateTargetPositionAttr(0.)
    host.r1_view = host.runtime.world.scene.add(Articulation(
        prim_paths_expr=ROBOT+'/base_footprint_x',name='r1pro',reset_xform_properties=False))
    host.r1_contacts = TransportContacts(host, root=ROBOT, report_key='r1pro_contacts')
    host.r1_certificate = cert

    # Give the actual cart chassis a supporting collider at the measured deck top.
    # Both the collider and fixture-to-board restraint are enabled only during the
    # free-body test. There is no constraint from the board to the cart or robot.
    tray, scene = host.carrier, host.payload
    base = host.runtime.robots['zm_robot'].path+'/base_link'
    deck = UsdGeom.Cube.Define(host.stage,base+'/RSIDeckContact')
    lo,hi = scene.deck_bounds
    local = scene.deck_local.copy()
    centre = (lo+hi)/2
    # The original board registers 2 mm above the decorative deck. Seat
    # the free body at that same height without moving its resting target.
    centre[2] += .002
    local[:3,3] += local[:3,:3] @ centre
    deck.CreateSizeAttr(1.)
    deck.AddTranslateOp().Set(Gf.Vec3d(*local[:3,3]))
    q = matrix_quaternion(local)
    deck.AddOrientOp().Set(Gf.Quatf(float(q[0]),Gf.Vec3f(*q[1:])))
    deck.AddScaleOp().Set(Gf.Vec3f(*(hi-lo)))
    deck.MakeInvisible()
    host.r1_deck = UsdPhysics.CollisionAPI.Apply(deck.GetPrim()).CreateCollisionEnabledAttr(False)
    host.r1_deck_path = str(deck.GetPath())
    PhysxSchema.PhysxCollisionAPI.Apply(deck.GetPrim()).CreateRestOffsetAttr(0.)
    joint = UsdPhysics.FixedJoint.Define(host.stage,'/World/T1Task/RSIFixtureMount')
    joint.CreateJointEnabledAttr(False)
    joint.CreateExcludeFromArticulationAttr(True)
    joint.CreateBody0Rel().SetTargets([tray.native['optical_board'].prim_path])
    joint.CreateBody1Rel().SetTargets([tray.native['fabrica_fixture'].prim_path])
    rel = np.linalg.inv(tray.targets['optical_board']) @ tray.targets['fabrica_fixture']
    joint.CreateLocalPos0Attr(Gf.Vec3f(*rel[:3,3]))
    q = matrix_quaternion(rel)
    joint.CreateLocalRot0Attr(Gf.Quatf(float(q[0]),Gf.Vec3f(*q[1:])))
    host.r1_fixture = joint.GetJointEnabledAttr()
    host.report['r1pro_native'] = dict(root=ROBOT, hz=240, asset=str(ASSET),
        standby=cert['r1pro_standby_xy_yaw'], attempt=cert['r1pro_attempt_xy_yaw'],
        filtered_pairs=config['disabled_collision_pairs'], skills=[])


def create_recorder(host, recorder_class, output):
    """Use the stock actor binding/pose stream, including its very first sample."""
    from physics_recording import PhysicsRecorder
    from unittest.mock import patch
    extras = host.fleet.extra_recording_actors
    actors = [(R1, ROBOT, host.r1_view)]
    has_pipergo2 = hasattr(host, "pipergo2_view")
    if has_pipergo2:
        from pipergo2_scene_geometry import DEBRIS_ROOT, PIPERGO2_ROOT
        actors.extend([(PIPERGO2, PIPERGO2_ROOT, host.pipergo2_view),
                       ("pipergo2_debris", DEBRIS_ROOT, host.pipergo2_debris_view)])
    original = PhysicsRecorder.__init__
    def init_recorder(recorder, *args, **kwargs):
        if host.report.get("r1pro_rsi", {}).get("central_demo"):
            kwargs["stride"] = 12
        elif not has_pipergo2 and host.report["trajectory_revision"]["through_action"] in (2, 4, 12):
            kwargs["stride"] = 1
        original(recorder,*args,**kwargs)
    with patch.object(host.fleet,'extra_recording_actors',
                      lambda: [*extras(), *actors]), patch.object(PhysicsRecorder,'__init__',init_recorder):
        return recorder_class(host,host.payload,output)


class NativeR1ProExecutor(SkillExecutor):
    service_areas = STATION_SERVICE_AREAS
    enable_pipergo2 = False

    def __init__(self, flow, operations, clearance_stream):
        self.clearance_stream = clearance_stream
        self.flow, self.host, self.clock = flow, flow.host, flow.r
        self.enable_pipergo2 = bool(flow.report.get("r1pro_rsi", {}).get("enable_pipergo2"))
        self.central_demo = bool(flow.report.get("r1pro_rsi", {}).get("central_demo"))
        self.view = self.host.r1_view
        self.post_audit = None
        self.ops = operations
        self.cert = self.host.r1_certificate
        self.scene = initial_context()['scene_state']
        self.names = list(self.view.dof_names)
        self.links = list(self.view.body_names)
        self.q = np.zeros(len(self.names), dtype=np.float32)
        self.status = 'idle'
        self.zone = certified_standby(self.cert)['zone']
        self.stats = self.host.report['r1pro_native']
        self.stats['dof_names'] = self.names
        self.stats['body_paths'] = list(map(str,self.view._physics_view.link_paths[0]))
        self.stats.update(maximum_standby_drift_m=0., clearance_trace='r1pro_clearance.jsonl')
        self.hulls = link_hulls(self.host.stage,self.host.stage.GetPrimAtPath(ROBOT))
        self.obstacles = flow.host.transport_geometry_guard07
        self.minimum = {}
        self.active = None
        self.inspection = None
        self.free = False
        self.dock_gains = None
        self.grasp_audit = {}
        self.task_contacts = False
        self.gravity_feedforward = False
        if self.central_demo:
            # The transport monitor normally publishes its first sample at tick 12.
            # Seed the shared FCL objects from the reset poses for the tick-zero audits.
            import fcl
            graph = self.obstacles
            poses = flow.guard.monitor.current_poses()
            for i, row in enumerate(graph["rows"]):
                body = row["body"]
                pose = np.asarray(poses.get(body, graph["rests"][body]))
                graph["shapes"][i].setTransform(fcl.Transform(pose[:3, :3], pose[:3, 3]))
                graph["boxes"][i] = graph["bounds"](row, pose)
        self._install_audit()
        self._audit()
        self.clock.register_after_step('r1pro_measured_clearance',self._audit)
        if self.enable_pipergo2:
            from pipergo2_native import PiperGo2Audit
            self.service_areas = {**STATION_SERVICE_AREAS, PIPERGO2: ("inbound",)}
            self.scene["corridor_debris_cleared"] = False
            if self.central_demo:
                self.scene.update(central_state())
                self.central_patrollers = tuple(actor for actor, routes in self.host.pipergo2_cert["central_patrollers"].items()
                                                if routes["passed"] and routes["discovery"]["passed"]
                                                and routes["verification"]["passed"])
                for actor in self.central_patrollers:
                    areas = self.service_areas.get(actor, ("inbound", "workcell", "receiving"))
                    self.service_areas[actor] = (*areas, "central_corridor")
                self.discovery_hold = None
            self.pipergo2_active = None
            self.pipergo2_audit = self.host.pipergo2_audit = PiperGo2Audit(self)
            self.pipergo2_audit.step()
            self.clock.register_after_step("pipergo2_measured_clearance", self.pipergo2_audit.step)

    @property
    def step(self):
        return self.clock.budget.steps

    def transforms(self):
        from scipy.spatial.transform import Rotation
        poses = np.asarray(self.view._physics_view.get_link_transforms())[0]
        m = np.broadcast_to(np.eye(4),(len(poses),4,4)).copy()
        m[:,:3,:3] = Rotation.from_quat(poses[:,3:]).as_matrix()
        m[:,:3,3] = poses[:,:3]
        return m

    def _install_audit(self):
        import fcl
        from screen_single_robot_noreverse import mesh_shape
        self.r1_shapes = {}
        for name,(pts,faces,_) in self.hulls.items():
            self.r1_shapes[name] = fcl.CollisionObject(mesh_shape(pts,faces))
        ground = set(self.flow.cert['input_geometry']['support_surfaces'])
        self.fixed_ids = np.array([i for i,r in enumerate(self.obstacles['rows'])
            if r['prim'] not in ground and not r['prim'].startswith(ROBOT+'/')],dtype=int)
        self.stats.update(fcl_samples=0, maximum_external_penetration_m=0.)

    def _audit(self):
        import fcl
        if self.step%12:
            return
        poses = self.transforms()
        if self.status in ('idle','retreated'):
            delta = np.linalg.norm(poses[self.links.index('base_link'),:2,3] - self.cert['r1pro_standby_xy_yaw'][:2])
            self.stats['maximum_standby_drift_m'] = max(self.stats['maximum_standby_drift_m'],float(delta))
            if delta > .012:
                raise RuntimeError('R1Pro left the standby bay')
        boxes = self.obstacles['boxes'][self.fixed_ids]
        closest = .10
        floor_height = math.inf
        for name, shape in self.r1_shapes.items():
            m = poses[self.links.index(name)]
            pts = self.hulls[name][0] @ m[:3,:3].T+m[:3,3]
            floor_height = min(floor_height,float(np.min(pts[:,2])))
            gap = np.maximum(np.maximum(pts.min(0)-boxes[:,1],boxes[:,0]-pts.max(0)),0.)
            near = self.fixed_ids[np.max(gap,axis=1)<=closest]
            if len(near):
                shape.setTransform(fcl.Transform(m[:3,:3],m[:3,3]))
            for i in near:
                obj = self.obstacles['rows'][i]
                if inactive_deck_collider(self.host, obj):
                    continue
                if self.task_contacts and 'gripper_finger' in name and obj['object']=='optical_board':
                    continue
                obstacle = self.obstacles['shapes'][i]
                distance = float(fcl.distance(shape,obstacle))
                if not np.isfinite(distance):
                    raise RuntimeError('Invalid native clearance measurement')
                if distance <= 0:
                    result = fcl.CollisionResult()
                    fcl.collide(shape,obstacle,fcl.CollisionRequest(num_max_contacts=8,enable_contact=True),result)
                    depth = max((abs(float(c.penetration_depth)) for c in result.contacts),default=0.)
                    self.stats['maximum_external_penetration_m'] = max(self.stats['maximum_external_penetration_m'],depth)
                    self.stats['collision'] = dict(step=self.step,link=name,obstacle=obj['prim'],distance_m=distance)
                    raise RuntimeError('R1Pro external geometry intersection: '+str(self.stats['collision']))
                closest = min(closest,distance)
        if self.inspection is not None:
            self._audit_inspection(closest)
        phase = self.active or 'standby'
        self.stats['minimum_floor_gap_m'] = min(self.stats.get('minimum_floor_gap_m',floor_height),floor_height)
        self.clearance_stream.write(encode(dict(physics_step=self.step, phase=phase, floor_gap_m=floor_height,
            external_clearance_lower_bound_m=closest)).decode()+'\n')
        if floor_height < 0:
            raise RuntimeError(f'R1Pro floor penetration at step {self.step}: {floor_height} m')
        self.minimum[phase] = min(self.minimum.get(phase,.1),closest)
        self.stats.update(fcl_samples=self.stats['fcl_samples']+1, minimum_clearance_m_capped_at_0_10=self.minimum)
        if phase in ('r1pro_approach_dock','r1pro_retreat_base') and closest < .06:
            raise RuntimeError('R1Pro transit clearance below 60 mm')

    def observe(self):
        r1 = self.transforms()[self.links.index('base_link')]
        poses = {R1:dict(position_xy=r1[:2,3].tolist(),status=self.status,zone=self.zone)}
        for agent,role in ((ASSEMBLY,'assembly'),(FINISHED,'finished')):
            poses[agent] = dict(position_xy=self.flow.fleet.robots[role].measure()['position'][:2].tolist())
        for agent,role in ((CART,'zm_robot'),(DOG,'aliengo')):
            poses[agent] = dict(position_xy=self.clock.measure(role)[0][:2].tolist())
        poses[WORKCELL] = dict(position_xy=list(INITIAL[WORKCELL][2]), zone='workcell', status='idle')
        if self.enable_pipergo2:
            ctrl = self.host.pipergo2_ctrl
            base = np.asarray(self.host.pipergo2_view._physics_view.get_link_transforms())[0, ctrl.links["base"]]
            zone = "southeast_outer_bay" if ctrl.in_standby else (
                "debris_zone" if self.pipergo2_active in ("pipergo2_clear_debris", "pipergo2_clear_central_beams") else "inspection_lane")
            poses[PIPERGO2] = dict(position_xy=base[:2].tolist(), zone=zone,
                                  status="busy" if self.pipergo2_active else "idle")
        patrol = self.flow.report.get('opening_inspection',{})
        if patrol.get('checkpoint_reached') and patrol.get('agent_id') != PIPERGO2 and self.scene['cart_location']=='origin':
            poses[CART]['zone'] = 'inspection_checkpoint'
        owner = {'zmrobo':'cart', 'assembly_support':'work', 'finished':'receiving_stand'}
        if self.flow.tray.owner == 'quanta_x1':
            holder, = self.flow.fleet.check_holder()
            owner['quanta_x1'] = {'assembly':'assembly_quanta', 'finished':'receiver_quanta'}[holder]
        return Observation(self.step, dict(self.scene,tray_owner=owner[self.flow.tray.owner]), poses)

    def _command(self, target):
        self.q = np.asarray(target,dtype=np.float32)
        if getattr(self,'gravity_feedforward',False):
            # Counter the arm/torso weights at the current measured configuration.
            # Grip, payload and base forces remain entirely contact-driven.
            gravity = np.asarray(self.view._physics_view.get_gravity_compensation_forces())[0,-len(self.names):]
            torques = np.zeros_like(self.q)
            torques[self.reach_dofs] = gravity[self.reach_dofs]
            self.view.set_joint_efforts(torques[None,:])
        self.view.set_joint_position_targets(self.q[None,:])
        self.clock.step()

    def _move(self, updates, ticks):
        start = self.q.copy()
        target = start.copy()
        for name,value in updates.items():
            target[self.names.index(name)] = value
        for i in range(1,ticks+1):
            self._command(start+blend(i/ticks)*(target-start))

    def _base(self, dest, ticks=960):
        x,y,yaw = self.cert['r1pro_standby_xy_yaw']
        dx,dy = dest[0]-x,dest[1]-y
        updates = dict(base_footprint_x_joint=math.cos(yaw)*dx+math.sin(yaw)*dy,
                       base_footprint_y_joint=-math.sin(yaw)*dx+math.cos(yaw)*dy,
                       base_footprint_rz_joint=dest[2]-yaw)
        self._move(updates,ticks)
        self.clock.step(120)
        m = self.transforms()[self.links.index('base_link')]
        err = float(np.linalg.norm(m[:2,3]-dest[:2]))
        angle = abs(math.remainder(math.atan2(m[1,0],m[0,0])-dest[2],2*math.pi))
        if err > .012 or angle > .015:
            raise RuntimeError('Measured R1Pro base missed its certified stance')
        return dict(measured_xy=m[:2,3].tolist(),position_error_m=err,yaw_error_rad=angle)

    def _hands(self):
        return self.transforms()[[self.links.index(s+'_eef_link') for s in SIDES],:3,3]

    def _jaw_openings(self):
        q = self.view.get_joint_positions()[0]
        return {side:float(sum(q[self.names.index(f'{side}_gripper_finger_joint{i}')] for i in (1,2)))
                for side in SIDES}

    def _finger_impulses(self):
        board = self.flow.tray.native['optical_board'].prim_path
        return [sum(pair['sum_impulse_norm'] for key,pair in self.host.r1_contacts.data['pairs'].items()
                    if '/'+side+'_gripper_finger' in key and board in key) for side in SIDES]

    def _reach(self, goal, ticks, *, stop_at_contact=False):
        """Damped least-squares feedback from native link Jacobians, in world metres."""
        hands = [self.links.index(s+'_eef_link') for s in SIDES]
        controlled = [i for i,name in enumerate(self.names) if name.startswith(('torso_joint','left_arm_joint','right_arm_joint'))]
        limits = np.asarray(self.view.get_dof_limits())[0,controlled,:]
        start = self._hands()
        initial = self._finger_impulses() if stop_at_contact else ()
        for i in range(ticks+120):
            if stop_at_contact and all(value > old for value,old in zip(self._finger_impulses(),initial)):
                # Hold the measured configuration on bilateral touch. Continuing
                # to servo a Cartesian target inside the board overloads its cart.
                self.q[controlled] = np.asarray(self.view.get_joint_positions())[0,controlled]
                break
            if i%4==0:
                desired = start + blend(min(1.,(i+1)/ticks))*(goal-start)
                jac = np.asarray(self.view.get_jacobians())[0]
                offset = len(self.links)-jac.shape[0]
                # PhysX prepends six generalized velocities for a floating
                # articulation even when an external fixed joint anchors it.
                columns = np.array(controlled) + jac.shape[-1] - len(self.names)
                j = jac[np.array(hands)-offset,:3,:][:,:,columns].reshape(6,-1)
                delta = (desired-self._hands()).reshape(-1)
                dq = j.T@np.linalg.solve(j@j.T+.002*np.eye(6),delta)
                measured = np.asarray(self.view.get_joint_positions())[0,controlled]
                self.q[controlled] = np.clip(measured+np.clip(dq,-.025,.025),limits[:,0],limits[:,1])
            self._command(self.q)
        return self._hands()

    def preparation_skills(self, task, agent_id):
        return ('r1pro_approach_dock','r1pro_attempt_grasp_tray') if agent_id == R1 and task.key in TRAY_GRASP_TASKS else ()

    def _engage_dock_brake(self):
        """Hold the four powered hubs at their measured angles during the parked handoff."""
        cart = self.clock.robots['zm_robot']
        if self.flow.audit.anchor is None or cart.command_mode != 'zero':
            raise RuntimeError('Cart must be docked with zero wheel commands before brake engagement')
        view = cart.native._articulation_view
        wheels = cart.wheel_indices
        stiffness,damping = view.get_gains()
        self.dock_gains = (stiffness.copy(),damping.copy())
        positions = view.get_joint_positions()[:,wheels].copy()
        # Passive rollers and the floating chassis remain unconstrained. The
        # existing cart controller continues issuing zero wheel velocities.
        view.set_joint_position_targets(positions,joint_indices=wheels)
        stiffness[:,wheels] = 6000.
        view.set_gains(stiffness,damping)
        self.stats['dock_brake'] = dict(engaged_at=self.step, hub_angles_rad=positions[0].tolist(),
            stiffness_Nm_per_rad=6000., passive_rollers_braked=False, chassis_constraint=False)

    def release_dock_brake(self):
        if self.dock_gains is not None:
            self.clock.robots['zm_robot'].native._articulation_view.set_gains(*self.dock_gains)
            self.stats['dock_brake']['released_at'] = self.step
            self.dock_gains = None

    def _free_board(self, enable):
        from pxr import UsdPhysics
        tray = self.flow.tray
        if enable:
            self.host.r1_deck.Set(True)
            self.original_drive = self.clock._before['a42_carrier_kinematic_supports']
            self.clock._before['a42_carrier_kinematic_supports'] = lambda: None
        self.host.r1_fixture.Set(enable)
        for body in tray.native.values():
            prim = self.host.stage.GetPrimAtPath(body.prim_path)
            UsdPhysics.RigidBodyAPI(prim).GetKinematicEnabledAttr().Set(not enable)
        if not enable:
            from single_robot_setup import measured_carrier
            measured = measured_carrier(tray)
            from task_scene import pose_error
            self.stats['post_attempt_tray_registration'] = pose_error(measured,self.flow.scene.cart_target())
            tray.cart_relative = np.linalg.inv(self.flow.scene.cart_pose()) @ measured
            tray.set_pose(measured)
            self.clock._before['a42_carrier_kinematic_supports'] = self.original_drive
            self.host.r1_deck.Set(False)
        self.free = enable

    def _grasp(self, start):
        from task_scene import pose_from_wxyz
        tray = self.flow.tray
        board = tray.native['optical_board']
        board_pose = lambda: pose_from_wxyz(*board.get_world_pose())
        self.reach_dofs = [i for i,name in enumerate(self.names) if name.startswith(('torso_joint','left_arm_joint','right_arm_joint'))]
        self.gravity_feedforward = True
        self._engage_dock_brake()
        before = board_pose()
        self.board_before_attempt = before.copy()
        vertices = self.flow.scene.board_vertices @ before[:3,:3].T + before[:3,3]
        lo,hi = vertices.min(0),vertices.max(0)
        east = self.cert['r1pro_attempt_xy_yaw'][0] > before[0,3]
        edge = hi[0] if east else lo[0]
        hands = self._hands()
        # Aim at two points just inside the near rim. Each hand's fingers straddle
        # the surface. The sign is determined from the actual left/right ordering.
        goal = np.array([[edge+(-.015 if east else .015), np.clip(p[1],lo[1]+.075,hi[1]-.075),hi[2]]
                         for p in hands])
        self._move(dict.fromkeys(FINGERS,.05),120)
        self._reach(goal+[0,0,.10],480)
        open_jaws = self._jaw_openings()
        self._free_board(True)
        self.task_contacts = True
        cart = self.clock.measure('zm_robot')[0][:2].copy()
        audit = self.grasp_audit = dict(lift=0.,shift=0.,cart=0.,cart_speed=0.)
        def measure():
            delta = board_pose()[:3,3]-before[:3,3]
            audit['lift'] = max(audit['lift'],float(delta[2]))
            audit['shift'] = max(audit['shift'],float(np.linalg.norm(delta[:2])))
            position,_,velocity = self.clock.measure('zm_robot')
            audit['cart'] = max(audit['cart'],float(np.linalg.norm(position[:2]-cart)))
            audit['cart_speed'] = max(audit['cart_speed'],float(np.linalg.norm(velocity[:2])))
        self.clock.register_after_step('r1pro_free_tray_audit',measure)
        try:
            self._reach(goal,360,stop_at_contact=True)
            self._move(dict.fromkeys(FINGERS,0.),180)
            closed_jaws = self._jaw_openings()
            closed = self._hands()
            self._reach(closed+[0,0,.12],480)
            self._move({},240)
            rise = (self._hands()-closed)[:,2].tolist()
            self.flow.check_parts_on_board()
            impulses = self._finger_impulses()
            span = float(hi[1]-lo[1])
            status,code,retry = classify_grasp(audit['lift'],audit['shift'],audit['cart'],impulses,rise,True,span,.10)
            feedback = dict(operation='tray_grasp',object_class=TRAY_CLASS,measured_tray_lift_m=audit['lift'],
                tray_shift_xy_m=audit['shift'],cart_drift_m=audit['cart'],peak_cart_speed_m_s=audit['cart_speed'],max_jaw_opening_m=.10,tray_span_m=span,
                tray_undisturbed=audit['shift']<=.005 and audit['lift']<.03 and audit['cart']<=.003,
                board_local_dimensions_m=np.ptp(self.flow.scene.board_vertices,axis=0).tolist(),
                measured_open_jaws_m=open_jaws,measured_closed_jaws_m=closed_jaws,
                finger_board_impulse_Ns=impulses, commanded_lift_m=.12,measured_hand_rise_m=rise,
                beam_integrity_verified=True,board_kinematic_during_attempt=False)
            return Receipt(self.active,R1,status,start,self.step,'native_physx_240hz',feedback,
                           code,'根据实测接触、夹口及提升位移检查取盘失败。' if code else None,retry_safe=retry)
        finally:
            self.clock._after.pop('r1pro_free_tray_audit')

    def execute_preparation(self, skill, task, agent_id):
        start = self.step
        self.active = skill
        self.status = 'busy'
        self.flow.focus('manipulation',skill,actor=ROBOT,props=[self.flow.tray.path])
        try:
            if skill == 'r1pro_approach_dock':
                data = self._base(self.cert['r1pro_attempt_xy_yaw'])
                self.zone = 'inbound_dock'
                receipt = Receipt(skill,R1,'passed',start,self.step,'native_physx_240hz',data)
            else:
                receipt = self._grasp(start)
        except RuntimeError as exc:
            if getattr(self.clock,'_fault',None) is None:
                raise
            feedback = dict(native_guard=str(exc),tray_undisturbed=False)
            if skill == 'r1pro_attempt_grasp_tray':
                feedback.update(operation='tray_grasp',object_class=TRAY_CLASS,last_completed_measurement=self.grasp_audit)
            receipt = Receipt(skill,R1,'failed',start,self.step,'native_physx_240hz',feedback,
                              'native_physics_guard_stopped_execution','共享物理时钟已由实测保护门停止。')
        self.stats['skills'].append(asdict(receipt))
        return receipt

    def recover(self, failure):
        if failure.measured_feedback.get("operation") == "corridor_inspection":
            return
        start = self.step
        self.active = 'r1pro_retreat_standby'
        if getattr(self.clock,'_fault',None) is not None:
            receipt = Receipt(self.active,R1,'failed',start,start,'native_physx_240hz',dict(cleared_pickup_aisle=False),
                              'retreat_unavailable_after_physics_guard','共享时钟已停机，未确认清空通道。')
            self.stats['skills'].append(asdict(receipt))
            yield receipt
            return
        self.flow.focus('navigation',self.active,actor=ROBOT)
        self._move(dict.fromkeys(FINGERS,.05),120)
        if self.free and failure.retry_safe:
            board = self.flow.tray.native['optical_board']
            p,_ = board.get_world_pose()
            if np.linalg.norm(p[:2]-self.board_before_attempt[:2,3]) > .005 or abs(p[2]-self.board_before_attempt[2,3]) >= .03:
                raise RuntimeError('Tray left its support during R1Pro withdrawal')
            self.flow.check_parts_on_board()
            self._free_board(False)
        if failure.measured_feedback.get('operation') == 'tray_grasp':
            toward_base = self.transforms()[self.links.index('base_link'),:2,3] - self._hands()[:,:2].mean(axis=0)
            toward_base /= np.linalg.norm(toward_base)
            self._reach(self._hands()+np.r_[.18*toward_base,.055],360)
        joints = {n:0. for n in self.names if n not in FINGERS and not n.startswith('base_footprint')}
        self._move(joints,720)
        self._move(dict.fromkeys(FINGERS,0.),120)
        self.gravity_feedforward = False
        self.view.set_joint_efforts(np.zeros_like(self.q)[None,:])
        self.task_contacts = False
        self.active = 'r1pro_retreat_base'
        data = self._base(self.cert['r1pro_standby_xy_yaw'])
        self.status, self.zone, self.active = 'retreated','inbound_standby',None
        # Transform the certified tucked hull by measured links; bound the clearance
        # loss by the largest displacement of any vertex from its certified stance.
        from screen_single_robot_noreverse import se2
        stance = se2(*self.cert['r1pro_standby_xy_yaw'])
        stance[2,3] = self.cert['base_z_m']
        poses = self.transforms()
        delta = 0.
        for name,(pts,_,rest) in self.hulls.items():
            local = np.linalg.inv(stance) @ rest
            err = poses[self.links.index(name)] - stance @ local
            delta = max(delta,float(np.linalg.norm(pts@err[:3,:3].T+err[:3,3],axis=1).max()))
        clearance = self.cert['corridor_clearance_m']-delta
        if clearance < .08:
            raise RuntimeError('Measured retreat has not cleared the certified corridor')
        data.update(distance_from_pickup_corridor_m=clearance,cleared_pickup_aisle=True)
        result = Receipt('r1pro_retreat_standby',R1,'passed',start,self.step,'native_physx_240hz',data)
        self.stats['skills'].append(asdict(result))
        yield result

    def _audit_inspection(self, r1_clearance):
        import fcl
        audit = self.inspection
        for role in audit['parked_xy']:
            xy = self.clock.measure(role)[0][:2]
            delta = float(np.linalg.norm(xy - audit['parked_xy'][role]))
            audit['parked_drift_m'][role] = max(audit['parked_drift_m'][role],delta)
            if delta > .025:
                raise RuntimeError(f'Parked {role} moved during corridor inspection')
        clearance = r1_clearance
        if audit['agent_id'] in (ASSEMBLY,CART):
            graph = self.obstacles
            actor, fixed = self.inspection_indices
            boxes = graph['boxes']
            a,b = boxes[actor], boxes[fixed]
            gap = np.maximum(np.maximum(a[:,None,0]-b[:,1], b[:,0]-a[:,None,1]),0.)
            for l,r in zip(*np.where(np.sum(gap*gap,axis=2) <= .10**2)):
                i,j = actor[l],fixed[r]
                if not inactive_deck_collider(self.host,graph['rows'][i],graph['rows'][j]):
                    d = float(fcl.distance(graph['shapes'][i],graph['shapes'][j]))
                    if not np.isfinite(d):
                        raise RuntimeError('Nonfinite assembly patrol clearance')
                    clearance = min(clearance,d)
        audit['fcl_samples'] += 1
        audit['minimum_clearance_m'] = min(audit['minimum_clearance_m'],clearance)
        if clearance < .08:
            raise RuntimeError(f'Opening patrol clearance fell below 80 mm at step {self.step}: {clearance}')

    def _park_inspection_dog(self):
        # A stance controller can apply support impulses even when its torso is
        # stationary. Measure actual displacement over 100 ms before sleeping.
        self.clock.stop('aliengo',hold_position=True)
        for _ in range(45):
            start,q0,_ = self.clock.measure('aliengo')
            self.clock.step(24)
            end,q1,velocity = self.clock.measure('aliengo')
            q0,q1 = q0/np.linalg.norm(q0),q1/np.linalg.norm(q1)
            diff = sorted((np.linalg.norm(q1-q0),np.linalg.norm(q1+q0)))
            window = dict(ticks=24,translation_m=float(np.linalg.norm(end-start)),
                          rotation_rad=float(4*math.atan2(*diff)))
            if window['translation_m'] <= .001 and window['rotation_rad'] <= .002 and np.linalg.norm(velocity[:2]) < .015:
                self.flow.audit.enter_parking('aliengo',settle_window=window)
                return
        raise RuntimeError('Aliengo did not settle into its opening standby')

    def execute_debris_clearing(self, agent_id):
        if getattr(self, "central_demo", False) or not self.enable_pipergo2 or agent_id != PIPERGO2 or self.scene["corridor_debris_cleared"]:
            raise ValueError("Invalid debris clearing assignment")
        from pipergo2_native import execute_debris_clearing
        return execute_debris_clearing(self)

    def archive_parking(self, key):
        records = self.host.report["native_parking"]
        entry = records.pop(key)
        entry.update(commanded_wake_step=entry.get("commanded_wake_step", self.step), drives_restored=True)
        self.host.report.setdefault("central_parking_history", []).append(dict(role=key, **entry))

    def central_standby(self, ticks):
        """Keep every physics/control/audit hook installed across the handoff."""
        from pipergo2_native import _standby
        if (not self.central_demo or self.scene["corridor_access_owner"] is not None
                or self.pipergo2_active or self.active or self.flow.audit.cart_lock is None
                or not self.discovery_hold or not self.host.pipergo2_ctrl.in_standby):
            raise RuntimeError("Central handoff requires measured standby")
        start = self.step
        native = self.host.report["pipergo2_native"]
        for actor in self.central_patrollers:
            _standby(self, actor)
        self.clock.step(ticks)
        for actor in self.central_patrollers:
            _standby(self, actor)
        delta = int(self.clock.world.current_time_step_index) - native["initial_step_index"]
        if (self.step != start + ticks or delta != self.step or native["fcl_samples"] != self.step + 1
                or native["control"]["control_calls"] != self.step):
            raise RuntimeError("Incomplete 240 Hz standby coverage")
        self.host.report.setdefault("central_holds", []).append(dict(start=start, end=self.step,
            control_calls=native["control"]["control_calls"], fcl_samples=native["fcl_samples"]))

    def execute_central_discovery_patrol(self, agent_id):
        from pipergo2_native import execute_central_discovery_patrol
        if (not self.central_demo or agent_id not in self.central_patrollers or self.scene["corridor_access_owner"] != agent_id
                or self.scene["corridor_debris_status"] != "unknown"):
            raise ValueError("Invalid central discovery assignment")
        return execute_central_discovery_patrol(self, agent_id)

    def execute_central_beam_clearing(self, agent_id):
        from pipergo2_native import execute_central_beam_clearing
        if (not self.central_demo or agent_id != PIPERGO2 or self.scene["corridor_access_owner"] != PIPERGO2
                or self.scene["corridor_debris_status"] != "detected" or not self.scene["patroller_returned_home"]):
            raise ValueError("Invalid central recovery assignment")
        return execute_central_beam_clearing(self)

    def _patrol(self, agent):
        if self.enable_pipergo2 and agent == PIPERGO2:
            from pipergo2_native import execute_pipergo2_patrol
            return execute_pipergo2_patrol(self)
        from motion_revision import empty_leg
        skill = 'cart_inspect_corridor' if agent == CART else INSPECTION_SKILLS[agent]
        route = self.cert['opening_inspection']['routes'][skill]['waypoints']
        initial = self.step
        self.flow.report['actions'][-1].update(label=skill, assigned_agent=agent)
        audit = dict(agent_id=agent, skill=skill, passed=False, operation='corridor_inspection',
                     physics_step_start=initial, waypoints=[], minimum_clearance_m=.10, fcl_samples=0,
                     parked_xy={k:self.clock.measure(k)[0][:2].tolist() for k in ('zm_robot','aliengo')},
                     parked_drift_m={'aliengo':0.,'zm_robot':0.})
        if agent == CART:
            del audit['parked_xy']['zm_robot']
            del audit['parked_drift_m']['zm_robot']
        self.flow.report['opening_inspection'] = audit
        self.inspection = audit
        self.active = skill
        if agent in (ASSEMBLY,CART):
            if agent == ASSEMBLY:
                q = self.flow.fleet.select('assembly',1)
                groups = {'e2e_logistics:quanta_assembly'}
                prim = q.evidence['prim_path']
            else:
                groups = {'e2e_logistics:zm_robot','owned_cart_display','optical_board','fabrica_fixture',
                          'carrier_hardware',*self.flow.tray.transport_joints}
                prim = self.clock.robots['zm_robot'].path
            rows = self.obstacles['rows']
            self.inspection_indices = (np.array([i for i,r in enumerate(rows) if r['object'] in groups]),
                                       np.array([i for i in self.fixed_ids if rows[i]['object'] not in groups]))
        else:
            self.status = 'busy'
            prim = ROBOT
        self.flow.focus('navigation',skill,actor=prim)
        try:
            self._park_inspection_dog()
            for previous,destination in zip(route,route[1:]):
                length = math.dist(previous[:2],destination[:2])
                if agent == R1:
                    duration = 1.875*max(length/.85,abs(previous[2]-destination[2])/1.6)
                    measured = self._base(destination,max(240,math.ceil(duration*240)))
                elif agent == CART:
                    measured = self._cart_checkpoint(previous,destination,audit)
                else:
                    if length:
                        # In the open aisle turn to the home heading before backing
                        # empty into the alcove, away from the control cabinet.
                        along = np.dot(np.subtract(destination[:2],previous[:2]),
                                       [math.cos(previous[2]),math.sin(previous[2])])
                        if along < 0:
                            delta = q.measure()['position'][:2] - destination[:2]
                            q.retreat(float(np.linalg.norm(delta)), tolerance=.005, stop_margin_m=.002)
                        else:
                            empty_leg(q,destination[:2])
                    q.turn_to_yaw(destination[2],yaw_tolerance=.006)
                    state = q.measure()
                    xy = state['position'][:2].tolist()
                    measured = dict(measured_xy=xy, position_error_m=math.dist(xy,destination[:2]),
                                    yaw_error_rad=abs(math.remainder(state['yaw']-destination[2],2*math.pi)))
                if measured['position_error_m'] > .020 or measured['yaw_error_rad'] > .015:
                    raise RuntimeError(f'Inspector missed its certified waypoint {destination}')
                audit['waypoints'].append(dict(target=destination,physics_step=self.step,**measured))
            if not audit['fcl_samples']:
                raise RuntimeError('No measured patrol clearance coverage')
            audit.update(physics_step_end=self.step,passed=True,returned_home=(agent!=CART))
            self.status='idle'
            return audit
        finally:
            self.inspection=None
            self.active=None

    def _cart_checkpoint(self, origin, destination, patrol):
        from pre_assembly_audit import NorthboundApproach
        audit = self.flow.audit
        self.flow.verify_cart_load()
        dock,controller = audit.dock,audit.approach
        audit.dock = destination[:2]
        audit.approach = NorthboundApproach(audit.dock)
        try:
            nav = self.flow.drive_loaded_cart(origin[:2],destination[:2],1,parking_key="inspection_checkpoint")
            start = self.step
            self.clock.step(360)
            pos,q,_ = self.clock.measure('zm_robot')
            error = math.dist(pos[:2],destination[:2])
            yaw = self.clock.robots['zm_robot'].zm.yaw(q)
            parts = self.flow.check_parts_on_board()
            if self.flow.tray.owner!='zmrobo' or error>.020 or not nav['success']:
                raise RuntimeError('Loaded inspection cart missed its checkpoint or lost its payload')
            patrol.update(checkpoint_reached=True, scan_start_step=start, scan_ticks=self.step-start,
                          tray_owner='cart',part_errors=parts)
            return dict(measured_xy=pos[:2].tolist(),position_error_m=error,
                        yaw_error_rad=abs(math.remainder(yaw-destination[2],2*math.pi)))
        finally:
            audit.dock,audit.approach = dock,controller

    def _review_inspection(self, spec):
        patrol = self.flow.report['opening_inspection']
        poses = self.host.task.get_tracked_object_states()
        finite = all(np.isfinite(v['position']).all() for v in poses.values())
        return dict(observation_source='simulation_state',action_id=spec['id'],physics_step=self.step,
                    assembly_executed=False, checks=dict(
            native_inventory_and_owner=dict(passed=sorted(self.flow.tray.parts)==[0,1,2,3,6] and
                self.flow.tray.owner=='zmrobo', measured=self.flow.tray.owner,criterion='Original cart-loaded inventory'),
            native_object_poses_recorded=dict(passed=finite,measured=poses,criterion='Finite tracked native poses'),
            workflow_gate=dict(passed=patrol['passed'] and (patrol['returned_home'] or patrol.get('checkpoint_reached',False)),measured=patrol,
                               criterion='Selected inspector completed its screened route and scan')))

    def execute(self, action, task, agent_id):
        start = self.step
        central = getattr(self, "central_demo", False)
        if central and action.id in (1, 2):
            from pipergo2_native import run_central_patrol, verify_central_corridor, patrol_feedback
            if (agent_id not in self.central_patrollers or self.scene["corridor_access_owner"] != agent_id
                    or not self.scene["corridor_debris_cleared"] or self.scene["corridor_released"]):
                raise RuntimeError("Central patrol interlock")
            # Check the lane before entry and re-read it at release.
            review = verify_central_corridor(self, require_patrol=action.id == 2)
        if central and action.id == 3 and not (self.scene["corridor_released"] and self.scene["corridor_verified"]
                and self.scene["corridor_debris_cleared"] and self.scene["corridor_access_owner"] == CART):
            raise RuntimeError("Cart cannot enter an unverified central corridor")
        if 13 <= action.id <= 113:
            if action.id == 13:
                self.ops[13]()
            # The original assembly controller commits the entire block atomically.
            row = next((r for r in self.flow.report['actions'] if r['id'] == action.id), None)
        else:
            operation = self.ops[action.id]
            if central and action.id in (1, 2):
                def operation():
                    row = self.flow.report["actions"][-1]
                    row.update(assigned_agent=agent_id, label=action.label if action.id == 1 else "通道放行检查")
                    if action.id == 1:
                        return run_central_patrol(self, agent_id, "verification", action.label)
                    return review
            elif task.key == 'inspect' and agent_id != DOG:
                operation = (lambda: self._patrol(agent_id)) if action.id == 1 else (
                    lambda: self.flow.vqa.evaluate(2,self._review_inspection))
            elif agent_id == R1:
                raise RuntimeError('Real R1Pro lift passed; carrier requires a validated transfer before continuation')
            try:
                if action.id >= 115:
                    from workflow import Workflow
                    if action.id == 119:
                        self.release_dock_brake()
                    Workflow.action(self.flow, action.id, operation)
                else:
                    self.flow.action(action.id, operation)
            except RuntimeError as exc:
                if task.key != 'inspect':
                    raise
                return Receipt(action.label,agent_id,'failed',start,self.step,'native_physx_240hz',
                    dict(operation='corridor_inspection',object_class='inbound_corridor'),
                    'inspection_not_verified',str(exc),action_id=action.id)
            row = self.flow.report['actions'][-1]
        if row is None or row['id'] != action.id or row['status'] != 'passed':
            raise RuntimeError(f'Native action {action.id} was not confirmed')
        self.scene = apply_receipt(self.scene,row,action.stage)
        if action.id == 114:
            from post_assembly_audit import PostAudit
            self.post_audit = PostAudit(self.flow)
            self.flow.report['status'] = 'executing_post'
            self.flow.audit.post_active = True
            self.flow.audit.phase = 'post_work'
        feedback = dict(measured_tray_lift_m=row['result']['measured_lift_m']) if action.id==10 else {}
        if task.key == 'inspect':
            if action.id == 1:
                if agent_id == DOG and not central:
                    self.flow.report['opening_inspection'] = dict(agent_id=DOG,skill=action.label,
                        physics_step_start=start,physics_step_end=self.step,passed=True,
                        operation='corridor_inspection',reference='dog_inspection')
                inspection = self.flow.report['opening_inspection']
                feedback = patrol_feedback(inspection) if central else {
                    k:v for k,v in inspection.items() if k not in ('waypoints','parked_xy')}
            else:
                self.flow.report['rsi_corridor_released'] = True
                feedback = dict(corridor_released=True)
                if central:
                    self.scene["corridor_verified"] = True
                    feedback.update(review, corridor_verified=True)
        return Receipt(action.label,agent_id,'passed',row['physics_step_start'],row['physics_step_end'],
                       'native_physx_240hz',feedback,action_id=action.id)


def guard_quanta_commands(flow, resources):
    """Cover empty and loaded motion on both sides of the pre/post handoff."""
    from unittest.mock import patch
    counts = flow.report["quanta_commands"] = {}
    for role, robot in flow.fleet.robots.items():
        row = counts[role] = dict(commands=0, reverse_commands=0)
        def forward(linear, angular, *, original=robot._velocity, audit=row):
            audit["commands"] += 1
            if not np.isfinite([linear, angular]).all() or linear < 0.:
                audit["reverse_commands"] += int(linear < 0.)
                raise RuntimeError("Invalid or reverse Quanta command")
            return original(linear, angular)
        resources.enter_context(patch.object(robot, "_velocity", forward))


def _open_session(flow, operations, *, mission_through=None):
    opts = flow.report['r1pro_rsi']
    sys.path.insert(0,str(ROOT/'demo'))
    composable = opts.get('composable',False)
    enable_pipergo2 = bool(opts.get("enable_pipergo2", False))
    central_demo = bool(opts.get("central_demo", False))
    if composable:
        from composable_scheduler import (ComposableModelPolicy, ComposableOfflinePolicy,
                                          ComposableScheduler, ComposableSkillRouter)
        fleet = dict(enable_pipergo2=enable_pipergo2, central_demo=central_demo)
        if opts.get('paos_config'):
            from paos_policy import ComposablePhyAgentOSPolicy
            policy = ComposablePhyAgentOSPolicy(opts['paos_config'], opts['episode_id'], **fleet)
        elif opts['offline']:
            policy = ComposableOfflinePolicy(**fleet)
        else:
            policy = ComposableModelPolicy(opts['env'], **fleet)
    elif opts['offline']:
        from rsi_hierarchical_schedule import OfflineTestPolicy
        policy = OfflineTestPolicy()
    else:
        policy = ModelPolicy(Path(opts['env']))
    prefix = 'composable' if composable else 'rsi'
    path = Path(opts['memory'])
    path.parent.mkdir(parents=True,exist_ok=True)
    with ExitStack() as resources:
        lock = resources.enter_context(path.with_name(path.name+'.episode.lock').open('a'))
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        log = resources.enter_context((flow.out/f'{prefix}_decisions.jsonl').open('x'))
        clearance = resources.enter_context((flow.out/'r1pro_clearance.jsonl').open('x', buffering=1))
        memory = ExperienceMemory.load_or_create(path)
        def emit(row):
            log.write(encode(row).decode()+'\n')
            log.flush()
        executor = NativeR1ProExecutor(flow,operations,clearance)
        resources.callback(executor.clock._after.pop, 'r1pro_measured_clearance', None)
        if enable_pipergo2:
            resources.callback(executor.pipergo2_audit.close)
        if central_demo:
            guard_quanta_commands(flow, resources)
        actions = [Action(r['id'],r['label'],r['stage']) for r in flow.catalog['actions']]
        if composable:
            router = ComposableSkillRouter(executor, actions, **fleet)
            scheduler = ComposableScheduler(router,policy,memory,opts['episode_id'], **fleet,
                emit=emit,patrol_priority=opts['patrol_priority'],initial_patrol_counts=opts['initial_patrol_counts'],
                dispatch_seed=opts.get('dispatch_seed'), mission_through=mission_through)
        else:
            scheduler = RSIScheduler(actions,executor,policy,memory,opts['episode_id'],emit=emit,inspect_seed=opts.get('inspect_seed'))
        return NativeSession(flow, executor, scheduler, prefix, resources.pop_all())


class NativeSession:
    def __init__(self, flow, executor, scheduler, prefix, resources):
        self.flow = flow
        self.executor = executor
        self.scheduler = scheduler
        self.prefix = prefix
        self.resources = resources
        self.through = flow.report['trajectory_revision']['through_action']

    def run_post(self, flow):
        from post_assembly import ready, approach, pick_work, reload_and_yield, transit, receive, unload
        status = 'stopped'
        try:
            self.executor.ops[13] = flow.run_native_assembly
            self.executor.ops[114] = lambda: flow.vqa.evaluate(47, flow.vqa_receipt)
            for aid, op in enumerate((ready, approach, pick_work, reload_and_yield, transit, receive, unload), 115):
                self.executor.ops[aid] = lambda op=op: op(flow)
            self.scheduler.run(121)
            flow.audit.phase = 'post_hold'
            flow.r.step(100)
            flow.audit.finish(121)
            self.executor.post_audit.finish(False)
            flow.r.refresh_report()
            status = 'passed'
        finally:
            self.close(status=status)

    def close(self, *, status):
        flow, executor = self.flow, self.executor
        try:
            with self.resources:
                if executor.post_audit is not None:
                    self.resources.callback(executor.post_audit.close)
                    self.resources.callback(executor.clock._after.pop, 'post_assembly_240hz', None)
                executor.release_dock_brake()
                summary = self.scheduler.summary(self.through)
                summary.update(status=status, mode='native_physx_240hz',physics_hz=240,recording=str(flow.out),
                               cart_reverse_commands=flow.audit.cart['reverse_commands'],
                               maximum_external_penetration_m=max(executor.stats['maximum_external_penetration_m'],
                                   flow.report['complete_transport_geometry_guard07']['maximum_external_penetration_m']))
                summary['tray_owner'] = summary['final_environment_state']['tray_owner']
                summary['r1pro_skills'] = executor.stats['skills']
                if getattr(executor, "enable_pipergo2", False):
                    native = executor.host.report["pipergo2_native"]
                    summary["maximum_external_penetration_m"] = max(summary["maximum_external_penetration_m"],
                                                                    native["maximum_external_penetration_m"])
                    summary["pipergo2_skills"] = native["skills"]
                    summary["pipergo2_debris_clearing"] = native.get("debris_clearing")
                    if native.get("mode") == "central_beams":
                        summary["central_patrols"] = flow.report.get("central_patrols", [])
                        summary["central_holds"] = flow.report.get("central_holds", [])
                        summary["quanta_commands"] = flow.report["quanta_commands"]
                        if status == "passed":
                            executor.host.pipergo2_runtime_audit.check()
                            controls = native["control"]
                            delta = int(executor.clock.world.current_time_step_index) - native["initial_step_index"]
                            if (native["fcl_samples"] != executor.step + 1 or controls["control_calls"] != executor.step
                                    or delta != executor.step or controls["walking_reverse_commands"]
                                    or any(row["reverse_commands"] for row in summary["quanta_commands"].values())
                                    or native["maximum_external_penetration_m"] != 0.):
                                raise RuntimeError("Incomplete shared-clock coverage or invalid central motion")
                            native.update(total_physics_steps=executor.step, physx_step_index_delta=delta)
                summary['model'] = getattr(self.scheduler.policy,'model',None)
                atomic_write(flow.out/f'{self.prefix}_summary.json',encode(summary)+b'\n')
        finally:
            if getattr(flow, '_composable_session', None) is self:
                flow._composable_session = None
            flow.save()


def start_central_session(flow):
    """Install clearance sampling on tick zero, before the shared warmup."""
    if flow.r.budget.steps or getattr(flow, "_composable_session", None):
        raise RuntimeError("Central clearance sampling must start once at reset")
    flow._composable_session = _open_session(flow, {}, mission_through=flow.report["trajectory_revision"]["through_action"])


def _pre_session(flow, operations, mission_through=None):
    session = getattr(flow, "_composable_session", None)
    if session is None:
        return _open_session(flow, operations, mission_through=mission_through)
    session.executor.ops.update(operations)
    return session


def start_composable_full(flow, operations):
    session = _pre_session(flow, operations, mission_through=121)
    try:
        session.scheduler.run(12)
        flow._composable_session = session
        flow.save()
    except BaseException:
        session.close(status='stopped')
        raise


def run_rsi(flow, operations):
    session = _pre_session(flow, operations)
    status = 'stopped'
    try:
        session.scheduler.run(session.through)
        status = 'passed'
    finally:
        session.close(status=status)


def run_composable_tail119(flow):
    from post_assembly import YIELD, base_receipt, read_deck, transit, receive, unload
    from post_assembly_audit import PostAudit
    flow.audit.post_active = True
    flow.audit.phase = "post_work"
    seed = flow.report["tail_initialization"]
    flow.report["west_yield"] = dict(base_receipt(flow.q,YIELD),physics_step=flow.r.budget.steps)
    flow.report["post_reload"] = dict(owner=flow.tray.owner,holders=flow.fleet.check_holder(),
        physics_step=flow.r.budget.steps,board_to_deck_gap_m=read_deck(flow.host)["board_bottom_to_deck_top_m"],
        source_reload_step=seed["source_reload"]["physics_step"],parts=flow.check_parts_on_board())
    operations = {119: lambda: transit(flow), 120: lambda: receive(flow), 121: lambda: unload(flow)}
    session = _open_session(flow, operations, mission_through=121)
    status = "stopped"
    try:
        session.executor.scene = dict(corridor_released=True, cart_location="inbound_dock", tray_owner="cart",
            tray_contents="finished_product", workcell_entry_passed=True, workcell_verified=True,
            assembly_quanta_yielded=True, receiver_ready=False, delivered=False)
        session.executor.post_audit = PostAudit(flow)
        flow.report["status"] = "executing_post"
        session.scheduler.run(121)
        flow.audit.phase = "post_hold"
        flow.r.step(100)
        flow.audit.finish(121)
        session.executor.post_audit.finish(True)
        flow.r.refresh_report()
        status = "passed"
    finally:
        session.close(status=status)
