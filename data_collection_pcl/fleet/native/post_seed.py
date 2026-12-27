"""Declared post-only initialization from two closed native recordings."""
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from single_robot_setup import measured_carrier, read_deck

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "local/baseline/runs/R15_full_20261116_01"
PRE = ROOT / "evidence/G2_pre12_01"
CARRIER = "/World/T1Task/A42Carrier"


def source_frame(folder, step):
    manifest = json.loads((folder / "recording_manifest.json").read_bytes())
    digest = hashlib.sha256()
    selected = None
    with (folder / manifest["frames"]["file"]).open("rb") as stream:
        for index, line in enumerate(stream):
            digest.update(line)
            if index * manifest["capture_stride"] == step or index == manifest["frame_count"] - 1:
                frame = json.loads(line)
                if frame["physics_step"] == step:
                    selected = frame
    if (manifest["status"] != "closed" or digest.hexdigest() != manifest["frames"]["sha256"]
            or selected is None or index + 1 != manifest["frame_count"]):
        raise RuntimeError("Invalid cold-start recording " + str(folder))
    return selected, digest.hexdigest()


def load_seed():
    report = json.loads((BASE / "report.json").read_bytes())
    if not (report["success"] and report["assembly_executed"] and not report["assembly_is_preset"]
            and report["protected_sources_unchanged"] and report["carrier_handoff"]["handoff_ready"]):
        raise RuntimeError("Source board lacks a verified native assembly and carrier handoff")
    end = next(a["physics_step_end"] for a in report["actions"] if a["id"] == 114)
    frame, product_hash = source_frame(BASE, math.ceil(end / 12) * 12)
    pre_manifest = json.loads((PRE / "recording_manifest.json").read_bytes())
    retreat, retreat_hash = source_frame(PRE, pre_manifest["last_physics_step"])
    if (frame["tray_owner"] != "assembly_support" or not frame["assembly_executed"]
            or not frame["assembly_completed"] or frame["assembled_preset"]
            or retreat["tray_owner"] != "assembly_support"):
        raise RuntimeError("Unexpected recorded ownership or product state")
    pre = json.loads((PRE / "report.json").read_bytes())
    robot = pre["quanta_stations"]["robots"]["assembly"]
    snapshot = robot["ik_segments"][-1]["snapshots"][-1]
    root = retreat["body_world_pose7_xyzw"]["/World/T1QuantaAssembly/base_link/base_link"]
    x,y,z,w = root[3:]
    return dict(source_run=BASE.name, source_physics_step=frame["physics_step"],
                source_frames_sha256=product_hash, retreat_source=PRE.name, retreat_frames_sha256=retreat_hash,
                retreat_step=retreat["physics_step"], assembly_xy_yaw=[*root[:2],math.atan2(2*(w*z+x*y),1-2*(y*y+z*z))],
                arm_names=snapshot["ik_order"], assembly_q=snapshot["measured_q"],
                props=frame["prop_world_matrix4x4"], source_assembly_steps=report["source_assembly_steps"],
                source_assembly_executed=True, same_clock_continuation=False, contact_solver_restored=False)


def configure_objects(host, config, carrier):
    from docking import WORK
    from carrier import matrix_quaternion
    seed = host.report["post_initialization"]
    poses = seed["props"]
    delta = WORK @ np.linalg.inv(poses[CARRIER])
    carrier.BOARD_RACK = WORK.copy()
    for obj in config["objects"]:
        if obj["name"] in (*carrier.PARTS, "optical_board", "fabrica_fixture"):
            pose = delta @ poses["/World/env_0/episode_000000/objects/" + obj["name"]]
            obj.update(position=pose[:3,3].tolist(), orientation=matrix_quaternion(pose).tolist())
    return config


def restore_station(host):
    from quanta_atomic import IK_NAMES
    from docking import WORK
    from task_scene import pose_error
    if host.runtime.budget.steps != 0:
        raise RuntimeError("Cold initialization requires the pre-motion boundary")
    seed = host.report["post_initialization"]
    q = host.fleet.robots["assembly"]
    if list(IK_NAMES) != seed["arm_names"]:
        raise RuntimeError("Measured assembly joint order mismatch")
    values = np.asarray(seed["assembly_q"], dtype=np.float32)
    q.robot.set_joint_positions(values[None,:], joint_indices=q.ik_indices)
    q.target_q[q.ik_indices] = values
    q.command_q[q.ik_indices] = values
    error = pose_error(measured_carrier(host.carrier), WORK)
    if error["position_m"] > .0005 or error["orientation_rad"] > .0005:
        raise RuntimeError("Cold assembled board differs from registered WORK")
    seed.update(work_error=error, restored_at_step=0, root_pose_writes=0,
                measured_board_to_deck=read_deck(host), dynamic_part_runtime_writes=0)


def boundary_samples(folder, boundary, *, allow_prefix_failed=False):
    manifest = json.loads((folder/"recording_manifest.json").read_bytes())
    stride, first = manifest["capture_stride"], manifest["first_physics_step"]
    allowed = ("closed", "failed") if allow_prefix_failed else ("closed",)
    if manifest["status"] not in allowed or manifest["physics_dt"] != 1/240 or stride != 12:
        raise ValueError("Expected a closed 240 Hz / stride-12 source")
    step = first + (boundary-first)//stride*stride
    wanted = (step-stride, step, step+stride)
    frames, digest = {}, hashlib.sha256()
    with (folder/manifest["frames"]["file"]).open("rb") as stream:
        for index,line in enumerate(stream):
            digest.update(line)
            if first + index*stride in wanted:
                frame = json.loads(line)
                frames[frame["physics_step"]] = frame
    if (set(frames) != set(wanted) or index+1 != manifest["frame_count"]
            or digest.hexdigest() != manifest["frames"]["sha256"]):
        raise ValueError("Continuation frame stream or bracket differs from its manifest")
    return manifest, tuple(frames[k] for k in wanted)


def matrix7(value):
    from scipy.spatial.transform import Rotation
    mat = np.eye(4)
    mat[:3,3] = value[:3]
    mat[:3,:3] = Rotation.from_quat(value[3:]).as_matrix()
    return mat


def joint_coordinates(stage, actor, frames, names, dt):
    """Project the two measured link frames into each authored USD joint frame."""
    from pxr import Usd, UsdPhysics
    from scipy.spatial.transform import Rotation
    from collections import defaultdict
    coords = defaultdict(list)
    poses = [{p:matrix7(f["body_world_pose7_xyzw"][p]) for p in actor["body_paths"]} for f in frames]
    for prim in Usd.PrimRange(stage.GetPrimAtPath(actor["root"])):
        name = prim.GetName()
        if name not in names:
            continue
        angular = prim.IsA(UsdPhysics.RevoluteJoint)
        if not angular and not prim.IsA(UsdPhysics.PrismaticJoint):
            continue
        joint = (UsdPhysics.RevoluteJoint if angular else UsdPhysics.PrismaticJoint)(prim)
        p0, = joint.GetBody0Rel().GetTargets()
        p1, = joint.GetBody1Rel().GetTargets()
        axis = "XYZ".index(joint.GetAxisAttr().Get())
        def local(position,rotation):
            return matrix7([*position,*rotation.GetImaginary(),rotation.GetReal()])
        a = local(joint.GetLocalPos0Attr().Get(),joint.GetLocalRot0Attr().Get())
        b = local(joint.GetLocalPos1Attr().Get(),joint.GetLocalRot1Attr().Get())
        values = []
        for pose in poses:
            delta = np.linalg.inv(pose[str(p0)]@a) @ (pose[str(p1)]@b)
            if angular:
                quat = Rotation.from_matrix(delta[:3,:3]).as_quat()
                values.append(math.remainder(2*math.atan2(quat[axis],quat[3]),2*math.pi))
            else:
                values.append(float(delta[axis,3]))
        vs = np.unwrap(values) if angular else np.asarray(values)
        # The middle sample is the measured configuration. Differencing the
        # bracket avoids interpreting wheel wraparound as a direction change.
        coords[name] = [values[1],float((vs[2]-vs[0])/(2*dt))]
    if set(coords) != set(names):
        raise ValueError(f"Missing source joint frames for {actor['actor']}: {set(names)-set(coords)}")
    return dict(names=names,q=[coords[n][0] for n in names],dq=[coords[n][1] for n in names])


def patrol_target(configuration, arrivals, step, before_y, after_y):
    end = 1-configuration["start_end"]
    for arrival in arrivals:
        if arrival["physics_step"] > step:
            break
        if arrival["target"][1] != configuration["ends_y"][end]:
            raise ValueError("Patrol arrival history is out of sequence")
        end = 1-end
    if (after_y-before_y)*(configuration["ends_y"][end]-(before_y+after_y)/2) <= 0:
        raise ValueError("Measured patrol motion disagrees with the active leg")
    return end


def load_tail_seed(folder):
    from pxr import Usd
    from scipy.spatial.transform import Rotation
    folder = Path(folder).resolve(strict=True)
    report = json.loads((folder/"report.json").read_bytes())
    actions = {a["id"]:a for a in report["actions"]}
    native = (report.get("assembly_executed") and not report.get("assembly_is_preset")
              and report.get("protected_sources_unchanged") and report.get("carrier_handoff", {}).get("handoff_ready"))
    full_verified = native and report.get("success") and report.get("full_workflow_validated") and report.get("post_verification", {}).get("passed")
    reload = report.get("post_reload", {})
    prefix_resumed = bool(not full_verified and native and report.get("r1pro_rsi", {}).get("composable")
                          and report.get("west_yield", {}).get("stopped") and reload.get("owner") == "zmrobo"
                          and not reload.get("holders") and "r1pro_native" in report
                          and all(actions.get(i, {}).get("status") == "passed" for i in range(1,119))
                          and 119 in actions and actions[119]["physics_step_start"] == actions[118]["physics_step_end"])
    if not (full_verified or prefix_resumed):
        raise ValueError("Tail source needs a verified native product through Action 118")
    boundary = actions[118]["physics_step_end"]
    if actions[119]["physics_step_start"] != boundary:
        raise ValueError("Source actions do not share the 118/119 boundary")
    manifest,frames = boundary_samples(folder,boundary, allow_prefix_failed=prefix_resumed)
    before,frame,after = frames
    if (frame["tray_owner"]!="zmrobo" or not frame["assembly_executed"]
            or not frame["assembly_completed"] or frame["assembled_preset"]):
        raise ValueError("Source board must be assembled and seated on the cart")
    scene = folder/manifest["initial_scene"]["file"]
    with scene.open("rb") as stream:
        if hashlib.file_digest(stream,"sha256").hexdigest()!=manifest["initial_scene"]["sha256"]:
            raise ValueError("Source joint frames differ from the recorded scene")
    stage = Usd.Stage.Open(str(scene))
    robots = report["multi_robot_runtime"]["robots"]
    dofs = {name:r["dof_names"] for name,r in robots.items()}
    roles = {"parts":"quanta_x1","assembly":"quanta_assembly","finished":"quanta_finished"}
    dofs.update({roles[k]:r["dof_names"] for k,r in report["quanta_stations"]["robots"].items()})
    arm_gate = json.loads((folder/"initial_native_joint_preflight.json").read_bytes())
    dofs.update({r["robot"]:r["native_dof_names"] for r in arm_gate["robots"]})
    if "r1pro_native" in report:
        dofs["r1pro"] = report["r1pro_native"]["dof_names"]
    actors = {}
    patrol = report["inspection_patrols"]
    dt = manifest["physics_dt"] * manifest["capture_stride"]
    for actor in manifest["actors"]:
        name,root = actor["actor"],actor["body_paths"][0]
        state = actors[name] = joint_coordinates(stage,actor,frames,dofs[name],dt)
        v0,v1,v2 = (np.array(f["body_world_pose7_xyzw"][root]) for f in frames)
        rotation = Rotation.from_quat(v2[3:]) * Rotation.from_quat(v0[3:]).inv()
        state.update(root=root,pose=v1.tolist(),velocity=np.r_[(v2[:3]-v0[:3])/(2*dt),rotation.as_rotvec()/(2*dt)].tolist())
        if name in patrol["robots"]:
            state["target_end"] = patrol_target(patrol["configuration"][name],patrol["robots"][name]["arrivals"],
                                                frame["physics_step"],v0[1],v2[1])
    expected_actors = 10 if "r1pro_native" in report else 9
    if len(actors)!=expected_actors or len(actors)!=len(dofs):
        raise ValueError("Incomplete native actor inventory")
    return dict(source_run=folder.name,source_directory=str(folder),source_physics_step=frame["physics_step"],
                action119_boundary=boundary,lead_ticks=boundary-frame["physics_step"],
                source_frames_sha256=manifest["frames"]["sha256"],source_assembly_executed=True,
                same_clock_continuation=False,contact_solver_restored=False,actors=actors,
                source_prefix_resumed=prefix_resumed,
                source_assembly_steps=report.get("source_assembly_steps") or sum(
                    a["physics_step_end"] - a["physics_step_start"] for a in actions.values() if 13 <= a["id"] <= 113),
                props=frame["prop_world_matrix4x4"],
                cart_base=frame["body_world_pose7_xyzw"]["/World/T1NativeNavigation/zm_robot/base_link"],
                source_bodies=frame["body_world_pose7_xyzw"],source_reload=report["post_reload"])


def seed_tail_reset(host, patrols):
    """Install all native reset defaults before the world's one reset."""
    from pxr import Gf, UsdPhysics
    seed = host.report["tail_initialization"]
    actors = seed["actors"]
    views = {name:r.native._articulation_view for name,r in host.runtime.robots.items()}
    views.update({alias:host.fleet.robots[role].robot for role,alias in
                  (("parts","quanta_x1"),("assembly","quanta_assembly"),("finished","quanta_finished"))})
    if hasattr(host, "r1_view") and "r1pro" in actors:
        views["r1pro"] = host.r1_view
    for name,robot in host.task.robots.items():
        views[name] = robot.articulation._articulation_view
        # The recipe retains its original home action. Only this instantiated
        # arm starts on the measured branch and validates against that branch.
        targets = dict(zip(actors[name]["names"],actors[name]["q"]))
        robot.config = robot.config.model_copy(update={"initial_joint_positions":targets})
    for name,view in views.items():
        state = actors[name]
        pose = np.asarray(state["pose"],dtype=np.float32)
        if name not in host.task.robots and name != "r1pro":
            view.set_default_state(positions=pose[None,:3],orientations=pose[None,[6,3,4,5]])
        view.set_joints_default_state(positions=np.array([state["q"]],np.float32),
                                      velocities=np.array([state["dq"]],np.float32))
        if name == "r1pro":
            continue
        velocity = state["velocity"]
        body = UsdPhysics.RigidBodyAPI(host.stage.GetPrimAtPath(state["root"]))
        body.CreateVelocityAttr(Gf.Vec3f(*velocity[:3]))
        body.CreateAngularVelocityAttr(Gf.Vec3f(*np.rad2deg(velocity[3:])))
    # SingleArticulation and batched Quanta Articulation views follow different
    # SDK reset paths. Consume the nine prepared states inside this same reset,
    # after handles exist and before any policy, recorder or shared tick.
    scene = host.runtime.world.scene
    original_reset = scene.post_reset
    def reset_measured_views():
        original_reset()
        for name,view in views.items():
            state = actors[name]
            if list(view.dof_names)!=state["names"]:
                raise ValueError("Native joint order differs from seed for "+name)
            if name.startswith("quanta_") or name == "r1pro":
                view.post_reset()
            if name not in host.task.robots and name != "r1pro":
                view.set_velocities(np.asarray([state["velocity"]],np.float32))
        scene.post_reset = original_reset
        seed["defaults_applied_in_shared_reset"] = True
    scene.post_reset = reset_measured_views
    for name,state in patrols.states.items():
        state["target_end"] = actors[name]["target_end"]
    # The original Aliengo loader writes its own opening crouch. Route that
    # single initialization write to the measured joint vector in native order.
    dog = host.runtime.robots["aliengo"].native
    initial = dog.set_joint_positions
    def initialize_dog(_):
        if list(dog.dof_names) != actors["aliengo"]["names"]:
            raise ValueError("Aliengo reset joint order changed")
        initial(np.array(actors["aliengo"]["q"],np.float32))
        dog.set_joint_positions = initial
    dog.set_joint_positions = initialize_dog
    seed["configured_before_reset"] = True


def verify_tail_frame(host, recorder):
    """Compare actual PhysX links and all nine prop frames at local step zero."""
    from scipy.spatial.transform import Rotation
    seed = host.report["tail_initialization"]
    frame = json.loads((host.out/"physics_frames.jsonl").open("rb").readline())
    measured = frame["body_world_pose7_xyzw"]
    if (recorder.manifest["first_physics_step"] if "first_physics_step" in recorder.manifest else frame["physics_step"]) != 0:
        raise ValueError("Missing native continuation origin")
    if set(measured)!=set(seed["source_bodies"]) or set(frame["prop_world_matrix4x4"])!=set(seed["props"]):
        raise ValueError("Incomplete continuation seam")
    errors = {}
    def errors_for(pairs):
        position = orientation = 0.
        for a,b in pairs:
            d = np.linalg.inv(a) @ b
            position = max(position,float(np.linalg.norm(d[:3,3])))
            orientation = max(orientation,float(Rotation.from_matrix(d[:3,:3]).magnitude()))
        return dict(max_position_m=position,max_orientation_rad=orientation)
    for actor in recorder.actors:
        errors[actor["actor"]] = errors_for((matrix7(seed["source_bodies"][p]),matrix7(measured[p])) for p in actor["body_paths"])
    errors["props"] = errors_for((np.array(a),np.array(frame["prop_world_matrix4x4"][p])) for p,a in seed["props"].items())
    seed["first_frame_residuals"] = errors
    # Sub-pixel at the splice's 19.46 m overview camera. Rigid joint closure
    # and GPU-to-CPU solver differences are measured explicitly.
    if any(r["max_position_m"]>.002 or r["max_orientation_rad"]>.02 for r in errors.values()):
        raise RuntimeError("Native seed exceeds the measured splice tolerance: "+str(errors))
    seed["first_frame_verified"] = True
