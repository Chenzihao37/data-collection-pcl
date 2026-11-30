"""Native gripper contact workcells for a deformable cord and a threaded fastener."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

if __package__:
    from .arm import ContactArm, author_robot
    from .fixtures import BOLT, HEAD_HALF_HEIGHT, PITCH, ROPE, SCREW_ADVANCE, rope_fixture, screw_fixture, static_box, table
    from .measurement import PairContacts
else:
    from arm import ContactArm, author_robot
    from fixtures import BOLT, HEAD_HALF_HEIGHT, PITCH, ROPE, SCREW_ADVANCE, rope_fixture, screw_fixture, static_box, table
    from measurement import PairContacts


def settle(world, seconds):
    for _ in range(round(seconds / world.get_physics_dt())):
        world.step(render=False)


def ramp(world, arm, destination, *, yaw=0., pitch=0., duration=1.2, hold=.50, sample=None, track=None):
    dt = world.get_physics_dt()
    start, frame = arm.tcp()
    goal = Rotation.from_euler("ZY", [yaw, pitch], degrees=True).as_matrix()
    delta = Rotation.from_matrix(goal @ frame.T).as_rotvec()
    correction = np.zeros(3)
    for tick in range(round((duration + hold) / dt)):
        if tick % 3 == 0:
            fraction = min((tick + 1) * dt / duration, 1.)
            fraction = fraction**2 * (3 - 2*fraction)
            point = start + fraction * (destination - start)
            if track is not None:
                point += track()
            correction = np.clip(correction + .021 * (point - arm.tcp()[0]), -.012, .012)
            arm.control(point + correction, Rotation.from_rotvec(fraction*delta).as_matrix() @ frame)
        world.step(render=False)
        if sample is not None:
            sample()
    point, orient = arm.tcp()
    print("target", np.round(destination, 4), "actual", np.round(point, 4),
          "yaw", round(float(Rotation.from_matrix(orient).as_euler("ZYX", degrees=True)[0]), 1),
          "down_error", round(arm.down_angle(), 1), flush=True)


def layout(world, arm, task):
    home, _ = arm.tcp()
    x, y, z = map(float, home)
    stage = world.stage
    print("calibrated pinch", home, "down angle", arm.down_angle(), flush=True)
    world.stop()
    if task == "push_rope":
        top = z - (.044 if arm.model == "r1pro" else .068)
        start = (x + .022, y)
        goal = np.array([[x + .057, y - .110], [x + .197, y + .110]])
        if arm.model == "r1pro":
            static_box(stage, "/World/Bench", (x + .103, y, top-.025), (.194, .245, .05), (.32, .38, .43))
        else:
            table(stage, (x + .142, y), top)
        static_box(stage, "/World/Goal", (*goal.mean(0), top+.00018),
                   (*(goal[1]-goal[0]), .00036), (.24, .68, .41), False)
        friction = (.55, .42) if arm.model == "franka" else (.23, .16)
        nodes, tets, stride = rope_fixture(stage, start, top, friction=friction)
        return {"home": home, "top": top, "goal": goal, "nodes": len(nodes), "tets": tets,
                "stride": stride, "rope_friction": friction}
    center = np.array([x + (.026 if arm.model == "r1pro" else .008), y, z - .054])
    # Keep a clear approach corridor for the native lower hand and forearm.
    table(stage, (center[0] + .285, center[1]), center[2] - .248)
    static_box(stage, "/World/ViseStand", (center[0]+.125, center[1], center[2]-.148),
               (.034, .048, .20), (.39, .42, .45))
    static_box(stage, "/World/ViseShelf", (center[0]+.060, center[1], center[2]-.056),
               (.148, .034, .017), (.39, .42, .45))
    head_yaw = {"franka": 0., "r1pro": 18., "quanta": -21.}[arm.model]
    screw_fixture(stage, tuple(center), head_yaw_deg=head_yaw)
    return {"home": home, "screw": center, "head_yaw_deg": head_yaw}


def shape_change(before, after):
    first, second = before - before.mean(0), after - after.mean(0)
    u, _, vh = np.linalg.svd(first.T @ second)
    u[:, -1] *= np.linalg.det(u @ vh)
    return float(np.sqrt(np.mean(np.sum((first @ u @ vh - second)**2, axis=1))))


def push_rope(world, arm, simulation, cell, output, no_contact):
    soft = simulation.create_volume_deformable_body_view(cell.get("rope_path", ROPE))
    if soft.count != 1 or soft.max_simulation_nodes_per_body != cell["nodes"]:
        raise RuntimeError("PhysX rope was not created with the declared node count")
    recorded, tcp, times, strokes = [], [], [], []
    next_sample = 0
    dt = world.get_physics_dt()

    def points():
        values = soft.get_simulation_nodal_positions()[0].cpu().numpy().copy()
        if values.shape != (cell["nodes"], 3) or not np.isfinite(values).all():
            raise RuntimeError("Invalid deformable node sample")
        return values

    def supported(nodes):
        return bool(np.min(nodes[:, 2]) >= cell["top"] - .006 and np.max(nodes[:, 2]) <= cell["top"] + .045)

    def record(force=False):
        nonlocal next_sample
        tick = world.current_time_step_index
        if force or tick >= next_sample:
            next_sample = tick + 4
            recorded.append(points())
            tcp.append(arm.tcp()[0])
            times.append(tick*dt)

    settle(world, .65)
    record(True)
    if not supported(recorded[0]):
        raise RuntimeError("Rope did not settle on the solved worktop before contact")
    low, high = cell["goal"]
    arm.set_jaws(0.)
    top = cell["top"]
    # Native distal edge below the pinch reference differs across hand assets.
    clearance = {"franka": .013, "r1pro": .019, "quanta": .027}[arm.model]
    engage = top + (.090 if no_contact else clearance)
    lead = {"franka": .038, "r1pro": .058, "quanta": .073}[arm.model]
    # Lift the leading edges of the longer mobile jaws to clear the bench while pushing.
    pitch = {"franka": 0., "r1pro": -5., "quanta": -9.}[arm.model]
    sweep_duration = 1.85 if arm.model == "franka" else 2.65
    fractions = (.50, .17, .83) if not no_contact else (.50,)
    for fraction in fractions:
        current = points()
        if strokes and np.logical_and(low <= current[:, :2], current[:, :2] <= high).all():
            break
        centerline = current[::cell["stride"]]
        index = round(fraction * (len(centerline)-1))
        point = centerline[index]
        if strokes and point[0] >= low[0] + .011:
            continue
        approach = np.array([point[0] - lead, point[1], top + .072])
        end = np.array([low[0] + .056, point[1], engage])
        ramp(world, arm, approach, pitch=pitch, sample=record)
        ramp(world, arm, np.array([*approach[:2], engage]), pitch=pitch, sample=record)
        sweep_start = world.current_time_step_index * dt
        ramp(world, arm, end, duration=sweep_duration, pitch=pitch, sample=record)
        actual_end = arm.tcp()[0]
        strokes.append({"centerline_index": index, "measured_point_m": point.tolist(),
                        "tcp_end_m": actual_end.tolist(), "sweep_target_m": end.tolist(),
                        "sweep_time_s": [sweep_start, world.current_time_step_index * dt]})
        retreat = actual_end + [-.021, 0., 0.]
        ramp(world, arm, retreat, duration=.55, pitch=pitch, sample=record)
        ramp(world, arm, np.array([*retreat[:2], top+.081]), pitch=pitch, sample=record)
    ramp(world, arm, cell["home"], sample=record)
    record(True)
    before, withdrawal = recorded[0], recorded[-1]
    settle(world, .50)
    record(True)
    final = recorded[-1]
    inside = np.logical_and(low <= final[:, :2], final[:, :2] <= high).all(1)
    shift = float(final[:, 0].mean() - before[:, 0].mean())
    drift = float(np.linalg.norm(final.mean(0) - withdrawal.mean(0)))
    deformation = max(shape_change(before, sample) for sample in recorded)
    passed = bool(abs(shift) <= .006 and not inside.any()) if no_contact else bool(
        inside.all() and shift >= .045 and drift <= .006 and deformation >= .0015 and supported(final)
        and arm.stop_speed() <= .12
    )
    np.savez_compressed(output / "trace.npz", rope_nodes_m=recorded, tcp_m=tcp, sim_time_s=times, tets=cell["tets"])
    return {"passed": passed, "target_xy_m": cell["goal"].tolist(), "nodes_in_target": int(inside.sum()),
            "total_nodes": len(final), "forward_displacement_m": shift, "peak_shape_change_m": deformation,
            "final_worktop_support": supported(final),
            "settling_drift_m": drift, "final_arm_speed_rad_s": arm.stop_speed(), "strokes": strokes,
            "rope_friction_static_dynamic": cell["rope_friction"],
            "model": "gpu_tetrahedral_deformable_native_jaw_contact", "no_contact_control": bool(no_contact)}


def fasten_screw(world, arm, simulation, cell, output, no_contact):
    from omni.physx import get_physx_simulation_interface
    from pxr import PhysicsSchemaTools

    bolt_path = cell.get("bolt_path", BOLT)
    bolt = simulation.create_rigid_body_view(bolt_path)
    screw = simulation.create_articulation_view(bolt_path.rsplit("/", 1)[0] + "/Base")
    if bolt.count != 1 or screw.count != 1:
        raise RuntimeError("Cannot verify the screw assembly")
    index = screw.shared_metatype.dof_names.index("SpindleAngle")
    slide = screw.shared_metatype.dof_names.index("AxialTravel")
    dt = world.get_physics_dt()
    impulses = np.zeros(2)
    history = []
    phase = 0
    pairs = None

    def contact(headers, data):
        for event in headers:
            paths = [str(PhysicsSchemaTools.intToSdfPath(p))
                     for p in (event.actor0, event.actor1, event.collider0, event.collider1)]
            if bolt_path not in paths or bolt_path + "/Head" not in paths:
                continue
            for i, finger in enumerate(arm.fingers):
                if any(finger in path.split("/") for path in paths):
                    stop = event.contact_data_offset + event.num_contact_data
                    impulses[i] += sum(np.linalg.norm(data[j].impulse)
                                       for j in range(event.contact_data_offset, stop))

    def record():
        values = screw.get_dof_positions()[0].cpu().numpy()
        tcp, orientation = arm.tcp()
        position = bolt.get_transforms()[0, :3].cpu().numpy()
        if pairs is not None:
            # The shank ends below the head. Count only jaw impulses on its faces.
            impulses[:] = pairs.impulses_at_height(position[2] - HEAD_HALF_HEIGHT + .0015,
                                                   position[2] + HEAD_HALF_HEIGHT + .0015)
        history.append((world.current_time_step_index*dt, values[index], values[slide],
                        *impulses, phase, *tcp, *position, arm.down_angle(),
                        float(Rotation.from_matrix(orientation).as_euler("ZYX")[0])))
        impulses.fill(0)

    origin = cell["screw"]
    start = screw.get_dof_positions()[0].cpu().numpy().copy()
    if "bolt_path" in cell and (abs(start[index]) > np.deg2rad(12.) or abs(start[slide]) > .000075):
        raise RuntimeError("The screw moved during docking before the gripper began the turn")
    clearance = .070 if no_contact else {"franka": .003, "r1pro": .003, "quanta": .010}[arm.model]
    above = origin + [0., 0., .060]
    grasp = origin + [0., 0., clearance]
    subscription = None
    if simulation.device_ordinal >= 0:
        pairs = PairContacts(world.stage, bolt_path, [(finger,) for finger in arm.fingers],
                             point_data=True, simulation=simulation)
    else:
        subscription = get_physx_simulation_interface().subscribe_contact_report_events(contact)
    try:
        record()
        hand_rotation = arm.mount_rotation.T
        jaw_vector = hand_rotation @ np.array([0., 1., 0.])
        jaw_yaw = np.degrees(np.arctan2(jaw_vector[1], jaw_vector[0]))
        bolt_yaw = cell["head_yaw_deg"] + np.degrees(float(screw.get_dof_positions()[0, index]))
        travel_degrees = (SCREW_ADVANCE - .000027) * 360. / PITCH
        midpoint = travel_degrees / 2.
        # Any of the six flats can start the turn. Center the loaded sweep in the wrist workspace.
        initial_yaw = midpoint + (bolt_yaw + 60. - jaw_yaw - midpoint) % 60. - 30.
        final_yaw = initial_yaw - travel_degrees
        phase = 0
        arm.set_jaws(arm.open_width)
        ramp(world, arm, above, yaw=initial_yaw, duration=1.6, hold=.7, sample=record)
        ramp(world, arm, grasp, yaw=initial_yaw, sample=record)
        phase = 1
        if not no_contact:
            arm.set_jaws(.002)
        ramp(world, arm, grasp, yaw=initial_yaw, duration=.65, hold=.32, sample=record)
        initial_offset = np.zeros(3)
        if not no_contact:
            # Use opposite pad reports to correct lateral centering before applying torque.
            for _ in range(6):
                grip = np.asarray(history[-40:])[:, 3:5]
                active = (grip > 1e-7).mean(0)
                if min(active) >= .22:
                    break
                side = np.sign(active[0] - active[1])
                if side == 0.:
                    break
                initial_offset[:2] += arm.finger_axis_xy() * side * .00055
                ramp(world, arm, grasp + initial_offset, yaw=initial_yaw, duration=.21, hold=.21, sample=record)
            grasp_samples = np.asarray(history[-40:])[:, 3:5]
            ready = (grasp_samples > 1e-7).mean(0).min() >= .15
        else:
            ready = True
        if ready:
            phase = 2
            start_depth = float(screw.get_dof_positions()[0, slide]) - start[slide]

            def track():
                angle_now = float(Rotation.from_matrix(arm.tcp()[1]).as_euler("ZYX", degrees=True)[0])
                offset = Rotation.from_euler("z", angle_now-initial_yaw, degrees=True).apply(initial_offset)
                offset[2] = float(screw.get_dof_positions()[0, slide]) - start[slide] - start_depth
                return offset - initial_offset

            ramp(world, arm, grasp + initial_offset + [0., 0., start_depth], yaw=final_yaw,
                 duration=5.2, hold=1.35, sample=record, track=track)
        else:
            final_yaw = initial_yaw
        phase = 3
        arm.set_jaws(arm.open_width)
        ramp(world, arm, arm.tcp()[0], yaw=final_yaw, duration=.4, hold=.3, sample=record)
        ramp(world, arm, above, yaw=final_yaw, duration=.7, hold=.75, sample=record)
        phase = 0
        ramp(world, arm, cell["home"], duration=2.0, hold=1.6, sample=record)
        axes = (index, slide)
        end = screw.get_dof_positions()[0].cpu().numpy()[list(axes)]
    finally:
        subscription = None
    series = np.asarray(history)
    turns = -(series[:, 1]-start[index]) / (2*np.pi)
    insertion = start[slide] - series[:, 2]
    residual = float(np.sqrt(np.mean((insertion - PITCH*turns)**2)))
    both = (series[:, 3:5] > 1e-7).all(axis=1)
    turning = series[:, 5] == 2
    per_step = np.r_[0., -np.diff(series[:, 1])]
    grip_deg = float(np.degrees(per_step[both & turning].sum()))
    angle, depth = start[list(axes)] - end
    turn_ticks = int(turning.sum())
    gripping_ticks = int((both & turning).sum())
    contact_fraction = gripping_ticks / turn_ticks if turn_ticks else 0.
    stop_speed = arm.stop_speed()
    passed = bool(abs(angle) <= .02 and abs(depth) <= .00006 and not both.any()) if no_contact else bool(
        depth >= SCREW_ADVANCE-.000075 and np.degrees(angle) >= 90 and grip_deg >= 65
        and contact_fraction >= .95 and residual <= .00014 and stop_speed <= .12
    )
    np.savez_compressed(output / "trace.npz", samples=series, turns=turns, insertion_m=insertion,
                        fields=["time_s", "bolt_angle_rad", "axial_travel_m", "left_impulse_ns",
                                "right_impulse_ns", "phase", "tcp_x_m", "tcp_y_m", "tcp_z_m",
                                "bolt_x_m", "bolt_y_m", "bolt_z_m", "down_error_deg", "wrist_yaw_rad"])
    return {"passed": passed, "thread_pitch_m": PITCH, "rotation_deg": float(np.degrees(angle)),
            "seating_depth_m": float(depth), "seating_target_m": SCREW_ADVANCE,
            "both_fingers_on_head_while_turning_ticks": gripping_ticks,
            "both_fingers_contact_rotation_deg": grip_deg, "turn_dual_contact_fraction": contact_fraction,
            "grip_attempts": 0 if no_contact else 1, "pitch_fit_rms_m": residual,
            "final_arm_speed_rad_s": stop_speed,
            "spindle_actuation": "none", "model": "native_two_finger_grip_passive_helical_fixture",
            "no_contact_control": bool(no_contact)}

def execute(args, config):
    from isaacsim.core.api import World
    from isaacsim.core.simulation_manager import SimulationManager
    import omni.physics.tensors as tensors

    rope = args.task == "push_rope"
    dt = 1 / (120 if rope else 240)
    device = "cuda:0" if rope else "cpu"
    world = World(physics_dt=dt, rendering_dt=dt, stage_units_in_meters=1., backend="torch", device=device)
    SimulationManager.set_physics_sim_device(device)
    articulation, _, initial, asset = author_robot(world.stage, args.robot, Path(config["source_root"]),
                                                     Path(config.get("candidate", config["source_root"])))

    def initialize():
        world.reset()
        view = tensors.create_simulation_view("torch")
        view.set_subspace_roots("/")
        if rope and view.device_ordinal < 0:
            raise RuntimeError("Contact workcell needs a CUDA tensor view")
        new_arm = ContactArm(view, articulation, args.robot, initial)
        settle(world, .45)
        return view, new_arm

    _, calibration = initialize()
    calibration.initialize_mount()
    cell = layout(world, calibration, args.task)
    world.stage.GetRootLayer().Export(str(args.output / "workcell.usda"))
    simulation, arm = initialize()
    arm.offset, arm.mount_rotation = calibration.offset.copy(), calibration.mount_rotation.copy()
    run = push_rope if args.task == "push_rope" else fasten_screw
    data = run(world, arm, simulation, cell, args.output, args.control)
    return {**data,
            "robot": args.robot, "task": args.task, "robot_asset_name": asset.name,
            "mobile_base_docked": args.robot != "franka", "runtime_workpiece_pose_writes": 0}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--robot", choices=("franka", "r1pro", "quanta"), required=True)
    parser.add_argument("--task", choices=("push_rope", "fasten_screw"), required=True)
    parser.add_argument("--control", action="store_true")
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    args.output.mkdir(parents=True, exist_ok=True)
    from isaacsim import SimulationApp

    kit = Path(config["source_root"]) / "action2/isaacsim_physics_headless.kit"
    app = SimulationApp({"headless": True, "renderer": "", "multi_gpu": False, "limit_cpu_threads": 8,
                         "extra_args": ["--portable-root", str(args.output / "kit_runtime")]}, experience=str(kit))
    try:
        result = execute(args, config)
        encoded = json.dumps(result, indent=2, allow_nan=False)
        (args.output / "result.json").write_text(encoded + "\n")
        print(encoded, flush=True)
    except Exception:
        import traceback

        traceback.print_exc()
        raise
    finally:
        app.close()


if __name__ == "__main__":
    main()
