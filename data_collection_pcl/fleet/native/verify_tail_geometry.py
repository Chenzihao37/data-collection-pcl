"""Measure receiver clearances from every recorded pick, carry, turn and placement sample."""
import argparse
import json
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation

from compact_geometry07 import load_geometry
import screen_single_robot_noreverse as g
from screen_post_geometry import Distances, STAND


def measured_ticks(run, manifest, trace, start):
    path = run/trace["file"]
    body,prop = trace["body_paths"],trace["prop_paths"]
    if (body!=[p for a in manifest["actors"] for p in a["body_paths"]] or prop!=manifest["prop_paths"]
            or trace["dtype"]!="<f8" or trace["first_step"]!=start or trace["last_step"]!=manifest["last_physics_step"]
            or trace["rows"]!=trace["last_step"]-start+1 or g.digest(path)!=trace["sha256"]):
        raise ValueError("Invalid native receiver pose stream or inventory")
    poses = np.memmap(path,mode="r",dtype="<f8").reshape(trace["rows"],1+7*len(body)+16*len(prop))
    if not np.array_equal(poses[:,0],np.arange(start,trace["last_step"]+1)):
        raise ValueError("Missing native receiver physics tick")
    cut = 1+7*len(body)
    # Cross-check the independent presentation recorder on every common sample.
    frames = run/manifest["frames"]["file"]
    if g.digest(frames)!=manifest["frames"]["sha256"]:
        raise ValueError("Presentation poses have changed")
    with frames.open("rb") as stream:
        for line in stream:
            f = json.loads(line)
            if f["physics_step"]>=start:
                row = poses[f["physics_step"]-start]
                if (not np.allclose(row[1:cut].reshape(-1,7),[f["body_world_pose7_xyzw"][p] for p in body],rtol=0.,atol=1e-6)
                        or not np.allclose(row[cut:].reshape(-1,4,4),[f["prop_world_matrix4x4"][p] for p in prop],rtol=0.,atol=1e-6)):
                    raise ValueError("Independent native and presentation pose streams disagree")
    for i,row in enumerate(poses):
        links = row[1:cut].reshape(-1,7)
        matrices = np.broadcast_to(np.eye(4),(len(body),4,4)).copy()
        matrices[:,:3,:3] = Rotation.from_quat(links[:,3:]).as_matrix()
        matrices[:,:3,3] = links[:,:3]
        yield start+i,dict(zip(body,matrices))|dict(zip(prop,row[cut:].reshape(-1,4,4)))


def verify(run):
    report = g.read(run/"report.json")
    manifest = g.read(run/"recording_manifest.json")
    geometry = g.read(run/"scene_geometry_ready.json")
    if not (manifest["status"]=="closed" and report["post_verification"]["passed"]
            and report["protected_sources_unchanged"] and report["tail_initialization"]["first_frame_verified"]):
        raise ValueError("A finalized native tail and verified seed are required")
    if not geometry["complete_factory_environment"] or g.digest(run/"scene_geometry.json")!=geometry["sha256"]:
        raise ValueError("Measured geometry differs from the complete native scene")
    data = load_geometry(run/"scene_geometry.json")
    meshes = [g.Mesh(r) for r in data["visible_meshes"]]
    del data
    if len(meshes)!=geometry["meshes"] or len(meshes)!=2719:
        raise ValueError("Incomplete mesh inventory")
    ground = set(g.read(g.CERT)["input_geometry"]["support_surfaces"])
    qrows = [m for m in meshes if m.kind=="e2e_logistics:quanta_finished"]
    cartrows = [m for m in meshes if m.kind in {"e2e_logistics:zm_robot","owned_cart_display"}]
    cargo = [m for m in meshes if m.kind in g.LOAD]
    moving = set(qrows+cartrows+cargo)
    other = [m for m in meshes if m not in moving and m.path not in ground]
    fixed = g.partition_static([m for m in other if m.kind=="factory_environment" or "FinishedStand" in m.path])
    static = g.measured(fixed,{},stationary=True)
    dynamic = [m for m in other if m.kind!="factory_environment" and "FinishedStand" not in m.path]
    racks = static.subset(lambda m: "rack" in m.path.lower())
    stand = static.subset(lambda m:m.path==STAND)
    actions = {r["id"]:r for r in report["actions"]}
    start = actions[120]["physics_step_start"]
    place = actions[121]["result"]
    lift_end = place["lift"]["snapshots"][-1]["control_tick"]
    step_end = lift_end + place["base_to_stand"]["steps"]-1
    turn_end = step_end + place["east_turn"]["steps"]
    limits = ((actions[121]["physics_step_start"],"receive"),(lift_end,"mast_lift"),
              (step_end,"base_to_stand"),(turn_end,"east_turn"),(manifest["last_physics_step"],"stand_placement_and_hold"))
    checks, arms = {},{}
    base_path = "/World/T1QuantaFinished/base_link/base_link"
    gap = float("inf")
    trace = report["receiver_pose_trace"]
    world,nfixed = None,len(static.meshes)
    for tick,poses in measured_ticks(run,manifest,trace,start):
        phase = next(name for end,name in limits if tick<=end)
        cart = g.measured(cartrows,poses)
        deck = cart.subset(lambda m:m.path==g.DECK+"/Top")
        other_now = g.measured(dynamic,poses,stationary=True)
        if world is None:
            world = g.combine(static,other_now)
        else:
            world.m[nfixed:],world.lo[nfixed:],world.hi[nfixed:] = other_now.m,other_now.lo,other_now.hi
            for i in tuple(world.objects):
                if i>=nfixed:
                    del world.objects[i]
        if phase not in checks:
            checks[phase] = Distances(world,cart,deck if phase=="receive" else stand,racks)
            arms[phase] = g.Minimum()
        measure = checks[phase]
        measure.world,measure.cart = world,cart
        if phase=="receive":
            measure.support = deck
        robot = g.measured(qrows,poses)
        measure.sample(robot,g.measured(cargo,poses),tick)
        arms[phase].check(robot.subset(lambda m:"arm_" in m.body),cart,tick)
        if phase=="stand_placement_and_hold":
            gap = min(gap,float(poses[base_path][1,3]-deck.hi[0,1]))
    if set(checks)!={k for _,k in limits}:
        raise ValueError("Frame stream changed or a measured segment is missing")
    phases = {}
    for name,check in checks.items():
        phases[name] = dict(check.result(),arm_to_cart=arms[name].result(.000001))
    passed = gap>=.45 and all(phase.get("signed_board_to_support_gap_mm",0.)>=0.
                              and all(v["passed"] for v in phase.values() if isinstance(v,dict))
                              for phase in phases.values())
    result = dict(passed=passed,source=run.name,frames_sha256=manifest["frames"]["sha256"],geometry_sha256=geometry["sha256"],
        scene_meshes=len(meshes),physics_hz=240,measured_sample_stride_ticks=1,
        receiver_pose_trace_sha256=trace["sha256"],measured_ticks=trace["rows"],
        cutoff_steps=dict((name,end) for end,name in limits),clearances_mm=phases,
        minimum_placement_center_to_deck_edge_mm=1000*gap,
        intended_pairs="Ground support, board/support seating and matched handle engagement. Board/support is also measured separately.")
    if not passed:
        raise RuntimeError("Measured native receiver clearance failed: "+str(phases))
    return result


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source",type=Path)
    run = parser.parse_args().source.resolve(strict=True)
    result = verify(run)
    path = run/"measured_receiver_clearances.json"
    path.with_suffix(".tmp").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    path.with_suffix(".tmp").replace(path)
    print(path,flush=True)
