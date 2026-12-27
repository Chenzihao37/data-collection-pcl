"""Standalone bench test. Run A42_GPU_DYNAMICS=0 bash src/native.sh --vlm-smoke --rsi-env local/agent_api.env."""
import argparse
import json
import math
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "evidence/vlm_smoke_test"
PROJECT = Path("/home/user/work/_t1_assembly_porting_20261027/end_to_end/transport_working")
INTEGRATION = PROJECT / "integrations/a42"


def _factory(stage):
    from pxr import Gf, Usd, UsdGeom, UsdLux, UsdPhysics
    import pipergo2_central_geometry as geo

    scene = ROOT / "evidence/A42_PiperGo2_Central_Pre12_Live/factory_environment07.usda"
    environment = UsdGeom.Xform.Define(stage, "/World/Environment")
    environment.GetPrim().GetReferences().AddReference(str(scene), "/World/Environment")
    lights = stage.GetPrimAtPath("/World/Environment/Factory/Lights")
    if not lights or not lights.GetChild("DomeLight_01"):
        raise RuntimeError("Missing factory lighting")
    for prim in Usd.PrimRange(lights):
        if prim.HasAPI(UsdLux.LightAPI):
            light = UsdLux.LightAPI(prim)
            light.CreateExposureAttr(float(light.GetExposureAttr().Get() or 0.) + 1.)
    # Reproduce the measured live dome even when Lighting.usd resolves to
    # the asset's original 1000 intensity in a standalone stage.
    UsdLux.DomeLight(lights.GetChild("DomeLight_01")).CreateIntensityAttr(1.)
    floor = UsdGeom.Plane.Define(stage, "/World/Floor")
    floor.CreateAxisAttr("Z")
    floor.CreateWidthAttr(30.)
    floor.CreateLengthAttr(30.)
    floor.AddTranslateOp().Set(Gf.Vec3d(0., 0., geo.FLOOR_Z_M))
    UsdPhysics.CollisionAPI.Apply(floor.GetPrim())
    UsdGeom.Imageable(floor.GetPrim()).MakeInvisible()


def _camera_bench(stage, actor, view):
    """Mount the real robot at the corresponding certified inspection pose."""
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics
    import pipergo2_central_geometry as geo

    north = view == "verification_north"
    plan = geo.patrol_plan(actor, "verification" if north else "discovery")
    x, y, heading = plan["waypoints"][plan["inspection_indices"][-1 if north else 0]]
    yaw = math.remainder(heading, math.tau)
    if actor == "aliengo":
        path, base = geo.TRUNK.rsplit("/", 1)
        asset, height = geo.ALIEN_ASSET, .26
    else:
        path, base = "/World/R1Pro", "base_link"
        asset, height = geo.r1.ASSET, geo.r1.BASE_Z
    position = (x, y, height)
    body = UsdGeom.Xform.Define(stage, path)
    body.GetPrim().GetReferences().AddReference(str(asset))
    # Referenced links need root-layer specs for their first PhysX writeback.
    # Create empty overs before reset so capture need only author properties.
    root = stage.GetRootLayer()
    links = [p.GetPath() for p in Usd.PrimRange(body.GetPrim()) if p.HasAPI(UsdPhysics.RigidBodyAPI)]
    with Sdf.ChangeBlock():
        for link in links:
            Sdf.CreatePrimInLayer(root, link)
    body.ClearXformOpOrder()
    body.AddTranslateOp().Set(Gf.Vec3d(*position))
    body.AddRotateZOp().Set(math.degrees(yaw))
    joint = UsdPhysics.FixedJoint.Define(stage, "/World/CameraBench")
    joint.CreateBody1Rel().SetTargets([path + "/" + base])
    joint.CreateLocalPos0Attr(Gf.Vec3f(*position))
    joint.CreateLocalRot0Attr(Gf.Quatf(math.cos(yaw/2), 0., 0., math.sin(yaw/2)))
    if actor == "r1pro":
        # The virtual base chain precedes base_link. Keep its native articulation
        # root and constrain the physical base to the bench externally.
        joint.CreateExcludeFromArticulationAttr(True)
        for prim in Usd.PrimRange(body.GetPrim()):
            if prim.GetName().startswith("base_footprint_") and prim.HasAPI(UsdPhysics.RigidBodyAPI):
                mass = UsdPhysics.MassAPI.Apply(prim)
                mass.CreateMassAttr(3.)
                mass.CreateDiagonalInertiaAttr(Gf.Vec3f(.3))
            # The bare asset has zero drive stiffness. Lock the parked posture
            # during settling so the torso and the real ZED mount stay upright.
            for joint_type in (UsdPhysics.RevoluteJoint, UsdPhysics.PrismaticJoint):
                if prim.IsA(joint_type):
                    axis = joint_type(prim)
                    axis.CreateLowerLimitAttr(0.)
                    axis.CreateUpperLimitAttr(0.)
        path += "/base_footprint_x"
    return path, base, position, yaw


def _case_label(args):
    if args.actor == "aliengo" and args.view == "discovery":
        return args.case
    return f"{args.case}_{args.view}"


def _settled_view(stage, args, report):
    from carb.settings import get_settings
    from isaacsim.core.api import World
    from isaacsim.core.prims import SingleArticulation
    from isaacsim.core.simulation_manager import SimulationManager
    from pxr import UsdGeom
    import numpy as np
    import central_perception as vision
    import pipergo2_central_geometry as geo

    SimulationManager.enable_fabric(False)
    UsdGeom.SetStageUpAxis(stage, "Z")
    UsdGeom.SetStageMetersPerUnit(stage, 1.)
    world = World(physics_dt=1/240, rendering_dt=1/60, backend="numpy", device="cpu", stage_units_in_meters=1.)
    _factory(stage)
    beam_paths = geo.prepare_central_debris_usd(stage)["resolved_body_paths"]
    if args.case == "clear":
        # Configure the empty lane before the single reset in this world.
        for path in beam_paths:
            if not stage.RemovePrim(path) or stage.GetPrimAtPath(path):
                raise RuntimeError(f"Failed to clear bench debris: {path}")
    path, base, position, yaw = _camera_bench(stage, args.actor, args.view)
    actor = world.scene.add(SingleArticulation(path, name=args.actor, reset_xform_properties=False))
    settings = get_settings()
    mirroring = ("/physics/updateToUsd", "/physics/updateVelocitiesToUsd")
    for key in mirroring:
        settings.set_bool(key, False)
    world.reset()
    if any(settings.get(key) is not False for key in mirroring):
        raise RuntimeError("Expected headless measurement with USD mirroring disabled")
    report.update(physics_dt_s=world.get_physics_dt(),
                  gpu_dynamics_enabled=bool(world.get_physics_context().is_gpu_dynamics_enabled()))
    if world.get_physics_context().is_gpu_dynamics_enabled() or not math.isclose(
            world.get_physics_dt(), 1/240, rel_tol=1e-6):
        raise RuntimeError("Expected CPU dynamics at 240 Hz")
    start = int(world.current_time_step_index)
    for _ in range(360):
        world.step(render=False)
    ticks = int(world.current_time_step_index) - start
    report.update(inspection_ticks=ticks, initial_physics_index=start)
    if ticks != 360:
        raise RuntimeError("Invalid inspection interval")
    camera = vision.onboard_camera(args.actor)
    view = actor._articulation_view
    body = vision.link_transform(view, base)
    measured_yaw = math.atan2(body[1, 0], body[0, 0])
    if not np.allclose(body[:3, 3], position, atol=.005) or abs(math.remainder(yaw-measured_yaw, math.tau)) > .01:
        raise RuntimeError("Bench robot moved")
    link = vision.link_transform(view, camera["link"])
    base_path = view._physics_view.link_paths[0][list(view.body_names).index(base)]
    verify_bodies = [(base_path, lambda: vision.link_pose(view, base))]
    # USD still holds the spawn transforms. Measure the settled lane from the
    # live rigid-body tensor, retaining that same view through the capture.
    in_lane = []
    if args.case == "blocked":
        debris = SimulationManager.get_physics_sim_view().create_rigid_body_view(beam_paths)
        if sorted(debris.prim_paths) != sorted(beam_paths):
            raise RuntimeError("Incomplete bench debris tensor view")
        for i, path in enumerate(debris.prim_paths):
            def beam_pose(i=i):
                return debris.get_transforms()[i]

            verify_bodies.append((path, beam_pose))
            mesh = UsdGeom.Mesh.Get(stage, path + "/mesh")
            tf = vision.transform(beam_pose())
            vertices = np.asarray(mesh.GetPointsAttr().Get(), float) @ tf[:3, :3].T + tf[:3, 3]
            if vision.intersects_corridor(vertices):
                in_lane.append(path.rsplit("/", 1)[-1])
    report["measured_lane_objects"] = sorted(in_lane)
    if len(in_lane) != (3 if args.case == "blocked" else 0):
        raise RuntimeError("Unexpected settled test scene")
    return world, actor, camera, link, verify_bodies


def _spec_text(layer, path):
    spec = layer.GetPrimAtPath(path)
    return spec.GetAsText() if spec is not None else None


def _session_snapshot(session):
    # Kit updates viewport handles under /Render. Preserve the order and text of all other roots.
    roots = [p for p in session.rootPrims if p.name != "Render"]
    names = [p.name for p in roots]
    others = [p.GetAsText() for p in roots if p.name != "World"]
    return _spec_text(session, "/World"), names, others


def _world_prims(layer):
    world = layer.GetPrimAtPath("/World")
    pending = [world] if world else []
    paths = set()
    while pending:
        prim = pending.pop()
        paths.add(str(prim.path))
        pending.extend(prim.nameChildren)
    return paths


def run(stage, args, report):
    import numpy as np
    import central_perception as vision

    world, actor, camera, link, verify_bodies = _settled_view(stage, args, report)
    pose = link @ camera["camera_to_link"]
    report.update(stage="rendering", usd_synced_to_physx=False,
                  post_capture_tensors_valid=False, post_capture_physics_ticks=0)
    start = int(world.current_time_step_index)
    root, session = stage.GetRootLayer(), stage.GetSessionLayer()
    before_session = _session_snapshot(session)
    before_world_prims = _world_prims(root)
    try:
        report["capture"] = vision.capture_png(stage, world, camera, pose, OUT, 1 if args.case == "blocked" else 2,
                                               args.actor, _case_label(args), report["inspection_ticks"],
                                               verify_bodies=verify_bodies)
        for path, getter in verify_bodies:
            vision._check_usd_translation(stage, path, getter())
        report["usd_synced_to_physx"] = True
    finally:
        # PhysX updates root xformOps. Only Kit's /Render subtree may change in the session.
        after_world_prims = _world_prims(root)
        report["session_layer_restored"] = before_session == _session_snapshot(session)
        report["root_world_unchanged"] = before_world_prims == after_world_prims
        report["layers_restored"] = (report["session_layer_restored"] and report["root_world_unchanged"]
                                     and not any(p.startswith("/World/A42Patrol")
                                                 for p in after_world_prims | _world_prims(session)))
        report["capture_physics_ticks"] = int(world.current_time_step_index) - start
        if not report["layers_restored"] or report["capture_physics_ticks"]:
            raise RuntimeError("Capture changed the stage or physics clock")
    report["stage"] = "post_capture_physics"
    try:
        for _ in range(10):
            world.step(render=False)
    finally:
        report["post_capture_physics_ticks"] = int(world.current_time_step_index) - start
    if report["post_capture_physics_ticks"] != 10:
        raise RuntimeError("Invalid post-capture physics interval")
    post_link = vision.link_transform(actor._articulation_view, camera["link"])
    if (not np.isfinite(post_link).all() or np.linalg.norm(post_link[:3, 3] - link[:3, 3]) > .005
            or not np.allclose(post_link[:3, :3], link[:3, :3], rtol=0., atol=.005)):
        raise RuntimeError("Invalid post-capture bench link pose")
    for path, getter in verify_bodies:
        body_pose = np.asarray(getter())
        if body_pose.shape != (7,) or not np.isfinite(body_pose).all():
            raise RuntimeError(f"Invalid post-capture tensor pose: {path}")
    report["post_capture_tensors_valid"] = True
    report["stage"] = "online_inspection"
    result = report["vlm_inspection"] = vision.online_inspection(report["capture"], args.rsi_env)
    report["passed"] = result["corridor_clear"] is (args.case == "clear")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=("blocked", "clear"), required=True)
    parser.add_argument("--rsi-env", type=Path, required=True)
    parser.add_argument("--actor", choices=("aliengo", "r1pro"), default="aliengo")
    parser.add_argument("--view", choices=("discovery", "verification_north"), default="discovery")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    label = _case_label(args)
    file = OUT / (label + ".json" if label == args.case else f"{args.actor}_{label}.json")
    if file.exists() and json.loads(file.read_text()).get("passed"):
        raise FileExistsError("Archive earlier successful camera evidence first")
    report = dict(passed=False, case=args.case, actor=args.actor, view=args.view, physics_hz=240, stage="gpu_preflight")
    file.write_text(json.dumps(report))
    app = None
    try:
        if os.environ.get("A42_GPU_DYNAMICS") != "0":
            raise ValueError("Set A42_GPU_DYNAMICS=0")
        sys.path.extend([str(PROJECT), str(INTEGRATION)])
        import ctypes
        if ctypes.CDLL("libcuda.so.1").cuInit(0) != 0:
            raise RuntimeError("No accessible NVIDIA GPU for Isaac Sim RTX camera rendering")
        report["stage"] = "starting_kit"
        from isaacsim import SimulationApp
        sdk = Path(os.environ["ISAAC_SIM_ROOT"])
        # native.sh launches a fresh Kit process and USD stage for each case.
        runtime = ROOT / "cache/vlm_kit_runtime"
        runtime.mkdir(parents=True, exist_ok=True)
        app = SimulationApp(dict(headless=True, active_gpu=0, renderer="RayTracedLighting",
            multi_gpu=False, limit_cpu_threads=4, enable_crashreporter=False, fast_shutdown=False,
            extra_args=["--ext-folder", str(sdk/"extsDeprecated"), "--portable-root",
                        str(runtime), "--/app/settings/persistent=false"]),
            experience=str(INTEGRATION/"native_render_51.kit"))
        import omni.usd
        report["stage"] = "camera_test"
        run(omni.usd.get_context().get_stage(), args, report)
        report["stage"] = "complete"
    except Exception as exc:
        report["error"] = type(exc).__name__ + ": " + str(exc)
    finally:
        file.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
        if app:
            app.close(wait_for_replicator=False)
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
