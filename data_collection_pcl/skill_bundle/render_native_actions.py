"""Build clean Isaac videos from the managed native scene recordings."""

from __future__ import annotations

import argparse
import bisect
import json
import math
import subprocess
import sys
from pathlib import Path

from drawer_video_shots import DRAWER_TOOL, make_shots
from recording_io import RESOLUTION, read, sha256

FPS = 25
HOLD_IN = 9
HOLD_OUT = 13
CAMERAS = {
    "cart": ((1.48, -4.24, 0.37), (1.92, -6.25, 2.20), 36),
    "quanta": ((2.80, -2.10, 0.92), (5.03, -0.03, 2.57), 33),
    "franka": ((0.22, 0.0, 0.69), (1.52, -1.66, 1.33), 39),
    "ur5e": ((0.20, 0.0, 0.76), (1.62, -1.84, 1.46), 39),
    "aliengo": ((0.16, 0.0, 0.36), (1.72, -1.9, 1.28), 41),
    "g1": ((0.10, 0.0, 0.68), (2.16, -2.31, 1.61), 35),
    "pipergo2": ((0.16, 0.0, 0.47), (1.82, -1.98, 1.38), 39),
    "r1pro": ((0.17, 0.02, 0.84), (2.23, -2.37, 1.68), 32),
    "drone_demo": ((0.05, 0.0, 1.84), (0.48, -0.64, 2.17), 53),
}


def load_pose_samples(trace, metadata, caller_id):
    frames = [json.loads(line) for line in trace.read_text().splitlines()]
    if len(frames) < 2 or any(b["tick"] <= a["tick"] for a, b in zip(frames, frames[1:])):
        raise ValueError(f"Missing or invalid pose samples for {caller_id}")
    if not all(len(frame["poses"]) == len(metadata["body_paths"]) for frame in frames):
        raise ValueError(f"Incomplete pose samples for {caller_id}")
    return frames


def load_published_recording(path):
    from artifact_store import read_artifact

    reference = read(path)
    directory, manifest = read_artifact(reference["root"], reference["id"], "recording")
    data = manifest["data"]
    trace_file = f"native_scene/{data['trace_name']}.jsonl"
    if (data["record"] != reference["record"]
            or manifest["files"][trace_file]["sha256"] != reference["trace_sha256"]):
        raise ValueError("Published recording differs from the admitted render job")
    scene = directory / "native_scene"
    metadata = read(scene / "scene.json")
    metadata["generated_scene"] = True
    action = {**data["record"], "before": metadata["initial_state"], "catalog_fixtures": True}
    identity = action["admission"]["data"]["invocation_id"]
    trace = directory / trace_file
    return scene / "scene.usdc", metadata, [(action, load_pose_samples(trace, metadata, identity), trace)]


def load_recording(folder):
    published = folder / "recording-artifact.json"
    if published.is_file():
        return load_published_recording(published)
    report = read(folder / "calls.json")
    name = f"native-{report['profile']}"
    generated = report["runtime"]["profile"] == "native-quanta-scene" and report["profile"] == "quanta"
    if not report["passed"] or (
        not generated and report["runtime"]["profile"] not in {name, name + "-pick-place"}
    ):
        raise ValueError(f"No successful managed native calls in {folder}")
    native = Path(read(folder / "native.json")["native"])
    scene = native / "native_scene"
    private_calls = read(native / "invocations.json")
    metadata = read(scene / "scene.json")
    metadata["generated_scene"] = generated
    series = []
    for action in report["actions"]:
        identity = action["admission"]["data"]
        caller_id = f"{identity['invocation_id']}/{identity['attempt_id']}"
        matches = [item for item in private_calls.values() if item["caller_id"] == caller_id]
        if len(matches) != 1:
            raise ValueError(f"No unique native receipt for {caller_id}")
        native_call = matches[0]
        if native_call["result"]["outputs"] != action["result"]["outputs"]:
            raise ValueError(f"Native receipt differs from Gateway receipt for {caller_id}")
        trace_name = native_call["invocation_id"]
        if generated:
            execution = native_call["result"]["outputs"]["execution"]
            generated_name = {"a42.quanta.pick_tray_in_scene": "scene-walk-pick", DRAWER_TOOL: "scene-cross-table-drawer"}
            trace_name = generated_name.get(native_call["tool_id"])
            if trace_name is None or execution.get("recording_name") != trace_name:
                raise ValueError("Expected the measured Quanta scene trace for the recorded tool")
            action = {**action, "before": metadata["initial_state"],
                      "catalog_fixtures": (folder / "asset_search.json").is_file()}
        trace = scene / (trace_name + ".jsonl")
        if action["tool"] == DRAWER_TOOL and sha256(trace) != execution.get("recording_sha256"):
            raise ValueError("Drawer replay trace differs from the accepted native run")
        series.append((action, load_pose_samples(trace, metadata, caller_id), trace))
    return scene / "scene.usdc", metadata, series


def load_contact_trial(folder):
    report = read(folder / "contact_trial.json")
    if report["profile"] != "pipergo2" or report.get("bilateral_contact_while_lifted_frames", 0) < 8:
        raise ValueError("Expected a measured PiperGo2 grasp trial with contact lift evidence")
    scene = folder / "native_scene"
    metadata = read(scene / "scene.json")
    trace = scene / "trial.jsonl"
    frames = [json.loads(line) for line in trace.read_text().splitlines()]
    action = {"tool": "a42.pipergo2.contact_trial", "arguments": {}, "before": metadata["initial_state"]}
    return scene / "scene.usdc", metadata, [(action, frames, trace)]


def texture_architecture(stage, floor_texture, wall_texture=None, *,
                         floor_tint=(0.30, 0.52, 0.73), wall_tint=(0.72, 0.62, 0.49),
                         floor_tile_m=2.1, wall_tile_m=2.7):
    """Apply tiled materials in the render session to the generated box surfaces."""
    from pxr import Gf, Sdf, UsdGeom, UsdShade, Vt

    def material(name, path, tint, roughness):
        result = UsdShade.Material.Define(stage, f"/A42Video/Architecture/{name}")
        shader = UsdShade.Shader.Define(stage, f"{result.GetPath()}/Surface")
        shader.CreateIdAttr("UsdPreviewSurface")
        shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(roughness)
        shader.CreateOutput("surface", Sdf.ValueTypeNames.Token)
        result.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
        uvs = UsdShade.Shader.Define(stage, f"{result.GetPath()}/UVs")
        uvs.CreateIdAttr("UsdPrimvarReader_float2")
        uvs.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("st")
        uvs.CreateOutput("result", Sdf.ValueTypeNames.Float2)
        texture = UsdShade.Shader.Define(stage, f"{result.GetPath()}/Texture")
        texture.CreateIdAttr("UsdUVTexture")
        texture.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath(str(path)))
        texture.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set("sRGB")
        texture.CreateInput("scale", Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(*tint, 1.0))
        for axis in ("wrapS", "wrapT"):
            texture.CreateInput(axis, Sdf.ValueTypeNames.Token).Set("repeat")
        texture.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(uvs.ConnectableAPI(), "result")
        texture.CreateOutput("rgb", Sdf.ValueTypeNames.Float3)
        shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(
            texture.ConnectableAPI(), "rgb")
        return result

    architecture = stage.GetPrimAtPath("/World/Architecture")
    children = architecture.GetChildren() if architecture else ()
    surfaces = [prim for prim in children if prim.IsA(UsdGeom.Cube)
                and (prim.GetName() == "Floor" or wall_texture and prim.GetName().endswith("Wall"))]
    if not any(prim.GetName() == "Floor" for prim in surfaces) or (wall_texture and len(surfaces) < 2):
        raise ValueError("Expected a generated floor and walls to texture")
    floor = material("FloorMaterial", floor_texture, floor_tint, 0.48)
    wall = material("WallMaterial", wall_texture, wall_tint, 0.78) if wall_texture else None
    cache = UsdGeom.XformCache()
    faces = ((3, 2, 1, 0), (4, 5, 6, 7), (0, 1, 5, 4),
             (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7))
    for prim in surfaces:
        transform = cache.GetLocalToWorldTransform(prim)
        half = UsdGeom.Cube(prim).GetSizeAttr().Get() / 2
        points = [transform.Transform(Gf.Vec3d(x * half, y * half, z * half))
                  for z in (-1, 1) for x, y in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
        mesh = UsdGeom.Mesh.Define(stage, f"/A42Video/Architecture/{prim.GetName()}")
        mesh.CreatePointsAttr().Set([Gf.Vec3f(p) for p in points])
        mesh.CreateFaceVertexCountsAttr().Set([4] * len(faces))
        mesh.CreateFaceVertexIndicesAttr().Set([i for face in faces for i in face])
        mesh.CreateSubdivisionSchemeAttr().Set(UsdGeom.Tokens.none)
        uv = []
        is_floor = prim.GetName() == "Floor"
        tile_m = floor_tile_m if is_floor else wall_tile_m
        for a, b, _, d in faces:
            width = (points[b] - points[a]).GetLength() / tile_m
            height = (points[d] - points[a]).GetLength() / tile_m
            uv.extend([Gf.Vec2f(0, 0), Gf.Vec2f(width, 0),
                       Gf.Vec2f(width, height), Gf.Vec2f(0, height)])
        UsdGeom.PrimvarsAPI(mesh).CreatePrimvar(
            "st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.faceVarying).Set(Vt.Vec2fArray(uv))
        UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(floor if is_floor else wall)
        UsdGeom.Imageable(prim).MakeInvisible()


def compose(stage, metadata, *, architecture_textures=None, factory_shell=None, source_lights=None):
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdShade

    profile = metadata["profile"]
    factory = source_lights is not None and profile in {"cart", "quanta"} and not metadata.get("generated_scene")
    session = stage.GetSessionLayer()
    if factory:
        session.subLayerPaths = [str(source_lights)]
    stage.SetEditTarget(session)
    robot = stage.GetPrimAtPath(metadata["robot_root"])
    if not robot or not any(
        prim.IsA(UsdGeom.Gprim) for prim in Usd.PrimRange(robot, Usd.TraverseInstanceProxies())
    ):
        raise RuntimeError(f"No visible model geometry composed for {profile}")
    inventory = Sdf.Path("/F14RestoredInventoryLights")
    for prim in list(stage.Traverse()):
        if prim.HasAPI(UsdLux.LightAPI):
            if factory and prim.GetPath().HasPrefix(inventory):
                light = UsdLux.LightAPI(prim)
                exposure = light.GetExposureAttr().Get() or 0.0
                light.CreateExposureAttr().Set(exposure - 2.3)
            else:
                prim.SetActive(False)
    namespace = "/A42Video"
    if architecture_textures:
        texture_architecture(stage, **architecture_textures)
    if factory_shell:
        from render_factory_shell import build_industrial_walls

        build_industrial_walls(stage, factory_shell)
    if not factory:
        dome = UsdLux.DomeLight.Define(stage, namespace + "/Fill")
        dome.CreateIntensityAttr(1050)
        key = UsdLux.DistantLight.Define(stage, namespace + "/Key")
        key.CreateIntensityAttr(1800)
        key.CreateAngleAttr(2)
        UsdGeom.Xformable(key).AddRotateXYZOp().Set(Gf.Vec3f(32, -24, -40))
        front = UsdLux.SphereLight.Define(stage, namespace + "/FrontFill")
        front.CreateIntensityAttr(450)
        front.CreateRadiusAttr(0.4)
        UsdGeom.Xformable(front).AddTranslateOp().Set(Gf.Vec3d(1.2, -1.5, 2.5))

    # Draw the mounts for the fixed fixture pads in the presentation session.
    # The mounted surfaces and all recorded physics stay at their native poses.
    cache = UsdGeom.XformCache()
    for index in range(2):
        pad = stage.GetPrimAtPath(f"/World/A42TrialStation{index}")
        if not pad:
            continue
        center = cache.GetLocalToWorldTransform(pad).ExtractTranslation()
        low = 0.0 if profile == "pipergo2" else 0.4
        high = center[2] - 0.019
        mount = UsdGeom.Cube.Define(stage, f"{namespace}/FixtureMount{index}")
        mount.CreateSizeAttr(1.0)
        mount.AddTranslateOp().Set(Gf.Vec3d(center[0], center[1], (low + high) / 2))
        mount.AddScaleOp().Set(Gf.Vec3d(0.026, 0.019, high - low))
        material = UsdShade.MaterialBindingAPI(pad).ComputeBoundMaterial()[0]
        if material:
            UsdShade.MaterialBindingAPI.Apply(mount.GetPrim()).Bind(material)

    # Only this anonymous presentation layer receives authored transforms.
    ops = []
    for name in metadata["body_paths"]:
        path = Sdf.Path(name)
        prim = stage.GetPrimAtPath(path)
        while prim and prim.IsInstanceProxy():
            for ancestor in reversed(path.GetPrefixes()):
                source = stage.GetPrimAtPath(ancestor)
                if source.IsInstance():
                    source.SetInstanceable(False)
                    break
            prim = stage.GetPrimAtPath(path)
        if not prim:
            raise RuntimeError(f"Recorded path did not compose: {path}")
        xform = UsdGeom.Xformable(prim)
        op = xform.AddTransformOp(opSuffix="a42MeasuredReplay")
        xform.SetXformOpOrder([op], resetXformStack=True)
        ops.append(op)

    camera = UsdGeom.Camera.Define(stage, namespace + "/Camera")
    camera.CreateFocalLengthAttr(CAMERAS[profile][2])
    camera.CreateHorizontalApertureAttr(36)
    camera.CreateVerticalApertureAttr(20.4)
    camera.CreateClippingRangeAttr(Gf.Vec2f(0.01, 100))
    return ops, camera, camera.AddTransformOp()


def aim_camera(profile, camera, transform, action, *, longer_walk=False, industrial_walls=False):
    from pxr import Gf

    target, eye, focal = CAMERAS[profile]
    if "_drawer_camera" in action:
        target, eye, focal = action["_drawer_camera"]
    elif action["tool"] == "a42.quanta.pick_tray_in_scene":
        state = action["before"]
        start_x, y, _ = state["position_xyz_m"]
        rack_x = state["tray_pose"][0][3]
        target = ((start_x + rack_x) / 2, y, 0.82)
        eye = (target[0] + 1.30, y - 2.9, 2.15)
        focal = 30
        if action.get("catalog_fixtures"):
            target = (target[0] + 0.10, y + 0.12, 0.87)
            eye = (target[0] + 0.42, y - 3.2, 2.26)
            focal = 27
        if industrial_walls:
            target = (target[0] + 0.10, y + 0.58, 1.28)
            eye = (target[0] + 0.62, y - 4.46, 2.60)
            focal = 31
    elif action["tool"].endswith(".pick_place"):
        if profile == "franka":
            target, eye, focal = (0.30, 0.05, 0.77), (0.90, -0.70, 1.20), 39
        elif profile == "ur5e":
            target, eye, focal = (0.56, 0.04, 0.68), (1.16, -0.67, 1.10), 38
        elif profile == "r1pro":
            sign = -1 if action["arguments"]["arm"] == "right" else 1
            target, eye, focal = (0.46, sign * 0.44, 1.34), (1.70, sign * 1.78, 2.02), 43
    elif action["tool"].endswith(".contact_trial"):
        target, eye, focal = (0.23, 0.02, 0.44), (1.14, -1.12, 1.05), 34
    if profile == "drone_demo" and abs(action["arguments"].get("dx_m", 0)) > 0.2:
        target, eye, focal = (0.17, 0.0, 1.90), (0.67, -1.06, 2.41), 42
    if profile in {"aliengo", "g1", "pipergo2", "r1pro"}:
        # Keep both the start and end of the longer route inside a fixed view.
        if not action["tool"].endswith(".pick_place"):
            shift = 0.31 if longer_walk else 0.12
            target = (target[0] + shift, target[1], target[2])
            eye = (eye[0] + shift, eye[1], eye[2])
            if longer_walk:
                focal *= 0.90
    if action["tool"].endswith(".set_gripper"):
        state = action["before"]
        if profile == "r1pro":
            side = action["arguments"]["arm"]
            target = state["eef_world_positions"][side]
            offset = (0.52, 0.55 if side == "left" else -0.55, 0.29)
        else:
            target = state["position_xyz_m"]
            offset = (0.50, -0.46, 0.25)
        eye = tuple(a + b for a, b in zip(target, offset, strict=True))
        focal = 48
    view = Gf.Matrix4d().SetLookAt(Gf.Vec3d(*eye), Gf.Vec3d(*target), Gf.Vec3d(0, 0, 1))
    transform.Set(view.GetInverse())
    camera.GetFocalLengthAttr().Set(focal)


def write_frame_transforms(ops, scales, frame):
    from pxr import Gf

    for op, scale, pose in zip(ops, scales, frame["poses"], strict=True):
        x, y, z, qx, qy, qz, qw = pose
        rotation = Gf.Matrix4d().SetRotate(Gf.Quatd(qw, Gf.Vec3d(qx, qy, qz)))
        matrix = Gf.Matrix4d().SetScale(Gf.Vec3d(*scale)) * rotation
        matrix.SetTranslateOnly(Gf.Vec3d(x, y, z))
        op.Set(matrix)


def render(folder, output, *, contact_trial=False, architecture_textures=None, factory_shell=None,
           managed_runtime=None, encoder=None, drawer_layout=None, drawer_camera="operation_detail"):
    from isaacsim import SimulationApp

    input_scene, metadata, series = (load_contact_trial if contact_trial else load_recording)(folder)
    holds = HOLD_IN, HOLD_OUT
    if drawer_layout is not None:
        if len(series) != 1 or series[0][0]["tool"] != DRAWER_TOOL:
            raise ValueError("Drawer camera planning needs one accepted drawer recording")
        action, frames, trace = series[0]
        series = [(shot, samples, trace) for shot, samples in make_shots(action, frames, metadata, drawer_layout, drawer_camera)]
        holds = 0, 0
    hold_in, hold_out = holds
    source_lights = None
    if managed_runtime:
        import fcntl

        experience = Path(__file__).with_name("measured_replay_render.kit")
        portable = managed_runtime
        portable.mkdir(parents=True, exist_ok=True)
        runtime_lock = (portable / "renderer.lock").open("a")
        fcntl.flock(runtime_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        ffmpeg = ["env", "-u", "LD_LIBRARY_PATH", "-u", "LD_PRELOAD", str(encoder)]
    else:
        from render_native_quanta import BASE, EXPERIENCE, FFMPEG, PROJECT

        experience = EXPERIENCE
        ffmpeg = [str(FFMPEG)]
        source_lights = BASE / "reference_inventory_lights.usda"
        sys.path.insert(0, str(PROJECT / "end_to_end/transport_working/scripts"))
        import render_runtime

        render_runtime.RUNTIME = EXPERIENCE.parent / "render-kit-runtime"
        portable, runtime_lock, _ = render_runtime.acquire()
    app = SimulationApp({
        "headless": True,
        "renderer": "RealTimePathTracing",
        "width": RESOLUTION[0],
        "height": RESOLUTION[1],
        "create_new_stage": False,
        "disable_viewport_updates": True,
        "multi_gpu": False,
        "sync_loads": True,
        "limit_cpu_threads": 6,
        "enable_crashreporter": False,
        "extra_args": ["--portable-root", str(portable), "--/app/settings/persistent=false"],
    }, experience=str(experience))
    try:
        import carb.settings
        import omni.timeline
        import omni.usd
        from PIL import Image

        if managed_runtime:
            from viewport_capture import NativeViewportCapture
        else:
            sys.path.insert(0, str(BASE))
            from native_capture import NativeViewportCapture

        settings = carb.settings.get_settings()
        for key, value in {
            "/rtx/post/motionblur/enabled": False,
            "/rtx/ecoMode/enabled": False,
            "/rtx/scenedb/skipMostLights": False,
            "/rtx/directLighting/sampledLighting/autoEnable": False,
            "/rtx/directLighting/sampledLighting/enabled": True,
            "/rtx/directLighting/domeLight/enabled": True,
        }.items():
            settings.set(key, value)
        context = omni.usd.get_context()
        if not context.open_stage(str(input_scene)):
            raise RuntimeError(f"Cannot open {input_scene}")
        ops, camera, camera_transform = compose(
            context.get_stage(), metadata, architecture_textures=architecture_textures,
            factory_shell=factory_shell, source_lights=source_lights)
        timeline = omni.timeline.get_timeline_interface()
        timeline.pause()
        capture = NativeViewportCapture(app, camera.GetPath(), RESOLUTION, output, settle_updates=3)
        profile = metadata["profile"]
        video = output / f"{profile}.mp4"
        temp = output / ".encoding.mp4"
        command = [
            *ffmpeg, "-hide_banner", "-loglevel", "error", "-n", "-f", "rawvideo", "-pix_fmt", "rgb24",
            "-s", "960x544", "-framerate", str(FPS), "-i", "-", "-an", "-c:v", "libx264", "-threads", "2",
            "-preset", "fast", "-crf", "18", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(temp),
        ]
        encoded = 0
        chapters = []
        longer_walk = sum(action["arguments"].get("distance_m", 0) for action, _, _ in series) > 0.5
        with subprocess.Popen(command, stdin=subprocess.PIPE) as encoder:
            for index, (action, frames, trace) in enumerate(series, start=1):
                aim_camera(profile, camera, camera_transform, action, longer_walk=longer_walk,
                           industrial_walls=factory_shell is not None)
                start = encoded
                ticks = [frame["tick"] for frame in frames]
                rate = metadata["timeline_hz"]
                live_frames = 1 + math.ceil((ticks[-1] - ticks[0]) / rate * FPS)
                previous = None
                rgb = None
                for i in range(live_frames):
                    sample = bisect.bisect_right(ticks, ticks[0] + i * rate / FPS + 1e-6) - 1
                    if sample != previous:
                        write_frame_transforms(ops, metadata["world_scales"], frames[sample])
                        timeline.set_current_time(encoded / FPS)
                        if i == 0:
                            capture.warmup(12)
                        rgb = capture.capture_rgb()
                        if not rgb.any():
                            raise RuntimeError("Native viewport produced a blank frame")
                    if i == 0:
                        Image.fromarray(rgb).save(output / f"{index:02d}_start.png")
                        for _ in range(hold_in):
                            encoder.stdin.write(rgb.tobytes())
                        encoded += hold_in
                    encoder.stdin.write(rgb.tobytes())
                    encoded += 1
                    previous = sample
                Image.fromarray(rgb).save(output / f"{index:02d}_end.png")
                for _ in range(hold_out):
                    encoder.stdin.write(rgb.tobytes())
                encoded += hold_out
                chapters.append(dict(
                    tool=action["tool"], arguments=action["arguments"],
                    invocation_id=action.get("admission", {}).get("data", {}).get("invocation_id"),
                    start_frame=start, end_frame=encoded, pose_samples=len(frames),
                    source_trace=str(trace), source_trace_sha256=sha256(trace),
                    **action.get("_drawer_shot", {}),
                ))
                print(f"{profile} {action['tool']} rendered {encoded - start} frames", flush=True)
            encoder.stdin.close()
            if encoder.wait():
                raise RuntimeError("Video encoder failed")
        subprocess.run([*ffmpeg, "-v", "error", "-xerror", "-i", str(temp), "-f", "null", "-"], check=True)
        temp.rename(video)
        (output / "video.json").write_text(json.dumps(dict(
            profile=profile, video=str(video), sha256=sha256(video), frames=encoded, fps=FPS,
            duration_seconds=encoded / FPS, pose_source=metadata["pose_source"], chapters=chapters,
            source_scene=str(input_scene), physics_steps_during_render=0, on_frame_text=False,
            provenance="isolated native contact trial" if contact_trial else "PhyAgentOS managed native calls",
            visual_fixture_mounts=bool(context.get_stage().GetPrimAtPath("/A42Video/FixtureMount0")),
            architecture_textures={role: {"path": str(path), "sha256": sha256(path)}
                                   for role, path in (architecture_textures or {}).items() if role.endswith("_texture")},
            factory_shell_asset={"path": str(factory_shell), "sha256": sha256(factory_shell)} if factory_shell else None,
        ), indent=2) + "\n")
        print(video, flush=True)
    finally:
        app.close()
        runtime_lock.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recording", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--contact-trial", action="store_true")
    parser.add_argument("--floor-texture", type=Path)
    parser.add_argument("--wall-texture", type=Path)
    parser.add_argument("--factory-shell-asset", type=Path)
    parser.add_argument("--appearance", type=Path)
    parser.add_argument("--drawer-layout", type=Path)
    parser.add_argument("--drawer-camera", choices=("operation_detail", "overview"), default="operation_detail")
    parser.add_argument("--managed-runtime", type=Path)
    parser.add_argument("--encoder", type=Path)
    args = parser.parse_args()
    if (args.managed_runtime is None) != (args.encoder is None):
        parser.error("Specify both --managed-runtime and --encoder")
    if args.appearance and (args.floor_texture or args.wall_texture or args.factory_shell_asset):
        parser.error("Use either --appearance or explicit material asset paths")
    if args.drawer_layout and (args.appearance or args.floor_texture or args.wall_texture or args.factory_shell_asset):
        parser.error("Drawer video uses the recorded scene finishes")
    if args.factory_shell_asset and args.wall_texture:
        parser.error("Choose either a wall texture or the factory shell asset")
    if not args.factory_shell_asset and (args.floor_texture is None) != (args.wall_texture is None):
        parser.error("Specify both --floor-texture and --wall-texture")
    architecture_textures = None
    factory_shell = args.factory_shell_asset
    if args.appearance:
        architecture_textures = read(args.appearance)
        shell = architecture_textures.pop("factory_shell", None)
        if shell:
            factory_shell = Path(shell)
        for role in ("floor_texture", "wall_texture"):
            if role in architecture_textures:
                architecture_textures[role] = Path(architecture_textures[role]).resolve(strict=True)
    if args.floor_texture is not None:
        architecture_textures = {"floor_texture": args.floor_texture.resolve(strict=True)}
        if args.wall_texture:
            architecture_textures["wall_texture"] = args.wall_texture.resolve(strict=True)
    args.output.mkdir(parents=True, exist_ok=False)
    render(args.recording, args.output, contact_trial=args.contact_trial,
           architecture_textures=architecture_textures,
           factory_shell=factory_shell.resolve(strict=True) if factory_shell else None,
           managed_runtime=args.managed_runtime, encoder=args.encoder,
           drawer_layout=read(args.drawer_layout) if args.drawer_layout else None, drawer_camera=args.drawer_camera)


if __name__ == "__main__":
    main()
