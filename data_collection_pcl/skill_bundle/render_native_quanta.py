"""Render the factory fixture from a completed managed native Quanta invocation trace."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

from recording_io import RESOLUTION, read, sha256

WORK = Path("/home/user/work")
BASE = WORK / "a42_full_export_20261116_01"
PROJECT = WORK / "_t1_assembly_porting_20261027"
EXPERIENCE = PROJECT / "end_to_end/media_tools/measured_replay_render.kit"
FFMPEG = PROJECT / "visual_direct_export_20261030/ffmpeg_clean.sh"
FPS = 20
FRAME_TICKS = 12
FONT = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"


def source_trace(report_path, provider_run):
    report = read(report_path)
    if not report["passed"] or report["runtime"]["profile"] != "native-quanta":
        raise ValueError("A passing managed native-quanta report is required")
    native = provider_run / "native_runs/native"
    private_calls = read(native / "invocations.json")
    actions = report["actions"]
    for action in actions:
        ident = action["admission"]["data"]
        caller = f"{ident['invocation_id']}/{ident['attempt_id']}"
        matches = [call for call in private_calls.values() if call["caller_id"] == caller]
        if len(matches) != 1 or matches[0]["result"]["outputs"] != action["result"]["outputs"]:
            raise ValueError(f"Native invocation receipt mismatch for {caller}")
    native_report = read(native / "backend.json")
    # Dora can close its child after the two actions without a backend shutdown report.
    # Check the protected input hashes directly against the native startup inventory.
    for source, expected in native_report["source_files"].items():
        if sha256(Path(source)) != expected:
            raise ValueError(f"Native source was modified: {source}")
    config = read(provider_run / "private_config.json")
    recording = Path(config["recording"])
    manifest = read(recording / "recording_manifest.json")
    files = []
    for item in ("initial_scene", "initial_session"):
        path = recording / manifest[item]["file"]
        if sha256(path) != manifest[item]["sha256"]:
            raise ValueError(f"Factory snapshot checksum mismatch for {path}")
        files.append(path)
    asset = Path(config["candidate"]) / "assets/quanta_ex001_candidate.usdc"
    if sha256(asset) != native_report["source_files"][str(asset)]:
        raise ValueError("Quanta asset checksum mismatch")
    trace = native / "quanta_measurements.jsonl"
    lower = report["initial_state"]["world_step"] - FRAME_TICKS + 1
    upper = actions[-1]["after"]["world_step"]
    samples = [json.loads(line) for line in trace.read_text().splitlines()]
    samples = [row for row in samples if lower <= row["world_step"] <= upper]
    if len(samples) < 2 or any(
        b["world_step"] - a["world_step"] != FRAME_TICKS for a, b in zip(samples, samples[1:])
    ):
        raise ValueError("Native pose stream has missing samples")
    if {row["tray_owner"] for row in samples} != {"rack", "quanta_x1"}:
        raise ValueError("Native trace did not contain both custody states")
    return report, native_report, files, asset, samples, trace


def compose(stage, native_report, asset, body_names):
    from pxr import Gf, UsdGeom, UsdLux

    stage.SetEditTarget(stage.GetSessionLayer())
    for path in native_report["isolated_mobile_roots"]:
        prim = stage.GetPrimAtPath(path)
        if prim:
            prim.SetActive(False)
    for prim in list(stage.Traverse()):
        if prim.HasAPI(UsdLux.LightAPI):
            if prim.GetPath().HasPrefix("/F14RestoredInventoryLights"):
                light = UsdLux.LightAPI(prim)
                exposure = light.GetExposureAttr().Get() or 0.0
                light.CreateExposureAttr().Set(exposure - 4.0)
            else:
                prim.SetActive(False)

    robot_path = "/World/A42Integration/Quanta"
    robot = UsdGeom.Xform.Define(stage, robot_path)
    robot.GetPrim().GetReferences().AddReference(str(asset))
    operations = {}
    for body in body_names:
        path = f"{robot_path}/base_link/{body}"
        prim = stage.GetPrimAtPath(path)
        if not prim:
            raise RuntimeError(f"Recorded body is missing from the Quanta asset: {path}")
        xform = UsdGeom.Xformable(prim)
        op = xform.AddTransformOp(opSuffix="nativeReplay")
        xform.SetXformOpOrder([op], resetXformStack=True)
        operations[body] = op

    def box(path, size, center, color):
        cube = UsdGeom.Cube.Define(stage, path)
        cube.CreateSizeAttr(1.0)
        cube.AddTranslateOp().Set(Gf.Vec3d(*center))
        cube.AddScaleOp().Set(Gf.Vec3d(*size))
        cube.CreateDisplayColorAttr([Gf.Vec3f(*color)])

    fixture = native_report["fixture"]
    tray_path = "/World/A42Integration/Tray"
    tray = UsdGeom.Xform.Define(stage, tray_path).AddTransformOp()
    box(tray_path + "/Board", fixture["empty_tray_dimensions_m"], (0, 0, 0.006), (0.25, 0.45, 0.65))
    for side, center in fixture["local_handles_m"].items():
        box(tray_path + "/Handle_" + side, (0.12, 0.018, 0.018), center, (0.08, 0.12, 0.15))
    box("/World/A42Integration/Stand", (1.02, 0.72, 0.025), (3.4, -2.1, 0.7275), (0.34, 0.39, 0.43))

    camera = UsdGeom.Camera.Define(stage, "/World/A42Integration/Camera")
    camera.CreateFocalLengthAttr(33)
    camera.CreateHorizontalApertureAttr(36)
    camera.CreateVerticalApertureAttr(20.4)
    camera.CreateClippingRangeAttr(Gf.Vec2f(0.03, 100))
    view = Gf.Matrix4d().SetLookAt(Gf.Vec3d(5.03, -0.03, 2.57), Gf.Vec3d(2.80, -2.10, 0.92), Gf.Vec3d(0, 0, 1))
    camera.AddTransformOp().Set(view.GetInverse())
    return operations, tray, camera.GetPath()


def render(report_path, provider_run, output):
    report, native_report, snapshot, asset, samples, trace = source_trace(report_path, provider_run)
    from isaacsim import SimulationApp

    sys.path.insert(0, str(PROJECT / "end_to_end/transport_working/scripts"))
    import render_runtime

    render_runtime.RUNTIME = EXPERIENCE.parent / "render-kit-runtime"
    portable_root, runtime_lock, _ = render_runtime.acquire()
    app = SimulationApp(
        {
            "headless": True,
            "create_new_stage": False,
            "renderer": "RealTimePathTracing",
            "width": RESOLUTION[0],
            "height": RESOLUTION[1],
            "multi_gpu": False,
            "disable_viewport_updates": True,
            "sync_loads": True,
            "anti_aliasing": 3,
            "fast_shutdown": True,
            "limit_cpu_threads": 6,
            "extra_args": ["--portable-root", str(portable_root), "--/app/settings/persistent=false"],
        },
        experience=str(EXPERIENCE),
    )
    try:
        import carb.settings
        import omni.timeline
        import omni.usd
        from PIL import Image, ImageDraw, ImageFont
        from pxr import Gf

        sys.path.insert(0, str(BASE))
        from native_capture import NativeViewportCapture

        settings = carb.settings.get_settings()
        settings.set("/rtx/post/motionblur/enabled", False)
        settings.set("/rtx/ecoMode/enabled", False)
        settings.set("/rtx/scenedb/skipMostLights", False)
        settings.set("/rtx/directLighting/sampledLighting/autoEnable", False)
        settings.set("/rtx/directLighting/sampledLighting/enabled", True)
        settings.set("/rtx/directLighting/domeLight/enabled", True)
        context = omni.usd.get_context()
        if not context.open_stage(str(snapshot[0])):
            raise RuntimeError("Cannot load the recorded factory scene")
        stage = context.get_stage()
        stage.GetSessionLayer().subLayerPaths = [
            str(BASE / "reference_inventory_lights.usda"), str(snapshot[1])
        ]
        ops, tray, camera = compose(stage, native_report, asset, samples[0]["link_world_poses_xyzw"])
        timeline = omni.timeline.get_timeline_interface()
        timeline.pause()
        capture = NativeViewportCapture(app, camera, RESOLUTION, output, settle_updates=3)
        font = ImageFont.truetype(FONT, 23)
        small = ImageFont.truetype(FONT, 16)
        start = samples[0]["world_step"]
        pick_end = report["actions"][0]["after"]["world_step"]

        def frame(sample):
            step = sample["world_step"]
            for body, (x, y, z, qx, qy, qz, qw) in sample["link_world_poses_xyzw"].items():
                matrix = Gf.Matrix4d().SetRotate(Gf.Quatd(qw, Gf.Vec3d(qx, qy, qz)))
                matrix.SetTranslateOnly(Gf.Vec3d(x, y, z))
                ops[body].Set(matrix)
            poses = sample["tray_pose"]
            tray.Set(Gf.Matrix4d([[poses[j][i] for j in range(4)] for i in range(4)]))
            elapsed = (step - start) / 240
            timeline.set_current_time(elapsed)
            image = Image.fromarray(capture.capture_rgb())
            draw = ImageDraw.Draw(image, "RGBA")
            draw.rectangle((0, 0, 960, 63), fill=(9, 20, 35, 228))
            draw.rectangle((0, 500, 960, 544), fill=(9, 20, 35, 228))
            action = report["actions"][0 if step <= pick_end else 1]
            label = "拾取托盘" if step <= pick_end else "放回托盘"
            owner = "量子一号" if sample["tray_owner"] == "quanta_x1" else "货架"
            draw.text((16, 4), "PhyAgentOS · 量子一号 Isaac 工厂场景", font=font, fill="white")
            draw.text((17, 37), f"{label}  |  {action['tool']}", font=small, fill="#b4cdec")
            draw.text((657, 18), f"{elapsed:05.1f}s   托盘归属：{owner}", font=small, fill="#79e5c2")
            draw.text((17, 511), "原生动作实测位姿回放 · TCP 辅助持盘", font=small, fill="white")
            ident = action["admission"]["data"]["invocation_id"]
            draw.text((458, 511), ident, font=small, fill="#b4cdec")
            return image

        # A stationary-state image is saved early for inspection while the clip encodes.
        frame(samples[0]).save(output / "first.png")
        print("Rendered first native factory frame", flush=True)
        video = output / "phyagentos_quanta_native_replay.mp4"
        temporary = output / ".encoding.mp4"
        command = [str(FFMPEG), "-hide_banner", "-loglevel", "error", "-n", "-f", "rawvideo",
                   "-pixel_format", "rgb24", "-video_size", "960x544", "-framerate", str(FPS),
                   "-i", "-", "-an", "-c:v", "libx264", "-threads", "2", "-preset", "fast",
                   "-crf", "19", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(temporary)]
        with subprocess.Popen(command, stdin=subprocess.PIPE) as encoder:
            peak = max(range(len(samples)), key=lambda index: samples[index]["tray_pose"][2][3])
            for index, sample in enumerate(samples):
                image = frame(sample)
                if index == peak:
                    image.save(output / "lift.png")
                if index == len(samples) - 1:
                    image.save(output / "last.png")
                encoder.stdin.write(image.tobytes())
                if (index + 1) % 40 == 0:
                    print(f"Rendered {index + 1}/{len(samples)} native frames", flush=True)
            encoder.stdin.close()
            if encoder.wait():
                raise RuntimeError("The native replay encoder failed")
        subprocess.run([str(FFMPEG), "-v", "error", "-xerror", "-i", str(temporary),
                        "-f", "null", "-"], check=True)
        temporary.rename(video)
        manifest = {
            "video": str(video),
            "video_sha256": sha256(video),
            "frames": len(samples),
            "fps": FPS,
            "duration_seconds": len(samples) / FPS,
            "source_report": str(report_path),
            "source_report_sha256": sha256(report_path),
            "source_trace": str(trace),
            "source_trace_sha256": sha256(trace),
            "scope": "Native Isaac Quanta and empty tray fixture, managed by PhyAgentOS",
            "contact_force_grasp_validated": False,
            "new_physics_steps_during_render": 0,
        }
        (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        print(video, flush=True)
    finally:
        app.close()
        runtime_lock.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--provider-run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    render(args.report, args.provider_run, args.output)


if __name__ == "__main__":
    main()
