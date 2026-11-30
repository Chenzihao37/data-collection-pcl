"""Render a composed scene through the A42 viewport without stepping physics."""

from __future__ import annotations

import argparse
import fcntl
import json
from pathlib import Path

from recording_io import sha256
from viewport_capture import NativeViewportCapture


def render(scene: Path, output: Path, profile: str, runtime: Path):
    from isaacsim import SimulationApp

    resolution = (960, 540) if profile == "preview" else (1280, 720)
    expected = sha256(scene)
    runtime.mkdir(parents=True, exist_ok=True)
    with (runtime / "renderer.lock").open("a") as lease:
        fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        app = SimulationApp({
            "headless": True,
            "renderer": "RealTimePathTracing",
            "width": resolution[0],
            "height": resolution[1],
            "create_new_stage": False,
            "disable_viewport_updates": True,
            "multi_gpu": False,
            "sync_loads": True,
            "limit_cpu_threads": 6,
            "enable_crashreporter": False,
            "extra_args": ["--portable-root", str(runtime), "--/app/settings/persistent=false"],
        }, experience=str(Path(__file__).with_name("measured_replay_render.kit")))
        try:
            import carb.settings
            import omni.timeline
            import omni.usd
            from PIL import Image
            from pxr import UsdGeom

            carb.settings.get_settings().set_int("/persistent/app/viewport/displayOptions", 0)
            context = omni.usd.get_context()
            if not context.open_stage(str(scene)):
                raise RuntimeError(f"Cannot open {scene}")
            camera = context.get_stage().GetPrimAtPath("/World/Camera")
            if not camera or not camera.IsA(UsdGeom.Camera):
                raise RuntimeError("The composed scene does not contain /World/Camera")
            omni.timeline.get_timeline_interface().pause()
            capture = NativeViewportCapture(app, camera.GetPath(), resolution, output)
            pixels = capture.capture_rgb()
            if pixels.max() <= pixels.min() or sha256(scene) != expected:
                raise RuntimeError("The scene changed or produced an empty preview")
            with (output / "image.png").open("xb") as stream:
                Image.fromarray(pixels).save(stream, format="PNG")
            (output / "render.private.json").write_text(json.dumps({
                "status": "pass", "profile": profile,
                "scene_sha256": expected, "image_sha256": sha256(output / "image.png"),
                "camera": str(camera.GetPath()), "resolution": list(resolution),
            }, indent=2) + "\n")
        finally:
            app.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--profile", choices=("preview", "review"), required=True)
    parser.add_argument("--runtime", type=Path, required=True)
    arguments = parser.parse_args()
    render(arguments.scene, arguments.output, arguments.profile, arguments.runtime)
