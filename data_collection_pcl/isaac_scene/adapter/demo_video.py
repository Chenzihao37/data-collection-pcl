"""Validate a native recording and render it using operator-owned local settings."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

from artifact_store import read_artifact
from demo_presets import resolve_appearance

PICK = "a42.quanta.pick_tray_in_scene"
DRAWER = "a42.quanta.load_drawer_between_stations"
TRACE_NAME = {PICK: "scene-walk-pick", DRAWER: "scene-cross-table-drawer"}


def read(path):
    return json.loads(path.read_text())


def prepare_video(arguments, configuration, recording_root, layout, *, scene_sha):
    _, manifest = read_artifact(recording_root, arguments["recording_id"], "recording")
    data = manifest["data"]
    record = data["record"]
    result = record["result"]
    outputs = result.get("outputs", {})
    execution = outputs.get("execution", {})
    tool = record["tool"]
    if (tool not in TRACE_NAME or result.get("status") != "succeeded" or outputs.get("stopped") is not True
            or execution.get("recording_id") != arguments["recording_id"]
            or data.get("scene_id") != arguments["scene_id"] or execution.get("scene_id") != arguments["scene_id"]
            or data.get("scene_sha256") != scene_sha or execution.get("scene_sha256") != scene_sha):
        raise ValueError("Recording must describe a successful stopped action for this scene revision")
    trace_name = TRACE_NAME[tool]
    inventory = manifest["files"]
    trace = f"native_scene/{trace_name}.jsonl"
    if (data.get("trace_name") != trace_name or execution.get("recording_name") != trace_name
            or not {trace, "native_scene/scene.usdc", "native_scene/scene.json"} <= inventory.keys()):
        raise ValueError("Native recording is incomplete")
    trace_sha = inventory[trace]["sha256"]
    if tool == DRAWER:
        if (execution.get("passed") is not True or execution.get("contact_grasp_validated") is not True
                or execution.get("object_attachment_created") is not False
                or execution.get("runtime_object_pose_writes") != 0
                or execution.get("support_after_close_frames", 0) < 25 or execution.get("closure_m", 1.) > .009):
            raise ValueError("The recorded drawer run must pass contact, closure and final support checks")
        if trace_sha != execution.get("recording_sha256"):
            raise ValueError("The drawer recording differs from the accepted native trace")
        style = {key: layout["style"][key] for key in ("wall_preset", "floor_preset") if key in layout.get("style", {})}
        if any(arguments[key] != style.get(key) for key in ("wall_preset", "floor_preset") if key in arguments):
            raise ValueError("Use the finishes in the validated drawer scene")
        selection = {"layout": layout, "camera_profile": arguments.get("camera_profile", "operation_detail"), **style}
    else:
        appearance, wall, floor = resolve_appearance(configuration, arguments)
        selection = {"appearance": appearance, "wall_preset": wall, "floor_preset": floor}
    return {
        "recording_root": str(recording_root), "trace_sha256": trace_sha, **selection,
        "recording_id": arguments["recording_id"], "scene_id": arguments["scene_id"],
        "renderer_python": configuration["renderer_python"],
        "renderer_runtime": configuration["renderer_runtime"], "ffmpeg": configuration["ffmpeg"],
        "record": record,
    }


def write(path, value):
    with path.open("x") as output:
        json.dump(value, output, ensure_ascii=False, indent=2, allow_nan=False)


def drawer_review(specification, report):
    execution = specification["record"]["result"]["outputs"]["execution"]
    expected_trace = execution["recording_sha256"]
    source_invocation = specification["record"]["admission"]["data"]["invocation_id"]
    chapters = report["chapters"]
    if (not chapters or report["pose_source"] != "physx_world_xyzw" or report["physics_steps_during_render"] != 0
            or report.get("on_frame_text") is not False
            or any(row["source_trace_sha256"] != expected_trace or row["invocation_id"] != source_invocation for row in chapters)
            or any(a["native_end_step"] != b["native_start_step"] for a, b in zip(chapters, chapters[1:]))):
        raise ValueError("Video does not match the complete measured native run and clean-frame profile")
    return dict(source_invocation_id=source_invocation, source_trace_sha256=expected_trace,
                on_frame_text=report["on_frame_text"],
                chapters=[{"name": row["shot_name"], "start_s": row["start_frame"] / report["fps"],
                           "playback_rate": row["playback_rate"]} for row in chapters])


def render(request_path):
    request = read(Path(request_path))
    specification = request["video"]
    output = Path(request["job_dir"])
    recorded = output / "recording"
    recorded.mkdir()
    write(recorded / "recording-artifact.json", {"root": specification["recording_root"],
          "id": specification["recording_id"], "trace_sha256": specification["trace_sha256"],
          "record": specification["record"]})
    launcher = Path(specification["renderer_python"])
    command = ["bash", str(launcher)] if launcher.suffix == ".sh" else [str(launcher)]
    source = Path(__file__).resolve().parent.parent
    script = source / "render/render_native_actions.py"
    leases = tuple(int(fd) for fd in os.environ["ISAAC_SCENE_LEASE_FDS"].split(",") if fd)
    if "layout" in specification:
        layout = output / "drawer-layout.json"
        write(layout, specification["layout"])
        options = ["--drawer-layout", str(layout), "--drawer-camera", specification["camera_profile"]]
    else:
        appearance = output / "appearance.json"
        write(appearance, specification["appearance"])
        options = ["--appearance", str(appearance)]
    subprocess.run([*command, str(script), "--recording", str(recorded), "--output", str(output / "video"),
                    *options, "--managed-runtime", specification["renderer_runtime"],
                    "--encoder", specification["ffmpeg"]], check=True, pass_fds=leases)
    report = read(output / "video/video.json")
    with (output / "video/quanta.mp4").open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != report["sha256"]:
            raise ValueError("Rendered video differs from its verified encode report")
    invocation = specification["record"]["admission"]["data"]["invocation_id"]
    if (not report["chapters"] or any(row["source_trace_sha256"] != specification["trace_sha256"]
            or row["invocation_id"] != invocation for row in report["chapters"])):
        raise ValueError("Rendered video differs from the published recording")
    result = {key: specification[key] for key in ("scene_id", "recording_id", "wall_preset", "floor_preset", "camera_profile")
              if key in specification}
    if "layout" in specification:
        result.update(drawer_review(specification, report))
    write(output / "result.json", {**result, "duration_seconds": report["duration_seconds"]})


if __name__ == "__main__":
    render(sys.argv[1])
