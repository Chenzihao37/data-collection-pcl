"""Publish the evidence of a completed intervention from the recording owner."""

import argparse
import json
import re
from pathlib import Path

from .isaac_scene.adapter.artifact_store import publish_artifact


def publish_recording(root, native, record):
    result = record["result"]
    outputs = result["outputs"]
    execution = outputs["execution"]
    recording_id = execution["recording_id"]
    scene_id, scene_sha = execution["scene_id"], execution["scene_sha256"]
    name = execution["recording_name"]
    if (result["status"] != "succeeded" or outputs.get("stopped") is not True
            or execution.get("passed") is not True or scene_id != record["arguments"].get("scene_id")
            or not re.fullmatch(r"[a-f0-9]{64}", scene_sha)
            or not re.fullmatch(r"[a-zA-Z0-9_-]+", name)):
        raise ValueError("Recording must describe a successful stopped action in a validated scene")
    invocation, separator, attempt = record["caller_id"].partition("/")
    if not separator or not invocation or not attempt or "/" in attempt:
        raise ValueError("Recording must identify its source invocation and attempt")
    metadata = {
        "scene_id": scene_id,
        "scene_sha256": scene_sha,
        "trace_name": name,
        "record": {"tool": record["tool_id"], "arguments": record["arguments"], "result": result,
                   "admission": {"data": {"invocation_id": invocation, "attempt_id": attempt}}},
    }
    trace = f"native_scene/{name}.jsonl"
    files = {path: native / path for path in ("native_scene/scene.usdc", "native_scene/scene.json", trace)}
    assets = native / "native_scene/render_assets"
    files.update((str(asset.relative_to(native)), asset) for asset in assets.rglob("*") if asset.is_file())
    expected = {trace: execution["recording_sha256"]} if "recording_sha256" in execution else None
    return publish_artifact(root, recording_id, "recording", metadata, files, expected_hashes=expected)


def main():
    parser = argparse.ArgumentParser(description="Publish recordings from an existing native run directory")
    parser.add_argument("native_run", type=Path)
    parser.add_argument("recording_root", type=Path)
    args = parser.parse_args()
    records = json.loads((args.native_run / "invocations.json").read_text(encoding="utf-8"))
    for record in records.values():
        result = record.get("result") or {}
        execution = result.get("outputs", {}).get("execution", {})
        if result.get("status") == "succeeded" and execution.get("recording_name"):
            print(publish_recording(args.recording_root, args.native_run, record))


if __name__ == "__main__":
    main()
