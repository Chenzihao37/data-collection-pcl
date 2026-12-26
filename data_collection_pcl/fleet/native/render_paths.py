"""Bind the reference renderer to one local recording. Compiling starts no Kit process."""
import hashlib
import json
from pathlib import Path

REFERENCE = Path("/home/user/work/a42_modified_export_20261116_01")
WORKSPACE = Path(__file__).resolve().parents[1]


def reference_binding(name):
    if not name or not name.replace("_", "").isalnum():
        raise ValueError("Expected a simple run name")
    recording = WORKSPACE / "evidence" / name
    # build_measured_replay rejects a destination inside the source recording.
    presentation = WORKSPACE / "evidence" / (name + "_presentation")
    paths = dict(recording=recording, replay=presentation / "replay", materials=presentation / "materials",
                 video=presentation / "video", runtime=WORKSPACE / "cache" / "render-kit-runtime")
    paths["roof_receipt"] = paths["video"] / "roof_cutaway.json"
    if any(path.resolve() != path for path in paths.values()):
        raise ValueError("Rendering paths must stay in the independent workspace")

    config = json.loads((REFERENCE / "configuration.json").read_text())
    for path, expected in config["helper_sha256"].items():
        if hashlib.sha256(Path(path).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Reference rendering helper changed {path}")
    original = REFERENCE / "render_full.py"
    source = original.read_text()
    replacements = {
        f"SOURCE=Path({config['source']!r})": f"SOURCE=Path({str(recording)!r})",
        "render_runtime.RUNTIME=PROJECT.parent/'media_tools/render-kit-runtime'":
            f"render_runtime.RUNTIME=Path({str(paths['runtime'])!r})",
        "(ROOT/'roof_cutaway.json').write_text": f"Path({str(paths['roof_receipt'])!r}).write_text",
    }
    for old, new in replacements.items():
        if source.count(old) != 1:
            raise ValueError(f"Reference rendering path binding changed {old}")
        source = source.replace(old, new, 1)

    command = json.loads((REFERENCE / "status.json").read_text())["command"]
    if command[2:5] != [str(original), str(REFERENCE / "replay"), str(REFERENCE / "video")]:
        raise ValueError("Unexpected reference rendering command")
    options = command[5:].copy()
    material_index = options.index("--material-dir") + 1
    if options[material_index] != str(REFERENCE / "materials"):
        raise ValueError("Unexpected reference materials")
    options[material_index] = str(paths["materials"])
    argv = [str(original), str(paths["replay"]), str(paths["video"]),
            "--recording-dir", str(recording), *options]
    return paths, argv, compile(source, str(original), "exec")
