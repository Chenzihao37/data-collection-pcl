"""Versioned, immutable files exchanged by independently deployed Nodes."""

import hashlib
import json
import os
import re
import shutil
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory

VERSION = 1
MANIFEST = "manifest.json"


def artifact_root(config, kind):
    """An explicit store can be mounted independently of a Node's own work directory."""
    path = config.get(f"{kind}_artifact_root")
    if path is None:
        path = Path(config["work_root"]) / "artifacts" / f"{kind}s"
    return Path(path).expanduser().resolve()


def digest(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def _directory(root, ident):
    if not isinstance(ident, str) or not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,127}", ident):
        raise ValueError("Invalid artifact identity")
    path = Path(root).resolve() / ident
    if path.resolve() != path:
        raise ValueError("Artifact directory must not be a symbolic link")
    return path


def _file(directory, name):
    relative = PurePosixPath(name)
    if (relative.is_absolute() or relative.as_posix() != name or not relative.parts
            or ".." in relative.parts or name == MANIFEST or "\\" in name):
        raise ValueError("Invalid artifact file path")
    path = directory / relative
    if path.resolve() != path:
        raise ValueError("Artifact payload must not contain symbolic links")
    return path


def read_artifact(root, ident, kind):
    directory = _directory(root, ident)
    manifest = directory / MANIFEST
    if not manifest.is_file() or manifest.is_symlink():
        raise ValueError(f"Published {kind} artifact is unavailable")
    value = json.loads(manifest.read_text(encoding="utf-8"))
    if (not isinstance(value, dict) or type(value.get("version")) is not int
            or value["version"] != VERSION or value.get("kind") != kind or value.get("id") != ident
            or not isinstance(value.get("data"), dict) or not isinstance(value.get("files"), dict)
            or not value["files"]):
        raise ValueError(f"Invalid {kind} artifact manifest")
    for name, entry in value["files"].items():
        path = _file(directory, name)
        if (not isinstance(entry, dict) or not path.is_file() or path.stat().st_size != entry.get("size_bytes")
                or digest(path) != entry.get("sha256")):
            raise ValueError(f"Artifact file differs from manifest: {name}")
    return directory, value


def publish_artifact(root, ident, kind, data, files, *, expected_hashes=None):
    """Commit a complete snapshot. The same identity may only be published with the same bytes."""
    directory = _directory(root, ident)
    if not files:
        raise ValueError("An artifact must contain payload files")
    directory.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    with TemporaryDirectory(prefix=".artifact-", dir=directory.parent) as staging:
        payload = Path(staging) / "payload"
        payload.mkdir(mode=0o700)
        inventory = {}
        for name, source in sorted(files.items()):
            target = _file(payload, name)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, target)
            sha = digest(target)
            if name in (expected_hashes or {}) and sha != expected_hashes[name]:
                raise ValueError(f"Artifact file differs from validated data: {name}")
            inventory[name] = {"size_bytes": target.stat().st_size, "sha256": sha}
        manifest = {"version": VERSION, "kind": kind, "id": ident, "data": data, "files": inventory}
        encoded = json.dumps(manifest, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
        (payload / MANIFEST).write_text(encoded, encoding="utf-8")
        try:
            os.rename(payload, directory)
        except OSError:
            if not directory.exists():
                raise
            _, existing = read_artifact(root, ident, kind)
            if existing != json.loads(encoded):
                raise ValueError(f"Artifact identity already has different content: {ident}") from None
    return directory


def read_scene(root, scene_id, *, allow_empty_layout=False):
    directory, manifest = read_artifact(root, scene_id, "scene")
    if set(manifest["files"]) != {"layout.json", "scene.usda"}:
        raise ValueError("Invalid scene artifact inventory")
    data = manifest["data"]
    layout = json.loads((directory / "layout.json").read_text(encoding="utf-8"))
    if data.get("checks") != {"dependencies": "pass", "support": "pass"} or (
        data.get("state") != "solved"
        and not (allow_empty_layout and data.get("state") == "shell" and layout["entities"] == [])
    ):
        raise ValueError("The scene revision must pass solving, dependency and support validation")
    return directory / "scene.usda", manifest["files"]["scene.usda"]["sha256"], layout
