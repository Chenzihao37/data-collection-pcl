"""Install the operator-supplied A42 kit. Never trust hashes inside a new kit."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import tarfile
import tempfile
import urllib.parse
import urllib.request

LOCK_PATH = Path(__file__).with_name("assets.lock.json")
BLOCK = 2**20
ROBOTS = ["aliengo", "pipergo2", "r1pro", "zm_cart", "t1_quanta_assembly"]


def lock():
    return json.loads(LOCK_PATH.read_text(encoding="utf-8"))


def kit():
    return Path(os.environ["A42_FLEET_ASSETS"]).expanduser().resolve()


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(BLOCK), b""):
            h.update(block)
    return h.hexdigest()


def verify(directory):
    pin = lock()
    if directory.is_symlink() or not directory.is_dir():
        raise ValueError("Missing A42 kit. Run fleet prepare first.")
    items = set()
    for f in directory.rglob("*"):
        if f.is_symlink() or not (f.is_dir() or f.is_file()):
            raise ValueError("Unexpected link or special file: " + str(f))
        if f.is_file():
            items.add(f.relative_to(directory).as_posix())
    manifest = directory / "inventory.json"
    if sha(manifest) != pin["inventory_sha256"]:
        raise ValueError("A42 inventory digest differs from the release pin")
    inventory = json.loads(manifest.read_text(encoding="utf-8"))
    if items != set(inventory) | {"inventory.json"} or len(inventory) != pin["files"]:
        raise ValueError("A42 kit contains missing or unexpected files")
    for name, (size, expected) in inventory.items():
        path = directory / name
        if path.stat().st_size != size or sha(path) != expected:
            raise ValueError("A42 kit size or SHA-256 mismatch: " + name)
    return pin


def unpack(file, target, pin):
    seen = set()
    remaining = pin["expanded_bytes"] + 4 * BLOCK
    with tarfile.open(file, mode="r|gz", bufsize=BLOCK) as tar:
        for entry in tar:
            path = PurePosixPath(entry.name)
            remaining -= entry.size
            if (not entry.isreg() or entry.size < 0 or path.is_absolute() or ".." in path.parts
                    or not path.parts or path in seen or remaining < 0 or len(seen) > pin["files"]):
                raise ValueError("Unsafe or unexpected kit archive entry: " + entry.name)
            seen.add(path)
            dest = target / path
            dest.parent.mkdir(parents=True, exist_ok=True)
            with tar.extractfile(entry) as src, dest.open("xb") as dst:
                shutil.copyfileobj(src, dst, BLOCK)


def prepare(source, directory):
    """A local archive, or an HTTPS mirror of exactly the same release."""
    if directory.exists():
        return verify(directory)
    directory.parent.mkdir(parents=True, exist_ok=True)
    pin = lock()
    with tempfile.TemporaryDirectory(dir=directory.parent, prefix=".a42-") as temp:
        stage = Path(temp)
        if str(source).startswith("https://"):
            path = stage / "archive.tar.gz"
            with urllib.request.urlopen(str(source), timeout=120) as response, path.open("xb") as out:
                if urllib.parse.urlsplit(response.geturl()).scheme != "https":
                    raise ValueError("Use an HTTPS mirror")
                while block := response.read(BLOCK):
                    if out.tell() + len(block) > pin["bytes"]:
                        raise ValueError("Download larger than release pin")
                    out.write(block)
        else:
            path = Path(source).expanduser()
        if path.stat().st_size != pin["bytes"] or sha(path) != pin["sha256"]:
            raise ValueError("Invalid A42 kit size or SHA-256. Expected " + pin["sha256"])
        root = stage / "verified"
        root.mkdir(mode=0o700)
        unpack(path, root, pin)
        verify(root)
        root.rename(directory)
    return pin


def inspect(directory):
    pin = verify(directory)
    evidence = directory / "evidence"
    opening = evidence / "G4_full_03_ref"
    snapshot = json.loads((opening / "scene_geometry_ready.json").read_text())
    cert = json.loads((evidence / "pipergo2_central_geometry_certificate.json").read_text())
    if (snapshot["passed"] is not True or snapshot["complete_factory_environment"] is not True
            or snapshot["sha256"] != sha(opening / "scene_geometry.json")
            or not cert["assets"]["passed"] or not cert["incident_manifest"]["parts"]):
        raise ValueError("Uncertified scene snapshot or central incident")
    return dict(scene_id=pin["inventory_sha256"], robots=ROBOTS, assets_checked=pin["files"],
                reference_meshes=snapshot["meshes"], debris=len(cert["incident_manifest"]["parts"]),
                geometry_certificate=cert["certificate_sha256"], physics_validated=False)
