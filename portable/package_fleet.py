"""Make the private, relocatable 008 download from verified release artifacts."""
import argparse
import json
from pathlib import Path
import tempfile
import zipfile

from data_collection_pcl.fleet import assets, contracts


def package(receipt_path, gateway, kit, output, public_receipt):
    receipt = json.loads(receipt_path.read_text())
    if receipt["resolver"] != "local" or contracts.PROFILE not in receipt["profiles"]:
        raise ValueError("Build with --resolver local --with-scenes --with-fleet first")
    if set(receipt["node_locks"]) != {"gateway", "pcl_scene_provider", "pcl_robot_provider"}:
        raise ValueError("Expected the shared Gateway plus the two PCL Nodes")
    skill = Path(receipt["skill"])
    pin = assets.lock()
    files = {pin["name"]: (kit, pin["sha256"]), skill.name: (skill, receipt["skill_sha256"])}
    for key, lock in receipt["node_locks"].items():
        path = gateway if key == "gateway" else Path(receipt["nodes"][key])
        files[lock["artifact_id"] + ".tar.gz"] = (path, lock["sha256"])
    for name, (path, digest) in files.items():
        if assets.sha(path) != digest:
            raise ValueError("Digest mismatch: " + name)
    receipt.pop("source", None)
    receipt["skill"] = skill.name
    receipt["nodes"] = {k: Path(v).name for k, v in receipt["nodes"].items()}
    receipt["archive_sizes"] = {name: path.stat().st_size for name, (path, _) in files.items()}
    with tempfile.TemporaryDirectory(dir=output.parent) as temp:
        staged = Path(temp) / output.name
        with zipfile.ZipFile(staged, "w", compression=zipfile.ZIP_STORED, allowZip64=True) as archive:
            for name, (path, _) in files.items():
                archive.write(path, arcname=name)
        staged.chmod(0o600)
        staged.replace(output)
    public_receipt.write_text(json.dumps(receipt, indent=2) + "\n")
    print(assets.sha(output), output.name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("receipt_path", "gateway", "kit", "output", "public_receipt"):
        parser.add_argument(name, type=Path)
    package(**vars(parser.parse_args()))
