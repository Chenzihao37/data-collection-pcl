"""Prepare isolated, pinned Dora/Gateway dependencies; never installs into Isaac."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import tarfile
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DOWNLOADS = {
    "gateway": (
        "https://codeload.github.com/PhyAgentOS/adapter-forge-gateway/tar.gz/5aaa9d16aff1c1b689dbb53acbcdef406dcb8d97",
        "b170feb20f5e2cf61a05cf855d23bd787af9bb8447c7247d6c92659450a93517",
    ),
    "dora-cli": (
        "https://github.com/dora-rs/dora/releases/download/v0.4.1/dora-cli-x86_64-unknown-linux-gnu.tar.gz",
        "f5518d49b7a466dae6dec22f0ce29a1a4d3ebab4114b251683ad5b1bf6332276",
    ),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--state", type=Path, required=True)
    parser.add_argument("--python312", type=Path, required=True)
    args = parser.parse_args()
    state = args.state.expanduser().resolve()
    state.mkdir(parents=True, exist_ok=True)
    if not (ROOT / "local").exists() and not (ROOT / "local").is_symlink():
        (ROOT / "local").symlink_to(state, target_is_directory=True)
    version = subprocess.check_output(
        [str(args.python312), "-c", 'import sys;print(".".join(map(str,sys.version_info[:2])))'],
        text=True,
    ).strip()
    if version != "3.12":
        raise RuntimeError("The PCL Node environment requires Python 3.12")
    for name in ("downloads", "upstream", "bin", "artifacts", "build", "evidence", "instance"):
        (state / name).mkdir(parents=True, exist_ok=True)
    receipt = []
    for name, (url, expected) in DOWNLOADS.items():
        archive = state / "downloads" / (name + ".tar.gz")
        if not archive.exists():
            temporary = archive.with_suffix(".tmp")
            with urllib.request.urlopen(url, timeout=60) as source, temporary.open("xb") as output:
                while block := source.read(1024**2):
                    output.write(block)
            temporary.replace(archive)
        actual = hashlib.sha256(archive.read_bytes()).hexdigest()
        if actual != expected:
            raise RuntimeError("Pinned dependency digest differs: " + name)
        destination = state / "upstream" / name
        if not destination.exists():
            destination.mkdir()
            with tarfile.open(archive) as bundle:
                bundle.extractall(destination, filter="data")
        receipt.append(dict(name=name, url=url, sha256=actual, bytes=archive.stat().st_size))
    executable = state / "upstream/dora-cli/dora-cli-x86_64-unknown-linux-gnu/dora"
    if not (state / "bin/dora").exists():
        (state / "bin/dora").symlink_to(executable)
    environment = state / "node_env"
    if not environment.exists():
        subprocess.run([str(args.python312), "-m", "venv", str(environment)], check=True)
    subprocess.run(
        [
            str(environment / "bin/python"),
            "-m",
            "pip",
            "install",
            "--disable-pip-version-check",
            "-r",
            str(ROOT / "requirements-node.lock"),
        ],
        check=True,
    )
    (state / "dependency_receipt.json").write_text(
        json.dumps(
            dict(
                dependencies=receipt,
                node_python=str(environment / "bin/python"),
                installed_globally=False,
                isaac_environment_modified=False,
            ),
            indent=2,
        )
        + "\n"
    )
    subprocess.run([str(state / "bin/dora"), "--version"], check=True)


if __name__ == "__main__":
    main()
