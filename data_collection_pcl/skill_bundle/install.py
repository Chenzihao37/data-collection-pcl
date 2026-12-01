"""Install a generated Skill and its exact Node archives through Core."""

import argparse
import hashlib
import json
import os
import subprocess
import tarfile
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory
from threading import Thread

import yaml


def install_from_index(paos, bundle, archives, locks):
    # Serve just the original Node files to Core's built-in index client.
    with TemporaryDirectory(prefix="a42-node-index-") as folder:
        root = Path(folder)
        for path in archives.values():
            copyfile(path, root / path.name)
        handler = partial(SimpleHTTPRequestHandler, directory=folder)
        with ThreadingHTTPServer(("127.0.0.1", 0), handler) as server:
            base = f"http://127.0.0.1:{server.server_port}"
            packages = [
                {**locks[name], "package_key": name, "kind": "node_bundle",
                 "size": path.stat().st_size, "direct_download_url": f"{base}/{path.name}"}
                for name, path in archives.items()
            ]
            index = root / "index.json"
            index.write_text(json.dumps({"schema_version": 3, "packages": packages}))
            thread = Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                paos("skill", "install", bundle, "--local", "--yes", "--index", index)
            finally:
                server.shutdown()
                thread.join()


def download_shared_gateway(lock, runtime_state):
    from PhyAgentOS.config.loader import set_config_path
    from PhyAgentOS.skill_runtime.registry import DownloadCache, RegistryClient

    config_path = Path(os.environ.get("A42_CORE_CONFIG", runtime_state / "instance/config.json"))
    set_config_path(config_path)
    with RegistryClient() as registry:
        artifact = registry.node(lock["artifact_id"], expected_sha256=lock["sha256"])
    cache = DownloadCache()
    try:
        return cache.download(artifact)
    finally:
        cache.close()


def main():
    root = Path(__file__).resolve().parent
    state = Path(os.environ.get("A42_BUILD_STATE", root / "local"))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--receipt", type=Path, default=state / "build_receipt.json")
    parser.add_argument("--artifacts", type=Path, help="Relocated directory containing the original archives")
    parser.add_argument("--gateway-archive", type=Path,
                        help="Verified public Gateway archive for installation without Registry access")
    args = parser.parse_args()
    receipt = json.loads(args.receipt.read_text())

    def artifact(name):
        path = Path(name)
        return args.artifacts / path.name if args.artifacts else args.receipt.parent / path

    def paos(*command):
        subprocess.run(["bash", str(root / "paos.sh"), *command], check=True)

    bundle = artifact(receipt["skill"])
    nodes = {name: artifact(path) for name, path in receipt["nodes"].items()}
    with bundle.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != receipt["skill_sha256"]:
            raise ValueError("Skill archive differs from the build receipt")
    with tarfile.open(bundle) as archive:
        manifest = yaml.safe_load(archive.extractfile("skill.yaml"))
    skill_name = manifest["name"]
    locks = manifest["artifacts"]["nodes"]
    resolver = manifest["artifacts"]["resolver"]
    if locks != receipt["node_locks"] or resolver != receipt["resolver"]:
        raise ValueError("Skill artifact configuration differs from the build receipt")
    missing = locks.keys() - nodes.keys()
    if nodes.keys() - locks.keys() or missing - {"gateway"}:
        raise ValueError("Build receipt archives do not match the Skill's Node locks")
    if missing:
        runtime_state = Path(os.environ.get("A42_STATE_DIR", root / "local")).expanduser()
        nodes["gateway"] = (args.gateway_archive.expanduser().resolve(strict=True) if args.gateway_archive
                            else download_shared_gateway(locks["gateway"], runtime_state))
    if resolver == "registry":
        install_from_index(paos, bundle, nodes, locks)
    else:
        paos("skill", "install", bundle, "--local", "--yes")
        for name, path in nodes.items():
            paos("forge-node", "install", skill_name, name, "--archive", path)
    for name in nodes:
        paos("forge-node", "verify", skill_name, name)


if __name__ == "__main__":
    main()
