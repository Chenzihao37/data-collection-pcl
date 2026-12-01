"""Prepare local Data Collection-PCL Node forms and a SHA-bound Skill evidence form."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import tarfile
from pathlib import Path

import yaml

NODES = {
    "pcl_robot_provider": ("adapter", "adapter-pcl-robot", "PCL 机器人节点"),
    "pcl_scene_provider": ("operator", "operator-pcl-isaac-scene", "PCL 场景与录像节点"),
}

# Accept earlier build receipts when regenerating their original forms.
NODES["isaac_scene_provider"] = NODES["pcl_scene_provider"]

PROFILE_LABELS = {
    "scene-review": "Isaac Sim 场景生成",
    "native-franka-scene": "Franka 工位操作",
    "native-quanta-scene": "量子一号移动操作与视频",
    "native-r1pro-scene": "R1Pro 跨工位操作",
    "franka-learning": "Franka 数据采集、训练与评估",
}


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write(path, value):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2)
        stream.write("\n")


def node_forms(bundle, manifest, receipt, output, github_url):
    locks = manifest["artifacts"]["nodes"]
    if locks != receipt["node_locks"]:
        raise ValueError("Skill and build receipt contain different Node locks")
    forms = {}
    for name, package in receipt["nodes"].items():
        lock = locks[name]
        archive = bundle.with_name(Path(package).name)
        if sha256(archive) != lock["sha256"]:
            raise ValueError(f"Original archive differs from the Node lock for {name}")
        node_type, repository, display_name = NODES[name]
        public_fields = {key: value for key, value in lock.items() if key != "sha256"}
        forms[name] = {
            "kind": "node", "name": name, "version": lock["version"],
            "bundle": os.path.relpath(archive, output),
            "metadata": {**public_fields, "node_type": node_type, "repository": repository,
                         "github_url": github_url, "display_name": display_name},
        }
    return forms


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build-receipt", type=Path, required=True)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--github-url", required=True, help="Root URL of the source PR repository")
    parser.add_argument("--run-evidence", type=Path,
                        help="Local successful-run record containing the pre-run SHA and video metadata")
    args = parser.parse_args()
    if not re.fullmatch(r"https://github\.com/[\w.-]+/[\w.-]+", args.github_url):
        parser.error("Use a GitHub repository root URL")
    bundle, output = args.bundle.resolve(), args.output.resolve()
    receipt = json.loads(args.build_receipt.read_text())
    bundle_sha = sha256(bundle)
    if bundle_sha != receipt["skill_sha256"]:
        parser.error("Bundle SHA differs from the build receipt")
    with tarfile.open(bundle) as archive:
        manifest = yaml.safe_load(archive.extractfile("skill.yaml"))
    if manifest["artifacts"]["resolver"] != "registry":
        parser.error("Platform forms require a Registry-resolver Skill")
    forms = node_forms(bundle, manifest, receipt, output, args.github_url)

    if args.run_evidence:
        run = json.loads(args.run_evidence.read_text())
        video = (args.run_evidence.resolve().parent / run["video"]).resolve()
        if (run["task_status"] != "succeeded" or run["bundle_sha256"] != bundle_sha
                or run["video_sha256"] != sha256(video) or run["profile"] not in manifest["profiles"]):
            parser.error("Evidence must match a successful run of this exact bundle, profile and video")
        evidence = {key: run[key] for key in ("profile", "core_version", "environment",
                                              "task_goal", "success_description")}
        forms["skill"] = {
            "kind": "skill", "name": manifest["name"], "version": manifest["version"],
            "bundle": os.path.relpath(bundle, output),
            "metadata": {"description": manifest["description"], "display_name": "Data Collection-PCL",
                         "forge_version": 1, "tags": ["simulation", "atomic", "long_horizon"],
                         "profile_labels": {key: label for key, label in PROFILE_LABELS.items()
                                            if key in manifest["profiles"]}},
            "evidence": [{**evidence, "path": os.path.relpath(video, output)}],
        }
        forms["evidence-record"] = {
            "bundle_sha256": bundle_sha, "video_sha256": run["video_sha256"],
            "profile": run["profile"], "task_id": run["task_id"],
        }

    output.mkdir(parents=True, exist_ok=False)
    for name, form in forms.items():
        write(output / (name + ".json"), form)
    print(output)


if __name__ == "__main__":
    main()
