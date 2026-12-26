"""Install and submit the pinned 008 release through Core's managed Skill and Gateway."""
from __future__ import annotations

import argparse
import asyncio
import fcntl
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import tempfile
import time
import uuid
import zipfile

from data_collection_pcl.fleet import assets, contracts, runner

HERE = Path(__file__).resolve().parent
BUNDLE = HERE.parent / "data_collection_pcl/skill_bundle"
RELEASE = HERE / "fleet.release.json"
STATE = Path(os.environ.get("PCL_FLEET_STATE", "~/.local/share/pcl-a42-008")).expanduser().resolve()
DEPLOY = STATE / "instance/deployments" / contracts.SKILL / "runtime.env"
LIVE = STATE / "instance/run/skills" / (contracts.SKILL + ".json")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def core(*args):
    subprocess.run(["bash", str(BUNDLE / "paos.sh"), *args], check=True)


def unpack_release(archive, receipt, destination):
    """Read only the five names pinned by this checkout, with no archive paths."""
    entries = {receipt["skill"]: receipt["skill_sha256"], assets.lock()["name"]: assets.lock()["sha256"]}
    for name, node in receipt["node_locks"].items():
        entries[node["artifact_id"] + ".tar.gz"] = node["sha256"]
    destination.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive) as source, tempfile.TemporaryDirectory(dir=destination) as temp:
        for name, expected in entries.items():
            target = destination / name
            if target.is_file() and assets.sha(target) == expected:
                continue
            info = source.getinfo(name)
            if info.file_size != receipt["archive_sizes"][name] or info.compress_type != zipfile.ZIP_STORED:
                raise ValueError("Unexpected release file " + name)
            private = Path(temp) / name
            with source.open(info) as src, private.open("xb") as dst:
                shutil.copyfileobj(src, dst, assets.BLOCK)
            if assets.sha(private) != expected:
                raise ValueError("Release file SHA-256 mismatch: " + name)
            private.replace(target)


def setup(archive):
    receipt = read(RELEASE)
    kit = assets.kit()
    folder = STATE / "artifacts"
    marker = STATE / "installed.json"
    signature = assets.sha(RELEASE)
    if marker.exists() and read(marker)["release"] != signature:
        raise RuntimeError("Point PCL_FLEET_STATE at a fresh directory for the new build")
    if not marker.exists():
        if not archive:
            raise RuntimeError("First run requires the path to 001_A42-008.zip")
        unpack_release(archive, receipt, folder)
        assets.prepare(folder / assets.lock()["name"], kit)
        gateway = receipt["node_locks"]["gateway"]["artifact_id"] + ".tar.gz"
        subprocess.run([sys.executable, "-B", str(BUNDLE / "install.py"), "--receipt", str(RELEASE),
                        "--artifacts", str(folder), "--gateway-archive", str(folder / gateway)], check=True)
        runner.write(marker, {"release": signature})
    if not (kit / "inventory.json").is_file():
        assets.prepare(folder / assets.lock()["name"], kit)
    keys = ("A42_RUN_ROOT", "A42_CORE_PYTHON", "A42_NODE_PYTHON", "A42_FLEET_ASSETS",
            "A42_FLEET_ISAAC", "A42_FLEET_ENV", "A42_FLEET_CORE_SOURCE",
            "A42_FLEET_MODEL", "A42_FLEET_EFFORT")
    text = "".join(f"export {key}={shlex.quote(os.environ[key])}\n" for key in keys if key in os.environ)
    if LIVE.exists() and read(LIVE).get("status") == "running":
        if read(LIVE)["profile"] != contracts.PROFILE or not DEPLOY.exists() or DEPLOY.read_text() != text:
            raise RuntimeError("Deployment changed. Stop the idle Skill before restarting.")
    else:
        DEPLOY.parent.mkdir(parents=True, exist_ok=True)
        DEPLOY.write_text(text)
        core("skill", "start", contracts.SKILL, "--profile", contracts.PROFILE)
    return read(LIVE)["gateway_url"]


def environment():
    os.environ.update(A42_STATE_DIR=str(STATE), A42_CORE_CONFIG=str(STATE / "instance/config.json"),
                      A42_CORE_PYTHON=sys.executable, A42_RUN_ROOT=str(STATE / "jobs"),
                      A42_FLEET_ASSETS=str(STATE / "assets"), A42_FLEET_CORE_SOURCE=os.getenv("PCL_CORE_SOURCE", ""))
    node = Path(os.environ.get("PCL_NODE_PYTHON", STATE / "node_env/bin/python")).expanduser().absolute()
    os.environ["A42_NODE_PYTHON"] = str(node)
    if not node.is_file():
        raise RuntimeError("Set PCL_NODE_PYTHON to a PCL Node Python 3.12 environment")
    dora = os.environ.get("PCL_DORA") or shutil.which("dora")
    if dora:
        os.environ["PATH"] = str(Path(dora).resolve().parent) + os.pathsep + os.environ["PATH"]
    if not shutil.which("dora") and not (STATE / "bin/dora").exists():
        raise RuntimeError("Set PCL_DORA to the Dora 0.4.1 executable")


async def query(client, name, arguments):
    data = await client.invoke_query_tool(name, arguments, timeout_ms=300000)
    result = data["data"]["response"]["result"]
    if result["status"] != "succeeded":
        raise RuntimeError(str(result.get("error", result["status"])))
    return result["outputs"]


async def invoke(client, args):
    tools = (await client.list_tools())["data"]["tools"]
    if {t["tool_id"] for t in tools} != {t["tool_id"] for t in contracts.specs()}:
        raise RuntimeError("The active gateway does not have the expected 008 tools")
    info = await query(client, contracts.SCENE, {})
    if info["scene_id"] != assets.lock()["inventory_sha256"]:
        raise RuntimeError("The active scene deployment differs from this release")
    print(json.dumps(info), flush=True)
    run_id = args.run_id or "fleet_" + uuid.uuid4().hex[:16]
    runner.job_dir(run_id)
    print("run_id =", run_id, flush=True)
    start = await client.invoke_action(
        contracts.SUBMIT, dict(run_id=run_id, scene_id=info["scene_id"], mode=args.command),
        caller_id=run_id, timeout_ms=30000)
    deadline = time.monotonic() + 40
    while True:
        result = (await client.invocation_result(start["data"]["invocation_id"]))["data"].get("result")
        if result:
            if result["status"] != "succeeded":
                raise RuntimeError(str(result))
            break
        if time.monotonic() > deadline:
            raise TimeoutError("Submission unresolved. Use status --run-id " + run_id)
        await asyncio.sleep(0.25)
    last = None
    while True:
        row = await query(client, contracts.STATE, {"run_id": run_id})
        if row["phase"] != last:
            print(json.dumps(row), flush=True)
            last = row["phase"]
        if last in runner.TERMINAL or last == "absent":
            return 0 if last == {"check": "checked", "run": "passed"}[args.command] else 1
        if args.detach:
            return 0
        await asyncio.sleep(10 if last == "running" else 2)


async def host_ready(command, run_id, wait):
    # Looking up a submitted job must still work while that job occupies Isaac.
    if command == "run" and run_id and runner.job_dir(run_id).exists():
        return True
    previous = None
    while True:
        try:
            runner.check_resources(STATE)
        except RuntimeError as exc:
            if command == "check":
                print(f"安装和通信可单独检查。当前不能启动物理任务。{exc}", file=sys.stderr)
                return True
            if not wait:
                print(f"尚未提交。{exc}\n可用 run --wait-for-host 等待资源释放。", file=sys.stderr)
                return False
            if str(exc) != previous:
                print(f"等待主机资源，每 30 秒重试。此时按 Ctrl+C 可取消提交。{exc}",
                      file=sys.stderr, flush=True)
                previous = str(exc)
            await asyncio.sleep(30)
        else:
            return True


async def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("check", "run", "status", "stop"))
    parser.add_argument("archive", nargs="?", type=Path, help="Local 001_A42-008.zip on first use")
    parser.add_argument("--run-id", help="Reuse the same ID only to recover an existing submission")
    parser.add_argument("--detach", action="store_true", help="Return after admission")
    parser.add_argument("--wait-for-host", action="store_true",
                        help="Wait in the foreground for host resources before submitting a new run")
    args = parser.parse_args()
    if args.wait_for_host and args.command != "run":
        parser.error("--wait-for-host requires run")
    os.umask(0o077)
    STATE.mkdir(parents=True, exist_ok=True)
    os.environ["A42_RUN_ROOT"] = str(STATE / "jobs")
    if args.command == "status":
        print(json.dumps(runner.status(args.run_id), indent=2))
        return 0
    environment()
    from PhyAgentOS.forge.tool_client import ForgeToolClient
    with (STATE / "setup.lock").open("a") as guard:
        fcntl.flock(guard, fcntl.LOCK_EX)
        if args.command == "stop":
            if runner.status()["phase"] not in (*runner.TERMINAL, "idle"):
                raise RuntimeError("An A42 job is still active")
            core("skill", "stop", contracts.SKILL)
            return 0
        url = setup(args.archive)
    if not await host_ready(args.command, args.run_id, args.wait_for_host):
        return 2
    async with ForgeToolClient(url, timeout_s=320) as client:
        return await invoke(client, args)


if __name__ == "__main__":
    try:
        raise SystemExit(asyncio.run(main()))
    except KeyboardInterrupt:
        raise SystemExit(130)
