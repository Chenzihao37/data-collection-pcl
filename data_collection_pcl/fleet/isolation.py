"""Give certified controllers their original paths without touching the host tree."""
import json
import os
import shutil
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
ISAAC = "/home/user/isaacsim-5.1.0"
ENV = "/Embodied_AI/miniconda3/envs/internutopia311"
PYTHON = ENV + "/bin/python"
BASE = "/home/user/work/a42_recovery15_20261114"


def initialize(job):
    for name in ("tmp", "cache/home", "runs", "src", "local"):
        (job / name).mkdir(parents=True, exist_ok=True)
    (job / "evidence").mkdir()


def command(job, assets, *, sockdir=None):
    binary = shutil.which("bwrap")
    if not binary:
        raise RuntimeError("Install bubblewrap and enable unprivileged user namespaces")
    isaac = Path(os.environ.get("A42_FLEET_ISAAC", ISAAC)).resolve(strict=True)
    env = Path(os.environ.get("A42_FLEET_ENV", ENV)).resolve(strict=True)
    if not (env / "bin/python").is_file() or not (isaac / "setup_conda_env.sh").is_file():
        raise RuntimeError("Set A42_FLEET_ENV (Python 3.11 prefix) and A42_FLEET_ISAAC (5.1.0)")
    cmd = [binary, "--die-with-parent", "--unshare-pid", "--clearenv",
           "--proc", "/proc", "--dev-bind", "/dev", "/dev", "--tmpfs", "/tmp"]
    # Deliberately omit the host home, NFS, checkout and old experiment directories.
    for system in ("/usr", "/bin", "/sbin", "/lib", "/lib64", "/etc", "/sys", "/opt"):
        location = Path(system)
        if location.is_symlink():
            cmd += ["--symlink", os.readlink(location), system]
        elif location.is_dir():
            cmd += ["--ro-bind", system, system]
    for key, val in dict(PATH=ENV + "/bin:/usr/bin:/bin", HOME="/sim/cache/home",
                         USER="user", LANG="C.UTF-8", PYTHONDONTWRITEBYTECODE="1",
                         CONDA_PREFIX=ENV, ISAAC_SIM_ROOT=ISAAC,
                         A42_GPU_DYNAMICS="0", OPENBLAS_NUM_THREADS="1").items():
        cmd += ["--setenv", key, val]
    cmd += ["--bind", str(job), "/sim", "--ro-bind", str(HERE / "native"), "/sim/src",
            "--ro-bind", str(assets / "home/work"), "/home/user/work",
            "--ro-bind", str(assets / "home/result"), "/home/user/result",
            "--ro-bind", str(assets / "home/beam portable validation 20261026"), "/home/user/beam portable validation 20261026",
            "--tmpfs", "/sim/local", "--symlink", BASE, "/sim/local/baseline",
            "--ro-bind", str(assets / "local/deps"), "/sim/local/deps",
            "--ro-bind", str(assets / "local/baseline_entry.sha256"), "/sim/local/baseline_entry.sha256",
            "--ro-bind", str(isaac), ISAAC, "--ro-bind", str(env), ENV]
    cmd += ["--ro-bind", str(HERE / "check_native.py"), "/sim/check_native.py"]
    for path in sorted((assets / "evidence").iterdir()):
        cmd += ["--ro-bind", str(path), "/sim/evidence/" + path.name]
    if sockdir:
        cmd += ["--bind", str(sockdir), str(sockdir)]
    return cmd + ["--chdir", "/sim", "--"]


def probe(job, assets):
    cmd = command(job, assets)
    with (job / "preflight.json").open("w") as output:
        subprocess.run(cmd + [PYTHON, "-B", "src/run.py", "preflight"], stdout=output, check=True)
    # The SDK prepends its own Python packages, notably the pinned CUDA build of torch.
    checked = subprocess.check_output(cmd + [
        "bash", "-ec", 'source "$ISAAC_SIM_ROOT/setup_conda_env.sh"; exec python -B check_native.py'
    ], text=True)
    return json.loads(checked.strip().splitlines()[-1])


def check_socket(cmd, socket_path):
    # A malformed request is rejected before any model call. This also checks that
    # the provider actually reads and answers through the mount boundary.
    program = """
import socket, sys, json
with socket.socket(socket.AF_UNIX) as s:
    s.settimeout(8)
    s.connect(sys.argv[1])
    s.sendall(b'{}\\n')
    result = json.loads(s.makefile('rb').readline())
    if result.get('ok') is not False or result.get('error') != 'Invalid A42 PhyAgentOS request':
        raise RuntimeError('Unexpected response from A42 service')
"""
    subprocess.run(cmd + [PYTHON, "-B", "-c", program, str(socket_path)], check=True, timeout=15)
