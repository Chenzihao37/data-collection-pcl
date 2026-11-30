"""Launch the packaged learning worker using the configured native SDK."""

import json
import os
from pathlib import Path

FILES = {"dataset": "dataset.npz", "bc_checkpoint": "bc.zip",
         "ppo_checkpoint": "ppo.zip", "evaluation": "evaluation.json"}


def command(directory, learning):
    config = Path(os.environ["A42_NATIVE_CONFIG"]).resolve(strict=True)
    native = json.loads(config.read_text())
    for key in ("project", "source_root", "recording", "isaacsim", "python_env", "output",
                "candidate", "legacy_runtime", "og_python_env"):
        if key in native:
            native[key] = str((config.parent / Path(native[key]).expanduser()).resolve())
    native["output"] = str(directory)
    local_config = directory / "native.private.json"
    with local_config.open("x") as stream:
        json.dump(native, stream)
    isaac = Path(native["isaacsim"])
    environ = Path(native["python_env"])
    deps = Path(learning["python_dependencies"]).resolve(strict=True)
    if not deps.is_dir() or not (isaac / "setup_conda_env.sh").is_file() or not (environ / "bin/python").is_file():
        raise ValueError("Franka training dependencies are unavailable")
    argv = ["bash", "-c", 'set -e; source "$ISAAC_SIM_ROOT/setup_conda_env.sh"; exec python "$@"',
            "a42-learn", "-B", "-u", "-m", "a42_adapter.learning.experiment",
            "--config", str(local_config), "--request", str(directory / "request.json")]
    env = {"ISAAC_SIM_ROOT": str(isaac), "CONDA_PREFIX": str(environ), "OMP_NUM_THREADS": "2",
           "OPENBLAS_NUM_THREADS": "1", "PATH": f"{environ}/bin:/usr/bin:/bin",
           "PYTHONPATH": os.pathsep.join([str(Path(__file__).resolve().parents[1]), str(deps)])}
    return argv, env
