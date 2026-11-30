"""Prepare the private Isaac SDK launch for the calibrated contact operation."""

import json
import os
from pathlib import Path


def command(directory, parameters):
    deployment = Path(os.environ["A42_NATIVE_CONFIG"]).resolve(strict=True)
    config = json.loads(deployment.read_text())
    for key in ("source_root", "isaacsim", "python_env", "candidate"):
        config[key] = str((deployment.parent / config[key]).resolve(strict=True))
    local = directory / "native.private.json"
    local.write_text(json.dumps({key: config[key] for key in ("source_root", "candidate")}))
    root, environ = config["isaacsim"], config["python_env"]
    worker = Path(__file__).resolve().parents[1] / "contact/workcell.py"
    argv = ["bash", "-c", 'set -e; source "$ISAAC_SIM_ROOT/setup_conda_env.sh"; '
            'export LD_LIBRARY_PATH="$CONDA_PREFIX/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"; exec python "$@"',
            "pcl-contact", "-B", "-u", str(worker), "--config", str(local), "--output", str(directory),
            "--robot", parameters["robot"], "--task", parameters["task"]]
    env = {"ISAAC_SIM_ROOT": root, "CONDA_PREFIX": environ, "PATH": f"{environ}/bin:/usr/bin:/bin",
           "OMP_NUM_THREADS": "2", "OPENBLAS_NUM_THREADS": "1"}
    return argv, env
