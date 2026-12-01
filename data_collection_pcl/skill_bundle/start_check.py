"""Managed start hook: native profiles wait for exclusive simulator resources."""

import json
import os
from pathlib import Path

from native_admission import host_blockers


def main():
    profile = os.environ["PAOS_SKILL_PROFILE"]
    output = Path(os.environ["A42_RUN_ROOT"])
    output.mkdir(parents=True, exist_ok=True)
    if profile in {"scene-review", "real2sim-scene", "native-franka-scene", "native-quanta-scene", "native-team-scene",
                   "franka-learning", "contact-workcell"}:
        if not Path(os.environ["ISAAC_SCENE_DEPLOYMENT"]).is_file():
            raise RuntimeError("Scene deployment file was not found")
    if profile.startswith("demo-") or profile in {"scene-review", "real2sim-scene"}:
        print("Profile starts without an Isaac process", flush=True)
        return
    if not Path(os.environ["A42_NATIVE_CONFIG"]).is_file():
        raise RuntimeError("Native deployment file was not found")
    if profile in {"native-team-scene", "contact-workcell"}:
        print("The action acquires simulator resources before opening Isaac", flush=True)
        return
    minimum_gib = 22 if profile in {"native-cart", "native-quanta", "native-quanta-scene"} else 18
    blocked = host_blockers(output, minimum_gib)
    if blocked:
        raise RuntimeError(
            "Native start deferred; current export/workflow stays running: " + json.dumps(blocked)
        )


if __name__ == "__main__":
    main()
