"""Run the unchanged paos CLI against the isolated A42 Skill instance."""

import os
import sys
from pathlib import Path

from PhyAgentOS.config.loader import set_config_path


def main():
    default_state = Path(__file__).resolve().parent / "local"
    state = Path(os.environ.get("A42_STATE_DIR", default_state)).resolve(strict=True)
    adapter = Path(__file__).resolve().parents[1]
    os.environ["PATH"] = str(state / "bin") + os.pathsep + os.environ.get("PATH", "")
    os.environ.setdefault("A42_NODE_PYTHON", str(state / "node_env/bin/python"))
    os.environ.setdefault("A42_RUN_ROOT", str(state / "evidence/runs"))
    os.environ.setdefault("A42_ADAPTER_ROOT", str(adapter))
    os.environ.setdefault("A42_NATIVE_CONFIG", str(adapter / "local/config.json"))
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    config = Path(os.environ.get("A42_CORE_CONFIG", state / "instance/config.json"))
    set_config_path(config)
    if sys.argv[1:2] == ["agent"] and os.environ.get("PCL_EXTEND_LLM_RETRIES") == "1":
        from PhyAgentOS.providers.base import LLMProvider

        # Extend Core's transient provider retries for long photo tasks. The
        # Agent keeps the same turn, so completed Forge actions are not replayed.
        LLMProvider._CHAT_RETRY_DELAYS = (1, 2, 4, 6, 8, 10, 12, 12)
    from PhyAgentOS.cli.commands import app

    app(args=sys.argv[1:], prog_name="paos")


if __name__ == "__main__":
    main()
