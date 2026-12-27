"""Use PhyAgentOS for A42 decisions across the Core and Isaac Python environments."""
from __future__ import annotations

import base64
import json
from pathlib import Path
import socket
import time

MAX_MESSAGE = 2 * 1024 * 1024


def read_config(path):
    config = json.loads(Path(path).read_text())
    if not isinstance(config, dict) or set(config) != {"socket", "model"}:
        raise ValueError("A42 PhyAgentOS config needs socket and model")
    if not isinstance(config["socket"], str) or not Path(config["socket"]).is_absolute():
        raise ValueError("Use an absolute PhyAgentOS Unix socket path")
    if not isinstance(config["model"], str) or not config["model"]:
        raise ValueError("Missing PhyAgentOS model")
    return config


class PhyAgentOSClient:
    def __init__(self, config, episode):
        settings = read_config(config)
        self.address = settings["socket"]
        self.model = settings["model"]
        self.episode = episode

    def request(self, action, **payload):
        # A transient provider/network error must not switch to an offline policy.
        # Repeat the same observation while the synchronous controller is paused.
        for attempt in range(3):
            try:
                return self._exchange(action, **payload)
            except RuntimeError as exc:
                if attempt == 2 or "failed (" not in str(exc):
                    raise
                print(f"PhyAgentOS {action} request failed, retrying after {3*(attempt+1)} s", flush=True)
                time.sleep(3 * (attempt+1))

    def _exchange(self, action, **payload):
        body = json.dumps(
            dict(action=action, episode=self.episode, model=self.model, **payload),
            ensure_ascii=False, allow_nan=False,
        ).encode() + b"\n"
        if len(body) > MAX_MESSAGE:
            raise ValueError("A42 PhyAgentOS request exceeds the size limit")
        try:
            with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as channel:
                channel.settimeout(205)
                channel.connect(self.address)
                channel.sendall(body)
                with channel.makefile("rb") as reader:
                    answer = reader.readline(MAX_MESSAGE + 1)
        except OSError as exc:
            raise RuntimeError(f"A42 PhyAgentOS connection failed ({type(exc).__name__})") from exc
        if not answer.endswith(b"\n") or len(answer) > MAX_MESSAGE:
            raise RuntimeError("Incomplete A42 PhyAgentOS reply")
        response = json.loads(answer)
        if response.get("ok") is not True:
            if response.get("retryable") is True:
                # The existing scheduler feeds a ValueError back to the next decision.
                raise ValueError(response["error"])
            raise RuntimeError(response["error"])
        return response["result"]

    def inspect(self, prompt, image, digest):
        return self.request(
            "inspect", prompt=prompt, image=base64.b64encode(image).decode("ascii"), image_sha256=digest,
        )


class ComposablePhyAgentOSPolicy:
    provider = "phyagentos"

    def __init__(self, config, episode, *, enable_pipergo2=False, central_demo=False):
        if __package__:
            from .composable_scheduler import contract_path
        else:
            from composable_scheduler import contract_path

        self.client = PhyAgentOSClient(config, episode)
        self.model = self.client.model
        self.contract = contract_path(enable_pipergo2, central_demo).read_text()

    def decide(self, payload):
        return self.client.request("dispatch", contract=self.contract, observation=payload)
