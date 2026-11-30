"""Shared lifecycle for isolated native robot profiles; no Core changes."""

from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Any

from .config import Config, digest, write_json


class StandaloneBackend:
    def __init__(self, config: Config, output: Path, profile: str):
        self.config, self.output, self.profile = config, output, profile
        self.report = config.preflight(profile)
        self.owner = threading.get_ident()
        self.app = self.world = self.trace = None
        self.initialized = False
        self.checkpoint = None

    def owner_only(self) -> None:
        if threading.get_ident() != self.owner:
            raise RuntimeError("Native runtime accessed outside the owner thread")

    def start_app(self) -> None:
        self.owner_only()
        from isaacsim import SimulationApp

        self.app = SimulationApp(
            {
                "headless": True,
                "renderer": "",
                "create_new_stage": True,
                "multi_gpu": False,
                "limit_cpu_threads": 8,
                "extra_args": [
                    "--portable-root",
                    str(self.output / "kit_runtime"),
                    "--/app/settings/persistent=false",
                ],
            },
            experience=str(self.config.source_root / "action2/isaacsim_physics_headless.kit"),
        )
        self.trace = (self.output / "measurements.jsonl").open("x", encoding="utf-8")

    def protect_layers(self) -> None:
        for layer in self.world.stage.GetUsedLayers():
            if layer.realPath:
                self.report["source_files"][layer.realPath] = digest(Path(layer.realPath))

    def observe(self, state: dict[str, Any]) -> None:
        if self.trace is not None and state["world_step"] % 12 == 0:
            self.trace.write(json.dumps(state, allow_nan=False) + "\n")
        if self.checkpoint is not None:
            self.checkpoint(state)

    def close(self) -> None:
        self.owner_only()
        try:
            if self.initialized:
                try:
                    self.report["shutdown_stop"] = self.stop()
                except Exception as error:
                    self.report["shutdown_stop"] = {"stopped": False, "error": str(error)}
            changed = [
                name
                for name, expected in self.report["source_files"].items()
                if digest(Path(name)) != expected
            ]
            self.report.update(source_files_unchanged=not changed, changed_files=changed)
            write_json(self.output / "backend.json", self.report)
        finally:
            if self.trace is not None:
                self.trace.close()
            if self.app is not None:
                self.app.close()
