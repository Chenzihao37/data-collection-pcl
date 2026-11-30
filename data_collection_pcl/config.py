"""Local link configuration and read-only preflight; no simulator imports."""

from __future__ import annotations

import hashlib
import json
import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .contracts import PROFILES

PACKAGE = Path(__file__).resolve().parent
DEFAULT_CONFIG = PACKAGE / "local/config.json"


def digest(path: Path) -> str:
    checksum = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            checksum.update(block)
    return checksum.hexdigest()


def write_json(path: Path, value: Any) -> None:
    """Replace one report atomically; reject non-finite JSON."""
    payload = json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    temporary = path.with_suffix(path.suffix + ".pending")
    with temporary.open("w", encoding="utf-8") as stream:
        stream.write(payload)
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)
    descriptor = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


@dataclass(frozen=True)
class Config:
    project: Path
    source_root: Path
    recording: Path
    isaacsim: Path
    python_env: Path
    output: Path
    host: str = "127.0.0.1"
    port: int = 19142
    cart_spawn_xyz_m: tuple[float, float, float] = (1.48, -4.45, 0.081572)
    cart_spawn_yaw_rad: float = math.pi / 2
    candidate: Path | None = None
    legacy_runtime: Path | None = None
    og_python_env: Path | None = None
    record_native_video: bool = False

    @classmethod
    def load(cls, path: Path = DEFAULT_CONFIG) -> Config:
        data = json.loads(path.read_text(encoding="utf-8"))
        path_keys = ("project", "source_root", "recording", "isaacsim", "python_env", "output")
        required = {*path_keys, "host", "port"}
        optional = {
            "cart_spawn_xyz_m",
            "cart_spawn_yaw_rad",
            "candidate",
            "legacy_runtime",
            "og_python_env",
            "record_native_video",
        }
        if not required <= set(data) or set(data) - required - optional:
            raise ValueError("Config fields must match config.example.json")
        if data["host"] != "127.0.0.1":
            raise ValueError("The development API is restricted to IPv4 loopback")
        if type(data.get("record_native_video", False)) is not bool:
            raise ValueError("record_native_video must be a boolean")
        if type(data["port"]) is not int or not 1024 <= data["port"] <= 65535:
            raise ValueError("port must be an integer in [1024, 65535]")
        paths = {}
        for key in path_keys:
            if not isinstance(data[key], str) or not data[key]:
                raise ValueError(f"{key} must be a path string")
            candidate = Path(data[key]).expanduser()
            # Template paths are package-relative, not cwd-dependent.
            paths[key] = (candidate if candidate.is_absolute() else PACKAGE / candidate).resolve()
        for name in ("candidate", "legacy_runtime", "og_python_env"):
            reference = data.get(name)
            if reference is not None:
                if not isinstance(reference, str) or not reference:
                    raise ValueError(f"{name} must be a path string")
                candidate_path = Path(reference).expanduser()
                paths[name] = (
                    candidate_path if candidate_path.is_absolute() else PACKAGE / candidate_path
                ).resolve()
        spawn = data.get("cart_spawn_xyz_m", [1.48, -4.45, 0.081572])
        yaw = data.get("cart_spawn_yaw_rad", math.pi / 2)
        if not isinstance(spawn, list) or len(spawn) != 3:
            raise ValueError("cart_spawn_xyz_m must contain three numbers")
        for value in [*spawn, yaw]:
            if (
                isinstance(value, bool)
                or not isinstance(value, (float, int))
                or not math.isfinite(value)
            ):
                raise ValueError("Cart initial pose must contain finite numbers")
        return cls(
            **paths,
            host=data["host"],
            port=data["port"],
            cart_spawn_xyz_m=tuple(spawn),
            cart_spawn_yaw_rad=float(yaw),
            record_native_video=data.get("record_native_video", False),
        )

    def snapshot_files(self) -> tuple[Path, Path]:
        manifest = json.loads((self.recording / "recording_manifest.json").read_text())
        files = []
        for key in ("initial_scene", "initial_session"):
            row = manifest[key]
            path = (self.recording / row["file"]).resolve(strict=True)
            if not path.is_relative_to(self.recording):
                raise ValueError(f"Recording {key} escapes its directory")
            if digest(path) != row["sha256"]:
                raise ValueError(f"Recording {key} SHA256 does not match manifest")
            files.append(path)
        return files[0], files[1]

    def preflight(self, profile: str = "cart") -> dict[str, Any]:
        if profile not in PROFILES:
            raise ValueError("Unknown robot profile")
        if profile not in {"cart", "quanta"}:
            return self.robot_preflight(profile)
        required = [
            self.project / "native_navigation.py",
            self.project / "provenance.py",
            self.source_root / "PhyAgentOS/rollout/zm_drive.py",
            self.source_root / "PhyAgentOS/zm_robot/zm_robot_isaac/usd/zm_robot/zm_robot.usd",
            self.isaacsim / "setup_conda_env.sh",
            self.python_env / "bin/python",
            self.recording / "recording_manifest.json",
        ]
        missing = [str(path) for path in required if not path.is_file()]
        if missing:
            raise FileNotFoundError("Missing linked dependencies: " + ", ".join(missing))
        initial, session = self.snapshot_files()
        protected = [*required[:4], initial, session]
        if profile == "quanta":
            protected.extend(self.quanta_inputs())
        return {
            "passed": True,
            "scope": "File/hash preflight only; no simulator or physical motion",
            "source_files": {str(path): digest(path) for path in protected},
            "physics_hz": 240,
            "backend": f"isaac-{profile}-only",
            "cart_spawn_xyz_m": list(self.cart_spawn_xyz_m),
            "cart_spawn_yaw_rad": self.cart_spawn_yaw_rad,
        }

    def quanta_inputs(self) -> list[Path]:
        if self.candidate is None:
            raise ValueError("Link the Quanta candidate with configure-quanta first")
        pinned = {
            self.candidate
            / "assets/quanta_ex001_candidate.usdc": "e8691d8be4aaa78f3ec226ed43ffdb60f9d97baf4d6b7c6afff745cd697e237e",
            self.candidate
            / "scripts/candidate_quanta_atomic.py": "98c212827b124868dca7db4a6acff19da30f5b315a6934621bd67d1a7483d601",
        }
        for path, expected in pinned.items():
            if not path.is_file() or digest(path) != expected:
                raise ValueError(
                    f"Quanta candidate missing or different from reviewed version: {path}"
                )
        return [*pinned, self.project / "task_scene.py", self.source_root / "action2/quanta_x1_demo.py"]

    def quanta_generated_preflight(self) -> dict[str, Any]:
        required = [
            *self.quanta_inputs(), self.project / "provenance.py",
            self.project / "upstream_manifest.json", self.isaacsim / "setup_conda_env.sh",
            self.python_env / "bin/python",
        ]
        return {"passed": True, "backend": "isaac-quanta-scene", "physics_hz": 240,
                "source_files": {str(path): digest(path) for path in required}}

    def robot_preflight(self, profile: str) -> dict[str, Any]:
        """Standalone robot inputs; no dependency on the large A42 snapshot."""
        root = self.source_root
        vendor = root / "PhyAgentOS/rollout/vendor/internutopia_extension"
        required = [
            self.project / "provenance.py",
            self.isaacsim / "setup_conda_env.sh",
            self.python_env / "bin/python",
        ]
        if profile != "r1pro":
            required.append(root / "action2/isaacsim_physics_headless.kit")
        if profile == "ur5e":
            required += [
                root / "action2/ur5e_pick_place_demo.py",
                root / "action2/assets/ur5e_pick_place/source/ur5e_local.usd",
                root / "action2/assets/ur5e_pick_place/source/Robotiq_2F_85_flattened.usd",
            ]
            required += [
                root / "action2/ur5e_pick_place_config" / n
                for n in (
                    "ur5e_robot_description.yaml",
                    "ur5e_robotiq.urdf",
                    "ur5e_rmpflow_config.yaml",
                )
            ]
        elif profile == "franka":
            required += [
                root / "asserts/robots/franka/franka.usd",
                root / "PhyAgentOS/rollout/franka_pick_place.py",
            ]
        elif profile in {"aliengo", "g1", "pipergo2"}:
            if self.legacy_runtime is None or not (self.legacy_runtime / "deps").is_dir():
                raise ValueError(
                    "Link the existing legacy runtime/deps with configure-legacy first"
                )
            asset = {
                "aliengo": "aliengo_camera.usd",
                "g1": "g1_29dof_color.usd",
                "pipergo2": "pipergo2.usd",
            }[profile]
            control = (
                "g1_move_by_speed_controller"
                if profile == "g1"
                else "aliengo_move_by_speed_controller"
            )
            policy = (
                "g1/policy/move_by_speed/g1_15000.onnx"
                if profile == "g1"
                else "aliengo/policy/move_by_speed/aliengo_loco_model_4000.pt"
            )
            required += [
                root / "asserts/robots" / profile / asset,
                root / "asserts/robots" / policy,
                vendor / "robots" / (profile + ".py"),
                vendor / "configs/robots" / (profile + ".py"),
                vendor / "controllers" / (control + ".py"),
            ]
        elif profile == "drone_demo":
            required += [
                root / "action2/coherent_drone_demo.py",
                root / "action2/assets/coherent_crazyflie/cf2x.usd",
            ]
        elif profile == "r1pro":
            if self.og_python_env is None:
                raise ValueError(
                    "Link the original OmniGibson Python environment with configure-legacy first"
                )
            required += [
                self.og_python_env / "bin/python",
                root / "action/r1pro_flat_scene.py",
                root / "action/r1pro_manipulation_demo.py",
                root / "action/r1pro_og_compat.py",
            ]
        missing = [str(p) for p in required if not p.is_file()]
        if missing:
            raise FileNotFoundError("Missing robot inputs: " + ", ".join(missing))
        return {
            "passed": True,
            "scope": "Read-only robot inputs; native acceptance required",
            "backend": f"isaac-{profile}-only",
            "source_files": {
                str(p): digest(p)
                for p in required
                if p.name != "python" and p.suffix not in {".sh"}
            },
            "physics_hz": {"ur5e": 240, "franka": 120, "drone_demo": 60, "r1pro": 120}.get(
                profile, 200
            ),
        }


def configure(targets: dict[str, Path], output: Path, port: int) -> Path:
    """Create ignored local links, refusing to replace an existing configuration."""
    expected = {"project", "source_root", "recording", "isaacsim", "python_env"}
    if set(targets) != expected:
        raise ValueError("Exactly five dependency links are required")
    resolved = {key: value.expanduser().resolve(strict=True) for key, value in targets.items()}
    if any(not path.is_dir() for path in resolved.values()):
        raise ValueError("Dependency targets must be directories")
    if DEFAULT_CONFIG.parent.exists():
        raise FileExistsError("local/ already exists; inspect it before configuring a new machine")
    output = output.expanduser().resolve()
    if output.is_relative_to(PACKAGE.parents[2]):
        raise ValueError("Runtime outputs must be outside the source repository")
    output.mkdir(parents=True, exist_ok=True)
    links = DEFAULT_CONFIG.parent / "deps"
    links.mkdir(parents=True)
    for key, target in resolved.items():
        (links / key).symlink_to(target, target_is_directory=True)
    (DEFAULT_CONFIG.parent / "output").symlink_to(output, target_is_directory=True)
    data = json.loads((PACKAGE / "config.example.json").read_text())
    data["port"] = port
    write_json(DEFAULT_CONFIG, data)
    return DEFAULT_CONFIG


def configure_quanta(candidate: Path) -> Path:
    """Add the optional, ignored Quanta dependency link without copying assets."""
    Config.load()  # Require a valid base configuration before changing it.
    candidate = candidate.expanduser().resolve(strict=True)
    if not candidate.is_dir():
        raise ValueError("candidate must be a directory")
    link = DEFAULT_CONFIG.parent / "deps/candidate"
    if link.is_symlink() and link.resolve() == candidate:
        pass
    elif link.exists() or link.is_symlink():
        raise FileExistsError(link)
    else:
        link.symlink_to(candidate, target_is_directory=True)
    data = json.loads(DEFAULT_CONFIG.read_text())
    data["candidate"] = "local/deps/candidate"
    write_json(DEFAULT_CONFIG, data)
    return DEFAULT_CONFIG


def configure_legacy(runtime: Path, og_python: Path) -> Path:
    """Link existing policy packages and the separate OmniGibson environment."""
    Config.load()
    data = json.loads(DEFAULT_CONFIG.read_text())
    for name, target in (("legacy_runtime", runtime), ("og_python_env", og_python)):
        target = target.expanduser().resolve(strict=True)
        link = DEFAULT_CONFIG.parent / "deps" / name
        if link.is_symlink() and link.resolve() == target:
            pass
        elif link.exists() or link.is_symlink():
            raise FileExistsError(link)
        else:
            link.symlink_to(target, target_is_directory=True)
        data[name] = "local/deps/" + name
    write_json(DEFAULT_CONFIG, data)
    return DEFAULT_CONFIG
