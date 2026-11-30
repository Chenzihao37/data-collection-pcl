"""Read the native scene and its measured transforms for offline video capture."""

from __future__ import annotations

import json
import shutil
import tempfile
from pathlib import Path

from .config import write_json


class NativeSceneRecorder:
    def __init__(self, backend, profile: str, output: Path, *, extra_paths=()):
        import numpy as np
        import omni.physics.tensors as tensors
        import omni.usd
        from pxr import Gf, Usd, UsdGeom, UsdPhysics, UsdUtils

        self.np = np
        self.stage = stage = omni.usd.get_context().get_stage()
        self.output = output / "native_scene"
        self.output.mkdir()
        if profile == "cart":
            root = backend.actor.path
        elif profile == "quanta":
            root = "/World/A42Integration/Quanta"
        elif profile == "r1pro":
            root = backend.robot.prim_path
        else:
            root = backend.path
        robot = stage.GetPrimAtPath(root)
        if not robot:
            raise RuntimeError(f"Missing native robot prim: {root}")
        self.view = None
        self.read_kinematic = profile == "drone_demo"
        self.robot = robot
        self.Gf, self.UsdGeom = Gf, UsdGeom
        self.stream = None
        self.count = 0
        self.last_tick = None

        if self.read_kinematic:
            body_paths = [root]
        else:
            domain = stage.Traverse() if profile in {"franka", "ur5e"} else Usd.PrimRange(robot)
            candidates = [
                str(prim.GetPath())
                for prim in domain
                if prim.HasAPI(UsdPhysics.RigidBodyAPI)
                and UsdPhysics.RigidBodyAPI(prim).GetRigidBodyEnabledAttr().Get() is not False
            ]
            if profile == "quanta" and not extra_paths:
                candidates.append("/World/A42Integration/Tray")
            candidates = list(dict.fromkeys([*candidates, *extra_paths]))
            if not candidates:
                raise RuntimeError(f"No native rigid body paths found for {profile}")
            frontend = "torch" if profile == "team" else "numpy"
            self.simulation_view = tensors.create_simulation_view(frontend)
            self.view = self.simulation_view.create_rigid_body_view(candidates)
            body_paths = list(self.view.prim_paths)
            if not body_paths or set(candidates) - set(body_paths):
                raise RuntimeError(f"Missing measured paths: {set(candidates) - set(body_paths)}")

        cache = UsdGeom.XformCache()
        scales = [
            list(Gf.Transform(cache.GetLocalToWorldTransform(stage.GetPrimAtPath(path))).GetScale())
            for path in body_paths
        ]
        if profile in {"r1pro", "team"}:
            # OmniGibson removes its temporary USD references when it closes.
            # Save the composed scene while those assets are still available.
            layer = stage.Flatten(addSourceFileComment=False)
            temp_root = Path(tempfile.gettempdir()).resolve()

            def retain_temporary_asset(value):
                asset = Path(value)
                if not asset.is_absolute() or not asset.is_relative_to(temp_root) or not asset.is_file():
                    return value
                target = self.output / "render_assets" / asset.relative_to(temp_root)
                target.parent.mkdir(parents=True, exist_ok=True)
                if not target.exists():
                    shutil.copy2(asset, target)
                return str(target)

            UsdUtils.ModifyAssetPaths(layer, retain_temporary_asset)
        else:
            layer = UsdUtils.FlattenLayerStack(stage)
        if not layer.Export(str(self.output / "scene.usdc")):
            raise RuntimeError("Cannot export the native scene layer stack")
        state = backend.measure()
        self.ticks_per_second = state.get("control_hz", 0) if profile == "r1pro" else state["physics_hz"]
        self.sample_interval = max(1, round(self.ticks_per_second / 25))
        write_json(self.output / "scene.json", dict(
            profile=profile,
            robot_root=root,
            body_paths=body_paths,
            world_scales=scales,
            timeline_hz=self.ticks_per_second,
            pose_source="usd_kinematic" if self.read_kinematic else "physx_world_xyzw",
            initial_state=state,
        ))

    def begin(self, invocation):
        if self.stream is not None:
            self.stream.close()
        file = self.output / (invocation["invocation_id"] + ".jsonl")
        self.stream = file.open("x", encoding="utf-8")
        self.last_tick = None
        self.count = 0

    def sample(self, state, *, force=False):
        if self.stream is None:
            return
        tick = state["world_step"]
        if self.last_tick is not None and (
            tick == self.last_tick or (not force and tick - self.last_tick < self.sample_interval)
        ):
            return
        if self.read_kinematic:
            matrix = self.UsdGeom.XformCache().GetLocalToWorldTransform(self.robot)
            translation = list(matrix.ExtractTranslation())
            quat = matrix.RemoveScaleShear().ExtractRotationQuat()
            poses = [translation + list(quat.GetImaginary()) + [quat.GetReal()]]
        else:
            poses = self.view.get_transforms().tolist()
        if not self.np.isfinite(poses).all():
            raise RuntimeError("Invalid poses in native capture")
        self.stream.write(json.dumps(dict(tick=tick, poses=poses), allow_nan=False) + "\n")
        self.count += 1
        self.last_tick = tick

    def finish(self, state):
        if self.stream is None:
            return
        try:
            self.sample(state, force=True)
            self.stream.flush()
        finally:
            self.stream.close()
            self.stream = None
