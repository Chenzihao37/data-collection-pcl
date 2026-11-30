"""Resolve immutable scene revisions and their composed geometry."""

from __future__ import annotations

import json
from pathlib import Path

from .isaac_scene.adapter.artifact_store import artifact_root, read_scene


class ValidatedScenes:
    """Resolve a published scene using the executor's own deployment configuration."""

    def __init__(self, deployment, *, approval_key="a42_pick_assets"):
        configuration = json.loads(Path(deployment).read_text())
        self.root = artifact_root(configuration, "scene")
        self.assets = configuration.get(approval_key, {})

    def read(self, scene_id, *, include_layout=False, allow_empty_layout=False):
        source, sha, layout = read_scene(self.root, scene_id, allow_empty_layout=allow_empty_layout)
        return source, sha, layout if include_layout else layout["entities"]


def bounds(stage, path):
    import numpy as np
    from pxr import Usd, UsdGeom

    prim = stage.GetPrimAtPath(path)
    if not prim:
        raise ValueError(f"Missing scene prim {path}")
    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "render"], False, True)
    box = cache.ComputeWorldBound(prim).ComputeAlignedRange()
    low, high = np.array(box.GetMin()), np.array(box.GetMax())
    if box.IsEmpty() or not np.isfinite([low, high]).all() or (high <= low).any():
        raise ValueError(f"Invalid bounds for {path}")
    return low, high


def xyz(stage, name):
    import numpy as np
    from pxr import UsdGeom

    prim = stage.GetPrimAtPath(name)
    if not prim:
        raise ValueError(f"Missing fixture landmark: {name}")
    return np.array(UsdGeom.XformCache().GetLocalToWorldTransform(prim).ExtractTranslation())

