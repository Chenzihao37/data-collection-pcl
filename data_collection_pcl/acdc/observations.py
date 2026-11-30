"""Project ACDC's Step 1 depth and pruned object masks into a floor-aligned frame."""

import json
from pathlib import Path

import numpy as np
from PIL import Image


def observe(step):
    from digital_cousins.utils.processing_utils import compute_point_cloud_from_depth, unprocess_depth_linear

    info = json.loads(step.read_text())
    detections = json.loads(Path(info["detected_categories"]).read_text())
    raw = np.asarray(Image.open(info["input_depth"]))
    depth = unprocess_depth_linear(raw, out_limits=info["depth_limits"])
    cloud = compute_point_cloud_from_depth(depth, K=np.asarray(info["K"], dtype=float))
    up = np.array(info["z_direction"], dtype=float)
    up /= np.linalg.norm(up)
    right = np.array([1., 0., 0.]) - up[0] * up
    right /= np.linalg.norm(right)
    frame = np.column_stack((right, np.cross(up, right), up))
    origin = np.asarray(info["origin_pos"], dtype=float)
    if not np.isfinite(frame).all() or not np.isfinite(origin).all():
        raise ValueError("ACDC ground plane is degenerate")
    masks = Path(detections["segmentation_dir"])
    objects = []
    for name, label, mount in zip(detections["names"], detections["phrases_recaptioned"],
                                  detections["mount"], strict=True):
        if Path(name).name != name or not name:
            raise ValueError("Invalid ACDC object name")
        mask = np.asarray(Image.open(masks / f"{name}_nonprojected_mask_pruned.png")) != 0
        vertices = cloud[mask & np.isfinite(depth) & (depth > 0)]
        if len(vertices) < 24:
            raise ValueError(f"Insufficient valid ACDC depth for {name}")
        points = (vertices - origin) @ frame
        low, high = np.quantile(points, [.02, .98], axis=0)
        objects.append({"name": name, "label": label, "low_m": low.tolist(), "high_m": high.tolist(),
                        "wall_mounted": bool(mount.get("wall")), "samples": len(points)})
    return {"objects": objects, "camera_position_m": (-origin @ frame).tolist()}
