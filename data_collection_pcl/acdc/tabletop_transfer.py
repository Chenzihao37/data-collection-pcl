"""Project photographed contact points onto a known Isaac tabletop."""

import argparse
import json
from math import atan2, cos, degrees, radians, sin
from pathlib import Path

import numpy as np


def transform(matrix, points):
    points = np.asarray(points, dtype=float)
    homogeneous = np.column_stack((points, np.ones(len(points)))) @ matrix.T
    if np.any(np.abs(homogeneous[:, 2]) < 1e-10):
        raise ValueError("A point projects outside the calibrated plane")
    return homogeneous[:, :2] / homogeneous[:, 2, None]


def normalized(points):
    center = points.mean(axis=0)
    radius = np.linalg.norm(points - center, axis=1).mean()
    if radius < 1e-10:
        raise ValueError("Calibration anchors must span an area")
    factor = np.sqrt(2.) / radius
    matrix = np.array([[factor, 0., -factor * center[0]],
                       [0., factor, -factor * center[1]], [0., 0., 1.]])
    return transform(matrix, points), matrix


def fit_plane(anchors):
    if len(anchors) < 4:
        raise ValueError("At least four matched tabletop anchors are required")
    pixels, xy = (np.asarray([row[key] for row in anchors], dtype=float) for key in ("pixel", "table_xy_m"))
    if any(points.shape != (len(anchors), 2) or not np.isfinite(points).all() for points in (pixels, xy)):
        raise ValueError("Calibration anchors need finite XY pairs")
    source, src_matrix = normalized(pixels)
    target, dst_matrix = normalized(xy)
    system = []
    for (x, y), (u, v) in zip(source, target, strict=True):
        system.extend(([x, y, 1., 0., 0., 0., -x * u, -y * u, -u],
                       [0., 0., 0., x, y, 1., -x * v, -y * v, -v]))
    _, values, vectors = np.linalg.svd(system)
    if values[7] <= 1e-9 * values[0]:
        raise ValueError("Calibration anchors must span two-dimensional space in both planes")
    plane = np.linalg.solve(dst_matrix, vectors[-1].reshape(3, 3) @ src_matrix)
    errors = np.linalg.norm(transform(plane, pixels) - xy, axis=1)
    return plane, float(np.sqrt(np.mean(errors**2)))


def make_layout(request):
    layout = request["layout"]
    table_id = request["table_id"]
    table = next((item for item in layout["entities"] if item["id"] == table_id), None)
    if table is None or table["support_id"] != "floor":
        raise ValueError("The layout needs a named floor-supported tabletop")
    plane, error = fit_plane(request["calibration"]["anchors"])
    dimensions = np.asarray(request["table_size_m"], dtype=float)
    top = float(request["table_top_z_m"])
    frame_size = np.asarray(request["image_size_px"], dtype=float)
    if any(size.shape != (2,) or not np.isfinite(size).all() or np.any(size <= 0) for size in (dimensions, frame_size)):
        raise ValueError("Positive tabletop and reference image dimensions are required")
    if not np.isfinite(top) or top <= table["position_m"][2]:
        raise ValueError("The tabletop Z must be above the table origin")
    angle = radians(table["yaw_deg"])
    rotation = np.array([[cos(angle), -sin(angle)], [sin(angle), cos(angle)]])
    entities = list(layout["entities"])
    ids = {entity["id"] for entity in entities}
    observations = []
    for obj in request["objects"]:
        if obj["id"] in ids:
            raise ValueError(f"Duplicate tabletop entity {obj['id']}")
        ids.add(obj["id"])
        pixel = np.asarray(obj["contact_px"], dtype=float)
        if pixel.shape != (2,) or not np.isfinite(pixel).all() or np.any((pixel < 0) | (pixel >= frame_size)):
            raise ValueError(f"Contact point falls outside the reference image: {obj['id']}")
        point, = transform(plane, [pixel])
        if np.any(np.abs(point) >= dimensions / 2):
            raise ValueError(f"Contact point falls outside the tabletop: {obj['id']}")
        yaw = obj.get("yaw_deg", 0.)
        if "axis_px" in obj:
            first, last = transform(plane, obj["axis_px"])
            dx, dy = last - first
            if np.hypot(dx, dy) < 1e-10:
                raise ValueError(f"Orientation needs two distinct projected points: {obj['id']}")
            yaw = degrees(atan2(dy, dx))
        world = np.asarray(table["position_m"][:2]) + rotation @ point
        placed = {"id": obj["id"], "asset_id": obj["asset_id"], "position_m": [*world.tolist(), top],
                  "yaw_deg": (yaw + table["yaw_deg"] + 180.) % 360. - 180., "support_id": table_id}
        entities.append(placed)
        observations.append({**obj, "table_xy_m": point.tolist(), "world_position_m": placed["position_m"],
                             "world_yaw_deg": placed["yaw_deg"]})
    return {"layout": {**layout, "entities": entities}}, {
        "calibration": request["calibration"], "scene_table_id": table_id,
        "reference_image_size_px": request["image_size_px"], "reprojection_rms_m": error,
        "pixel_to_table_xy": plane.tolist(), "observations": observations,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path, help="JSON with photo anchors, object contacts and the target table")
    parser.add_argument("--output", type=Path, required=True, help="isaac.scene.build payload")
    parser.add_argument("--provenance", type=Path, required=True)
    args = parser.parse_args()
    layout, provenance = make_layout(json.loads(args.reference.read_text()))
    for path, data in ((args.output, layout), (args.provenance, provenance)):
        path.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
