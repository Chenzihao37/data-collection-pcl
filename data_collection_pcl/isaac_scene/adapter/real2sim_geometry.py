"""Isolated point-cloud and procedural mesh operations in metre-based coordinates."""

import numpy as np
import trimesh


def bounds(points):
    center = points.mean(axis=0)
    _, axes = np.linalg.eigh(np.cov(points, rowvar=False))
    axes = axes[:, ::-1]
    if np.linalg.det(axes) < 0:
        axes[:, -1] *= -1
    local = (points - center) @ axes
    low, high = local.min(axis=0), local.max(axis=0)
    return {"axis_aligned_min": points.min(axis=0).tolist(), "axis_aligned_max": points.max(axis=0).tolist(),
            "pca_box": {"center": (center + axes @ ((low + high) / 2)).tolist(),
                        "size": (high - low).tolist(), "axes_columns": axes.tolist()}}


def fit_plane(points, region):
    low, high = np.asarray(region["min_m"]), np.asarray(region["max_m"])
    if not (low < high).all():
        raise ValueError("Each region minimum must be below its maximum")
    selection = points[((points >= low) & (points <= high)).all(axis=1)]
    kind, tolerance = region["kind"], region.get("tolerance_m", .025)
    stats = {"kind": kind, "region_points": len(selection), "tolerance_m": tolerance, "status": "no_fit"}
    if len(selection) < 20:
        return stats

    def suitable(normal):
        vertical_component = abs(normal[2])
        return vertical_component <= .35 if kind == "wall" else vertical_component >= .94

    rng = np.random.default_rng(128)
    subset = selection[rng.choice(len(selection), 12000, replace=False)] if len(selection) > 12000 else selection
    best, votes = None, 0
    for indices in rng.integers(len(subset), size=(360, 3)):
        a, b, c = subset[indices]
        normal = np.cross(b - a, c - a)
        norm = np.linalg.norm(normal)
        if norm < 1e-9:
            continue
        normal /= norm
        if not suitable(normal):
            continue
        offset = -float(normal @ a)
        count = int((np.abs(subset @ normal + offset) <= tolerance).sum())
        if count > votes:
            best, votes = (normal, offset), count
    if votes < max(20, len(subset) * .05):
        return stats
    normal, offset = best
    inliers = selection[np.abs(selection @ normal + offset) <= tolerance]
    center = inliers.mean(axis=0)
    singular, axes = np.linalg.eigh(np.cov(inliers, rowvar=False))
    normal = axes[:, 0]
    if not suitable(normal) or singular[1] < 1e-9:
        return stats
    if normal[2 if kind != "wall" else np.argmax(abs(normal[:2]))] < 0:
        normal *= -1
    residuals = (selection - center) @ normal
    keep = abs(residuals) <= tolerance
    count = int(keep.sum())
    if count < 20:
        return stats
    return {**stats, "status": "fit", "normal": normal.tolist(), "offset_m": -float(normal @ center),
            "centroid_m": center.tolist(), "inlier_count": count, "inlier_fraction": float(keep.mean()),
            "rmse_m": float(np.sqrt(np.mean(residuals[keep] ** 2)))}


def pointcloud(source, destination, arguments, *, source_units="input_units"):
    cloud = trimesh.load(source, process=False)
    if not isinstance(cloud, trimesh.PointCloud):
        raise ValueError("Expected a PLY point cloud without mesh faces")
    points = np.asarray(cloud.vertices, dtype=np.float64)
    valid = np.isfinite(points).all(axis=1)
    points = points[valid]
    if len(points) < 3:
        raise ValueError("Point cloud contains fewer than three finite points")
    points *= arguments.get("length_scale", 1.)
    z_up = arguments.get("input_z_up", False)
    if "camera_to_z_up" in arguments:
        matrix = np.reshape(arguments["camera_to_z_up"], (4, 4))
        rotation = matrix[:3, :3]
        if (not np.allclose(matrix[3], [0, 0, 0, 1], atol=1e-6)
                or not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-4)
                or not np.isclose(np.linalg.det(rotation), 1., atol=1e-4)):
            raise ValueError("camera_to_z_up must be a proper rigid transform")
        points = points @ rotation.T + matrix[:3, 3]
        z_up = True
    regions = arguments.get("regions", [])
    units = "metres" if "length_scale" in arguments else source_units
    if regions and not z_up:
        raise ValueError("Plane regions need a confirmed Z-up frame or camera_to_z_up")
    if regions and units == "input_units":
        raise ValueError("Set length_scale explicitly for a PLY whose length units are unspecified")
    colors = cloud.colors[valid] if len(cloud.colors) == len(valid) else None
    trimesh.PointCloud(points, colors=colors).export(destination)
    readback = trimesh.load(destination, process=False)
    if len(readback.vertices) != len(points) or not np.isfinite(readback.vertices).all():
        raise ValueError("Point cloud readback failed")
    return {"point_count": len(points), "dropped_nonfinite": int((~valid).sum()),
            "bounds": bounds(points), "planes": [fit_plane(points, region) for region in regions],
            "frame": "z_up_right_handed" if z_up else "input_axes",
            "units": units}


def procedural(destination, arguments, mesh_metrics):
    height = arguments["height_m"]
    if arguments["shape"] == "box":
        mesh = trimesh.creation.box(extents=[arguments["width_m"], arguments["depth_m"], height])
    else:
        mesh = trimesh.creation.cylinder(radius=arguments["diameter_m"] / 2., height=height, sections=64)
    mesh.apply_translation([0., 0., height / 2.])
    color = np.asarray([*arguments["rgb"], 1.])
    mesh.visual = trimesh.visual.TextureVisuals(material=trimesh.visual.material.PBRMaterial(
        baseColorFactor=color, roughnessFactor=.53, metallicFactor=0.))
    mesh.export(destination)
    reopened = trimesh.load(destination, force="mesh", process=False)
    if not np.allclose(reopened.bounds, mesh.bounds, atol=1e-6) or not reopened.is_watertight:
        raise ValueError("Procedural asset did not preserve dimensions or watertight mesh")
    return {"mesh": mesh_metrics(reopened), "rgb": arguments["rgb"]}
