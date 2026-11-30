"""Run ACDC's perception models with explicit detection labels and no language API."""

from collections import Counter
from math import prod, radians, tan
from time import perf_counter

import numpy as np
from PIL import Image


def detect(detector, source, image, label):
    boxes, logits, _ = detector.predict_boxes(img=image, caption=label + ".")
    if len(boxes) == 0:
        raise ValueError(f"GroundingDINO did not detect {label}")
    masks = detector.predict_segmentation(img_source=source, boxes=boxes)
    return masks.reshape(len(boxes), *source.shape[:2]), logits.detach().cpu().numpy()


def segment_photo(image, output, labels, max_per_label):
    """Detect captioned objects and segment their boxes without requiring a floor."""
    from digital_cousins.models.grounded_sam_v2 import GroundedSAMv2
    import torch

    start = perf_counter()
    detector = GroundedSAMv2(box_threshold=.22, text_threshold=.18)
    source, network_input = detector.load_image(str(image))
    loaded = perf_counter()
    proposals = []
    with torch.inference_mode():
        for label in labels:
            boxes, scores, _ = detector.predict_boxes(img=network_input, caption=label + ".")
            proposals.extend((label, float(score), box) for box, score in zip(boxes, scores, strict=True))
        detections, suppressed = distinct_detections(proposals, max_per_label)
        detected = perf_counter()
        masks = (detector.predict_segmentation(source, torch.stack([row[2] for row in detections]))
                 .reshape(-1, *source.shape[:2]) if detections else [])
    segmented = perf_counter()
    objects = []
    for (label, confidence, _), mask in zip(detections, masks, strict=True):
        y, x = np.nonzero(mask)
        if len(x) < 24:
            continue
        name = f"detected_{len(objects)+1}"
        filename = f"{name}_mask.png"
        Image.fromarray(mask.astype(np.uint8)*255).save(output / filename)
        objects.append({"name": name, "label": label, "confidence": confidence,
                        "mask": filename, "mask_pixels": len(x),
                        "bbox_px": [int(x.min()), int(y.min()), int(x.max())+1, int(y.max())+1]})
    found = {row["label"] for row in objects}
    return {"objects": objects, "missing_labels": [label for label in labels if label not in found],
            "overlapping_boxes_suppressed": suppressed,
            "image_size_px": [source.shape[1], source.shape[0]], "perception": "groundingdino_sam2",
            "timing_s": {"model_load": loaded-start, "detection": detected-loaded,
                         "segmentation": segmented-detected, "mask_write": perf_counter()-segmented}}


def distinct_detections(proposals, limit):
    # Multiple prompts can detect the same object. Assign the highest-confidence
    # label first, then consider the other labels' remaining proposals.
    selected, coordinates = [], []
    counts = Counter()
    suppressed = 0
    for label, confidence, box in sorted(proposals, key=lambda row: -row[1]):
        if counts[label] >= limit:
            continue
        center, size = np.split(np.asarray(box), 2)
        low, high = center-size/2, center+size/2
        area = prod(size)
        overlapping = False
        for previous_low, previous_high, previous_area in coordinates:
            intersection = prod(np.maximum(0, np.minimum(high, previous_high)-np.maximum(low, previous_low)))
            if intersection > .65 * (area + previous_area - intersection):
                overlapping = True
                break
        if overlapping:
            suppressed += 1
            continue
        counts[label] += 1
        coordinates.append((low, high, area))
        selected.append((label, confidence, box))
    return selected, suppressed


def observe_photo(image, output, labels, depth_backbone, horizontal_fov, max_per_label):
    from digital_cousins.models.depth_anything_v2 import DepthAnythingV2
    from digital_cousins.models.grounded_sam_v2 import GroundedSAMv2
    from digital_cousins.utils.processing_utils import compute_point_cloud_from_depth, unprocess_depth_linear
    import open3d as o3d
    import torch

    detector = GroundedSAMv2(box_threshold=.22, text_threshold=.18)
    source, network_input = detector.load_image(str(image))
    with torch.inference_mode():
        floor_masks, confidence = detect(detector, source, network_input, "floor")
        floor_mask = floor_masks[confidence.argmax()]
        objects = [detect(detector, source, network_input, label) for label in labels]
    del detector

    height, width = floor_mask.shape
    if horizontal_fov is None:
        from digital_cousins.models.perspective_fields import PerspectiveFields

        intrinsics = np.asarray(PerspectiveFields().estimate_camera_intrinsics(str(image)))
        camera = "perspective_fields"
    else:
        focal = width/(2*tan(radians(horizontal_fov)/2))
        intrinsics = np.array([[focal, 0., width/2], [0., focal, height/2], [0., 0., 1.]])
        camera = "assumed_horizontal_fov"

    limits = (0., 20.)
    depth_model = DepthAnythingV2(backbone_size=depth_backbone)
    with torch.inference_mode():
        raw = depth_model.estimate_depth_linear(str(image), str(output/"depth.png"), limits)
    depth = unprocess_depth_linear(raw, out_limits=limits)
    cloud = compute_point_cloud_from_depth(depth, K=intrinsics)
    valid = np.isfinite(depth) & (depth > .05) & (depth < limits[1]-.001)
    floor_points = cloud[floor_mask & valid]
    if len(floor_points) < 100:
        raise ValueError("Insufficient depth samples in the detected floor")
    sample = o3d.geometry.PointCloud()
    sample.points = o3d.utility.Vector3dVector(floor_points[::max(1, len(floor_points)//12000)])
    plane, inliers = sample.segment_plane(distance_threshold=.04, ransac_n=3, num_iterations=1000)
    if len(inliers) < max(60, len(sample.points)//4):
        raise ValueError("No consistent floor plane in the reference photo")
    up = np.array(plane[:3], dtype=float)
    norm = np.linalg.norm(up)
    up /= norm
    origin = np.asarray(sample.points)[inliers].mean(axis=0)
    origin -= (up @ origin + plane[3]/norm)*up
    if up @ origin > 0:
        up *= -1
    right = np.array([1., 0., 0.])-up[0]*up
    right /= np.linalg.norm(right)
    transform = np.column_stack((right, np.cross(up, right), up))
    Image.fromarray(floor_mask.astype(np.uint8)*255).save(output/"floor_mask.png")
    observations = []
    for label, (masks, scores) in zip(labels, objects, strict=True):
        order = np.argsort(-scores, kind="stable")[:max_per_label]
        for index in order:
            mask, score = masks[index], scores[index]
            samples = cloud[mask & valid]
            if len(samples) < 24:
                continue
            name = f"detected_{len(observations)+1}"
            low, high = np.quantile((samples-origin) @ transform, [.02,.98], axis=0)
            observations.append({"name":name, "label":label, "low_m": low.tolist(), "high_m": high.tolist(),
                                 "wall_mounted":False, "samples":len(samples), "confidence":float(score)})
            Image.fromarray(mask.astype(np.uint8)*255).save(output/f"{name}_mask.png")
    if not observations:
        raise ValueError("No object has enough valid depth samples")
    return {"objects": observations, "camera_position_m": (-origin @ transform).tolist(),
            "intrinsics": intrinsics.tolist(), "intrinsics_source": camera,
            "horizontal_fov_deg": horizontal_fov, "depth_backbone": depth_backbone,
            "perception": "groundingdino_sam2_depth_anything"}
