"""Run licensed photo matching for one Forge action."""

import argparse
import json
from pathlib import Path

from PIL import Image
from visual_match import match, related_words
from vision_runtime import configure, load_scene_package, use_detector_text_weights


def save(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def preview_index(path):
    if not path.is_file():
        return {}
    entries = json.loads(path.read_text())
    if entries.get("schema_version") == "isaac-asset-preview-index/v1":
        entries = {row["asset_id"]: list(row["previews"].values())
                   for row in entries["assets"] if row["status"] == "pass"}
    return {asset_id: [str(path.parent / view) for view in views] for asset_id, views in entries.items()}


def analyze(config, request):
    from behavior_scene import register_photo_candidates
    from catalog import Catalog

    photo = config["photo_runtime"]
    job = Path(request["job_dir"])
    image = Path(request["photo"])
    with Image.open(image) as check:
        if check.format not in {"JPEG", "PNG"} or check.width * check.height > 24_000_000:
            raise ValueError("Expected a PNG or JPEG upload of up to 24 megapixels")
        check.verify()
    support = {item["label"]: item["support"] for item in request["arguments"]["objects"]}
    if len(support) != len(request["arguments"]["objects"]):
        raise ValueError("Each detection label needs one support mode")

    source = Path(photo["source"])
    load_scene_package(source)
    configure()
    use_detector_text_weights(source / "checkpoints/groundingdino_swint_ogc.pth")
    from local_perception import segment_photo

    output = job / "acdc_output"
    output.mkdir()
    masks = segment_photo(image, output, list(support), 1)
    save(output / "pcl_masks.json", masks)
    if not masks["objects"]:
        report = {**masks, "image": request["arguments"]["image"]}
    else:
        catalog = Catalog(config)
        candidates = job / "candidates.json"
        asset_map = Path(photo["asset_map"]) if photo.get("asset_map") else None
        save(candidates, {
            "image": str(image),
            "catalog": {label: catalog.search({
                "query": " ".join(sorted(related_words(label)))[:120] or label, "limit": 20,
                "support_mode": support[label],
            })["assets"] for label in dict.fromkeys(row["label"] for row in masks["objects"])},
            "previews": preview_index(Path(photo["preview_index"])),
            "asset_map": json.loads(asset_map.read_text()) if asset_map else {},
        })
        report = match(job, Path(photo["archive"]), candidates, Path(photo["dino_source"]),
                       Path(photo["dino_weights"]), Path(photo["behavior_archive"]))
        register_photo_candidates(report, support, photo["data"], photo["registry"])
        report.update(image=request["arguments"]["image"], image_size_px=masks["image_size_px"],
                      perception_timing_s=masks["timing_s"], candidates_by_support=support)
    save(job / "summary.json", report)

    def public(candidate, *, behavior=False):
        if candidate is None:
            return None
        key = "behavior_forge_id" if behavior else "asset_id"
        if not candidate.get(key):
            return None
        return {"asset_id": candidate[key], "label": candidate["label"],
                "score": round(candidate["match_score"], 4),
                **({"size_m": candidate["size_m"]} if "size_m" in candidate else {})}

    objects = [{"label": item["label"], "support": support[item["label"]],
                "bbox_px": item["bbox_px"],
                "behavior": [row for row in [public(item["behavior_best"], behavior=True),
                             *(public(candidate, behavior=True) for candidate in item["top_acdc"])] if row],
                "pcl": [row for row in (public(candidate) for candidate in item["top_pcl"]) if row],
                "pcl_text_candidates": item["text_candidates"][:3]}
               for item in report["objects"]]
    for item in objects:
        item["behavior"] = list({row["asset_id"]: row for row in item["behavior"]}.values())
    save(job / "result.json", {"image": report["image"], "objects": objects,
                               "missing_labels": report["missing_labels"]})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--request", type=Path, required=True)
    args = parser.parse_args()
    analyze(json.loads(args.config.read_text()), json.loads(args.request.read_text()))
