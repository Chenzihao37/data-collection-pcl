"""Compare masked photo crops to views from the ACDC archive and the PCL catalog."""

import argparse
import io
import json
import os
import re
from pathlib import Path
from time import perf_counter
from zipfile import ZipFile


DINO_REVISION = "7764ea0f912e53c92e82eb78a2a1631e92725fc8"
MODIFIERS = set("black blue brown green grey gray orange pink purple red white yellow small large shaped textured".split())
ALIASES = (
    {"corn", "cob", "maize", "pepper"}, {"grape", "grapes", "berry", "berries", "fruit", "citrus"},
    {"sofa", "couch", "loveseat"}, {"plate", "dish", "saucer"}, {"chair", "armchair", "stool"},
    {"table", "desk", "workbench"}, {"block", "cube", "channel", "bracket", "socket", "piece", "prism"},
)


def words(label):
    result = set(re.findall(r"[a-z0-9]+", label.casefold())) - MODIFIERS
    if "grapes" in result:
        result.remove("grapes")
        result.add("grape")
    return result


def related_words(label):
    query = words(label)
    return query.union(*(group for group in ALIASES if query & group))


def snapshots(archive):
    """Read the ZIP directory once and keep one representative image per model."""
    by_category = {}
    for member in archive.namelist():
        parts = member.split("/")
        if len(parts) != 5 or parts[:2] != ["assets", "objects"] or parts[3] != "snapshot":
            continue
        category, filename = parts[2], parts[4]
        prefix = category + "_"
        if filename.startswith(prefix) and filename.endswith(".png"):
            model = filename[len(prefix):-4]
            by_category.setdefault(category, {})[model] = member
    return by_category


def behavior_models(path):
    if path is None:
        return None, set()
    with ZipFile(path) as archive:
        version = archive.read("VERSION").decode().strip()
        models = set()
        for name in archive.namelist():
            parts = name.split("/")
            if len(parts) == 5 and parts[0] == "objects" and parts[3] == "usd":
                _, category, model, _, filename = parts
                if filename == f"{model}.encrypted.usd":
                    models.add(f"{category}/{model}")
    return version, models


def select_categories(label, categories):
    direct = words(label)
    related = related_words(label)
    exact = sorted(category for category in categories if words(category) == direct)
    if exact:
        return exact
    ranked = []
    for category in categories:
        tags = words(category)
        overlap = len(related & tags)
        if overlap:
            relevance = 2 * len(direct & tags) + overlap - .35 * len(tags - related)
            ranked.append((-relevance, category))
    return [category for _, category in sorted(ranked)[:4]]


def subject(image, mask=None):
    import numpy as np
    from PIL import Image, ImageOps

    rgb = np.asarray(image.convert("RGB"))
    if mask is None:
        alpha = np.asarray(image.convert("RGBA"))[:, :, 3]
        if alpha.min() < 255:
            mask = alpha > 127
        else:
            edges = np.concatenate((rgb[0], rgb[-1], rgb[:, 0], rgb[:, -1]))
            background = np.median(edges, axis=0)
            border_noise = np.max(np.abs(edges - background), axis=1)
            contrast = max(7., float(np.percentile(border_noise, 98)) + 3.)
            mask = np.max(np.abs(rgb - background), axis=2) >= contrast
    y, x = np.nonzero(mask)
    if not len(x):
        raise ValueError("Preview contains an empty foreground mask")
    cut = np.where(mask[:, :, None], rgb, 128).astype(np.uint8)
    crop = Image.fromarray(cut[y.min():y.max()+1, x.min():x.max()+1])
    crop = ImageOps.contain(crop, (192, 192), Image.Resampling.LANCZOS)
    canvas = Image.new("RGB", (224, 224), (128, 128, 128))
    canvas.paste(crop, ((224-crop.width)//2, (224-crop.height)//2))
    return canvas


def load_encoder(source, weights):
    import torch

    os.environ.setdefault("XFORMERS_DISABLED", "1")
    model = torch.hub.load(str(source), "dinov2_vits14", source="local", pretrained=False)
    model.load_state_dict(torch.load(weights, weights_only=True, map_location="cpu"))
    return model.eval().cuda()


def encode(model, images):
    import numpy as np
    import torch

    mean = torch.tensor([.485, .456, .406], device="cuda")[None, :, None, None]
    std = torch.tensor([.229, .224, .225], device="cuda")[None, :, None, None]
    batches = []
    with torch.inference_mode():
        for index in range(0, len(images), 24):
            rgb = np.stack([np.asarray(img) for img in images[index:index+24]])
            values = torch.from_numpy(rgb).cuda().permute(0, 3, 1, 2).float() / 255
            features = model.forward_features((values-mean)/std)["x_norm_clstoken"]
            batches.append(torch.nn.functional.normalize(features, dim=-1).cpu().numpy())
    return np.concatenate(batches)


def appearance(image):
    import numpy as np

    rgb = np.asarray(image, dtype=float)
    mask = np.max(np.abs(rgb-128), axis=2) > 12
    y, x = np.nonzero(mask)
    if not len(x):
        return np.array([.5, .5, .5]), 1., 0.
    width, height = x.max()-x.min()+1, y.max()-y.min()+1
    return np.median(rgb[mask], axis=0)/255, min(width, height)/max(width, height), len(x)/(width*height)


def preview_cards(rows, previews):
    cards = []
    for row in rows:
        for path in previews.get(row["asset_id"], []):
            if Path(path).is_file():
                cards.append(({"library": "pcl", "candidate_id": row["asset_id"], "asset_id": row["asset_id"],
                               "label": row["label"], "source": row["source"],
                               "size_m": row["metadata"].get("size_m")}, path))
    return cards


def sheet(path, comparisons):
    from PIL import Image, ImageDraw

    thumb = 172
    image = Image.new("RGB", (3 * (thumb+12), len(comparisons)*(thumb+37)+25), "white")
    draw = ImageDraw.Draw(image)
    for index, title in enumerate(("Photo mask", "ACDC image match", "PCL USD match")):
        draw.text((index*(thumb+12)+6, 5), title, fill="black")
    for row, (query, acdc, pcl) in enumerate(comparisons):
        y = 25 + row*(thumb+37)
        for col, (label, crop) in enumerate((query, acdc, pcl)):
            x = col*(thumb+12)+6
            if crop is not None:
                image.paste(crop.resize((thumb, thumb)), (x, y))
            draw.text((x, y+thumb+3), label[:30], fill="black")
    image.save(path)


def match(job, archive_path, candidate_report, model_source, weights, behavior_archive=None):
    from PIL import Image
    import numpy as np

    started = perf_counter()
    raw = json.loads(candidate_report.read_text())
    masks = json.loads((job / "acdc_output/pcl_masks.json").read_text())
    if not masks["objects"]:
        raise ValueError("No detected objects to compare")
    behavior_version, behavior = behavior_models(behavior_archive)
    behavior_indexed = perf_counter()
    photo = Image.open(raw["image"])
    cache = {}
    comparisons, results, unreadable = [], [], {}
    with ZipFile(archive_path) as archive:
        by_category = snapshots(archive)
        indexed = perf_counter()
        model = load_encoder(model_source, weights)
        model_loaded = perf_counter()
        for obj in masks["objects"]:
            mask = np.asarray(Image.open(job / "acdc_output" / obj["mask"])) > 0
            query = subject(photo, mask)
            rotations = [query.rotate(angle) for angle in (0, 90, 180, 270)]
            query_features = encode(model, rotations)
            color, aspect, fill = appearance(query)
            categories = select_categories(obj["label"], by_category)
            rows = raw["catalog"][obj["label"]]
            approved = {row["asset_id"]: row for row in rows}
            acdc = []
            for category in categories:
                for name, member in by_category[category].items():
                    candidate_id = category + "/" + name
                    mapped = raw["asset_map"].get(candidate_id)
                    behavior_asset = {"dataset_name": "behavior-1k-assets", "category": category, "model": name}
                    acdc.append(({"library": "acdc", "candidate_id": candidate_id, "label": category,
                                  "asset_id": mapped if mapped in approved else None,
                                  "behavior_asset": behavior_asset if candidate_id in behavior else None}, member))

            def archive_preview(name):
                return subject(Image.open(io.BytesIO(archive.read(name))))

            def file_preview(path):
                return subject(Image.open(path))

            def compare(records, read):
                pending = {}
                for item, path in records:
                    if path in cache or path in unreadable or path in pending:
                        continue
                    try:
                        pending[path] = read(path)
                    except (ValueError, OSError) as error:
                        unreadable[path] = {"id": item["candidate_id"], "preview_reference": path,
                                            "error": type(error).__name__}
                if pending:
                    for (path, crop), feature in zip(pending.items(), encode(model, list(pending.values())), strict=True):
                        cache[path] = (crop, feature, appearance(crop))
                scored = {}
                for item, path in records:
                    if path not in cache:
                        continue
                    crop, feature, (ref_color, ref_aspect, ref_fill) = cache[path]
                    similarity = float(np.max(query_features @ feature))
                    color_gap = float(np.linalg.norm(color-ref_color) / np.sqrt(3))
                    penalty = .25*color_gap + .12*abs(aspect-ref_aspect) + .09*abs(fill-ref_fill)
                    score = float(similarity - penalty)
                    key = item["candidate_id"]
                    if key not in scored or score > scored[key][0]["match_score"]:
                        scored[key] = ({**item, "visual_similarity": similarity, "match_score": score,
                                        "preview_reference": path}, crop)
                return sorted(scored.values(), key=lambda row: (-row[0]["match_score"], row[0]["candidate_id"]))

            best_acdc = compare(acdc, archive_preview)
            refinements = []
            for item, _ in best_acdc[:3]:
                category, name = item["candidate_id"].split("/")
                for view in (0, 17, 34, 51, 68, 85):
                    member = f"assets/objects/{category}/model/{name}/{name}_{view}.png"
                    if member in archive.NameToInfo:
                        refinements.append((item, member))
            if refinements:
                best_acdc = compare(acdc + refinements, archive_preview)
            best_pcl = compare(preview_cards(rows, raw["previews"]), file_preview)
            joint = sorted((entry[0] for entry in best_acdc + best_pcl),
                           key=lambda entry: (-entry["match_score"], entry["candidate_id"]))
            usable = [candidate for candidate in joint if candidate["asset_id"]]
            behavior_best = next((entry[0] for entry in best_acdc if entry[0]["behavior_asset"]), None)
            results.append({**obj, "acdc_categories": categories,
                            "snapshot_candidates": len(acdc), "pcl_visual_candidates": len(best_pcl),
                            "acdc_additional_views": len(refinements),
                            "appearance_best": joint[0] if joint else None,
                            "scene_eligible_best": usable[0] if usable else None,
                            "behavior_best": behavior_best,
                            "top_acdc": [entry[0] for entry in best_acdc[:3]],
                            "top_pcl": [entry[0] for entry in best_pcl[:3]],
                            "text_candidates": [{key: row[key] for key in ("asset_id", "label", "support_mode", "metadata")}
                                                for row in rows[:5]]})
            comparisons.append(((obj["label"], query),
                                (best_acdc[0][0]["candidate_id"], best_acdc[0][1]) if best_acdc else ("No candidate", None),
                                (best_pcl[0][0]["candidate_id"], best_pcl[0][1]) if best_pcl else ("No usable preview", None)))
    matched = perf_counter()
    sheet(job / "match-preview.png", comparisons)
    return {"method": "groundingdino_sam2_then_tags_dinov2_and_appearance", "objects": results,
            "missing_labels": masks["missing_labels"], "acdc_models": sum(map(len, by_category.values())),
            "acdc_categories": len(by_category), "unreadable_views": list(unreadable.values()),
            "behavior_version": behavior_version, "behavior_models": len(behavior),
            "paired_models": sum(f"{category}/{name}" in behavior
                                 for category, names in by_category.items() for name in names),
            "timing_s": {"behavior_index": behavior_indexed-started, "zip_index": indexed-behavior_indexed,
                         "encoder_load": model_loaded-indexed,
                         "image_matching": matched-model_loaded, "preview_write": perf_counter()-matched}}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("job", type=Path)
    parser.add_argument("archive", type=Path)
    parser.add_argument("candidates", type=Path)
    parser.add_argument("model_source", type=Path)
    parser.add_argument("weights", type=Path)
    parser.add_argument("--behavior-archive", type=Path)
    args = parser.parse_args()
    report = match(args.job, args.archive, args.candidates, args.model_source, args.weights, args.behavior_archive)
    (args.job / "photo-matches.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
