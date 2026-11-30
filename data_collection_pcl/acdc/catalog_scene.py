"""Match photo observations to approved PCL USDs through the existing Forge catalog."""

import math
import re

from PhyAgentOS.forge.tool_client import ForgeToolClient

CATEGORIES = (
    ("desk", "table", "workbench", "bench"),
    ("sofa", "couch", "loveseat"),
    ("chair", "armchair", "stool"),
    ("cube", "block"),
    ("cabinet", "cupboard", "drawer"),
    ("shelf", "shelving", "rack", "bookcase"),
    ("television", "monitor", "screen", "computer"),
    ("conveyor", "belt"),
)


def tokens(value):
    return set(re.findall(r"[a-z0-9]+", value.casefold()))


def search_terms(label):
    words = tokens(label)
    if "armchair" in words:
        return tuple(sorted(words | {"chair", "lounge", "single", "sofa"}))
    for group in CATEGORIES:
        if words.intersection(group):
            return tuple(sorted(words.union(group)))
    return tuple(sorted(words))


def measure(objects):
    for obj in objects:
        low, high = obj["low_m"], obj["high_m"]
        if not all(math.isfinite(value) and high[i] > low[i]
                   for i in range(3) for value in (low[i], high[i])):
            raise ValueError(f"Invalid photo bounds for {obj['name']}")
        obj["center"] = [(a+b)/2 for a, b in zip(low, high, strict=True)]
        obj["size"] = [b-a for a, b in zip(low, high, strict=True)]
    return sorted(objects, key=lambda obj: (obj["low_m"][2], obj["name"]))


def rank(rows, terms, size, support):
    scored = []
    for row in rows:
        if not row["placement_supported"] or row["support_mode"] != support:
            continue
        text = " ".join([row["asset_id"], row["label"], row["canonical_class"], *row["tags"]])
        candidate_words = tokens(text)
        overlap = len(set(terms) & candidate_words)
        if not overlap:
            continue
        dims = row["metadata"].get("size_m")
        if not dims or any(dim <= 0 for dim in dims):
            continue
        measured = sorted(size[:2]) + size[2:]
        expected = sorted(dims[:2]) + dims[2:]
        # The far side is often occluded. Use the longest horizontal edge
        # and the height to rule out gross scale mismatches before ranking.
        if not (.57 <= expected[1]/measured[1] <= 1.75 and .45 <= expected[2]/measured[2] <= 2.2):
            continue
        error = sum(abs(math.log(a/b)) for a, b in zip(measured, expected, strict=True))
        # Some asset catalogs label a lounge armchair as a single sofa.
        seat_match = "armchair" in candidate_words or {"single", "sofa"} <= candidate_words or (
            {"lounge", "chair"} <= candidate_words
        )
        if "armchair" in terms and seat_match:
            error -= .75
        scored.append((error - .15*overlap, row["asset_id"], row))
    return [row for _, _, row in sorted(scored, key=lambda item: item[:2])]


def parent_for(obj, placed):
    bottom = obj["low_m"][2]
    if bottom < .25:
        return None
    candidates = []
    for other, _ in placed:
        gap = abs(other["high_m"][2]-bottom)
        if gap <= .26 and other["size"][2] > .12 and all(
            other["low_m"][axis]-.08 <= obj["center"][axis] <= other["high_m"][axis]+.08
            for axis in (0, 1)
        ):
            candidates.append((gap, other["name"], other))
    if not candidates:
        raise ValueError(f"Photo observation has no supported parent: {obj['name']}")
    return min(candidates, key=lambda item: item[:2])[2]


async def build_layout(gateway, observations, floor_size, candidate):
    objects = measure([dict(obj) for obj in observations["objects"]])
    if not 1 <= len(objects) <= 32 or len({obj["name"] for obj in objects}) != len(objects):
        raise ValueError("Expected 1–32 uniquely named photo observations")
    center = [(min(obj["low_m"][axis] for obj in objects) + max(obj["high_m"][axis] for obj in objects))/2
              for axis in (0, 1)]
    placed, report, queries = [], [], {}
    selected_alternative = False
    async with ForgeToolClient(gateway) as client:
        for obj in objects:
            if obj["wall_mounted"]:
                raise ValueError(f"Wall-mounted objects need an approved placement rule: {obj['label']}")
            parent = parent_for(obj, placed)
            support = "surface" if parent else "floor"
            terms = search_terms(obj["label"])
            query = " ".join(terms)[:120]
            if not query:
                raise ValueError(f"No catalog search terms for {obj['label']}")
            if query not in queries:
                result = (await client.invoke_query_tool("isaac.asset.search",
                          {"query": query, "limit": 20}))["data"]["response"]["result"]
                if result["status"] != "succeeded":
                    raise RuntimeError(f"Asset search failed for {obj['label']}")
                queries[query] = result["outputs"]["assets"]
            matches = rank(queries[query], terms, obj["size"], support)
            if not matches:
                raise ValueError(f"No approved {support} asset matches {obj['label']}")
            chosen_index = min(candidate, len(matches)-1)
            chosen = matches[chosen_index]
            selected_alternative |= chosen_index > 0
            xy = [obj["center"][i] - center[i] for i in (0, 1)]
            if any(abs(xy[i]) >= floor_size[i]/2 for i in (0, 1)):
                raise ValueError(f"{obj['label']} lies outside the chosen scene floor")
            entity = {"id": f"photo_{len(placed)+1}", "asset_id": chosen["asset_id"],
                      "position_m": [*xy, obj["low_m"][2]], "yaw_deg": 0.,
                      "support_id": next(e["id"] for o, e in placed if o is parent) if parent else "floor"}
            placed.append((obj, entity))
            report.append({"observation": obj["name"], "label": obj["label"], **entity,
                           "observed_size_m": obj["size"], "asset_size_m": chosen["metadata"]["size_m"],
                           "candidates": [item["asset_id"] for item in matches],
                           "provenance": chosen["provenance"]})
    if candidate and not selected_alternative:
        raise ValueError("No similarly sized alternative in the approved catalog for this photo")
    return {"layout": {"entities": [entity for _, entity in placed], "floor_size_m": floor_size,
                       "camera": {"position_m": [.35*floor_size[0], -.6*floor_size[1], 4.5],
                                  "look_at_m": [0., 0., .65], "focal_length_mm": 27.}}}, report
