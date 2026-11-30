"""Report or check one proposed Quanta route using the scene's PXR environment."""

import json
import sys
from math import dist
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from a42_adapter.generated_scene import ValidatedScenes
from a42_adapter.quanta_drawer_route import plan_route
from a42_adapter.quanta_workcell import resolve_contact_scene


def query(config, arguments):
    scene_id = arguments["scene_id"]
    result = {"scene_id": scene_id}
    scenes = ValidatedScenes(config, approval_key="a42_quanta_assets")
    try:
        source, _, layout = scenes.read(scene_id, include_layout=True)
        ids = {key: arguments[key] for key in ("object_id", "target_id")}
        station = resolve_contact_scene(source, layout["entities"], scenes.assets, ids,
                                        drawer=True, layout=layout, route_review=True)
    except ValueError as error:
        return {**result, "status": "scene_not_ready", "reason": str(error)}

    geometry = station["route_geometry"]
    route = arguments.get("route_xy_m")
    if route is None:
        return {**result, "status": "ready", "geometry": geometry}
    try:
        legs = plan_route(geometry, route)
    except ValueError as error:
        return {**result, "status": "rejected", "reason": str(error)}
    return {**result, "status": "accepted", "route_xy_m": route,
            "length_m": sum(dist(leg["from_xy_m"], leg["to_xy_m"]) for leg in legs),
            "doorway_sequence": [[leg["portal"]["from_room"], leg["portal"]["to_room"]]
                                 for leg in legs if leg["portal"]]}


if __name__ == "__main__":
    print(json.dumps(query(sys.argv[1], json.load(sys.stdin)), allow_nan=False))
