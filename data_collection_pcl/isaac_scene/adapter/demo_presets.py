"""Named appearances and a repeatable generated Quanta workcell layout."""

from pathlib import Path

WALLS = {
    "factory_steel": ("factory_shell", "深灰波纹钢板、黄钢柱横梁和卷帘门", "industrial"),
    "factory_concrete": ("concrete_wall", "工厂灰色清水混凝土墙", "industrial"),
    "home_plaster": ("cream_stucco", "家居米白细纹抹灰墙", "home"),
    "home_brick": ("warm_brick", "家居暖红砌砖墙", "home"),
}
FLOORS = {
    "factory_blue": ("polished_concrete", "灰蓝细纹工厂地坪", "industrial"),
    "factory_gray": ("factory_concrete_floor", "深灰耐磨混凝土地坪", "industrial"),
    "home_oak": ("oak_flooring", "家居暖橡木地板", "home"),
    "home_light": ("light_laminate", "家居浅木纹复合地板", "home"),
}
# Room USD finishes. The native tray video retains its original preset list.
ROOM_WALLS = {
    **WALLS,
    "factory_painted": ("concrete_wall", "工厂浅灰绿涂装墙", "industrial"),
}
ROOM_FLOORS = {
    **FLOORS,
    "home_dark": ("dark_laminate", "家居深色木板地面", "home"),
    "factory_sand": ("factory_concrete_floor", "工厂暖灰耐磨地坪", "industrial"),
}
DEFAULT_WALL = "factory_steel"
DEFAULT_FLOOR = "factory_blue"
ASSET_SEARCHES = {
    "workbench": {"query": "workbench", "canonical_class": "furniture/surface/workbench",
                  "max_size_m": [1.8, 1.6, 1.2]},
    "shelf": {"query": "shelf", "subtype": "shelf", "max_size_m": [1.9, 1.2, 2.2]},
    "conveyor": {"query": "conveyor", "canonical_class": "industrial/conveyor",
                 "min_size_m": [1.8, 0.5, 0.38], "max_size_m": [2.6, 1.1, 0.9]},
}


def preset_catalog(configuration):
    resources = configuration.get("resources", {})
    return {
        category: [
            {"id": key, "description": description, "family": family,
             "available": bool(resources.get(resource) and Path(resources[resource]).is_file())}
            for key, (resource, description, family) in items.items()
        ]
        for category, items in (("walls", WALLS), ("floors", FLOORS))
    } | {"default_wall": DEFAULT_WALL, "default_floor": DEFAULT_FLOOR}


def resolve_appearance(configuration, arguments):
    wall = arguments.get("wall_preset", DEFAULT_WALL)
    floor = arguments.get("floor_preset", DEFAULT_FLOOR)
    resources = configuration["resources"]
    palette = {
        "factory_blue": ((0.30, 0.52, 0.73), 2.1),
        "factory_gray": ((0.86, 0.88, 0.90), 2.1),
        "home_oak": ((1.0, 0.91, 0.81), 2.6),
        "home_light": ((1.0, 0.97, 0.90), 2.6),
    }
    floor_tint, floor_tile_m = palette[floor]
    wall_tint = {"factory_concrete": [0.55, 0.59, 0.64], "home_plaster": [0.93, 0.83, 0.70],
                 "home_brick": [0.90, 0.73, 0.60]}
    result = {"floor_texture": resources[FLOORS[floor][0]],
              "floor_tint": floor_tint, "floor_tile_m": floor_tile_m}
    if wall == DEFAULT_WALL:
        result["factory_shell"] = resources[WALLS[wall][0]]
    else:
        result.update(wall_texture=resources[WALLS[wall][0]], wall_tint=wall_tint[wall],
                      wall_tile_m=2.7 if wall == "factory_concrete" else 2.0)
    for key in ("floor_texture", "wall_texture", "factory_shell"):
        if key in result:
            result[key] = str(Path(result[key]).resolve(strict=True))
            if not Path(result[key]).is_file():
                raise ValueError(f"Preset asset {key} is not a file")
    return result, wall, floor


def select_floor_asset(assets, role):
    for asset in assets:
        if asset["support_mode"] == "floor" and asset["placement_supported"]:
            return asset
    raise ValueError(f"No approved floor asset for {role}")


def factory_layout(catalog_assets=None, *, with_walls=False):
    def entity(entity_id, asset_id, xyz, support_id="floor"):
        return dict(id=entity_id, asset_id=asset_id, position_m=xyz, yaw_deg=0, support_id=support_id)

    if catalog_assets:
        fixtures = [
            entity("inspection", catalog_assets["workbench"]["asset_id"], [2.85, -0.40, 0.0]),
            entity("storage", catalog_assets["shelf"]["asset_id"], [4.04 if with_walls else 4.12, 0.84, 0.0]),
            entity("conveyor", catalog_assets["conveyor"]["asset_id"], [0.98, -0.34, 0.0]),
        ]
    else:
        fixtures = [
            entity("inspection", "factory_bench", [2.55, -0.65, 0.0]),
            entity("cabinet", "tool_cabinet", [3.8, -0.34, 0.0]),
            entity("staging", "factory_bench", [1.05, -0.37, 0.0]),
        ]
    layout = {
        "floor_size_m": [10, 8],
        "camera": {"position_m": [5.2, -5.0, 2.5], "look_at_m": [2.55, -1.9, 0.85], "focal_length_mm": 30},
        "entities": [
            entity("rack", "tray_rack", [3.4, -2.1, 0.0]),
            entity("tray", "quanta_tray", [3.4, -2.1, 0.75], "rack"),
            *fixtures,
        ],
    }
    if with_walls:
        layout["walls"] = {"height_m": 3.2, "sides": ["back", "right"]}
    return layout
