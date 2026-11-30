"""Bake approved wall and floor finishes into a composed USD revision."""

from pathlib import Path

from demo_presets import ROOM_FLOORS, ROOM_WALLS
from room_plan import ARCHITECTURE, room_plan

# Color fallbacks, material roughness and texture repeat length in metres.
LOOKS = {
    "factory_steel": ((.21, .24, .27), .44, 1.),
    "factory_concrete": ((.47, .48, .49), .81, 2.7),
    "factory_painted": ((.52, .60, .56), .62, 2.4),
    "factory_blue": ((.25, .37, .48), .52, 2.1),
    "factory_gray": ((.39, .41, .42), .67, 2.1),
    "factory_sand": ((.56, .47, .35), .66, 2.1),
    "home_plaster": ((.83, .79, .71), .92, .72),
    "home_brick": ((.53, .30, .24), .84, 2.),
    "home_oak": ((.48, .33, .21), .78, 1.6),
    "home_light": ((.63, .54, .43), .74, 1.9),
    "home_dark": ((.27, .18, .12), .77, 1.8),
}
TEXTURE_WEIGHT = {"home_plaster": .17, "home_oak": .43, "home_light": .58,
                  "home_dark": .48, "factory_blue": .35, "factory_gray": .67, "factory_concrete": .64,
                  "factory_painted": .25, "factory_sand": .34}
CORNERS = [(x, y, z) for z in (-.5, .5)
           for x, y in ((-.5, -.5), (.5, -.5), (.5, .5), (-.5, .5))]
FACES = [(3, 2, 1, 0), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)]


def apply_surfaces(path, layout, resources, *, replace=False, floor_only=False):
    rectangles, _ = room_plan(layout)
    style = layout.get("style", {})
    wall_preset, floor_preset = style.get("wall_preset"), style.get("floor_preset")
    if floor_only:
        wall_preset = None
    floors_by_room = {row["id"]: row.get("floor_preset", floor_preset) for row in layout.get("rooms", [])}
    if not wall_preset and not floor_preset and not any(floors_by_room.values()):
        return

    from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade

    stage = Usd.Stage.Open(str(path))
    if not stage:
        raise RuntimeError("Cannot open the composed room scene")
    if replace:
        for preset in ROOM_FLOORS:
            stage.RemovePrim(f"/World/Looks/A42_{preset}")
        if not floor_only:
            stage.RemovePrim(f"{ARCHITECTURE}/Finishes")
            for preset in ROOM_WALLS:
                stage.RemovePrim(f"/World/Looks/A42_{preset}")
    cache = UsdGeom.XformCache()
    materials = {}

    def material(preset):
        if preset in materials:
            return materials[preset]
        color, roughness, _ = LOOKS[preset]
        is_floor = preset in ROOM_FLOORS
        color = style.get("floor_rgb" if is_floor else "wall_rgb", color)
        root = f"/World/Looks/A42_{preset}"
        look = UsdShade.Material.Define(stage, root)
        shader = UsdShade.Shader.Define(stage, root + "/Surface")
        shader.CreateIdAttr("UsdPreviewSurface")
        diffuse = shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f)
        diffuse.Set(Gf.Vec3f(*color))
        shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(roughness)
        if preset == "factory_steel":
            shader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(.30)
        source = (ROOM_FLOORS if is_floor else ROOM_WALLS)[preset][0]
        texture_path = resources.get(source)
        if preset != "factory_steel" and texture_path and Path(texture_path).is_file():
            reader = UsdShade.Shader.Define(stage, root + "/UV")
            reader.CreateIdAttr("UsdPrimvarReader_float2")
            reader.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("st")
            reader.CreateOutput("result", Sdf.ValueTypeNames.Float2)
            texture = UsdShade.Shader.Define(stage, root + "/Texture")
            texture.CreateIdAttr("UsdUVTexture")
            texture.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath(str(Path(texture_path).absolute())))
            texture.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set("sRGB")
            weight = TEXTURE_WEIGHT.get(preset, .85)
            texture.CreateInput("scale", Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(weight, weight, weight, 1.))
            texture.CreateInput("bias", Sdf.ValueTypeNames.Float4).Set(
                Gf.Vec4f(*(value * (1. - weight) for value in color), 0.)
            )
            for axis in ("wrapS", "wrapT"):
                texture.CreateInput(axis, Sdf.ValueTypeNames.Token).Set("repeat")
            texture.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(reader.ConnectableAPI(), "result")
            texture.CreateOutput("rgb", Sdf.ValueTypeNames.Float3)
            diffuse.ConnectToSource(texture.ConnectableAPI(), "rgb")
        shader.CreateOutput("surface", Sdf.ValueTypeNames.Token)
        look.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
        materials[preset] = look
        return look

    def mesh(prim, points, faces, uv):
        # Retain the authored transform, display color and collision API.
        # Convex hull uses the same box envelope, including on the split slab.
        geometry = UsdGeom.Mesh.Define(stage, prim.GetPath())
        geometry.CreatePointsAttr([Gf.Vec3f(*p) for p in points])
        geometry.CreateExtentAttr([Gf.Vec3f(-.5), Gf.Vec3f(.5)])
        geometry.CreateFaceVertexIndicesAttr([p for face in faces for p in face])
        geometry.CreateFaceVertexCountsAttr([4] * len(faces))
        geometry.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
        UsdGeom.PrimvarsAPI(geometry).CreatePrimvar(
            "st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.faceVarying
        ).Set([Gf.Vec2f(*point) for point in uv])
        UsdPhysics.MeshCollisionAPI.Apply(geometry.GetPrim()).CreateApproximationAttr("convexHull")
        return geometry

    def box_uv(world, faces, tile):
        uv = []
        for a, b, _, d in faces:
            u = (world[b] - world[a]).GetLength() / tile
            v = (world[d] - world[a]).GetLength() / tile
            uv.extend([(0., 0.), (u, 0.), (u, v), (0., v)])
        return uv

    def finish_floor(prim):
        transform = cache.GetLocalToWorldTransform(prim)
        world = [transform.Transform(Gf.Vec3d(*p)) for p in CORNERS]
        if replace:
            for child in prim.GetChildren():
                if child.IsA(UsdGeom.Subset) and child.GetName() in rectangles:
                    stage.RemovePrim(child.GetPath())
        if not any(floors_by_room.values()):
            geometry = mesh(prim, CORNERS, FACES, box_uv(world, FACES, LOOKS[floor_preset][2]))
            UsdShade.MaterialBindingAPI.Apply(geometry.GetPrim()).Bind(material(floor_preset))
            return
        points, faces = list(CORNERS), [face for i, face in enumerate(FACES) if i != 1]
        base = floor_preset or next(p for p in floors_by_room.values() if p)
        uv = box_uv(world, faces, LOOKS[base][2])
        width, depth = layout["floor_size_m"]
        for name, (x0, y0, x1, y1) in rectangles.items():
            coords = [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
            faces.append(tuple(range(len(points), len(points) + 4)))
            points.extend((x / width, y / depth, .5) for x, y in coords)
            tile = LOOKS[floors_by_room[name] or base][2]
            uv.extend((x / tile, y / tile) for x, y in coords)
        geometry = mesh(prim, points, faces, uv)
        binding = UsdShade.MaterialBindingAPI.Apply(geometry.GetPrim())
        for i, (name, preset) in enumerate(floors_by_room.items(), start=5):
            if preset:
                subset = binding.CreateMaterialBindSubset(name, [i])
                UsdShade.MaterialBindingAPI.Apply(subset.GetPrim()).Bind(material(preset))
        if floor_preset:
            binding.Bind(material(floor_preset))

    def trim(path, name, center, size, color):
        # Separate the finish from the wall collider's transform and material.
        piece = UsdGeom.Cube.Define(stage, f"{ARCHITECTURE}/Finishes/{path.name}/{name}")
        piece.CreateSizeAttr(1.)
        piece.AddTranslateOp().Set(Gf.Vec3d(*center))
        piece.AddScaleOp().Set(Gf.Vec3d(*size))
        piece.CreateDisplayColorAttr([Gf.Vec3f(*color)])

    def wall_trim(prim, world):
        low = [min(p[i] for p in world) for i in range(3)]
        high = [max(p[i] for p in world) for i in range(3)]
        size = [b - a for a, b in zip(low, high)]
        center = [(b + a) / 2 for a, b in zip(low, high)]
        tangent = 0 if size[0] > size[1] else 1
        normal = 1 - tangent
        if wall_preset == "factory_steel":
            rail_size, rail_center = size.copy(), center.copy()
            rail_size[normal] += .038
            for side in (0, 1):
                rail_size[2] = min(.115, size[2] / 3)
                rail_center[2] = low[2] + rail_size[2] / 2 if side == 0 else high[2] - rail_size[2] / 2 + .006
                trim(prim.GetPath(), f"Rail{side}", rail_center, rail_size, (.79, .49, .10))
            if size[2] > 1:
                count = max(1, round(size[tangent] / .19))
                rib_size, rib_center = size.copy(), center.copy()
                rib_size[tangent] = .038
                rib_size[normal] += .025
                rib_size[2] -= .23
                for i in range(count):
                    rib_center[tangent] = low[tangent] + size[tangent] * ((i + .5) / count)
                    trim(prim.GetPath(), f"Rib{i:02d}", rib_center, rib_size, (.255, .285, .32))
        elif wall_preset in {"home_plaster", "home_brick"} and low[2] < .01 and size[2] > 1.:
            size[2], center[2] = .095, .0475
            size[normal] += .022
            trim(prim.GetPath(), "Baseboard", center, size, (.61, .51, .40))

    architecture = stage.GetPrimAtPath(ARCHITECTURE)
    for prim in list(architecture.GetChildren()):
        name = prim.GetName()
        if not (prim.IsA(UsdGeom.Cube) or replace and prim.IsA(UsdGeom.Mesh)):
            continue
        if name == "Floor" and (floor_preset or any(floors_by_room.values())):
            finish_floor(prim)
        elif name.endswith("Wall") and wall_preset:
            transform = cache.GetLocalToWorldTransform(prim)
            world = [transform.Transform(Gf.Vec3d(*p)) for p in CORNERS]
            geometry = mesh(prim, CORNERS, FACES, box_uv(world, FACES, LOOKS[wall_preset][2]))
            UsdShade.MaterialBindingAPI.Apply(geometry.GetPrim()).Bind(material(wall_preset))
            wall_trim(geometry.GetPrim(), world)
    stage.GetRootLayer().Save()
