"""Fit selected NVIDIA factory shell components to the generated room envelope."""

from __future__ import annotations

from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade

GEOMETRY = "/World/Factory_Shell_Export/DemoWarehouse/Geometry"
COMPONENTS = {
    "Panel": "Curtain_Panels/corrugrationPanel/corrugrationPanel/Curtain_Panels_1593191",
    "Column": "Structural_Columns/W_Shapes_Column/W18X234/Structural_Columns_1612855",
    "Girt": "Curtain_Wall_Mullions/Rectangular_Mullion/_65_x_125mm_rectangular/Curtain_Wall_Mullions_1593389",
    "Door": "Doors/Door_Garage_Embossed_Panel/_192___x_84__/Doors_1736836",
}
ROOT = "/A42Video/IndustrialWalls"


def surface(stage, name, color, roughness, metallic):
    material = UsdShade.Material.Define(stage, f"{ROOT}/Materials/{name}")
    shader = UsdShade.Shader.Define(stage, f"{material.GetPath()}/Surface")
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*color))
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(roughness)
    shader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(metallic)
    shader.CreateOutput("surface", Sdf.ValueTypeNames.Token)
    material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    return material


def build_industrial_walls(stage, asset):
    source = Usd.Stage.Open(str(asset))
    if source is None:
        raise RuntimeError(f"Cannot open the factory shell asset {asset}")
    source_cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "render"], False, True)
    target_cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "render"], False, True)
    source_transforms = UsdGeom.XformCache()
    sources = {}
    for role, relative in COMPONENTS.items():
        prim = source.GetPrimAtPath(f"{GEOMETRY}/{relative}")
        if not prim:
            raise ValueError(f"Factory shell is missing its {role} component")
        sources[role] = prim
    panel = (
        surface(stage, "PanelSlate", (0.18, 0.21, 0.24), 0.49, 0.36),
        surface(stage, "PanelGraphite", (0.145, 0.173, 0.20), 0.53, 0.36),
    )
    yellow = surface(stage, "SafetyYellowSteel", (0.63, 0.29, 0.022), 0.44, 0.15)
    door_panel = surface(stage, "DoorGalvanized", (0.44, 0.48, 0.51), 0.52, 0.46)
    door_frame = surface(stage, "DoorFrame", (0.18, 0.21, 0.25), 0.57, 0.40)

    def fit(role, name, center, size, angle, material=None):
        original = sources[role]
        box = source_cache.ComputeWorldBound(original)
        rotation = Gf.Matrix4d().SetRotate(Gf.Rotation(Gf.Vec3d(0, 0, 1), angle))
        box.Transform(rotation)
        aligned = box.ComputeAlignedRange()
        extents = aligned.GetSize()
        if aligned.IsEmpty() or min(extents) <= 1e-6:
            raise ValueError(f"Invalid dimensions for factory shell component {role}")
        mapping = (rotation * Gf.Matrix4d().SetTranslate(-aligned.GetMidpoint())
                   * Gf.Matrix4d().SetScale(Gf.Vec3d(*(wanted / existing for wanted, existing in zip(size, extents))))
                   * Gf.Matrix4d().SetTranslate(Gf.Vec3d(*center)))
        target = stage.DefinePrim(f"{ROOT}/{name}")
        target.GetReferences().AddReference(str(asset), original.GetPath())
        xform = UsdGeom.Xformable(target)
        op = xform.AddTransformOp(opSuffix="a42FactoryFit")
        op.Set(source_transforms.GetLocalToWorldTransform(original) * mapping)
        xform.SetXformOpOrder([op], resetXformStack=True)
        if material is not None:
            UsdShade.MaterialBindingAPI.Apply(target).Bind(material, UsdShade.Tokens.strongerThanDescendants)
        return target

    for side, run, span_axis, depth_axis, angle in (
        ("Back", "BackWall", 0, 1, -90), ("Right", "RightWall", 1, 0, 180),
    ):
        original = stage.GetPrimAtPath(f"/World/Architecture/{run}")
        if not original or not original.IsA(UsdGeom.Cube):
            raise ValueError(f"Generated scene is missing {run}")
        bounds = target_cache.ComputeWorldBound(original).ComputeAlignedRange()
        lo, hi = bounds.GetMin(), bounds.GetMax()
        start, end, height = lo[span_axis], hi[span_axis], hi[2] - lo[2]
        inside = lo[depth_axis]

        def location(span, inset, z):
            return (span, inside - inset, z) if span_axis == 0 else (inside - inset, span, z)

        def dimensions(length, depth, height):
            return (length, depth, height) if span_axis == 0 else (depth, length, height)

        bays = 4
        bay = (end - start) / bays
        for i in range(bays):
            span = start + bay * (i + 0.5)
            for j, (low, high) in enumerate(((0.08, 1.65), (1.69, height - 0.08))):
                fit("Panel", f"{side}Panel{i}_{j}", location(span, -0.030, (low + high) / 2),
                    dimensions(bay + 0.01, 0.046, high - low), angle, panel[(i + j) % 2])
        for i in range(bays + 1):
            span = start + 0.08 + (end - start - 0.16) * i / bays
            fit("Column", f"{side}Column{i}", location(span, 0.070, height / 2),
                dimensions(0.14, 0.19, height), angle, yellow)
        for name, z, thickness in (("Base", 0.065, 0.085), ("Mid", 1.67, 0.09), ("Top", height - 0.065, 0.13)):
            spans = [(start, end)]
            if side == "Back" and name == "Mid":
                door_span = start + 2.5 * bay
                spans = [(start, door_span - 0.84), (door_span + 0.84, end)]
            for i, (left, right) in enumerate(spans):
                fit("Girt", f"{side}{name}Rail{i}", location((left + right) / 2, 0.045, z),
                    dimensions(right - left, 0.10, thickness), angle, yellow)
        if side == "Back":
            door = fit("Door", "BackDoor", location(start + 2.5 * bay, 0.091, 0.99),
                       dimensions(1.68, 0.18, 1.98), angle)
            for child in door.GetChildren():
                paint = door_panel if "Metal_Panel" in child.GetName() else door_frame
                UsdShade.MaterialBindingAPI.Apply(child).Bind(paint, UsdShade.Tokens.strongerThanDescendants)
        UsdGeom.Imageable(original).MakeInvisible()
