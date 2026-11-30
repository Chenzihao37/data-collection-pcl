"""USD fixtures for volumetric rope contact and a seated helical fastener."""
from collections import Counter

import numpy as np


ROPE = "/World/Rope"
BOLT = "/World/Fastener/Bolt"
PITCH = .002
SCREW_ADVANCE = .00062
HEAD_HALF_HEIGHT = .011


def static_box(stage, path, center, dimensions, rgb, collide=True):
    from pxr import Gf, UsdGeom

    cube = UsdGeom.Cube.Define(stage, path)
    cube.CreateSizeAttr(1.)
    cube.AddTranslateOp().Set(Gf.Vec3d(*center))
    cube.AddScaleOp().Set(Gf.Vec3d(*dimensions))
    cube.CreateDisplayColorAttr().Set([Gf.Vec3f(*rgb)])
    if collide:
        from pxr import PhysxSchema, UsdPhysics

        UsdPhysics.CollisionAPI.Apply(cube.GetPrim())
        collision = PhysxSchema.PhysxCollisionAPI.Apply(cube.GetPrim())
        collision.CreateContactOffsetAttr(.0015)
        collision.CreateRestOffsetAttr(0.)


def table(stage, center, top):
    static_box(stage, "/World/Bench", (*center, top-.025), (.39, .36, .05), (.32, .38, .43))


def tube(center_x, center_y, table_z, radius=.009, length=.148, rings=23, sectors=8):
    points, tets = [], []
    arc = np.linspace(-np.pi, np.pi, rings)
    for y, bend in zip(np.linspace(-length / 2, length / 2, rings), .006 * (1 - np.cos(arc))):
        points.append((center_x + bend, y+center_y, table_z + .013))
        for angle in np.linspace(0, 2 * np.pi, sectors, endpoint=False):
            points.append((center_x + bend + radius*np.cos(angle), y+center_y,
                           table_z + .013 + radius*np.sin(angle)))
    stride = sectors + 1
    for ring in range(rings - 1):
        start = ring * stride
        for sector in range(sectors):
            a, b, c = sorted([start, start + 1 + sector, start + 1 + ((sector + 1) % sectors)])
            d, e, f = (i + stride for i in (a, b, c))
            tets.extend(((a, b, c, f), (a, b, e, f), (a, d, e, f)))
    points = np.asarray(points)
    oriented = []
    for a, b, c, d in tets:
        determinant = np.linalg.det(points[[b, c, d]] - points[a])
        oriented.append((a, b, c, d) if determinant > 0 else (a, c, b, d))
    faces = {}
    occurrences = Counter()
    for a, b, c, d in oriented:
        for face in ((a, c, b), (a, b, d), (a, d, c), (b, c, d)):
            key = tuple(sorted(face))
            occurrences[key] += 1
            faces[key] = face
    return points, np.array(oriented), np.array([faces[k] for k in faces if occurrences[k] == 1]), stride


def rope_fixture(stage, center, table_z, *, friction, path=ROPE, visible_only=False):
    from pxr import Gf, UsdGeom

    points, tets, faces, stride = tube(*center, table_z)
    vertices = [Gf.Vec3f(*map(float, p)) for p in points]
    if visible_only:
        mesh = UsdGeom.Mesh.Define(stage, path)
        mesh.CreatePointsAttr(vertices)
        mesh.CreateFaceVertexCountsAttr([3] * len(faces))
        mesh.CreateFaceVertexIndicesAttr(faces.flatten().tolist())
        mesh.CreateSubdivisionSchemeAttr("none")
        mesh.CreateDisplayColorAttr([Gf.Vec3f(.98, .32, .065)])
        return points, tets, stride
    mesh = UsdGeom.TetMesh.Define(stage, path)
    mesh.CreatePointsAttr(vertices)
    mesh.CreateTetVertexIndicesAttr([Gf.Vec4i(*map(int, row)) for row in tets])
    mesh.CreateSurfaceFaceVertexIndicesAttr([Gf.Vec3i(*map(int, row)) for row in faces])
    mesh.CreateDisplayColorAttr([Gf.Vec3f(.98, .32, .065)])
    from omni.physx.scripts import deformableUtils
    from pxr import PhysxSchema, Sdf, UsdShade

    if not deformableUtils.set_physics_volume_deformable_body(stage, Sdf.Path(path)):
        raise RuntimeError("Could not author PhysX volume deformable")
    mesh.GetPrim().ApplyAPI("PhysxBaseDeformableBodyAPI")
    mesh.GetPrim().GetAttribute("physxDeformableBody:sleepThreshold").Set(0.)
    mesh.GetPrim().GetAttribute("physxDeformableBody:solverPositionIterationCount").Set(24)
    collision = PhysxSchema.PhysxCollisionAPI.Apply(mesh.GetPrim())
    collision.CreateContactOffsetAttr(.004)
    collision.CreateRestOffsetAttr(0.)
    # GPU FEM uses a material on the entire tube, not per-segment rigid dynamics.
    material = Sdf.Path(path + "Material") if path != ROPE else Sdf.Path("/World/RopeMaterial")
    deformableUtils.add_deformable_material(
        stage, material, density=1150., static_friction=friction[0], dynamic_friction=friction[1],
        youngs_modulus=135000., poissons_ratio=.34,
    )
    UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(
        UsdShade.Material.Get(stage, material), UsdShade.Tokens.strongerThanDescendants, "physics"
    )
    return points, tets, stride


def screw_fixture(stage, origin, *, head_yaw_deg=0., group="/World/Fastener", visible_only=False):
    from pxr import Gf, UsdGeom, UsdPhysics, UsdShade

    UsdGeom.Xform.Define(stage, group)
    bolt_path = f"{group}/Bolt"
    if not visible_only:
        from pxr import PhysxSchema

        material_path = "/World/TestSeatMaterial" if bolt_path == BOLT else f"{group}/SeatMaterial"
        contact_material = UsdShade.Material.Define(stage, material_path)
        friction = UsdPhysics.MaterialAPI.Apply(contact_material.GetPrim())
        friction.CreateStaticFrictionAttr(.90)
        friction.CreateDynamicFrictionAttr(.76)
        friction.CreateRestitutionAttr(0.)

    def body(name, mass, inertia):
        xform = UsdGeom.Xform.Define(stage, f"{group}/{name}")
        xform.AddTranslateOp().Set(Gf.Vec3d(*origin))
        prim = xform.GetPrim()
        UsdPhysics.RigidBodyAPI.Apply(prim)
        props = UsdPhysics.MassAPI.Apply(prim)
        props.CreateMassAttr(mass)
        props.CreateDiagonalInertiaAttr(Gf.Vec3f(*inertia))
        return prim

    def configure_shape(geom, color):
        geom.CreateDisplayColorAttr([Gf.Vec3f(*color)])
        if visible_only:
            return
        prim = geom.GetPrim()
        UsdPhysics.CollisionAPI.Apply(prim)
        PhysxSchema.PhysxCollisionAPI.Apply(prim).CreateContactOffsetAttr(.00035)
        UsdShade.MaterialBindingAPI.Apply(prim).Bind(
            contact_material, UsdShade.Tokens.strongerThanDescendants, "physics"
        )

    if visible_only:
        UsdGeom.Xform.Define(stage, bolt_path).AddTranslateOp().Set(Gf.Vec3d(*origin))
    else:
        base = body("Base", .75, (.006, .006, .006))
        UsdPhysics.ArticulationRootAPI.Apply(base)
        articulation = PhysxSchema.PhysxArticulationAPI.Apply(base)
        articulation.CreateSolverPositionIterationCountAttr(80)
        articulation.CreateSolverVelocityIterationCountAttr(4)
        fixed = UsdPhysics.FixedJoint.Define(stage, group + "/Mount")
        fixed.CreateBody1Rel().AddTarget(base.GetPath())
        fixed.CreateLocalPos0Attr(Gf.Vec3f(*origin))
        carriage = body("Carriage", .06, (2e-5, 2e-5, 2e-5))
        bolt = body("Bolt", .029, (9e-6, 9e-6, 4e-6))
        PhysxSchema.PhysxContactReportAPI.Apply(bolt).CreateThresholdAttr(0.)
        for moving in (carriage, bolt):
            PhysxSchema.PhysxRigidBodyAPI.Apply(moving).CreateDisableGravityAttr(True)
        PhysxSchema.PhysxRigidBodyAPI.Apply(bolt).CreateAngularDampingAttr(35.)
    shank = UsdGeom.Cylinder.Define(stage, f"{bolt_path}/Shank")
    shank.AddTranslateOp().Set(Gf.Vec3d(0., 0., -.025))
    shank.CreateAxisAttr("Z")
    shank.CreateHeightAttr(.029)
    shank.CreateRadiusAttr(.005)
    configure_shape(shank, (.51, .55, .62))
    # A convex hex head exposes real faces to the two fingertips.
    head = UsdGeom.Mesh.Define(stage, f"{bolt_path}/Head")
    radius = .020
    vertices = [(radius*np.cos(angle), radius*np.sin(angle), z)
                for z in (-HEAD_HALF_HEIGHT, HEAD_HALF_HEIGHT)
                for angle in np.arange(6)*np.pi/3 + np.deg2rad(head_yaw_deg)]
    head.CreatePointsAttr([Gf.Vec3f(*map(float, point)) for point in vertices])
    head.CreateFaceVertexCountsAttr([6, 6] + [4]*6)
    head.CreateFaceVertexIndicesAttr([5, 4, 3, 2, 1, 0, 6, 7, 8, 9, 10, 11] +
                                     [index for i in range(6)
                                      for index in (i, (i+1)%6, (i+1)%6+6, i+6)])
    head.CreateSubdivisionSchemeAttr("none")
    configure_shape(head, (.44, .49, .58))
    if not visible_only:
        UsdPhysics.MeshCollisionAPI.Apply(head.GetPrim()).CreateApproximationAttr("convexHull")

    tick = UsdGeom.Cube.Define(stage, f"{bolt_path}/PaintMark")
    tick.CreateSizeAttr(1.)
    marker_angle = np.deg2rad(head_yaw_deg)
    tick.AddTranslateOp().Set(Gf.Vec3d(.009*np.cos(marker_angle), .009*np.sin(marker_angle), HEAD_HALF_HEIGHT+.00012))
    tick.AddRotateZOp().Set(head_yaw_deg)
    tick.AddScaleOp().Set(Gf.Vec3f(.012, .0017, .00024))
    tick.CreateDisplayColorAttr([Gf.Vec3f(.23, .19, .13)])

    collar_path = "/World/Seat/Collar" if bolt_path == BOLT else f"{group}/Collar"
    collar = UsdGeom.Cylinder.Define(stage, collar_path)
    collar.CreateAxisAttr("Z")
    collar.CreateHeightAttr(.017)
    collar.CreateRadiusAttr(.024)
    collar.AddTranslateOp().Set(Gf.Vec3d(origin[0], origin[1], origin[2]-.0415))
    collar.CreateDisplayColorAttr([Gf.Vec3f(.60, .52, .36)])

    if visible_only:
        return

    slide = UsdPhysics.PrismaticJoint.Define(stage, group + "/AxialTravel")
    slide.CreateAxisAttr("Z")
    slide.CreateBody0Rel().AddTarget(base.GetPath())
    slide.CreateBody1Rel().AddTarget(carriage.GetPath())
    slide.CreateLowerLimitAttr(-.016)
    slide.CreateUpperLimitAttr(.00004)
    rotation = UsdPhysics.RevoluteJoint.Define(stage, group + "/SpindleAngle")
    rotation.CreateAxisAttr("Z")
    rotation.CreateBody0Rel().AddTarget(carriage.GetPath())
    rotation.CreateBody1Rel().AddTarget(bolt.GetPath())
    rotation.CreateLowerLimitAttr(-1800.)
    rotation.CreateUpperLimitAttr(1800.)

    # Signed coupling uses degrees in the USD schema:
    # translation + gearing * rotation_deg = 0.
    mimic = PhysxSchema.PhysxMimicJointAPI.Apply(slide.GetPrim(), UsdPhysics.Tokens.rotX)
    mimic.CreateReferenceJointRel().AddTarget(rotation.GetPath())
    mimic.CreateReferenceJointAxisAttr(UsdPhysics.Tokens.rotX)
    mimic.CreateGearingAttr(-PITCH / 360.)
    mimic.CreateOffsetAttr(0.)
    # A passive joint limit models final seating at the fixture's calibrated depth.
    slide.CreateLowerLimitAttr(-SCREW_ADVANCE)
    PhysxSchema.PhysxJointAPI.Apply(rotation.GetPrim()).CreateJointFrictionAttr(.033)
