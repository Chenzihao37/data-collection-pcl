"""Live link-mounted RGB, lane localization and independent visual judgement."""
import asyncio
import base64
from contextlib import contextmanager, ExitStack
from hashlib import sha256
import io
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory
import time
import math

import numpy as np
from scipy.spatial.transform import Rotation

if __package__:
    from .agent_schedule import complete, provider_parameters, strict_json
    from .composable_scheduler import DISPLAY_RATIO, neutral_text
    from .rsi_memory import atomic_write
    from .rsi_scheduler import ModelPolicy
else:
    from agent_schedule import complete, provider_parameters, strict_json
    from composable_scheduler import DISPLAY_RATIO, neutral_text
    from rsi_memory import atomic_write
    from rsi_scheduler import ModelPolicy


def sight_blocker(eye, target, boxes, object_at, *, ignore=()):
    """Trace a segment with a 0.1 mm radius against the actual FCL shapes.

    The broad phase only discards disjoint bounds. A cabinet opening, for
    example, must be tested against its triangles even if the bounds overlap.
    """
    import fcl
    eye, target = np.asarray(eye, float), np.asarray(target, float)
    delta = target - eye
    distance = np.linalg.norm(delta)
    if not np.isfinite(distance) or distance <= .0002:
        raise ValueError("Invalid sight line")
    z = delta / distance
    x = np.cross(z, [0., 0., 1.] if abs(z[2]) < .9 else [0., 1., 0.])
    x /= np.linalg.norm(x)
    rotation = np.column_stack((x, np.cross(z, x), z))
    ray = fcl.CollisionObject(fcl.Cylinder(.0001, distance), fcl.Transform(rotation, (target + eye)/2))
    low, high = np.minimum(eye, target) - .0001, np.maximum(eye, target) + .0001
    possible = np.all((boxes[:, 0] <= high) & (boxes[:, 1] >= low), axis=1)
    for i in np.flatnonzero(possible):
        if i not in ignore and fcl.collide(ray, object_at(i), fcl.CollisionRequest(), fcl.CollisionResult()):
            return int(i)
    return None


def camera_calibration(stage, certificate):
    from pxr import UsdGeom
    camera = UsdGeom.Camera.Get(stage, certificate["prim"])
    if not camera or camera.GetProjectionAttr().Get() != "perspective":
        raise RuntimeError("Missing Aliengo perspective camera")
    intrinsics = camera.GetCamera(0)
    clip = camera.GetClippingRangeAttr().Get()
    mount = np.asarray(camera.GetLocalTransformation()).T
    fov = [intrinsics.horizontalFieldOfView, intrinsics.verticalFieldOfView]
    if (clip[0] != 1. or clip[1] != certificate["far_clip_m"]
            or not np.allclose(fov, certificate["fov_deg"]) or not np.allclose(mount, certificate["camera_to_trunk"])):
        raise RuntimeError("Aliengo camera differs from the geometry certificate")
    window = intrinsics.frustum.window
    return dict(prim=certificate["prim"], camera_to_trunk=mount.tolist(), near_clip_m=clip[0],
                far_clip_m=clip[1], fov_deg=fov, window=[list(window.min), list(window.max)],
                detection_window_y_m=certificate["detection_window_y_m"])


def transform(pose):
    result = np.eye(4)
    result[:3, :3] = Rotation.from_quat(pose[3:]).as_matrix()
    result[:3, 3] = pose[:3]
    return result


def project_beam(camera, trunk, vertices, occluded):
    """Test all mesh vertices against six planes, then sight actual in-frame vertices."""
    if "detection_window_y_m" in camera:  # Historical 1 m near-plane calibration.
        lo, hi = camera["detection_window_y_m"]
        if not (lo <= trunk[1, 3] <= hi and abs(trunk[0, 3]-1.48) <= .16
                and trunk[1, 0] >= math.cos(math.radians(10))):
            return None
    world = trunk @ camera["camera_to_link" if "camera_to_link" in camera else "camera_to_trunk"]
    eye = world[:3, 3]
    p = (vertices - eye) @ world[:3, :3]
    depth = -p[:, 2]
    lower, upper = camera["window"]
    inside = ((depth >= camera["near_clip_m"]) & (depth <= camera["far_clip_m"])
              & np.all(p[:, :2] >= depth[:, None]*lower, axis=1)
              & np.all(p[:, :2] <= depth[:, None]*upper, axis=1))
    ids = np.flatnonzero(inside)
    if not len(ids):
        return None
    uv = p[ids, :2] / depth[ids, None]
    center = np.argmin(np.sum((uv - uv.mean(0))**2, axis=1))
    samples = [center, *uv.argmin(0), *uv.argmax(0), np.argmin(depth[ids])]
    for i in ids[samples]:
        if not occluded(eye, vertices[i]):
            return dict(vertices_inside=len(ids), vertex_count=len(vertices), visible_vertex=int(i),
                        vertex_world_m=vertices[i].tolist(), eye_world_m=eye.tolist(), depth_m=float(depth[i]),
                        depth_range_m=[float(depth.min()), float(depth.max())],
                        trunk_world=trunk.tolist(), occlusion_checked=True)
    return None


def intersects_corridor(vertices):
    low, high = vertices[:, :2].min(0), vertices[:, :2].max(0)
    return bool(np.all(high >= [.88, -.4]) and np.all(low <= [2.08, 4.]))


WIDTH, HEIGHT = 640, 480
# Link name, optical center in link coordinates (metres), depression and vertical FOV.
# ZED uses optical axes (+Z forward, +Y down) with 20 degrees of native tilt.
MOUNTS = {
    "aliengo": ("trunk", (.35, 0., 0.), 17., 88.),
    "r1pro": ("zed_link", (0., 0., .025), 46., 58.),
    "t1_quanta_assembly": ("camera_head_front_color_frame", (.134, 0., 0.), 26., 86.),
    "zm_cart": ("base_link", (.41, 0., .075), 13., 68.),
    "pipergo2": ("Head_upper", (.082, 0., 0.), 18., 88.),
}


def onboard_camera(actor):
    link, offset, pitch, vfov = MOUNTS[actor]
    mount = np.eye(4)
    mount[:3, 3] = offset
    # USD perspective cameras look along local -Z, with local +Y up.
    if actor == "r1pro":
        mount[:3, :3] = Rotation.from_euler("x", 20.-pitch, degrees=True).as_matrix() @ np.diag([1., -1., -1.])
    else:
        mount[:3, :3] = Rotation.from_euler("y", pitch, degrees=True).as_matrix() @ np.array(
            [[0., 0., -1.], [-1., 0., 0.], [0., 1., 0.]])
    h = math.tan(math.radians(vfov / 2))
    w = h * WIDTH / HEIGHT
    return dict(link=link, camera_to_link=mount.tolist(), pitch_down_deg=pitch,
                near_clip_m=.025, far_clip_m=30., window=[[-w, -h], [w, h]],
                focal_length_mm=12., aperture_mm=[24*w, 24*h])


def live_view(executor, actor):
    if actor == "r1pro":
        return executor.view
    if actor == "pipergo2":
        return executor.host.pipergo2_view
    if actor == "t1_quanta_assembly":
        return executor.flow.fleet.robots["assembly"].robot
    role = {"aliengo": "aliengo", "zm_cart": "zm_robot"}[actor]
    return executor.clock.robots[role].native._articulation_view


def link_pose(view, link):
    index = list(view.body_names).index(link)
    pose = np.asarray(view._physics_view.get_link_transforms())[0, index]
    if not np.isfinite(pose).all():
        raise RuntimeError("Invalid onboard link pose")
    return pose


def link_transform(view, link):
    return transform(link_pose(view, link))


class DiscoverySensor:
    """Localize only visible lane objects using the RGB camera's exact frustum."""
    sustained_ticks = 6

    def __init__(self, executor, evidence, actor):
        from pipergo2_central_geometry import DEBRIS_ROOT
        self.audit = executor.pipergo2_audit
        self.view = live_view(executor, actor)
        self.camera = onboard_camera(actor)
        self.ctrl = executor.host.pipergo2_ctrl
        self.vertices = [np.asarray(executor.host.stage.GetPrimAtPath(f"{DEBRIS_ROOT}/{part['name']}/mesh")
                                    .GetAttribute("points").Get(), dtype=float) for part in self.ctrl.beams]
        self.counts = [0] * len(self.vertices)
        self.evidence = evidence
        evidence.update(self.camera, sustained_ticks=self.sustained_ticks, window_samples=0, confirmations=[])
        self.tracks = {}
        self.last_tick = None

    def sample(self, tick):
        if self.last_tick != tick - 1:
            self.counts = [0] * len(self.vertices)
        self.last_tick = tick
        link = link_transform(self.view, self.camera["link"])
        self.camera_pose_world = link @ self.camera["camera_to_link"]
        self.evidence["window_samples"] += 1
        audit = self.audit
        boxes, objects = audit.sight_geometry()
        for i, local in enumerate(self.vertices):
            pose, velocity = self.ctrl.part_state(i)
            world = transform(pose)
            vertices = local @ world[:3, :3].T + world[:3, 3]

            def occluded(eye, target):
                return sight_blocker(eye, target, boxes, objects.__getitem__,
                                     ignore=(audit.part_start + i,)) is not None

            sample = project_beam(self.camera, link, vertices, occluded) if intersects_corridor(vertices) else None
            self.counts[i] = self.counts[i] + 1 if sample else 0
            if self.counts[i] < self.sustained_ticks:
                continue
            name = self.ctrl.beams[i]["name"]
            if name not in self.tracks:
                self.evidence["confirmations"].append(dict(sample, name=name, physics_step=tick,
                    first_visible_step=tick+1-self.sustained_ticks))
            self.tracks[name] = dict(name=name, position_xyz=pose[:3].tolist(), quat_xyzw=pose[3:].tolist(),
                                     speed_m_s=float(np.linalg.norm(velocity[:3])), last_seen_step=tick)

    def observations(self):
        if self.evidence["window_samples"] < self.sustained_ticks:
            raise RuntimeError("No sustained onboard camera coverage")
        return [self.tracks[k] for k in sorted(self.tracks)]


def _rgb(frame):
    pixels = np.asarray(frame)
    if pixels.dtype != np.uint8 or pixels.shape not in ((HEIGHT, WIDTH, 4), (HEIGHT, WIDTH, 3)):
        raise ValueError("Waiting for full resolution RGB")
    rgb = pixels[:, :, :3].copy()
    gray = rgb.mean(axis=2)
    if gray.std() < 3 or gray.mean() < 8 or gray.mean() > 247 or np.ptp(gray) < 32:
        raise ValueError("Unusable image exposure or contrast")
    return rgb


def _viewport_frame(viewport, render, temp_png):
    from omni.kit.viewport.utility import capture_viewport_to_file
    from PIL import Image

    # Let the camera switch and RTX history settle, including on warmup retries.
    for _ in range(12):
        render()
    capture = capture_viewport_to_file(viewport, str(temp_png), is_hdr=False)
    task = asyncio.ensure_future(capture.wait_for_result(completion_frames=2))
    deadline = time.monotonic() + 120.
    try:
        while not task.done():
            if time.monotonic() >= deadline:
                raise TimeoutError("Native viewport capture did not complete within 120 s")
            render()
        if not task.result():
            raise RuntimeError("Native viewport returned an empty capture result")
    finally:
        if not task.done():
            task.cancel()

    # Kit can signal completion before the PNG writer has closed the file.
    while True:
        try:
            with Image.open(temp_png) as image:
                image.load()
                if image.size != (WIDTH, HEIGHT):
                    raise RuntimeError(f"Wrong viewport capture size: {image.size}")
                return np.asarray(image.convert("RGB"))
        except OSError as exc:
            if time.monotonic() >= deadline:
                raise TimeoutError(f"Native viewport PNG unreadable after 120 s: {exc}") from exc
            render()


def _viewport_rgb(viewport, render, directory):
    with TemporaryDirectory(dir=directory, prefix=".patrol-") as tmp:
        for attempt in range(4):  # First capture plus up to three warmup retries.
            pixels = _viewport_frame(viewport, render, Path(tmp) / f"{attempt}.png")
            try:
                return _rgb(pixels)
            except ValueError as exc:
                if attempt == 3:
                    gray = pixels.mean(axis=2)
                    raise RuntimeError(
                        f"RTX did not produce usable onboard frames: shape={pixels.shape}, "
                        f"mean={gray.mean():.3f}, std={gray.std():.3f}, ptp={np.ptp(gray):.3f}, "
                        f"last_error={exc}") from exc


class _CaptureEdits:
    """Record only the session opinions that the camera and optics can overwrite."""

    def __init__(self, session):
        from pxr import Sdf
        self.session = session
        self.temporary_prims = []
        self.specifiers = {}
        self.properties = set()
        self.saved_properties = Sdf.Layer.CreateAnonymous()
        self.api_schemas = {}

    def _remember_prims(self, path):
        for prefix in path.GetPrefixes():
            if prefix not in self.specifiers:
                spec = self.session.GetPrimAtPath(prefix)
                self.specifiers[prefix] = spec.specifier if spec else None

    def temporary(self, path):
        from pxr import Sdf
        path = Sdf.Path(path)
        if self.session.GetPrimAtPath(path):
            raise RuntimeError(f"Occupied session prim: {path}")
        self._remember_prims(path.GetParentPath())
        self.temporary_prims.append(path)

    def property(self, prim, name):
        from pxr import Sdf
        path = prim.GetPath()
        prop = path.AppendProperty(name)
        if prop in self.properties:
            return
        self._remember_prims(path)
        if self.session.GetPropertyAtPath(prop):
            # Keep the authored default (including its absence), target list
            # operation and bindMaterialAs metadata at the original path.
            Sdf.CreatePrimInLayer(self.saved_properties, path)
            if not Sdf.CopySpec(self.session, prop, self.saved_properties, prop):
                raise RuntimeError(f"Could not save session property {prop}")
        if name == "material:binding":
            spec = self.session.GetPrimAtPath(path)
            self.api_schemas[path] = spec.GetInfo("apiSchemas") if spec and spec.HasInfo("apiSchemas") else None
        self.properties.add(prop)

    def restore(self):
        from pxr import Sdf
        with Sdf.ChangeBlock():
            for path in self.temporary_prims:
                spec = self.session.GetPrimAtPath(path)
                if spec:
                    del spec.realNameParent.nameChildren[spec.name]
            for path in self.properties:
                if self.saved_properties.GetPropertyAtPath(path):
                    if not Sdf.CopySpec(self.saved_properties, path, self.session, path):
                        raise RuntimeError(f"Could not restore session property {path}")
                elif prop := self.session.GetPropertyAtPath(path):
                    prop.owner.RemoveProperty(prop)
            for path, schemas in self.api_schemas.items():
                spec = self.session.GetPrimAtPath(path)
                if schemas is not None:
                    spec.SetInfo("apiSchemas", schemas)
                elif spec:
                    spec.ClearInfo("apiSchemas")
            for path in sorted(self.specifiers, key=lambda p: p.pathElementCount, reverse=True):
                spec = self.session.GetPrimAtPath(path)
                if not spec:
                    continue
                previous = self.specifiers[path]
                if previous is not None:
                    # Define can promote an existing over on an otherwise empty stage.
                    if spec.specifier != previous:
                        spec.specifier = previous
                elif not spec.nameChildren and not spec.properties and spec.ListInfoKeys() == ["specifier"]:
                    del spec.realNameParent.nameChildren[spec.name]


@contextmanager
def _capture_session(stage):
    """Undo capture edits without resyncing the stage and invalidating live tensors."""
    from pxr import Usd
    session = stage.GetSessionLayer()
    edits = _CaptureEdits(session)
    with Usd.EditContext(stage, session):
        try:
            yield edits
        finally:
            edits.restore()


def _capture_optics(stage, edits):
    """Adjust the lighting and floor in the current capture session."""
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdShade

    domes = (UsdLux.DomeLight(p) for p in stage.Traverse() if p.IsA(UsdLux.DomeLight))
    effective = sum(float(light.GetIntensityAttr().Get() or 0.) * 2.0 ** float(light.GetExposureAttr().Get() or 0.)
                    for light in domes if light.ComputeVisibility() != UsdGeom.Tokens.invisible)
    if effective < 250.:
        light_path = "/World/A42PatrolCaptureLight"
        if stage.GetPrimAtPath(light_path):
            raise RuntimeError("Patrol capture light path is occupied")
        edits.temporary(light_path)
        fill = UsdLux.DomeLight.Define(stage, light_path)
        fill.CreateIntensityAttr(700.)
        fill.CreateSpecularAttr(.25)

    lights = stage.GetPrimAtPath("/World/Environment/Factory/Lights")
    if lights:
        for prim in Usd.PrimRange(lights):
            if prim.IsA(UsdLux.SphereLight):
                light = UsdLux.SphereLight(prim)
                edits.property(prim, "inputs:exposure")
                light.CreateExposureAttr(float(light.GetExposureAttr().Get() or 0.) - 1.5)

    floor = "/World/Environment/Factory/Stage/Floor/"
    duplicate = stage.GetPrimAtPath(floor + "FloorB_02")
    if duplicate and stage.GetPrimAtPath(floor + "FloorB_01"):
        edits.property(duplicate, "visibility")
        UsdGeom.Imageable(duplicate).CreateVisibilityAttr(UsdGeom.Tokens.invisible)

    paths = ("FloorB_01/FloorB_01", "FloorEndA_01/FloorEndA_01", "FloorEndA_02/FloorEndA_01")
    floors = [prim for path in paths if (prim := stage.GetPrimAtPath(floor + path))
              and UsdGeom.Imageable(prim).ComputeVisibility() != UsdGeom.Tokens.invisible]
    if not floors:
        return
    material_path = "/World/A42PatrolFloorMaterial"
    if stage.GetPrimAtPath(material_path):
        raise RuntimeError("Patrol floor material path is occupied")
    edits.temporary(material_path)
    material = UsdShade.Material.Define(stage, material_path)
    shader = UsdShade.Shader.Define(stage, material_path + "/PreviewSurface")
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(.38, .41, .45))
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(.92)
    shader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(0.)
    material.CreateSurfaceOutput().ConnectToSource(shader.CreateOutput("surface", Sdf.ValueTypeNames.Token))
    for prim in floors:
        edits.property(prim, "material:binding")
        UsdShade.MaterialBindingAPI.Apply(prim).Bind(material, UsdShade.Tokens.strongerThanDescendants)


def _check_usd_translation(stage, path, pose):
    from pxr import UsdGeom
    body = UsdGeom.Xformable(stage.GetPrimAtPath(path))
    if body and math.dist(body.ComputeLocalToWorldTransform(0).ExtractTranslation(), pose[:3]) <= .002:
        return
    raise RuntimeError(f"USD transform stale after PhysX sync: {path}")


def _sync_physx_to_usd(stage, world, *, runtime_audit=None, verify_bodies=()):
    """Publish the current PhysX frame once, before any session-layer capture edits."""
    try:
        from carb.settings import get_settings
        from omni.physx import get_physx_interface
    except ModuleNotFoundError as exc:
        if exc.name in ("carb", "carb.settings", "omni", "omni.physx"):
            return  # Standalone USD and viewport tests run outside Kit.
        raise

    initial = int(world.current_time_step_index)
    before_poses = [(path, getter, np.asarray(getter(), float).copy()) for path, getter in verify_bodies]
    settings = get_settings()
    previous = settings.get("/physics/updateToUsd")
    try:
        settings.set_bool("/physics/updateToUsd", True)
        physx = get_physx_interface()
        # Only PhysX's own USD notices may bypass the authored-transform audit.
        if runtime_audit is not None:
            prior_flag = runtime_audit.in_physics_step
            runtime_audit.in_physics_step = True
        try:
            physx.update_transformations(False, True, False, False)
        finally:
            if runtime_audit is not None:
                runtime_audit.in_physics_step = prior_flag
    finally:
        if previous is not None:
            settings.set_bool("/physics/updateToUsd", bool(previous))
        clock_changed = int(world.current_time_step_index) != initial
        if runtime_audit is not None:
            runtime_audit.check()
        if clock_changed:
            raise RuntimeError("PhysX sync advanced the shared physics clock")

    for path, getter, before_pose in before_poses:
        after_pose = np.asarray(getter(), float)
        if not np.array_equal(after_pose, before_pose):
            raise RuntimeError("PhysX state changed during USD capture sync")
        _check_usd_translation(stage, path, after_pose)


def capture_png(stage, world, camera, pose, out, idx, actor, phase, step, *, runtime_audit=None, verify_bodies=()):
    """Capture a calibrated view at one fixed physics step using Kit's active viewport."""
    from omni.kit.viewport.utility import get_active_viewport
    from PIL import Image
    from pxr import Gf, UsdGeom

    viewport = get_active_viewport()
    if viewport is None:
        raise RuntimeError("Onboard capture requires an active viewport")
    path = Path(out) / "vlm_captures" / f"patrol_{idx}_{actor}_{phase}_step_{step}.png"
    path.parent.mkdir(exist_ok=True, parents=True)
    prim = f"/World/A42PatrolCamera_{actor}_{step}"
    if path.exists() or stage.GetPrimAtPath(prim):
        raise RuntimeError("Duplicate patrol capture")
    initial = int(world.current_time_step_index)

    def check_clock():
        if int(world.current_time_step_index) != initial:
            raise RuntimeError("Rendering advanced the shared physics clock")

    def render():
        world.render()
        check_clock()

    try:
        _sync_physx_to_usd(stage, world, runtime_audit=runtime_audit, verify_bodies=verify_bodies)
        # Restore all three settings before removing the temporary camera, even
        # if one of the viewport setters fails during setup or teardown.
        with _capture_session(stage) as edits, ExitStack() as restore:
            restore.callback(setattr, viewport, "updates_enabled", viewport.updates_enabled)
            restore.callback(viewport.set_texture_resolution, viewport.get_texture_resolution())
            restore.callback(setattr, viewport, "camera_path", viewport.camera_path)
            edits.temporary(prim)
            lens = UsdGeom.Camera.Define(stage, prim)
            lens.CreateProjectionAttr("perspective")
            lens.CreateClippingRangeAttr(Gf.Vec2f(camera["near_clip_m"], camera["far_clip_m"]))
            lens.CreateFocalLengthAttr(camera["focal_length_mm"])
            lens.CreateHorizontalApertureAttr(camera["aperture_mm"][0])
            lens.CreateVerticalApertureAttr(camera["aperture_mm"][1])
            lens.AddTransformOp().Set(Gf.Matrix4d(*np.asarray(pose).T.ravel().tolist()))
            _capture_optics(stage, edits)

            viewport.set_texture_resolution((WIDTH, HEIGHT))
            viewport.camera_path = prim
            viewport.updates_enabled = True
            pixels = _viewport_rgb(viewport, render, path.parent)
    finally:
        check_clock()
    buffer = io.BytesIO()
    Image.fromarray(pixels).save(buffer, format="PNG")
    data = buffer.getvalue()
    atomic_write(path, data)
    return dict(path=str(path), sha256=sha256(data).hexdigest(), width=WIDTH, height=HEIGHT,
                camera_pose_world=np.asarray(pose).tolist(), physics_step=step, link=camera["link"],
                robot=actor, phase=phase)


SYSTEM = (
    "你是工业产线视觉巡检员。只依据当前图片中两侧工作台之间中央通道路面的实拍画面作客观判断，"
    "不臆测画面外情况。"
)
QUESTION = (
    "请仅判断两侧工作台之间的中央通行路面本身是否畅通，以及路面上是否存在掉落或散落的异物阻碍通行。"
    "注意：紧邻工作台侧边放置的固定托盒与工位设备、地面平整的文字标识带、"
    "以及通道尽头远处背景区或通道边界线外侧的货架/纸箱/木托盘均属产线固定设施，不属于中央通道路面障碍物；"
    "仅当两侧工作台之间的中央通行路面上确实存在散落异物时，判定 corridor_clear 为 false、hazard_detected 为 true。"
    "只返回 JSON 对象，包含布尔值 corridor_clear、布尔值 hazard_detected 和不超过36个汉字的客观路面描述 observed_summary"
    "（仅描述中央通道路面是否畅通或是否存在散落异物，不要提及侧边工位或固定设施）。无法看清时两个布尔值均填 false。"
)


def parse_vlm_reply(raw):
    if not isinstance(raw, str):
        raise ValueError("Vision response is not JSON text")
    try:
        result = strict_json(raw)
    except ValueError:
        raise ValueError("Malformed vision response") from None
    if not isinstance(result, dict) or set(result) != {"corridor_clear", "hazard_detected", "observed_summary"}:
        raise ValueError("Invalid vision response fields")
    clear, hazard, summary = (result[k] for k in ("corridor_clear", "hazard_detected", "observed_summary"))
    if (type(clear) is not bool or type(hazard) is not bool or clear == hazard
            or not isinstance(summary, str) or not 1 <= len(summary) <= 36
            or not re.search(r"[一-鿿]", summary) or re.search(r"[筐篮\r\n]|容器|basket", summary, re.I)
            or neutral_text(summary) != summary or DISPLAY_RATIO.search(summary)):
        raise ValueError("Ambiguous or invalid corridor observation")
    return result


def online_inspection(capture, env, *, paos=None):
    """Only image bytes and neutral text cross the vision boundary."""
    from PIL import Image
    data = Path(capture["path"]).read_bytes()
    if sha256(data).hexdigest() != capture["sha256"]:
        raise ValueError("Changed onboard image")
    with Image.open(io.BytesIO(data)) as image:
        if image.format != "PNG" or image.mode != "RGB" or image.size != (WIDTH, HEIGHT):
            raise ValueError("Expected a 640 by 480 RGB PNG")
        _rgb(image)
    if paos is not None:
        start = time.monotonic()
        proposed = paos.inspect(SYSTEM + "\n" + QUESTION, data, capture["sha256"])
        raw = json.dumps(proposed, ensure_ascii=False, allow_nan=False)
        return dict(provider="online_vlm", model=paos.model, image_path=capture["path"],
                    image_sha256=capture["sha256"], latency_s=time.monotonic()-start,
                    raw_reply=raw, **parse_vlm_reply(raw))
    client = ModelPolicy(Path(env), contract=SYSTEM)
    url = "data:image/png;base64," + base64.b64encode(data).decode("ascii")
    messages = [dict(role="system", content=SYSTEM),
                dict(role="user", content=[dict(type="text", text=QUESTION),
                                           dict(type="image_url", image_url=dict(url=url))])]
    start = time.monotonic()
    try:
        raw = client._complete_with_retry(messages, complete)
    except (ValueError, KeyError, IndexError, TypeError):
        raise ValueError("Invalid vision completion envelope") from None
    latency = time.monotonic()-start
    if isinstance(raw, str) and provider_parameters(client.settings)[0] in raw:
        raise ValueError("Unsafe model response")
    result = parse_vlm_reply(raw)
    return dict(provider="online_vlm", model=client.model, image_path=capture["path"],
                image_sha256=capture["sha256"], latency_s=latency, raw_reply=raw, **result)


def offline_inspection(visible):
    """Explicit offline runs only. No image or remote inference is claimed."""
    result = dict(corridor_clear=not visible, hazard_detected=bool(visible),
                  observed_summary="离线模拟，路面存在障碍" if visible else "离线模拟，路面畅通")
    return dict(provider="offline_mock", model=None, image_path=None, image_sha256=None,
                latency_s=0., raw_reply=json.dumps(result, ensure_ascii=False), **result)


def validate_inspections(record, *, offline):
    """Bind each judgement to its own stopped frame, including on re-check before release."""
    captures = record["captures"]
    replies = record["vlm_inspections"]
    stops = record["scan_stops"]
    if not replies or len(replies) != len(stops) or len(captures) != (0 if offline else len(stops)):
        raise RuntimeError("Incomplete onboard inspection record")
    previous = record["physics_step_start"]
    for i, (stop, reply) in enumerate(zip(stops, replies)):
        if (stop["start"] <= previous or reply.get("physics_step") != stop["end"]
                or stop["end"]-stop["start"] != 360
                or ("physics_step_end" in record and stop["end"] >= record["physics_step_end"])
                or reply.get("provider") != ("offline_mock" if offline else "online_vlm")):
            raise RuntimeError("Wrong inspection source or timestamp")
        previous = stop["end"]
        parsed = parse_vlm_reply(reply.get("raw_reply"))
        if any(reply[k] != value or type(reply[k]) is not type(value) for k, value in parsed.items()):
            raise RuntimeError("Inspection result differs from the model reply")
        if not offline:
            frame = captures[i]
            if (frame["physics_step"] != stop["end"] or frame["robot"] != record["agent_id"]
                    or frame["phase"] != record["phase"] or not reply.get("model")
                    or frame["path"] != reply["image_path"] or frame["sha256"] != reply["image_sha256"]
                    or sha256(Path(frame["path"]).read_bytes()).hexdigest() != frame["sha256"]):
                raise RuntimeError("Inspection image provenance mismatch")


def inspect_stop(executor, record, sensor, phase):
    opts = executor.host.report["r1pro_rsi"]
    if executor.step != sensor.last_tick:
        raise RuntimeError("Stale inspection pose")
    if opts["offline"]:
        if opts.get("env"):
            raise RuntimeError("Ambiguous online/offline vision configuration")
        result = offline_inspection(any(t["last_seen_step"] == executor.step for t in sensor.tracks.values()))
    else:
        ctrl = sensor.ctrl
        verify_bodies = [(path, lambda i=i: ctrl.part_state(i)[0]) for i, path in enumerate(ctrl.part_paths)]
        verify_bodies.append((ctrl.native.prim_path, lambda: link_pose(ctrl.view, "base")))
        capture = capture_png(executor.host.stage, executor.clock.world, sensor.camera, sensor.camera_pose_world,
                              executor.flow.out, record["patrol_index"], record["agent_id"], phase, executor.step,
                              runtime_audit=getattr(executor.host, "pipergo2_runtime_audit", None),
                              verify_bodies=verify_bodies)
        record["captures"].append(capture)
        if opts.get("paos_config"):
            if __package__:
                from .paos_policy import PhyAgentOSClient
            else:
                from paos_policy import PhyAgentOSClient
            provider = PhyAgentOSClient(opts["paos_config"], opts["episode_id"])
            result = online_inspection(capture, opts["env"], paos=provider)
        else:
            result = online_inspection(capture, opts["env"])
    result["physics_step"] = executor.step
    record["vlm_inspections"].append(result)
    return result
