"""Forge contracts and local artifact resolution for the Real2Sim profile."""

import hashlib
import json
from pathlib import Path


TOOLS = {
    "geometry_single_view": ("isaac.geometry.single_view",
        "Recover depth, normals, intrinsics and an OpenCV camera-frame point cloud with MoGe-2. "
        "Pass one uploaded photo basename. Metric scale is predicted. Allow up to 240 seconds."),
    "geometry_multi_view": ("isaac.geometry.multi_view",
        "Recover one point cloud and camera-to-world poses from 2–6 overlapping uploaded photos with MapAnything. "
        "Pass basenames in order. Metric scale is predicted. Allow up to 600 seconds."),
    "geometry_process": ("isaac.geometry.process",
        "Transform a PLY point cloud, estimate bounds, and fit requested floor, wall or tabletop planes inside "
        "caller-specified Z-up regions. Pass an earlier pointcloud artifact ID or an uploaded PLY basename."),
    "asset_image_to_3d": ("isaac.asset.image_to_3d",
        "Generate a mesh with Hunyuan3D 2.1 from an isolated object photo or an ACDC mask artifact ID returned "
        "by isaac.photo.match for this photo. Returns GLB and OBJ with model scale; use asset.convert for metres "
        "and physics. Allow up to 600 seconds."),
    "asset_procedural": ("isaac.asset.procedural",
        "Generate an exact-size box or vertical cylinder mesh in metres, Z-up. For a column set cylinder, diameter, "
        "height and rgb [1,1,1] for white. Convert to USD and register before placing it in a scene."),
    "asset_convert": ("isaac.asset.convert",
        "Clean a GLB or OBJ and convert it to metre-based, Z-up USD. Set source_up_axis and optionally target_height_m "
        "or metres_per_input_unit. Set collision to convex_hull and optionally mass_kg for dynamic physics. "
        "Returns the USD artifact ID for isaac.asset.register."),
    "asset_register": ("isaac.asset.register",
        "Register a converted USD asset by artifact ID, with a label and floor or surface support. "
        "Use the returned asset_id in isaac.asset.search, isaac.scene.build and isaac.scene.edit. "
        "Scene placements use metres and the asset bottom centre."),
}
TEXTURE = ("isaac.asset.texture",
    "Generate PBR textures with Hunyuan3D-Paint independently from shape generation. Pass the uploaded object "
    "photo and a prior shape OBJ artifact ID. The optional ACDC mask ID must be from the same photo.")
GPU_OPERATIONS = {"geometry_single_view", "geometry_multi_view", "asset_image_to_3d", "asset_texture"}
MODEL_JOBS = {
    "geometry_single_view": "moge",
    "geometry_multi_view": "mapanything",
    "asset_image_to_3d": "hunyuan_shape",
    "asset_texture": "hunyuan_paint",
}
ASSET_PREFIX = "real2sim_"


def action_schemas(obj, ref, text, rgb, image):
    measure = {"type": "number", "minimum": 0.005, "maximum": 20}
    finite_vector = {"type": "array", "items": {"type": "number", "minimum": -10000, "maximum": 10000},
                     "minItems": 3, "maxItems": 3}
    region = obj({"kind": {"enum": ["floor", "wall", "tabletop"]}, "min_m": finite_vector,
                  "max_m": finite_vector, "tolerance_m": {"type": "number", "minimum": .001, "maximum": .2}},
                 ["kind", "min_m", "max_m"])
    procedural = obj({"shape": {"enum": ["box", "cylinder"]}, "height_m": measure,
                      "width_m": measure, "depth_m": measure, "diameter_m": measure, "rgb": rgb},
                     ["shape", "height_m", "rgb"])
    procedural["oneOf"] = [
        {"properties": {"shape": {"const": "box"}}, "required": ["width_m", "depth_m"],
         "not": {"required": ["diameter_m"]}},
        {"properties": {"shape": {"const": "cylinder"}}, "required": ["diameter_m"],
         "not": {"anyOf": [{"required": ["width_m"]}, {"required": ["depth_m"]}]}},
    ]
    process = obj({"pointcloud_artifact_id": ref,
                   "pointcloud_file": {"type": "string", "pattern": r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,119}\.ply$"},
                   "camera_to_z_up": {"type": "array", "items": finite_vector["items"], "minItems": 16,
                                      "maxItems": 16, "description": "Row-major rigid SE(3) matrix."},
                   "input_z_up": {"type": "boolean", "description": "Confirm the uploaded points already use Z up."},
                   "length_scale": {"type": "number", "exclusiveMinimum": 0, "maximum": 10000},
                   "regions": {"type": "array", "items": region, "maxItems": 12}}, [])
    process["oneOf"] = [{"required": [key]} for key in ("pointcloud_artifact_id", "pointcloud_file")]
    source_fields = ("mesh_artifact_id", "mesh_file")
    convert = obj({"mesh_artifact_id": ref,
                   "mesh_file": {"type": "string", "pattern": r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,119}\.(glb|obj)$"},
                   "source_up_axis": {"enum": ["Y", "Z"]}, "target_height_m": measure,
                   "metres_per_input_unit": {"type": "number", "exclusiveMinimum": 0, "maximum": 10000},
                   "collision": {"enum": ["none", "convex_hull"]},
                   "mass_kg": {"type": "number", "minimum": .001, "maximum": 10000},
                   "friction": {"type": "number", "minimum": 0, "maximum": 2},
                   "restitution": {"type": "number", "minimum": 0, "maximum": 1}}, ["source_up_axis", "collision"])
    convert["oneOf"] = [{"required": [key]} for key in source_fields]
    convert["not"] = {"required": ["target_height_m", "metres_per_input_unit"]}
    convert["dependentSchemas"] = {"mass_kg": {"properties": {"collision": {"const": "convex_hull"}}}}
    return {
        "geometry_single_view": obj({"image": image}),
        "geometry_multi_view": obj({"images": {"type": "array", "items": image, "minItems": 2,
                                              "maxItems": 6, "uniqueItems": True}}),
        "geometry_process": process,
        "asset_image_to_3d": obj({"image": image, "mask_artifact_id": ref}, ["image"]),
        "asset_texture": obj({"image": image, "mesh_artifact_id": ref, "mask_artifact_id": ref},
                             ["image", "mesh_artifact_id"]),
        "asset_procedural": procedural,
        "asset_convert": convert,
        "asset_register": obj({"usd_artifact_id": ref, "label": {**text, "minLength": 1},
                               "support_mode": {"enum": ["floor", "surface"]},
                               "tags": {"type": "array", "items": {**text, "minLength": 1},
                                        "maxItems": 12, "uniqueItems": True}},
                              ["usd_artifact_id", "label", "support_mode"]),
    }


def action_output(op, obj, artifact, asset_id):
    properties = {"run_id": artifact["properties"]["artifact_id"], "backend": {"type": "string"},
                  "frame": {"enum": ["opencv_camera", "mapanything_world", "input_axes",
                                     "z_up_right_handed", "hunyuan_native"]},
                  "units": {"enum": ["predicted_metres", "metres", "model_units", "input_units"]},
                  "elapsed_s": {"type": "number", "minimum": 0},
                  "peak_vram_mib": {"type": ["number", "null"], "minimum": 0},
                  "artifacts": {"type": "array", "minItems": 1, "items": obj({
                      **artifact["properties"], "role": {"enum": [
                          "receipt", "pointcloud", "depth", "normals", "intrinsics", "camera_pose",
                          "geometry", "image", "mesh_glb", "mesh_obj", "usd", "texture", "model_report",
                      ]}, "path": {"type": "string"}, "name": {"type": "string"},
                  })}}
    if op in {"asset_register", "asset_convert"}:
        properties["size_m"] = {"type": "array", "minItems": 3, "maxItems": 3,
                                 "items": {"type": "number", "exclusiveMinimum": 0}}
    if op == "asset_register":
        properties.update(asset_id=asset_id, label={"type": "string"}, support_mode={"enum": ["floor", "surface"]})
    return obj(properties)


class InputError(ValueError):
    pass


def upload(runtime, basename, limit):
    root = Path(runtime["uploads"]).resolve(strict=True)
    try:
        path = (root / basename).resolve(strict=True)
    except FileNotFoundError as exc:
        raise InputError("REAL2SIM_UPLOAD_NOT_FOUND") from exc
    if path.parent != root or not path.is_file() or not 8 <= path.stat().st_size <= limit:
        raise InputError("REAL2SIM_INVALID_UPLOAD")
    return str(path)


def resolve_inputs(op, arguments, runtime, ledger, root):
    if op in MODEL_JOBS and MODEL_JOBS[op] not in runtime["models"]:
        raise InputError("REAL2SIM_BACKEND_UNAVAILABLE")
    images = arguments.get("images", [arguments["image"]] if "image" in arguments else [])
    files = {"images": [upload(runtime, name, 32 * 1024**2) for name in images]}
    for key, roles in {
        "mask": {"segment_mask"}, "pointcloud": {"pointcloud"},
        "mesh": {"mesh_glb", "mesh_obj"}, "usd": {"usd"},
    }.items():
        if basename := arguments.get(f"{key}_file"):
            files[key] = upload(runtime, basename, 256 * 1024**2)
        if ref := arguments.get(f"{key}_artifact_id"):
            row = ledger.execute(
                "SELECT artifacts.*, jobs.output AS job_output FROM artifacts JOIN jobs ON jobs.id=artifacts.job "
                "WHERE artifacts.id=? AND jobs.phase='completed'",
                (ref,),
            ).fetchone()
            if row is None or row["role"] not in roles:
                raise InputError("REAL2SIM_ARTIFACT_KIND_MISMATCH")
            directory = root / row["job"]
            path = (directory / row["name"]).resolve(strict=True)
            if not path.is_relative_to(directory) or not path.is_file():
                raise InputError("REAL2SIM_ARTIFACT_MISSING")
            if key == "mask":
                request = json.loads((directory / "request.json").read_text())
                if request["arguments"]["image"] != arguments["image"]:
                    raise InputError("REAL2SIM_MASK_IMAGE_MISMATCH")
                if request.get("photo_sha256"):
                    with Path(files["images"][0]).open("rb") as image:
                        if hashlib.file_digest(image, "sha256").hexdigest() != request["photo_sha256"]:
                            raise InputError("REAL2SIM_MASK_IMAGE_MISMATCH")
            if key == "mesh" and op == "asset_texture" and path.suffix != ".obj":
                raise InputError("REAL2SIM_TEXTURE_REQUIRES_OBJ")
            files[key] = str(path)
            if key == "pointcloud":
                files["pointcloud_units"] = json.loads(row["job_output"])["units"]
            if key == "usd":
                files["conversion_receipt"] = str(directory / "receipt.json")
    return files
