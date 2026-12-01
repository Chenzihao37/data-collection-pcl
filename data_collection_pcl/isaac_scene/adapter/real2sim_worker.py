"""Real2Sim worker entry point. Neural runtimes each use their own interpreter."""

import argparse
import json
import os
import subprocess
import sys
import traceback
from pathlib import Path
from time import perf_counter

from real2sim import MODEL_JOBS


MODEL_FILES = {
    "geometry_single_view": {
        "*/depth_z.npy": "depth", "*/normals_camera.npy": "normals", "*/points_camera.npy": "geometry",
        "*/pointcloud_camera.ply": "pointcloud", "*/camera.json": "intrinsics",
        "*/depth_preview.png": "image", "*/normal_preview.png": "image", "*/mask.png": "image",
    },
    "geometry_multi_view": {
        "view_*/camera.json": "camera_pose", "view_*/depth_z.npy": "depth", "view_*/points_world.npy": "geometry",
        "view_*/depth_preview.png": "image", "cameras_world_xz.png": "image", "pointcloud_world.ply": "pointcloud",
    },
    "asset_image_to_3d": {"shape.glb": "mesh_glb", "shape.obj": "mesh_obj", "reference.png": "image"},
    "asset_texture": {"textured.glb": "mesh_glb", "reference.png": "image"},
}
MODEL_FRAME = {
    "geometry_single_view": ("opencv_camera", "predicted_metres"),
    "geometry_multi_view": ("mapanything_world", "predicted_metres"),
    "asset_image_to_3d": ("hunyuan_native", "model_units"),
    "asset_texture": ("hunyuan_native", "model_units"),
}


class WorkerFailure(ValueError):
    def __init__(self, code, message):
        super().__init__(message)
        self.code = code


def prepare_images(files, directory):
    from PIL import Image, ImageOps

    images = [Path(image) for image in files["images"]]
    for image in images:
        with Image.open(image) as check:
            if check.format not in {"JPEG", "PNG"} or check.width * check.height > 24_000_000:
                raise WorkerFailure("REAL2SIM_INVALID_IMAGE", "Expected JPEG or PNG of at most 24 megapixels")
            check.verify()
    if "mask" not in files:
        return images
    from PIL import ImageChops

    with Image.open(images[0]) as original, Image.open(files["mask"]) as source_mask:
        mask = source_mask.convert("L")
        if mask.size != original.size or mask.getbbox() is None:
            raise WorkerFailure("REAL2SIM_INVALID_MASK", "The mask must cover part of the source image")
        rgba = original.convert("RGBA")
        rgba.putalpha(ImageChops.multiply(rgba.getchannel("A"), mask))
        rgba = ImageOps.exif_transpose(rgba)
        if (box := rgba.getbbox()) is None:
            raise WorkerFailure("REAL2SIM_INVALID_MASK", "The source alpha and mask have no overlap")
        crop = directory / "conditioned_object.png"
        rgba.crop(box).save(crop)
    return [crop]


def model_job(runtime, op, files, directory):
    model = runtime["models"][MODEL_JOBS[op]]
    output = directory / "model"
    runner = Path(runtime["scripts_dir"]) / model["runner"]
    if not all(Path(path).exists() for path in (runner, model["python"], model["repo"], model["weights"])):
        raise WorkerFailure("REAL2SIM_BACKEND_UNAVAILABLE", "The operator model deployment is incomplete")
    argv = [model["python"], "-B", str(runner), "--repo", model["repo"], "--weights", model["weights"],
            "--output", str(output), "--device", "cuda:0", *model.get("options", [])]
    for image in prepare_images(files, directory):
        argv.extend(["--input", str(image)])
    if op == "asset_texture":
        argv.extend(["--mesh", files["mesh"]])
    env = {**os.environ, **runtime.get("model_environment", {}), **model.get("environment", {}),
           "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "HF_HUB_DISABLE_TELEMETRY": "1"}
    process = subprocess.run(argv, env=env, check=False)
    path = output / "receipt.json"
    receipt = json.loads(path.read_text()) if path.is_file() else {}
    if process.returncode or receipt.get("status") != "success":
        print(json.dumps(receipt.get("error", {}), ensure_ascii=False), file=sys.stderr)
        raise WorkerFailure("REAL2SIM_MODEL_FAILED", f"{MODEL_JOBS[op]} exited {process.returncode}")
    artifacts = {"model/receipt.json": "model_report"}
    for pattern, role in MODEL_FILES[op].items():
        matches = list(output.glob(pattern))
        if not matches or any(not file.is_file() or file.stat().st_size <= 0 for file in matches):
            raise WorkerFailure("REAL2SIM_INVALID_OUTPUT", f"Model did not export {pattern}")
        artifacts.update((file.relative_to(directory).as_posix(), role) for file in sorted(matches))
    frame, units = MODEL_FRAME[op]
    return receipt["backend"], frame, units, receipt["peak_vram_mib"], receipt["metrics"], artifacts


def mesh_resolver(source):
    from trimesh.resolvers import FilePathResolver

    class LocalResolver(FilePathResolver):
        def get(self, name):
            target = (Path(self.parent) / name.strip()).resolve()
            if (not target.is_relative_to(self.parent) or not target.is_file()
                    or target.suffix.lower() not in {".mtl", ".png", ".jpg", ".jpeg", ".webp", ".bin"}
                    or target.stat().st_size > 128 * 1024**2):
                raise FileNotFoundError("Mesh reference is outside its asset directory or unsupported")
            return target.read_bytes()

        def namespaced(self, namespace):
            directory = (Path(self.parent) / namespace).resolve()
            if not directory.is_relative_to(self.parent):
                raise ValueError("Mesh namespace escapes its asset directory")
            return LocalResolver(str(directory))

    return LocalResolver(str(source))


def cpu_job(runtime, op, arguments, files, directory):
    from mesh_to_usd import convert, mesh_metrics
    from real2sim_geometry import pointcloud, procedural

    frame, units = "z_up_right_handed", "metres"
    fields = {}
    if op == "geometry_process":
        output = directory / "pointcloud.ply"
        metrics = pointcloud(Path(files["pointcloud"]), output, arguments,
                             source_units=files.get("pointcloud_units", "input_units"))
        frame, units = metrics["frame"], metrics["units"]
        artifacts = {output.name: "pointcloud"}
    elif op == "asset_procedural":
        output = directory / "procedural.glb"
        metrics = procedural(output, arguments, mesh_metrics)
        artifacts = {output.name: "mesh_glb"}
    elif op == "asset_convert":
        mesh_path = Path(files["mesh"])
        output = directory / "asset"
        output.mkdir()
        metrics = convert(mesh_path, output, arguments["source_up_axis"], arguments.get("metres_per_input_unit", 1.),
                          arguments["collision"] == "convex_hull", target_height_m=arguments.get("target_height_m"),
                          normalize=True, clean=True, mass_kg=arguments.get("mass_kg"),
                          friction=arguments.get("friction", .6), restitution=arguments.get("restitution", .05),
                          resolver=mesh_resolver(mesh_path))
        if min(metrics["dimension_m"]) <= 0:
            raise ValueError("Registerable assets must have positive dimensions on all three axes")
        fields["size_m"] = metrics["dimension_m"]
        artifacts = {"asset/asset.usda": "usd",
                     **{f"asset/{name}": "texture" for name in metrics["textures"]}}
    else:
        receipt = json.loads(Path(files["conversion_receipt"]).read_text())
        if receipt.get("status") != "success" or receipt["backend"] != "asset_convert":
            raise ValueError("The asset has no successful conversion receipt")
        metrics = {"conversion_run_id": receipt["run_id"], "usd_path": files["usd"],
                   "size_m": receipt["size_m"], "tags": arguments.get("tags", [])}
        fields.update(size_m=receipt["size_m"], label=arguments["label"], support_mode=arguments["support_mode"])
        artifacts = {}
    return op, frame, units, None, metrics, artifacts, fields


def run(config, request):
    started = perf_counter()
    directory = Path(request["job_dir"])
    op = request["operation"]
    runtime = config["real2sim"]
    sys.path.append(runtime["scripts_dir"])
    files = request["real2sim_files"]
    receipt = {"status": "failed", "run_id": directory.name, "operation": op}
    try:
        if op in MODEL_JOBS:
            backend, frame, units, peak, metrics, artifacts = model_job(runtime, op, files, directory)
            fields = {}
        else:
            backend, frame, units, peak, metrics, artifacts, fields = cpu_job(
                runtime, op, request["arguments"], files, directory,
            )
        result = {"run_id": directory.name, "backend": backend, "frame": frame, "units": units,
                  "elapsed_s": round(perf_counter() - started, 4), "peak_vram_mib": peak, **fields}
        artifacts["receipt.json"] = "receipt"
        receipt.update(result, status="success", metrics=metrics, file_roles=artifacts,
                       arguments=request["arguments"])
        result["file_roles"] = artifacts
    except Exception as exc:
        traceback.print_exc()
        error = exc.code if isinstance(exc, WorkerFailure) else "REAL2SIM_PROCESSING_FAILED"
        receipt.update(elapsed_s=round(perf_counter() - started, 4), error=error, detail=str(exc))
        result = {"error": error}
    for name, data in (("receipt.json", receipt), ("result.json", result)):
        (directory / name).write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--request", type=Path, required=True)
    args = parser.parse_args()
    raise SystemExit(run(json.loads(args.config.read_text()), json.loads(args.request.read_text())))
