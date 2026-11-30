"""Use a local reference photo to ground a Data Collection-PCL Agent request."""

import argparse
import asyncio
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from time import perf_counter

from catalog_scene import build_layout
from import_scene import convert
from submit_scene import run as submit_scene
from visual_match import DINO_REVISION, related_words

CHECKPOINTS = {
    "groundingdino_swint_ogc.pth": 693_997_677,
    "sam2_hiera_large.pt": 897_952_466,
    "depth_anything_v2_metric_hypersim_vitl.pth": 1_341_401_882,
}
MODULES = ("digital_cousins.pipeline.extraction", "omnigibson", "groundingdino.models.GroundingDINO.ms_deform_attn",
           "sam2", "perspective2d", "metric_depth.depth_anything_v2.dpt", "faiss")


def settings():
    root = Path(os.environ["PCL_ACDC_ROOT"]).expanduser().resolve(strict=True)
    source = Path(os.environ.get("PCL_ACDC_SOURCE", root / "src/digital-cousins")).resolve()
    python = Path(os.environ.get("PCL_ACDC_PYTHON", root / "envs/acdc-isaac51/bin/python"))
    dataset = Path(os.environ.get("PCL_ACDC_OG_DATA", root / "datasets/omnigibson"))
    return root, source, python, dataset


def worker_environment(root, source, dataset):
    env = os.environ.copy()
    source_path = os.pathsep.join((str(Path(__file__).parent), str(source),
                                  env.get("PCL_ACDC_EXTRA_PYTHONPATH", "")))
    env.update(PYTHONPATH=source_path.rstrip(os.pathsep), TORCH_HOME=str(root / "cache/torch"),
               HF_HOME=str(root / "cache/huggingface"), XDG_CACHE_HOME=str(root / "cache"),
               TMPDIR=str(root / "tmp"), OMNIGIBSON_DATA_PATH=str(dataset),
               OMNIGIBSON_HEADLESS="1", OMNIGIBSON_GPU_ID="0", PYTHONDONTWRITEBYTECODE="1")
    env.setdefault("OMP_NUM_THREADS", "4")
    env.setdefault("OMNIGIBSON_APPDATA_PATH", str(root / "cache/omnigibson"))
    library = env.get("PCL_ACDC_LIBRARY_PATH")
    if library:
        env["LD_LIBRARY_PATH"] = os.pathsep.join(filter(None, (library, env.get("LD_LIBRARY_PATH"))))
    return env


def blockers(root, source, python, dataset, *, upstream=False, local=False,
             depth_backbone="large", intrinsics=True, mask_only=False):
    problems = []
    if not (source / "digital_cousins/pipeline/acdc.py").is_file():
        problems.append(f"ACDC source missing at {source}")
    if not python.is_file():
        problems.append(f"ACDC Python missing at {python}")
    required = dict(CHECKPOINTS)
    if mask_only:
        del required["depth_anything_v2_metric_hypersim_vitl.pth"]
    elif local and depth_backbone == "small":
        del required["depth_anything_v2_metric_hypersim_vitl.pth"]
        required["depth_anything_v2_metric_hypersim_vits.pth"] = 99_222_290
    for name, size in required.items():
        path = source / "checkpoints" / name
        if not path.is_file() or (size is not None and path.stat().st_size != size):
            problems.append(f"missing/incomplete checkpoint: {root / 'checkpoints' / name} ({size} bytes)")
    cache = root / "cache/torch/hub/checkpoints"
    for name, size in (("dinov2_vits14_pretrain.pth", 88_283_115),
                       ("paramnet_360cities_edina_rpfpp.pth", 837_147_876)):
        if mask_only or (local and (name.startswith("dinov2") or not intrinsics)):
            continue
        if not (cache / name).is_file() or (cache / name).stat().st_size != size:
            problems.append(f"missing/incomplete Torch cache: {cache / name} ({size} bytes)")
    if upstream:
        for name in ("articulation_info.json", "articulated_obj_valid_rotation_angle_range.json",
                     "_tmp_reorientation_info.json"):
            if not (source / "assets" / name).is_file():
                problems.append(f"missing ACDC asset metadata: {source / 'assets' / name}")
        if not (dataset / "behavior-1k-assets/objects").is_dir():
            problems.append(f"missing BEHAVIOR objects: {dataset / 'behavior-1k-assets/objects'}")
        if not (dataset / "omnigibson.key").is_file():
            problems.append(f"missing BEHAVIOR data license installation at {dataset}")
    key_path = os.environ.get("PCL_ACDC_GPT_KEY_FILE")
    if not local and not os.environ.get("PCL_ACDC_GPT_API_KEY") and not (
        key_path and Path(key_path).expanduser().is_file()
    ):
        problems.append("set PCL_ACDC_GPT_API_KEY or PCL_ACDC_GPT_KEY_FILE")
    return problems


def doctor(options):
    upstream = options.upstream_assets
    root, source, python, dataset = settings()
    disk = shutil.disk_usage(root)
    issues = blockers(root, source, python, dataset, upstream=upstream,
                      local=options.local_perception, depth_backbone=options.depth_backbone,
                      intrinsics=not options.horizontal_fov)
    if python.is_file():
        check = "\n".join((
            "import importlib, sys",
            "from pathlib import Path",
            "from vision_runtime import load_scene_package",
            "load_scene_package(Path(sys.argv[1]))",
            "for name in sys.argv[2:]:",
            " try: importlib.import_module(name)",
            " except Exception as exc: print(f'{name}: {type(exc).__name__}: {exc}'); continue",
            " print(f'{name}: OK')",
        ))
        names = (*MODULES, "digital_cousins.pipeline.acdc") if upstream else MODULES
        modules = subprocess.run([str(python), "-c", check, str(source), *names], check=False,
                                 env=worker_environment(root, source, dataset),
                                 stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                                 text=True, timeout=90)
        issues.extend(line for line in modules.stdout.splitlines()
                      if any(line.startswith(name + ":") for name in names) and not line.endswith(": OK"))
        if modules.returncode:
            issues.append(f"ACDC import check exited {modules.returncode}")
    print(json.dumps({"root": str(root), "free_bytes": disk.free, "ready": not issues,
                      "blockers": issues}, ensure_ascii=False, indent=2))
    return 2 if issues else 0


def stage_photo(image, job, stem="photo"):
    extension = image.suffix.lower()
    with image.open("rb") as stream:
        magic = stream.read(8)
    if extension in (".jpg", ".jpeg") and magic.startswith(b"\xff\xd8\xff"):
        name = stem + ".jpg"
    elif extension == ".png" and magic == b"\x89PNG\r\n\x1a\n":
        name = stem + ".png"
    else:
        raise ValueError("expected one local PNG or JPEG image")
    return Path(shutil.copyfile(image, job / name))


def run_acdc(args, image, job, config, *, mask_only=False):
    root, source, python, dataset = config
    helper = Path(__file__).with_name("reconstruct.py")
    command = [str(python), str(helper), str(image), "--source", str(source),
               "--candidates", str(args.candidates)]
    if args.asset_source in {"pcl", "dual"}:
        command.append("--pcl-assets")
    if mask_only:
        command.extend(("--mask-only", "--max-per-label", str(args.max_per_label or 1)))
    elif args.local_perception:
        command.extend(("--local-perception", "--depth-backbone", args.depth_backbone))
        if args.horizontal_fov is not None:
            command.extend(("--horizontal-fov", str(args.horizontal_fov)))
        if args.max_per_label is not None:
            command.extend(("--max-per-label", str(args.max_per_label)))
    for caption in args.caption:
        command.extend(("--caption", caption))
    lock = Path(os.environ["PCL_GPU_LOCK"]).expanduser().resolve()
    command = ["flock", "-w", "900", str(lock), *command]
    log = job / "acdc.log"
    print(f"ACDC job {job} — live log: {log}", file=sys.stderr, flush=True)
    with log.open("w") as stream:
        subprocess.run(command, cwd=source, env=worker_environment(root, source, dataset),
                       stdout=stream, stderr=subprocess.STDOUT, check=True, timeout=7200)
    return image.parent / "acdc_output"


def dual_inputs(root):
    archive = Path(os.environ.get("PCL_ACDC_ARCHIVE", root / "datasets/acdc_assets.zip"))
    source = Path(os.environ.get("PCL_DINOV2_SOURCE", root / "src" / f"dinov2-{DINO_REVISION}"))
    weights = root / "cache/torch/hub/checkpoints/dinov2_vits14_pretrain.pth"
    return archive, source, weights


async def approved_candidates(args, labels):
    from PhyAgentOS.forge.tool_client import ForgeToolClient

    async with ForgeToolClient(args.gateway) as client:
        async def search(label):
            query = " ".join(sorted(related_words(label)))[:120] or label[:120]
            parameters = {"query": query, "limit": 20}
            if args.match_support:
                parameters["support_mode"] = args.match_support
            reply = await client.invoke_query_tool("isaac.asset.search", parameters)
            result = reply["data"]["response"]["result"]
            if result["status"] != "succeeded":
                raise RuntimeError(f"Forge asset search failed for {label}")
            return label, [row for row in result["outputs"]["assets"] if row["placement_supported"]]

        return dict(await asyncio.gather(*(search(label) for label in labels)))


def captions_from_agent(args, job, image):
    workspace = (args.workspace or job / "agent-workspace").resolve()
    folder = workspace / "reference-inputs" / job.name
    folder.mkdir(parents=True, exist_ok=True)
    photo = folder / image.name
    shutil.copyfile(image, photo)
    result = folder / "captions.json"
    prompt = (
        f"请用 image 的 vision 模式实际读取 {photo}。根据用户的场景任务，列出这张主图里"
        "要分割的独立物件类别。用简短英文类别，必要时标颜色或形状以区分。"
        f"把标签写入 {result}，格式为 {{\"captions\":[\"label\"]}}，最多 32 类。"
        f"本步只输出标签。用户任务是 {args.message}"
    )
    for _ in range(2):
        run_agent(args, job, prompt, session_suffix="-captions")
        if result.is_file():
            break
    if not result.is_file():
        raise ValueError("PAOS did not write the photo captions; see the captioning session")
    captions = load_json(result)["captions"]
    if not isinstance(captions, list) or not 1 <= len(captions) <= 32 or any(
        not isinstance(label, str) or not 1 <= len(label.strip()) <= 120 for label in captions
    ):
        raise ValueError("PAOS captioning must return 1–32 short non-empty labels")
    return list(dict.fromkeys(label.strip() for label in captions))


def catalog_previews(root):
    path = Path(os.environ.get("PCL_PHOTO_PREVIEW_INDEX") or root / "catalog/pcl-previews.json").expanduser()
    if not path.is_file() and not os.environ.get("PCL_PHOTO_PREVIEW_INDEX"):
        return {}
    index = load_json(path)
    if index.get("schema_version") == "isaac-asset-preview-index/v1":
        index = {row["asset_id"]: list(row["previews"].values())
                 for row in index["assets"] if row["status"] == "pass"}
    return {asset_id: [str(path.parent / Path(view).expanduser()) for view in views]
            for asset_id, views in index.items()}


def dual_match(args, job, image, config):
    root, source, python, dataset = config
    archive, dino, weights = dual_inputs(root)
    started = perf_counter()
    caption_source = "provided" if args.caption else "paos_vision"
    if not args.caption:
        args.caption = captions_from_agent(args, job, image)
    captioned = perf_counter()
    output = run_acdc(args, image, job, config, mask_only=True)
    masks = load_json(output / "pcl_masks.json")
    segmented = perf_counter()
    labels = list(dict.fromkeys(row["label"] for row in masks["objects"]))
    approved = asyncio.run(approved_candidates(args, labels))
    retrieved = perf_counter()
    candidates = job / "match-candidates.json"
    save(candidates, {"image": str(image), "catalog": approved, "previews": catalog_previews(root),
                     "asset_map": load_json(Path(args.asset_map)) if args.asset_map else {}})
    worker = Path(__file__).with_name("visual_match.py")
    lock = Path(os.environ["PCL_GPU_LOCK"]).expanduser().resolve()
    command = ["flock", "-w", "900", str(lock), str(python), str(worker), str(job), str(archive),
               str(candidates), str(dino), str(weights)]
    behavior_archive = Path(os.environ.get("PCL_BEHAVIOR_ARCHIVE",
                                          root / "datasets/behavior-1k-assets-3.9.0.zip"))
    if behavior_archive.is_file():
        command.extend(("--behavior-archive", str(behavior_archive)))
    match_log = job / "visual-match.log"
    print(f"Dual catalog matching — live log: {match_log}", file=sys.stderr, flush=True)
    with match_log.open("w") as log:
        subprocess.run(command, cwd=source, env=worker_environment(root, source, dataset),
                       stdout=log, stderr=subprocess.STDOUT, check=True, timeout=1200)
    report = load_json(job / "photo-matches.json")
    report.update(captions=args.caption, caption_source=caption_source, perception_timing_s=masks["timing_s"], wall_timing_s={
        "captioning": captioned-started, "segmentation_process": segmented-captioned,
        "forge_lookup": retrieved-segmented, "image_matching_process": perf_counter()-retrieved,
        "total": perf_counter()-started})
    save(job / "photo-matches.json", report)
    return report


def scene_files(output, candidate):
    name = f"scene_{candidate}"
    directory = output / name
    if not directory.is_dir():
        directory = output
    return directory / f"{name}_info.json", directory / f"{name}_graph.json"


def load_json(path):
    return json.loads(path.read_text())


def save(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def stage_references(primary, supplements, job):
    inputs = []
    for index, original in enumerate((primary, *supplements)):
        kind = "primary" if index == 0 else "supplementary"
        path = stage_photo(original.resolve(strict=True), job, "photo" if index == 0 else f"reference-{index}")
        with path.open("rb") as stream:
            sha = hashlib.file_digest(stream, "sha256").hexdigest()
        inputs.append({"id": f"ref_{index}", "role": kind, "path": str(path),
                       "filename": original.name, "sha256": sha})
    return inputs


def run_agent(args, job, task, session_suffix=""):
    workspace = args.workspace or job / "agent-workspace"
    cli = Path(__file__).resolve().parents[1] / "skill_bundle/paos.sh"
    command = ["bash", str(cli), "agent", "--workspace", str(workspace),
               "--session", "cli:" + job.name + session_suffix, "-m", task]
    if args.logs:
        command.append("--logs")
    if args.no_markdown:
        command.append("--no-markdown")
    subprocess.run(command, check=True)


def reference_scene(args, job, inputs, observations):
    observations_path = job / "observations.json"
    save(observations_path, observations)
    dual = args.asset_source == "dual"
    result = {"status": "awaiting_scene_plan", "method": ("acdc_masks_with_dual_catalog" if dual else
                "primary_acdc_with_semantic_references"),
              "job": str(job), "instruction": args.message, "images": inputs,
              "primary_observations": str(observations_path),
              "primary_observation_source": "saved_observations" if args.from_observations else "photo"}
    if dual:
        result.update(asset_matches=str(job / "photo-matches.json"), match_preview=str(job / "match-preview.png"))
        if args.prepare_only and not args.reference_layout:
            result["status"] = "assets_matched"
    save(job / "references.json", result)
    if args.reference_layout:
        payload = load_json(args.reference_layout)
        save(job / "layout.json", payload)
        result.update(asyncio.run(submit_scene(args.gateway, payload, 180)),
                      status="scene_validated", layout_source="provided_semantic_layout")
        save(job / "forge.json", result)
        save(job / "references.json", result)
    print(json.dumps(result, ensure_ascii=False), flush=True)
    if args.prepare_only:
        return
    workspace = (args.workspace or job / "agent-workspace").resolve()
    staged = workspace / "reference-inputs" / job.name
    staged.mkdir(parents=True, exist_ok=True)
    agent_inputs = []
    for item in inputs:
        source = Path(item["path"])
        target = staged / source.name
        shutil.copyfile(source, target)
        agent_inputs.append({**item, "path": str(target)})
    shutil.copyfile(observations_path, staged / observations_path.name)
    if dual:
        shutil.copyfile(job / "match-preview.png", staged / "match-preview.png")
        for obj in observations["objects"]:
            mask = job / "acdc_output" / obj["mask"]
            shutil.copyfile(mask, staged / mask.name)
    scene = result.get("scene_id")
    guidance = (
        f"已通过 Forge 校验的参考场景 ID 是 {scene}。先 inspect。"
        if scene else
        "用 image 的 vision 模式逐张读取参考图。结合用户说明和共同地标，"
        "先把各相机的视线和左右关系统一到同一个房间坐标，再合并家具。"
        "同一个物理实例只登记一次。把主图 ACDC 观测用作近似估计，"
        "结合资产检索提交完整布局到 Forge，求解后检查用户指定的地标关系。"
    )
    references = json.dumps(agent_inputs, ensure_ascii=False)
    matching_guidance = (
        "主图观测包含 ACDC 的分割框和联合检索。优先使用通过当前 Forge 审核的 scene_eligible_best.asset_id，"
        "检查真实尺寸、承托和任务标定。排名只反映候选内相似度，外观或功能差异明显时如实说明。"
        "Forge 场景通过 asset_id 引用模型。behavior_asset 记录 OmniGibson DatasetObject 的模型编号。"
        "分割框为像素坐标。若是桌面特写，根据台面边界或已知比例确定摆放，披露尺度不确定性。"
        if dual else ""
    )
    run_agent(args, job, (
        "激活 data-collection-pcl 并按 Reference photo scenes 流程处理。"
        f"参考图清单：{references}。"
        f"主图 ACDC 观测文件：{staged / observations_path.name}。"
        f"{matching_guidance}"
        f"{guidance}用户原始任务：{args.message}"
    ))


def main():
    if sys.argv[1:2] == ["doctor"]:
        options = argparse.ArgumentParser(prog="acdc-doctor")
        options.add_argument("--upstream-assets", action="store_true")
        options.add_argument("--local-perception", action="store_true")
        options.add_argument("--depth-backbone", choices=("small", "large"), default="large")
        options.add_argument("--horizontal-fov", type=float)
        raise SystemExit(doctor(options.parse_args(sys.argv[2:])))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, required=True, help="Primary photo for ACDC")
    parser.add_argument("--supplementary-image", type=Path, action="append", default=[],
                        help="Extra view of the same room for semantic planning; repeat as needed")
    parser.add_argument("--semantic-reference", action="store_true", help="Use the semantic planning workflow with one photo")
    parser.add_argument("--reference-layout", type=Path, help="Replay an existing semantic scene.build layout through Forge")
    parser.add_argument("--message", "-m", required=True)
    parser.add_argument("--asset-source", choices=("pcl", "dual", "upstream"), default="pcl")
    parser.add_argument("--match-support", choices=("floor", "surface"), help="Required support mode for dual-catalog USD candidates")
    parser.add_argument("--from-observations", type=Path, help="Replay saved ACDC Step 1 observations")
    parser.add_argument("--asset-map", type=Path, default=os.environ.get("PCL_ACDC_ASSET_MAP"))
    parser.add_argument("--floor-size", nargs=2, type=float, default=(8., 6.))
    parser.add_argument("--candidates", type=int, choices=range(1, 9), default=3)
    parser.add_argument("--candidate", type=int, choices=range(8), default=0)
    parser.add_argument("--caption", action="append", default=[])
    parser.add_argument("--local-perception", action="store_true")
    parser.add_argument("--depth-backbone", choices=("small", "large"), default="large")
    parser.add_argument("--horizontal-fov", type=float)
    parser.add_argument("--max-per-label", type=int, choices=range(1, 33))
    parser.add_argument("--from-acdc", type=Path, help="Reuse saved Step 3 results")
    parser.add_argument("--prepare-only", action="store_true", help="Stop before starting the Agent")
    parser.add_argument("--workspace", type=Path)
    parser.add_argument("--logs", action="store_true")
    parser.add_argument("--no-markdown", action="store_true")
    parser.add_argument("--gateway", default=os.environ.get("PCL_ACDC_GATEWAY", "http://127.0.0.1:19473"))
    args = parser.parse_args()
    dual = args.asset_source == "dual"
    semantic = dual or args.semantic_reference or args.supplementary_image or args.reference_layout
    if args.from_acdc:
        if args.from_observations:
            parser.error("choose one replay input")
        args.asset_source = "upstream"
    if args.from_observations and args.asset_source != "pcl":
        parser.error("--from-observations uses the PCL catalog")
    if semantic and args.asset_source == "upstream":
        parser.error("Semantic reference planning uses primary ACDC observations and the PCL catalog")
    if args.asset_source == "upstream" and args.asset_map is None:
        parser.error("upstream asset import needs --asset-map or PCL_ACDC_ASSET_MAP")
    if not all(2 <= size <= 30 for size in args.floor_size):
        parser.error("floor sizes must be 2–30 metres")
    if not (args.from_acdc or args.from_observations) and args.candidate >= args.candidates:
        parser.error("--candidate must be smaller than --candidates")
    if args.local_perception and not dual and (not args.caption or args.asset_source != "pcl"):
        parser.error("--local-perception requires at least one --caption and PCL assets")
    if args.horizontal_fov is not None and not (args.local_perception and 30 <= args.horizontal_fov <= 120):
        parser.error("--horizontal-fov requires local perception and an angle of 30–120 degrees")
    config = settings()
    if not (args.from_acdc or args.from_observations):
        issues = blockers(*config, upstream=args.asset_source == "upstream",
                          local=args.local_perception or dual, depth_backbone=args.depth_backbone,
                          intrinsics=not args.horizontal_fov, mask_only=dual)
        if dual:
            archive, dino, weights = dual_inputs(config[0])
            issues.extend(f"missing joint-matching dependency: {path}" for path in (archive, dino / "hubconf.py", weights)
                          if not path.is_file())
        if issues:
            parser.exit(2, "ACDC is waiting for these dependencies:\n" + "\n".join(issues) + "\n")
    job_root = config[0] / "jobs"
    job_root.mkdir(parents=True, exist_ok=True)
    job = Path(tempfile.mkdtemp(prefix="image-", dir=job_root))
    try:
        inputs = stage_references(args.image, args.supplementary_image, job) if semantic else None
        image = Path(inputs[0]["path"]) if inputs else stage_photo(args.image.resolve(strict=True), job)
        if dual:
            return reference_scene(args, job, inputs, dual_match(args, job, image, config))
        output = None if (args.from_acdc or args.from_observations) else run_acdc(args, image, job, config)
        if args.asset_source == "pcl":
            observations = load_json(args.from_observations or output / "pcl_observations.json")
            if semantic:
                return reference_scene(args, job, inputs, observations)
            payload, provenance = asyncio.run(build_layout(args.gateway, observations, args.floor_size, args.candidate))
            save(job / "observations.json", observations)
        else:
            scene, graph = scene_files(args.from_acdc or output / "step_3_output", args.candidate)
            payload, provenance = convert(load_json(scene), load_json(graph), load_json(args.asset_map),
                                          args.floor_size)
    except (ValueError, KeyError, OSError) as exc:
        raise SystemExit(f"ACDC scene import failed: {exc}. Job: {job}") from exc
    save(job / "layout.json", payload)
    save(job / "acdc-provenance.json", provenance)
    result = asyncio.run(submit_scene(args.gateway, payload, 120))
    result.update(source=("saved_acdc" if args.from_acdc else "saved_observations" if args.from_observations else "photo"),
                  asset_source=args.asset_source, job=str(job),
                  instruction=args.message, candidate=args.candidate)
    save(job / "forge.json", result)
    print(json.dumps(result, ensure_ascii=False), flush=True)
    if args.prepare_only:
        return
    task = (f"参考图已由 ACDC 导入并由 Forge 校验，当前 scene_id={result['scene_id']}。"
            "激活 data-collection-pcl，先 inspect 这个场景。以它为参考场景，保留照片导入的对象与布局。"
            "需要添加机器人或工装时，从该 scene_id 开始 edit、solve、validate，再按已注册的技能执行。"
            f"用户原始任务：{args.message}")
    run_agent(args, job, task)


if __name__ == "__main__":
    main()
