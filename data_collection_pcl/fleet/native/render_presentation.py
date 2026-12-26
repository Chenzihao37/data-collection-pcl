"""Prepare a measured replay with standalone USD and render its 1x video with Kit."""
import argparse
import ast
import fcntl
import os
import hashlib
import importlib.util
import inspect
from contextlib import nullcontext
from unittest.mock import patch
import json
import shutil
import subprocess
import sys
from tempfile import NamedTemporaryFile
from pathlib import Path

from render_paths import REFERENCE, WORKSPACE
from tail_routes import TAIL_ENDS, recorded_end

PROJECT = Path("/home/user/work/_t1_assembly_porting_20261027/end_to_end/transport_working")
ROOF = "/World/Environment/Factory/Samples/Factory_Shell_Adjust/Factory_Shell_Export/Roof"
PARKED = "/World/T1Quanta"
PIPERGO2_ROOT = "/World/PiperGo2"
PIPERGO2_DEBRIS_ROOT = "/World/PiperGo2Debris"
PIPERGO2_CONFIG = "/home/user/result/20261205_机器狗USD/01_PiperGo2/configuration"
SOURCE_FILES = ("report.json", "recording_manifest.json", "source_snapshot/full_task_actions.json")
PREPARED_FILES = (
    "replay/measured_replay.usdc", "replay/replay_manifest.json",
    "materials/presentation_scene.usda", "materials/presentation_materials.usda",
    "materials/material_adaptation_report.json",
    "kit_runtime/cache_seed_manifest.json", "kit_runtime/.renderer_runtime_owner",
)


def post_verification_accepted(report, allow_micro_stall_ticks=0) -> bool:
    if type(allow_micro_stall_ticks) is not int or not 0 <= allow_micro_stall_ticks <= 2:
        raise ValueError("allow_micro_stall_ticks must be an integer from 0 to 2")
    pv = report.get("post_verification") or {}
    if pv.get("passed") is True:
        return True
    if allow_micro_stall_ticks == 0 or "tail_continuation" not in report:
        return False
    gates = pv.get("gates") or {}
    return (isinstance(gates, dict) and "continuous_transit" in gates
            and all(value is True for key, value in gates.items() if key != "continuous_transit")
            and pv.get("interior_zero_forward_commands") == 0
            and pv.get("minimum_interior_one_second_advance_m", 0.) >= .060
            and 0 < pv.get("longest_interior_stall_ticks", 999) <= allow_micro_stall_ticks)


def _central_interval(record, skill, actor, phases, first, last):
    if (not isinstance(record, dict) or record.get("skill") != skill or record.get("agent_id") != actor
            or record.get("status") != "passed" or record.get("action_id") is not None):
        raise ValueError(f"Missing passed {skill} receipt")
    start, end = record.get("physics_step_start"), record.get("physics_step_end")
    spans = record.get("phase_spans")
    if (type(start) is not int or type(end) is not int or not first <= start < end <= last
            or not isinstance(spans, list) or len(spans) != len(phases)):
        raise ValueError(f"Invalid {skill} interval")
    cursor = start
    for name, span in zip(phases, spans):
        if (not isinstance(span, dict) or span.get("phase") != name or type(span.get("start")) is not int
                or span["start"] != cursor or type(span.get("end")) is not int or span["end"] <= cursor):
            raise ValueError(f"Invalid {skill} phase {name}")
        cursor = span["end"]
    if cursor != end:
        raise ValueError(f"Incomplete {skill} interval")
    return end


def _central_handoffs(discovery, recovery, patrol, actions):
    """Reconstruct the two holds from the measured end and next start, including release."""
    from composable_scheduler import HANDOFF_HALF_TICKS

    transitions = []
    if recovery:
        transitions.append((discovery, recovery[0], "清理散落件"))
        transitions.append((recovery[0], patrol, "通道复核"))
    # A clear discovery continues under the same dispatch through Action 2.
    if len(actions) > 2:
        transitions.append((dict(actions[1], agent_id=patrol["agent_id"]),
                            dict(actions[2], agent_id="zm_cart"), "来料进站"))
    holds = []
    for previous, upcoming, task in transitions:
        receipt, motion = previous["physics_step_end"], upcoming["physics_step_start"]
        if motion - receipt != 2 * HANDOFF_HALF_TICKS:
            raise ValueError("Incomplete central dispatch handoff")
        holds.append(dict(receipt_step=receipt, decision_step=receipt + HANDOFF_HALF_TICKS,
                          next_motion_step=motion, previous_robot=previous["agent_id"],
                          selected_robot=upcoming["agent_id"], task=task))
    return holds


def _central_timeline(report, native, manifest, actions, tail):
    from composable_scheduler import verified_baskets, profile

    modern = "central_discovery" in report
    discovery = report["central_discovery"] if modern else report.get("dog_discovery") or native.get("dog_discovery") or {}
    if not isinstance(discovery, dict) or not isinstance(discovery.get("measured_feedback", discovery), dict):
        raise ValueError("Invalid discovery receipt")
    feedback = discovery.get("measured_feedback", discovery)
    outcome = feedback.get("patrol_outcome")
    blocked = outcome == "blocked"
    skills = native.get("skills")
    if (tail or not actions or actions[0]["id"] != 1 or manifest["capture_stride"] != 12
            or outcome not in ("blocked", "clear") or discovery.get("patrol_outcome", outcome) != outcome
            or feedback.get("returned_home") is not True or not isinstance(feedback.get("detected_debris"), list)
            or bool(feedback["detected_debris"]) != blocked or feedback.get("walking_reverse_commands", 0)
            or not isinstance(skills, list) or len(skills) != int(blocked)
            or native.get("maximum_external_penetration_m") != 0.):
        raise ValueError("Invalid central patrol or recovery sequence")
    boundary = actions[0]["physics_step_start"]
    phases = ["discovery_approach", *(["debris_observed", "blocked_stop"] if blocked else []), "retreat"]
    patrollers = profile(central_demo=True).patrollers
    actor = discovery.get("agent_id")
    if actor not in patrollers:
        raise ValueError("Unknown discovery patrol")
    if modern:
        phases = ["discovery_approach", "inspection_stop"]
        if actor == "t1_quanta_assembly":
            phases.extend(["continue_patrol", "inspection_stop"])
        phases.append("retreat")
        if discovery.get("vlm_inspection", {}).get("corridor_clear") is not (not blocked):
            raise ValueError("Missing discovery observation")
    end = _central_interval(discovery, actor + "_discover_corridor", actor, phases,
                            manifest["first_physics_step"], boundary)
    if blocked:
        phases = ["approach", *(f"part_{i}/{p}" for i in range(3) for p in
                  ("pick_align", "grasp", "lift", "carry_walk", "basket_align", "basket_release", "retract")), "return"]
        _central_interval(skills[0], "pipergo2_clear_central_beams", "pipergo2", phases, end, boundary)
        details = native.get("debris_clearing") or {}
        measured = skills[0].get("measured_feedback") or {}
        if (details.get("passed") is not True or not verified_baskets(details.get("parts"))
                or measured.get("corridor_debris_cleared") is not True or measured.get("returned_home") is not True
                or measured.get("parts") != details["parts"]):
            raise ValueError("Missing verified beam placements")
    elif native.get("debris_clearing"):
        raise ValueError("Unexpected recovery after a clear approach")
    opening = report.get("opening_inspection") or {}
    patrol = opening if modern else report.get("dog_inspection") or {}
    if modern and (patrol.get("phase") != "verification" or not patrol.get("returned_home")
                   or patrol.get("lane_clear") is not True or len(patrol.get("vlm_inspections", [])) != 2
                   or any(v.get("corridor_clear") is not True or v.get("hazard_detected") is not False
                          for v in patrol["vlm_inspections"])):
        raise ValueError("Missing verified corridor observations")
    if (opening.get("agent_id") not in patrollers or opening.get("passed") is not True
            or patrol.get("passed") is not True or patrol.get("physics_step_start") != boundary
            or patrol.get("walking_reverse_commands", 0) or patrol.get("physics_step_end") == boundary
            or patrol.get("physics_step_end") != actions[0]["physics_step_end"]
            or patrol.get("remaining_debris") != []):
        raise ValueError("Incomplete independent central inspection")
    holds = _central_handoffs(discovery, skills, patrol, actions) if modern else []
    return dict(pipergo2_mode="central_beams", **{"central_discovery" if modern else "dog_discovery": discovery},
                pipergo2_skills=skills, pipergo2_native=native, central_handoffs=holds)


def _pipergo2_timeline(report, manifest, actions, tail):
    if ((report.get("r1pro_rsi") or {}).get("central_demo")
            and (report.get("pipergo2_native") or {}).get("mode") != "central_beams"):
        raise ValueError("Missing central mode evidence")
    if "pipergo2_native" not in report and not (report.get("r1pro_rsi") or {}).get("enable_pipergo2"):
        return {}
    native = report.get("pipergo2_native") or {}
    roots = {a["root"] for a in manifest["actors"]}
    samples = native.get("fcl_samples")
    if not {PIPERGO2_ROOT, PIPERGO2_DEBRIS_ROOT} <= roots or type(samples) is not int or samples <= 0:
        raise ValueError("Missing measured PiperGo2 actors or clearance samples")
    if native.get("mode") == "central_beams":
        return _central_timeline(report, native, manifest, actions, tail)
    skills = native.get("skills")
    allowed = ([],) if tail else (["pipergo2_clear_debris"], ["pipergo2_clear_debris", "pipergo2_inspect_corridor"])
    if not isinstance(skills, list) or [s.get("skill") for s in skills] not in allowed:
        raise ValueError("Invalid PiperGo2 skill sequence")
    inspection = report.get("opening_inspection")
    if inspection and not tail and (inspection.get("agent_id") == "pipergo2") != (len(skills) == 2):
        raise ValueError("Opening inspector differs from the PiperGo2 skill record")
    end = manifest["first_physics_step"]
    for skill in skills:
        start, stop = skill["physics_step_start"], skill["physics_step_end"]
        if (type(start) is not int or type(stop) is not int or not end <= start < stop <= manifest["last_physics_step"]
                or skill.get("status", "passed") != "passed"):
            raise ValueError("Invalid PiperGo2 skill interval")
        if skill["skill"] == "pipergo2_clear_debris":
            if stop > actions[0]["physics_step_start"]:
                raise ValueError("Action 1 overlaps debris clearing")
            phases = skill.get("phase_spans", [])
            if [p["phase"] for p in phases] != ["approach", "clear_parts", "return"]:
                raise ValueError("Missing debris clearing phases")
            boundary = start
            for phase in phases:
                if phase["start"] != boundary or phase["end"] <= boundary:
                    raise ValueError("Discontinuous debris clearing phases")
                boundary = phase["end"]
            if boundary != stop:
                raise ValueError("Debris phases do not cover the skill interval")
        elif not actions[0]["physics_step_start"] <= start < stop <= actions[0]["physics_step_end"]:
            raise ValueError("PiperGo2 inspection falls outside Action 1")
        end = stop
    return dict(pipergo2_skills=skills, pipergo2_native=native)


def timeline(report,manifest,catalog, *, tail=False, allow_micro_stall_ticks=0):
    actions = report["actions"]
    full_order = list(range(1,122))
    ids = [119,120,121] if tail else full_order
    prefix = bool(report.get("r1pro_rsi")) and not tail and report["trajectory_revision"]["through_action"] in (2,4,12)
    if prefix:
        cutoff = report["trajectory_revision"]["through_action"]
        ids = list(range(1,cutoff+1))
        boundary = (report.get("rsi_corridor_released") if cutoff==2 else
                    report["cart_motion_audit"]["passed"] if cutoff==4 else report["assembly_entry"]["passed"])
        allowed_strides = (1, 12) if report.get("pipergo2_native") else (1,)
        provenance = (not report["full_workflow_validated"] and boundary
                      and any(a["root"] == "/World/R1Pro" for a in manifest["actors"])
                      and manifest["capture_stride"] in allowed_strides and report["r1pro_native"]["fcl_samples"] > 0)
    elif tail:
        seed = report.get("tail_initialization",{})
        provenance = (report.get("trajectory_revision",{}).get("mode")=="tail119"
                      and seed.get("first_frame_verified") and seed.get("source_assembly_executed")
                      and not report["full_workflow_validated"] and report["assembly_is_preset"]
                      and not report["assembly_executed"] and manifest["assembly_mode"]=="preset"
                      and bool(actions) and actions[0]["physics_step_start"]==seed["lead_ticks"])
    else:
        provenance = report["full_workflow_validated"] and report["assembly_executed"] and not report["assembly_is_preset"]
        if report.get("r1pro_rsi"):
            provenance = (provenance and any(a["root"] == "/World/R1Pro" for a in manifest["actors"])
                          and report["r1pro_native"]["fcl_samples"] > 0)
    if not (report.get("success") and report["status"]=="passed" and provenance
            and report["protected_sources_unchanged"]
            and (prefix or post_verification_accepted(report, allow_micro_stall_ticks)) and manifest["status"]=="closed"
            and report["multi_robot_runtime"]["physics_steps"]==manifest["last_physics_step"]
            and report["physics_dt"]==manifest["physics_dt"]==1/240
            and [a["id"] for a in actions]==ids and catalog["action_order"]==full_order):
        raise ValueError("Presentation requires a finalized continuous Gate 4 recording")
    rows = []
    piper = _pipergo2_timeline(report, manifest, actions, tail)
    end = manifest["first_physics_step"]
    for a in actions:
        start,stop = a["physics_step_start"],a["physics_step_end"]
        if (tail and rows and start!=end) or start<end or stop<start or a["status"]!="passed": raise ValueError("Invalid action interval")
        rows.append(dict(id=a["id"],label=a["label"],start=start,end=stop,status=a["status"],zero_step_event=start==stop))
        end = stop
    if prefix:
        if end != manifest["last_physics_step"]:
            raise ValueError("R1Pro prefix did not close at the native Action 12 boundary")
        return dict(**piper,actions=rows,scope=f"r1pro_pre{cutoff}",composable=bool(report["r1pro_rsi"].get("composable")),opening_inspection=report.get("opening_inspection"),complete_workflow=False,post_action_hold=None,
                    recorded_step_range=[manifest["first_physics_step"],end],preset_transition=None,
                    source_assembly_phase_count=0,r1pro_skills=report["r1pro_native"]["skills"])
    if manifest["last_physics_step"]-end!=100: raise ValueError("Expected the final 100 measured ticks")
    rsi = {}
    if not tail and report.get("r1pro_rsi"):
        rsi = dict(composable=bool(report["r1pro_rsi"].get("composable")),
                   opening_inspection=report.get("opening_inspection"), r1pro_skills=report["r1pro_native"]["skills"])
    return dict(**piper,**rsi,actions=rows,tail_end=recorded_end(report),preset_transition=None,post_action_hold=dict(start=end,end=end+100,physics_steps=100,
                label="Final native measured hold"),recorded_step_range=[manifest["first_physics_step"],end+100],
                source_assembly_phase_count=0 if tail else 101,complete_workflow=not tail,scope="tail119" if tail else "full")


def reference_composition(receipt):
    # Extract the reference's single composition function without executing the
    # frozen script's top-level renderer or binding it to the old source report.
    path = REFERENCE/"render_full.py"
    src = path.read_text()
    fn = next(n for n in ast.parse(src).body if isinstance(n,ast.FunctionDef) and n.name=="composition")
    body = ast.get_source_segment(src,fn)
    old = "(ROOT/'roof_cutaway.json').write_text"
    if body.count(old)!=1: raise ValueError("Reference roof receipt binding changed")
    ns = dict(ROOT=REFERENCE,receipt=receipt,json=json)
    exec(compile(body.replace(old,"receipt.write_text"),str(path),"exec"),ns)
    return ns["composition"]


def _permit_empty_pipergo2_frames(stage, result):
    from pxr import Usd, UsdGeom

    # Both links also contain collision meshes. Only their visual geometry counts.
    for link in ("trunk", "piper_base_link"):
        visuals = stage.GetPrimAtPath(f"{PIPERGO2_ROOT}/{link}/visuals")
        if not visuals or not any(p.IsA(UsdGeom.Mesh) for p in Usd.PrimRange(visuals, Usd.TraverseInstanceProxies())):
            return

    # Verify both sensor mounts before changing the reference inventory.
    frames = {}
    all_children = Usd.TraverseInstanceProxies(Usd.PrimAllPrimsPredicate)
    for link in ("Head_upper", "Head_lower"):
        path = f"{PIPERGO2_ROOT}/{link}/visuals"
        visuals = stage.GetPrimAtPath(path)
        if (not visuals or not Usd.PrimDefaultPredicate(visuals) or visuals.IsA(UsdGeom.Gprim)
                or visuals.GetFilteredChildren(all_children)):
            return
        warning = (f"Unresolved reference prim path @{PIPERGO2_CONFIG}/pipergo2_physics.usd@</visuals/{link}> "
                   f"introduced by @{PIPERGO2_CONFIG}/pipergo2_base.usd@</pipergo2_description/{link}/visuals>")
        frames[warning] = path

    blocking = result["blocking_usd_composition_errors"]
    permitted = result["permitted_empty_coordinate_frame_warnings"]
    verified = result["preview_verified_empty_visuals"]
    for error in blocking:
        if error in frames:
            if error not in permitted:
                permitted.append(error)
            if frames[error] not in verified:
                verified.append(frames[error])
    result["blocking_usd_composition_errors"] = [error for error in blocking if error not in frames]


def _adapt_pipergo2_debris_meshes(stage):
    """Present cube-only debris as mesh siblings under the measured body transforms."""
    root = stage.GetPrimAtPath(PIPERGO2_DEBRIS_ROOT)
    if not root:
        return []

    from pxr import Usd, UsdGeom, UsdShade

    if any(p.IsA(UsdGeom.Mesh) for p in Usd.PrimRange(root, Usd.TraverseInstanceProxies())):
        return []
    cubes = [p for p in Usd.PrimRange(root) if p.IsA(UsdGeom.Cube)]
    if not cubes:
        return []

    with Usd.EditContext(stage, stage.GetSessionLayer()):
        # Validate the entire set before hiding any source or creating the first mesh.
        boxes = []
        for prim in cubes:
            cube = UsdGeom.Cube(prim)
            if cube.TransformMightBeTimeVarying():
                raise ValueError(f"Time-varying local debris transform at {prim.GetPath()}")
            path = prim.GetPath().ReplaceName(prim.GetName() + "_presentation_mesh")
            if stage.GetPrimAtPath(path):
                raise ValueError(f"Debris presentation path already exists at {path}")
            boxes.append((cube, path))

        for cube, path in boxes:
            mesh = UsdGeom.Mesh.Define(stage, path)
            # Keep translation in double precision. A static op can have a single
            # time sample and no default, so read its value on the replay timeline.
            mesh.AddTransformOp().Set(cube.GetLocalTransformation(Usd.TimeCode.EarliestTime()))
            if cube.GetResetXformStack():
                mesh.SetResetXformStack(True)
            size = cube.GetSizeAttr()
            for time in [Usd.TimeCode.Default(), *size.GetTimeSamples()]:
                h = 0.5 * float(size.Get(time) or 2.0)
                points = [(x, y, z) for z in (-h, h) for x, y in ((-h, -h), (h, -h), (h, h), (-h, h))]
                mesh.GetPointsAttr().Set(points, time)
                mesh.GetExtentAttr().Set(UsdGeom.Mesh.ComputeExtent(points), time)
            # Bottom and top rings run counterclockwise from +Z. Reverse the bottom.
            mesh.CreateFaceVertexCountsAttr([4] * 6)
            mesh.CreateFaceVertexIndicesAttr([
                0, 3, 2, 1,  4, 5, 6, 7,  0, 1, 5, 4,
                1, 2, 6, 5,  2, 3, 7, 6,  3, 0, 4, 7,
            ])
            mesh.CreateOrientationAttr(UsdGeom.Tokens.rightHanded)
            mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)

            binding = UsdShade.MaterialBindingAPI(cube.GetPrim()).GetDirectBindingRel()
            if binding:
                UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim())
                # Keep binding metadata and prevent FlattenTo from remapping targets.
                binding.FlattenTo(mesh.GetPrim()).SetTargets(binding.GetTargets())
            color = cube.GetDisplayColorPrimvar()
            if color.GetAttr().IsAuthored():
                color.GetAttr().FlattenTo(mesh.GetPrim())
                if color.IsIndexed():
                    color.GetIndicesAttr().FlattenTo(mesh.GetPrim())
            cube.CreateVisibilityAttr().Set(UsdGeom.Tokens.invisible)
    return [str(path) for _, path in boxes]


def _central_lighting(stage):
    """Trim flat dome fill more than the overhead lights, preserving soft cast shadows."""
    from pxr import UsdLux

    adjusted = []
    for prim in stage.Traverse():
        if not prim.HasAPI(UsdLux.LightAPI):
            continue
        light = UsdLux.LightAPI(prim)
        dome = prim.IsA(UsdLux.DomeLight)
        ev = -.95 if dome else -.50
        # The reference renderer applies its common EV offset afterwards.
        light.GetExposureAttr().Set(float(light.GetExposureAttr().Get() or 0.) + ev)
        specular = light.GetSpecularAttr()
        specular.Set(float(specular.Get()) * .70)
        adjusted.append(dict(path=str(prim.GetPath()), exposure_delta_ev=ev, specular=float(specular.Get())))
    return adjusted


def composition(stage, reference, receipt, *, central=False):
    from pxr import Usd,UsdGeom
    result = reference(stage)
    if result.get("blocking_usd_composition_errors") and stage.GetPrimAtPath(PIPERGO2_ROOT):
        _permit_empty_pipergo2_frames(stage, result)
    adapted = _adapt_pipergo2_debris_meshes(stage)
    if adapted:
        result["pipergo2_debris_presentation_meshes"] = adapted
    with Usd.EditContext(stage,stage.GetSessionLayer()):
        if central:
            result["central_studio_lights"] = _central_lighting(stage)
        for path in (ROOF,PARKED):
            prim = stage.GetPrimAtPath(path)
            if not prim: raise ValueError("Missing presentation prim "+path)
            UsdGeom.Imageable(prim).CreateVisibilityAttr().Set("invisible")
    result["hidden_presentation_prims"] = [ROOF,PARKED]
    receipt.write_text(json.dumps(dict(hidden_presentation_prims=[ROOF,PARKED],layer="session"),indent=2)+"\n")
    return result


def output_paths(source,output):
    src = Path(source).resolve(strict=True)
    dest = Path(output).absolute()
    if (dest.resolve()!=dest or WORKSPACE not in dest.parents or dest.is_relative_to(src)
            or src.is_relative_to(dest)):
        raise ValueError("Export needs a separate workspace-local destination")
    return src,dest


def load(name,path):
    spec = importlib.util.spec_from_file_location(name,path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def reference_helpers():
    helpers = json.loads((REFERENCE/"configuration.json").read_bytes())["helper_sha256"]
    for path,expected in helpers.items():
        if hashlib.sha256(Path(path).read_bytes()).hexdigest()!=expected:
            raise ValueError("Changed reference rendering helper "+path)
    return helpers


def preparation_receipt(src, dest, helpers):
    from physics_recording import sha256

    for name in ("initial_cache/cache", "kit_runtime/cache"):
        path = dest/name
        if path.resolve() != path or not path.is_dir():
            raise ValueError(f"Missing or relocated cache directory: {path}")
    for name in PREPARED_FILES:
        path = dest/name
        if path.resolve() != path or not path.is_file():
            raise ValueError(f"Missing or relocated prepared input: {path}")
    replay = json.loads((dest/"replay/replay_manifest.json").read_bytes())
    return dict(schema="a42-presentation-prepare.v1", source=str(src),
                frame_count=replay["frame_count"], duration_seconds=replay["duration_seconds"],
                source_sha256={name: sha256(src/name) for name in SOURCE_FILES},
                prepared_sha256={name: sha256(dest/name) for name in PREPARED_FILES},
                reference_helper_sha256=helpers)


def has_compiled_shaders(cache):
    return any(p.is_file() and p.stat().st_size for part,pattern in (
        ("shadercache","*.v"), ("shadercache","*.v.l"), ("nv_shadercache","*.bin"))
               for p in (cache/part).rglob(pattern))


def seed_rsi_shaders(cache):
    """Seed a private renderer cache, including already-prepared cold exports."""
    cache.mkdir(parents=True,exist_ok=True)
    if cache.resolve() != cache.absolute():
        raise ValueError("Shader destination crosses a symlink")
    descriptor = os.open(cache,os.O_RDONLY | os.O_DIRECTORY)
    try:
        fcntl.flock(descriptor,fcntl.LOCK_EX)
        pending = cache/".rsi_shader_seed_pending"
        if not pending.exists() and has_compiled_shaders(cache):
            return None
        for name in ("video_export_ref","video_export"):
            warm = WORKSPACE/"evidence"/name/"kit_runtime/cache"
            if not has_compiled_shaders(warm):
                continue
            pending.touch(exist_ok=True)
            for part in ("shadercache","nv_shadercache"):
                for file in (warm/part).rglob("*"):
                    if not file.is_file():
                        continue
                    target = cache/file.relative_to(warm)
                    if target.resolve() != target.absolute():
                        raise ValueError(f"Shader destination crosses a symlink: {target}")
                    target.parent.mkdir(parents=True,exist_ok=True)
                    with NamedTemporaryFile(dir=target.parent,delete=False) as stream:
                        temporary = Path(stream.name)
                    try:
                        shutil.copy2(file,temporary)
                        temporary.replace(target)
                    finally:
                        temporary.unlink(missing_ok=True)
            pending.unlink()
            return warm
        if pending.exists():
            raise FileNotFoundError("Missing source for interrupted renderer cache seed")
        return None
    finally:
        os.close(descriptor)


def continuation_loader(module):
    """Adapt the merged manifest's mode spelling before every original loader gate."""
    loader = module.load_manifest
    source = inspect.getsource(loader)
    marker = "    mode = manifest.get('assembly_mode', 'preset')"
    if source.count(marker) != 1:
        raise ValueError("Reference recording manifest loader changed")
    normalization = ("    if manifest.get('assembly_mode') == 'native':\n"
                     "        manifest['assembly_mode'] = 'controller_driven'\n")
    namespace = dict(loader.__globals__)
    exec(compile(source.replace(marker, normalization + marker), inspect.getfile(loader), "exec"), namespace)
    return patch.object(module, "load_manifest", namespace["load_manifest"])


def prepare(src, dest, helpers, runtime, *, tail=False, allow_micro_stall_ticks=0):
    import build_measured_replay
    from prepare_lightweight_materials import build
    import render_style as style

    report = json.loads((src/"report.json").read_bytes())
    timeline(report, json.loads((src/"recording_manifest.json").read_bytes()),
             json.loads((src/"source_snapshot/full_task_actions.json").read_bytes()), tail=tail,
             allow_micro_stall_ticks=allow_micro_stall_ticks)
    style.navigation_plans(report)
    rsi_render = bool(report.get("r1pro_rsi"))
    continuation = "tail_continuation" in report
    del report

    dest.mkdir(parents=True, exist_ok=True)
    if any(dest.iterdir()):
        raise FileExistsError(f"Preparation needs an empty output directory: {dest}. "
                              "Use --stage render for a prepared export.")
    seed = dest/"initial_cache"
    receipt = dest/"prepare_receipt.json"
    temporary = receipt.with_suffix(".tmp")
    # Claim the empty destination before either builder creates its layers.
    # Their manifests and USD sublayers refer to their final absolute paths.
    seed.mkdir()
    try:
        if tail:
            warm = WORKSPACE/"evidence/video_export/kit_runtime/cache"
            if not warm.is_dir() or not any(p.is_file() for p in warm.rglob("*")):
                raise ValueError("Missing completed prefix renderer cache")
            shutil.copytree(warm,seed/"cache",symlinks=True)
        else:
            (seed/"cache").mkdir()
            if rsi_render:
                seed_rsi_shaders(seed/"cache")
        with continuation_loader(build_measured_replay) if continuation else nullcontext():
            replay = build_measured_replay.build_replay(src, dest/"replay")
        build(replay["output"], dest/"materials", keep_offscreen_background=True)
        runtime.seed(seed)
        temporary.write_text(json.dumps(preparation_receipt(src, dest, helpers), indent=2) + "\n")
        temporary.replace(receipt)
    except BaseException:
        if not receipt.exists():
            temporary.unlink(missing_ok=True)
            for created in (dest/"kit_runtime", dest/"materials", dest/"replay", seed):
                if created.is_dir():
                    shutil.rmtree(created)
        raise
    print(f"Prepared {replay['frame_count']} measured frames. Receipt saved to {receipt}", flush=True)


def render(src, dest, helpers, dry_run, *, tail=False, playback_speed=1, allow_micro_stall_ticks=0):
    receipt = dest/"prepare_receipt.json"
    if not receipt.is_file():
        raise ValueError(f"Run --stage prepare first. Missing {receipt}")
    if json.loads(receipt.read_bytes()) != preparation_receipt(src, dest, helpers):
        raise ValueError(f"Recording or prepared files differ from {receipt}")
    for path in (dest/"video", dest/"roof_cutaway.json", dest/"kit_runtime/renderer.lock"):
        if path.resolve() != path:
            raise ValueError(f"Render output must stay in the prepared directory: {path}")

    import render_style as style
    report = json.loads((src/"report.json").read_bytes())
    if report.get("r1pro_rsi"):
        seed_rsi_shaders(dest/"kit_runtime/cache")
    plans = style.navigation_plans(report)
    base = load("gate3_reference_renderer",REFERENCE/"renderer.py")
    load("native_viewport_capture",REFERENCE/"native_capture.py")
    load("frame_stream",REFERENCE/"frame_stream.py")
    if tail:
        from splice_tail_video import prefix_clock
        seed = report["tail_initialization"]
        prefix = WORKSPACE/"evidence/video_export/video"
        cut = prefix_clock(prefix/"rendered_frame_times.jsonl",seed["source_physics_step"])
        phase = cut["scheduled_simulation_time_seconds"] - cut["held_sample_time_seconds"]
        schedule = base.frame_schedule
        base.frame_schedule = lambda t,fps,speed,offset: schedule(t,fps,speed,phase)
        catalog_path = src/"source_snapshot/full_task_actions.json"
        if base.sha256(catalog_path)!=report["task_specification_sha256"]:
            raise ValueError("Tail action catalog changed")
        catalog = json.loads(catalog_path.read_bytes())
        base.validate_action_timeline = lambda r,m,c: timeline(r,m,catalog,tail=True, allow_micro_stall_ticks=allow_micro_stall_ticks)
    elif allow_micro_stall_ticks:
        base.validate_action_timeline = lambda r,m,c: timeline(r,m,c, allow_micro_stall_ticks=allow_micro_stall_ticks)
    else:
        base.validate_action_timeline = timeline
    base.camera_for_frame = style.camera
    def overlay(rgb,frame,elapsed,plan,terminal=False,previous_step=None):
        return style.draw(rgb,frame,plan["action_timeline"],plans,previous_step=previous_step)
    base.overlay = overlay
    roof_receipt = dest/"roof_cutaway.json"
    compose = reference_composition(roof_receipt)
    central = (report.get("pipergo2_native") or {}).get("mode") == "central_beams"
    base.composition_issue_inventory = lambda stage:composition(stage,compose,roof_receipt,central=central)
    inspect = base.inspect_inputs
    def inspect_local(options):
        source,manifest,built,plan,schedule = inspect(options)
        plan["tail_end"] = recorded_end(report)
        suffix = f"{playback_speed}x"
        plan.update(video_file=f"a42_tail119_zero_reverse_{suffix}.mp4" if tail else f"a42_single_robot_zero_reverse_{suffix}.mp4",hidden_presentation_prims=[ROOF,PARKED])
        if tail:
            plan.update(action_catalog_file=str(catalog_path),action_catalog_sha256=base.sha256(catalog_path),
                        source_seed_step=seed["source_physics_step"],prefix_seam_frame=cut["video_frame"],
                        video_start_offset_simulation_seconds=phase,
                        video_start_simulation_time_seconds=manifest["first_time_seconds"]+phase)
        plan["presentation_helpers"].update(helpers)
        for path in (Path(__file__),Path(style.__file__),Path(__file__).with_name("tail_routes.py"),style.ROUTES):
            plan["presentation_helpers"][str(path)] = base.sha256(path)
        return source,manifest,built,plan,schedule
    base.inspect_inputs = inspect_local
    options = json.loads((REFERENCE/"status.json").read_bytes())["command"][5:]
    options[options.index("--playback-speed")+1] = str(playback_speed)
    options[options.index("--material-dir")+1] = str(dest/"materials")
    sys.argv = [str(REFERENCE/"renderer.py"),str(dest/"replay"),str(dest/"video"),"--recording-dir",str(src),*options]
    if dry_run:
        sys.argv.append("--preflight")
    with continuation_loader(base) if "tail_continuation" in report else nullcontext():
        base.main()


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--enable-r1pro-rsi", action="store_true",help="Require a native R1Pro scheduling recording")
    parser.add_argument("--tail",action="store_true",help="Use the measured Action 119 continuation and the prefix CFR phase.")
    parser.add_argument("--tail-end", choices=TAIL_ENDS, help="Require this recorded Action 119 destination.")
    parser.add_argument("--playback-speed", type=int, choices=(1, 3), default=1, help="Direct measured replay speed multiplier (1 or 3)")
    parser.add_argument("--stage", choices=("all", "prepare", "render"), default="all")
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--dry-run", action="store_true",
                        help="Run the renderer's CPU preflight in place of RTX capture.")
    parser.add_argument("--allow-micro-stall-ticks", type=int, choices=(0, 1, 2), default=0)
    args = parser.parse_args()
    report = json.loads((args.source/"report.json").read_bytes())
    if args.enable_r1pro_rsi and not report.get("r1pro_rsi"):
        parser.error("Expected a native R1Pro scheduling recording")
    end = recorded_end(report, args.tail_end)
    if args.output is None:
        variant = "tail_end" in report.get("trajectory_revision",{})
        tail_dir = "video_export_tail119_"+end if variant else "video_export_tail119"
        args.output = WORKSPACE/"evidence"/(args.source.name+"_presentation" if report.get("r1pro_rsi") else tail_dir if args.tail else "video_export")
    del report
    src, dest = output_paths(args.source, args.output)
    protected = (WORKSPACE/"evidence"/name for name in ("G4_full_03","video_export","video_export_v2"))
    if args.tail and any(dest.is_relative_to(path) for path in protected):
        raise ValueError("Tail export requires its own output directory")
    if args.stage == "all":
        launcher = ["bash", str(Path(__file__).with_name("render_video.sh"))]
        paths = ["--source", str(src), "--output", str(dest), *(["--tail"] if args.tail else [])]
        if args.allow_micro_stall_ticks:
            paths += ["--allow-micro-stall-ticks", str(args.allow_micro_stall_ticks)]
        if args.enable_r1pro_rsi:
            paths.append("--enable-r1pro-rsi")
        if args.tail_end:
            paths += ["--tail-end",end]
        subprocess.run([*launcher, "--stage", "prepare", *paths], check=True)
        render_command = [*launcher, "--stage", "render", *paths]
        if args.playback_speed != 1:
            render_command += ["--playback-speed", str(args.playback_speed)]
        if args.dry_run:
            render_command.append("--dry-run")
        subprocess.run(render_command, check=True)
        return
    if args.stage == "prepare" and args.dry_run:
        parser.error("--dry-run applies to the render stage")

    sys.dont_write_bytecode = True
    helpers = reference_helpers()
    sys.path[:0] = [str(PROJECT/"scripts"), str(PROJECT), str(REFERENCE)]
    import render_runtime
    render_runtime.RUNTIME = dest/"kit_runtime"
    render_runtime.PROJECT = dest
    if args.stage == "prepare":
        prepare(src, dest, helpers, render_runtime, tail=args.tail, allow_micro_stall_ticks=args.allow_micro_stall_ticks)
    else:
        render(src, dest, helpers, args.dry_run, tail=args.tail, playback_speed=args.playback_speed,
               allow_micro_stall_ticks=args.allow_micro_stall_ticks)


if __name__=="__main__":
    main()
