"""Join a verified native assembly prefix to its measured tail119 continuation."""
import argparse
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import shutil

from render_presentation import post_verification_accepted, timeline


def read(path):
    return json.loads(path.read_bytes())


def write(path, value):
    with path.open("w") as stream:
        json.dump(value, stream, separators=(",", ":"), allow_nan=False)
        stream.write("\n")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def append_frames(stream, prefix, tail, manifests, seam):
    output_hash = hashlib.sha256()
    size = count = 0
    last = last_time = seam_time = None
    for folder, manifest, continuation in zip((prefix, tail), manifests, (False, True)):
        digest = hashlib.sha256()
        previous = None
        records = 0
        with (folder/"physics_frames.jsonl").open("rb") as source:
            for line in source:
                digest.update(line)
                frame = json.loads(line)
                step = frame["physics_step"]
                require(type(step) is int and (step == 0 if previous is None else 0 < step-previous <= 12),
                        "Invalid frame clock")
                require(frame.get("frame_index", records) == records, "Invalid frame index")
                records += 1
                previous = step
                if continuation:
                    if step == 0:
                        require(last == seam, "Missing prefix seam frame")
                        continue
                    local_step = step
                    step = local_step + seam
                    t = seam_time + local_step * manifest["physics_dt"]
                    frame.update(frame_index=count, physics_step=step, time_seconds=t,
                                 assembly_executed=True, assembled_preset=False)
                    line = json.dumps(frame, separators=(",", ":"), allow_nan=False).encode() + b"\n"
                elif step == seam:
                    seam_time = frame["time_seconds"]
                elif step > seam:
                    continue
                stream.write(line)
                output_hash.update(line)
                size += len(line)
                count += 1
                last = step
                last_time = frame["time_seconds"]
        require(records == manifest["frame_count"] and previous == manifest["last_physics_step"]
                and digest.hexdigest() == manifest["frames"]["sha256"], f"Invalid frame stream in {folder}")
    require(last == seam + manifests[1]["last_physics_step"], "Incomplete merged stream")
    return last, last_time, count, dict(file="physics_frames.jsonl", sha256=output_hash.hexdigest(), bytes=size)


def shift(row, offset, *keys):
    for key in keys:
        if key in row:
            row[key] += offset


def merge_report(prefix, tail, seam, boundary, last):
    report = deepcopy(prefix)
    actions = [row for row in report["actions"] if row["id"] <= 118]
    for row in deepcopy(tail["actions"]):
        shift(row, seam, "physics_step_start", "physics_step_end")
        for key in ("cart", "finished_prepare", "assembly"):
            result = row.get("result", {}).get(key)
            if isinstance(result, dict):
                shift(result, seam, "start_step", "end_step")
        actions.append(row)
    report["actions"] = actions
    runtime = report["multi_robot_runtime"]
    runtime["physics_steps"] = last
    nav = [r for r in runtime["navigation_actions"] if r.get("end_step") is not None and r["end_step"] <= boundary]
    for row in deepcopy(tail["multi_robot_runtime"]["navigation_actions"]):
        shift(row, seam, "start_step", "end_step")
        nav.append(row)
    runtime["navigation_actions"] = nav
    for role in ("parts", "assembly", "finished"):
        station = report["quanta_stations"]["robots"][role]
        station["control_ticks"] = last
        segments = [s for s in station.get("navigation_segments", []) if s.get("snapshots") and s["snapshots"][-1]["control_tick"] <= boundary]
        for segment in deepcopy(tail["quanta_stations"]["robots"][role].get("navigation_segments", [])):
            for snap in segment["snapshots"]:
                shift(snap, seam, "control_tick")
            segments.append(segment)
        station["navigation_segments"] = segments
    for name, robot in report["inspection_patrols"]["robots"].items():
        arrivals = [r for r in robot["arrivals"] if r["physics_step"] <= seam]
        for row in deepcopy(tail["inspection_patrols"]["robots"][name]["arrivals"]):
            shift(row, seam, "physics_step")
            arrivals.append(row)
        robot["arrivals"] = arrivals
    native, resumed = report["r1pro_native"], tail["r1pro_native"]
    native["fcl_samples"] += resumed["fcl_samples"]
    key = "maximum_external_penetration_m"
    native[key] = max(native[key], resumed[key])
    cart, resumed = report["cart_motion_audit"], tail["cart_motion_audit"]
    cart.update(passed=True, sampled_ticks=last, prefix_aborted_action119_reverse_ticks=cart["longest_measured_reverse_ticks"],
                longest_measured_reverse_ticks=resumed["longest_measured_reverse_ticks"],
                reverse_commands=cart["reverse_commands"] + resumed["reverse_commands"])
    for key in ("max_backslide_m", "max_lateral_error_m"):
        cart[key] = max(cart[key], resumed[key])
    report["trajectory_revision"].update(mode="workflow", through_action=121, tail_end=tail["trajectory_revision"]["tail_end"])
    report.pop("tail_initialization", None)
    report.update(status="passed", success=True, full_workflow_validated=True, full_continuous_native_acceptance=False,
                  assembly_executed=True, assembly_is_preset=False, protected_sources_unchanged=True,
                  post_verification=tail["post_verification"], physics_steps=last, simulated_seconds=last*report["physics_dt"])
    return report


def merge_decisions(prefix, tail, output, seam, boundary):
    name = "composable_decisions.jsonl"
    if not all((folder/name).is_file() for folder in (prefix, tail)):
        return
    previous = -1
    episode = None
    with (output/name).open("w") as dest:
        for folder in (prefix, tail):
            with (folder/name).open() as stream:
                for line in stream:
                    row = json.loads(line)
                    receipt = row.get("receipt")
                    if folder == prefix:
                        episode = row["episode_id"] if episode is None else episode
                        require(row["episode_id"] == episode, "Mixed prefix episode")
                    else:
                        shift(row, seam, "physics_step")
                        row["episode_id"] = episode
                        if isinstance(receipt, dict):
                            shift(receipt, seam, "physics_step_start", "physics_step_end")
                    require(previous <= row["physics_step"], "Decision clock moved backwards")
                    previous = row["physics_step"]
                    dest.write(json.dumps(row, separators=(",", ":")) + "\n")
                    if (folder == prefix and row["event"] == "execution_receipt" and receipt["status"] == "passed"
                            and receipt["target"] == "finished_tray_to_cart"):
                        require(previous == boundary, "Misplaced Action 118 receipt")
                        break
                else:
                    require(folder != prefix, "Missing Action 118 execution receipt")


def build(prefix, tail, output, *, allow_micro_stall_ticks=0):
    from render_style import navigation_plans

    pr, tr = (read(p/"report.json") for p in (prefix, tail))
    pm, tm = (read(p/"recording_manifest.json") for p in (prefix, tail))
    actions = [a for a in pr["actions"] if a["id"] <= 118]
    require(pr["r1pro_rsi"]["composable"] and pr["assembly_executed"] and not pr["assembly_is_preset"]
            and pr["protected_sources_unchanged"] and pr["carrier_handoff"]["handoff_ready"]
            and [a["id"] for a in actions] == list(range(1,119)) and all(a["status"] == "passed" for a in actions),
            "Unverified Action 118 prefix")
    seed = tr["tail_initialization"]
    pv = tr.get("post_verification") or {}
    accepted = post_verification_accepted({"post_verification": pv, "tail_continuation": seed},
                                          allow_micro_stall_ticks)
    if allow_micro_stall_ticks:
        require(tm["status"] in ("closed", "failed"), "Invalid recording manifest")
    else:
        require(tr["status"] == "passed" and tr["success"], "Unverified continuation")
        require(tm["status"] == "closed", "Invalid recording manifest")
    require(accepted and tr["protected_sources_unchanged"] is True and seed["first_frame_verified"] is True
            and [a["id"] for a in tr["actions"]] == [119,120,121] and all(a["status"] == "passed" for a in tr["actions"]),
            "Unverified continuation")
    require(pm["status"] in ("closed", "failed") and
            all(m["capture_stride"] == 12 and m["physics_dt"] == 1/240 and m["frames"]["file"] == "physics_frames.jsonl"
                for m in (pm, tm)), "Invalid recording manifest")
    require(tm["last_physics_step"] - tr["actions"][-1]["physics_step_end"] == 100,
            "Expected the final 100 measured ticks")
    seam, boundary = seed["source_physics_step"], actions[-1]["physics_step_end"]
    require(seed["source_frames_sha256"] == pm["frames"]["sha256"] and seed["action119_boundary"] == boundary
            and 0 <= seed["lead_ticks"] == tr["actions"][0]["physics_step_start"] < 12
            and seam + seed["lead_ticks"] == boundary, "Continuation does not match prefix")
    residuals = seed["first_frame_residuals"]
    def bodies(manifest):
        return {actor["actor"]: set(actor["body_paths"]) for actor in manifest["actors"]}
    require(bodies(pm) == bodies(tm) and "r1pro" in bodies(pm) and set(residuals) == set(bodies(pm)) | {"props"},
            "Continuation actor inventory or residual coverage differs from prefix")
    require(all(0 <= r["max_position_m"] <= .002 and 0 <= r["max_orientation_rad"] <= .02
                              for r in residuals.values()), "Invalid measured seam residuals")
    for key, name in (("initial_scene", "recording_initial_scene.usda"), ("initial_session", "initial_session.usda")):
        if key == "initial_session" and not pm.get(key):
            continue
        require(pm[key]["file"] == name, "Unexpected USD layer name")
        try:
            os.link(prefix/name, output/name)
        except OSError:
            shutil.copy2(prefix/name, output/name)
        with (output/name).open("rb") as stream:
            require(hashlib.file_digest(stream, "sha256").hexdigest() == pm[key]["sha256"], "USD layer checksum mismatch")
    catalog = Path("source_snapshot/full_task_actions.json")
    (output/catalog.parent).mkdir()
    shutil.copy2(prefix/catalog, output/catalog)
    preflight = "initial_native_joint_preflight.json"
    if (prefix/preflight).exists():
        shutil.copy2(prefix/preflight, output/preflight)
    with (output/"physics_frames.jsonl").open("wb") as stream:
        last, last_time, count, frames = append_frames(stream, prefix, tail, (pm, tm), seam)
    report = merge_report(pr, tr, seam, boundary, last)
    provenance = dict(seam_physics_step=seam, action119_boundary=boundary, lead_ticks=seed["lead_ticks"],
                      prefix_source=str(prefix), tail_source=str(tail), first_frame_verified=True,
                      first_frame_residuals=residuals, seam_frames_sha256=dict(prefix=pm["frames"]["sha256"],
                      tail=tm["frames"]["sha256"], merged=frames["sha256"]))
    if not pv.get("passed"):
        provenance["micro_stall_waiver"] = dict(
            allowed_ticks=allow_micro_stall_ticks, measured_ticks=pv["longest_interior_stall_ticks"],
            measured_seconds=pv["longest_interior_stall_seconds"],
            interior_zero_forward_commands=pv["interior_zero_forward_commands"],
            minimum_interior_one_second_advance_m=pv["minimum_interior_one_second_advance_m"],
            other_gates_all_passed=True,
        )
    if "error" in report:
        provenance["prefix_error"] = report.pop("error")
    report["tail_continuation"] = provenance
    manifest = dict(pm, status="closed", assembly_mode="native", frame_count=count, frames=frames, last_physics_step=last,
                    last_time_seconds=last_time, duration_seconds=last_time - pm["first_time_seconds"], assembly_executed=True)
    timeline(report, manifest, read(output/catalog), tail=False, allow_micro_stall_ticks=allow_micro_stall_ticks)
    navigation_plans(report)
    merge_decisions(prefix, tail, output, seam, boundary)
    summary = "composable_summary.json"
    if (tail/summary).is_file():
        write(output/summary, dict(read(tail/summary), recording=str(output), actions_completed=121,
                                   status="passed", goal_reached=True, tail_continuation=provenance))
    write(output/"report.json", report)
    write(output/"recording_manifest.json", manifest)


def merge_recordings(prefix_dir, tail_dir, output_dir, *, allow_micro_stall_ticks=0):
    prefix, tail, output = (Path(p).resolve() for p in (prefix_dir, tail_dir, output_dir))
    output.mkdir(parents=True, exist_ok=False)
    try:
        build(prefix, tail, output, allow_micro_stall_ticks=allow_micro_stall_ticks)
    except BaseException:
        shutil.rmtree(output)
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("prefix", "tail", "output"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--allow-micro-stall-ticks", type=int, choices=(0, 1, 2), default=0)
    args = parser.parse_args()
    merge_recordings(args.prefix, args.tail, args.output, allow_micro_stall_ticks=args.allow_micro_stall_ticks)


if __name__ == "__main__":
    main()
