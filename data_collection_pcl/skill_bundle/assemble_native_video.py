"""Assemble all robot videos with transport chapters and no visual overlays."""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

from render_native_actions import FPS
from render_native_quanta import FFMPEG, read, sha256

ROBOTS = {
    "cart": "小车", "quanta": "量子一号", "franka": "Franka", "ur5e": "UR5e",
    "aliengo": "Aliengo", "g1": "G1", "pipergo2": "PiperGo2", "r1pro": "R1Pro",
    "drone_demo": "无人机",
}
OPERATIONS = {
    "move_forward": "直行", "goto_xy": "到点", "pick_tray": "取盘", "place_tray": "放盘",
    "move_joints": "关节位移", "move_eef": "末端位移", "home": "回初始姿态",
    "stand": "站稳", "turn": "转向", "move_relative": "运动学相对位移", "pick_place": "接触取放",
}
EXPECTED_CHAPTERS = (2, 2, 5, 5, 3, 2, 3, 8, 1)


def title(profile, chapter):
    action = chapter["tool"].rsplit(".", 1)[-1]
    parameters = chapter["arguments"]
    hand = {"left": "左手", "right": "右手"}.get(parameters.get("arm"), "")
    if action == "set_gripper":
        name = "夹爪打开" if parameters["opened"] else "夹爪闭合"
    else:
        name = OPERATIONS[action]
    return " · ".join((ROBOTS[profile], hand + name))


def assemble(folder, pick_place=(), *, g1_segments=1):
    files = []
    chapters = []
    total = 0
    entries = []
    for profile, expected in zip(ROBOTS, EXPECTED_CHAPTERS, strict=True):
        if profile == "g1":
            expected = 1 + g1_segments
        entries.append((profile, profile, expected))
        if profile in pick_place:
            entries.append((profile, f"{profile}-pick-place", 2 if profile == "r1pro" else 1))
    for profile, directory, expected in entries:
        report = read(folder / directory / "video.json")
        video = Path(report["video"])
        if report["fps"] != FPS or report["on_frame_text"] or sha256(video) != report["sha256"]:
            raise ValueError(f"Video specification mismatch for {profile}")
        if len(report["chapters"]) != expected:
            raise ValueError(f"Missing action footage for {profile}")
        files.append(video)
        for chapter in report["chapters"]:
            chapters.append({
                **chapter,
                "title": title(profile, chapter),
                "start_seconds": (total + chapter["start_frame"]) / FPS,
                "end_seconds": (total + chapter["end_frame"]) / FPS,
                "start_frame": total + chapter["start_frame"],
                "end_frame": total + chapter["end_frame"],
                "profile": profile,
            })
        total += report["frames"]

    playlist = folder / "clips.ffconcat"
    lines = ["ffconcat version 1.0"]
    for file in files:
        escaped = str(file).replace("'", "'\\''")
        lines.append(f"file '{escaped}'")
    playlist.write_text("\n".join(lines) + "\n")
    metadata = folder / "chapters.ffmetadata"
    lines = [";FFMETADATA1", "title=鹏城 A42 · PhyAgentOS 原生动作合集"]
    for chapter in chapters:
        lines.extend(["[CHAPTER]", f"TIMEBASE=1/{FPS}", f"START={chapter['start_frame']}",
                      f"END={chapter['end_frame']}", f"title={chapter['title']}"])
    metadata.write_text("\n".join(lines) + "\n")
    video = folder / "phyagentos_all_native_actions.mp4"
    subprocess.run([str(FFMPEG), "-hide_banner", "-loglevel", "error", "-n", "-f", "concat", "-safe", "0",
                    "-i", str(playlist), "-f", "ffmetadata", "-i", str(metadata), "-map", "0:v:0",
                    "-map_metadata", "1", "-map_chapters", "1", "-c", "copy", "-movflags", "+faststart",
                    str(video)], check=True)
    subprocess.run([str(FFMPEG), "-v", "error", "-xerror", "-i", str(video), "-f", "null", "-"], check=True)
    report = dict(video=str(video), sha256=sha256(video), frames=total, fps=FPS,
                  duration_seconds=total / FPS, clips=[str(file) for file in files], chapters=chapters,
                  overlay_text=False, flight_dynamics_validated=False)
    (folder / "manifest.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    print(video)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--videos", type=Path, required=True)
    parser.add_argument("--pick-place", nargs="*", choices=tuple(ROBOTS), default=())
    parser.add_argument("--g1-segments", type=int, choices=(1, 2), default=1)
    args = parser.parse_args()
    assemble(args.videos, args.pick_place, g1_segments=args.g1_segments)
