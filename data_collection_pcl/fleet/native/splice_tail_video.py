"""Join the measured Action 118 prefix and the phase-aligned native 119–121 tail."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

from tail_routes import TAIL_ENDS, recorded_end

EVIDENCE = Path(__file__).resolve().parents[1]/"evidence"
PREFIX = EVIDENCE/"video_export/video/a42_single_robot_zero_reverse_1x.mp4"
FPS = 19


def rows(path):
    with path.open() as stream:
        for index,line in enumerate(stream):
            row = json.loads(line)
            if row["video_frame"]!=index or abs(row["video_time_seconds"]-index/FPS)>1e-7:
                raise ValueError("Frame map is off the 19 fps output clock")
            yield row


def prefix_clock(path, step):
    matches = [row for row in rows(path) if row["physics_step"]==step]
    if len(matches)!=1:
        raise ValueError(f"Expected one prefix frame for source physics step {step}")
    return matches[0]


def executable(name):
    command = shutil.which(name) or str(Path("/Embodied_AI/miniconda3/envs/fabrica/bin")/name)
    if not Path(command).is_file():
        raise FileNotFoundError(name)
    return command


def media(command, **kwargs):
    env = dict(os.environ)
    for name in ("LD_LIBRARY_PATH","LD_PRELOAD"):
        env.pop(name,None)
    return subprocess.run(command,check=True,env=env,**kwargs)


def probe(path):
    result = media([executable("ffprobe"),"-v","error","-select_streams","v:0","-count_frames",
                    "-show_entries","stream=codec_name,pix_fmt,width,height,avg_frame_rate,nb_frames,nb_read_frames",
                    "-of","json",str(path)],capture_output=True)
    stream, = json.loads(result.stdout)["streams"]
    if ((stream["codec_name"],stream["pix_fmt"],stream["width"],stream["height"],stream["avg_frame_rate"])
            != ("h264","yuv420p",960,544,"19/1") or stream["nb_frames"]!=stream["nb_read_frames"]):
        raise ValueError(f"Codec, dimensions, clock or decoded frame count mismatch in {path}")
    return int(stream["nb_read_frames"])


def digest(path):
    sha = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda:stream.read(1024*1024),b""):
            sha.update(block)
    return sha.hexdigest()


def rendered_video(path):
    manifest = json.loads((path.parent/"render_manifest.json").read_bytes())
    times = path.parent/"rendered_frame_times.jsonl"
    if (manifest["status"]!="rendered" or manifest["video_file"]!=path.name
            or digest(path)!=manifest["video_sha256"] or digest(times)!=manifest["rendered_frame_times_sha256"]
            or manifest["playback_speed"]!=1 or manifest["encoded_frame_count"]!=probe(path)):
        raise ValueError("Encoded video and render manifest disagree")
    return manifest,times


def join(prefix, tail, output, prefix_count, tail_count):
    """Keep the accepted seam frame once. Decode timestamps are reset on each cut."""
    expected = prefix_count + tail_count - 1
    if output.exists() or prefix_count<1 or tail_count<2:
        raise ValueError("A fresh destination and nonempty segments are required")
    output.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as folder:
        temp = Path(folder)/"complete.mp4"
        cut = (f"[0:v]trim=end_frame={prefix_count},setpts=PTS-STARTPTS[a];"
               "[1:v]trim=start_frame=1,setpts=PTS-STARTPTS[b];[a][b]concat=n=2:v=1:a=0[v]")
        media([executable("ffmpeg"),"-hide_banner","-loglevel","error","-nostdin","-i",str(prefix),
               "-i",str(tail),"-filter_complex",cut,"-map","[v]","-an","-r","19","-c:v","libx264",
               "-crf","20","-pix_fmt","yuv420p","-movflags","+faststart",str(temp)])
        if probe(temp)!=expected:
            raise ValueError("Joined video lost or duplicated frames")
        os.link(temp,output)
    return expected


def splice(prefix,tail,output,*,tail_end=None):
    protected = (EVIDENCE/name for name in ("G4_full_03","video_export","video_export_v2"))
    if any(output.resolve().is_relative_to(path) for path in protected):
        raise ValueError("Splice output must be separate from the verified source exports")
    prefix_info,prefix_times = rendered_video(prefix)
    tail_info,tail_times = rendered_video(tail)
    run = Path(tail_info["recording_dir"])
    report = json.loads((run/"report.json").read_bytes())
    end = recorded_end(report,tail_end)
    if tail_info.get("tail_end","clearing") != end:
        raise ValueError("Render manifest and recorded tail end differ")
    seed = report["tail_initialization"]
    if (not report["post_verification"]["passed"] or not seed["first_frame_verified"]
            or seed["source_frames_sha256"]!=prefix_info["recording_frames_sha256"]
            or Path(seed["source_directory"])!=Path(prefix_info["recording_dir"])
            or digest(run/"report.json")!=tail_info["source_report_sha256"]):
        raise ValueError("Rendered segments do not share the verified native seed")
    cut = prefix_clock(prefix_times, seed["source_physics_step"])
    frames = list(rows(tail_times))
    if (not frames or frames[0]["physics_step"]!=0 or len(frames)!=tail_info["encoded_frame_count"]
            or frames[0]["held_recorded_frame"]!=0):
        raise ValueError("Tail frame zero must match the measured prefix seed")
    start = frames[0]["held_sample_time_seconds"]
    phase = cut["scheduled_simulation_time_seconds"]-cut["held_sample_time_seconds"]
    previous = -1
    for i,frame in enumerate(frames):
        elapsed = frame["scheduled_simulation_time_seconds"]-start
        if (frame["physics_step"]<=previous or not math.isclose(elapsed,phase+i/FPS,abs_tol=1e-6)
                or abs(frame["physics_step"]/240-(frame["held_sample_time_seconds"]-start))>1e-4):
            raise ValueError("Tail samples do not continue the prefix presentation clock")
        previous = frame["physics_step"]
    count = join(prefix,tail,output,cut["video_frame"]+1,len(frames))
    return dict(output=str(output),tail_end=end,prefix_last_frame=cut["video_frame"],source_seed_step=seed["source_physics_step"],
                first_new_source_step=seed["source_physics_step"]+frames[1]["physics_step"],
                nb_frames=count,nb_read_frames=count)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prefix",type=Path,default=PREFIX)
    parser.add_argument("--tail-end",choices=TAIL_ENDS)
    parser.add_argument("--tail",type=Path)
    parser.add_argument("--output",type=Path)
    args = parser.parse_args()
    end = args.tail_end or "stay"
    if args.tail is not None and args.tail_end is None:
        manifest = json.loads((args.tail.parent/"render_manifest.json").read_bytes())
        end = manifest.get("tail_end","clearing")
        if end not in TAIL_ENDS:
            parser.error("Unknown tail end in render manifest")
    tail = args.tail or EVIDENCE/("video_export_tail119_"+end)/"video/a42_tail119_zero_reverse_1x.mp4"
    output = args.output or EVIDENCE/"video_export_v3"/("v3_"+end+".mp4")
    print(json.dumps(splice(args.prefix,tail,output,tail_end=end),indent=2))
