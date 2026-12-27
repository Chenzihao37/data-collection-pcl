"""Additional A42-008 checks, executed only inside the clean Isaac mount namespace."""
import json
import os
from pathlib import Path
import runpy
import sys

sdk = Path("/home/user/isaacsim-5.1.0")
port = Path("/home/user/work/_t1_assembly_porting_20261027")
project = port / "end_to_end/transport_working"
usd = next((sdk / "extscache").glob("omni.usd.libs-*"))
if not os.environ.get("PCL_PROBE_LIBS"):
    os.environ["PCL_PROBE_LIBS"] = "1"
    os.environ["LD_LIBRARY_PATH"] = ":".join(map(str, [
        usd / "bin", sdk / "kit", sdk / "kit/kernel/plugins", Path(sys.prefix) / "lib"]))
    os.execv(sys.executable, [sys.executable, "-B", __file__])
sys.path[:0] = list(map(str, [
    "/sim/src", usd, "/home/user/work/_reproduce_isaac601_20261014/deps",
    "/home/user/beam portable validation 20261026/deps", "/sim/local/baseline/runtime",
    "/sim/local/deps/site-packages", project, project / "integrations/a42"]))
sys.path.append("/home/user/work/PhyAgentOS")
import rollout.protocol
import rollout.zm_drive
import torch
import pipergo2_central_geometry as central
import r1pro_scene_geometry as r1
import pipergo2_scene_geometry as go2

report = json.loads(Path("preflight.json").read_text())
if not report["passed"] or sys.version_info[:2] != (3, 11):
    raise RuntimeError("A42 requires the certified assets and a Python 3.11 environment")
task = json.loads((port / "output/runs/M04_beam_75cm/migrated_configuration.json").read_text())
if task["type"] != "FactoryDualFrankaAssemblyTask" or not task["robots"] or not task["objects"]:
    raise RuntimeError("Missing factory station configuration")
beam = runpy.run_path(str(port / "beam_runtime/scripts/beam_assisted/run.py"))["verify_release"]()
weights = Path("/home/user/work/asserts/robots/aliengo/policy/move_by_speed/aliengo_loco_model_4000.pt")
if not weights.is_file() or not torch.cuda.is_available():
    raise RuntimeError("A42 needs the Aliengo locomotion checkpoint and CUDA")
r1.load_certificate()
go2.load_certificate()
central.load_certificate()
print(json.dumps(dict(
    isaac=report["isaac_version"], python=sys.version.split()[0],
    torch=torch.__version__, gpu=torch.cuda.get_device_name(0), rollout_import=True,
    original_sources=report["original_sources_checked"],
    runtime_files=report["runtime_files_checked"], data_files=report["data_files_checked"],
    station=task["type"], beam_assets=len(beam["assets"]), geometry=["gate1", "gate3", "r1pro", "pipergo2", "central"])))
