# Data Collection-PCL standalone robot tools

English | [简体中文](README_zh.md)

The managed Skill packages these adapters alongside scene generation, robot
manipulation, measured video export, and a Franka learning workflow. See the
[capabilities and validation summary](skill_bundle/RESULTS_zh.md) and the
[build and registration guide](skill_bundle/PUBLISHING_zh.md).
The remainder of this page covers the original 0.3.0 adapter interface.
For these standalone commands, add `example/data-collection-pcl` to `PYTHONPATH`
from the repository root.

This self-contained module adds an A42 integration without editing Core, the
original robot controllers, models, or simulator installation. External resources
are linked under ignored `local/deps/`; outputs are linked to a directory outside
the repository. Git and the code-only archive contain no assets or local settings.

## Scope and execution

The current chain is the unchanged Core `ForgeToolClient` → loopback development
HTTP adapter → original controller → native Isaac Sim. Nine independent profiles are available (see the matrix below). It is **not the
official Forge Gateway or a Dora Endpoint Wire provider**, and is not yet a managed
`paos skill start` bundle. Integrating a version-matched Gateway/Dora provider and
packaging a locked Skill is a subsequent step. Full assembly, contact-force grasp
validation, AgentTask verification, GUI and video export are not implemented.

| Tool | Semantics | Arguments |
| --- | --- | --- |
| `a42.get_state` | Query | `{}` |
| `a42.cart.move_forward` | Action | `{"distance_m": 0.25}`, allowed range 0.05–0.5 m |
| `a42.cart.goto_xy` | Action | `{"x_m": 0.2, "y_m": 0.0}`, target 0.05–0.5 m from the measured position |
| `a42.quanta.pick_tray` | Action | `{"lift_m": 0.08}`, allowed range 0.04–0.10 m |
| `a42.quanta.place_tray` | Action | `{}`, return/release at the initial fixture pose |

Only the chosen profile's actions and the shared state query are exposed. Cart
and Quanta are not controlled concurrently by these isolated profiles.

Positions are in world-frame meters, Z up; heading is radians, state quaternion
is wxyz. Forward follows the measured heading. The original LineTracker, wheel
mapping, posture guards, 15 mm default cross-track and 20 mm final position gates
remain intact. One action owns the cart. Only the main thread accesses physics;
HTTP threads enqueue, cancel, or read cached measurements. Physics is paused
between actions. Cancellation/deadline issues zero wheel targets and requires a
measured stop; an unconfirmed stop is `unknown` and blocks further motion.

In the `cart` profile, the factory snapshot is composed into an unsaved session. Other mobile
actors, assembly objects and old graphs are disabled for this cart-only test;
static factory colliders remain. No runtime root pose/velocity or joint-position
writes are used. This does not certify a complete collision-free route.
Initial cart placement is the original isolated-regression south-staging fixture:
`[1.48, -4.45, 0.081572]` m, yaw π/2, explicitly configurable locally. It is set only
during controller initialization. Snapshot articulation-root transforms are not
treated as measured base poses. Readiness requires a measured stationary state.

## Configure and run

Run from the Core repository root. Each dependency argument points at an existing
directory on the local machine. `configure` refuses to overwrite `local/`.

```bash
python3 -B -m data_collection_pcl configure \
  --project /path/to/transport_working \
  --source-root /path/to/original/work \
  --recording /path/to/F19_continuous15_01 \
  --isaacsim /path/to/isaacsim-5.1.0 \
  --python-env /path/to/isaac-python-env \
  --output /path/outside/repository/a42_runs
python3 -B -m data_collection_pcl check

python3 -m venv example/data-collection-pcl/data_collection_pcl/local/core_env
example/data-collection-pcl/data_collection_pcl/local/core_env/bin/python -m pip install -e .

bash example/data-collection-pcl/data_collection_pcl/run.sh serve \
  --run-name cart_demo_01 --max-runtime-seconds 1800
```

The linked source root must contain the original `PhyAgentOS/rollout/zm_drive.py`
and cart asset layout. The project must contain `native_navigation.py` and its
unchanged dependencies. Snapshot manifest hashes and asset references are checked.
Existing absolute USD references must still resolve; linking only the two snapshot
entry layers does not relocate all their references. A `/dev/shm` recording is
temporary and must be restored after reboot.

After the service reports `status=ready` (or `/health` returns `data.ready=true`),
use a second terminal, with the separate Core environment:

```bash
example/data-collection-pcl/data_collection_pcl/local/core_env/bin/python -B \
  -m data_collection_pcl demo --distance 0.25 \
  --output /path/outside/repository/a42_runs/cart_demo_01/client_demo.json
```

Every server run needs a fresh name. Ctrl+C/SIGTERM requests cancellation and
measured stop before shutdown. The API binds IPv4 loopback only. Core dependencies
are installed separately so that the Isaac Python environment remains unchanged.

## API and records

Discovery/context use `/tools`, `/tools/{id}`, `/tools/{id}/context`. Actions use
`POST /tools/{id}:invoke`; status/result/cancel use `/invocations/{id}`,
`/invocations/{id}/result`, `/invocations/{id}/cancel`. Query uses
`POST /tools/a42.cart/get_state:invoke`.

Action admission persists/fsyncs intent before execution and returns 202 plus
invocation/attempt IDs. A nonempty caller ID is required: identical retries return
the original invocation; changed requests with the same ID get 409. Concurrent cart
actions get 409. Cancellation admission explicitly reports `stopped=false`; inspect
the terminal result. Unfinished records found on restart become `unknown`, never
replayed. A fresh physical-world startup creates a fresh run/identity namespace.

Outputs: `launch.json`, `invocations.json`, `backend.json`, and measured
`cart_measurements.jsonl`. Normal shutdown rechecks hashes of the original control
files, asset entry and composed USD layers. No visual demonstration is produced.

## Tests and packaging

```bash
example/data-collection-pcl/data_collection_pcl/local/core_env/bin/python -B -m unittest \
  data_collection_pcl.tests.test_runtime -v
python3 -B -m data_collection_pcl package \
  --output /path/outside/repository/a42-paos-integration-0.3.0.tar.gz
```

Tests cover exclusivity, idempotency, cancellation, deadlines, controller failures,
unknown physical state, restart reconciliation, archive exclusions and the actual
Core client over loopback HTTP. Fake plants exist only in tests; production always
starts the native backend. These tests do not replace native motion acceptance.
The archive contains this module, tests and documentation; it never follows local
dependency links. Extract it under `example/data-collection-pcl/data_collection_pcl` in another checkout
and configure that machine's links again. The parent `integrations/__init__.py` is
also needed when packaging the integration into a Python distribution.
The archive includes a per-file SHA256 manifest. Development links are not formal
Skill `required_assets`; a future Skill must declare external environment resources
in accordance with the installer's containment rules.

For explicit native acceptance against the ready server (physically moves the cart):

```bash
example/data-collection-pcl/data_collection_pcl/local/core_env/bin/python -B \
  -m data_collection_pcl.tests.accept_native \
  --output /path/outside/repository/a42_runs/cart_demo_01/native_acceptance.json
```

This checks forward motion, world-coordinate motion, no extra physics on identical
retries, exclusive admission, cancellation while moving, and measured stop after a
deadline.

## Quanta pick/place profile (0.2.0)

This profile loads the linked, SHA-pinned `candidate_quanta_atomic.py` and
`quanta_ex001_candidate.usdc` without editing either. Original IK, joint limits,
effort caps, gripper coupling, chassis guards, 15 mm pickup alignment and 18 mm /
0.12 rad placement gates are preserved. A local subclass applies the previously
bounded clear-rack lift/shape/approach sequence. A single main thread advances the
240 Hz world and payload synchronization.

The declared fixture is an **empty 750×625×12 mm tray**, not the complete five-part
A42 carrier. Initial robot position is `[2.15, -2.1, 0.015]` m; tray position is
`[3.4, -2.1, 0.75]` m; both headings are zero. The tray board retains collision and
is explicitly kinematic. It follows measured hand TCPs while held, not planned IK
targets. This does not validate contact grasp or payload dynamics. Placement uses
the measured initial fixture pose, rejects arbitrary pose input and never snaps
the tray to a target.

```bash
python3 -B -m data_collection_pcl configure-quanta \
  --candidate /path/to/quanta_cad_candidate
python3 -B -m data_collection_pcl check --backend quanta
bash example/data-collection-pcl/data_collection_pcl/run.sh serve --backend quanta \
  --run-name quanta_demo_01 --max-runtime-seconds 1800
```

After readiness, use the original Core client in another terminal:

```bash
example/data-collection-pcl/data_collection_pcl/local/core_env/bin/python -B \
  -m data_collection_pcl.tests.accept_quanta \
  --output /path/outside/repository/a42_runs/quanta_demo_01/native_acceptance.json
```

This explicitly submits pickup/lift and return/release, checks measured errors,
deduplication, and rejects empty-hand placement or duplicate holding pickup (409,
without stepping physics). Optional `--interrupt-place` performs another pickup
and cancels placement while holding the tray. Actual attachment custody is
retained; measured stopping and `has_tray/tray_owner/recovery_required` are checked.
Failure, cancellation or timeout after entering manipulation blocks further motion
pending inspection; there is no automatic release, retry or continuation. Inspect
and close the service before starting a fresh named world. Cancellation before
execution does not change custody.

Additional outputs are `quanta_measurements.jsonl` and `source_calls.jsonl`.
Normal shutdown rechecks source/model/layer hashes. Non-physics tests for both
profiles are:

```bash
example/data-collection-pcl/data_collection_pcl/local/core_env/bin/python -B -m unittest \
  data_collection_pcl.tests.test_runtime \
  data_collection_pcl.tests.test_quanta -v
```


## Additional standalone profiles (0.3.0)

| Backend | Actions | Actual execution |
| --- | --- | --- |
| `franka` | `move_joints`, `move_eef`, `set_gripper`, `home` | True Panda asset, native SDK RMPflow and physical joint drives |
| `ur5e` | same, six arm joints | Original UR5e/Robotiq definitions, physical drives |
| `aliengo`, `pipergo2` | `move_forward`, `turn`, `stand` | Original pretrained locomotion policies; no training |
| `g1` | `move_forward`, `stand` | Original ONNX policy; turn did not converge and is not exposed |
| `r1pro` | `move_forward`, `turn`, `move_eef`, `set_gripper` | Original OG controller; select `arm=left/right` for arm actions |
| `drone_demo` | `move_relative` | **Kinematic presentation only, no validated flight dynamics** |

Together with `cart` and `quanta`, these are nine independently selected profiles.
A42's old `franka_left/right` actor names actually refer to `UR5eRobot`; they are
not Panda robots. Arm tools do not certify object grasping, insertion or assembly.
PiperGo2 exposes existing legged demonstrations, not unverified Piper grasping.
Legacy hardware interfaces and unused vendor classes are not runnable local demos.

```bash
python3 -B -m data_collection_pcl configure-legacy \
  --runtime /path/to/existing/_reproduce_isaac601_20261014 \
  --og-python-env /path/to/existing/og51
python3 -B -m data_collection_pcl inventory
bash example/data-collection-pcl/data_collection_pcl/run.sh serve --backend ur5e \
  --run-name ur5e_demo_01 --max-runtime-seconds 1800
# After ready, in a second terminal:
example/data-collection-pcl/data_collection_pcl/local/core_env/bin/python -B \
  -m data_collection_pcl.tests.accept_profile --profile ur5e \
  --output /path/outside/repository/a42_runs/ur5e_demo_01/native_acceptance.json
```

Replace both profile names to run another new backend; use a fresh run name.
`inventory` only validates input availability, not physical execution. R1Pro uses
the linked OG environment; G1 uses the native Python 3.11 ONNX Runtime before
legacy dependencies (the old directory also contains incompatible 3.12 binaries).
Each standalone backend creates its own isolated floor/workbench. Only one profile
uses the default port; concurrent instances require separate local configurations.

Arm deltas use `delta_rad` (7 Panda / 6 UR5e values, ±0.15 rad each). EEF translations
use world-frame `dx_m/dy_m/dz_m`, 5–50 mm norm, preserving commanded orientation.
`set_gripper` accepts boolean `opened`; R1Pro arm tools additionally require `arm`.
R1Pro gripper results certify command execution, not object custody. Its stop gate
measures base velocity and both arms’ joint speeds; measured gripper positions are
returned without claiming object custody. The complete strict schemas are exposed by `/tools`.

Legged control runs at 200 Hz; original policy decimation is preserved (50 Hz for
all three policies). After 200 warmup ticks, a minimum standing-height check establishes
a measured reference. Runtime guards use 70% of that reference and up-dot >= 0.6,
rather than treating spawn/drop height as standing height. Stops keep balance active.
UR5e uses 240 Hz physics, 32/8 solver iterations and explicit passive-joint damping
for Robotiq stability. UR5e EEF moves use an integration-owned measured PhysX
Jacobian servo with the original drives and limits; the original RMP attraction
did not meet the 5 mm gate. Mount/gain adaptations affect memory only; source USDs are
never saved. Runtime robot state writes remain zero; drone presentation is the
explicit exception. New profile traces are written to `measurements.jsonl`.

See [the Chinese operator guide](README_zh.md) for the full robot matrix, local paths,
action examples and capability limits. All backends remain local Core HTTP adapters;
none are claimed as registered managed Dora Skills.

[Native acceptance evidence / 原生验收记录](VALIDATION.md)
