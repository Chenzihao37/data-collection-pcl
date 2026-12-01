# Data Collection-PCL managed Skill

See the [capabilities and validation summary](RESULTS_zh.md) and
[build and registration guide](PUBLISHING_zh.md) for the current Skill.

English | [简体中文](README_zh.md)

`data-collection-pcl` is an installable manifest-v2 Skill managed by the unchanged
PhyAgentOS Core. It uses real Dora 0.4.1, the pinned official Forge Gateway
source, and a PCL robot Endpoint provider. Core, robot controllers, models, and the
running video exporter are not edited.

The original 0.4.0 validation covered official packaging, Skill installation, two Node
archive installations and SHA256 checks, nine CPU demo lifecycle runs, 69
successful actions, one cancellation, and 20 consecutive Quanta pick/place
cycles. Six provider tests and the existing 23 adapter regressions passed.
The native admission hook was tested rejecting startup during the video export.

These results validate the managed execution chain with a CPU kinematic plant.
No new native Isaac run was launched during the export. Earlier 0.3.0 native
evidence remains separate. Contact grasping, full factory coordination and an
AgentTask verdict are outside this acceptance scope.

## Robot Nodes, Endpoints and Tools in 0.4.0

| Item | Implementation |
| --- | --- |
| Production Dora Nodes | The shared `gateway` and `pcl_robot_provider` for robot-only profiles |
| Auxiliary process | One private execution service per active profile; CPU plant or the existing native adapter |
| Tool support | Gateway and Endpoint provider; Query and Action |
| Endpoint count | One active `a42.<robot>` per profile; nine selectable logical IDs; Gateway has zero business Endpoints |
| Operations | `get_state` Query plus the selected robot's actions, listed below |
| Public HTTP | Official Gateway at `127.0.0.1:19143`: `/tools`, `/invocations`; provider has no HTTP listener |
| Private HTTP | Execution service at `127.0.0.1:19144`; not an Agent entrypoint |
| Unique Tool IDs | 26 across all branches; only the active profile's subset is published |

| Robot | Action operations | Tools/operations including state |
| --- | --- | --- |
| cart | move_forward, goto_xy | 3 |
| quanta | pick_tray, place_tray | 3 |
| franka / ur5e | move_joints, move_eef, set_gripper, home | 5 each |
| aliengo / pipergo2 | stand, move_forward, turn | 4 each |
| g1 | stand, move_forward | 3 |
| r1pro | move_forward, turn, move_eef, set_gripper | 5 |
| drone_demo | move_relative | 2 |

Bindings: `a42.<robot>.<operation>` → `a42.<robot>` / operation → `pcl_robot_provider`.
`a42.get_state` binds to the selected robot's Endpoint / `get_state`.
The transport is real `forge.tool.endpoint/v1alpha1` in Arrow ToolMessage.
Both Dora control-message inputs explicitly use queue capacity 256 to retain
invocation, acknowledgement, event, status and result ordering.

Action lifecycle is start/cancel/status/result. The existing adapter still
excludes simultaneous actions on one robot, including different operations.
Cancellation acknowledgement does not prove stop; inspect the terminal result
and `stopped`. A lost private admission response latches an unknown outcome,
blocks subsequent motion and is never blindly retried. Inputs retain the
original strict schemas and m/rad units; inspect each live ToolSpec.

## Demo and operation

Local artifacts are under `/path/to/demo-output/`:

- `demo/index.html`: demo page, video and terminal action list.
- `demo/pengcheng_a42_managed_skill_demo.mp4`: 37.2-second schematic recording of
  31 representative operations using actual CPU-demo state logs.
- `evidence/managed_skill_acceptance.json`: all nine profiles, 69 successful
  actions and actual managed Runtime states.
- `evidence/managed_skill_acceptance.log`: unchanged paos CLI output.

The schematic is not an Isaac video. No LLM or API key is needed.

```bash
CODE=/path/to/data-collection-pcl/data_collection_pcl/skill_bundle
CORE_PYTHON=/path/to/core-env/bin/python
bash "$CODE/paos.sh" skill list
bash "$CODE/paos.sh" skill start data-collection-pcl --profile demo-cart
bash "$CODE/paos.sh" skill status data-collection-pcl
bash "$CODE/paos.sh" skill stop data-collection-pcl
"$CORE_PYTHON" -B "$CODE/demo.py" --profiles cart quanta \
  --output /path/to/demo-output/evidence/my_demo.json
```

The wrapper selects an isolated Core instance without changing the personal
default configuration. `demo.py` uses the unchanged `ForgeToolClient`; it starts
and stops real managed profiles. Omit `--profiles` for all nine and add
`--quanta-cycles 20` to repeat this acceptance. Always use a fresh output file.

## Reproducible build and installation

Ignored `local/` links to external environments, downloads, build output,
installed state and evidence. Git contains code only. Skill archives contain no
simulator, robot model, weights or recording assets. Node archives are genuine
`directory_tar_gz` source/launcher artifacts with licenses and source inventories;
they require an external Python 3.12 environment and are not official prebuilt
Gateway binaries.

```bash
"$CORE_PYTHON" -B "$CODE/bootstrap.py" \
  --state /path/to/demo-output \
  --python312 /path/to/python3.12
"$CORE_PYTHON" -B "$CODE/build.py" --core-source /path/to/PhyAgentOS-core --version 0.4.1 --build-name my_revision_01
"$CORE_PYTHON" -B "$CODE/install.py"
```

Use a new build name and release version. The builder invokes Core's official
`scripts/package_skill.py`. The Skill and two Node archives have real SHA256
locks; installation uses the original `paos skill install` and
`forge-node install/verify`. Native assets remain external configuration/link
dependencies. Recreate those bindings and regenerate host-specific manifests
when moving to another machine.

Compatibility baseline: Core 1.1.1; Dora CLI/Python 0.4.1 with message 0.7.0;
Gateway 1.1.1 at `5aaa9d16aff1c1b689dbb53acbcdef406dcb8d97`. Provider uses
that Gateway's bundled `forge_tool` with `forge-msgs==1.3.0`. Do not substitute
another Forge protocol generation. All Python dependencies are pinned in
`requirements-node.lock`; upstream archive digests are pinned in `bootstrap.py`.

## Native profiles and resource admission

There are 18 deployment choices: `demo-<robot>` and `native-<robot>`. Only one
profile is active at a time. Native flow is Core → Gateway → Dora provider →
private API → existing 0.3.0 controller integration. Only the existing execution
service's main thread accesses physics. `A42_NODE_PYTHON`, `A42_RUN_ROOT`,
`A42_ADAPTER_ROOT` and `A42_NATIVE_CONFIG` explicitly identify external runtime
bindings, and the real Core process ownership marker reaches SDK descendants.

The `start.sh` hook rejects native startup while an export or native workflow is
active/queued, or memory/disk reserves are insufficient. Version 0.4.1 requires
22 GiB available memory for the cart and Quanta factory scenes and 18 GiB for
isolated profiles. The trajectory-validation queue retains priority and motion
acceptance stays the same. CPU demos can run during export.

This Skill is locally installed and validated. Registry publication and Git
commit/push have not been performed.
