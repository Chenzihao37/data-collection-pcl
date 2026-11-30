# Native acceptance evidence — 0.3.0

Validated on pcl-L20, 2026-11-14, using unchanged Core `ForgeToolClient`.
Run evidence is kept with the corresponding local outputs and release artifacts.
The aggregate report is `integration_0.3.0_validation.json` in that directory.
All nine selected runs passed their published primitives, measured shutdown stop,
and SHA256 verification of the protected input files. No existing tracked Core
files were changed. The unit/lifecycle/contract suite passed 23 tests; Ruff passed.

| Profile | Report relative to the output directory | Result | Protected inputs |
| --- | --- | --- | --- |
| `cart` | `cart_api_20261114_05/native_acceptance.json` | Passed | 212 |
| `quanta` | `quanta_api_20261114_01/native_acceptance.json` | Passed | 215 |
| `franka` | `franka_api_20261114_03/native_acceptance_final.json` | Passed | 20 |
| `ur5e` | `ur5e_api_20261114_10/native_acceptance_final.json` | Passed | 8 |
| `aliengo` | `aliengo_api_20261114_04/native_acceptance.json` | Passed | 7 |
| `g1` | `g1_api_20261114_05/native_acceptance.json` | Passed | 7 |
| `pipergo2` | `pipergo2_api_20261114_01/native_acceptance.json` | Passed | 11 |
| `r1pro` | `r1pro_api_20261114_03/native_acceptance.json` | Passed | 6 |
| `drone_demo` | `drone_demo_api_20261114_01/native_acceptance.json` | Passed | 4 |

Franka and UR5e: joint increment, home, 10 mm EEF translation, gripper close/open.
Final EEF convergence requires <5 mm position error, <0.03 rad orientation error,
and joint speed <0.06 rad/s for 15 consecutive ticks.
Aliengo/PiperGo2: stand, 0.2 m forward, 0.1 rad turn. G1: stand and 0.2 m forward.
R1Pro: forward, turn, both arms' EEF moves and both grippers' close/open commands;
shutdown checks base and both arms' speeds. Drone: 0.1 m X/Z presentation shift.
Cart additionally tests deduplication, concurrent rejection, cancellation and deadlines.
Quanta tests a complete empty-tray fixture pick/place and held-place cancellation.

## Capability limits and adaptations

- G1's original ONNX policy failed two bounded small-angle turn trials; `turn` is
  excluded from its published ToolSpec, rather than claiming an unverified action.
- Drone motion is the existing kinematic presentation with disabled rigid bodies.
  It certifies displayed root displacement only, not thrust or flight dynamics.
- Quanta physically drives its robot and uses measured-TCP tray attachment;
  contact-force grasp and payload dynamics remain unvalidated.
- Arm gripper moves/commands are not evidence of object grasping. PiperGo2's arm is
  not exposed because this integration only validates its existing locomotion demo.
- UR5e requires initialization-only nested USD mount correction, 240 Hz physics,
  solver/damping adaptation, and a measured Jacobian EEF servo. The original RMP
  attraction did not meet the 5 mm gate. All adaptations are isolated in this module
  and in-memory scenes, and source USD/controller files remain unchanged.
- Legged collapse thresholds reference measured, validated post-warmup standing
  height, rather than the initial aerial spawn height. Original trained weights and
  policy decimation are retained. These tests use isolated flat scenes.
- G1 uses the existing Python 3.11 ONNX Runtime ahead of the legacy directory's
  incompatible Python 3.12 binary. R1Pro uses its separate original OG environment.
- This is local Core HTTP compatibility, not a managed Dora Skill, a coordinated
  multi-robot world, or a complete factory pickup/delivery/assembly acceptance.

Failed experimental runs and client reports are retained separately. The table
identifies the successful evidence used for this release; no failed runs are
counted as passed. Default services have been stopped after validation.
