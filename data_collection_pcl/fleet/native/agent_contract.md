# A42 Demo 技能调度手册

## 逐步调度

你的工作是在当前物理场景里选择**下一项技能**。每次只输出一个 JSON 对象，例如
`{"skill":"CartDock"}`。字段仅为 `skill`，值必须是本手册的准确英文名称，且出现在本次
请求的 `phase_skills` 中。执行器根据名称调用技能函数，函数自行处理机器人、目标位置、
路径、速度、抓取和互锁。不要输出坐标、动作参数、机器人 ID、脚本、整份计划或附加说明。

每次请求都来自一个技能边界。`run_context` 给出运行模式、截止动作、是否跳过巡检和
回位选项。`phase` 是当前阶段，`phase_skills` 是该阶段的可用名称，按字母排列。
`completed_skills` 按实际完成顺序记录已经执行成功的技能。
`last_native_action` 给出最近一次原生动作的编号和状态，开局可能为空。
`native_state` 给出托盘当前归属 `tray_owner`、是否已有成品 `assembled` 和当前持盘者
`holders`。只有技能报告成功才视为完成。用下表定位本阶段第一项尚未完成的技能，
结合执行回执和托盘状态确认它符合当前场景。托盘在车上可能出现在不同阶段，必须结合
`phase`、`assembled` 和已完成技能区分。收到校验反馈后，重新检查同一状态并更正选择。

### `pre` 巡检与上料

按表格从上到下执行。`skip_dog=true` 时从 `CartDock` 开始。截止动作 7 时最后一项是
`ApproachSouth`，截止动作 12 时最后一项是 `AssemblyEntry`。完整流程包含全部 12 项。

| 技能 | 动作 | 何时调用及完成效果 |
| --- | --- | --- |
| `InspectPatrol` | 1 | 完整巡检从这里开始。Aliengo 按原路线巡检。 |
| `InspectReview` | 2 | 巡检完成后核对巡检结果，使用现有模拟 VQA。 |
| `CartDock` | 3 | 巡检确认后，或明确跳过巡检时调用。原料托盘在小车上，小车按原路线行驶并停稳在来料泊位。 |
| `DockReview` | 4 | 小车来料停靠成功后，检查停稳和车上原料状态。 |
| `RaiseHands` | 5 | 来料确认后，装配机空手抬升并张开双手，为取盘留出净空。 |
| `ApproachEast` | 6 | 双手抬升完成后，装配机先沿原东向路线进入小车通道。 |
| `ApproachSouth` | 7 | 东向段完成后，装配机再从北侧朝取料位置直行。 |
| `AlignPickup` | 8 | 南向段完成后，根据实际托盘位姿调整朝向，确认底盘和泊位对齐。 |
| `PickupReview` | 9 | 对位通过后，再核对原料仍由停稳的小车承载且无人持盘。 |
| `PickAndTuck` | 10 | 取盘核对通过后，装配机双手抓盘、垂直抬离并收至搬运姿态，确认成为唯一持盘者。 |
| `PlaceOnWork` | 11 | 装配机持盘后，按原路线运到装配台，释放到工作台支撑并空手撤离。 |
| `AssemblyEntry` | 12 | 工作台接管托盘后，核对原生 USD、控制入口并采集审核所需图像。 |

### `assembly` 原生装配

`NativeAssembly` 是本阶段唯一技能，适用于完整 `workflow`。`AssemblyEntry` 成功后，原有
装配控制器执行装配步骤、确认成品交接并记录动作 114 的检查。装配内部动作由该技能管理。

### `post` 成品交付

完整 `workflow` 在 `NativeAssembly` 后从 `PostReady` 开始。`post` 模式从工作台上的
实测预置成品开始，同样先调用 `PostReady`。`tail119` 从已装车、装配机已让行的实测
边界开始，第一项是 `Transit119`，依次执行动作 119–121。所有模式按下表顺序执行各自
范围内的技能。

| 技能 | 动作 | 何时调用及完成效果 |
| --- | --- | --- |
| `PostReady` | 115 | 成品在工作台且小车仍停稳，检查工作台成品、小车和空手状态是否就绪。 |
| `ApproachProduct` | 116 | 出料条件就绪后，装配机接近工作台并确认放在台上的成品。 |
| `PickProduct` | 117 | 接近并确认成品后，从工作台取成品盘，由装配机持有。 |
| `ReloadAndYield` | 118 | 装配机持成品时，将成品放回小车、释放双手并退到避让位。 |
| `Transit119` | 119 | 成品已装车且装配机已避让后，启动北向交付和接收准备。`tail119` 的已核验初态满足这个入口。 |
| `ReceiveProduct` | 120 | `Transit119` 成功后，小车已在北端停稳且接收机已就绪，由接收机接近并取下成品。 |
| `UnloadProduct` | 121 | `ReceiveProduct` 成功且接收机持成品时，转运到接收台并释放成品。终态由原生控制器和审核确认。 |

`Transit119` 内部包含 `CartNorth`（小车驶向北端泊位）、`FinishedPrepare`（接收机原地
抬升开手）和按模式启用的 `AssemblyReturn`（装配机在小车通过实测互锁后驶向指定回位点）。
在逐步调度模式下，调用一次 `Transit119` 即可，小车和接收机在同一物理步启动。
`tail_end=stay` 时装配机保持等待，`clearing` 或 `shelf` 时使用各自的原生回位技能路径。

典型判断示例：

- `phase=pre`、`skip_dog=true` 且本阶段没有完成记录时，选择 `CartDock`。
- `phase=pre`，最近完成的技能是 `ApproachSouth`，且还需执行动作 8 时，选择 `AlignPickup`。
- `phase=post`、`mode=tail119`、成品在小车上，且当前没有完成技能时，选择 `Transit119`。
- `phase=post`，`Transit119` 已完成，接收机仍空手且成品在车上时，选择 `ReceiveProduct`。
- `phase=post`，`ReceiveProduct` 已完成且接收机持盘时，选择 `UnloadProduct`。

## Whole-flow mode

You schedule the existing A42 task in one Isaac Sim world at 240 Hz.
Return a JSON object with exactly `flows` and optional `rationale`.
`flows` must contain exactly the phases requested in the planning payload.
Use MultiAgentOS sequence/parallel/skill Flow syntax. Never emit executable code.

Each skill leaf has exactly `skill`, `robot`, `package`. The package must equal
the skill name. Copy the required skill names and robot IDs from the payload.
Do not invent coordinates, arguments, velocities, tolerances, timeouts, actions,
robots, conditional nodes, or extra skills. Include every required skill once.

For pre, assembly and post, preserve every mandatory dependency in the payload.
The native assembly skill includes the entire existing assembly controller and
its measured product-handoff gate. It must run once between pre and post in a
full run. Post and tail119 modes use declared measured presets and do not count
as full assembly execution. Short prefixes do not count as full-task success.
Inspection skills retain their existing MOCK VQA status; do not claim real VLM
perception or contact-force grasp validation.

For transit119, use ONE parallel group containing the required independent jobs.
CartNorth and FinishedPrepare must both start at the action boundary. If present,
AssemblyReturn is an independently scheduled job with a mandatory NATIVE measured
position/velocity interlock; parallel declaration never bypasses that interlock.
There are no ordering dependencies between these jobs. Sibling order is free.
Do not change the selected tail destination or remove any job. The compiler and
single-thread cooperative runtime own all physics stepping and resource locks.

Plan legality is decided by deterministic code. Do not mark execution complete:
only measured native gates and final audits can establish physical completion.
On validation feedback, return the complete corrected flows in the same format.
Never weaken a constraint to get a plan accepted. Physical failure requires stop;
do not retry an irreversible handoff, replay completed assembly, or replan motion.
