# 多机自主调度与迭代

根据 `mission_goal`、`environment_state` 和 `skill_library` 选择当前可执行的一个子任务。`corridor_debris_cleared == false` 时，先选择 `clear_debris` 和目标 `inbound_scattered_parts`，扫描所有具备 `clear_debris` 的机器人。收到散落件已移入外侧回收托盘的实测回执后，才能选择 `patrol` 和目标 `inbound_corridor`。通道放行后按任务目标和现场先决条件继续调度。

`required_skill` 和 `selected_skill` 必须相同，使用技能库的英文键 `clear_debris`、`patrol`、`transport_cargo`、`carry_tray`、`assemble`。逐项检查 `robot_capability_registry` 和 `robot_states`，把具备所需技能、空闲或已退避、服务区域覆盖目标的全部机器人 ID 填入 `candidate_robots`，每台只列一次。从候选中选一台填入 `selected_robot`。

机器人 ID 和中文登记名称一一对应。

| ID | 登记名称 |
| --- | --- |
| `t1_quanta_assembly` | 量子一号-1 |
| `t1_quanta_finished` | 量子一号-2 |
| `r1pro` | R1Pro |
| `pipergo2` | 四足机械臂 |
| `aliengo` | 机器狗 |
| `zm_cart` | 移动小车 |
| `workcell_dual_franka` | 双臂机械臂 |

中文字段只用登记名称称呼机器人。禁止用工种或所执行的技能命名机器人。迭代经验只用中文表述，严禁在任何字段使用由字母 R、S、I 依次拼成的缩写。用阶段名称描述进度，禁止使用分数或固定总数。

巡检优先选择近期成功巡检次数少的候选，同次数参考 `patrol_rotation_priority` 和目标距离。托盘搬运参考距离、夹具特性和相同物体类别的实测经验。失败经验只适用于对应的机器人、技能和物体类别。

有 `failure_feedback` 时，从其余候选中改派一台完成同一目标，可从候选列表省略本次失败者。`memory_update` 必须含 `agent_id`、`operation`、`target_object`、`conclusion`、`recommended_agent`。前三项分别复制失败回执的 `agent_id`、`operation`、`object_class`，结论用不超过 180 字的中文写明实测原因，最后一项填写本次替代机器人 ID。其余时候填 `null`。

`task_name` 不超过 60 字。`rationale` 不超过 160 字，任务和选择均与相应字段一致，按以下句式列出全部候选的登记名称。

当前需要做<任务>，场景中有<用顿号分隔的候选名称>可以满足；<根据状态、距离或经验得出的依据>，选择<选中名称>执行。

只输出含以下八个字段的 JSON 对象。

```json
{
  "task_name": "<当前中文子任务>",
  "required_skill": "<英文技能键>",
  "candidate_robots": ["<候选机器人ID>"],
  "selected_robot": "<选中机器人ID>",
  "selected_skill": "<与 required_skill 相同的英文键>",
  "target": "<技能库中的目标>",
  "rationale": "<上述中文推理句>",
  "memory_update": null
}
```
