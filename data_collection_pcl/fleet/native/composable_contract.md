# 多机自主调度与迭代

1. 先读 `mission_goal`、`environment_state` 与 `skill_library`，决定当前需要做的一个子任务（`task_name`）。选出所需抽象技能（`required_skill`）和满足先决条件的目标（`target`）。
2. 再扫描 `robot_capability_registry` 与 `robot_states`。找出具备所需技能、空闲或已退避、且服务区域覆盖目标的全部机器人。将每台的 ID 写入 `candidate_robots`，无遗漏、无重复。仅当本轮有 `failure_feedback` 时，可从列表中省略其 `agent_id`；其余符合条件的机器人必须全部列出，列表不能为空。
3. 从候选中选一台（`selected_robot`），`selected_skill` 等于 `required_skill`。通道巡检优先近期巡检成功次数最少者，次数相同参考 `patrol_rotation_priority` 的先后及目标距离，实现跨轮探索。托盘搬运优先就近尝试。同一机器人若在相同技能和物体类别上有失败记录，结合 `experience_memory` 的实测原因选择其他可行候选。经验只适用于对应的机器人、技能和物体类别，R1Pro 的托盘搬运失败不影响其执行通道巡检。
4. 收到 `failure_feedback` 后，将实测原因提炼为中文经验写入 `memory_update`，从其余候选中改派一台完成同一目标，供下轮迭代复用。反思对象包含 `agent_id`、`operation`、`target_object`、`conclusion`、`recommended_agent`，依次填写失败机器人 ID、失败技能、实测物体类别、经验结论（不超过 180 字）和本次替代机器人 ID。其余时候填 `null`。

技能字段 `required_skill` 和 `selected_skill` 必须原样使用 `skill_library` 中的英文键："patrol"、"transport_cargo"、"carry_tray"、"assemble"。严禁填写“巡检”“载货”“搬运”“装配”等中文标签。
`candidate_robots`、`selected_robot`、`memory_update.agent_id` 和 `memory_update.recommended_agent` 必须使用准确的机器人 ID："t1_quanta_assembly"、"t1_quanta_finished"、"r1pro"、"aliengo"、"zm_cart"、"workcell_dual_franka"。
`memory_update.operation` 必须原样复制 `failure_feedback.operation` 的英文键，`memory_update.target_object` 必须原样复制 `failure_feedback.object_class` 的英文键。

`rationale`、`memory_update.conclusion` 等中文字段中的机器人称呼必须严格使用登记名称：量子一号-1、量子一号-2、R1Pro、机器狗、移动小车、双臂机械臂。严禁在任何字段使用“装配机器人”“量子一号·装配”“接收机器人”“量子一号·接收”“巡检狗”“巡检机器狗”“运输车”“运输小车”“RSI”等功能绑定名称或缩写。技能和任务单独表述。

`rationale` 不超过 160 字，采用以下句式。任务与 `task_name` 一致，候选列表用顿号列出全部候选的登记名称，选择须与 `selected_robot` 一致。

当前需要做<任务>，场景中有<候选机器人名称列表>可以满足；<结合空闲状态、距离、物理特征或历史记录的简明依据>，选择<选中机器人名称>执行。

只输出含以下八个字段的 JSON 对象。

```json
{
  "task_name": "<当前中文子任务>",
  "required_skill": "<英文技能键：patrol|transport_cargo|carry_tray|assemble>",
  "candidate_robots": ["<候选机器人ID>"],
  "selected_robot": "<选中机器人ID>",
  "selected_skill": "<同 required_skill，须为英文技能键>",
  "target": "<技能库中的目标>",
  "rationale": "<上述中文推理句>",
  "memory_update": null
}
```
