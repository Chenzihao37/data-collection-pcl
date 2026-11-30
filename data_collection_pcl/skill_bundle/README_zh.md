# Data Collection-PCL Skill

[English](README.md) | 简体中文

可移植版本、Node 接口、独立部署和平台登记流程见 [发布指南](PUBLISHING_zh.md)。
当前功能、Agent 调度链和验收数据见 [成果与验收](RESULTS_zh.md)。
Franka 的自然语言采集、BC/PPO 训练和留出工位评估见 [训练指南](LEARNING_zh.md)。

本模块将已有 A42 原子动作适配封装为可由 **原 PhyAgentOS Core** 安装、启动、查询和停止的
`data-collection-pcl` Skill。使用真实 Dora 0.4.1、官方 Forge Gateway 固定源码，以及新建的
A42 Endpoint provider。没有改写 Core、原机器人控制器、模型或正在导出视频的程序。

早期 0.4.0 验收包含官方打包器打包、`paos skill install`、两个真实 Node 制品安装和 SHA256 校验、
9 类 CPU demo 的完整生命周期、69 次成功动作、一次取消、量子一号 20 轮连续取放。
另外通过 6 项 provider 测试和原有 23 项适配回归；原生模式的导出/资源占用保护已实测拦截。

**0.4.0 的验收使用正式调度链和 CPU 运动学 demo。** `native-*` 配置接入原来的 Isaac 执行服务，
本轮没有在视频导出期间启动原生仿真。之前 0.3.0 的原生动作记录仍是独立证据，不能作为
这次新链路的原生验收。托盘接触抓取、整厂协同任务和 AgentTask verdict 不在本轮验收范围。

## 0.4.0 的机器人 Node 与原子动作接口

| 项目 | 当前实现 |
| --- | --- |
| Dora 生产 Node | 2：`a42_gateway`（官方 Gateway 源码启动器）、`a42_provider`（本模块） |
| 辅助进程 | 每个活动 profile 一个私有动作执行服务；CPU demo 或原有原生适配服务，不计为 Dora Node |
| Tool 支持 | Gateway + Endpoint provider；Query 和 Action |
| Endpoint | 每个 profile 激活 1 个 `a42.<robot>`；全部配置共 9 个可选逻辑 ID；Gateway 业务 Endpoint 为 0 |
| operation | 每个 Endpoint 含 `get_state` Query 和该机器人的 Action；操作数见下表 |
| 对外 HTTP | 官方 Gateway `127.0.0.1:19143`：`/tools`、`/invocations`；provider 不直接监听 HTTP |
| 私有 HTTP | 本机 `127.0.0.1:19144`，由执行服务监听；不作为 Agent 入口 |
| Tool 数 | 全部分支合计 26 个不同 Tool ID；每次只发布所选 profile 的子集 |

| robot | Action operation | 含状态查询的 Tool/operation 数 |
| --- | --- | --- |
| cart | `move_forward`, `goto_xy` | 3 |
| quanta | `pick_tray`, `place_tray` | 3 |
| franka / ur5e | `move_joints`, `move_eef`, `set_gripper`, `home` | 各 5 |
| aliengo / pipergo2 | `stand`, `move_forward`, `turn` | 各 4 |
| g1 | `stand`, `move_forward` | 3 |
| r1pro | `move_forward`, `turn`, `move_eef`, `set_gripper` | 5 |
| drone_demo | `move_relative` | 2 |

绑定为 `a42.<robot>.<operation>` → `a42.<robot>` / operation → `a42_provider`。
公共状态工具 `a42.get_state` 绑定到当前机器人的 Endpoint / `get_state`。
所有 Query/Action 经过真实 `forge.tool.endpoint/v1alpha1` / Arrow ToolMessage。
请求、确认、事件、状态和结果通道显式配置 Dora 输入队列容量 256，保留控制消息顺序。
底层原子动作运行时仍全局互斥同一机器人；不同 operation 也不能绕过资源互斥。

Action 支持 start/cancel/status/result。取消确认不等于停稳，必须读取终态和 `stopped`。
私有服务受理响应丢失时，provider 锁定为 `unknown`，不盲重发，后续运动被拦截。
单位为 m/rad；原参数 schema 和范围保留，具体字段以 `/tools/<tool_id>` 为准。

## 看 demo

本机产物目录：`/path/to/demo-output/`。

- `demo/index.html`：演示页面，带视频和动作终态列表。
- `demo/pengcheng_a42_managed_skill_demo.mp4`：37.2 秒、31 个代表动作的二维示意视频。
- `evidence/managed_skill_acceptance.json`：实际 9 类配置、69 次动作及 Runtime 记录。
- `evidence/managed_skill_acceptance.log`：原 `paos` 命令输出。

视频中的运动来自 CPU demo 的状态日志；机器人图形为示意，不是 Isaac 画面。
页面不需要 LLM、API key 或额外渲染进程。也可重新执行正式调用链：

```bash
CODE=/path/to/data-collection-pcl/data_collection_pcl/skill_bundle
CORE_PYTHON=/path/to/core-env/bin/python

# 独立实例中的真实 Core CLI；不会改个人默认配置
bash "$CODE/paos.sh" skill list
bash "$CODE/paos.sh" skill start data-collection-pcl --profile demo-cart
bash "$CODE/paos.sh" skill status data-collection-pcl
bash "$CODE/paos.sh" skill stop data-collection-pcl

# 实际 Gateway 调用和生命周期验收；每次用新的输出文件
"$CORE_PYTHON" -B "$CODE/demo.py" --profiles cart quanta \
  --output /path/to/demo-output/evidence/my_demo.json
```

`demo.py` 使用未修改的 `ForgeToolClient`。切换 profile 前会停旧实例；所有成功记录
都包含真实 Runtime instance、Dora flow、Gateway 响应和已停止状态。默认执行全部 9 类；
加 `--quanta-cycles 20` 重现本轮连续取放测试。

## 构建和安装

`local/` 是被 Git 忽略的外部目录链接。本机 Python、Dora、缓存、制品、安装实例和输出
都在仓库外；Git 中只有适配和封装源码。Skill 包内不放 SDK、模型、权重或录制资产。
Node 是真实的 `directory_tar_gz` 制品，含源码、可执行启动器、许可证和源码清单，
依赖外部 Python 3.12 环境；不是已发布的官方 Gateway 二进制。

```bash
CODE=/path/to/data-collection-pcl/data_collection_pcl/skill_bundle
CORE_PYTHON=/path/to/core-env/bin/python

# 需要已安装的 Core Python 环境和可用 Python 3.12；只在新目录安装依赖
"$CORE_PYTHON" -B "$CODE/bootstrap.py" \
  --state /path/to/demo-output \
  --python312 /path/to/python3.12

# 新版本/构建名，不覆盖已存在的 Skill 发布包
"$CORE_PYTHON" -B "$CODE/build.py" --core-source /path/to/PhyAgentOS-core --version 0.4.1 --build-name my_revision_01
"$CORE_PYTHON" -B "$CODE/install.py"
```

`build.py` 使用 Core 官方 `scripts/package_skill.py`。Skill 与两个 Node 分别有真实
归档 SHA256，`install.py` 调用原 `paos skill install`、`forge-node install/verify`。
单独安装 Skill 时也可手动使用生成的三个 `.tar.gz`。原生资源通过外部 A42 配置和
既有链接引用；搬迁到新主机时要重建这些链接并重新生成本机配置，不能只拷一个 USD。

兼容基线：Core 1.1.1；Dora CLI/Python 0.4.1、message 0.7.0；Gateway 1.1.1，
源码提交 `5aaa9d16aff1c1b689dbb53acbcdef406dcb8d97`。provider 使用该 Gateway 附带的
`forge_tool` 和 `forge-msgs==1.3.0`，不混入另一代 Forge 包。
Python 依赖完整固定在 `requirements-node.lock`；上游下载摘要在 `bootstrap.py`。

## 原生模式与资源保护

profile 名称为 `demo-<robot>` / `native-<robot>`，共 18 个部署选择，不是并行实例。
`native-*` 使用既有 0.3.0 适配器；Core → Gateway → Dora provider → 私有 API → 原控制器。
只有原执行服务的主线程访问物理世界。外部环境通过 `A42_NODE_PYTHON`、`A42_RUN_ROOT`、
`A42_ADAPTER_ROOT`、`A42_NATIVE_CONFIG` 明确绑定，原进程所有权标记传递到 SDK 子进程。

`start.sh` 会在启动原生 profile 前检查正在运行的视频导出、已排队/运行的原生流程、
可用内存和磁盘余量。0.4.1 中，小车和量子一号的工厂场景要求 22 GiB 可用内存，
其他独立配置要求 18 GiB。不满足时拒绝启动，保留现有任务和原运动门槛。
本次已有轨迹修改验证队列优先。CPU demo 不启动 Isaac，可在导出期间运行。

此 Skill 已本地安装和验证，尚未发布至资源 Registry。Git 提交/推送也未执行。

0.5.0 增加 `native-franka-pick-place` 和 `native-ur5e-pick-place`。启动相应 profile 后，
调用 `a42.franka.pick_place` 或 `a42.ur5e.pick_place`，参数都是 `{}`。每次启动可对固定夹具上的测试块
执行一次接触取放。验收检查两侧夹爪的接触冲量、实际抬升、搬运、释放和落点稳定；无物块位姿写入或附着。

0.6.1 增加 `native-r1pro-pick-place`。调用 `a42.r1pro.pick_place`，传入
`{"arm": "right"}` 或 `{"arm": "left"}`。每次启动可用左右手各完成一次夹具物块接触取放。
R1Pro 使用原有末端逆运动学控制器与物理夹爪，验收复用双指正接触冲量、抬升和落点检查。
Aliengo 和 PiperGo2 的单次直行上限为 1.0 米。录像脚本的 `--long-walk` 为
Aliengo 和 PiperGo2 分别请求 0.75 米和 0.90 米，G1 连续执行两段各 0.40 米的直行。

## 在生成的场景中取放

构建时提供场景配置后，`scene-review` 发布场景工具，`native-franka-scene` 同时发布
场景工具和 Franka 取放工具。场景由 [同门的 Isaac Scene Provider](../isaac_scene/SOURCE.md)
生成。固定基座 Franka 使用原有 RMPFlow 和物理接触验收。

先调用 `isaac.scene.build` 和 `isaac.scene.solve`。用最终场景 ID 调用
`isaac.scene.validate`，确认依赖和支撑检查通过，再调用
`a42.franka.pick_place_in_scene`。传递 `scene_id`、`object_id` 和 `target_id`。
执行端会读取已验证的 USD 版本，在机器人阶段挂载场景，给选中的物块配置动态碰撞体，
从实际几何计算抓取与放置点。当前工作范围为经批准的轴向小方块、支撑台和固定台面，
检查包括末端路线的采样逆运动学和工作区障碍物。返回结果包含双指接触、抬升、
目标误差及停稳状态。

下面的命令从现有 A42 Node 环境构建试用包。将 `<isaac-python>` 替换成已经能导入
`pxr.Usd`、`numpy`、`scipy`、`trimesh` 的 Isaac Python 启动器。
部署配置、合成资产、作业和依赖均使用仓库外的路径。

```bash
CODE=/path/to/data-collection-pcl/data_collection_pcl/skill_bundle
CORE_PYTHON="$CODE/../local/core_env/bin/python"
NODE_PYTHON="$CODE/local/node_env/bin/python"
OUT=/path/to/replay-output
ISAAC_PYTHON=/path/to/isaac-launcher
mkdir -p "$OUT"
"$NODE_PYTHON" -m pip install --target "$OUT/scene_node_deps" 'jsonschema==4.26.0'
"$CORE_PYTHON" -B "$CODE/scene_pick_demo.py" --output "$OUT/deployment" \
  --prepare-with-isaac "$ISAAC_PYTHON"
"$CORE_PYTHON" -B "$CODE/build.py" --version 0.7.2 --build-name scene-franka-replay \
  --scene-node-deps "$OUT/scene_node_deps" --scene-deployment "$OUT/deployment/deployment.json"
"$CORE_PYTHON" -B "$CODE/install.py"
bash "$CODE/paos.sh" skill start data-collection-pcl --profile native-franka-scene
"$CORE_PYTHON" -B "$CODE/scene_pick_demo.py" --output "$OUT/acceptance"
bash "$CODE/paos.sh" skill stop data-collection-pcl
```

验收脚本依次生成两套布局并执行物理取放，随后验证超出 Franka 工作区的目标会被拒绝。
有可用 Agent 模型的实例可以对同一 profile 发中文指令，让 Agent 规划布局并调用这些工具。

## 量子一号工厂取盘 Demo

`native-quanta-scene` 将场景工具和 `a42.quanta.pick_tray_in_scene` 放在同一个 Gateway。
输入由场景模块求解和校验后的 `scene_id` 及托盘 `object_id`。原生执行端加载该版场景，
在直线通道入口挂载量子一号 CAD 模型，使用轮式反馈控制接近托盘，再执行双手末端跟随取盘。
每次 Runtime 执行一轮。路线、台面高度和障碍物都按当前验证过的工位范围检查。

构建时将 `--scene-deployment` 指向带有 `a42_quanta_assets` 的本机部署配置。
可以在上一节的场景部署基础上，运行 `quanta_factory_demo.py --prepare-from` 并指定新输出目录，
由脚本生成工厂工位和托盘样例资产。机器人模型和外部 SDK 通过原 A42 本机链接加载。

```bash
"$CORE_PYTHON" -B "$CODE/quanta_factory_demo.py" \
  --request '构造一个工厂场景，在里面放入量子一号机器人，实现走过去抓取托盘的任务' \
  --renderer-python /path/to/isaac-renderer-launcher \
  --output /path/to/new-demo-output
```

这条 CLI 使用有限的中文工厂取盘模板，自动执行 Forge 调用、停止物理 Runtime、从原生轨迹导出
`video/quanta.mp4`。模型自主规划布局的入口是 `paos agent`，需在其独立实例配置模型提供方。

### 量子一号跨台堆叠

用配好 USD Python 的解释器执行
`prepare_quanta_scene_assets.py <原部署 JSON> <新部署 JSON> --assets <外部资产目录> --job-root <作业目录>`。
构建时将 `--scene-deployment` 指向新部署配置，启动 `native-quanta-scene`。
向 Agent 发送「生成两张分开的工厂装配工作台，让量子一号从工作台 B 夹起橙色物块，
移动到工作台 A，把它叠在蓝色物块上」。Skill 中的工位规格供 Agent 使用。

工具 `a42.quanta.stack_between_stations` 接收已校验的场景、转运块和底块 ID。
使用原 CAD 夹爪的物理接触夹持、差速底盘执行跨台移动。成功结果包含离台高度、
带载位移、松爪后底块承托的采样数、堆叠误差和原生轨迹编号。当前支持已校准的
双台几何和工件。外部场景资产与 Isaac Sim 安装通过部署配置加载。

同一配置也支持量子一号跨台装载抽屉。部署目录需要已注册的
`franka_compact_drawer`，准备脚本会复用原有资产引用。向 Agent 发送「生成两张
分开的工厂装配工作台，让量子一号先打开 A 台的抽屉，去 B 台夹起橙色物块，
带回来放进抽屉，再关上并确认物块还在里面」。Agent 使用求解并校验后的场景
调用 `a42.quanta.load_drawer_between_stations`。返回结果包含开合行程、带载回程
位移、松爪及合屉后的抽屉底板接触采样，以及完整的物理轨迹编号。

跨房间任务由 Agent 自己决定路点。场景求解并校验后，先查询
`a42.quanta.inspect_drawer_route`，读取实际工位的对接点、房间、门洞、障碍物和净空。
Agent 选择一组中间 XY 路点作为 `route_xy_m`，再用同一查询检查路线。如果被拒绝，按返回原因调整。
查询通过后，对同一场景调用 `a42.quanta.load_drawer_between_stations` 并传入这组坐标。
物理执行前会再次核对路径，取件后按反向顺序穿过同组路点；原生记录包含底盘、物块穿门位置、
掉头角度和关屉后物块受抽屉底板承托的证据。

使用已审核的 Synthesis 对象库时，在准备部署的命令中加
`--synthesis-root /path/to/synthesis_objects`。目录需包含 `catalog/objects.sqlite`
和 `entrypoints/`，并且 Isaac 能访问 USD 引用的共享依赖。构建时将
`--scene-deployment` 指向新生成的部署 JSON。在中文 Demo 命令中加 `--use-synthesis`，
它会通过 Forge 检索工作台、货架和传送带，再用选中的资产 ID 生成场景。
检索条件、来源和命中结果保存在 `asset_search.json`。拾取台与双把手托盘沿用原工位规格。
量子一号仿真保留外部资产的渲染引用，并用校验后的场景边界为外围设备创建静态碰撞体。
碰撞体写在本轮仿真层，工作区检查保证这些边界位于取盘通道外。

在 Demo 命令中加 `--with-walls` 可以生成带墙面的工位。场景接口的可选字段
`walls` 包含 `height_m` 和 `sides`，原有 `floor_size_m` 决定地板范围。
工厂 Demo 的这个选项会在 10 × 8 米地板上生成 3.2 米高的后墙和右墙，开口留给通道和摄像机。

## 家居和工厂多房间场景

使用 `scene-review` profile。Agent 可以为 `isaac.scene.build` 规划 1 至 8 个
同层矩形房间。房间用 `rooms[].bounds_m` 表示世界坐标下的
`[xmin,ymin,xmax,ymax]`，拼合后覆盖居中的整体地板。相邻房间共用一堵隔墙，
用 `doorways` 中的相邻房间 ID、世界 XY、门洞宽高在共用墙上留口。
`walls.sides` 控制外围墙体。选定实体的布局坐标要避开门口。

`style.wall_preset` 和 `style.floor_preset` 将预设直接写入 USD，
并支持用 `rooms[].floor_preset` 给单个房间换地面。工厂钢墙使用带竖肋和
横梁的几何，其他材质可使用部署配置中的外部贴图。家具和工厂设备仍然
通过 Forge 资产目录检索。空场景可传入 `entities: []`。

例如向 Agent 发送「离线生成一个三室家居场景，客厅通向书房和卧室，
墙用米白抹灰，客厅用暖橡木，另外两间用浅木纹，输出 USD 和斜俯视预览」。
空房间走构建、校验、渲染，有家具时在校验前求解摆放。
Forge 返回场景和预览产物 ID，组成后的 USD 保存在本机场景作业目录。

已有场景可通过 `isaac.scene.restyle` 新建换装修订。`family: home` 只换各房间
的地板，`family: industrial` 换墙面和地板。房间、门洞、相机和家具位置沿用模板。
省略 `seed` 时由工具选种子。同一模板连续自动生成时，家居地板搭配会变，
工厂墙面和地坪搭配都会变。
保存返回的 `appearance_variant`。带上相同模板、类型和种子，可按记录的预设版本复现。
生成后直接校验和渲染新场景 ID。深木纹家居地板可引用部署配置
`a42_demo.resources.dark_laminate` 中的外部贴图。

例如「把刚才的双间工厂换一套墙面和地坪，其他布局照旧，输出预览并记下种子」。

## 自然语言驱动并交付 MP4

在私有场景部署 JSON 合入 [Demo 配置模板](demo_deployment.example.json) 的 `a42_demo`，
填入可读的墙面、地板、Isaac Python 和 FFmpeg 路径。保留原部署的 NFS 索引和量子一号取盘资产配置。
使用该部署文件构建并安装 Skill 后，`native-quanta-scene` 增加三个 Forge 工具。

| 工具 | 用途 |
| --- | --- |
| `a42.demo.presets` | 查询当前可用的工厂、家居墙面和地板预设 |
| `a42.demo.factory_layout` | 检索已审核的工作台、货架、传送带，返回完整布局和预设名 |
| `a42.demo.export_video` | 从当前 Runtime 已通过验收并停稳的取盘或抽屉搬运轨迹导出 MP4，返回文件和 Forge 产物 ID |

抽屉搬运由 Agent 在执行前一次性选择路点，随后调用完整的抽屉技能。用户要求视频时，
Agent 在同一个 Runtime 中把已验收的场景 ID 和录像 ID 交给 `a42.demo.export_video`。
`camera_profile` 可选 `operation_detail` 看穿门、转身、夹取和关屉，或 `overview` 看全景路线。
导出使用已执行的场景外观，机位随实际房间和操作位置调整，镜头时间取自原生轨迹。
视频含完整执行过程，长距离过渡使用 2 倍速，关键操作原速。导出结果包含章节时间和来源轨迹校验值。

默认 `factory_steel` 墙体和 `factory_blue` 地坪使用已经验收的工业风样式。还可以选
`factory_concrete`、`home_plaster`、`home_brick` 墙面，搭配
`factory_gray`、`home_oak`、`home_light` 或默认地坪。墙面和地板预设用于录像渲染，
物理执行使用通过校验的墙地几何。渲染代码及 Kit 配置在本目录内，贴图、USD、缓存和视频由本机路径提供。

模型可用时运行下面的两条命令。Skill 指南让 Agent 按顺序生成、求解、校验、实跑并导出。

```bash
bash "$CODE/paos.sh" skill start data-collection-pcl --profile native-quanta-scene
bash "$CODE/paos.sh" agent -m '构造一个工厂场景，在里面放入量子一号机器人，实现走过去抓取托盘的任务'
```

每个原生 Runtime 支持一轮取盘。要重新生成工位并执行取盘，先运行
`bash "$CODE/paos.sh" skill stop data-collection-pcl`，再执行上面的两条命令。

使用 `factory_workflow_demo.py --output /path/to/new-run` 可以在同一 profile 验证 Forge 工具链。
加 `--home-preview` 会从同一条实测录像再导出米白墙与橡木地板版本。
