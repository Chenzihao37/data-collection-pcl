# Data Collection-PCL 独立机器人指令

[English](README.md) | 简体中文

[成果与验收](skill_bundle/RESULTS_zh.md) 汇总自然语言场景生成、机器人操作、视频和训练流程。
[Skill 发布指南](skill_bundle/PUBLISHING_zh.md) 提供 `data-collection-pcl` 的构建、部署及登记步骤。
本页下文记录原 0.3.0 适配接口。
从仓库根目录执行本页独立指令时，将 `example/data-collection-pcl` 加入 `PYTHONPATH`。

这是 Core 仓库内独立的项目接入模块，不修改既有 Core、原机器人控制器或 USD 资产。
当前版本提供 **Core Tool API 客户端 → 本地接入服务 → 原控制器 → Isaac Sim** 的执行链，
支持下表中的 9 种独立运行配置。


## 全部本机演示机器人（0.3.0）

| `--backend` | 机器人 | 提供的原子动作 | 执行性质 |
| --- | --- | --- | --- |
| `cart` | ZM 麦克纳姆轮小车 | 前进、世界坐标移动 | 轮关节物理驱动 |
| `quanta` | 量子一号 | 空托盘抓取抬升、放回释放 | 机器人物理驱动，托盘运动学跟随 |
| `franka` | 真正的 Franka Panda | 关节增量、末端平移、夹爪开合、回初始姿态 | 物理关节驱动，无物体抓取验收 |
| `ur5e` | UR5e + Robotiq 2F-85 | 同上，使用 6 轴关节顺序 | 物理关节驱动，无物体抓取验收 |
| `aliengo` | Aliengo | 前进、转向、站立 | 原预训练步态推理，不训练 |
| `g1` | Unitree G1 | 前进、站立 | 原 ONNX 策略推理 |
| `pipergo2` | Piper + Go2 | 前进、转向、站立 | 原腿部策略；本版不暴露 Piper 抓取 |
| `r1pro` | R1Pro | 前进、转向、左右臂末端平移、夹爪指令 | 原 OmniGibson 控制器；夹爪不代表抓取成功 |
| `drone_demo` | Crazyflie 演示 | 相对位移 | **运动学位置展示，无飞行动力学** |

原 A42 配置中的 `franka_left/right` 实际类型是 `UR5eRobot`，不能据名称当成 Franka。
这里 `franka` 使用本机真正的 Panda USD 和 SDK RMPflow；`ur5e` 使用原 UR5e 演示的
场景与控制器定义。原演示里移动物体的脚本不执行，不据此宣称抓取、插入或装配成功。
PiperGo2 只接已有腿部运动演示。旧硬件 Go2 接口、退役场景 actor 和仅有类定义的机器人
不作为本机独立演示重复列入。

足式机器人先执行原策略的 200 步站立预热，并验证基本站立高度，再以实测站姿高度的
70% 和 up-dot ≥ 0.6 检查塌陷、倾倒。空中出生高度不是站立高度。
控制频率为 200 Hz；策略内部按原实现降频至 50 Hz。
G1 原策略两次小角度转向均未到达目标，本版不发布其 `turn` 工具。
站立停止保持平衡策略，表示实测底盘速度收敛，不表示关闭关节控制。
UR5e 使用 240 Hz 物理、32/8 次求解迭代和显式被动关节阻尼以稳定 Robotiq 联动；
末端平移采用独立封装的实测 PhysX 雅可比伺服，使用原资产关节驱动和限位；
原 RMPflow 在测试中未收敛到 5 mm 门槛。
这些都只作用于本次内存场景，不保存或改写原 USD。
所有新配置独立创建平地/工作台，均不是完整工厂协同任务。

先增加已有依赖链接（本机已经配置）：

```bash
python3 -B -m data_collection_pcl configure-legacy \
  --runtime /path/to/isaac-runtime \
  --og-python-env /path/to/omnigibson-env
python3 -B -m data_collection_pcl inventory
```

`inventory` 只检查输入文件，不代表动作已运行成功。
G1 优先使用仿真 Python 环境自带的 Python 3.11 ONNX Runtime，旧复现目录中的
Python 3.12 二进制不混入该环境。R1Pro 由启动器单独选择原 OG 环境。

例如启动 UR5e，等待 `status=ready`，再在另一个终端运行验收：

```bash
bash example/data-collection-pcl/data_collection_pcl/run.sh serve --backend ur5e \
  --run-name ur5e_demo_01 --max-runtime-seconds 1800

example/data-collection-pcl/data_collection_pcl/local/core_env/bin/python -B \
  -m data_collection_pcl.tests.accept_profile --profile ur5e \
  --output /path/to/run-output/ur5e_demo_01/native_acceptance.json
```

其他新配置将上述两处 `ur5e` 同时替换为表中 backend，且使用新运行名。
默认同一端口串行启动；并行实例需使用不同端口的本机配置：
`serve --config /path/to/local-config.json ...`，客户端同时指定 `--url`。

动作名为 `a42.<backend>.<operation>`。机械臂操作为 `move_joints`（Franka 7 维、UR5e 6 维
`delta_rad`，每轴 ±0.15 rad）、`move_eef`（`dx_m/dy_m/dz_m`，世界坐标平移总长
5–50 mm，保留姿态）、`set_gripper`（`opened` 布尔）、`home`（空参数）。
足式动作为 `move_forward({"distance_m":0.2})`、`turn({"angle_rad":0.1})`、`stand({})`。
G1 仅提供 `move_forward/stand`。R1Pro 的停止验收同时检查底盘和双臂关节速度；
夹爪工具表示指令执行，状态附带实测夹爪关节位置，不宣称持物成功。
R1Pro 的 `move_eef/set_gripper` 还需 `arm="left"/"right"`。
无人机仅提供 `a42.drone_demo.move_relative`，参数为三轴米制增量，范围由 ToolSpec 限制。
所有可用参数以 `/tools` 返回的严格 schema 为准。

新增文件：`standalone.py`、`arm_backend.py`、`legged_backend.py`、
`r1pro_backend.py`、`drone_backend.py`，均封装在本模块内。
新增配置输出 `measurements.jsonl`；验收报告及启动、关闭时的源文件哈希检查仍写入仓库外。

## 当前范围

| Tool ID | 语义 | 能力 |
| --- | --- | --- |
| `a42.get_state` | Query | 返回最近一次测量的位置、姿态、速度、物理步数和调用状态 |
| `a42.cart.move_forward` | Action | 沿实测朝向前进 0.05–0.5 m |
| `a42.cart.goto_xy` | Action | 前往世界坐标目标；目标距离当前位置 0.05–0.5 m |
| `a42.quanta.pick_tray` | Action | 抓取空托盘试验夹具并抬升 0.04–0.10 m |
| `a42.quanta.place_tray` | Action | 放回托盘的初始夹具位置并释放 |

每次启动只启用所选配置的动作及公共状态查询，不同时执行小车和量子一号流程。

`goto_xy` 输入为 `{"x_m": 0.2, "y_m": 0.0}`，保持原控制器的航向保持行为。
`move_forward` 输入为 `{"distance_m": 0.25}`。单位为米，Z 向上，状态四元数为 wxyz。
原 LineTracker、轮速映射、姿态保护、默认 15 mm 横向门槛及 20 mm 最终位置门槛保持不变。
同一小车最多执行一个动作；HTTP 线程只读缓存、排队或请求取消，主线程独占物理世界。
两个动作之间暂停物理推进，状态是最近一次物理测量，不是持续传感流。

这是 **本地开发接入服务，不是官方 Forge Gateway，也未实现 Dora Endpoint Wire**。
它遵循 Core 现有客户端使用的 Query/Action HTTP 路径，使用未修改的 `ForgeToolClient` 验证执行。
本模块尚未注册为 `paos skill start` 管理的 Skill，没有伪造 Node lock 或 RuntimeState。
下一阶段需把 Provider 接到匹配版本的 Forge/Gateway/Dora，再制作可安装 Skill Bundle。
完整取送货流程、原生接触抓取、AgentTask 验证和视频输出不在当前版本已实现范围内。

`cart` 配置使用既有工厂快照，在**未保存的 session 层**停用其他移动体、装配对象及旧图执行器，
只激活原小车控制器。保留工厂静态碰撞体；短距离测试不代表完整路线碰撞认证。
控制通过轮关节驱动目标实现，不在运动时写入根位姿、根速度或关节位置。
初始化采用原小车独立回归的南侧待机点 `[1.48, -4.45, 0.081572]` m、朝向 π/2，
可在本机配置中明确修改；不把快照中的 articulation 根节点变换当作实测底盘位置。
位姿只在原控制器初始化时设置，就绪前必须实测停稳。

## 文件布局与 Git

```text
a42/
  config.py, config.example.json   # 本机依赖与只读预检查
  contracts.py                    # Tool 定义、参数和单位
  runtime.py                      # 单资源动作队列、日志、取消和结果
  http_api.py                     # Core 客户端的本地 HTTP 接入边界
  isaac_backend.py                 # 主线程中的原生小车控制适配
  quanta_backend.py                # 原 CAD 双臂控制器和空托盘夹具
  cli.py, run.sh                  # 配置、启动、演示、打包
  tests/                          # 生命周期与原 Core 客户端测试
  local/                          # 已忽略：本机配置、链接、独立 Core 环境
```

资产、快照、原控制代码和 Isaac Sim 通过 `local/deps/` 符号链接引用。
本机配置不进 Git；运行数据通过 `local/output` 链接写到仓库外。
`package` 命令只导出本模块源码、测试、模板及说明，不跟随或打包任何本机链接。
源码包附带逐文件 SHA256 清单。这里的开发链接不作为正式 Skill 的 `required_assets`；
后续制作 Skill 时需按安装器的路径隔离约束明确声明外部环境依赖。
另一台机器需要重新 `configure`。快照若放在 `/dev/shm`，重启后必须恢复，不能把临时盘当备份。
快照内原有的绝对 USD 引用也必须可解析；运行时会检查依赖，不能仅移动两个入口 USD 文件。

## 配置当前 L20

在 Core 仓库根目录执行以下命令。`configure` 只创建本模块的 `local/`，已有配置时拒绝覆盖。

```bash
python3 -B -m data_collection_pcl configure \
  --project /path/to/robot-project \
  --source-root /path/to/robot-source-root \
  --recording /dev/shm/quanta_a42_shelf07/F19_continuous15_01 \
  --isaacsim /path/to/isaacsim-5.1.0 \
  --python-env /Embodied_AI/miniconda3/envs/internutopia311 \
  --output /path/to/run-output

python3 -B -m data_collection_pcl check
```

Core 和仿真使用不同 Python 环境，避免升级 Core 依赖时影响原 Isaac 环境：

```bash
python3 -m venv example/data-collection-pcl/data_collection_pcl/local/core_env
example/data-collection-pcl/data_collection_pcl/local/core_env/bin/python -m pip install -e .
```

## 启动与单动作演示

终端一在仓库根目录启动原生服务。每次使用新运行名，现有结果不会覆盖。

```bash
bash example/data-collection-pcl/data_collection_pcl/run.sh serve \
  --run-name cart_demo_01 --max-runtime-seconds 1800
```

首次加载场景可能需要数分钟。等待输出 `"status": "ready"`，或查询
`http://127.0.0.1:19142/health` 中的 `data.ready`。服务仅监听本机回环地址。

终端二通过**原 Core ForgeToolClient**提交一次前进动作：

```bash
example/data-collection-pcl/data_collection_pcl/local/core_env/bin/python -B \
  -m data_collection_pcl demo --distance 0.25 \
  --output /path/to/run-output/cart_demo_01/client_demo.json
```

演示客户端只 POST 一次动作，轮询状态并读取终态、实际到位误差和停稳结果。
没有 GUI 或视频；这是原生物理运动和 JSON/轨迹记录验收，不是可视化演示程序。
Ctrl+C / SIGTERM 会请求取消当前动作，测量停稳后关闭，不使用强制 kill 作为正常停止手段。

## 生命周期和结果

- Action：`POST /tools/{tool_id}:invoke` 返回 202、`invocation_id`、`attempt_id`。
- 状态：`GET /invocations/{id}`；结果：`GET /invocations/{id}/result`，未结束时返回 202。
- 取消：`POST /invocations/{id}/cancel`。受理响应含 `stopped=false`，只有物理停稳后才闭合结果。
- Query 经 `/tools/a42.cart/get_state:invoke` 返回，不接触 Isaac API。
- 每个动作必须提供非空 `caller_id`。相同身份和相同参数返回同一 invocation；身份复用但参数不同返回 409。
- 意图在运动前原子写盘并 fsync。动作失败或超时后发送零轮速并检查实际速度，不能把受理或超时当作停稳。
- 无法确认停止时记为 `unknown` 并禁止后续运动。重启发现未结束记录也标为 `unknown`，不会自动重发。
- 冷启动总是创建新的输出目录和 invocation 命名空间，不把新物理世界冒充旧世界恢复。

主要输出：`launch.json`、`invocations.json`、`backend.json`、`cart_measurements.jsonl`。
`backend.json` 在正常退出时重新校验原控制文件、资产及所有已组成 USD 层的 SHA256。

## 测试与源码包

无需 Isaac Sim 的测试使用测试专用 fake plant，覆盖并发拒绝、请求去重、取消、超时、
控制器失败、停止未知、崩溃恢复，以及原 Core 客户端的真实回环 HTTP 请求。
这些测试不代替真实 Isaac 运动验证。

```bash
example/data-collection-pcl/data_collection_pcl/local/core_env/bin/python -B -m unittest \
  data_collection_pcl.tests.test_runtime -v

python3 -B -m data_collection_pcl package \
  --output /path/to/run-output/a42-paos-integration-0.3.0.tar.gz
```

服务就绪后，可显式执行原生验收（会让小车实际移动）：

```bash
example/data-collection-pcl/data_collection_pcl/local/core_env/bin/python -B \
  -m data_collection_pcl.tests.accept_native \
  --output /path/to/run-output/cart_demo_01/native_acceptance.json
```

该命令验证前进、坐标移动、去重不重复推进物理、并发拒绝、运动中取消停稳及超时停稳。

## 量子一号取放配置（0.2.0）

量子一号继续使用原 `candidate_quanta_atomic.py` 与 `quanta_ex001_candidate.usdc`，
启动前校验固定版本哈希。原 IK、关节限位、总力矩上限、夹爪联动、底盘保护、
15 mm 抓取对齐门槛及 18 mm / 0.12 rad 放置门槛保留。
独立接入子类只实现已通过 A42 短测的“台外抬升、整形、接近”准备顺序，
不会改写原控制器文件。单一主线程推进 240 Hz 物理和载物同步。

试验对象是明确声明的 **750×625×12 mm 空托盘夹具**，不是完整的五零件装配载板。
机器人初始位置 `[2.15, -2.1, 0.015]` m，托盘初始位置 `[3.4, -2.1, 0.75]` m，
双方初始朝向均为 0。板面保留碰撞，托盘采用显式运动学刚体。
抓取后只让托盘跟随实测双手 TCP；它不代表接触力抓取或真实载荷动力学验收。
放置目标固定为本次初始夹具位姿，不接受任意外部位姿，不将托盘吸附到目标点。

在已有本机配置上增加一个忽略的依赖链接：

```bash
python3 -B -m data_collection_pcl configure-quanta \
  --candidate /path/to/quanta-cad-candidate
python3 -B -m data_collection_pcl check --backend quanta

bash example/data-collection-pcl/data_collection_pcl/run.sh serve --backend quanta \
  --run-name quanta_demo_01 --max-runtime-seconds 1800
```

等待 `status=ready` 后，在另一终端执行原生取放验收：

```bash
example/data-collection-pcl/data_collection_pcl/local/core_env/bin/python -B \
  -m data_collection_pcl.tests.accept_quanta \
  --output /path/to/run-output/quanta_demo_01/native_acceptance.json
```

该命令调用原 Core 客户端提交 `pick_tray({"lift_m":0.08})`、等待终态，再提交
`place_tray({})`。它验证实测抬升、放回误差、释放、请求去重以及非法归属转换的拒绝。
空手放置、持盘时再次抓取会返回 409，不推进物理。

可额外传入 `--interrupt-place`：完成一轮取放后再次抓取，在持盘放置过程中取消。
取消后保持实际附件归属并实测停稳，返回实际 `has_tray`、`tray_owner`、`recovery_required`。
任何已经进入抓放控制的失败、取消或超时都要求人工检查，并将服务置为不可继续运动；
不会自动释放、重试或拼接剩余步骤。关闭并检查后可用新运行名重新初始化。
在动作尚未开始时取消，不会更改托盘归属。

量子一号额外输出 `quanta_measurements.jsonl` 和 `source_calls.jsonl`。
正常退出仍逐项核对原源码、CAD 资产、快照和组成层哈希。

完整测试命令（不启动物理）：

```bash
example/data-collection-pcl/data_collection_pcl/local/core_env/bin/python -B -m unittest \
  data_collection_pcl.tests.test_runtime \
  data_collection_pcl.tests.test_quanta \
  data_collection_pcl.tests.test_profiles -v
```

[Native acceptance evidence / 原生验收记录](VALIDATION.md)
