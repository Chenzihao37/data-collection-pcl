# Data Collection-PCL

**A42 五机接力上料（008）** 见[部署、复跑与验收](portable/A42_008_zh.md)。新 profile `native-a42-fleet` 沿用一个 Skill、两个业务 Node 和公共 Gateway。配套运行包单独分发。

[English](README.md) | 简体中文

`data-collection-pcl` 通过 Forge 生成 Isaac Sim 场景、执行机器人任务和导出实测轨迹视频。Franka 训练配置
支持采集示教、训练 BC 和 PPO，并在留出工位评估两套策略。

[Skill 指令](data_collection_pcl/skill_bundle/SKILL.md)和
[构建部署指南](data_collection_pcl/skill_bundle/PUBLISHING_zh.md)位于 `data_collection_pcl/` 下，
同目录也包含节点源码和测试。
完整构建产出一个 manifest v2 Skill 原包和两个业务 Node 原包，由 Core 安装器安装。Skill 锁定平台
已发布的公共 `gateway` 1.1.0。已审核资产库、原机器人控制器和 Isaac Sim 由部署环境提供。

## Node 接口

| 入口 | Dora 输入与输出 | Tool 职责 |
| --- | --- | --- |
| `gateway`（平台依赖） | `tick` 和节点回执输入，Tool 请求输出 | 公共 Forge Gateway，读取 Skill 各 profile 随包发布的 `gateway.yaml` |
| `pcl_robot_provider` | `tick`、`from_gateway` → `to_gateway` | 按 profile 提供 `a42.*` 状态、操纵和场景执行工具 |
| `pcl_scene_provider` | `heartbeat`、`from_gateway` → `to_gateway` | 场景、资产和制品查询，场景操作、视频导出和训练 |

构建生成的 profile 包含确切的 Dora 连线和 Gateway ToolSpec。验收版本使用 Core 1.2.0、
Forge 1 和 Dora 0.4.1。

通过共享目录交接的场景和录像使用带版本与完整性校验的产物清单。进程可以用不同的工作目录和
部署文件。具体接口和旧数据迁移见[节点产物交接](data_collection_pcl/skill_bundle/PUBLISHING_zh.md#节点产物交接)。

## 构建和安装

使用 Linux x86_64、装有 PhyAgentOS 1.2.0 的 Core 环境，以及用于创建 Node 环境的 Python 3.12。
另检出[已验收的 Core 源码](https://github.com/PhyAgentOS/PhyAgentOS-core/tree/35d9c6de1b5208533a969dcce0ae763a86561c0c)，
构建时使用其中的官方打包器。激活 Core 环境后，在本源码仓根目录执行。

```bash
PCL_SKILL_SOURCE="$PWD/data_collection_pcl/skill_bundle"
PCL_CORE_SOURCE=/absolute/path/to/PhyAgentOS-core
export A42_BUILD_STATE=/absolute/path/to/data-collection-pcl-review
export A42_STATE_DIR="$A42_BUILD_STATE"
export A42_CORE_PYTHON="$(command -v python)"

python "$PCL_SKILL_SOURCE/bootstrap.py" --state "$A42_BUILD_STATE" --python312 /absolute/path/to/python3.12
python "$PCL_SKILL_SOURCE/build.py" --core-source "$PCL_CORE_SOURCE" \
  --version 0.9.128 --build-name pcl-review --gateway-port 20073 \
  --resolver registry --with-scenes --with-training
python "$PCL_SKILL_SOURCE/install.py" --receipt "$A42_BUILD_STATE/build_receipt.json"
bash "$PCL_SKILL_SOURCE/paos.sh" skill inspect data-collection-pcl
```

按[运行环境模板](data_collection_pcl/skill_bundle/runtime.example.env)和部署指南，在 Core 实例数据目录下
配置 `deployments/data-collection-pcl/runtime.env`。上述命令使用的数据目录为 `$A42_STATE_DIR/instance`。
运行 Agent 前，在同一个 Core 实例配置模型服务。

```bash
bash "$PCL_SKILL_SOURCE/paos.sh" skill start data-collection-pcl --profile native-quanta-scene
bash "$PCL_SKILL_SOURCE/paos.sh" agent -m \
  '构造一个有两个相邻房间的工厂，让量子一号从隔壁拿物块，带回来放进抽屉并关好，输出一个 MP4。'
bash "$PCL_SKILL_SOURCE/paos.sh" skill stop data-collection-pcl
```

Agent 根据求解后的门洞和工位位置选择路点，先检查能否通行，再调用一次完整的抽屉搬运技能。
从执行结果核对抓取接触、带件行驶、抽屉闭合和物块承托。视频通过来源调用 ID 和轨迹 SHA 对应
到这次执行。其他任务及实测结果见[成果与验收](data_collection_pcl/skill_bundle/RESULTS_zh.md)。
