# Data Collection-PCL 构建与登记

`data-collection-pcl` 使用 PhyAgentOS Core 的 Skill v2 归档格式，运行在 Forge 1 和 Dora 0.4.1 上。
Agent 从 Skill 发现 profile 的工具，通过同一个 Gateway 调用场景、机器人、视频或训练流程。
Node 的 Dora 端口、Endpoint 和 ToolSpec 分工参照 [LIBERO Benchmark Node](https://github.com/kirinLyu/benchmark-libero#node-endpoint-and-tool-api)。
归档和视频证据遵循 PhyAgentOS 平台的《Node 上传与登记》和《Skill 上传与登记》。

## Node、Endpoint 与 Tool

| Node 入口 | Dora 输入 → 输出 | Endpoint 与工具 |
| --- | --- | --- |
| `gateway`（平台依赖） | `tick`、`provider/to_gateway`、`scene/to_gateway` → `gateway/to_provider`、`gateway/to_scene` | 公共 Forge Gateway，读取所选 profile 的 `gateway.yaml` |
| `pcl_robot_provider` | `tick`、`from_gateway` → `to_gateway` | `a42.<robot>`。状态 Query、单机器人动作和工作台操作，例如 `a42.quanta.load_drawer_between_stations` |
| `pcl_scene_provider` | `heartbeat`、`from_gateway` → `to_gateway` | `isaac.scene`。资产检索、场景构建、求解、校验、墙地预设、量子一号路点预检、MP4 导出及 Franka 训练 |

启动配置随 Skill 发布。`profiles/<profile>/dataflow.yaml` 指定 `${FORGE_RUNTIME_BIN}/gateway`
和 `--config gateway.yaml`，同目录的 `gateway.yaml` 提供端口、工具定义和路由。公共 `gateway`
锁与已发布的 LIBERO `0.3.9-ubuntu20.1` 一致，见 [`gateway.lock.json`](gateway.lock.json)。
机器人节点包含动作执行模块，场景节点包含场景引擎、渲染器和 Kit 配置。两个业务 Node 原包的
`<entrypoint>/<entrypoint>` 是可执行启动器，运行时 Python 3.12 依赖见
[`requirements-node.lock`](requirements-node.lock)。构建用 `build.py` 固定的上游源代码提供 Forge Tool 协议模块。

## 构建

在 Linux x86_64 使用已有的 Core Python 环境构建，并给 Node 准备独立 Python 3.12 环境。
独立源码仓的环境准备见 [Data Collection-PCL README](../../README_zh.md)。

```bash
CODE=/path/to/data-collection-pcl/data_collection_pcl/skill_bundle
CORE_SOURCE=/path/to/PhyAgentOS-core
CORE_PYTHON=/path/to/core-venv/bin/python
export A42_BUILD_STATE=/path/to/a42-build
export PYTHONPATH="$(cd "$CODE/../.." && pwd)${PYTHONPATH:+:$PYTHONPATH}"

"$CORE_PYTHON" "$CODE/bootstrap.py" --state "$A42_BUILD_STATE" --python312 /path/to/python3.12
"$CORE_PYTHON" "$CODE/build.py" --core-source "$CORE_SOURCE" \
  --version 0.9.128 --build-name release-09128 --gateway-port 20073 \
  --resolver registry --with-scenes --with-training
```

完整构建的 `artifacts/` 产生 Skill 原包和两个业务 Node 原包，`build_receipt.json` 记录精确制品 ID、SHA 和版本。
业务 Node 的制品 ID 采用 `<名称>-<版本>-linux-x86_64`，完整归档 SHA-256 单独写入制品锁。
Skill 原包直接从 `skill.yaml`、`SKILL.md`、`profiles/`、启动检查与 `archive-manifest.json` 开始。
每个 Node 原包使用自身 `<entrypoint>/` 根目录，内有同名可执行入口。构建读取源码及锁定依赖，
技能样例视频、包外登记表单、部署配置、仿真软件和资产均由外部提供。

## 独立部署和验收

1. 在 Core 数据目录下创建 `deployments/data-collection-pcl/`，填入 [`runtime.example.env`](runtime.example.env)
   的配置并保存为 `runtime.env`。默认 Core 数据目录为 `~/.PhyAgentOS`。本地隔离实例使用该实例
   的配置文件所在目录。节点和启动检查从实例读取同一份部署文件。
2. 参考 [原生配置模板](../config.example.json)、[场景部署模板](../isaac_scene/deployment.example.json)
   和 [Demo 材质模板](demo_deployment.example.json) 配置原生机器人、Isaac Python、FFmpeg 和可访问的资产。
   原生配置里可以填绝对路径，或以原生配置文件为基准填相对路径。
   工厂取盘依赖 `quanta_factory_demo.py --prepare-from ... --synthesis-root ... --output ...` 准备托盘及支架，
   并将 `a42_demo` 合入场景配置。跨台工作流使用 `prepare_quanta_scene_assets.py` 或
   `prepare_r1pro_scene_assets.py` 补充各自资产，Franka 场景变体使用 `prepare_franka_variants.py`。
   仿真 SDK、项目原控制器、贴图、NFS 库、缓存和录像从部署环境读取。
   训练依赖见 [训练指南](LEARNING_zh.md)。
3. 平台 Node 已发布时，可用 Core 直接安装 Skill 原包并按锁拉取 Node。
   用本地制品验收时，设置 `A42_STATE_DIR` 指向隔离工作目录，给该目录准备 `instance/`
   及包含已安装 Dora 的 `bin/`。安装器读取两个本地业务 Node 原包，从资源平台获取已锁定的公共
   Gateway，再由 Core 通过临时索引校验安装。离线安装时可用 `--gateway-archive` 指定公共 Gateway 原包。

```bash
export A42_STATE_DIR=/path/to/a42-review
"$CORE_PYTHON" "$CODE/install.py" --receipt "$A42_BUILD_STATE/build_receipt.json" \
  --artifacts /path/to/relocated/artifacts
bash "$CODE/paos.sh" skill start data-collection-pcl --profile native-quanta-scene
bash "$CODE/paos.sh" agent --workspace "$A42_STATE_DIR/workspace" -m \
  '构造一个工厂场景，在里面放入量子一号机器人，实现走过去抓取托盘的任务'
bash "$CODE/paos.sh" skill stop data-collection-pcl
```

在运行前记录原包 SHA。工厂取盘需核对场景摆放、依赖、支撑、持盘停稳和 Forge 任务终态。
也可使用 [跨房间抽屉搬运请求](RESULTS_zh.md#可复现的自然语言请求) 验收接触、穿门、掉头、
放件关屉和原生视频导出。登记视频应来自本次执行，核对视频的源调用、轨迹 SHA 和可解码性。

## 节点产物交接

从 `0.9.122` 起，场景节点发布已校验的 USD 和布局，机器人节点发布已停稳的运动记录。
接收方用现有的 `scene_id` 和 `recording_id` 查自己的产物目录。调用参数和工具 ID
保持兼容。

| 目录 | 内容 | 发布条件 |
| --- | --- | --- |
| `scene_artifact_root/<scene_id>/` | `manifest.json`、`scene.usda`、`layout.json` | 依赖和承托校验通过，且布局求解通过。允许空房壳的执行方可读取单独标记的房壳 |
| `recording_artifact_root/<recording_id>/` | `manifest.json`、`native_scene/` 内的 USD、录制元数据及姿态样本 | 物理动作完成且实测停稳。清单固化场景 SHA-256、原 Forge 调用与本次轨迹 |

清单的 `version` 为整数 `1`，含 `kind`、`id`、`data` 和逐文件 SHA-256 与字节数。
目录以原子方式发布，同一 ID 的重复发布须有一致的内容。接收方验证文件和场景身份后，
保留原有的抓取、承托和停稳门槛。节点之间可共享目录，也可复制完整的产物子目录。
USD 中引用的外部模型与材质仍由部署机提供。以下路径用部署机上的绝对路径填写。

```json
{
  "scene_artifact_root": "/path/to/shared/scenes",
  "recording_artifact_root": "/path/to/shared/recordings"
}
```

将这两个字段加到场景部署 JSON。省略时沿用 `work_root/artifacts/scenes`
和 `work_root/artifacts/recordings`，所以现有预设可直接构建和启动。需要独立部署机器人时，
设置 `A42_SCENE_INPUT_CONFIG` 指向只含这两个目录和本机器人资产许可映射的 JSON。
录像节点可另外设置私有 `work_root`，从同一对产物目录打开场景与轨迹。

升级后，场景生产端在启动时补发原账本里已有的、SHA 仍与校验记录相符的场景。旧录像可在原
运行目录所在机器上导入，以保留原动作和轨迹的身份。

```bash
python -m data_collection_pcl.recording_artifact /path/to/previous/native_run /path/to/shared/recordings
```

## 平台表单

`prepare_registration.py` 从实际原包和构建回执生成两个业务 Node 的包外表单。
提供 `--run-evidence` 后还会生成 Skill 表单和 SHA 绑定记录。运行记录字段包括
`bundle_sha256`、`profile`、`task_id`、`task_status`、`video`、`video_sha256`、
`core_version`、`environment`、`task_goal`、`success_description`。`video` 可相对运行记录所在目录指定。

```bash
"$CORE_PYTHON" "$CODE/prepare_registration.py" \
  --build-receipt "$A42_BUILD_STATE/build_receipt.json" \
  --bundle "$A42_BUILD_STATE/artifacts/data-collection-pcl-0.9.128.tar.gz" \
  --github-url "$PCL_NODE_SOURCE_URL" \
  --run-evidence /path/to/run-evidence.json --output /path/to/registration
```

将 `PCL_NODE_SOURCE_URL` 设置为本项目的 GitHub 源码仓根地址。LIBERO 的登记使用
`https://github.com/PhyAgentOS/benchmark-libero` 作为源码地址，组织下的 `benchmark-libero`
仓库也承接对应的制品 Release。本项目用独立的源码仓和与 Node 分类匹配的发布仓。
[LIBERO 制品 Release](https://github.com/PhyAgentOS/benchmark-libero/releases)

先确认平台发布仓库名称和源码仓库地址，
然后登记尚未发布的依赖 Node。可复用制品 ID、版本、入口和
SHA 都与 Skill 锁一致的已发布 Node。再登记 Skill，上传原包并绑定本包成功运行的视频后提交审核。
管理员也可用平台文档的 `register-resource.py --spec ...` 流程登记，并核对 `completed: true` 和公开下载内容。
更新包字节需要新发布版本及对应的运行证据。`prepare_registration.py` 生成本地表单和证据绑定记录。
