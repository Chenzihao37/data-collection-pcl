# Data Collection-PCL 迁移

**复跑 A42 中央通道五机任务** 请使用[008 专用入口](A42_008_zh.md)，它会从私有 ZIP 安装已登记名称的 Skill 和锁定的 Node。

独立源码仓根目录包含 `data_collection_pcl/` 和 `portable/`。Agent 的技能说明位于
`data_collection_pcl/skill_bundle/SKILL.md`。使用此便携入口安装时，将分发的
`build_receipt.json` 放到源码仓根目录，将一个 Skill 和三个 Forge Node 原包放到同级的
`artifacts/`。生成的部署文件和作业保存在 `portable/.pcl-state`，也可以通过 `PCL_STATE` 指定目录。

## 安装

接收机使用 Linux x86_64、可用的 NVIDIA 驱动、PhyAgentOS Core 1.2.0 和
Forge Node Python 3.12。Core 可安装 [已验证的上游提交](https://github.com/PhyAgentOS/PhyAgentOS-core/tree/35d9c6de1b5208533a969dcce0ae763a86561c0c)。
Dora CLI 版本为 0.4.1。Isaac Sim、训练环境、原控制器、USD 资产及贴图按所用 profile
由部署机提供。

在独立源码工作区根目录执行。

```bash
cp portable/host.env.example portable/host.env
# 编辑 portable/host.env，把所需路径填成这台机器上的实际路径。
# 如已有符合 requirements-node.lock 的 Python 3.12 venv，可以填写 PCL_NODE_PYTHON。
bash portable/pcl.sh bootstrap-node
bash portable/pcl.sh install
bash portable/pcl.sh configure contact
bash portable/pcl.sh skill start data-collection-pcl --profile contact-workcell
bash portable/pcl.sh skill status data-collection-pcl
```

`bootstrap-node` 会联网下载固定版本的依赖。如果 Python 3.12 Node venv 和 Dora CLI
已分别通过 `PCL_NODE_PYTHON`、`PCL_DORA` 配好，可以直接执行 `install`。
安装使用分发的原包，逐个验证 Node SHA-256。Forge Gateway 的本地端口由制品的
启动配置指定。如果端口被占用，同一台机器上需要释放端口或改用另一个
`--gateway-port` 重新构建 Skill 原包。

`configure contact` 只需要 Isaac Sim 5.1、配套 Python 环境和三台机器人的源 USD。
需要能找到模板检查的源文件及 USD 递归引用。R1Pro 的 USD 仍需完整的 OmniGibson
机器人资产树。`PCL_GPU_LOCK` 要指向本机所有 Isaac 作业共用的锁文件。

`configure full` 用于完整场景、机器人任务、视频、Franka 训练。先停止这个隔离实例的
Skill，补齐 `host.env` 中 `Full deployment` 的路径，再切换 profile。

```bash
bash portable/pcl.sh skill stop data-collection-pcl
bash portable/pcl.sh configure full
bash portable/pcl.sh skill start data-collection-pcl --profile native-team-scene
bash portable/pcl.sh skill status data-collection-pcl
```

`scene.full.json` 列出了完整模式的逻辑资产 ID 和文件名。`PCL_LOCAL_ASSETS`
下可用目录软链接映射 `pick`、`factory`、`franka-desktop`、`franka-tabletop`、
`franka-fixtures`、`franka-variants`、`r1pro`、`quanta` 和 `apartment`。
这些链接由接收机建立。若使用不同的目录结构，也可编辑这份模板。
还要检查 USD 文件内部的引用和相对路径，以及资产授权。完整配置包含训练依赖路径。
仅需要场景求解时，可按源码的场景部署示例精简资产登记。

自然语言 Agent 需要在这个实例的 `instance/config.json` 中配置模型服务。
Forge 调用和本地配置检查可以独立于模型服务运行。模型凭据由使用者在本机填写。

## 照片和任务一起提交

`agent -m` 使用纯文本入口。有参考照片时，启动 `native-team-scene`，
在 `host.env` 设置 `PCL_ACDC_ROOT` 和匹配的视觉 Python 环境，再提交照片。

```bash
bash portable/pcl.sh agent --image /path/to/station.jpg \
  -m '参考照片重建工位，让 Franka 把取料台上的物块放到目标区。'
```

默认复用 ACDC 的照片识别、掩码和深度估计。PCL 用自己的 Forge 审核资产目录
按类别、承托方式和估计尺寸匹配 USD，然后构建、求解和校验。
该路径只需要感知权重，无需下载 ACDC 参考图片集和 BEHAVIOR 对象库。
`--candidate 1` 改为使用下一档合适的目录候选。尺寸相差过大的候选会筛掉。全景没有备用资产时会提示缺少合适候选。
输出记录识别结果、匹配候选和实际资产 ID。照片里的模型材质、精细朝向及墙面挂件
仍需要额外规则。普通对象和地面或桌面的关系通过几何求解校验。

### 联合检索 ACDC 预览和 PCL 资产

#### 从 PAOS Agent 直接处理上传照片

在宿主机的 `host.env` 中配置 `PCL_PHOTO_WORKSPACE` 和 `PCL_ACDC_ROOT`，
并按下文准备 ACDC 权重、预览档案及已授权的 BEHAVIOR 数据。PCL 资产、Isaac Sim
和所有外部依赖的绝对路径均由宿主机配置。PAOS Core 需要一个能读图和调用工具的模型。
如同一台机器同时运行多份团队实例，可用 `PCL_TEAM_PRIVATE_PORT` 为每份实例配置空闲端口。

```bash
bash portable/pcl.sh configure full
bash portable/pcl.sh skill start data-collection-pcl --profile native-team-scene
bash portable/pcl.sh skill status data-collection-pcl
```

把原始 PNG/JPEG 放入工作区的 `uploads/`。状态为 `running` 后，在一个新会话
执行以下命令。把文件名和任务换成这次上传的内容即可。
PAOS 的每个工作区保存一个活跃 Forge 任务。依次运行同一工作区里的独立测试。

```bash
source portable/host.env
bash portable/pcl.sh agent --workspace "$PCL_PHOTO_WORKSPACE" \
  --session "cli:photo-$(date +%s)" --logs --no-markdown \
  -m "根据 $PCL_PHOTO_WORKSPACE/uploads/room.png 重建这个房间，交付通过校验的场景 ID 和全屋预览图。"
```

Agent 读取图片、调用 `isaac.photo.match`、选择资产、求解和校验场景，再调用预览或
机器人执行工具。匹配器自动登记本次找到的 BEHAVIOR 候选。预览和执行证据会写入
工作区的 `results/`，相应 Forge 工具返回文件路径。BEHAVIOR 模型在 OmniGibson 内
以 `DatasetObject` 加载，登记的 USD 仅包含用于布局和承托求解的包围盒。
相机和场景尺寸来自图像估计。若需要米制精度，请在指令里提供至少一个尺寸参照。
若模型服务经常短时断线，可在 `host.env` 设定 `PCL_EXTEND_LLM_RETRIES=1`，
让本地 CLI 在同一轮内多次尝试暂时失败的模型调用。

#### 查看单张图像的匹配诊断

`--asset-source dual` 让 PAOS 从主图提取类别，再用 ACDC 的 GroundingDINO 和 SAM2
生成实际的物体掩码。可通过 `--caption` 指定类别，用于重复测试。该路线也适用于
照片中没有地板的桌面特写，掩码位置以像素记录。房间全景和桌面特写可通过文字说明
分别指定用途。尺度仍需台面尺寸或其他参照。

`PCL_ACDC_ARCHIVE` 默认指向 `$PCL_ACDC_ROOT/datasets/acdc_assets.zip`，按需从压缩包读取
候选预览。`PCL_DINOV2_SOURCE` 指向匹配权重的小型 DINOv2 源码 checkout，默认是
`$PCL_ACDC_ROOT/src/dinov2-7764ea0f912e53c92e82eb78a2a1631e92725fc8`。
官方 `dinov2_vits14_pretrain.pth` 放在 `$PCL_ACDC_ROOT/cache/torch/hub/checkpoints`。
`PCL_PHOTO_PREVIEW_INDEX` 默认读取 `$PCL_ACDC_ROOT/catalog/pcl-previews.json`。
索引可使用现有 `render_asset_previews.py` 输出的 `preview_index.json`，也可按 Forge 资产 ID
登记预览图路径数组。相对路径按索引所在目录解析。

```json
{"reference_white_bar": ["/path/to/registered-previews/white_bar_top.png"]}
```

```bash
bash portable/pcl.sh agent --asset-source dual --image desk.jpg --match-support surface \
  -m '识别这张桌面照片并联合检索资产，保留物体左右、前后关系。' --prepare-only
```

类别先筛候选，DINOv2 再比较物体蒙版裁剪和可读的资产预览，并用 ACDC 的多角度
预览复核入围模型。排序也参考物体颜色、长宽比和轮廓覆盖。`photo-matches.json`
记录两库候选、相似度、带可用 USD 的候选和分阶段耗时。`match-preview.png` 可直接对照。
PCL 目录中缺少预览的候选只出现在文字搜索结果中。
移除 `--prepare-only` 后，PAOS 会拿到这些结果继续场景构建。ACDC 压缩包提供预览和元数据，
对应几何来自独立的 BEHAVIOR-1K 数据。若
`$PCL_ACDC_ROOT/datasets/behavior-1k-assets-3.9.0.zip` 存在，联合检索会按 `category/model`
核对几何是否存在，`behavior_best` 给出排名最高且有对应几何的候选。可通过
`PCL_BEHAVIOR_ARCHIVE` 指定检索用的压缩包位置。`behavior_asset` 中的类别和模型编号用于
OmniGibson 的 `DatasetObject` 加载。Forge 使用注册过的 USD，可用 `--asset-map` 按
`category/model` 映射已有的可用资产 ID。

已下载的 BEHAVIOR 压缩包可用 `bash data_collection_pcl/acdc/prepare_assets.sh --behavior-only`
单独解包到 OmniGibson 的数据目录。使用者确认官方许可后，通过 OmniGibson 的官方安装程序
安装数据密钥。模型和许可凭据都留在宿主机的数据目录。

也可以用下面的诊断命令从联合检索的 `photo-matches.json` 重放指定候选。
`behavior-catalog` 将有对应几何的入围模型按需放到 OmniGibson 数据目录，并为 Forge
登记有实际尺寸的放置包围盒。用输出的 `catalog.json` 作为 `PCL_SCENE_CATALOG_OVERLAY`，
配置并启动 `native-team-scene`。把同时包含两库 ID 的新 `photo-matches.json` 和原始照片
交给同一个 PAOS Agent。

```bash
bash portable/pcl.sh behavior-catalog --report photo-matches.json \
  --catalog pcl-catalog.json --archive /path/to/behavior-1k-assets-3.9.0.zip \
  --licensed-data /path/to/omnigibson-data --output /mnt/data/reference-job \
  --support surface
```

Agent 用三张房间图先确定共用地标和承载桌，再把独立桌面图的物件布局转到台面上，
最后放置机械臂和取放工装。Forge 求解、校验后，`a42.sim.run_scene_plan` 在同一个
OmniGibson 会话加载两库资产并执行。带有 BEHAVIOR 模型的场景使用执行时的原生相机预览。

默认 ACDC 感知流程会调用视觉语言模型，把 `PCL_ACDC_GPT_KEY_FILE` 指向私有凭据文件。
若只需识别指定类别，可以使用本机模式。示范命令使用小型深度权重和 60° 假设水平视场角。

```bash
bash portable/pcl.sh acdc-doctor --local-perception --depth-backbone small --horizontal-fov 60
bash portable/pcl.sh agent --image /path/to/living_room.png --local-perception \
  --caption sofa --max-per-label 1 --depth-backbone small --horizontal-fov 60 \
  --prepare-only -m '根据照片生成沙发的参考场景。'
```

固定类别模式仍执行 GroundingDINO、SAM2 和 Depth Anything V2 模型推理，
类别来自 `--caption`。省略 `--horizontal-fov` 时使用 Perspective Fields。
小型深度权重下载地址见 [Depth Anything V2 官方模型卡](https://huggingface.co/depth-anything/Depth-Anything-V2-Metric-Hypersim-Small)。
把权重放到 `$PCL_ACDC_ROOT/checkpoints` 下。GroundingDINO 的 BERT 参数从检测器权重读取，
标准 BERT 配置和分词器文件通过 Hugging Face 缓存安装到 `$PCL_ACDC_ROOT/cache/huggingface`。
`--prepare-only` 停在场景校验这一步，移除此选项后需在同一个 PAOS 实例配置可用的
Agent 模型，用于完成后续机器人物理动作。

### 同一场景的补充视角

将最能看清布局的一张放在 `--image`，其余视角逐个传给 `--supplementary-image`。
ACDC 只读取主图。Agent 用支持图像的模型逐张查看补充图，补齐被挡住的物体、
朝向和空间关系，并给同一个物体保留一个 ID。图片和主图观测会在作业目录的
`references.json` 中登记。照片估计、用户提供的实测尺寸和选用 USD 的几何尺寸
需要分别记录。对单张图也可显式使用 `--semantic-reference`。

相向拍摄时，在指令中写明每张照片看向哪一端，并指认贯穿两张图的共同地标。
例如“图 A 在吧台端朝卡座端看，图 B 在卡座端朝吧台端看。两张图里的白板是同一块，
在同一条长墙上。请先统一房间坐标，再摆家具，并检查吧台与卡座是否位于两端。”

```bash
bash portable/pcl.sh agent --image main.jpg \
  --supplementary-image left.jpg --supplementary-image right.jpg \
  --local-perception --caption sofa --caption table --depth-backbone small \
  -m '参考这些照片构造休息区，保留每张桌子的相对位置，让固定的 Franka 在吧台上取放方块。'
```

使用 `--prepare-only` 可先得到主图观测和参考图清单。已有语义布局时，添加
`--reference-layout layout.json --prepare-only` 复验场景。该文件采用
`isaac.scene.build` 的 `{"layout": {...}}` 格式。已有主图感知结果时可以同时用
`--from-observations` 复用观测文件。

场景可在添加机器人前统一缩放。在布局中设置 `"scene_scale": {"factor": 0.75}`，
或者用 `"scene_scale": {"height_targets": [...]}` 让 Forge 选择合适的比例。
每个高度条件给出 `height_m`、`target_min_m` 和 `target_max_m`，单位是米。
这些是台面高度，目标范围应已扣除固定夹具高度和方块半高。Forge 取各条件共同
允许的比例，再缩放房间、家具、开口和相机。求解后的布局以实际米制坐标返回，
`isaac.scene.inspect` 的 `entity_bounds_m` 可读出模型的实际边界。
后续编辑应保留已返回的实例缩放，再放入原尺寸机器人和工装。
做域随机化时可以改变房间尺寸、采用经审核的家具替代品或更换材质种子，每个变体需重新
检查承托关系、可达性和实际动作结果。

### 使用外部库标签检索

将 `PCL_SCENE_CATALOG_OVERLAY` 指向一个私有 JSON，随后运行 `configure full`。
该文件可提供 `catalogs.semantic` 的只读 SQLite `path`、`entrypoint_roots` 和
按原始索引 `logical_id` 登记的 `approved_assets`。每条登记需给出 `source_library`、
`license_status`、`asset_scope`、`support_mode`、`allowed_use_scope` 和 `attribution`。
带路径字符的索引 ID 可通过登记项的 `asset_id` 映射成短 ID。可在同一 JSON 的
`asset_tags` 中按 Forge ID 追加标签数组，例如 `["lounge", "round", "white"]`。
`assets` 可登记本机已审核的专用模型，字段与 `scene.full.json` 一致。
登记项可用实测 `size_m` 补充缺失的尺寸。源 USD 未声明单位时，可登记核对过的
`meters_per_unit`，使场景仍按米摆放。原库的别名、用途、风格、材质和颜色标签也会返回。
部署只引用外部文件。

让 Agent 调用 `isaac.asset.search` 时可提供如下条件。

```json
{"query":"table", "source":"semantic", "support_mode":"floor",
 "required_tags":["lounge", "round"], "max_size_m":[0.85, 0.85, 0.78], "variant_seed":42}
```

同一种子复现候选顺序。种子只影响满足筛选条件且相关度并列的候选；需要明确换款时，
用 `exclude_asset_ids` 排除上一款，并检查新模型的承托和尺寸。

### 转移照片里的桌面布局

先选一张有实际桌面尺寸和高度的仿真工作台。用孔阵列、标记或四角给出至少四个
非共线的对应点。对每个物件记录与桌面接触的位置，需要保留朝向时再提供一条
可见的水平轴。照片缺少尺度参照时，按目标桌面尺寸确定比例，并在记录中标明。

`tabletop-layout` 读取带 `layout` 的参考 JSON。布局里先放好工作台，用
`table_id` 指定其 ID。输入还包括 `table_size_m`、`table_top_z_m`、
`image_size_px` 和 `calibration.anchors`。每个锚点由 `pixel` 和以桌心
为原点的 `table_xy_m` 组成。每个 `objects` 条目至少有 `id`、`asset_id`
和 `contact_px`，可选的 `axis_px` 给出朝向的两个像素端点。

```bash
bash portable/pcl.sh tabletop-layout tabletop-reference.json \
  --output tabletop-layout.json --provenance tabletop-provenance.json
bash portable/pcl.sh acdc-submit tabletop-layout.json
```

命令使用视觉环境中的 NumPy，把桌面接触点投影到仿真桌面并为物件指定承托关系。
Forge 校验实际摆放后，再用新的场景 ID 安排机器人的取放。

## 可选的 ACDC 原版资产路线

`agent --image ... --asset-source upstream` 使用 ACDC 的全套匹配与场景生成。
该路径依照 [ACDC 官方说明](https://github.com/cremebrule/digital-cousins) 配置
ACDC/BEHAVIOR 资产包和授权密钥。用 `acdc-doctor --upstream-assets` 检查。
将已生成的 `scene_0_info.json` 和 `scene_0_graph.json` 导入 PCL 时，按
`category/model` 设置对应的已登记资产 ID。

```bash
bash portable/pcl.sh acdc --scene scene_0_info.json --graph scene_0_graph.json \
  --asset-map asset-map.json --floor-size 8 6 --output layout.json \
  --provenance acdc-provenance.json
bash portable/pcl.sh acdc-submit layout.json
```

可显式设置 `category/*` 作为该类别的回退映射。导入采用登记 USD 的尺寸，
并在 provenance JSON 中记录 ACDC 的原始缩放、包围盒和采用的映射。
