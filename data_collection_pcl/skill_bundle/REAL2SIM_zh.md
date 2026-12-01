# Real2Sim Skill 本机接入

`real2sim-scene` 由现有 Skill 构建器在提供 `real2sim` 部署配置时生成。它共用
Forge、场景服务、资产目录和 ACDC 照片检索。各神经后端由各自的 Python 运行，
Isaac 使用原有运行环境。模型动作与渲染共用同一 GPU 文件锁。

## 部署配置

以本机已有的 `scene.json` 为基础，为重复部署分配独立的工作目录、端口及
PAOS 实例目录。`real2sim` 包含以下字段。

| 字段 | 内容 |
| --- | --- |
| `uploads` | 操作员暂存 JPEG、PNG、PLY、GLB 或 OBJ 的绝对目录 |
| `geometry_python` | 包含 Pillow、NumPy、trimesh 和 OpenUSD 的 CPU Python |
| `scripts_dir` | 已验证的模型 runner 和 `mesh_to_usd.py` 所在目录 |
| `model_environment` | 公共本地缓存路径，如 `TORCH_HOME` 和 `HF_HOME` |
| `models` | 已通过推理验收的后端，每项包含 `python`、`runner`、`repo`、`weights` 和可选 `options`、`environment` |

模型键为 `moge`、`mapanything`、`hunyuan_shape` 和可选的 `hunyuan_paint`。
构建器根据模型键发布对应工具。以 `build.py --scene-deployment /path/to/scene.json`
生成 Skill，使用 `install.py --receipt /path/to/build_receipt.json` 安装，在部署文件
`runtime.env` 设置 `ISAAC_SCENE_DEPLOYMENT`，再执行
`paos.sh skill start data-collection-pcl --profile real2sim-scene`。部署时使用与构建
一致的模型键。工作目录需支持 SQLite 文件锁。

## 工具接口

| 工具 | 主要输入 | 主要输出 |
| --- | --- | --- |
| `isaac.geometry.single_view` | `image` 上传文件名 | 深度、法向、OpenCV 相机内参、相机系 PLY |
| `isaac.geometry.multi_view` | `images` 有序的 2–6 个有重叠的照片文件名 | 统一 PLY、逐视角深度、相机内参、相机到世界位姿 |
| `isaac.geometry.process` | PLY 文件名或点云产物 ID，可选刚体变换、长度比例及 Z-up 区域 | 变换后的 PLY、AABB、PCA 定向包围盒、分区平面及残差 |
| `isaac.asset.image_to_3d` | `image`，可选同图 ACDC `mask_artifact_id` | 原生模型坐标的 GLB、OBJ 和推理回执 |
| `isaac.asset.texture` | `image` 与源 OBJ 产物 ID，可选同图 mask | 经回读校验的 PBR GLB，取决于部署中是否发布纹理后端 |
| `isaac.asset.procedural` | 精确米制尺寸、形状、RGB | Z-up、底面中心原点的圆柱或方盒 GLB |
| `isaac.asset.convert` | GLB/OBJ 文件名或网格 ID、源上轴、碰撞选项、可选目标高度或米制比例 | 米制 Z-up USD、尺寸、纹理依赖、可选凸包和质量/摩擦/恢复系数 |
| `isaac.asset.register` | USD 产物 ID、名称、支撑方式、可选标签 | 可供 `isaac.asset.search`、`isaac.scene.build` 和 `isaac.scene.edit` 使用的资产 ID |

各动作返回运行 ID、后端、耗时、坐标系、单位及带路径和 SHA-256 的产物列表。
路径指向节点本机文件。组合下一步时可传产物 ID。服务验证配对的照片和分割，
检查产物类型，并在作业成功后发布资产。失败可查询 Forge 状态和作业目录的
`receipt.json`、`worker.log`。动作支持取消，排队时间计入调用时限。

MoGe-2 与 MapAnything 的长度为模型预测的米。需要实测约束时，应先校准比例与
坐标。平面工具以调用者提供的区域和上轴为先验，回执中记录内点数与残差。
程序化对象默认按输入米制尺寸。生成网格可按目标高度校准，USD 资产以底面中心
为原点，碰撞凸包与外观网格分别用于接触和显示。
