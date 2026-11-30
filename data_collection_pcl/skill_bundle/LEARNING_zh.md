# Franka 采集、训练和评估

`data-collection-pcl` 的 `franka-learning` profile 通过现有 Forge Gateway 暴露
`a42.learning.train_franka`。它提交一个异步实验，Scene Provider 用原有任务队列、
GPU 锁、取消流程和制品登记机制管理 Isaac Sim 子进程。训练程序随 Scene Provider 原包交付。

## 运行

按照 [Skill 发布指南](PUBLISHING_zh.md) 配置 Core 独立实例和 Node 依赖。构建时启用训练。

```bash
"$CORE_PYTHON" "$CODE/build.py" --version 0.9.54 --build-name franka-learning \
  --resolver registry --with-scenes --with-training
```

在 `ISAAC_SCENE_DEPLOYMENT` 指向的外部配置中加入
`"a42_learning": {"python_dependencies": "/path/to/training-python-libs"}`。
训练 Worker 使用 `A42_NATIVE_CONFIG` 中现有的 Isaac Sim、Franka 模型和 Python 环境。
用原生配置中的 Python 安装 [训练依赖清单](requirements-learning.lock)，目标是单独的
`python_dependencies` 目录。PyTorch、NumPy、Pillow 和桌面运行库由原生环境提供。
验收环境使用 Isaac Sim 5.1、Python 3.11 和预装 PyTorch。

```bash
"$NATIVE_PYTHON" -m pip install --no-deps --target /path/to/training-python-libs \
  -r "$CODE/requirements-learning.lock"
"$CORE_PYTHON" "$CODE/install.py" --receipt "$A42_BUILD_STATE/build_receipt.json"
bash "$CODE/paos.sh" skill start data-collection-pcl --profile franka-learning
bash "$CODE/paos.sh" agent -m \
  '在工厂工位里让 Franka 把物块从取料台放到目标台，采集 20 次成功示教，分别训练模仿学习和强化学习策略，并在未见过的工位上评估。'
bash "$CODE/paos.sh" skill stop data-collection-pcl
```

## 交付与评估

默认采集 20 次通过 PhysX 双指接触、抬升、放置和释放检查的示教，再训练 BC。
PPO 以 BC 策略初始化并在训练布局上在线交互 128 个决策步。策略每步选择一个末端目标、
夹爪开闭与是否保持关节位姿。低层沿用已有 RMPFlow 和关节驱动。
状态输入包括实测物块位置、目标位、关节状态和决策时间。

两个检查点使用同一组 8 个留出工位评估。训练用取料 X 范围为 0.293–0.313 米，
评估为 0.315–0.330 米，每轮同时采样取料 Y、目标台位置和目标相对距离。
这些结果衡量同一取放任务在该参数范围内的泛化。

| 默认制品 | 内容 |
| --- | --- |
| `dataset.npz` | 成功示教的观测、动作、下一观测、奖励、物理步号、终止标记、种子和回合边界 |
| `bc.zip`、`ppo.zip` | 可通过 Stable-Baselines3 加载的两个策略检查点 |
| `evaluation.json` | 采集统计、任务定义、保留种子、训练记录、两套策略逐轮结果和实测回放数据 |

示教验收和策略评估都使用接触与物体运动测量。数据集为仿真状态与动作。
Forge 终态返回上述四个本机路径和制品 SHA256。
