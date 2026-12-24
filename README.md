<div align="center">

# 🤖 Roll-JEPA for ReBot B601 RS

**双相机 · 红色方块叠到绿色方块上 · 单任务**

[原生 Roll-JEPA](https://github.com/teee000/Roll-JEPA/tree/e8c281cbd64df4fc33ad97173752befaac7a69e2) · [原始示范](https://huggingface.co/datasets/Wangzhaowu/rebot_b601_rs_single_arm_block_stacking) · [异机交接](DEPLOYMENT_HANDOFF_ZH.md) · [MuJoCo](rebot_rs_sim/README.md) · [实机接口](rebot_rs_deploy/README.md)

</div>

---

> **当前进度**　仓库统一使用 `main`。当前任务编号为 `0`，只学习抓取红块并放到绿块上。保留 60 条原始示范，另生成一套红叠绿数据。尚未开始本轮训练，没有可用于该任务的新权重、闭环评测或真机成功率。

## 1. 🦾 平台与动作

| 项目 | 内容 |
| --- | --- |
| 平台 | Seeed Studio ReBot B601 RS 右臂，六个关节和连续夹爪 |
| 观测 | 主相机 `main`、腕相机 `wrist`、7 维关节读数，单位为度 |
| 数据频率 | 25 Hz，两个机位共用同一时间轴 |
| 任务 | `task_00_stack_the_red_block_on_the_green_block`，模型只接受任务 ID 0 |
| 动作 | 每次预测 16 × 7 个绝对角度，包含夹爪。实机与仿真控制配置单独管理执行长度 |

## 2. 🧠 官方训练实现

![共享编码器与未来特征预测](assets/dual_cam_training_arch.svg)

训练入口、数据加载器、图像预处理、模型、损失和训练工具直接使用上游提交 `e8c281c` 的文件。两路图像共用 ResNet-18 和适配器，各输出 384 维特征。模型将它们与任务嵌入、当前关节状态拼接，预测动作。训练时还用动作分四步预测未来视觉特征。

[ReBot 配置](configs/rebot_b601_dual_roll_jepa.yaml) 继承官方 `libero_unfreeze30_roll_jepa.yaml` 的模型和训练参数，仅替换数据套件、路径、双相机并注明 LetterBox。官方配置中的训练参数是待讨论的模板，未根据硬件或本次示范量确定。未引入相机随机遮挡、本体扰动、增量动作、额外夹爪加权或自定义双门禁。

## 3. 📦 数据组成

| 划分 | 示范 | 同步时间步 | 用途 |
| --- | ---: | ---: | --- |
| `demo_clean` | 49 | 29,107 | 唯一训练来源和归一化统计来源 |
| `demo_val` | 11 | 6,078 | 保留原分组，同样统一为红叠绿 |
| 合计 | 60 | 35,185 | 70,370 张双机位图像，每条轨迹只保留一份 |

- `data/rebot_b601_rs_single_arm_block_stacking/` 是原始 LeRobot 数据，包含真实视频、Parquet 和元数据。转换程序只读该目录。
- `data/rebot_b601_rs_red_green/` 是新数据集。55 条重新配色，原本就是红叠绿的 5 条保持图像不变。每条轨迹沿用原始编号、状态和动作。多块场景对干扰块做互斥映射，避免目标色冲突。
- 两个机位从 640×480 等比缩小到 224×168，上下各补 28 行 RGB `(114,114,114)`。训练直接读取已补边的 224×224 RGB，单条观测形状 `[2,3,224,224]`。实机和仿真在 [ReBot 输入模块](utils/rebot_images.py) 中补边。HDF5 回放不重复补边。
- 打开本机 `data/rebot_b601_rs_red_green/review/index.html` 逐帧查看 60 条对照视频。左侧原配色，右侧目标配色，上排主相机，下排腕相机。`review/quality/` 存放独立审核结果。MP4 用于目视复查，数值检查直接读取 HDF5。

### 本批数据的检查结果

2026 年 12 月 24 日对 `red_green_letterbox_v1` 复验。逐文件检查 60 条双机位画面、分割、任务、动作、本体和灰边。另检查 8,841 帧搬运画面、1,856 帧主相机和 2,115 帧腕相机接触画面，以及 14 个干扰块。EP26 第 136、137 帧触发原色检测，放大复核后确认是保留的桌面木纹。最终未留待处理告警。审核覆盖关键位置和时间段，不能保证每个像素都完全无混色。

60 个对照视频均按 25 FPS 完整解码并核对总帧数。复核可查看本地 `review/quality/summary.json` 和逐条图像。仓库仅保留数据处理、检查脚本和说明。

## 4. 🔍 数据复现与审核

以下命令仅用于**全新数据目录**。已有审核数据的机器直接查看审核页，不要原地覆盖。Git 仓库不包含原始视频、转换后的 HDF5 或本地审核视频。

在项目根目录使用 Python 3.10 环境，安装匹配平台的 PyTorch、torchvision，以及 NumPy、OpenCV、h5py、pandas、pyarrow、OmegaConf、tqdm、SciPy。导出视频还需带 libx264 的 FFmpeg 与 ffprobe。

```bash
# 将上方链接中的原始数据放在 data/rebot_b601_rs_single_arm_block_stacking/
.venv/bin/python scripts/convert_rebot_lerobot_to_hdf5.py --resize_mode letterbox
.venv/bin/python scripts/generate_red_green.py
.venv/bin/python scripts/audit_red_green.py
.venv/bin/python scripts/export_red_green_review.py
.venv/bin/python -m unittest discover -s tests
```

首步生成的 `data/rebot_b601_rs_hdf5_224_letterbox/` 是可重建的原色中间目录，重建、复审和视频导出时需要。确认新数据完备后可移除该目录。对原始数据的完整性校验在项目根目录执行 `sha256sum -c data/rebot_b601_rs_red_green/review/ORIGINAL.sha256`，清单来自本机转换前的快照。审核完成后，本机另存了红叠绿数据的校验清单。可在新数据集根目录运行 `sha256sum -c SHA256SUMS`，核对 60 份 HDF5 与统计、任务表。上述本机清单只用于核验对应批次，重新导出后应重新审核。

## 5. 📁 实验管理

后续使用原生 `train_roll_jepa.py` 时，明确指定 `--config configs/rebot_b601_dual_roll_jepa.yaml` 和 `--save_dir runs/train`。不传 `--resume`。原生入口保留上游默认路径，直接用默认参数不能选中本项目的配置。训练参数确定后再启动。

各类结果统一写入 [runs/](runs/README.md)。训练使用 `runs/train/`，MuJoCo 使用 `runs/sim/`，实机、回放和预览使用 `runs/real/`。本次数据审核只验证示范和输入格式，不能据此判断策略的抓取或叠放成功率。
