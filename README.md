<div align="center">

# 🤖 Roll-JEPA for ReBot B601 RS

**Seeed Studio ReBot B601 RS 双目 Roll-JEPA 训练与 25Hz 真机部署**

[![Robot](https://img.shields.io/badge/Robot-Seeed%20ReBot%20B601%20RS-0ea5e9?style=flat-square)](https://www.seeedstudio.com/)
[![Dataset](https://img.shields.io/badge/Dataset-LeRobot%20v3.0-f59e0b?style=flat-square)](https://huggingface.co/datasets/Wangzhaowu/rebot_b601_rs_single_arm_block_stacking)
[![Control](https://img.shields.io/badge/Control-25Hz%207--DoF%20MIT%20%2B%20Official%20IK-10b981?style=flat-square)](#5-部署方案)
[![Upstream](https://img.shields.io/badge/Based%20on-Roll--JEPA-6366f1?style=flat-square)](https://github.com/teee000/Roll-JEPA)

</div>

---

## 1. 🦾 机械臂平台

| 项目 | 参数 |
| :--- | :--- |
| **型号** | Seeed Studio **ReBot B601 RS**（右臂 `rebot_b601_rs_right`） |
| **自由度** | 6-DoF 机械臂 + 1-DoF 平行夹爪（`shoulder_pan`, `shoulder_lift`, `elbow_flex`, `wrist_flex`, `wrist_yaw`, `wrist_roll`, `gripper`） |
| **控制空间** | 7D **绝对关节角（degrees）**；夹爪 `0.0° ~ 310.12°`（不二值化） |
| **驱动通信** | `SocketCAN`（`can0`）· **MIT 模式** · 25Hz 闭环 |
| **双目相机** | `main`（全局）+ `wrist`（腕部），`640×480` → `224×224` RGB |

---

## 2. 🧠 训练双目框架

双目共享同一套预训练 ResNet-18 + 3 层 Adapter（输出 `768D`），训练时经 4 步 BPTT 预测器对齐未来潜变量，**推理时丢弃预测器**。

![双目 Roll-JEPA 训练架构](assets/dual_cam_training_arch.svg)

---

## 3. 🚀 真机部署框架

独立部署工程位于 [`rebot_rs_deploy/`](rebot_rs_deploy/)：策略主路径直出 7D 关节角；笛卡尔/末端需求严格走 **官方 IK**（严禁自写 IK）；所有指令经 `JointSafetyGuard` 限幅下发。

![ReBot B601 RS 25Hz 真机部署架构](assets/rebot_rs_deploy_arch.svg)

---

## 4. 📦 数据来源与训练

* **数据集**：[`Wangzhaowu/rebot_b601_rs_single_arm_block_stacking`](https://huggingface.co/datasets/Wangzhaowu/rebot_b601_rs_single_arm_block_stacking)（LeRobot v3.0，VR 遥操作录制，60 条轨迹 / 35,185 帧 / 25 FPS / 20 个积木叠放颜色对）。
* **预处理与划分**：`640×480` → `224×224`（`INTER_AREA`），49 条训练（29,107 帧，覆盖全部 20 任务）+ 11 条验证，仅训练集计算 `min/max` 归一化。
* **训练策略**：预训练 ResNet-18（前 19 epoch 冻结，第 20 epoch 解冻），`batch_size=48`，`50 epochs`，BF16 + Fused AdamW，配置见 [`configs/rebot_b601_dual_roll_jepa.yaml`](configs/rebot_b601_dual_roll_jepa.yaml)。

```bash
# 1. 环境与数据
uv venv .venv --python 3.10
uv pip install --python .venv/bin/python --extra-index-url https://download.pytorch.org/whl/cu128 \
  --index-strategy unsafe-best-match \
  torch torchvision omegaconf h5py numpy pandas opencv-python-headless tqdm pyarrow av matplotlib imageio pyyaml
hf download Wangzhaowu/rebot_b601_rs_single_arm_block_stacking --repo-type dataset --local-dir data/rebot_b601_rs_single_arm_block_stacking

# 2. 转 224×224 HDF5 + 训练
.venv/bin/python scripts/convert_rebot_lerobot_to_hdf5.py
mkdir -p checkpoints/rebot_b601_dual_v1/logs
.venv/bin/python -u train_roll_jepa.py --config configs/rebot_b601_dual_roll_jepa.yaml --save_dir checkpoints --run_name rebot_b601_dual_v1 2>&1 | tee checkpoints/rebot_b601_dual_v1/logs/train.log

# 3. 离线角度 MAE 验证与绘图评估
.venv/bin/python scripts/eval_rebot_offline.py --config checkpoints/rebot_b601_dual_v1/config_roll_jepa.yaml --checkpoint checkpoints/rebot_b601_dual_v1/checkpoint_epoch_50.pt --output_json checkpoints/rebot_b601_dual_v1/eval_offline_epoch_50.json
.venv/bin/python scripts/report_training_progress.py --train_log checkpoints/rebot_b601_dual_v1/logs/train.log --eval_dir checkpoints/rebot_b601_dual_v1 --output_dir checkpoints/rebot_b601_dual_v1/report
```

---

## 5. 🔧 部署方案

详见 [`rebot_rs_deploy/README.md`](rebot_rs_deploy/README.md)，按 **合成帧演练 → HDF5 回放 → 真机上电** 三步上线：

```bash
# 1. 无硬件演练
.venv/bin/python rebot_rs_deploy/infer_rebot_rs.py --deploy_config rebot_rs_deploy/config_rebot_rs.yaml --checkpoint checkpoints/rebot_b601_dual_v1/checkpoint_epoch_50.pt --task 0 --dry_run --max_steps 50

# 2. 离线 HDF5 回放校验
.venv/bin/python rebot_rs_deploy/infer_rebot_rs.py --deploy_config rebot_rs_deploy/config_rebot_rs.yaml --checkpoint checkpoints/rebot_b601_dual_v1/checkpoint_epoch_50.pt --task 0 --dry_run --replay_hdf5 data/rebot_b601_rs_hdf5_224/rebot_b601_rs/<task_slug>/demo_val/data/episode_XXXXX.hdf5

# 3. 真机 25Hz 闭环推理（支持 ID / 中英文任务名）
.venv/bin/python rebot_rs_deploy/infer_rebot_rs.py --deploy_config rebot_rs_deploy/config_rebot_rs.yaml --checkpoint checkpoints/rebot_b601_dual_v1/checkpoint_epoch_50.pt --task "将浅蓝色方块叠放到绿色方块上"
```

---

## 6. 📊 实验结果与权重

在同一 **11 条纯净原色验证轨迹（6,078 帧）** 上评测，**Exp 02（20 组离线换色扩增）** 相比 **Exp 01（60 条原色基线）** 臂关节误差大幅下降 **25.8% ~ 32.5%**，全部 6 个臂关节误差均低于 `2.85°`：

| 实验 / Checkpoint | Val Total Loss | 6 臂关节 MAE (Step-0 / Exec-8) | 夹爪 MAE (Step-0 / Exec-8) | 推理权重（Git LFS） |
| :--- | ---: | ---: | ---: | :--- |
| Exp 01 基线 (60 条, Ep 45) | `0.11171` | `2.42°` / `2.86°` | `5.06° (1.63%)` / `6.66° (2.15%)` | [`exp01_ep45_infer.pt`](results/exp01_baseline_60eps/checkpoint_epoch_45_infer.pt) |
| **Exp 02 20组换色 (980 条, Ep 4 ★)** | **`0.09050`** | **`1.63°` / `2.12°`** | **`3.95° (1.27%)` / `5.51° (1.78%)`** | **[`exp02_ep4_infer.pt`](results/exp02_recolor_20pairs/checkpoint_epoch_4_infer.pt)** |

* 详细报告与曲线：[`results/exp01_baseline_60eps/`](results/exp01_baseline_60eps/README.md) · [`results/exp02_recolor_20pairs/`](results/exp02_recolor_20pairs/README.md) · 换色实测视频：[`recolor_proof/`](results/exp02_recolor_20pairs/recolor_proof/)

![Exp 02 Training Curves](results/exp02_recolor_20pairs/training_curves.png)
![Exp 02 Validation Assessment](results/exp02_recolor_20pairs/validation_assessment.png)
