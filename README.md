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

```mermaid
flowchart LR
    classDef cam fill:#0ea5e9,stroke:#0284c7,color:#fff,font-weight:bold
    classDef enc fill:#6366f1,stroke:#4f46e5,color:#fff,font-weight:bold
    classDef mlp fill:#8b5cf6,stroke:#7c3aed,color:#fff,font-weight:bold
    classDef bptt fill:#f59e0b,stroke:#d97706,color:#fff,font-weight:bold
    classDef loss fill:#10b981,stroke:#059669,color:#fff,font-weight:bold

    M0["main_t (224×224)"]:::cam --> E0["共享编码器<br/>ResNet-18 + Adapter<br/>→ z_t (768D)"]:::enc
    W0["wrist_t (224×224)"]:::cam --> E0

    M16["main_{t+16}"]:::cam --> E16["同一编码器 (无 EMA)<br/>→ z_{t+16} (768D)"]:::enc
    W16["wrist_{t+16}"]:::cam --> E16

    E0 --> A0["Action MLP (1159→112)<br/>+task(384) +state(7)"]:::mlp --> L1["L_act(t)<br/>Masked L1"]:::loss
    E0 --> BPTT["4步 BPTT 预测器 (仅训练)<br/>4 × 4 actions → ẑ_{t+16}"]:::bptt --> LMSE["L_JEPA<br/>MSE(ẑ, z)"]:::loss
    E16 --> LMSE
    E16 --> A16["同一 Action MLP"]:::mlp --> L2["L_act(t+16)<br/>Masked L1"]:::loss
```

---

## 3. 🚀 真机部署框架

独立部署工程位于 [`rebot_rs_deploy/`](rebot_rs_deploy/)：策略主路径直出 7D 关节角；笛卡尔/末端需求严格走 **官方 IK**（严禁自写 IK）；所有指令经 `JointSafetyGuard` 限幅下发。

```mermaid
flowchart TB
    classDef input fill:#0ea5e9,stroke:#0284c7,color:#fff,font-weight:bold
    classDef infer fill:#6366f1,stroke:#4f46e5,color:#fff,font-weight:bold
    classDef guard fill:#ef4444,stroke:#dc2626,color:#fff,font-weight:bold
    classDef ctrl fill:#10b981,stroke:#059669,color:#fff,font-weight:bold
    classDef ik fill:#f59e0b,stroke:#d97706,color:#fff,font-weight:bold

    IN["25Hz 同步输入<br/>双目 (224×224) + 7D 关节角 + 任务指令"]:::input --> POL["Roll-JEPA 推理 (无 Predictor)<br/>预测 16 步 → 8步队列 / Temporal Ensembling"]:::infer
    POL --> GUARD["JointSafetyGuard (真机与 --dry_run 共用)<br/>NaN拦截 · 臂±3°/夹爪±12°限幅 · 软限位"]:::guard
    IK["可选笛卡尔控制 → official_ik.py<br/>严格调用官方 ReBot RS IK"]:::ik --> GUARD
    GUARD --> CAN["SocketCAN (can0) MIT 下发 7D 目标"]:::ctrl
    GUARD -.异常 / Ctrl+C.-> ESTOP["急停 → 平滑回零 → 卸力"]:::guard
```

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

## 6. 📊 训练结果（`rebot_b601_dual_v1`）

50 Epochs（35 min，RTX 5070 Ti）平稳收敛，11 条验证轨迹离线评估结论：**`FEASIBLE`**（首选 `checkpoint_epoch_45.pt`，`--dry_run` 单次推理 `5.7 ms`）。

| Checkpoint | Val Total Loss | 6 臂关节 MAE (Step-0 / Exec-8) | 夹爪 MAE (Step-0 / Exec-8，全行程 310.12°) |
| :--- | ---: | ---: | ---: |
| **Epoch 45（首选）** | `0.11171` | **`2.42°` / `2.86°`** | `5.06° (1.63%)` / `6.66° (2.15%)` |
| **Epoch 50（备选）** | **`0.11158`** | `2.43°` / `2.87°` | **`4.94° (1.59%)` / `6.53° (2.10%)`** |

![Training Curves](results/rebot_b601_dual_v1/training_curves.png)
![Validation Assessment](results/rebot_b601_dual_v1/validation_assessment.png)

> 完整评估数据见 [`results/rebot_b601_dual_v1/`](results/rebot_b601_dual_v1/)（权重 `.pt` 文件体积较大，未随 Git 提交）。
