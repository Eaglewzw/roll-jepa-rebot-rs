<div align="center">

# 🤖 Roll-JEPA for ReBot B601 RS

**面向 Seeed Studio ReBot B601 RS 机械臂的双目 Roll-JEPA 训练与 25Hz 真机推理部署框架**

[![Robot](https://img.shields.io/badge/Robot-Seeed%20ReBot%20B601%20RS-0ea5e9?style=flat-square)](https://www.seeedstudio.com/)
[![Dataset](https://img.shields.io/badge/Dataset-LeRobot%20v3.0%20(60%20eps)-f59e0b?style=flat-square)](https://huggingface.co/datasets/Wangzhaowu/rebot_b601_rs_single_arm_block_stacking)
[![Control](https://img.shields.io/badge/Control-25Hz%207--DoF%20MIT%20%2B%20Official%20IK-10b981?style=flat-square)](#5-我们是怎么部署的真机推理方案)
[![Upstream](https://img.shields.io/badge/Based%20on-Roll--JEPA-6366f1?style=flat-square)](https://github.com/teee000/Roll-JEPA)

</div>

---

本项目基于上游 [Roll-JEPA](https://github.com/teee000/Roll-JEPA) 的时间分解潜空间预测架构，面向 **Seeed Studio ReBot B601 RS（物理右臂）** 完成了**双目视觉扩展**、**LeRobot v3.0 真机数据训练管线**、**离线角度误差评估与可视化监控**，以及完全解耦的 **25Hz 真机部署工程**（[`rebot_rs_deploy/`](rebot_rs_deploy/)）。

---

## 1. 🦾 我们用的机械臂是什么

| 硬件维度 | 规格与实机配置 |
| :--- | :--- |
| **机械臂型号** | **Seeed Studio ReBot B601 RS**（单臂模式，物理右臂 `rebot_b601_rs_right`） |
| **自由度与执行器** | 6-DoF 机械臂 + 1-DoF 平行夹爪（共 **7 维关节空间控制**） |
| **关节顺序** | `shoulder_pan` · `shoulder_lift` · `elbow_flex` · `wrist_flex` · `wrist_yaw` · `wrist_roll` · `gripper` |
| **控制语义与单位** | **绝对关节目标位置**，单位为**角度 (`degrees`)**，非弧度；夹爪范围 `0.0°`（闭合）~ `310.12°`（张开），**不做二值化** |
| **通信与驱动模式** | Linux `SocketCAN`（`can0`），**MIT 控制模式**（MIT 增益与力矩限幅见 [`rebot_rs_deploy/config_rebot_rs.yaml`](rebot_rs_deploy/config_rebot_rs.yaml)） |
| **双目视觉传感器** | **主视角 `main`**（第三人称全局）+ **腕部视角 `wrist`**（夹爪视角），原始 `640×480` MJPG，统一缩放为 `224×224` RGB |
| **安全保护参数** | 单步增量限幅：臂/腕 `±3.0°/step`、夹爪 `±12.0°/step`；软限位余量 `2.0°`；异常急停与平滑回零 |

---

## 2. 🧠 训练的双目框架图

主视角（`main`）与腕部视角（`wrist`）**完全共享同一套视觉编码器权重**（预训练 ResNet-18 + 3 层 Self-Attention Adapter），两路特征拼接为 `768D` 视觉潜变量。训练阶段通过 4 步循环潜空间预测器（BPTT）对齐未来视觉表征，无 EMA / 无 Stop-Gradient；**推理阶段直接移除预测器**。

```mermaid
flowchart LR
    classDef cam fill:#0ea5e9,stroke:#0284c7,color:#fff,font-weight:bold
    classDef enc fill:#6366f1,stroke:#4f46e5,color:#fff,font-weight:bold
    classDef mlp fill:#8b5cf6,stroke:#7c3aed,color:#fff,font-weight:bold
    classDef bptt fill:#f59e0b,stroke:#d97706,color:#fff,font-weight:bold
    classDef loss fill:#10b981,stroke:#059669,color:#fff,font-weight:bold

    subgraph T0["当前时刻 t (双目 640×480 → 224×224)"]
        M0["主相机 main_t"]:::cam
        W0["腕部相机 wrist_t"]:::cam
    end

    subgraph T16["未来时刻 t+16 (0.64s 后)"]
        M16["主相机 main_{t+16}"]:::cam
        W16["腕部相机 wrist_{t+16}"]:::cam
    end

    M0 --> E0["共享视觉编码器<br/>ResNet-18 + 3层 Adapter<br/>Concat → z_t (768D)"]:::enc
    W0 --> E0

    M16 --> E16["同一编码器 (权重共享)<br/>无 EMA / 无 StopGrad<br/>Concat → z_{t+16} (768D)"]:::enc
    W16 --> E16

    E0 --> A0["Action MLP (3×1024)<br/>输入: z_t(768)+task(384)+state_t(7)=1159D"]:::mlp
    A0 --> L1["L_act(t)<br/>Masked L1 (16×7)"]:::loss

    E0 --> BPTT["循环潜空间预测器 (仅训练)<br/>4 步 BPTT × 每步 4 动作<br/>[ẑ(768) + Proj(28→384)] → ẑ_next(768)"]:::bptt
    BPTT --> LMSE["L_JEPA<br/>MSE(ẑ_{t+16}, z_{t+16})"]:::loss
    E16 --> LMSE

    E16 --> A16["同一 Action MLP<br/>输入: z_{t+16}+task+state_{t+16}"]:::mlp
    A16 --> L2["L_act(t+16)<br/>Masked L1 (16×7)"]:::loss
```

> **训练总目标**：$\mathcal{L} = \mathcal{L}_{\mathrm{act}}(t) + \mathcal{L}_{\mathrm{act}}(t+16) + \operatorname{MSE}(\hat{z}_{t+16}, z_{t+16})$。

---

## 3. 🚀 部署的框架图（25Hz 真机闭环）

真机部署工程独立存放在 [`rebot_rs_deploy/`](rebot_rs_deploy/)，推理与训练解耦。策略主路径直接输出 7D 绝对关节角；**任何末端位姿 / 笛卡尔控制需求严格委托 Seeed Studio 官方 IK**，严禁自写 IK；所有指令下发前均强制经过 `JointSafetyGuard` 安全护栏。

```mermaid
flowchart TB
    classDef input fill:#0ea5e9,stroke:#0284c7,color:#fff,font-weight:bold
    classDef infer fill:#6366f1,stroke:#4f46e5,color:#fff,font-weight:bold
    classDef guard fill:#ef4444,stroke:#dc2626,color:#fff,font-weight:bold
    classDef ctrl fill:#10b981,stroke:#059669,color:#fff,font-weight:bold
    classDef ik fill:#f59e0b,stroke:#d97706,color:#fff,font-weight:bold

    subgraph SRC["1. 观测输入 (25Hz 同步)"]
        CAM["双目相机 / HDF5 回放 / 合成帧<br/>main + wrist: 640×480 → 224×224 (INTER_AREA)"]:::input
        FB["ReBot RS CAN0 反馈 / Mock 状态<br/>当前 7D 关节角 (degrees)"]:::input
        TASK["任务指令解析<br/>支持 ID (0~19) / 英文 / 中文任务名"]:::input
    end

    subgraph INF["2. 策略推理与平滑 (infer_rebot_rs.py)"]
        POL["RollJEPAReBotPolicyRunner<br/>仅编码器 + Action MLP (无 Predictor)<br/>输出 (16, 7) 绝对关节角 (degrees)"]:::infer
        SMOOTH["ActionChunkController<br/>8 步动作块队列 / 可选 Temporal Ensembling 平滑"]:::infer
        POL --> SMOOTH
    end

    subgraph SAFE["3. 统一安全护栏 (robot_interface.py)"]
        GUARD["JointSafetyGuard (真机与 --dry_run 共用)<br/>• NaN / Inf 拦截<br/>• 单步限幅: 臂/腕 ±3.0° · 夹爪 ±12.0°<br/>• 7D 关节软限位 (含 2.0° 余量, 夹爪 0~310.12°)"]:::guard
    end

    subgraph ACT["4. 执行路径与官方 IK 适配"]
        JOINT["策略主路径: send_joint_target_deg()<br/>SocketCAN (can0) MIT 模式直发 7D 目标"]:::ctrl
        IK["可选笛卡尔路径: send_cartesian_target()<br/>official_ik.py → 严格调用官方 ReBot RS IK<br/>(lerobot-teleoperator-rebot-vr / 官方 SDK)"]:::ik
    end

    ESTOP["安全退出与急停机制<br/>Ctrl+C 或连续 5 次反馈异常 → 停发 → 平滑回零 → 卸力 → 释放相机"]:::guard

    CAM --> POL
    FB --> POL
    TASK --> POL
    SMOOTH --> GUARD
    IK --> GUARD
    GUARD --> JOINT
    GUARD -.异常 / SIGINT.-> ESTOP
```

---

## 4. 📦 我们的数据来自哪里

* **数据源**：Hugging Face 公开真机数据集 [`Wangzhaowu/rebot_b601_rs_single_arm_block_stacking`](https://huggingface.co/datasets/Wangzhaowu/rebot_b601_rs_single_arm_block_stacking)（LeRobot `v3.0` 格式）。
* **采集栈**：使用 [`lerobot-teleoperator-rebot-vr`](https://github.com/Seeed-Projects/lerobot-teleoperator-rebot-vr) 在真实 ReBot B601 RS 右臂上通过 VR 遥操作录制，记录经过限幅后实际发送给电机的绝对关节目标与双目视频流。
* **规模与任务**：共 **60 条示教轨迹、35,185 帧**（25 FPS，约 23.5 分钟），覆盖红、绿、黄、浅蓝、深蓝 5 色积木两两叠放的 **20 个有序颜色对任务**（含多色干扰物与重抓片段）。
* **预处理与划分**：
  * `640×480` 双目视频统一使用 `cv2.INTER_AREA` 直接缩放到 `224×224`（完整保留边缘视野，不做 LIBERO 的 180° 翻转）。
  * 按任务分层划分为 **49 条训练集**（29,107 帧，完整覆盖全部 20 任务，`demo_clean`）+ **11 条验证集**（`demo_val`），归一化 `min/max` 统计严格仅在训练集上计算。

---

## 5. 🏋️ 我们是怎么训练的

### 训练方案要点
1. **离线转 HDF5**：[`scripts/convert_rebot_lerobot_to_hdf5.py`](scripts/convert_rebot_lerobot_to_hdf5.py) 将 LeRobot v3.0 顺序流式解码为 `224×224` 双目 HDF5（`lzf` 压缩），并输出训练集统计文件 `rebot_b601_stats_proprio7.json` 与 `task_mapping.json`。
2. **两阶段双目微调**：配置位于 [`configs/rebot_b601_dual_roll_jepa.yaml`](configs/rebot_b601_dual_roll_jepa.yaml)：
   * ImageNet 预训练 ResNet-18，前 19 个 epoch 冻结骨干，**第 20 epoch 解冻**联合微调（vision LR `5e-5`，heads LR `1e-4`，余弦衰减至 `2e-5`，warmup `500` steps）；
   * `action_chunk_size = 16`（BPTT `4 × 4`），FP32 参数 + BF16 Autocast + Fused AdamW，`batch_size = 48`，训练 `50 epochs`（`30,300 steps`），每 5 epoch 保存权重。
3. **离线角度误差验证与自动评估**：
   * [`scripts/eval_rebot_offline.py`](scripts/eval_rebot_offline.py) 在 11 条验证轨迹上计算反归一化后的真实角度 MAE（degrees）；
   * [`scripts/report_training_progress.py`](scripts/report_training_progress.py) 自动绘制 Loss 曲线与 7 关节验证 MAE 图表，输出工程可行性判定报告（过拟合 / 坍塌 / 续训建议）。

### 快速复现命令

```bash
# 1. 创建虚拟环境并安装依赖
uv venv .venv --python 3.10
uv pip install --python .venv/bin/python --extra-index-url https://download.pytorch.org/whl/cu128 \
  --index-strategy unsafe-best-match \
  torch torchvision omegaconf h5py numpy pandas opencv-python-headless tqdm pyarrow av matplotlib imageio pyyaml

# 2. 下载 LeRobot v3.0 数据集
hf download Wangzhaowu/rebot_b601_rs_single_arm_block_stacking \
  --repo-type dataset \
  --local-dir data/rebot_b601_rs_single_arm_block_stacking

# 3. 转换为 224×224 双目 HDF5 + 计算归一化统计
.venv/bin/python scripts/convert_rebot_lerobot_to_hdf5.py

# 4. 启动双目 Roll-JEPA 训练
mkdir -p checkpoints/rebot_b601_dual_v1/logs
.venv/bin/python -u train_roll_jepa.py \
  --config configs/rebot_b601_dual_roll_jepa.yaml \
  --save_dir checkpoints \
  --run_name rebot_b601_dual_v1 \
  2>&1 | tee checkpoints/rebot_b601_dual_v1/logs/train.log

# 5. 离线角度 MAE 验证与训练曲线绘图评估
.venv/bin/python scripts/eval_rebot_offline.py \
  --config checkpoints/rebot_b601_dual_v1/config_roll_jepa.yaml \
  --checkpoint checkpoints/rebot_b601_dual_v1/checkpoint_epoch_50.pt \
  --output_json checkpoints/rebot_b601_dual_v1/eval_offline_epoch_50.json

.venv/bin/python scripts/report_training_progress.py \
  --train_log checkpoints/rebot_b601_dual_v1/logs/train.log \
  --eval_dir checkpoints/rebot_b601_dual_v1 \
  --output_dir checkpoints/rebot_b601_dual_v1/report
```

---

## 6. 🔧 我们是怎么部署的（真机推理方案）

详细部署手册与上机前安全清单见 [`rebot_rs_deploy/README.md`](rebot_rs_deploy/README.md)。推荐按以下**三步渐进式上线**：

> [!IMPORTANT]
> 首次接入真机前，务必先完成第 1 步（合成帧测延迟）和第 2 步（HDF5 离线回放验误差与限幅），确认无异常后再连接 `can0` 上电运行；全程保持物理急停在手边。

```bash
# Step 1 · 无硬件合成帧演练（验证 checkpoint 加载与 25Hz 推理耗时）
.venv/bin/python rebot_rs_deploy/infer_rebot_rs.py \
  --deploy_config rebot_rs_deploy/config_rebot_rs.yaml \
  --checkpoint checkpoints/rebot_b601_dual_v1/checkpoint_epoch_50.pt \
  --task 0 --dry_run --max_steps 50

# Step 2 · 离线 HDF5 验证集回放（核对每关节开环 MAE 与限幅触发统计）
.venv/bin/python rebot_rs_deploy/infer_rebot_rs.py \
  --deploy_config rebot_rs_deploy/config_rebot_rs.yaml \
  --checkpoint checkpoints/rebot_b601_dual_v1/checkpoint_epoch_50.pt \
  --task "stack the light blue block on the green block" \
  --dry_run --replay_hdf5 data/rebot_b601_rs_hdf5_224/rebot_b601_rs/<task_slug>/demo_val/data/episode_XXXXX.hdf5

# Step 3 · 真实 ReBot B601 RS 25Hz 闭环推理（支持中/英文任务名或 ID）
.venv/bin/python rebot_rs_deploy/infer_rebot_rs.py \
  --deploy_config rebot_rs_deploy/config_rebot_rs.yaml \
  --checkpoint checkpoints/rebot_b601_dual_v1/checkpoint_epoch_50.pt \
  --task "将浅蓝色方块叠放到绿色方块上" \
  --temporal_ensemble_alpha 0.0
```

---

## 📂 项目目录结构

| 路径 | 说明 |
| :--- | :--- |
| `models/` · `dataloader/` · `train_roll_jepa.py` | Roll-JEPA 核心网络、数据集与训练入口 |
| `configs/rebot_b601_dual_roll_jepa.yaml` | ReBot B601 RS 双目训练超参配置 |
| `scripts/convert_rebot_lerobot_to_hdf5.py` | LeRobot v3.0 → `224×224` 双目 HDF5 转换与统计 |
| `scripts/eval_rebot_offline.py` | 验证集真实角度（degrees）MAE 离线评测 |
| `scripts/report_training_progress.py` | 训练曲线绘图与工程可行性自动评估 |
| `rebot_rs_deploy/` | ReBot B601 RS 独立真机部署工程（25Hz 闭环 + 安全护栏 + 官方 IK 适配） |
