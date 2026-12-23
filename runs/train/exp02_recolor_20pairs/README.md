# Experiment 02 · 20-Pair Offline Recolor Augmentation (`exp02_recolor_20pairs`)

将 49 条原始训练轨迹通过**精准物体掩码 + 5 色双射重上色**离线扩增为全部 **20 个颜色对 × 49 条 = 980 条训练轨迹（582,140 帧）**，在**完全未换色的 11 条纯净原色验证轨迹（6,078 帧）**上进行严格泛化评估。

## 1. Exp 02 vs Exp 01 核心对比（同一纯净原色验证集）

| 评估指标 | Exp 01 基线 (60 条原色, Ep 45) | **Exp 02 20 组换色 (980 条, Ep 4)** | 提升幅度 |
| :--- | ---: | ---: | ---: |
| 验证动作 Loss (`cur_act`) | `0.05512` | **`0.04326`** | **-21.5%** |
| 验证总 Loss (`val_total_loss`) | `0.11171` | **`0.09050`** | **-19.0%** |
| **6 臂关节 MAE · Step-0** | `2.416°` | **`1.630°`** | **-32.5%** |
| **6 臂关节 MAE · Exec-8** | `2.861°` | **`2.124°`** | **-25.8%** |
| **6 臂关节 MAE · Full-16** | `3.625°` | **`2.809°`** | **-22.5%** |
| **夹爪 MAE · Step-0** (`310.12°` 全行程) | `5.065° (1.63%)` | **`3.949° (1.27%)`** | **-22.0%** |
| **夹爪 MAE · Exec-8** (`310.12°` 全行程) | `6.662° (2.15%)` | **`5.512° (1.78%)`** | **-17.3%** |

* **全关节达标**：Epoch 4 全部 6 个臂关节 Exec-8 MAE 均压进 **`3.0°` 以内**（`shoulder_pan=2.82°`、`shoulder_lift=2.03°`、`elbow_flex=2.35°`、`wrist_flex=1.50°`、`wrist_yaw=1.60°`、`wrist_roll=2.44°`）。
* **为何选 Epoch 4**：Epoch 5 验证误差轻微回升（`2.124° → 2.170°`），Epoch 4 为最佳泛化拐点。

## 2. 交付内容

| 文件 | 说明 |
| :--- | :--- |
| [`checkpoint_epoch_4_infer.pt`](checkpoint_epoch_4_infer.pt) | **当前最强推理权重**（94 MB 无损 FP32，通过 Git LFS 托管） |
| [`config_roll_jepa.yaml`](config_roll_jepa.yaml) | 训练配置（`5 epochs` / `60,635 steps`，第 2 epoch 解冻 ResNet-18） |
| [`training_curves.png`](training_curves.png) | 5 Epochs 训练 Loss 与学习率曲线 |
| [`validation_assessment.png`](validation_assessment.png) | Epoch 1~5 验证 MAE 趋势与 7 关节分项柱状图 |
| [`assessment.json`](assessment.json) | 可行性评估报告（`FEASIBLE`, `best_epoch=4`） |
| [`recolor_proof/`](recolor_proof/) | 换色前后双目对比图与 6 秒 25 FPS 对比视频 |

![Training Curves](training_curves.png)
![Validation Assessment](validation_assessment.png)

## 3. 直接使用本权重上机推理

```bash
.venv/bin/python rebot_rs_deploy/infer_rebot_rs.py \
  --deploy_config rebot_rs_deploy/config_rebot_rs.yaml \
  --checkpoint runs/train/exp02_recolor_20pairs/checkpoint_epoch_4_infer.pt \
  --task "将浅蓝色方块叠放到绿色方块上"
```
