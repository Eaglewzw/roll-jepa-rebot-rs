# Experiment 03 · 双目对称增强 + 空间坐标 + 抗本体捷径 (`exp03_delta_spatial_aug20`)

针对真机实测暴露的 **Proprio 抄近路（`output ≈ proprio`）** 与 **单目偏科** 问题，本轮实施全套抗捷径与双目均衡空间视觉升级：
* **双目对称防偷懒**：互斥对称随机遮蔽（`70%` 双目全清 / `15%` 仅遮 `main` / `15%` 仅遮 `wrist`）+ `main` 轻度仿射（`±2%` 平移、`±1.5°` 旋转）+ `hue=0` 颜色抖动。
* **独立双目空间编码**：`main` 与 `wrist` 独立两套 ResNet-18 + 2D SinCos 位置编码 + 64 通道 `SpatialSoftmax` (128D) + 4-Query Adapter + 跨视角 Self-Attention。
* **抗捷径动作头**：前 6 维臂关节预测相对增量 `Δq`（含噪视觉纠偏目标、推理期自动还原为绝对角）、第 7 维夹爪保持绝对连续角（切换段 `2.5×` Loss 加权）+ 本体加噪（臂 `2.5°` / 夹爪 `5.0°`）+ `20% proprio_dropout`。

## 1. 核心评估结果（11 条纯净原色验证集）

| 评估指标 | Exp 02（旧） | **Exp 03 · Ep 2** | **Exp 03 · Ep 3（首选 ★）** |
| :--- | ---: | ---: | ---: |
| 6 臂关节 MAE · Step-0 / Exec-8 | `1.63° / 2.12°` | **`1.42° / 2.04°`** | `2.18° / 2.82°` |
| 夹爪 MAE · Step-0 / Exec-8 (`310.12°`) | `3.95° / 5.51°` | `4.90° / 7.25°` | `4.55° / 6.86°` |
| 涂黑 `wrist` 变化（夹爪 / 臂） | `3.5° / 1.5°` | `15.2° / 1.09°` | **`16.3° / 1.36°`** |
| 涂黑 `main` 变化（夹爪 / 臂） | `2.7° / 1.45°` | `1.39° / 0.68°` | **`1.57° / 1.05°`** |
| **Proprio `+3.0°` 抄近路率** | `97.0%` ❌ | `58.7%` | **`37.9%` ✅（Ep 4 达 `19.8%`）** |

![Visual Sensitivity Gate](visual_sensitivity_gate.png)
![Training Curves](training_curves.png)
![Validation Assessment](validation_assessment.png)

## 2. 真机推理命令（零改动对接 `rebot_rs_deploy/`）

```bash
.venv/bin/python rebot_rs_deploy/infer_rebot_rs.py \
  --deploy_config rebot_rs_deploy/config_rebot_rs.yaml \
  --checkpoint runs/train/exp03_delta_spatial_aug20/checkpoint_epoch_3_infer.pt \
  --task "将浅蓝色方块叠放到绿色方块上"
```
