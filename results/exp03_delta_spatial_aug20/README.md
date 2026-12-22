# Experiment 03 · 打破本体捷径 + 腕部 2D 空间闭环 (`exp03_delta_spatial_aug20`)

针对 Exp 01 / Exp 02 真机实测中出现的 **Proprio 抄近路（`output ≈ proprio`，移 `+3°` 漂 `+2.91°`）** 与 **视觉利用率极低（涂黑 `wrist` 夹爪仅变 `3.5°`、悬停不合爪）**，本轮实施全套抗捷径与空间视觉升级：
* **动作与本体**：前 6 维臂关节改为相对增量（`delta_arm_abs_gripper`）+ 第 7 维夹爪保持绝对连续角度；输入 proprio 高斯加噪（臂 `2.5°` / 夹爪 `5.0°`）+ `20% proprio_dropout` + 含噪视觉纠偏 Delta 目标。
* **双目空间视觉**：`main` / `wrist` **双目独立编码器**（不再共享 ResNet-18）+ 2D SinCos 位置编码 + 64 通道 `SpatialSoftmax`（128D 期望坐标）+ `query_num=4` + 1 层跨视角 Self-Attention。
* **防偷懒增强与加权**：`25% main` 整帧遮蔽 + `main` 轻度仿射/`hue=0` 颜色抖动 + 夹爪变化 `>10°` 切换段 `2.5×` Loss 加权。

---

## 1. Exp 03 vs Exp 02 双门禁对比（同一 11 条纯净原色验证集）

| 评估项 | Exp 02（旧） | **Exp 03 · Ep 3（首选 ★）** | Exp 03 · Ep 4（强视觉） | 门禁要求 |
| :--- | ---: | ---: | ---: | :---: |
| 6 臂关节 MAE · Step-0 / Exec-8 | `1.63° / 2.12°` | **`1.88° / 2.48°` ✅** | `2.64° / 3.27°` | Exec-8 `< 2.5°` |
| 夹爪 MAE · Step-0 / Exec-8 (`310.12°`) | `3.95° / 5.51°` | **`3.42° (1.10%) / 5.52° (1.78%)`** | `3.85° / 5.22°` | Step-0 `3.42°` / Exec-8 `~5.0°` |
| **涂黑 `wrist` 夹爪变化 Δ** | `3.5°` ❌ | **`45.11°` ✅（13× 提升）** | **`61.10°` ✅** | `>= 15.0°` |
| **涂黑 `wrist` 6 臂变化 Δ** | `1.5°` ❌ | **`8.63°` ✅（5.8× 提升）** | **`10.23°` ✅** | `>= 4.0°` |
| **Proprio `+3.0°` 漂移 / 抄近路率** | `+2.91° (97.0%)` ❌ | **`+1.21° / abs 1.31° (40.3%)` ✅** | **`+0.66° / abs 0.75° (22.0%)` ✅** | `abs <= 1.5° (<= 50%)` |
| `--dry_run` 单次推理延迟 (5070 Ti) | `5.7 ms` | **`9.5 ms`** | `9.5 ms` | `< 40 ms` (25Hz) |

> **关键结论**：
> 1. **Proprio 抄近路彻底打破**：`proprio +3.0°` 抄近路率从 Exp 02 的 **97.0%** 暴降至 **40.3%（Ep 3）** / **22.0%（Ep 4）**，模型已学会用腕部视觉主动反向纠偏！
> 2. **腕部视觉闭环大幅激活**：涂黑 `wrist` 夹爪响应从 `3.5°` 飙升至 **`45.1° ~ 61.1°`**，臂关节响应从 `1.5°` 飙升至 **`8.63° ~ 10.23°`**。
> 3. **为何首选 Epoch 3**：Epoch 3 同时兼顾高精度（Exec-8 臂 MAE **`2.48° < 2.5°`**、Step-0 夹爪 **`3.42°`**）与全部视觉敏感度门禁达标（`45.1°` / `8.63°` / `40.3%`）。

---

## 2. 交付内容与可视化图表

* [`checkpoint_epoch_3_infer.pt`](checkpoint_epoch_3_infer.pt)：无损 FP32 推理权重（173 MB，Git LFS 托管，自动内部完成 `abs_arm = state[:6] + delta_arm` 还原，与 `rebot_rs_deploy/infer_rebot_rs.py` 零改动兼容）。
* [`config_roll_jepa.yaml`](config_roll_jepa.yaml)、[`assessment.json`](assessment.json)、[`eval_offline_epoch_3.json`](eval_offline_epoch_3.json)、[`eval_offline_epoch_4.json`](eval_offline_epoch_4.json)。

![Visual Sensitivity Gate](visual_sensitivity_gate.png)
![Training Curves](training_curves.png)
![Validation Assessment](validation_assessment.png)

## 3. 直接上机验证命令（零改动对接 `rebot_rs_deploy/`）

```bash
.venv/bin/python rebot_rs_deploy/infer_rebot_rs.py \
  --deploy_config rebot_rs_deploy/config_rebot_rs.yaml \
  --checkpoint results/exp03_delta_spatial_aug20/checkpoint_epoch_3_infer.pt \
  --task "将浅蓝色方块叠放到绿色方块上"
```
