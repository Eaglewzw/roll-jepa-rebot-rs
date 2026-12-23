# Experiment 01 · Baseline (`exp01_baseline_60eps`)

基于原始 60 条 ReBot B601 RS 示教数据（49 条训练 / 29,107 帧 + 11 条验证 / 6,078 帧，20 个颜色对联合训练）的首轮双目 Roll-JEPA 基线实验。

## 1. 交付内容

| 文件 | 说明 |
| :--- | :--- |
| [`checkpoint_epoch_45_infer.pt`](checkpoint_epoch_45_infer.pt) | **首选推理权重**（94 MB 无损 FP32，去除优化器状态，可直接用于 `rebot_rs_deploy/infer_rebot_rs.py` 与 `scripts/eval_rebot_offline.py`） |
| [`config_roll_jepa.yaml`](config_roll_jepa.yaml) | 本轮完整训练配置（双目 `main+wrist`、`224×224`、`batch_size=48`、`50 epochs`、第 20 epoch 解冻 ResNet-18） |
| [`training_curves.png`](training_curves.png) | 50 Epochs 训练 Loss 与学习率曲线 |
| [`validation_assessment.png`](validation_assessment.png) | `epoch 5 ~ 50` 验证集角度 MAE 趋势与 7 关节分项误差 |
| [`assessment.json`](assessment.json) | 训练汇报与监督专员出具的结构化可行性评估报告（`FEASIBLE`） |
| [`eval_offline_epoch_45.json`](eval_offline_epoch_45.json) / [`eval_offline_epoch_50.json`](eval_offline_epoch_50.json) | 最佳两个 checkpoint 的完整验证指标 |

## 2. 核心评估结果

* **结论**：`FEASIBLE`（全程无过拟合、无 JEPA 表示坍塌，第 20 epoch 解冻 ResNet-18 后验证集 Exec-8 臂关节 MAE 净降 `0.58°`）。
* **Epoch 45（首选）**：6 臂关节 MAE = **`2.42°`（Step-0） / `2.86°`（Exec-8）**；夹爪 MAE = **`5.06°`（1.63%） / `6.66°`（2.15%）**；RTX 5070 Ti `--dry_run` 单次推理耗时 **`5.7 ms`**。

![Training Curves](training_curves.png)
![Validation Assessment](validation_assessment.png)

## 3. 直接使用本权重推理

```bash
.venv/bin/python rebot_rs_deploy/infer_rebot_rs.py \
  --deploy_config rebot_rs_deploy/config_rebot_rs.yaml \
  --checkpoint runs/train/exp01_baseline_60eps/checkpoint_epoch_45_infer.pt \
  --task "将浅蓝色方块叠放到绿色方块上"
```
