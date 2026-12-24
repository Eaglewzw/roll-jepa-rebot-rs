<div align="center">

# 🤖 Roll-JEPA for ReBot B601 RS

**双相机 · 单臂操作 · 把红色方块叠到绿色方块上**

[原生 Roll-JEPA](https://github.com/teee000/Roll-JEPA/tree/e8c281cbd64df4fc33ad97173752befaac7a69e2) · [数据集](https://huggingface.co/datasets/Wangzhaowu/rebot_b601_rs_red_green) · [模型结构](assets/dual_cam_training_arch.svg) · [MuJoCo](rebot_rs_sim/README.md) · [异机部署](DEPLOYMENT_HANDOFF_ZH.md)

</div>

## 📊 训练结果

V4 已完成 **100 轮训练**。共评估 67 份权重，第 45 轮验证损失最低，第 100 轮夹爪误差最小。

| 权重 | 训练损失 | 验证损失 | 手臂误差 | 夹爪误差 |
| --- | ---: | ---: | ---: | ---: |
| [第 45 轮](runs/train/rebot_red_green_v4_20261224_2202/checkpoint_epoch_45.pt) | 0.040312 | **0.098105** | **3.10°** | 9.68° |
| [第 100 轮](runs/train/rebot_red_green_v4_to100_20261224_2246/checkpoint_epoch_100.pt) | **0.028726** | 0.100185 | 3.21° | **8.99°** |

角度为 16 步动作预测的平均绝对误差。手臂取六轴平均，夹爪单列。

![训练和验证曲线](runs/train/rebot_red_green_v4_to100_20261224_2246/results/training_curves.png)

**MuJoCo**　第 45 轮在 11 个验证场景中均未抓起红块。第 100 轮尚未仿真，两份权重均未完成真机验证。[查看诊断](runs/sim/rebot_red_green_v4_epoch45_20261224_2250/diagnosis.md)

## 📦 数据与模型

[原始示范](https://huggingface.co/datasets/Wangzhaowu/rebot_b601_rs_single_arm_block_stacking)统一为红叠绿任务。保留 60 条轨迹和 35,185 个时间步，49 条用于训练，11 条用于验证。

主摄与腕摄均使用 224 × 224 LetterBox。策略读取双路 RGB、七维关节状态和任务编号 `0`，预测 16 步关节目标。

## 🚀 快速开始

安装 Git LFS 后拉取两份权重。以下命令使用合成图像离线自检，不连接机械臂。

```bash
git lfs pull
run=runs/train/rebot_red_green_v4_20261224_2202
python rebot_rs_deploy/infer_rebot_rs.py --mode selftest --device cpu \
  --checkpoint "$run/checkpoint_epoch_45.pt" --task 0
```

[训练与数据准备](runs/README.md) · [实机接口](rebot_rs_deploy/README.md) · [离线验证明细](runs/train/rebot_red_green_v4_to100_20261224_2246/results/metrics.csv)
