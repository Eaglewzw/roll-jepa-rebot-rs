<div align="center">

# 🤖 Roll-JEPA for ReBot B601 RS

**双相机单臂操作 · 把红色方块叠到绿色方块上**

</div>

## 📦 数据集

**[在 Hugging Face 下载红叠绿 V4](https://huggingface.co/datasets/Wangzhaowu/rebot_b601_rs_red_green/tree/main)** · [数据集主页](https://huggingface.co/datasets/Wangzhaowu/rebot_b601_rs_red_green) · [原始真机示范](https://huggingface.co/datasets/Wangzhaowu/rebot_b601_rs_single_arm_block_stacking)

V4 将 60 条真机示范统一为红叠绿任务，保留原始动作、关节状态和时间轴。主摄与腕摄画面等比缩放后补灰边，输入尺寸均为 224 × 224。

| 训练集 | 验证集 | 总时间步 | 采集频率 | 数据大小 |
| ---: | ---: | ---: | ---: | ---: |
| 49 条 | 11 条 | 35,185 | 25 Hz | 6.55 GB |

## 🧠 模型架构

采用 [Roll-JEPA 原生训练代码](https://github.com/teee000/Roll-JEPA/tree/e8c281cbd64df4fc33ad97173752befaac7a69e2)。主摄和腕摄共享 ResNet-18 编码器，分别提取 384 维特征。

![Roll-JEPA 双相机模型架构](assets/dual_cam_training_arch.svg)

- **动作预测**　融合双路视觉特征、七维关节状态和任务编号 `0`，一次预测未来 16 步的六轴关节目标与夹爪开度。
- **JEPA 训练**　将 16 步示范动作分成 4 组，逐组预测未来视觉特征。部署时只需当前观测。

## 📈 训练结果

批量 192，第 30 轮解冻 ResNet-18，第 45 轮后续训至第 100 轮。共评估 67 份权重。

| 下载权重 | 训练损失 | 验证损失 | 手臂平均误差 | 夹爪平均误差 |
| --- | ---: | ---: | ---: | ---: |
| [第 45 轮](https://github.com/Eaglewzw/roll-jepa-rebot-rs/raw/refs/heads/main/runs/train/rebot_red_green_v4_20261224_2202/checkpoint_epoch_45.pt) | 0.040312 | **0.098105** | **3.10°** | 9.68° |
| [第 100 轮](https://github.com/Eaglewzw/roll-jepa-rebot-rs/raw/refs/heads/main/runs/train/rebot_red_green_v4_to100_20261224_2246/checkpoint_epoch_100.pt) | **0.028726** | 0.100185 | 3.21° | **8.99°** |

第 45 轮验证损失最低，第 100 轮夹爪平均绝对误差最小。[查看逐轮指标](runs/train/rebot_red_green_v4_to100_20261224_2246/results/metrics.csv)

![100 轮训练与验证曲线](runs/train/rebot_red_green_v4_to100_20261224_2246/results/training_curves.png)

## 🦾 真机部署

尚未进行真机测试。

| 权重 | 测试次数 | 抓取成功率 | 叠放成功率 | 实机视频 |
| --- | ---: | ---: | ---: | --- |
| 第 45 轮 | — | — | — | 待上传 |
| 第 100 轮 | — | — | — | 待上传 |
