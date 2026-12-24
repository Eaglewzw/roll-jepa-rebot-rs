# 实验与复现

| 目录 | 内容 |
| --- | --- |
| `train/` | 权重、配置、训练曲线和离线验证 |
| `sim/` | MuJoCo 视频、轨迹和指标 |
| `real/` | 实机日志、离线回放和只读预览 |

## 训练

在仓库根目录使用 Python 3.10，安装匹配平台的 PyTorch、torchvision，以及 NumPy、OpenCV、h5py、pandas、pyarrow、OmegaConf、tqdm、SciPy 和 huggingface_hub。

```bash
hf download Wangzhaowu/rebot_b601_rs_red_green --repo-type dataset --local-dir data/rebot_b601_rs_red_green
python train_roll_jepa.py --config configs/rebot_b601_dual_roll_jepa.yaml --save_dir runs/train --seed 8
```

首段使用[原生训练入口](../train_roll_jepa.py)，批量 192，第 30 轮解冻 ResNet-18，共 45 轮。每轮 151 步。训练集和验证集按示范分开，归一化统计仅使用训练集。

使用第 45 轮权重续训至第 100 轮的命令如下。输出会写入新目录。

```bash
python train_roll_jepa.py --save_dir runs/train --seed 8 \
  --config runs/train/rebot_red_green_v4_to100_20261224_2246/config_roll_jepa.yaml \
  --resume runs/train/rebot_red_green_v4_20261224_2202/checkpoint_epoch_45.pt
```

续训恢复模型、AdamW 和调度器。首段余弦退火已结束，后 55 轮学习率保持 0.00004，每轮保存一次。仓库仅发布第 45 和第 100 轮权重。

## 离线验证

下载 V4 数据集并拉取两份权重后，在仓库根目录运行以下命令。评估使用 11 条验证轨迹，共 6,078 个时间步。

```bash
python -m scripts.evaluate_red_green \
  runs/train/rebot_red_green_v4_20261224_2202/checkpoint_epoch_45.pt \
  runs/train/rebot_red_green_v4_to100_20261224_2246/checkpoint_epoch_100.pt
```

三个损失项按各自有效位置取平均后求和。关节误差以度为单位，覆盖 16 步预测中的有效动作。表中留空的轮次未保存权重，只有训练损失。

[逐轮指标](train/rebot_red_green_v4_to100_20261224_2246/results/metrics.csv) · [训练损失](train/rebot_red_green_v4_to100_20261224_2246/results/train_loss.png) · [训练与验证对比](train/rebot_red_green_v4_to100_20261224_2246/results/training_curves.png)

## 从原始数据重建

已下载 V4 的主机可跳过本节。将[原始数据](https://huggingface.co/datasets/Wangzhaowu/rebot_b601_rs_single_arm_block_stacking)放在 `data/rebot_b601_rs_single_arm_block_stacking/`。仅在没有 V4 输出的目录中运行。

```bash
set -e
work=$(mktemp -d)
target=data/rebot_b601_rs_red_green
test ! -e "$target"
python scripts/convert_rebot_lerobot_to_hdf5.py --resize_mode letterbox
python scripts/generate_red_green.py --output_root "$work/v3"
python scripts/refine_red_green_v4.py --v3-root "$work/v3" --output-root "$target"
mv "$target/refinement.json" "$work/"
python scripts/audit_red_green.py --prior-root "$work/v3" --report-dir "$work/review"
python scripts/audit_native_faces.py --prior-root "$work/v3" --report-dir "$work/review"
python -m unittest discover -s tests
```

55 条轨迹经换色，原本就是红叠绿的 5 条保留原配色。两路图像从 640 × 480 缩到 224 × 168，上下各补 28 行灰色。动作、本体读数和时间轴沿用原始记录。局部修复参数只适用于这批示范。临时版本和审核材料保存在 `$work`。
