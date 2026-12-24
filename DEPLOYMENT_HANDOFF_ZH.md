# ReBot B601 RS · 红叠绿单任务交接

**当前统一使用 `main`，已发布 V4 第 45 和第 100 轮权重。** 其他主机上旧的多任务配置、权重与历史任务 ID 不适用于当前任务。保留现场标定和相机配置的独立副本，避免用新仓库默认值覆盖现场设置。

## 1. 确认版本

在另一台设备上确认 `origin` 指向 [Eaglewzw/roll-jepa-rebot-rs](https://github.com/Eaglewzw/roll-jepa-rebot-rs)。旧工作区若有设备改动，先保留原目录。在新目录获取主分支即可。

```bash
git clone --branch main --single-branch https://github.com/Eaglewzw/roll-jepa-rebot-rs.git Roll-JEPA-red-green
cd Roll-JEPA-red-green
git lfs install --local
git lfs pull
git branch --show-current
git rev-parse HEAD
```

代码使用 [上游 e8c281c](https://github.com/teee000/Roll-JEPA/tree/e8c281cbd64df4fc33ad97173752befaac7a69e2) 的原生训练实现。ReBot 通过配置传入双相机与七维状态，数据准备和推理共用 LetterBox。训练核心未添加颜色扰动、相机丢弃或动作增量转换。

## 2. 新任务与输入

- 唯一任务是“把红色方块移到绿色方块上”。抓取红块，绿块为底座。任务索引固定为 `0`，完整名称为 `task_00_stack_the_red_block_on_the_green_block`。中文描述只用于入口匹配已有任务，网络使用索引。
- 顺序为 `main`、`wrist`。实时输入 RGB 640×480 等比缩到 224×168，在上下各补 28 行灰色 114。不要在外层先拉伸到正方形。HDF5 已补边。
- 顺序为 `shoulder_pan, shoulder_lift, elbow_flex, wrist_flex, wrist_yaw, wrist_roll, gripper`。模型输出 16 步绝对角度，单位为度，勿再次加上当前臂角。
- 训练机原始 LeRobot 数据和红叠绿 HDF5 不在 Git 中。需要复核数据时参考[仓库说明](README.md)。两份权重的配置、统计和任务映射随 Git 一起发布。

## 3. 离线核对权重

在项目根目录使用安装了 PyTorch、torchvision、OmegaConf、SciPy、OpenCV、h5py 和 NumPy 的环境。自检只运行模型和合成输入，不连接硬件。

```bash
run45=runs/train/rebot_red_green_v4_20261224_2202
run100=runs/train/rebot_red_green_v4_to100_20261224_2246
python rebot_rs_deploy/infer_rebot_rs.py --mode selftest --device cpu --task 0 --checkpoint "$run45/checkpoint_epoch_45.pt"
python rebot_rs_deploy/infer_rebot_rs.py --mode selftest --device cpu --task 0 --checkpoint "$run100/checkpoint_epoch_100.pt"
```

每个目录中保留对应的 `config_roll_jepa.yaml`、`task_mapping.json` 和 `rebot_b601_stats_proprio7.json`。异机推理无需下载整套训练数据。使用任务映射的模式请显式指定同目录的 `--task_mapping`。

第 45 轮在 MuJoCo 的 11 个验证初态均未完成抓取，第 100 轮尚未做闭环验证。当前仅确认两份权重能通过离线加载与合成输入测试。

## 4. 现场参数单独检查

推理入口默认 `mit` 模式可能使机械臂运动，离线检查请显式指定 `--mode selftest`。不要把 `--trial` 或 `--initial_only` 当作无硬件检查。确认实际设备 ID、CAN、相机序列号、安装方向、工作区和标定。夹爪在历史记录中约 310° 全开，仓库控制配置上界为 320°。以现场有效标定为准，不要跳过标定检查。更多信息见[部署说明](rebot_rs_deploy/README.md)。
