# ReBot B601 RS · 红叠绿单任务交接

**当前统一使用 `main`，新模型尚未训练。** 其他主机上旧的多任务配置、权重与历史任务 ID 不适用于当前任务。保留现场标定和相机配置的独立副本，避免用新仓库默认值覆盖现场设置。

## 1. 确认版本

在另一台设备上确认 `origin` 指向 [Eaglewzw/roll-jepa-rebot-rs](https://github.com/Eaglewzw/roll-jepa-rebot-rs)。旧工作区若有设备改动，先保留原目录。在新目录获取主分支即可。

```bash
git clone --branch main --single-branch https://github.com/Eaglewzw/roll-jepa-rebot-rs.git Roll-JEPA-red-green
cd Roll-JEPA-red-green
git branch --show-current
git rev-parse HEAD
```

代码使用 [上游 e8c281c](https://github.com/teee000/Roll-JEPA/tree/e8c281cbd64df4fc33ad97173752befaac7a69e2) 的原生训练实现。ReBot 通过配置传入双相机与七维状态，数据准备和推理共用 LetterBox。训练核心未添加颜色扰动、相机丢弃或动作增量转换。

## 2. 新任务与输入

- 唯一任务是“把红色方块移到绿色方块上”。抓取红块，绿块为底座。任务索引固定为 `0`，完整名称为 `task_00_stack_the_red_block_on_the_green_block`。中文描述只用于入口匹配已有任务，网络使用索引。
- 顺序为 `main`、`wrist`。实时输入 RGB 640×480 等比缩到 224×168，在上下各补 28 行灰色 114。不要在外层先拉伸到正方形。HDF5 已补边。
- 顺序为 `shoulder_pan, shoulder_lift, elbow_flex, wrist_flex, wrist_yaw, wrist_roll, gripper`。模型输出 16 步绝对角度，单位为度，勿再次加上当前臂角。
- 训练机原始 LeRobot 数据和红叠绿 HDF5 不在 Git 中。需要复核数据时参考[仓库说明](README.md)。原有训练和仿真记录已退出当前目录，不能作为新任务结果。

## 3. 暂时能做哪些检查

使用已安装 PyTorch、torchvision、OmegaConf、SciPy、OpenCV、h5py 和 NumPy 的环境，在仓库根目录检查数据接口、URDF 和保护逻辑。以下命令不会启动训练，也不接触真实相机和机械臂。

```bash
.venv/bin/python -m unittest discover -s tests
.venv/bin/python rebot_rs_deploy/infer_rebot_rs.py --mode selftest --device cpu
```

尚无新权重，此时日志应提示跳过模型测试。以后训练完成后，按同一运行目录传递 `checkpoint_epoch_N.pt`、`config_roll_jepa.yaml`、`rebot_b601_stats_proprio7.json` 和 `task_mapping.json`。前两项由官方脚本写出，后两项在新数据集根目录。部署时优先读取权重同目录的配置与统计，显式指定任务表路径可避免依赖本地数据目录。

## 4. 现场参数单独检查

推理入口默认 `mit` 模式可能使机械臂运动，离线检查请显式指定 `--mode selftest`。不要把 `--trial` 或 `--initial_only` 当作无硬件检查。确认实际设备 ID、CAN、相机序列号、安装方向、工作区和标定。夹爪在历史记录中约 310° 全开，仓库控制配置上界为 320°。以现场有效标定为准，不要跳过标定检查。更多信息见[部署说明](rebot_rs_deploy/README.md)。
