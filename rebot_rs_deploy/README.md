# ReBot B601 RS · 双相机部署

当前任务是把红块叠到绿块上，`--task 0`。第 45、100 轮已完成离线自检，尚未验证真机成功率。先阅读[异机交接](../DEPLOYMENT_HANDOFF_ZH.md)。运行入口 `infer_rebot_rs.py` 在未给出 `--mode` 时默认使用可能驱动真实设备的 `mit`。

## 数据与输出

1. 双相机按照 `main`、`wrist` 排列。摄像头配置为 640×480 MJPG、30 FPS，控制为 25 Hz。输入使用 [LetterBox](../utils/rebot_images.py)，灰边已写入 HDF5，回放直接读取。
2. 模型每次预测 16 组七维绝对角度。实机控制默认使用前 8 步，具体按 `config_rebot_rs.yaml`。夹爪保持连续角度。推理使用官方模型，不需要外部语言模型。
3. 在新主机使用 `--deploy_config` 指定核对过的完整现场配置。`--policy_config` 是训练时的策略快照，`--norm_stats` 是本任务的七维归一化统计。请勿混用。

## 模式与设备

| 模式 | 功能 |
| --- | --- |
| `--mode selftest` | 离线 URDF 与部分保护检查，提供权重后才执行合成输入推理 |
| `--mode mit --dry_run` | 使用模拟反馈，支持配合 `--replay_hdf5` 回放本任务的 LetterBox 文件 |
| `--mode camera` | 打开真实双相机，核对画面和同步 |
| `--mode preview` | 双相机与只读 CAN，查看预测 |
| `--mode mit` | 真实控制，含初始姿态、动作保护和退出流程 |

真实硬件通过 [robot_interface.py](robot_interface.py) 和内置 `rs_driver` 连接。还需硬件环境中的 MotorBridge 和 Pinocchio。七维关节策略直接输出关节目标，外部官方 IK 包只在使用相应笛卡尔辅助接口时需要。`safety_guard.py` 处理关节和工作区检查。

默认配置指向右臂 `rebot_b601_rs_right`、`can0` 及原设备的两条 V4L 路径。标定文件路径受 `robot.calibration_dir` 和 LeRobot 缓存设置影响，默认位于 `~/.cache/huggingface/lerobot/calibration/robots/rebot_b601_rs_follower/rebot_b601_rs_right.json`。仅通过离线自测或只读预览不足以验证现场标定。记录写入 [runs/real/](../runs/real/README.md)。
