# Seeed Studio ReBot B601 RS 真机推理部署项目 (`rebot_rs_deploy/`)

> **项目定位**：本目录**独立用于 Seeed Studio ReBot B601 RS（右臂 `rebot_b601_rs_right`）机械臂的实际真机推理部署**，与上游 Roll-JEPA 训练代码保持解耦，但可直接加载训练产出的 `checkpoint_epoch_*.pt`、`config_roll_jepa.yaml`、`task_mapping.json` 与归一化统计文件。

---

## 1. 目录结构

| 文件 | 职责说明 |
| :--- | :--- |
| `config_rebot_rs.yaml` | 真机 CAN/MIT 控制参数、双目相机参数、安全限幅与官方 IK 透传配置（严格对齐 `episode_000000.json`） |
| `official_ik.py` | **官方 IK 适配器** (`OfficialReBotRSIKAdapter`)，仅转发至官方 `lerobot-teleoperator-rebot-vr` / ReBot RS SDK，**严禁自定义手写 IK** |
| `robot_interface.py` | `ReBotRSInterface`（真机 SocketCAN/MIT 桥接）与 `MockReBotRSInterface`（`--dry_run` 演练），内置 7D 关节软限位、单步限幅、急停与安全回零 |
| `infer_rebot_rs.py` | 25Hz 真机闭环推理主程序，支持任务 ID / 中英文指令匹配、双目缩放、动作块队列与可选 Temporal Ensembling、HDF5 离线回放校验 |

---

## 2. 输入 / 输出协议（严格对齐录制元数据）

所有实机参数严格对齐 `data/rebot_b601_rs_single_arm_block_stacking/meta/recordings/episode_000000.json`：

- **控制频率**：**25 Hz**（每步周期 40 ms）
- **视觉输入**：双目 RGB（`main` + `wrist`），原始采集 **640×480 @ 30fps (MJPG)**，推理前以 `cv2.INTER_AREA` 缩放到 **224×224**。
- **本体状态 & 动作输出**：**7D 绝对关节角（单位 `degrees`）**，顺序固定为：
  ```text
  [shoulder_pan, shoulder_lift, elbow_flex, wrist_flex, wrist_yaw, wrist_roll, gripper]
  ```
- **夹爪协议**：连续角度 `[0.0, 310.12]` degrees（`gripper_closed_deg = 0.0`，`gripper_open_deg = 310.12`），**严禁二值化 (`binarize_gripper: false`)**。
- **单步变化安全限幅**：
  - 肩/肘/腕 6 关节：`±3.0° / step`（`max_relative_target_deg: 3.0`，`wrist_relative_target_deg: 3.0`）
  - 夹爪：`±12.0° / step`（`gripper_relative_target_deg: 12.0`）
- **动作执行策略**：默认动作块队列长度 `action_execution_horizon: 8`（模型单次输出 16 步）；可通过 `--temporal_ensemble_alpha`（如 `0.05`）开启指数加权 Temporal Ensembling 平滑。

---

## 3. 官方 IK 对接策略（红线原则）

1. **严禁手写/魔改逆运动学（IK）**：本部署项目不实现任何自定义 Jacobian、阻尼最小二乘或 QP 数学求解器。
2. **明确区分两条控制路径**：
   - **策略主路径（7D 关节空间直出）**：Roll-JEPA 策略直接输出 7D 绝对关节角目标，经 `JointSafetyGuard` 限幅后直接通过 CAN/MIT 下发，**常规策略推理不依赖 IK 即可运行**。
   - **可选末端位姿/IK 路径**：任何涉及末端笛卡尔位姿控制、笛卡尔复位、末端微调或工作空间可达性检查的辅助操作，必须通过 `official_ik.py` 中的 `OfficialReBotRSIKAdapter` 调用 **Seeed Studio / ReBot RS 官方 IK**（如 `lerobot-teleoperator-rebot-vr` 或官方 ReBot RS SDK 提供的 QP/IK 求解器）。
3. **指定官方 IK 模块路径**：
   - 若官方包已安装在当前虚拟环境中，`OfficialReBotRSIKAdapter` 会自动探测 `lerobot_teleoperator_rebot_vr.ik` 等官方路径；
   - 也可显式设置环境变量或在 `config_rebot_rs.yaml` 中指定 `official_ik.module_path`：
     ```bash
     export REBOT_OFFICIAL_IK_MODULE=lerobot_teleoperator_rebot_vr.ik
     ```
   - 若未安装官方包且调用了笛卡尔接口，程序会抛出 `OfficialIKNotInstalledError` 并打印清晰的安装指引。

---

## 4. 使用示例

以下命令均在 Roll-JEPA 仓库根目录下执行（如使用虚拟环境，请先激活 `.venv`）。

### 4.1 无硬件演练（`--dry_run` 合成图像验证闭环与耗时）

无需连接机械臂和摄像头，验证模型加载、640×480 → 224×224 (`INTER_AREA`) 预处理、25Hz 推理耗时与 7D 安全限幅：

```bash
python3 rebot_rs_deploy/infer_rebot_rs.py \
  --checkpoint checkpoints/<your_run>/checkpoint_epoch_50.pt \
  --task 0 \
  --dry_run \
  --max_steps 100
```

### 4.2 离线 HDF5 回放验证（`--dry_run --replay_hdf5`）

使用已录制的验证集 HDF5 逐帧回放，校验真实图像与本体状态输入下的模型开环 MAE（deg）及限幅触发次数：

```bash
python3 rebot_rs_deploy/infer_rebot_rs.py \
  --checkpoint checkpoints/<your_run>/checkpoint_epoch_50.pt \
  --replay_hdf5 data/rebot_b601_rs_hdf5_224/rebot_b601_rs/<task_slug>/demo_val/data/episode_00000.hdf5 \
  --dry_run
```

> 说明：`--replay_hdf5` 模式下若不传 `--task`，会自动读取 HDF5 属性中的 `task_slug` 并映射到对应的模型 `task_id`。

### 4.3 真实 CAN (`can0`) 上机 25Hz 闭环推理

1. 启动 SocketCAN 接口（1 Mbps）：
   ```bash
   sudo ip link set can0 up type can bitrate 1000000
   ip -details link show can0
   ```
2. 确认 `rebot_rs_deploy/config_rebot_rs.yaml` 中的 `cameras.main.device` 与 `cameras.wrist.device` 与实际 `/dev/video*` 设备号一致。
3. 启动真机推理（支持传 `task_id` 0~19、英文指令或中文任务名）：
   ```bash
   python3 rebot_rs_deploy/infer_rebot_rs.py \
     --checkpoint checkpoints/<your_run>/checkpoint_epoch_50.pt \
     --task "将浅蓝色方块叠放到绿色方块上" \
     --deploy_config rebot_rs_deploy/config_rebot_rs.yaml
   ```
4. 如需开启 Temporal Ensembling 轨迹平滑（每步推理并指数加权融合）：
   ```bash
   python3 rebot_rs_deploy/infer_rebot_rs.py \
     --checkpoint checkpoints/<your_run>/checkpoint_epoch_50.pt \
     --task 0 \
     --temporal_ensemble_alpha 0.05
   ```

---

## 5. 上机前安全检查清单 (Pre-Flight Safety Checklist)

- [ ] **物理急停就绪**：操作人员手边有物理急停开关/电源总闸，随时可切断机械臂供电。
- [ ] **机械臂身份与零点确认**：确认当前连接的是物理右臂 `rebot_b601_rs_right`，零点标定与 `can0` 总线通信正常。
- [ ] **双目画面与方向核对**：确认 `main`（主视角）与 `wrist`（腕部视角）设备号未接反，分辨率为 640×480 RGB，无严重曝光异常或遮挡。
- [ ] **工作空间净空**：首次运行新 checkpoint 前清空机械臂周围障碍物，建议先以 `--dry_run --replay_hdf5` 验证模型输出幅度与限幅统计正常。
- [ ] **平滑退出机制**：按 `Ctrl+C`（`SIGINT`）触发安全停止流程，系统将按 `config_rebot_rs.yaml` 配置执行安全回零（`return_to_zero_on_exit: true`）并卸载力矩（`disable_torque_on_disconnect: true`）。
