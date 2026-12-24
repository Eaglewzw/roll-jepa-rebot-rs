# B601 RS 双相机仿真

从仓库根目录运行。环境依赖 MuJoCo、NumPy 和 OpenCV，评估另需仓库的部署推理依赖。本次使用 MuJoCo 3.17.0 和 EGL。

主任务 `0` 为红叠绿。[第 45 轮优化前的仿真诊断](../runs/sim/rebot_red_green_v4_epoch45_20261224_2250/diagnosis.md)包含 11 个初始场景的结果。下列命令使用 V4 数据检查示范几何，不加载策略。

```bash
.venv/bin/python rebot_rs_sim/run_sim_eval.py --verify_fk
```

[场景文件](rebot_b601_rs_scene.xml) 直接包含 [官方 RS 机械臂模型](official_rs/mjcf/rs_arm.xml)。工作台、积木和图像合成由本工程提供。后续闭环结果默认写入 `runs/sim/`。

## 机位与渲染

| 参数 | 用途 |
| --- | --- |
| `auto` | 命令行默认值。使用 `--init_from_hdf5` 时读取原始数据的 `episode_index`，否则使用 early |
| `early` | 原始轨迹 0–19，对应第 0 条示范与默认积木位置 |
| `late` | 从原始轨迹 20 开始的另一组主相机机位 |
| `native` | 使用当前场景的 MuJoCo 原生渲染，关闭训练纹理合成和附加外观细节 |

Python 环境默认使用 `ReBotRSMuJoCoEnv(camera_profile="early")`。两个机位都输出 `main` 和 `wrist` 两路 640×480 RGB，推理端按训练流程等比缩到 224×168，上下各补 28 行灰边。控制周期是 40 ms 仿真时间，实际渲染速度取决于设备。

- 主相机固定。两个机位分别使用训练视频中去除活动右臂和积木后的静态背景，包括桌面、窗户、固定左臂和线缆。改变主相机位置或画幅时需要重新标定背景。
- 腕部在 UVC32 安装位置基础上拟合光轴、位置和视场角。桌纹和窗景按当前相机姿态投影到世界坐标系的平面上。窗外景物使用平面近似，视野超出参考范围时会有重复纹理。
- 渲染器用 MuJoCo 几何体分割确定活动右臂及积木的可见像素。夹指纹路和相机线缆为渲染细节，桌面软阴影按物体位置与高度估计。相机参数属于图像拟合值，未使用实测内参或畸变标定板。
- 两块积木仍为自由刚体。使用 V4 HDF5 初始化时，从第 0 帧主摄图像估计红块与绿块的中心和水平朝向。位置校正只由 49 条训练示范拟合。只有少量像素可见时，朝向估计误差可能较大。个别录制中还有额外干扰块，本场景只模拟任务的两块。场景完整的视觉效果通过 Python 的 `render_cameras()` 提供，单独打开 XML 看不到背景合成。

## 闭环与物理对照

物理步长 0.5 ms，每个控制周期 80 个子步。第六轴使用较低的微分增益，减少负载转动时的抖动。参数仅用于仿真。两块积木通过接触力抓取，无吸附或固定约束。

```bash
val=data/rebot_b601_rs_red_green/rebot_b601_rs/task_00_stack_the_red_block_on_the_green_block/demo_val/data
ckpt=runs/train/rebot_red_green_v4_20261224_2202/checkpoint_epoch_45.pt
python rebot_rs_sim/run_sim_eval.py --checkpoint "$ckpt" --task 0 --device cpu \
  --init_from_hdf5 "$val/episode_00041.hdf5" --max_steps 609 --action_horizon 12
```

策略只在初始化时读取首帧和初始关节值。后续输入均由 MuJoCo 生成。默认每次执行 8 步，示例中 12 步用于对照。使用 `--default_layout` 可保留默认方块布局。输出保存在 `runs/sim/`。批量评估使用 `--output_json` 指定各轨迹路径，可跳过无须推理的帧渲染。

- `bilateral_lift_20mm` 表示两指同时受力且红块抬升超过 20 mm。
- `released_stack_last_second` 要求最后连续 25 步内，红块位于绿块上方、两块之间有支撑力且夹爪已松开。旧的 `stacked_success` 只检查几何位置。

下列两项对照均不加载策略。第一项使用已知方块初始位姿求解逆运动学，第二项回放示范动作。它们的结果不能计入模型成功率。

```bash
python rebot_rs_sim/check_grasp.py --mode ik "$val"/*.hdf5
python rebot_rs_sim/check_grasp.py --mode replay "$val"/*.hdf5
python rebot_rs_sim/calibrate_layout.py
```

最后一条命令重新拟合并打印两组主摄的桌面位置校正参数。需要 SciPy 和完整 V4 训练集。运行不会修改数据或配置。

## 重建和验证

常规运行直接使用 `textures/` 下的文件。重新生成需要原始 LeRobot 视频、pandas 和 pyarrow。脚本只取原始训练轨迹 0–38，其中 0 和 21 的伸臂帧用于补全窗景，0 和 38 的起始腕部画面提供窗外纹理。

```bash
.venv/bin/python rebot_rs_sim/build_scene_textures.py
.venv/bin/python rebot_rs_sim/check_alignment.py
```

验证脚本使用当前 11 条红叠绿验证示范，均属于 late 机位。在开始到首次闭爪之间，每条取 5 个姿态，用同帧真实关节值摆放机械臂。仅为比对图像，依据闭爪与后续开爪时的正运动学近似两块积木初始 XY，朝向保持默认值。该方法不用于策略闭环。输出目录 `runs/sim/alignment/` 包含逐帧对照图和 `metrics.json`，每张图依次为真机主相机、仿真主相机、真机腕部、仿真腕部。

误差为 RGB 图像逐通道的平均绝对差，范围为 0–255。验证工具根据 LetterBox 灰边位置仅计算 224×168 有效区域。背景占比较高，建议同时查看腕部下半幅和积木位置。该指标不衡量抓取成功率。
