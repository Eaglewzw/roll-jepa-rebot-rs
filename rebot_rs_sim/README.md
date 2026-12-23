# B601 RS 双相机仿真

从仓库根目录运行。环境依赖 MuJoCo、NumPy 和 OpenCV，评估另需仓库的部署推理依赖。本次使用 MuJoCo 3.17.0 和 EGL。

```bash
.venv/bin/python rebot_rs_sim/run_sim_eval.py \
  --checkpoint results/exp03_delta_spatial_aug20/checkpoint_epoch_3_infer.pt \
  --task 0 --camera_profile early --max_steps 320 \
  --output_json experiments/scene_alignment/exp03_task0.json \
  --output_video experiments/scene_alignment/exp03_task0.mp4
```

## 机位与渲染

| 参数 | 用途 |
| --- | --- |
| `auto` | 命令行默认值。使用 `--init_from_hdf5` 时读取原始数据的 `episode_index`，否则使用 early |
| `early` | 原始轨迹 0–19，对应第 0 条示范与默认积木位置 |
| `late` | 从原始轨迹 20 开始的另一组主相机机位 |
| `native` | 使用当前场景的 MuJoCo 原生渲染，关闭训练纹理合成和附加外观细节 |

Python 环境默认使用 `ReBotRSMuJoCoEnv(camera_profile="early")`。两个机位都输出 `main` 和 `wrist` 两路 640×480 RGB，推理端按训练流程缩至 224×224。控制周期是 40 ms 仿真时间，实际渲染速度取决于设备。

- 主相机固定。两个机位分别使用训练视频中去除活动右臂和积木后的静态背景，包括桌面、窗户、固定左臂和线缆。改变主相机位置或画幅时需要重新标定背景。
- 腕部在 UVC32 安装位置基础上拟合光轴、位置和视场角。桌纹和窗景按当前相机姿态投影到世界坐标系的平面上。窗外景物使用平面近似，视野超出参考范围时会有重复纹理。
- 渲染器用 MuJoCo 几何体分割确定活动右臂及积木的可见像素。夹指纹路和相机线缆为渲染细节，桌面软阴影按物体位置与高度估计。相机参数属于图像拟合值，未使用实测内参或畸变标定板。
- 两块积木仍为自由刚体。切换机位或用 HDF5 初始化关节不会重建该条轨迹的积木布局。个别录制中还有额外干扰块，本场景只模拟任务的两块。场景完整的视觉效果通过 Python 的 `render_cameras()` 提供，单独打开 XML 看不到背景合成。

## 重建和验证

常规运行直接使用 `textures/` 下的文件。重新生成需要原始 LeRobot 视频、pandas 和 pyarrow。脚本只取原始训练轨迹 0–38，其中 0 和 21 的伸臂帧用于补全窗景，0 和 38 的起始腕部画面提供窗外纹理。

```bash
.venv/bin/python rebot_rs_sim/build_scene_textures.py
.venv/bin/python rebot_rs_sim/check_alignment.py
```

验证脚本使用当前 11 条原色验证示范，均属于 late 机位。在开始到首次闭爪之间，每条取 5 个姿态，用同帧真实关节值摆放机械臂。仅为比对图像，依据闭爪与后续开爪时的正运动学近似两块积木初始 XY，朝向保持默认值。该方法不用于策略闭环。输出目录 `experiments/scene_alignment/validation/` 包含逐帧对照图和 `metrics.json`，每张图依次为真机主相机、仿真主相机、真机腕部、仿真腕部。

误差为 224×224 RGB 图像逐通道的平均绝对差，范围为 0–255。背景占比较高，建议同时查看腕部下半幅和积木位置。该指标不衡量抓取成功率。
