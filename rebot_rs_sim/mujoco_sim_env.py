"""Local MuJoCo Dual-Camera Simulation Environment for Seeed Studio ReBot B601 RS.

Official Seeed Studio mesh and contact model with a dual-camera appearance
profile calibrated against the B601 RS block-stacking recordings.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Any, Sequence

import numpy as np

# Prefer EGL for headless GPU rendering before importing mujoco (falls back to osmesa if needed).
os.environ.setdefault("MUJOCO_GL", "egl")

import mujoco

if __package__:
    from .scene_appearance import RecordingRoom, WRIST_FOVY, WRIST_POS, WRIST_QUAT, configure_visuals
else:
    from scene_appearance import RecordingRoom, WRIST_FOVY, WRIST_POS, WRIST_QUAT, configure_visuals

logger = logging.getLogger("rebot_rs_sim")

SIM_DIR = Path(__file__).resolve().parent
DEFAULT_XML_PATH = SIM_DIR / "rebot_b601_rs_scene.xml"

ARM_JOINT_NAMES: tuple[str, ...] = (
    "joint1",
    "joint2",
    "joint3",
    "joint4",
    "joint5",
    "joint6",
)
# Official rs_arm.xml couples joint7 (0..0.05 m) 1:1 to joint_left and joint_right via <equality>
GRIPPER_COUPLER_JOINT: str = "joint7"
GRIPPER_FINGER_JOINTS: tuple[str, ...] = ("joint_left", "joint_right")

GRIPPER_OPEN_DEG: float = 310.12
GRIPPER_CLOSED_DEG: float = 0.0
GRIPPER_MAX_SLIDE_M: float = 0.050

# MIT-like PD gains + gravity feedforward for official <motor> actuators
# Simulation only. The low-inertia wrist already has damping in the RS MJCF.
# Excess derivative feedback causes alternating torques during loaded rotation.
ARM_KP = np.array([572., 403., 297., 198., 162., 182.])
ARM_KD = np.array([22., 28.8, 23., 10., 7.2, 1.])
GRIPPER_KP = 9200.0
GRIPPER_KD = 85.0

# Default initial pose aligned with episode_000000.hdf5 frame 0 (degrees)
DEFAULT_INIT_Q_DEG = np.array(
    [0.10, 45.05, 43.75, -0.12, 0.10, 0.00, GRIPPER_OPEN_DEG],
    dtype=np.float32,
)
# Default 3.5cm block positions aligned with episode_000000.hdf5 FK grasp & place (tabletop z=0.015m)
DEFAULT_SRC_POS = np.array([0.408, 0.175, 0.0325], dtype=np.float64)
DEFAULT_TGT_POS = np.array([0.270, 0.288, 0.0325], dtype=np.float64)

BLOCK_COLOR_RGBA: dict[str, tuple[float, float, float, float]] = {
    # Diffuse albedos under the scene skylight, before camera exposure.
    "red": (0.644, 0.160, 0.221, 1.0),
    "green": (0.125, 0.600, 0.533, 1.0),
    "yellow": (0.88, 0.76, 0.32, 1.0),
    "light_blue": (0.125, 0.673, 0.747, 1.0),
    "dark_blue": (0.105, 0.356, 0.68, 1.0),
    # Convenient aliases
    "light blue": (0.125, 0.673, 0.747, 1.0),
    "dark blue": (0.105, 0.356, 0.68, 1.0),
    "blue": (0.105, 0.356, 0.68, 1.0),
}


def gripper_deg_to_slide_m(gripper_deg: float) -> float:
    ratio = float(np.clip(gripper_deg, GRIPPER_CLOSED_DEG, GRIPPER_OPEN_DEG)) / GRIPPER_OPEN_DEG
    return ratio * GRIPPER_MAX_SLIDE_M


def gripper_slide_m_to_deg(slide_m: float) -> float:
    ratio = float(np.clip(slide_m, 0.0, GRIPPER_MAX_SLIDE_M)) / GRIPPER_MAX_SLIDE_M
    return ratio * GRIPPER_OPEN_DEG


class ReBotRSMuJoCoEnv:
    """25Hz dual-camera MuJoCo simulation environment using the official ReBot B601 RS model."""

    def __init__(
        self,
        xml_path: str | Path = DEFAULT_XML_PATH,
        camera_width: int = 640,
        camera_height: int = 480,
        wrist_fovy: float | None = WRIST_FOVY,
        camera_profile: str = "early",
    ) -> None:
        if camera_profile not in ("early", "late", "native"):
            raise ValueError("camera_profile must be early, late, or native")
        self._main_cam_name = "main_late" if camera_profile == "late" else "main"
        self.xml_path = Path(xml_path)
        if not self.xml_path.is_file():
            raise FileNotFoundError(f"MuJoCo scene XML not found: {self.xml_path}")

        self.camera_width = int(camera_width)
        self.camera_height = int(camera_height)

        self.model = mujoco.MjModel.from_xml_path(str(self.xml_path))
        self.data = mujoco.MjData(self.model)

        # Official wrist camera is named `wrist_rgb` in official_rs/mjcf/rs_arm.xml
        # Refined from the UVC32 preset using dataset finger and block projections.
        self._wrist_cam_name = "wrist_rgb"
        wrist_cam_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_CAMERA, self._wrist_cam_name)
        if wrist_cam_id < 0:
            self._wrist_cam_name = "wrist"
            wrist_cam_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_CAMERA, self._wrist_cam_name)
        if wrist_cam_id >= 0:
            self.model.cam_pos[wrist_cam_id] = WRIST_POS
            self.model.cam_quat[wrist_cam_id] = WRIST_QUAT
            if wrist_fovy is not None:
                self.model.cam_fovy[wrist_cam_id] = float(wrist_fovy)

        # Resolve joint qpos & dof addresses for official rs_arm.xml
        self._arm_jnt_ids = [
            int(mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, name))
            for name in ARM_JOINT_NAMES
        ]
        self._arm_qpos_ids = [int(self.model.jnt_qposadr[j]) for j in self._arm_jnt_ids]
        self._arm_dof_ids = [int(self.model.jnt_dofadr[j]) for j in self._arm_jnt_ids]

        grip_jnt_id = int(mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, GRIPPER_COUPLER_JOINT))
        self._grip_qpos_id = int(self.model.jnt_qposadr[grip_jnt_id])
        self._grip_dof_id = int(self.model.jnt_dofadr[grip_jnt_id])

        self._finger_qpos_ids = [
            int(self.model.jnt_qposadr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, name)])
            for name in GRIPPER_FINGER_JOINTS
        ]

        # Resolve actuator IDs (official rs_arm.xml uses joint1_motor..joint7_motor)
        self._arm_act_ids = [
            int(mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, f"joint{i}_motor"))
            for i in range(1, 7)
        ]
        self._grip_act_id = int(mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, "joint7_motor"))

        # Resolve freejoint qpos addresses & geom IDs for the two interactive blocks
        src_jnt_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "src_block_free")
        tgt_jnt_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "tgt_block_free")
        self._src_qpos_adr = int(self.model.jnt_qposadr[src_jnt_id])
        self._tgt_qpos_adr = int(self.model.jnt_qposadr[tgt_jnt_id])

        self._src_geom_id = int(mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "src_block_geom"))
        self._tgt_geom_id = int(mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "tgt_block_geom"))
        self._src_body_id = int(mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "src_block"))
        self._tgt_body_id = int(mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "tgt_block"))

        # Official rs_arm.xml defines site `tcp` at gripper_end origin
        self._tcp_site_id = int(mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "tcp"))
        self._jaw_ids = {self.model.body("gripper_" + side).id for side in ("left", "right")}
        self._jaw_contact = self._both_jaws = False
        self._wrench = np.empty(6)

        configure_visuals(self.model)
        self._room = None if camera_profile == "native" else RecordingRoom(
            self.model, (self.camera_width, self.camera_height), camera_profile
        )
        self._renderer = self._create_renderer()

    def _create_renderer(self) -> mujoco.Renderer:
        """Create offscreen MuJoCo Renderer using EGL, with automatic fallback to OSMesa."""
        try:
            renderer = mujoco.Renderer(self.model, height=self.camera_height, width=self.camera_width)
            logger.info(
                "Initialized Official RS MuJoCo Renderer (%dx%d, MUJOCO_GL=%s, wrist_cam=%s)",
                self.camera_width,
                self.camera_height,
                os.environ.get("MUJOCO_GL", "default"),
                self._wrist_cam_name,
            )
            return renderer
        except Exception as egl_exc:
            if os.environ.get("MUJOCO_GL") != "osmesa":
                logger.warning(
                    "MuJoCo Renderer failed with MUJOCO_GL=%s (%s); falling back to osmesa.",
                    os.environ.get("MUJOCO_GL"),
                    egl_exc,
                )
                os.environ["MUJOCO_GL"] = "osmesa"
                return mujoco.Renderer(self.model, height=self.camera_height, width=self.camera_width)
            raise

    def set_block_color(self, which: str, color_name: str) -> None:
        """Dynamically change block RGBA via mjModel.geom_rgba."""
        key = color_name.strip().lower().replace("-", "_")
        if key not in BLOCK_COLOR_RGBA:
            raise ValueError(
                f"Unknown block color '{color_name}'. Supported: {sorted(BLOCK_COLOR_RGBA.keys())}"
            )
        rgba = np.array(BLOCK_COLOR_RGBA[key], dtype=np.float32)
        geom_id = self._src_geom_id if which == "src" else self._tgt_geom_id
        self.model.geom_matid[geom_id] = -1
        self.model.geom_rgba[geom_id] = rgba

    def set_robot_q_deg(self, q_deg: Sequence[float]) -> None:
        """Teleport robot joints directly to q_deg (useful for static keyframe inspection)."""
        q = np.asarray(q_deg, dtype=np.float32).reshape(7)
        arm_rad = np.deg2rad(q[:6])
        slide_m = gripper_deg_to_slide_m(float(q[6]))
        for idx, qpos_adr in enumerate(self._arm_qpos_ids):
            self.data.qpos[qpos_adr] = float(arm_rad[idx])
        self.data.qpos[self._grip_qpos_id] = slide_m
        for f_adr in self._finger_qpos_ids:
            self.data.qpos[f_adr] = slide_m
        self.data.qvel[:] = 0.0
        mujoco.mj_forward(self.model, self.data)

    def _apply_pd_gravity_ctrl(self, target_arm_rad: np.ndarray, target_slide_m: float) -> None:
        """Compute MIT-style PD + gravity feedforward torques for official <motor> actuators."""
        q_arm = np.array([self.data.qpos[adr] for adr in self._arm_qpos_ids], dtype=np.float64)
        qd_arm = np.array([self.data.qvel[dof] for dof in self._arm_dof_ids], dtype=np.float64)
        bias_arm = np.array([self.data.qfrc_bias[dof] for dof in self._arm_dof_ids], dtype=np.float64)
        tau_arm = ARM_KP * (target_arm_rad - q_arm) - ARM_KD * qd_arm + bias_arm

        for idx, act_id in enumerate(self._arm_act_ids):
            lo, hi = self.model.actuator_ctrlrange[act_id]
            self.data.ctrl[act_id] = float(np.clip(tau_arm[idx], lo, hi))

        q_grip = float(self.data.qpos[self._grip_qpos_id])
        qd_grip = float(self.data.qvel[self._grip_dof_id])
        f_grip = GRIPPER_KP * (target_slide_m - q_grip) - GRIPPER_KD * qd_grip
        g_lo, g_hi = self.model.actuator_ctrlrange[self._grip_act_id]
        self.data.ctrl[self._grip_act_id] = float(np.clip(f_grip, g_lo, g_hi))

    def reset(
        self,
        src_color: str = "red",
        tgt_color: str = "green",
        init_q_deg: Sequence[float] | None = None,
        src_pos: Sequence[float] | None = None,
        tgt_pos: Sequence[float] | None = None,
        settle_steps: int = 100,
        src_yaw: float = 0.,
        tgt_yaw: float = 0.,
    ) -> tuple[dict[str, np.ndarray], np.ndarray, dict[str, Any]]:
        """Reset robot pose, block colors/positions, and return initial (cameras, state_deg, info)."""
        mujoco.mj_resetData(self.model, self.data)
        self._jaw_contact = self._both_jaws = False

        self.set_block_color("src", src_color)
        self.set_block_color("tgt", tgt_color)

        q_init = (
            np.asarray(init_q_deg, dtype=np.float32).reshape(7)
            if init_q_deg is not None
            else DEFAULT_INIT_Q_DEG.copy()
        )
        arm_rad = np.deg2rad(q_init[:6]).astype(np.float64)
        slide_m = gripper_deg_to_slide_m(float(q_init[6]))

        s_pos = np.asarray(src_pos, dtype=np.float64).reshape(3) if src_pos is not None else DEFAULT_SRC_POS.copy()
        t_pos = np.asarray(tgt_pos, dtype=np.float64).reshape(3) if tgt_pos is not None else DEFAULT_TGT_POS.copy()

        self.data.qpos[self._src_qpos_adr : self._src_qpos_adr + 3] = s_pos
        self.data.qpos[self._src_qpos_adr + 3 : self._src_qpos_adr + 7] = [np.cos(src_yaw/2), 0, 0, np.sin(src_yaw/2)]
        self.data.qpos[self._tgt_qpos_adr : self._tgt_qpos_adr + 3] = t_pos
        self.data.qpos[self._tgt_qpos_adr + 3 : self._tgt_qpos_adr + 7] = [np.cos(tgt_yaw/2), 0, 0, np.sin(tgt_yaw/2)]

        self.set_robot_q_deg(q_init)
        for _ in range(max(0, int(settle_steps))):
            self._apply_pd_gravity_ctrl(arm_rad, slide_m)
            mujoco.mj_step(self.model, self.data)

        return self.render_cameras(), self.get_state_deg(), self.get_info()

    def get_state_deg(self) -> np.ndarray:
        """Return current 7D joint state in degrees: [j1..j6_deg, gripper_deg]."""
        arm_deg = np.rad2deg([self.data.qpos[adr] for adr in self._arm_qpos_ids])
        slide_avg = 0.5 * (
            float(self.data.qpos[self._finger_qpos_ids[0]])
            + float(self.data.qpos[self._finger_qpos_ids[1]])
        )
        grip_deg = gripper_slide_m_to_deg(slide_avg)
        return np.array([*arm_deg, grip_deg], dtype=np.float32)

    def render_cameras(self) -> dict[str, np.ndarray]:
        """Render both `main` and official `wrist_rgb` 640x480 RGB uint8 frames."""
        if self._room is not None:
            return {
                "main": self._room.render(self._renderer, self.data, self._main_cam_name),
                "wrist": self._room.render(self._renderer, self.data, self._wrist_cam_name),
            }
        frames: dict[str, np.ndarray] = {}
        self._renderer.update_scene(self.data, camera="main")
        frames["main"] = np.ascontiguousarray(self._renderer.render(), dtype=np.uint8)
        self._renderer.update_scene(self.data, camera=self._wrist_cam_name)
        frames["wrist"] = np.ascontiguousarray(self._renderer.render(), dtype=np.uint8)
        return frames

    def _loaded_contact(self, index: int) -> bool:
        # The RS jaws have a 0.15 mm contact margin. Positive separation
        # can still carry load. Ignore proximity pairs with no normal force.
        mujoco.mj_contactForce(self.model, self.data, index, self._wrench)
        return self._wrench[0] > 1e-4

    def get_info(self) -> dict[str, Any]:
        """Compute task-relevant geometric metrics for evaluation and HUD overlay."""
        tcp_pos = self.data.site_xpos[self._tcp_site_id].copy()
        src_pos = self.data.xpos[self._src_body_id].copy()
        tgt_pos = self.data.xpos[self._tgt_body_id].copy()

        tcp_to_src_dist_m = float(np.linalg.norm(tcp_pos - src_pos))
        src_height_m = float(src_pos[2])
        src_to_tgt_xy_dist_m = float(np.linalg.norm(src_pos[:2] - tgt_pos[:2]))
        supported = any(
            {int(c.geom1), int(c.geom2)} == {self._src_geom_id, self._tgt_geom_id}
            and self._loaded_contact(i)
            for i, c in enumerate(self.data.contact)
        )
        # 3.5cm block stacked on top of 3.5cm block (tabletop z=0.015m) -> src center z ~= 0.0675m
        stacked_success = bool(
            src_to_tgt_xy_dist_m < 0.032 and 0.056 <= src_height_m <= 0.088
        )

        return {
            "tcp_pos_m": tcp_pos.tolist(),
            "src_pos_m": src_pos.tolist(),
            "tgt_pos_m": tgt_pos.tolist(),
            "tcp_to_src_dist_m": tcp_to_src_dist_m,
            "src_height_m": src_height_m,
            "src_to_tgt_xy_dist_m": src_to_tgt_xy_dist_m,
            "stacked_success": stacked_success,
            "jaw_contact": self._jaw_contact,
            "both_jaws": self._both_jaws,
            "released_stack": stacked_success and supported and not self._jaw_contact,
        }

    def step(
        self,
        target_q_deg: Sequence[float],
        sim_steps: int | None = None,
        *,
        render: bool = True,
    ) -> tuple[dict[str, np.ndarray], np.ndarray, dict[str, Any]]:
        """Advance one 25 Hz tick unless an explicit substep count is requested."""
        if sim_steps is None:
            sim_steps = round(.04 / self.model.opt.timestep)
            if not np.isclose(sim_steps * self.model.opt.timestep, .04):
                raise ValueError("Physics timestep must divide the 40 ms control period")
        target = np.asarray(target_q_deg, dtype=np.float32).reshape(7)
        target_arm_rad = np.deg2rad(target[:6]).astype(np.float64)
        for idx, jnt_id in enumerate(self._arm_jnt_ids):
            lo, hi = self.model.jnt_range[jnt_id]
            target_arm_rad[idx] = float(np.clip(target_arm_rad[idx], lo, hi))
        target_slide_m = gripper_deg_to_slide_m(float(target[6]))

        self._jaw_contact = self._both_jaws = False
        for _ in range(int(sim_steps)):
            self._apply_pd_gravity_ctrl(target_arm_rad, target_slide_m)
            mujoco.mj_step(self.model, self.data)
            if self._both_jaws:
                continue
            jaws = set()
            for i, contact in enumerate(self.data.contact):
                a, b = contact.geom
                if self._src_geom_id in (a, b):
                    body = self.model.geom_bodyid[b if a == self._src_geom_id else a]
                    if body in self._jaw_ids and self._loaded_contact(i):
                        jaws.add(int(body))
            self._jaw_contact |= bool(jaws)
            self._both_jaws = len(jaws) == 2

        return self.render_cameras() if render else {}, self.get_state_deg(), self.get_info()

    def forward_kinematics_tcp(self, q_deg: Sequence[float]) -> np.ndarray:
        """Pure kinematic FK query in MuJoCo (does not modify live simulation state)."""
        scratch = mujoco.MjData(self.model)
        q = np.asarray(q_deg, dtype=np.float32).reshape(-1)
        arm_rad = np.deg2rad(q[:6])
        for idx, qpos_adr in enumerate(self._arm_qpos_ids):
            scratch.qpos[qpos_adr] = float(arm_rad[idx])
        mujoco.mj_forward(self.model, scratch)
        return scratch.site_xpos[self._tcp_site_id].copy()

    def close(self) -> None:
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None
