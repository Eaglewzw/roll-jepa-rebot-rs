"""B601-RS URDF kinematics, multi-layer joint/TCP safety guard, and motion shaping.

Design principles (aligned with Seeed Studio B601-RS hardware & MIT specifications):
- Separates policy target rejections (`TargetLimit` -> MIT HOLD) from measured
  hardware faults (`HardwareFault` -> immediate torque disable / E-STOP).
- Intersects configured joint limits with the verified RS URDF limits and applies
  an inward safety margin on J1-J6 during policy execution.
- Enforces velocity, acceleration, braking-distance, and feedback tracking bounds
  via `rs_driver.control.joint_command`.
- Computes exact TCP forward kinematics from `rebot_b601_rs.urdf` for workspace
  envelope, single-step TCP delta, and optional trial excursion checks.
"""

from __future__ import annotations

import hashlib
import xml.etree.ElementTree as ET
from collections import deque
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
from scipy.spatial.transform import Rotation

from rs_driver.constants import ARM_JOINT_NAMES, JOINT_NAMES
from rs_driver.control.joint_command import (
    bound_position_command_to_feedback,
    braking_velocity_bounds,
    shape_joint_position_command,
)

RS_URDF_PATH = Path(__file__).resolve().parent / "rs_driver" / "urdf" / "rebot_b601_rs.urdf"
RS_URDF_SHA256 = "5bdd810befb456e43222c5ed1fcc9c1a2e4a58100eeace1cbe42d8e023c64948"

# Default B601-RS follower limits (degrees) prior to URDF intersection
DEFAULT_FOLLOWER_LIMITS_DEG: dict[str, tuple[float, float]] = {
    "shoulder_pan": (-145.0, 145.0),
    "shoulder_lift": (0.0, 170.0),
    "elbow_flex": (0.0, 179.91),
    "wrist_flex": (-80.0, 89.95),
    "wrist_yaw": (-90.0, 89.95),
    "wrist_roll": (-130.0, 130.0),
    "gripper": (0.0, 320.0),
}


class TargetLimit(ValueError):
    """A rejected policy target proposal; triggers MIT HOLD rather than hard fault."""


class HardwareFault(RuntimeError):
    """A measured hardware, feedback, thermal, or timing fault; triggers E-STOP."""


@dataclass
class SafetyClampReport:
    """Diagnostics produced by ReBotSafetyGuard on each control tick."""

    raw_target_deg: np.ndarray
    clamped_target_deg: np.ndarray
    velocity_rad_s: np.ndarray
    delta_clamped_mask: np.ndarray
    limit_clamped_mask: np.ndarray
    gripper_clipped: bool = False
    tcp_m: np.ndarray | None = None
    tcp_step_m: float = 0.0


def ensure_finite_vector(values: Sequence[float], size: int, label: str = "vector") -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64).reshape(-1)
    if arr.shape != (size,) or not np.all(np.isfinite(arr)):
        raise ValueError(f"Expected {size} finite values for {label}, got {values!r}")
    return arr


class URDFKinematics:
    """Verified B601-RS URDF joint limits and forward kinematics (gripper_end in base frame)."""

    def __init__(self, urdf_path: Path = RS_URDF_PATH, expected_sha256: str | None = RS_URDF_SHA256) -> None:
        self.urdf_path = Path(urdf_path)
        data = self.urdf_path.read_bytes()
        self.sha256 = hashlib.sha256(data).hexdigest()
        if expected_sha256 is not None and self.sha256 != expected_sha256:
            raise ValueError(
                f"RS URDF SHA-256 mismatch for {self.urdf_path}: "
                f"got {self.sha256}, expected {expected_sha256}"
            )

        root = ET.fromstring(data)
        self.urdf_lower_rad = np.full(6, -np.pi, dtype=np.float64)
        self.urdf_upper_rad = np.full(6, np.pi, dtype=np.float64)
        self._chain: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []

        joint_tags = [f"joint{i}" for i in range(1, 7)] + ["j_gripper_end"]
        for i, j_name in enumerate(joint_tags):
            elem = root.find(f"joint[@name='{j_name}']")
            if elem is None:
                raise ValueError(f"Joint '{j_name}' not found in URDF {self.urdf_path}")
            if i < 6:
                lim = elem.find("limit")
                if lim is None:
                    raise ValueError(f"Joint '{j_name}' missing <limit> in URDF")
                self.urdf_lower_rad[i] = float(lim.get("lower"))
                self.urdf_upper_rad[i] = float(lim.get("upper"))
            origin = elem.find("origin")
            axis_elem = elem.find("axis")
            xyz = np.fromstring(origin.get("xyz", "0 0 0"), sep=" ")
            rpy = np.fromstring(origin.get("rpy", "0 0 0"), sep=" ")
            axis = (
                np.fromstring(axis_elem.get("xyz", "0 0 1"), sep=" ")
                if axis_elem is not None
                else np.array([0.0, 0.0, 1.0], dtype=np.float64)
            )
            self._chain.append((xyz, Rotation.from_euler("xyz", rpy).as_matrix(), axis))

        self._cached_fk = lru_cache(maxsize=64)(self._fk_tuple)

    def _fk_tuple(self, q6: tuple[float, ...]) -> tuple[np.ndarray, np.ndarray]:
        pos = np.zeros(3, dtype=np.float64)
        rot = np.eye(3, dtype=np.float64)
        for i, (xyz, origin_rot, axis) in enumerate(self._chain):
            pos = pos + rot @ xyz
            rot = rot @ origin_rot
            if i < 6:
                rot = rot @ Rotation.from_rotvec(axis * q6[i]).as_matrix()
        return pos, rot

    def forward_kinematics_rad(self, q_rad: Sequence[float]) -> tuple[np.ndarray, np.ndarray]:
        q6 = tuple(float(v) for v in q_rad[:6])
        pos, rot = self._cached_fk(q6)
        return pos.copy(), rot.copy()

    def tcp_position_m(self, q_deg: Sequence[float]) -> np.ndarray:
        q_rad = np.deg2rad(np.asarray(q_deg, dtype=np.float64)[:6])
        pos, _ = self.forward_kinematics_rad(q_rad)
        return pos


class JointProgressWindow:
    """Monitors per-axis convergence over a sliding window to detect physical stalls."""

    def __init__(self, tolerance_rad: float, window_s: float, improvement_rad: float) -> None:
        self.tolerance_rad = float(tolerance_rad)
        self.window_s = float(window_s)
        self.improvement_rad = float(improvement_rad)
        self.history: list[deque[tuple[float, float]]] = [deque() for _ in ARM_JOINT_NAMES]
        self.elapsed_s = np.zeros(6, dtype=np.float64)

    def reset(self) -> None:
        for hist in self.history:
            hist.clear()
        self.elapsed_s.fill(0.0)

    def update(self, errors_rad: Sequence[float], now_s: float) -> list[int]:
        stalled: list[int] = []
        for i, (err, hist) in enumerate(zip(errors_rad, self.history)):
            err_f = float(err)
            if err_f <= self.tolerance_rad:
                hist.clear()
                self.elapsed_s[i] = 0.0
                continue
            hist.append((now_s, err_f))
            while len(hist) > 1 and hist[1][0] <= now_s - self.window_s:
                hist.popleft()
            self.elapsed_s[i] = now_s - hist[0][0]
            recent_peak = max(val for _, val in hist)
            if self.elapsed_s[i] >= self.window_s and recent_peak - err_f < self.improvement_rad:
                stalled.append(i)
        return stalled


class ReBotSafetyGuard:
    """Comprehensive B601-RS joint, TCP workspace, and velocity/acceleration guard."""

    def __init__(
        self,
        safety_cfg: Mapping[str, Any],
        robot_cfg: Mapping[str, Any] | None = None,
        urdf_path: Path = RS_URDF_PATH,
    ) -> None:
        self.safety_cfg = dict(safety_cfg or {})
        self.robot_cfg = dict(robot_cfg or {})
        self.kinematics = URDFKinematics(urdf_path=urdf_path)

        # Tracking / per-step relative limits
        arm_track = float(self.safety_cfg.get("max_relative_target_deg", 3.0))
        wrist_track = float(self.safety_cfg.get("wrist_relative_target_deg", 3.0))
        grip_track = float(self.safety_cfg.get("gripper_relative_target_deg", 12.0))
        self.track_limit_deg = np.array(
            [arm_track, arm_track, arm_track, wrist_track, wrist_track, wrist_track, grip_track],
            dtype=np.float64,
        )
        self.track_limit_rad = np.deg2rad(self.track_limit_deg)

        # Inner shaping window (e.g. 2.7 deg arm / 10.8 deg gripper) strictly inside driver hard track limit
        arm_shape = min(float(self.safety_cfg.get("shaping_relative_target_deg", 2.7)), arm_track, wrist_track)
        grip_shape = min(float(self.safety_cfg.get("gripper_shaping_relative_target_deg", 10.8)), grip_track)
        self.shaping_track_limit_rad = np.deg2rad(
            np.array([arm_shape] * 6 + [grip_shape], dtype=np.float64)
        )

        # Velocity & acceleration limits (SI radians/s for J1-J6 and rad/s for J7)
        arm_vel = float(self.safety_cfg.get("arm_velocity_limit_rad_s", 1.0))
        arm_acc = float(self.safety_cfg.get("arm_acceleration_limit_rad_s2", 2.0))
        grip_vel_deg = float(self.safety_cfg.get("gripper_velocity_limit_deg_s", 300.0))
        grip_acc_deg = float(self.safety_cfg.get("gripper_acceleration_limit_deg_s2", 1200.0))
        self.speed_limit_rad_s = np.array([arm_vel] * 6 + [np.deg2rad(grip_vel_deg)], dtype=np.float64)
        self.accel_limit_rad_s2 = np.array([arm_acc] * 6 + [np.deg2rad(grip_acc_deg)], dtype=np.float64)

        # Gripper bounds
        self.gripper_closed_deg = float(self.safety_cfg.get("gripper_closed_deg", 0.0))
        self.gripper_open_deg = float(self.safety_cfg.get("gripper_open_deg", 320.0))
        self.clip_finite_gripper_policy = bool(self.safety_cfg.get("clip_finite_gripper_policy", True))

        # Joint limits = config_limits intersected with URDF limits (J1-J6)
        self.margin_deg = float(self.safety_cfg.get("joint_limit_margin_deg", 2.0))
        self.margin_rad = np.deg2rad(np.array([self.margin_deg] * 6 + [0.0], dtype=np.float64))
        self.zero_feedback_tol_deg = float(self.robot_cfg.get("zero_feedback_tolerance_deg", 3.0))
        self.zero_feedback_tol_rad = np.deg2rad(self.zero_feedback_tol_deg)

        limits_cfg = self.safety_cfg.get("joint_limits_deg", {})
        hard_lo_rad = np.zeros(7, dtype=np.float64)
        hard_hi_rad = np.zeros(7, dtype=np.float64)
        for i, name in enumerate(JOINT_NAMES):
            default_lo, default_hi = DEFAULT_FOLLOWER_LIMITS_DEG[name]
            cfg_lo, cfg_hi = limits_cfg.get(name, [default_lo, default_hi])
            if i < 6:
                hard_lo_rad[i] = max(np.deg2rad(float(cfg_lo)), self.kinematics.urdf_lower_rad[i])
                hard_hi_rad[i] = min(np.deg2rad(float(cfg_hi)), self.kinematics.urdf_upper_rad[i])
            else:
                hard_lo_rad[i] = np.deg2rad(max(float(cfg_lo), self.gripper_closed_deg))
                hard_hi_rad[i] = np.deg2rad(min(float(cfg_hi), self.gripper_open_deg))
            if hard_lo_rad[i] + self.margin_rad[i] >= hard_hi_rad[i] - self.margin_rad[i]:
                raise ValueError(
                    f"Invalid joint limits for {name}: "
                    f"[{np.rad2deg(hard_lo_rad[i]):.2f}, {np.rad2deg(hard_hi_rad[i]):.2f}] deg"
                )

        self.hard_lower_rad = hard_lo_rad
        self.hard_upper_rad = hard_hi_rad
        self.hard_lower_deg = np.rad2deg(hard_lo_rad)
        self.hard_upper_deg = np.rad2deg(hard_hi_rad)
        self.policy_lower_rad = hard_lo_rad + self.margin_rad
        self.policy_upper_rad = hard_hi_rad - self.margin_rad
        self.policy_lower_deg = np.rad2deg(self.policy_lower_rad)
        self.policy_upper_deg = np.rad2deg(self.policy_upper_rad)

        # TCP workspace envelope (meters in base frame)
        self.enable_tcp_workspace_check = bool(self.safety_cfg.get("enable_tcp_workspace_check", True))
        ws_cfg = self.safety_cfg.get("tcp_workspace_m", {})
        self.tcp_low_m = np.array(
            [
                float(ws_cfg.get("x", [0.015, 0.580])[0]),
                float(ws_cfg.get("y", [-0.365, 0.535])[0]),
                float(ws_cfg.get("z", [0.025, 0.460])[0]),
            ],
            dtype=np.float64,
        )
        self.tcp_high_m = np.array(
            [
                float(ws_cfg.get("x", [0.015, 0.580])[1]),
                float(ws_cfg.get("y", [-0.365, 0.535])[1]),
                float(ws_cfg.get("z", [0.025, 0.460])[1]),
            ],
            dtype=np.float64,
        )
        if np.any(self.tcp_low_m >= self.tcp_high_m):
            raise ValueError(f"Invalid TCP workspace bounds: {self.tcp_low_m} .. {self.tcp_high_m}")

        self.max_tcp_step_m = float(self.safety_cfg.get("max_tcp_step_m", 0.025))

        # Optional trial excursion limits
        arm_exc = self.safety_cfg.get("trial_max_arm_excursion_deg")
        tcp_exc = self.safety_cfg.get("trial_max_tcp_excursion_m")
        self.trial_max_arm_excursion_deg: float | None = None if arm_exc is None else float(arm_exc)
        self.trial_max_tcp_excursion_m: float | None = None if tcp_exc is None else float(tcp_exc)

        init_q_rad = np.asarray(
            self.robot_cfg.get("initial_q_rad", [0.0, 0.8, 0.8, 0.0, 0.0, 0.0]),
            dtype=np.float64,
        )
        self.initial_arm_rad = init_q_rad[:6].copy()

    def apply_workspace_override(self, workspace_6: Sequence[float]) -> None:
        """Tighten (intersect) TCP workspace bounds with [xmin, xmax, ymin, ymax, zmin, zmax]."""
        ws = ensure_finite_vector(workspace_6, 6, "workspace").reshape(3, 2)
        lo = np.maximum(self.tcp_low_m, ws[:, 0])
        hi = np.minimum(self.tcp_high_m, ws[:, 1])
        if np.any(lo >= hi):
            raise ValueError(
                f"Workspace override has empty intersection with training bounds: lo={lo}, hi={hi}"
            )
        self.tcp_low_m = lo
        self.tcp_high_m = hi

    def enable_trial_mode(
        self,
        *,
        arm_excursion_deg: float = 5.0,
        tcp_excursion_m: float = 0.03,
        max_tcp_step_m: float = 0.005,
    ) -> None:
        """Apply conservative trial excursion and single-step TCP caps (only tightens)."""
        self.trial_max_arm_excursion_deg = (
            float(arm_excursion_deg)
            if self.trial_max_arm_excursion_deg is None
            else min(self.trial_max_arm_excursion_deg, float(arm_excursion_deg))
        )
        self.trial_max_tcp_excursion_m = (
            float(tcp_excursion_m)
            if self.trial_max_tcp_excursion_m is None
            else min(self.trial_max_tcp_excursion_m, float(tcp_excursion_m))
        )
        self.max_tcp_step_m = min(self.max_tcp_step_m, float(max_tcp_step_m))

    @staticmethod
    def check_stationary_rad(
        q1_rad: Sequence[float],
        q2_rad: Sequence[float],
        tolerance_deg: float = 0.1,
    ) -> None:
        """Verify robot is stationary between two pre-enable feedback samples."""
        a = ensure_finite_vector(q1_rad, 7, "q1_rad")
        b = ensure_finite_vector(q2_rad, 7, "q2_rad")
        diff_deg = np.rad2deg(np.abs(a[:6] - b[:6]))
        if np.any(diff_deg > tolerance_deg):
            axis = int(np.argmax(diff_deg))
            raise ValueError(
                f"Robot moved before enable on J{axis + 1}: "
                f"{diff_deg[axis]:.3f} deg > {tolerance_deg:.2f} deg"
            )

    def check_straight_path_rad(
        self,
        start_rad: Sequence[float],
        goal_rad: Sequence[float],
        *,
        steps: int = 51,
        preparing: bool = True,
        gravity_fn: Any = None,
        torque_limit_nm: Sequence[float] | None = None,
    ) -> None:
        """Sample 51 points along start->goal and verify pose limits & optional gravity torque."""
        start = ensure_finite_vector(start_rad, 7, "start_rad")
        goal = ensure_finite_vector(goal_rad, 7, "goal_rad")
        t_limit = None if torque_limit_nm is None else ensure_finite_vector(torque_limit_nm, 6, "torque_limit_nm")
        for alpha in np.linspace(0.0, 1.0, max(2, int(steps))):
            q = (1.0 - alpha) * start + alpha * goal
            self.check_pose_rad(q, preparing=preparing, measured=False)
            if gravity_fn is not None and t_limit is not None:
                tau = ensure_finite_vector(gravity_fn(q[:6]), 6, "gravity_torque")
                if np.any(np.abs(tau) > t_limit + 1e-6):
                    axis = int(np.argmax(np.abs(tau) - t_limit))
                    raise ValueError(
                        f"Gravity torque along path exceeds MIT limit on J{axis + 1}: "
                        f"|{tau[axis]:.2f}| > {t_limit[axis]:.2f} Nm"
                    )

    def check_pose_rad(
        self,
        q_rad: Sequence[float],
        *,
        anchor_rad: Sequence[float] | None = None,
        preparing: bool = False,
        measured: bool = False,
    ) -> np.ndarray:
        """Validate 7D pose (radians) against joint limits, TCP workspace, and trial excursion.

        Returns:
            TCP position [x, y, z] in meters.
        """
        q = ensure_finite_vector(q_rad, 7, "joint_pose_rad")
        low = self.policy_lower_rad.copy()
        high = self.policy_upper_rad.copy()
        if preparing:
            if anchor_rad is not None:
                raise ValueError("Preparing mode must not be used with policy anchor")
            # Allow J2/J3 down to 0 deg command (and -zero_feedback_tol measured) during staging/homing
            low[1:3] = self.hard_lower_rad[1:3] - (self.zero_feedback_tol_rad if measured else 0.0)
        if measured:
            # Commands stay strictly inside inward-margined policy limits; measured feedback
            # E-STOP redline uses hard limits + small dynamic overshoot margin so normal
            # motion near soft boundaries never drops the arm in mid-air.
            arm_meas_tol = np.deg2rad(3.0)
            grip_meas_tol = np.deg2rad(10.0)
            low[:6] = np.minimum(low[:6], self.hard_lower_rad[:6] - arm_meas_tol)
            high[:6] = np.maximum(high[:6], self.hard_upper_rad[:6] + arm_meas_tol)
            low[6] = self.hard_lower_rad[6] - grip_meas_tol
            high[6] = self.hard_upper_rad[6] + grip_meas_tol

        bad = np.flatnonzero((q < low - 1e-9) | (q > high + 1e-9))
        if len(bad):
            kind = "measured" if measured else "target"
            detail = ", ".join(
                f"J{i + 1}({JOINT_NAMES[i]}) {kind}={np.rad2deg(q[i]):.2f} deg "
                f"[allowed {np.rad2deg(low[i]):.2f}..{np.rad2deg(high[i]):.2f}]"
                for i in bad
            )
            raise ValueError(f"Joint out of safe range: {detail}")

        tcp_m, _ = self.kinematics.forward_kinematics_rad(q[:6])
        if self.enable_tcp_workspace_check and not preparing:
            if np.any((tcp_m < self.tcp_low_m) | (tcp_m > self.tcp_high_m)):
                raise ValueError(
                    f"TCP {np.round(tcp_m, 4).tolist()} m outside workspace "
                    f"[{np.round(self.tcp_low_m, 3).tolist()} .. {np.round(self.tcp_high_m, 3).tolist()}]"
                )

        if anchor_rad is not None:
            anchor = ensure_finite_vector(anchor_rad, 7, "anchor_rad")
            if self.trial_max_arm_excursion_deg is not None:
                arm_delta_deg = np.rad2deg(np.abs(q[:6] - anchor[:6]))
                if np.any(arm_delta_deg > self.trial_max_arm_excursion_deg + 1e-6):
                    axis = int(np.argmax(arm_delta_deg))
                    raise ValueError(
                        f"Trial excursion limit exceeded on J{axis + 1}: "
                        f"{arm_delta_deg[axis]:.2f} deg > {self.trial_max_arm_excursion_deg:.2f} deg"
                    )
            if self.trial_max_tcp_excursion_m is not None:
                anchor_tcp_m, _ = self.kinematics.forward_kinematics_rad(anchor[:6])
                tcp_disp = float(np.linalg.norm(tcp_m - anchor_tcp_m))
                if tcp_disp > self.trial_max_tcp_excursion_m + 1e-6:
                    raise ValueError(
                        f"Trial TCP excursion limit exceeded: "
                        f"{tcp_disp * 1000.0:.1f} mm > {self.trial_max_tcp_excursion_m * 1000.0:.1f} mm"
                    )
        return tcp_m

    def check_pose_deg(
        self,
        q_deg: Sequence[float],
        *,
        anchor_deg: Sequence[float] | None = None,
        preparing: bool = False,
        measured: bool = False,
    ) -> np.ndarray:
        anchor_rad = None if anchor_deg is None else np.deg2rad(np.asarray(anchor_deg, dtype=np.float64))
        return self.check_pose_rad(
            np.deg2rad(np.asarray(q_deg, dtype=np.float64)),
            anchor_rad=anchor_rad,
            preparing=preparing,
            measured=measured,
        )

    def check_start_corridor_rad(self, q_rad: Sequence[float]) -> None:
        """Ensure automatic startup only begins near the home-to-initial corridor."""
        q = ensure_finite_vector(q_rad, 7, "start_pose_rad")
        self.check_pose_rad(q, preparing=True, measured=True)
        denom = max(float(self.initial_arm_rad[1] + self.initial_arm_rad[2]), 1e-6)
        u = float(np.clip((q[1] + q[2]) / denom, 0.0, 1.0))
        corridor_tol_rad = np.deg2rad([8.0, 4.0, 4.0, 6.0, 8.0, 8.0])
        deviation = np.abs(q[:6] - u * self.initial_arm_rad)
        if np.any(deviation > corridor_tol_rad):
            axis = int(np.argmax(deviation - corridor_tol_rad))
            raise ValueError(
                f"Start pose deviates from home-to-initial corridor on J{axis + 1} "
                f"({np.rad2deg(deviation[axis]):.2f} deg > {np.rad2deg(corridor_tol_rad[axis]):.1f} deg); "
                "refusing automatic staging."
            )

    def shape_policy_target_deg(
        self,
        raw_target_deg: Sequence[float],
        current_state_deg: Sequence[float],
        previous_velocity_rad_s: Sequence[float],
        dt_s: float,
        *,
        anchor_deg: Sequence[float] | None = None,
        last_command_deg: Sequence[float] | None = None,
    ) -> SafetyClampReport:
        """Shape and validate a 7D policy joint target (degrees) with velocity/accel/braking bounds.

        Raises:
            TargetLimit: If the shaped target violates joint limits, TCP workspace,
                single-step TCP delta, or trial excursion limits (caller enters MIT HOLD).
        """
        try:
            raw_deg = ensure_finite_vector(raw_target_deg, 7, "raw_target_deg")
            curr_deg = ensure_finite_vector(current_state_deg, 7, "current_state_deg")
            prev_vel = ensure_finite_vector(previous_velocity_rad_s, 7, "previous_velocity_rad_s")
        except ValueError as exc:
            raise TargetLimit(str(exc)) from exc

        dt = float(np.clip(dt_s, 1e-3, 0.05))
        curr_rad = np.deg2rad(curr_deg)
        anchor_rad = None if anchor_deg is None else np.deg2rad(np.asarray(anchor_deg, dtype=np.float64))

        # Finite gripper saturation is handled independently so J7 overshoot doesn't freeze J1-J6
        target_deg = raw_deg.copy()
        gripper_clipped = False
        if self.clip_finite_gripper_policy:
            clipped_grip = float(np.clip(target_deg[6], self.gripper_closed_deg, self.gripper_open_deg))
            if abs(clipped_grip - target_deg[6]) > 1e-6:
                gripper_clipped = True
            target_deg[6] = clipped_grip

        target_rad = np.deg2rad(target_deg)
        prev_cmd_rad = curr_rad if last_command_deg is None else np.deg2rad(np.asarray(last_command_deg, dtype=np.float64))

        # 1. Shape J1-J6 with velocity, acceleration, braking-to-limit, and tracking bounds
        arm_curr = curr_rad[:6]
        arm_prev_vel = prev_vel[:6]
        arm_lo = self.policy_lower_rad[:6]
        arm_hi = self.policy_upper_rad[:6]
        brake_lo, brake_hi = braking_velocity_bounds(
            arm_curr, arm_lo, arm_hi, self.accel_limit_rad_s2[:6], reaction_time_s=dt
        )
        dv = self.accel_limit_rad_s2[:6] * dt
        v_lo = np.maximum.reduce((-self.speed_limit_rad_s[:6], (arm_lo - arm_curr) / dt, arm_prev_vel - dv, brake_lo))
        v_hi = np.minimum.reduce((self.speed_limit_rad_s[:6], (arm_hi - arm_curr) / dt, arm_prev_vel + dv, brake_hi))
        if np.any(v_lo > v_hi + 1e-9):
            raise TargetLimit("No feasible arm velocity satisfies braking and acceleration limits")
        v_hi = np.maximum(v_lo, v_hi)

        # Desired velocity to reach target over control tick, then clamp by track window & velocity bounds
        desired_arm_vel = (target_rad[:6] - arm_curr) / dt
        arm_vel = np.clip(desired_arm_vel, v_lo, v_hi)
        arm_goal = arm_curr + arm_vel * dt
        arm_goal = bound_position_command_to_feedback(
            arm_goal,
            arm_curr,
            self.shaping_track_limit_rad[:6],
            lower_limit=arm_lo,
            upper_limit=arm_hi,
        )
        arm_vel = (arm_goal - arm_curr) / dt

        # 2. Shape J7 gripper smoothly without momentum overshoot past the policy target
        grip_err_rad = target_rad[6] - prev_cmd_rad[6]
        grip_prev_vel = prev_vel[6] if (prev_vel[6] * grip_err_rad > 0.0) else 0.0
        grip_shaped, _ = shape_joint_position_command(
            previous_position=prev_cmd_rad[6:7],
            previous_velocity=np.array([grip_prev_vel], dtype=np.float64),
            target_position=target_rad[6:7],
            dt_s=dt,
            max_speed=self.speed_limit_rad_s[6:7],
            max_acceleration=self.accel_limit_rad_s2[6:7],
            lower_limit=self.policy_lower_rad[6:7],
            upper_limit=self.policy_upper_rad[6:7],
            brake_at_target=True,
        )
        # Never overshoot past the requested target angle
        lo_step = min(prev_cmd_rad[6], target_rad[6])
        hi_step = max(prev_cmd_rad[6], target_rad[6])
        grip_no_overshoot = np.array([float(np.clip(grip_shaped[0], lo_step, hi_step))], dtype=np.float64)
        grip_goal = bound_position_command_to_feedback(
            grip_no_overshoot,
            curr_rad[6:7],
            self.shaping_track_limit_rad[6:7],
            lower_limit=self.policy_lower_rad[6:7],
            upper_limit=self.policy_upper_rad[6:7],
        )[0]
        grip_vel = float(
            np.clip(
                (grip_goal - prev_cmd_rad[6]) / dt,
                -self.speed_limit_rad_s[6],
                self.speed_limit_rad_s[6],
            )
        )

        final_rad = np.r_[arm_goal, grip_goal]
        final_vel = np.r_[arm_vel, grip_vel]
        final_deg = np.rad2deg(final_rad)

        # 3. Validate final target against joint limits, TCP workspace, trial excursion, and single-step TCP delta
        try:
            curr_tcp_m, _ = self.kinematics.forward_kinematics_rad(curr_rad[:6])
            next_tcp_m = self.check_pose_rad(final_rad, anchor_rad=anchor_rad, preparing=False, measured=False)
        except ValueError as exc:
            raise TargetLimit(str(exc)) from exc

        tcp_step_m = float(np.linalg.norm(next_tcp_m - curr_tcp_m))
        if self.max_tcp_step_m > 0.0 and tcp_step_m > self.max_tcp_step_m + 1e-9:
            raise TargetLimit(
                f"Single-step TCP displacement {tcp_step_m * 1000.0:.1f} mm exceeds limit "
                f"{self.max_tcp_step_m * 1000.0:.1f} mm"
            )

        # Compute clamp masks for diagnostics
        raw_delta_deg = target_deg - curr_deg
        clamped_delta_deg = final_deg - curr_deg
        delta_clamped_mask = np.abs(raw_delta_deg - clamped_delta_deg) > 1e-3
        limit_clamped_mask = (
            (raw_deg < self.policy_lower_deg - 1e-6) | (raw_deg > self.policy_upper_deg + 1e-6)
        )

        return SafetyClampReport(
            raw_target_deg=raw_deg.astype(np.float32),
            clamped_target_deg=final_deg.astype(np.float32),
            velocity_rad_s=final_vel.astype(np.float32),
            delta_clamped_mask=delta_clamped_mask,
            limit_clamped_mask=limit_clamped_mask,
            gripper_clipped=gripper_clipped,
            tcp_m=next_tcp_m.astype(np.float32),
            tcp_step_m=tcp_step_m,
        )
