"""Hardware & Mock Robot Interface for Seeed Studio ReBot B601 RS (CAN / MIT mode).

Safety & Architecture Notes:
- Primary Roll-JEPA control operates directly in 7D absolute joint space (degrees):
    [shoulder_pan, shoulder_lift, elbow_flex, wrist_flex, wrist_yaw, wrist_roll, gripper]
- Gripper is continuous in [0.0, 310.12] degrees and is NEVER binarized.
- Hardware transport uses the embedded `rs_driver` (`RSFollower` + `motorbridge` +
  `MITCommandDispatcher` with Pinocchio gravity feedforward + `StartupPoseMover`).
- Multi-layer safety checks are enforced via `ReBotSafetyGuard` in BOTH real and mock modes:
    * `TargetLimit` (policy proposal rejected) -> locks `MIT HOLD` (zero-velocity hold
      at last valid target, does not auto-recover, waits for operator Ctrl+C return-to-zero).
    * `HardwareFault` (feedback timeout, thermal >= 80C, fault code, measured out-of-range)
      -> immediate E-STOP (disables all 7 motors without forcing return-to-zero).
- Any Cartesian / end-effector pose command delegates strictly to `OfficialReBotRSIKAdapter`.
"""

from __future__ import annotations

import logging
import math
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from official_ik import OfficialReBotRSIKAdapter
from rs_driver.constants import ARM_JOINT_NAMES, GRIPPER_NAME, JOINT_NAMES
from rs_driver.control.joint_command import (
    bound_position_command_to_feedback,
    shape_joint_position_command,
)
from rs_driver.control.mit import MITCommandDispatcher
from rs_driver.control.startup import StartupPoseMover
from rs_driver.hardware.rs import RSFollower, RSFollowerConfig
from safety_guard import (
    HardwareFault,
    JointProgressWindow,
    ReBotSafetyGuard,
    SafetyClampReport,
    TargetLimit,
)

logger = logging.getLogger(__name__)


@dataclass
class FeedbackSample:
    """Timestamped 7-axis feedback snapshot from the robot."""

    positions_deg: np.ndarray
    midpoint_ns: int
    span_ms: float
    t_mos_max_c: float | None = None
    fault_codes: dict[str, int] | None = None


class _RSFollowerAdapter:
    """Thin adapter giving `MITCommandDispatcher` the `get_observation()` method it expects."""

    def __init__(self, follower: RSFollower) -> None:
        self._follower = follower
        self.latest_observation: dict[str, float] = {}

    def __getattr__(self, name: str) -> Any:
        return getattr(self._follower, name)

    @property
    def config(self) -> RSFollowerConfig:
        return self._follower.config

    @property
    def motors(self) -> dict[str, Any]:
        return self._follower.motors

    @property
    def motor_names(self) -> list[str]:
        return self._follower.motor_names

    def set_observation_deg(self, q_deg: Sequence[float]) -> dict[str, float]:
        obs = {f"{name}.pos": float(val) for name, val in zip(JOINT_NAMES, q_deg)}
        self.latest_observation = obs
        return obs

    def get_observation(self) -> dict[str, float]:
        if not self.latest_observation:
            raise RuntimeError("No feedback observation populated yet.")
        return dict(self.latest_observation)


class BaseReBotRSInterface(ABC):
    """Common interface for real CAN/MIT ReBot B601 RS and dry-run mock robot."""

    def __init__(self, deploy_cfg: Mapping[str, Any], *, read_only: bool = False) -> None:
        self.deploy_cfg = deploy_cfg
        self.robot_cfg = dict(deploy_cfg.get("robot", {}))
        self.safety_cfg = dict(deploy_cfg.get("safety", {}))
        self.control_cfg = dict(deploy_cfg.get("control", {}))
        self.read_only = bool(read_only)

        self.safety_guard = ReBotSafetyGuard(self.safety_cfg, self.robot_cfg)
        self.use_official_ik = bool(deploy_cfg.get("use_official_ik", True))
        self.ik_adapter: OfficialReBotRSIKAdapter | None = None
        if self.use_official_ik:
            self.ik_adapter = OfficialReBotRSIKAdapter(
                ik_config=deploy_cfg.get("official_ik", {}),
                require_available=False,
            )

        self._connected = False
        self._motors_enabled = False
        self._estop_triggered = False
        self._mit_hold_active = False
        self._mit_hold_reason: str | None = None
        self._consecutive_feedback_faults = 0
        self._max_feedback_faults = int(
            self.safety_cfg.get("feedback_fault_max_consecutive", 5)
        )
        self._mos_temp_limit_c = float(self.safety_cfg.get("mos_temp_limit_c", 80.0))

        self._last_sent_target_deg: np.ndarray | None = None
        self._last_velocity_rad_s = np.zeros(7, dtype=np.float64)
        self._policy_anchor_deg: np.ndarray | None = None
        self._last_feedback_sample: FeedbackSample | None = None

        init_q_rad = np.asarray(
            self.robot_cfg.get("initial_q_rad", [0.0, 0.8, 0.8, 0.0, 0.0, 0.0]),
            dtype=np.float64,
        )
        gripper_open = float(self.safety_cfg.get("gripper_open_deg", 310.12))
        self.initial_pose_deg = np.concatenate(
            [np.rad2deg(init_q_rad[:6]), np.array([gripper_open], dtype=np.float64)]
        ).astype(np.float32)

    @property
    def is_connected(self) -> bool:
        return self._connected

    @property
    def estop_active(self) -> bool:
        return self._estop_triggered

    @property
    def mit_hold_active(self) -> bool:
        return self._mit_hold_active

    @property
    def mit_hold_reason(self) -> str | None:
        return self._mit_hold_reason

    @property
    def last_feedback_sample(self) -> FeedbackSample | None:
        return self._last_feedback_sample

    @property
    def policy_anchor_deg(self) -> np.ndarray | None:
        return None if self._policy_anchor_deg is None else self._policy_anchor_deg.copy()

    def set_policy_anchor_deg(self, anchor_deg: Sequence[float] | None) -> None:
        if anchor_deg is None:
            self._policy_anchor_deg = None
        else:
            self._policy_anchor_deg = np.asarray(anchor_deg, dtype=np.float32).reshape(7).copy()

    @abstractmethod
    def connect(self) -> None:
        """Open transport (and verify calibration in MIT mode)."""

    @abstractmethod
    def disconnect(self, *, return_to_zero: bool = True, should_stop: Callable[[], bool] | None = None) -> None:
        """Optionally return to zero, disable torque (if enabled), and close transport."""

    @abstractmethod
    def _read_feedback_sample(self) -> FeedbackSample:
        """Read timestamped 7D joint positions (degrees) and telemetry."""

    @abstractmethod
    def _write_mit_target_deg(
        self,
        safe_target_deg: np.ndarray,
        gripper_velocity_deg_s: float = 0.0,
    ) -> None:
        """Send an already-shaped 7D absolute joint position target (degrees)."""

    @abstractmethod
    def _send_mit_hold(self) -> None:
        """Repeat last valid bounded target at zero velocity."""

    @abstractmethod
    def disable_torque(self) -> None:
        """Immediately disable motor torque on all joints."""

    @abstractmethod
    def stage_for_policy(
        self,
        *,
        skip_move_to_initial: bool = False,
        should_stop: Callable[[], bool] | None = None,
    ) -> bool:
        """Run pre-enable checks, countdown, optional homing, initial pose, and settle."""

    @abstractmethod
    def return_to_zero(self, *, should_stop: Callable[[], bool] | None = None) -> bool:
        """Smoothly return J1-J6 to 0 rad keeping J7 opening, with ZeroPoseTrim."""

    def get_feedback_sample(self, *, preparing: bool = False, validate_limits: bool = True) -> FeedbackSample:
        """Read 7D feedback with fault, thermal, and measured-limit protection."""
        try:
            sample = self._read_feedback_sample()
            q_deg = np.asarray(sample.positions_deg, dtype=np.float64).reshape(7)
            if not np.all(np.isfinite(q_deg)):
                raise HardwareFault(f"Non-finite feedback received: {q_deg}")

            if sample.t_mos_max_c is not None and sample.t_mos_max_c >= self._mos_temp_limit_c:
                raise HardwareFault(
                    f"Motor MOS temperature {sample.t_mos_max_c:.1f} C >= limit {self._mos_temp_limit_c:.1f} C"
                )
            if sample.fault_codes:
                non_zero = {k: v for k, v in sample.fault_codes.items() if v}
                if non_zero:
                    raise HardwareFault(f"Motor fault codes reported: {non_zero}")

            if validate_limits and not self.read_only:
                try:
                    self.safety_guard.check_pose_deg(q_deg, preparing=preparing, measured=True)
                except ValueError as exc:
                    if not self._motors_enabled:
                        # Before motors are enabled, simply refuse to start.
                        raise
                    if not preparing:
                        # Motors are live: freeze in place (MIT HOLD) instead of dropping the arm!
                        self.enter_mit_hold(f"Measured pose out of safe range: {exc}")
                    else:
                        logger.warning("Measured pose near/outside preparing limit: %s", exc)

            self._consecutive_feedback_faults = 0
            self._last_feedback_sample = sample
            return sample
        except HardwareFault:
            self.emergency_stop(reason="Hardware fault detected in feedback telemetry")
            raise
        except Exception as exc:
            self._consecutive_feedback_faults += 1
            logger.error(
                "Robot feedback read failed (%d/%d): %s",
                self._consecutive_feedback_faults,
                self._max_feedback_faults,
                exc,
            )
            if self._consecutive_feedback_faults >= self._max_feedback_faults:
                self.emergency_stop(reason="Exceeded max consecutive feedback faults")
                raise HardwareFault(f"Exceeded max consecutive feedback faults: {exc}") from exc
            raise

    def get_joint_positions_deg(self, *, preparing: bool = False, validate_limits: bool = True) -> np.ndarray:
        return self.get_feedback_sample(
            preparing=preparing, validate_limits=validate_limits
        ).positions_deg.copy()

    def enter_mit_hold(self, reason: str) -> None:
        """Latch MIT HOLD (zero velocity at last valid target) without disabling torque."""
        if not self._mit_hold_active:
            logger.warning("ENTERING MIT HOLD (no auto-recovery; press Ctrl+C to return to zero): %s", reason)
        self._mit_hold_active = True
        self._mit_hold_reason = reason
        self._last_velocity_rad_s.fill(0.0)
        if self._connected and not self.read_only and not self._estop_triggered:
            self._send_mit_hold()

    def hold_current_pose(self) -> None:
        """Refresh zero-velocity MIT hold (during frame wait or latched MIT HOLD)."""
        if self.read_only or not self._connected or self._estop_triggered:
            return
        self._last_velocity_rad_s.fill(0.0)
        self._send_mit_hold()

    def send_policy_target_deg(
        self,
        target_deg: Sequence[float],
        current_state_deg: Sequence[float] | None = None,
        dt_s: float = 0.04,
    ) -> tuple[SafetyClampReport | None, str | None]:
        """Shape and send a 7D policy target.

        Returns:
            (report, block_reason). When `TargetLimit` triggers, latches `MIT HOLD` and
            returns `(None, reason)` instead of disabling motors.
        """
        if self._estop_triggered:
            raise HardwareFault("Emergency stop is active; refusing to send joint command.")
        if not self._connected:
            raise RuntimeError("Robot interface is not connected.")
        if self.read_only:
            raise RuntimeError("Robot interface is in read-only mode; refusing to send command.")

        if self._mit_hold_active:
            self._send_mit_hold()
            return None, self._mit_hold_reason or "MIT HOLD active"

        ref = (
            np.asarray(current_state_deg, dtype=np.float64).reshape(7)
            if current_state_deg is not None
            else self.get_joint_positions_deg()
        )
        try:
            report = self.safety_guard.shape_policy_target_deg(
                raw_target_deg=target_deg,
                current_state_deg=ref,
                previous_velocity_rad_s=self._last_velocity_rad_s,
                dt_s=dt_s,
                anchor_deg=self._policy_anchor_deg,
                last_command_deg=self._last_sent_target_deg,
            )
        except TargetLimit as exc:
            self.enter_mit_hold(str(exc))
            return None, str(exc)

        grip_vel_deg_s = float(np.rad2deg(report.velocity_rad_s[6]))
        self._write_mit_target_deg(report.clamped_target_deg, gripper_velocity_deg_s=grip_vel_deg_s)
        self._last_sent_target_deg = report.clamped_target_deg.copy()
        self._last_velocity_rad_s = report.velocity_rad_s.astype(np.float64).copy()
        return report, None

    def send_cartesian_target(
        self,
        target_position_m: Sequence[float],
        target_orientation: Sequence[float],
        gripper_deg: float | None = None,
    ) -> tuple[SafetyClampReport | None, str | None]:
        """Move end-effector via Official Seeed Studio / ReBot RS IK (never custom IK)."""
        if self.ik_adapter is None:
            raise RuntimeError(
                "Cartesian control requested but `use_official_ik` is disabled in config."
            )
        current_q_deg = self.get_joint_positions_deg()
        ik_solution = self.ik_adapter.solve_ik(
            target_position_m=target_position_m,
            target_orientation=target_orientation,
            current_joints_deg=current_q_deg,
        )
        target_gripper = float(current_q_deg[6]) if gripper_deg is None else float(gripper_deg)
        target_7d = np.concatenate(
            [np.asarray(ik_solution.joint_positions_deg[:6], dtype=np.float32), [target_gripper]]
        )
        return self.send_policy_target_deg(target_7d, current_state_deg=current_q_deg)

    def emergency_stop(self, reason: str = "User requested E-STOP") -> None:
        """Trigger software emergency stop and attempt immediate torque disable."""
        if not self._estop_triggered:
            logger.critical("EMERGENCY STOP TRIGGERED: %s", reason)
        self._estop_triggered = True
        self._mit_hold_active = False
        try:
            self.disable_torque()
        except Exception as exc:
            logger.error("Error while disabling torque during E-STOP: %s", exc)


class ReBotRSInterface(BaseReBotRSInterface):
    """Real hardware SocketCAN/MIT interface backed by embedded `rs_driver` + `motorbridge`."""

    def __init__(self, deploy_cfg: Mapping[str, Any], *, read_only: bool = False) -> None:
        super().__init__(deploy_cfg, read_only=read_only)
        self._follower: RSFollower | None = None
        self._adapter: _RSFollowerAdapter | None = None
        self._dispatcher: MITCommandDispatcher | None = None
        self._enabled_motor_names: list[str] = []

        self._per_motor_timeout_ms = int(self.safety_cfg.get("per_motor_timeout_ms", 25))
        self._sample_timeout_ms = float(self.safety_cfg.get("sample_timeout_ms", 50.0))

    def _build_follower_config(self) -> RSFollowerConfig:
        cal_dir = self.robot_cfg.get("calibration_dir")
        arm_track = float(self.safety_cfg.get("max_relative_target_deg", 3.0))
        wrist_track = float(self.safety_cfg.get("wrist_relative_target_deg", 3.0))
        grip_track = float(self.safety_cfg.get("gripper_relative_target_deg", 12.0))
        max_rel = {
            "shoulder_pan": arm_track,
            "shoulder_lift": arm_track,
            "elbow_flex": arm_track,
            "wrist_flex": wrist_track,
            "wrist_yaw": wrist_track,
            "wrist_roll": wrist_track,
            "gripper": grip_track,
        }
        joint_limits = {
            name: (
                float(self.safety_guard.hard_lower_deg[i]),
                float(self.safety_guard.hard_upper_deg[i]),
            )
            for i, name in enumerate(JOINT_NAMES)
        }
        return RSFollowerConfig(
            port=str(self.robot_cfg.get("robot_port", "can0")),
            id=str(self.robot_cfg.get("robot_id", "rebot_b601_rs_right")),
            calibration_dir=None if cal_dir is None else Path(cal_dir),
            zero_confirmed=False,
            disable_torque_on_disconnect=bool(
                self.robot_cfg.get("disable_torque_on_disconnect", True)
            ),
            gripper_control_mode=str(self.robot_cfg.get("gripper_control_mode", "mit")),
            gripper_mit_kp=float(self.robot_cfg.get("gripper_mit_kp", 5.0)),
            gripper_mit_kd=float(self.robot_cfg.get("gripper_mit_kd", 0.3)),
            max_relative_target=max_rel,
            joint_limits=joint_limits,
            feedback_timeout_ms=self._per_motor_timeout_ms,
            max_feedback_span_s=self._sample_timeout_ms / 1000.0,
        )

    def _verify_calibration_if_required(self) -> None:
        assert self._follower is not None
        cal = self._follower.calibration_store.load()
        cal_path = self._follower.calibration_store.path
        require_cal = bool(self.robot_cfg.get("require_calibration", True))
        if not cal:
            msg = (
                f"Valid RS calibration record not found at {cal_path}. "
                "Verify physical zeroing and calibration file for robot_id="
                f"'{self._follower.config.id}' (this script never writes zeros)."
            )
            if require_cal and not self.read_only:
                raise RuntimeError(msg)
            logger.warning("%s (continuing because read_only=%s / require_calibration=%s)", msg, self.read_only, require_cal)
            return

        cal_grip_open = cal.get("gripper_open_deg")
        if cal_grip_open is not None and float(cal_grip_open) < self.safety_guard.gripper_open_deg - 1e-3:
            raise RuntimeError(
                f"Calibrated gripper_open_deg ({cal_grip_open}) < configured upper limit "
                f"({self.safety_guard.gripper_open_deg}); refusing to enable."
            )
        logger.info("Verified RS calibration file: %s", cal_path)

    def connect(self) -> None:
        if self._connected:
            return
        cfg = self._build_follower_config()
        self._follower = RSFollower(cfg)
        self._verify_calibration_if_required()

        logger.info(
            "Opening ReBot B601 RS SocketCAN transport on %s (robot_id=%s, read_only=%s)",
            cfg.port,
            cfg.id,
            self.read_only,
        )
        self._follower.open()
        self._adapter = _RSFollowerAdapter(self._follower)

        if not self.read_only:
            arm_vel = float(self.safety_cfg.get("arm_velocity_limit_rad_s", 1.0))
            arm_acc = float(self.safety_cfg.get("arm_acceleration_limit_rad_s2", 2.0))
            grip_vel = float(self.safety_cfg.get("gripper_velocity_limit_deg_s", 300.0))
            self._dispatcher = MITCommandDispatcher(
                self._adapter,
                kp=np.asarray(self.robot_cfg.get("mit_kp", [50, 50, 50, 30, 50, 50]), dtype=np.float64),
                kd=np.asarray(self.robot_cfg.get("mit_kd", [3, 5, 5, 3, 4, 4]), dtype=np.float64),
                torque_limit_nm=np.asarray(
                    self.robot_cfg.get("mit_torque_limit_nm", [12, 12, 12, 3, 3, 3]), dtype=np.float64
                ),
                arm_velocity_limit_rad_s=np.full(6, arm_vel, dtype=np.float64),
                arm_acceleration_limit_rad_s2=np.full(6, arm_acc, dtype=np.float64),
                joint_limit_margin_rad=np.deg2rad(float(self.safety_cfg.get("joint_limit_margin_deg", 2.0))),
                gravity_scale=float(self.robot_cfg.get("mit_gravity_scale", 1.0)),
                gravity_ramp_s=float(self.robot_cfg.get("mit_gravity_ramp_s", 1.5)),
                robot_model="b601_rs",
                gripper_velocity_limit_deg_s=grip_vel,
            )

        self._connected = True
        self._estop_triggered = False
        self._mit_hold_active = False
        self._mit_hold_reason = None

    def _read_feedback_sample(self) -> FeedbackSample:
        if self._follower is None or self._adapter is None:
            raise RuntimeError("RS hardware transport is not open.")
        results = self._follower.read_positions(timeout_ms=self._per_motor_timeout_ms)

        positions_deg = np.zeros(7, dtype=np.float32)
        starts_ns: list[int] = []
        ends_ns: list[int] = []
        t_mos_vals: list[float] = []
        fault_codes: dict[str, int] = {}

        for i, name in enumerate(JOINT_NAMES):
            res = results.get(name)
            if isinstance(res, Exception) or res is None:
                raise RuntimeError(f"CAN feedback timeout/error on {name}: {res}")
            rad_val, start_ns, end_ns = res
            positions_deg[i] = float(math.degrees(rad_val))
            starts_ns.append(int(start_ns))
            ends_ns.append(int(end_ns))

            # Check cached motor telemetry (MOS temperature & verified fault report).
            # Note: RobStride feedback status_code=2 means normal RUN/ENABLED mode (not a fault).
            motor = self._follower.motors[name]
            state = motor.get_state()
            if state is not None:
                t_mos = getattr(state, "t_mos", None)
                if t_mos is not None and math.isfinite(float(t_mos)):
                    t_mos_vals.append(float(t_mos))
                sc = int(getattr(state, "status_code", 0) or 0)
                if sc not in (0, 2):
                    try:
                        fault_raw, _warn_raw = motor.robstride_get_fault_report()
                        if fault_raw:
                            fault_codes[name] = int(fault_raw)
                    except Exception:
                        fault_codes[name] = sc

        t_min = min(starts_ns)
        t_max = max(ends_ns)
        span_ms = (t_max - t_min) / 1e6
        if span_ms > self._sample_timeout_ms:
            raise RuntimeError(
                f"7-axis CAN sample span {span_ms:.1f} ms exceeded sample_timeout_ms={self._sample_timeout_ms:.1f} ms"
            )

        obs = self._adapter.set_observation_deg(positions_deg)
        if self._dispatcher is not None:
            self._dispatcher.set_observation(obs)

        return FeedbackSample(
            positions_deg=positions_deg,
            midpoint_ns=(t_min + t_max) // 2,
            span_ms=span_ms,
            t_mos_max_c=max(t_mos_vals) if t_mos_vals else None,
            fault_codes=fault_codes or None,
        )

    def _enable_all_motors_mit(self, current_q_deg: np.ndarray) -> None:
        if self._follower is None or self._dispatcher is None:
            raise RuntimeError("Cannot enable motors: transport/dispatcher not initialized.")
        import motorbridge

        logger.info("Verifying MIT mode and enabling 7 motors on %s...", self._follower.port)
        self._enabled_motor_names = []
        try:
            for name in JOINT_NAMES:
                motor = self._follower.motors[name]
                motor.ensure_mode(motorbridge.MODE_MIT, timeout_ms=1000)
                motor.enable()
                self._enabled_motor_names.append(name)
            self._motors_enabled = True

            # Send initial safe zero-velocity hold at current measured pose (clamp J2/J3 >= 0 deg)
            init_cmd_deg = current_q_deg.astype(np.float64).copy()
            init_cmd_deg[1:3] = np.maximum(init_cmd_deg[1:3], 0.0)
            init_cmd_deg = np.clip(
                init_cmd_deg,
                self.safety_guard.hard_lower_deg,
                self.safety_guard.hard_upper_deg,
            )
            self._write_mit_target_deg(init_cmd_deg.astype(np.float32), gripper_velocity_deg_s=0.0)
            self._last_sent_target_deg = init_cmd_deg.astype(np.float32)
        except Exception:
            self.disable_torque()
            raise

    def _write_mit_target_deg(
        self,
        safe_target_deg: np.ndarray,
        gripper_velocity_deg_s: float = 0.0,
    ) -> None:
        if self._dispatcher is None:
            raise RuntimeError("MITCommandDispatcher is not initialized.")
        action = {f"{name}.pos": float(val) for name, val in zip(JOINT_NAMES, safe_target_deg)}
        self._dispatcher.send_action(action, gripper_velocity_deg_s=float(gripper_velocity_deg_s))

    def _send_mit_hold(self) -> None:
        if self._dispatcher is None:
            return
        self._dispatcher.send_feedback_hold()

    def _run_trajectory(
        self,
        target_arm_rad: np.ndarray,
        *,
        gripper_goal_deg: float | None,
        max_speed_rad_s: float,
        max_accel_rad_s2: float,
        tolerance_deg: float,
        timeout_s: float,
        stall_timeout_s: float,
        stall_improvement_deg: float,
        zero_trim: bool,
        settle_time_s: float = 0.0,
        settle_speed_deg_s: float | None = None,
        should_stop: Callable[[], bool] | None = None,
        label: str = "move",
    ) -> bool:
        """Execute a 50Hz StartupPoseMover trajectory with stall and feedback checks."""
        assert self._dispatcher is not None
        sample = self.get_feedback_sample(preparing=True)
        start_deg = sample.positions_deg.astype(np.float64)
        start_rad = np.deg2rad(start_deg)
        raw_target_grip = float(start_deg[6]) if gripper_goal_deg is None else float(gripper_goal_deg)
        target_grip_deg = float(
            np.clip(
                raw_target_grip,
                self.safety_guard.gripper_closed_deg,
                self.safety_guard.gripper_open_deg,
            )
        )
        goal_rad = np.r_[target_arm_rad, np.deg2rad(target_grip_deg)]

        # 51-point straight path & gravity torque pre-check (command starts clamped inside preparing limits)
        # Compare gravity torque against actual RS motor effort limits (36/14 Nm), not the
        # lower feedforward clip (12/3 Nm), since MIT PD torque smoothly covers any small excess.
        from rs_driver.hardware.profiles import RS

        prep_lo = self.safety_guard.policy_lower_rad.copy()
        prep_lo[1:3] = self.safety_guard.hard_lower_rad[1:3]
        prep_hi = self.safety_guard.policy_upper_rad.copy()
        cmd_start_rad = np.clip(start_rad, prep_lo, prep_hi)
        self.safety_guard.check_straight_path_rad(
            cmd_start_rad,
            goal_rad,
            steps=51,
            preparing=True,
            gravity_fn=self._dispatcher.gravity.gravity_torque,
            torque_limit_nm=RS.effort_nm,
        )

        mover = StartupPoseMover(
            target_rad=target_arm_rad,
            lower_limit_rad=self.safety_guard.hard_lower_rad[:6],
            upper_limit_rad=self.safety_guard.hard_upper_rad[:6],
            max_speed_rad_s=max_speed_rad_s,
            max_acceleration_rad_s2=max_accel_rad_s2,
            tolerance_rad=np.deg2rad(tolerance_deg),
            max_command_feedback_error_rad=np.deg2rad(2.7),
            feedback_limit_tolerance_rad=self.safety_guard.zero_feedback_tol_rad,
            settle_samples=3,
            settle_time_s=settle_time_s,
            settle_speed_rad_s=None if settle_speed_deg_s is None else np.deg2rad(settle_speed_deg_s),
            brake_at_target=True,
        )
        if self._last_sent_target_deg is not None:
            prev_arm_rad = np.clip(
                np.deg2rad(self._last_sent_target_deg[:6].astype(np.float64)),
                self.safety_guard.hard_lower_rad[:6],
                self.safety_guard.hard_upper_rad[:6],
            )
            mover.start_from_hold(prev_arm_rad)

        progress = JointProgressWindow(
            tolerance_rad=np.deg2rad(tolerance_deg),
            window_s=stall_timeout_s,
            improvement_rad=np.deg2rad(stall_improvement_deg),
        )
        grip_cmd_deg = float(start_deg[6]) if self._last_sent_target_deg is None else float(self._last_sent_target_deg[6])
        grip_vel_deg_s = 0.0
        grip_settled = 0
        grip_max_speed = float(self.safety_cfg.get("gripper_velocity_limit_deg_s", 300.0))
        grip_max_accel = float(self.safety_cfg.get("gripper_acceleration_limit_deg_s2", 1200.0))

        self._dispatcher.set_zero_return(zero_trim)
        dt_target = 0.02  # 50 Hz staging/homing loop
        t_start = time.monotonic()
        t_prev = t_start
        last_diag_s = t_start
        deadline = t_start + timeout_s

        logger.info(
            "Starting %s -> arm_deg=%s, gripper_deg=%.1f (speed=%.2f rad/s, tol=%.1f deg)",
            label,
            np.round(np.rad2deg(target_arm_rad), 1).tolist(),
            target_grip_deg,
            max_speed_rad_s,
            tolerance_deg,
        )
        try:
            while time.monotonic() < deadline:
                if self._estop_triggered or (should_stop is not None and should_stop()):
                    logger.warning("%s interrupted by stop request.", label)
                    return False

                now = time.monotonic()
                dt = max(1e-3, min(now - t_prev, 0.05))
                t_prev = now

                sample = self.get_feedback_sample(preparing=True)
                actual_deg = sample.positions_deg.astype(np.float64)
                actual_rad = np.deg2rad(actual_deg)

                status = mover.update(actual_rad[:6], dt)
                errors_rad = np.abs(target_arm_rad - actual_rad[:6])
                stalled = progress.update(errors_rad, now)
                if stalled:
                    axes = ", ".join(f"J{i + 1}({np.rad2deg(errors_rad[i]):.1f}deg)" for i in stalled)
                    raise HardwareFault(f"{label} stalled for {stall_timeout_s:.1f}s on: {axes}")

                # Shape gripper smoothly (either hold current opening or open to 310.12 deg)
                grip_pos_arr, grip_vel_arr = shape_joint_position_command(
                    previous_position=np.array([grip_cmd_deg]),
                    previous_velocity=np.array([grip_vel_deg_s]),
                    target_position=np.array([target_grip_deg]),
                    dt_s=dt,
                    max_speed=np.array([grip_max_speed]),
                    max_acceleration=np.array([grip_max_accel]),
                    lower_limit=np.array([self.safety_guard.gripper_closed_deg]),
                    upper_limit=np.array([self.safety_guard.gripper_open_deg]),
                    brake_at_target=True,
                )
                grip_cmd_deg = float(
                    bound_position_command_to_feedback(
                        grip_pos_arr,
                        np.array([actual_deg[6]]),
                        np.array([10.8]),
                        lower_limit=np.array([self.safety_guard.gripper_closed_deg]),
                        upper_limit=np.array([self.safety_guard.gripper_open_deg]),
                    )[0]
                )
                grip_vel_deg_s = float(grip_vel_arr[0])

                cmd_deg = np.r_[np.rad2deg(status.command_rad), grip_cmd_deg].astype(np.float32)
                self._write_mit_target_deg(cmd_deg, gripper_velocity_deg_s=grip_vel_deg_s)
                self._last_sent_target_deg = cmd_deg.copy()

                if now - last_diag_s >= 1.0:
                    sc_list = [
                        getattr(self._follower.motors[n].get_state(), "status_code", None)
                        for n in JOINT_NAMES
                    ]
                    logger.info(
                        "[%s %.1fs] actual=%s | cmd=%s | status=%s",
                        label,
                        now - t_start,
                        np.round(actual_deg, 1).tolist(),
                        np.round(cmd_deg, 1).tolist(),
                        sc_list,
                    )
                    last_diag_s = now

                grip_ok = gripper_goal_deg is None or (
                    abs(actual_deg[6] - target_grip_deg) <= tolerance_deg
                    and abs(grip_cmd_deg - target_grip_deg) <= 0.2
                )
                grip_settled = grip_settled + 1 if grip_ok else 0

                if status.done and (gripper_goal_deg is None or grip_settled >= 3):
                    logger.info(
                        "%s completed in %.2fs (max_arm_err=%.2f deg, gripper=%.1f deg).",
                        label,
                        time.monotonic() - t_start,
                        math.degrees(status.max_actual_error_rad),
                        actual_deg[6],
                    )
                    return True

                sleep_s = dt_target - (time.monotonic() - now)
                if sleep_s > 0.0:
                    time.sleep(sleep_s)

            raise HardwareFault(f"{label} timed out after {timeout_s:.1f}s.")
        finally:
            self._dispatcher.set_zero_return(False)

    def stage_for_policy(
        self,
        *,
        skip_move_to_initial: bool = False,
        should_stop: Callable[[], bool] | None = None,
    ) -> bool:
        """Pre-flight checks -> 5s countdown -> enable -> home -> initial_q -> 2s settle."""
        if self.read_only:
            return True
        assert self._dispatcher is not None

        # 1. Two-sample stationary check + start corridor check before enabling
        s1 = self.get_feedback_sample(preparing=True)
        time.sleep(0.08)
        s2 = self.get_feedback_sample(preparing=True)
        self.safety_guard.check_stationary_rad(
            np.deg2rad(s1.positions_deg), np.deg2rad(s2.positions_deg), tolerance_deg=0.1
        )
        self.safety_guard.check_start_corridor_rad(np.deg2rad(s2.positions_deg))

        # 2. Countdown with continuous feedback check (Ctrl+C cancels before enabling)
        countdown_s = float(self.robot_cfg.get("auto_start_countdown_s", 5.0))
        if countdown_s > 0.0:
            logger.warning(
                "AUTO-START COUNTDOWN: %.1fs — keep clear and keep physical E-STOP ready (Ctrl+C to cancel)...",
                countdown_s,
            )
            end_t = time.monotonic() + countdown_s
            last_sec = -1
            while time.monotonic() < end_t:
                if should_stop is not None and should_stop():
                    logger.warning("Startup cancelled during countdown before enabling motors.")
                    return False
                s = self.get_feedback_sample(preparing=True)
                self.safety_guard.check_start_corridor_rad(np.deg2rad(s.positions_deg))
                rem = int(math.ceil(end_t - time.monotonic()))
                if rem != last_sec:
                    logger.info("Enabling MIT in %ds... (q_deg=%s)", rem, np.round(s.positions_deg, 1).tolist())
                    last_sec = rem
                time.sleep(0.1)

        # 3. Enable 7 motors in MIT mode
        curr = self.get_feedback_sample(preparing=True)
        self._enable_all_motors_mit(curr.positions_deg)

        if skip_move_to_initial:
            self.set_policy_anchor_deg(curr.positions_deg)
            return True

        # 4. Stage A: Home to 0 rad first (if configured) keeping current J7 opening
        if bool(self.robot_cfg.get("home_before_initial", True)):
            ok = self._run_trajectory(
                np.zeros(6, dtype=np.float64),
                gripper_goal_deg=None,
                max_speed_rad_s=float(self.robot_cfg.get("exit_zero_speed_rad_s", 0.5)),
                max_accel_rad_s2=float(self.robot_cfg.get("exit_zero_acceleration_rad_s2", 1.0)),
                tolerance_deg=float(self.robot_cfg.get("exit_zero_tolerance_deg", 3.0)),
                timeout_s=float(self.robot_cfg.get("initial_move_timeout", 30.0)),
                stall_timeout_s=float(self.robot_cfg.get("zero_stall_timeout_s", 10.0)),
                stall_improvement_deg=0.1,
                zero_trim=True,
                settle_time_s=0.5,
                settle_speed_deg_s=1.0,
                should_stop=should_stop,
                label="startup_zero",
            )
            if not ok:
                return False

        # 5. Stage B: Move smoothly to initial_q_rad & open gripper to 310.12 deg
        if bool(self.robot_cfg.get("move_to_initial", True)):
            init_arm_rad = np.asarray(
                self.robot_cfg.get("initial_q_rad", [0.0, 0.8, 0.8, 0.0, 0.0, 0.0]),
                dtype=np.float64,
            )[:6]
            open_grip = bool(self.robot_cfg.get("open_gripper_at_initial", True))
            ok = self._run_trajectory(
                init_arm_rad,
                gripper_goal_deg=self.safety_guard.gripper_open_deg if open_grip else None,
                max_speed_rad_s=float(self.safety_cfg.get("arm_velocity_limit_rad_s", 1.0)),
                max_accel_rad_s2=float(self.safety_cfg.get("arm_acceleration_limit_rad_s2", 2.0)),
                tolerance_deg=float(self.robot_cfg.get("initial_move_tolerance_deg", 3.0)),
                timeout_s=float(self.robot_cfg.get("initial_move_timeout", 30.0)),
                stall_timeout_s=float(self.robot_cfg.get("initial_stall_timeout_s", 5.0)),
                stall_improvement_deg=0.5,
                zero_trim=False,
                should_stop=should_stop,
                label="initial_pose",
            )
            if not ok:
                return False

            # 6. Post-initial closed-loop settle wait (2.0s)
            wait_s = float(self.robot_cfg.get("post_initial_wait_s", 2.0))
            tol_deg = float(self.robot_cfg.get("initial_move_tolerance_deg", 3.0))
            if wait_s > 0.0:
                logger.info("Settling at initial pose for %.1fs...", wait_s)
                end_wait = time.monotonic() + wait_s
                while time.monotonic() < end_wait:
                    if should_stop is not None and should_stop():
                        return False
                    s = self.get_feedback_sample(preparing=False)
                    arm_err = np.max(np.abs(s.positions_deg[:6] - np.rad2deg(init_arm_rad)))
                    if arm_err > tol_deg + 1.0:
                        raise HardwareFault(
                            f"Drifted outside initial pose during settle wait (err={arm_err:.2f} deg)"
                        )
                    self._send_mit_hold()
                    time.sleep(0.02)

        # Anchor trial excursion limits to actual post-settle pose
        settled = self.get_feedback_sample(preparing=False)
        self.set_policy_anchor_deg(settled.positions_deg)
        logger.info("Staging complete; policy anchor (deg): %s", np.round(settled.positions_deg, 2).tolist())
        return True

    def return_to_zero(self, *, should_stop: Callable[[], bool] | None = None) -> bool:
        """Smoothly return J1-J6 to 0 rad keeping J7 opening, with ZeroPoseTrim."""
        if self.read_only or not self._motors_enabled or self._estop_triggered:
            return False
        if not bool(self.robot_cfg.get("return_to_zero_on_exit", True)):
            return True
        try:
            return self._run_trajectory(
                np.zeros(6, dtype=np.float64),
                gripper_goal_deg=None,
                max_speed_rad_s=float(self.robot_cfg.get("exit_zero_speed_rad_s", 0.5)),
                max_accel_rad_s2=float(self.robot_cfg.get("exit_zero_acceleration_rad_s2", 1.0)),
                tolerance_deg=float(self.robot_cfg.get("exit_zero_tolerance_deg", 3.0)),
                timeout_s=float(self.robot_cfg.get("initial_move_timeout", 30.0)),
                stall_timeout_s=float(self.robot_cfg.get("zero_stall_timeout_s", 10.0)),
                stall_improvement_deg=0.1,
                zero_trim=True,
                settle_time_s=0.5,
                settle_speed_deg_s=1.0,
                should_stop=should_stop,
                label="exit_zero",
            )
        except Exception as exc:
            logger.error("Return-to-zero aborted: %s", exc)
            return False

    def disable_torque(self) -> None:
        if self._follower is None or self.read_only:
            return
        names = list(self._enabled_motor_names) or list(JOINT_NAMES)
        for name in names:
            motor = self._follower.motors.get(name)
            if motor is not None:
                try:
                    motor.disable()
                except Exception as exc:
                    logger.error("Failed to disable %s: %s", name, exc)
        if self._follower.bus is not None:
            try:
                self._follower.bus.disable_all()
            except Exception as exc:
                logger.error("bus.disable_all() failed: %s", exc)
        self._motors_enabled = False
        self._enabled_motor_names = []
        logger.warning("Requested torque DISABLE on all 7 motors (arm may drop without support).")

    def disconnect(
        self,
        *,
        return_to_zero: bool = True,
        should_stop: Callable[[], bool] | None = None,
    ) -> None:
        if not self._connected:
            return
        try:
            if (
                not self.read_only
                and self._motors_enabled
                and not self._estop_triggered
                and return_to_zero
                and bool(self.robot_cfg.get("return_to_zero_on_exit", True))
            ):
                self.return_to_zero(should_stop=should_stop)
        finally:
            if not self.read_only and self._motors_enabled and bool(
                self.robot_cfg.get("disable_torque_on_disconnect", True)
            ):
                self.disable_torque()
            if self._follower is not None:
                try:
                    self._follower.close()
                except Exception as exc:
                    logger.error("Error closing RS transport: %s", exc)
            self._connected = False
            logger.info("Disconnected from ReBot B601 RS.")


class MockReBotRSInterface(BaseReBotRSInterface):
    """Offline / --dry_run / selftest mock robot enforcing the exact same ReBotSafetyGuard."""

    def __init__(self, deploy_cfg: Mapping[str, Any], *, read_only: bool = False) -> None:
        super().__init__(deploy_cfg, read_only=read_only)
        self._state_deg = self.initial_pose_deg.copy()
        self.command_history: list[np.ndarray] = []

    def connect(self) -> None:
        self._connected = True
        self._estop_triggered = False
        self._mit_hold_active = False
        self._mit_hold_reason = None
        self._state_deg = self.initial_pose_deg.copy()
        self._last_sent_target_deg = self._state_deg.copy()
        logger.info(
            "[DRY-RUN] Connected to MockReBotRSInterface (robot_id=%s, init_deg=%s)",
            self.robot_cfg.get("robot_id", "rebot_b601_rs_right"),
            np.round(self._state_deg, 2).tolist(),
        )

    def set_simulated_state_deg(self, state_deg: Sequence[float]) -> None:
        self._state_deg = np.asarray(state_deg, dtype=np.float32).reshape(7).copy()

    def _read_feedback_sample(self) -> FeedbackSample:
        now_ns = time.monotonic_ns()
        return FeedbackSample(
            positions_deg=self._state_deg.copy(),
            midpoint_ns=now_ns,
            span_ms=0.5,
            t_mos_max_c=32.0,
            fault_codes=None,
        )

    def _write_mit_target_deg(
        self,
        safe_target_deg: np.ndarray,
        gripper_velocity_deg_s: float = 0.0,
    ) -> None:
        self._state_deg = safe_target_deg.copy()
        self.command_history.append(safe_target_deg.copy())

    def _send_mit_hold(self) -> None:
        if self._last_sent_target_deg is not None:
            self.command_history.append(self._last_sent_target_deg.copy())

    def stage_for_policy(
        self,
        *,
        skip_move_to_initial: bool = False,
        should_stop: Callable[[], bool] | None = None,
    ) -> bool:
        self.set_policy_anchor_deg(self._state_deg)
        return True

    def return_to_zero(self, *, should_stop: Callable[[], bool] | None = None) -> bool:
        return True

    def disable_torque(self) -> None:
        logger.info("[DRY-RUN] Torque disabled (mock).")

    def disconnect(
        self,
        *,
        return_to_zero: bool = True,
        should_stop: Callable[[], bool] | None = None,
    ) -> None:
        if self._connected:
            self._connected = False
            logger.info(
                "[DRY-RUN] Disconnected from MockReBotRSInterface (total commands=%d).",
                len(self.command_history),
            )


def create_robot_interface(
    deploy_cfg: Mapping[str, Any],
    *,
    dry_run: bool = False,
    read_only: bool = False,
) -> BaseReBotRSInterface:
    """Factory creating MockReBotRSInterface (--dry_run) or real ReBotRSInterface."""
    if dry_run:
        return MockReBotRSInterface(deploy_cfg, read_only=read_only)
    return ReBotRSInterface(deploy_cfg, read_only=read_only)
