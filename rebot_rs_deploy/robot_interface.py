"""Hardware & Mock Robot Interface for Seeed Studio ReBot B601 RS (CAN / MIT mode).

Safety & Architecture Notes:
- Primary Roll-JEPA control operates directly in 7D absolute joint space (degrees):
    [shoulder_pan, shoulder_lift, elbow_flex, wrist_flex, wrist_yaw, wrist_roll, gripper]
- Gripper is continuous in [0.0, 310.12] degrees and is NEVER binarized.
- Per-step delta clamping (3.0 deg for arm & wrist joints, 12.0 deg for gripper) and
  software joint limits are enforced on every command in BOTH real and mock modes.
- Any Cartesian / end-effector pose command delegates strictly to `OfficialReBotRSIKAdapter`.
"""

from __future__ import annotations

import importlib
import logging
import os
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np

from official_ik import OfficialReBotRSIKAdapter

logger = logging.getLogger(__name__)

JOINT_NAMES: tuple[str, ...] = (
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_yaw",
    "wrist_roll",
    "gripper",
)

OFFICIAL_ROBOT_CANDIDATE_MODULES: tuple[str, ...] = (
    "lerobot_robot_rebot_rs",
    "lerobot_robot_rebot",
    "lerobot.robots.rebot_b601_rs",
    "lerobot.robots.rebot_rs",
    "rebot_rs_sdk.robot",
    "rebot_sdk.robot",
)


@dataclass
class SafetyClampReport:
    """Diagnostics produced by JointSafetyGuard for each control tick."""

    raw_target_deg: np.ndarray
    clamped_target_deg: np.ndarray
    delta_clamped_mask: np.ndarray
    limit_clamped_mask: np.ndarray


class JointSafetyGuard:
    """Enforces NaN checks, per-step delta limits, and software joint limits (in degrees)."""

    def __init__(self, safety_cfg: Mapping[str, Any]) -> None:
        arm_step = float(safety_cfg.get("max_relative_target_deg", 3.0))
        wrist_step = float(safety_cfg.get("wrist_relative_target_deg", 3.0))
        gripper_step = float(safety_cfg.get("gripper_relative_target_deg", 12.0))

        self.max_step_deg = np.array(
            [arm_step, arm_step, arm_step, wrist_step, wrist_step, wrist_step, gripper_step],
            dtype=np.float32,
        )

        margin = float(safety_cfg.get("joint_limit_margin_deg", 2.0))
        gripper_closed = float(safety_cfg.get("gripper_closed_deg", 0.0))
        gripper_open = float(safety_cfg.get("gripper_open_deg", 310.12))

        limits_cfg = safety_cfg.get("joint_limits_deg", {})
        lows: list[float] = []
        highs: list[float] = []
        for idx, name in enumerate(JOINT_NAMES):
            if name == "gripper":
                lo, hi = limits_cfg.get(name, [gripper_closed, gripper_open])
                lows.append(max(float(lo), gripper_closed))
                highs.append(min(float(hi), gripper_open))
            else:
                lo, hi = limits_cfg.get(name, [-180.0, 180.0])
                lo_f = float(lo) + margin
                hi_f = float(hi) - margin
                if lo_f >= hi_f:
                    raise ValueError(
                        f"Invalid software limits for {name}: [{lo}, {hi}] with margin {margin}"
                    )
                lows.append(lo_f)
                highs.append(hi_f)

        self.lower_limits_deg = np.array(lows, dtype=np.float32)
        self.upper_limits_deg = np.array(highs, dtype=np.float32)

    def sanitize_target(
        self,
        raw_target_deg: Sequence[float],
        reference_deg: Sequence[float],
    ) -> SafetyClampReport:
        """Apply finite check, per-step relative clamp, and software joint limits."""
        raw = np.asarray(raw_target_deg, dtype=np.float32).reshape(-1)
        ref = np.asarray(reference_deg, dtype=np.float32).reshape(-1)
        if raw.shape != (7,) or ref.shape != (7,):
            raise ValueError(f"Expected 7D joint vectors, got target={raw.shape}, ref={ref.shape}")
        if not np.all(np.isfinite(raw)):
            raise ValueError(f"Non-finite joint target detected: {raw}")
        if not np.all(np.isfinite(ref)):
            raise ValueError(f"Non-finite reference joint state detected: {ref}")

        delta = raw - ref
        clamped_delta = np.clip(delta, -self.max_step_deg, self.max_step_deg)
        delta_clamped_mask = np.abs(delta - clamped_delta) > 1e-6

        step_limited = ref + clamped_delta
        final_target = np.clip(step_limited, self.lower_limits_deg, self.upper_limits_deg)
        limit_clamped_mask = np.abs(step_limited - final_target) > 1e-6

        return SafetyClampReport(
            raw_target_deg=raw,
            clamped_target_deg=final_target.astype(np.float32),
            delta_clamped_mask=delta_clamped_mask,
            limit_clamped_mask=limit_clamped_mask,
        )


class BaseReBotRSInterface(ABC):
    """Common interface for both real CAN/MIT ReBot B601 RS and dry-run mock robot."""

    def __init__(self, deploy_cfg: Mapping[str, Any]) -> None:
        self.deploy_cfg = deploy_cfg
        self.robot_cfg = dict(deploy_cfg.get("robot", {}))
        self.safety_cfg = dict(deploy_cfg.get("safety", {}))
        self.control_cfg = dict(deploy_cfg.get("control", {}))

        self.safety_guard = JointSafetyGuard(self.safety_cfg)
        self.use_official_ik = bool(deploy_cfg.get("use_official_ik", True))
        self.ik_adapter: OfficialReBotRSIKAdapter | None = None
        if self.use_official_ik:
            self.ik_adapter = OfficialReBotRSIKAdapter(
                ik_config=deploy_cfg.get("official_ik", {}),
                require_available=False,
            )

        self._connected = False
        self._estop_triggered = False
        self._consecutive_feedback_faults = 0
        self._max_feedback_faults = int(
            self.safety_cfg.get("feedback_fault_max_consecutive", 5)
        )
        self._last_sent_target_deg: np.ndarray | None = None

        init_q_rad = np.asarray(
            self.robot_cfg.get("initial_q_rad", [0.0, 0.8, 0.8, 0.0, 0.0, 0.0]),
            dtype=np.float32,
        )
        gripper_open = float(self.safety_cfg.get("gripper_open_deg", 310.12))
        self.initial_pose_deg = np.concatenate(
            [np.rad2deg(init_q_rad[:6]), np.array([gripper_open], dtype=np.float32)]
        ).astype(np.float32)

    @property
    def is_connected(self) -> bool:
        return self._connected

    @property
    def estop_active(self) -> bool:
        return self._estop_triggered

    @abstractmethod
    def connect(self) -> None:
        """Establish robot communication and enable MIT control."""

    @abstractmethod
    def disconnect(self) -> None:
        """Safely disable torque (if configured) and close robot connection."""

    @abstractmethod
    def _read_raw_joint_positions_deg(self) -> np.ndarray:
        """Read raw 7D joint positions (degrees) from hardware or simulator."""

    @abstractmethod
    def _write_safe_joint_target_deg(self, safe_target_deg: np.ndarray) -> None:
        """Send already-clamped 7D absolute joint position target (degrees)."""

    @abstractmethod
    def disable_torque(self) -> None:
        """Immediately disable motor torque on all joints."""

    def get_joint_positions_deg(self) -> np.ndarray:
        """Read 7D joint state (degrees) with consecutive feedback fault protection."""
        try:
            q_deg = np.asarray(self._read_raw_joint_positions_deg(), dtype=np.float32).reshape(7)
            if not np.all(np.isfinite(q_deg)):
                raise ValueError(f"Non-finite feedback received: {q_deg}")
            self._consecutive_feedback_faults = 0
            return q_deg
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
            raise

    def send_joint_target_deg(
        self,
        target_deg: Sequence[float],
        current_state_deg: Sequence[float] | None = None,
    ) -> SafetyClampReport:
        """Clamp target against per-step delta & software joint limits, then command robot."""
        if self._estop_triggered:
            raise RuntimeError("Emergency stop is active; refusing to send joint command.")
        if not self._connected:
            raise RuntimeError("Robot interface is not connected.")

        ref = (
            np.asarray(current_state_deg, dtype=np.float32).reshape(7)
            if current_state_deg is not None
            else self.get_joint_positions_deg()
        )
        report = self.safety_guard.sanitize_target(target_deg, ref)
        self._write_safe_joint_target_deg(report.clamped_target_deg)
        self._last_sent_target_deg = report.clamped_target_deg.copy()
        return report

    def send_cartesian_target(
        self,
        target_position_m: Sequence[float],
        target_orientation: Sequence[float],
        gripper_deg: float | None = None,
    ) -> SafetyClampReport:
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
        return self.send_joint_target_deg(target_7d, current_state_deg=current_q_deg)

    def move_to_pose_smoothly(
        self,
        goal_deg: Sequence[float],
        tolerance_deg: float = 3.0,
        timeout_s: float = 30.0,
        control_hz: float = 25.0,
    ) -> bool:
        """Interpolate safely toward a 7D goal pose respecting per-step delta clamps."""
        goal = np.asarray(goal_deg, dtype=np.float32).reshape(7)
        dt = 1.0 / max(control_hz, 1.0)
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            if self._estop_triggered:
                return False
            curr = self.get_joint_positions_deg()
            err = np.max(np.abs(goal[:6] - curr[:6]))
            if err <= tolerance_deg:
                return True
            self.send_joint_target_deg(goal, current_state_deg=curr)
            time.sleep(dt)
        logger.warning("Timed out moving smoothly to target pose (tol=%.2f deg).", tolerance_deg)
        return False

    def move_to_initial_pose(self) -> bool:
        """Move arm safely to the configured initial_q_rad pose."""
        if not self.robot_cfg.get("move_to_initial", True):
            return True
        logger.info("Moving ReBot B601 RS to initial pose (deg): %s", np.round(self.initial_pose_deg, 2))
        return self.move_to_pose_smoothly(
            goal_deg=self.initial_pose_deg,
            tolerance_deg=float(self.robot_cfg.get("initial_move_tolerance_deg", 3.0)),
            timeout_s=float(self.robot_cfg.get("initial_move_timeout", 30.0)),
            control_hz=float(self.control_cfg.get("fps", 25.0)),
        )

    def return_to_zero(self) -> bool:
        """Safely return arm joints to zero pose on exit."""
        if not self.robot_cfg.get("return_to_zero_on_exit", True):
            return True
        if self._estop_triggered or not self._connected:
            return False
        curr = self.get_joint_positions_deg()
        zero_pose = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, float(curr[6])], dtype=np.float32)
        logger.info("Returning ReBot B601 RS to zero pose...")
        return self.move_to_pose_smoothly(
            goal_deg=zero_pose,
            tolerance_deg=float(self.robot_cfg.get("exit_zero_tolerance_deg", 2.0)),
            timeout_s=float(self.robot_cfg.get("initial_move_timeout", 30.0)),
            control_hz=float(self.control_cfg.get("fps", 25.0)),
        )

    def emergency_stop(self, reason: str = "User requested E-STOP") -> None:
        """Trigger software emergency stop and attempt immediate torque disable."""
        if not self._estop_triggered:
            logger.critical("EMERGENCY STOP TRIGGERED: %s", reason)
        self._estop_triggered = True
        try:
            self.disable_torque()
        except Exception as exc:
            logger.error("Error while disabling torque during E-STOP: %s", exc)


class ReBotRSInterface(BaseReBotRSInterface):
    """Real hardware CAN/MIT interface bridging to official Seeed Studio ReBot B601 RS driver."""

    def __init__(self, deploy_cfg: Mapping[str, Any]) -> None:
        super().__init__(deploy_cfg)
        self._driver: Any = None
        self._driver_module_name: str | None = None

    def _load_official_driver(self) -> Any:
        explicit = os.environ.get("REBOT_OFFICIAL_ROBOT_MODULE")
        candidates = ([explicit] if explicit else []) + list(OFFICIAL_ROBOT_CANDIDATE_MODULES)
        errors: dict[str, str] = {}

        for mod_name in candidates:
            try:
                module = importlib.import_module(mod_name)
            except Exception as exc:
                errors[mod_name] = f"{type(exc).__name__}: {exc}"
                continue

            for cls_name in ("ReBotB601RS", "ReBotRS", "ReBotRSRobot", "B601RS"):
                cls = getattr(module, cls_name, None)
                if cls is not None:
                    self._driver_module_name = f"{mod_name}.{cls_name}"
                    return cls

        detail = "\n".join(f"  - {m}: {e}" for m, e in errors.items())
        raise ImportError(
            "Official Seeed Studio ReBot B601 RS hardware driver package was not found.\n"
            "To run on real CAN (`can0`) hardware:\n"
            "  1. Install the official ReBot RS LeRobot / SDK driver package.\n"
            "  2. Optionally set `REBOT_OFFICIAL_ROBOT_MODULE` to the driver module path.\n"
            "  3. Ensure SocketCAN is up: `sudo ip link set can0 up type can bitrate 1000000`.\n"
            "For offline / no-hardware testing, pass `--dry_run` to `infer_rebot_rs.py`.\n"
            f"Probed modules:\n{detail}"
        )

    def connect(self) -> None:
        driver_cls = self._load_official_driver()
        logger.info(
            "Connecting to ReBot B601 RS (%s on %s via %s, mode=%s) using %s",
            self.robot_cfg.get("robot_id", "rebot_b601_rs_right"),
            self.robot_cfg.get("robot_port", "can0"),
            self.robot_cfg.get("can_adapter", "socketcan"),
            self.robot_cfg.get("motor_control_mode", "mit"),
            self._driver_module_name,
        )
        # Pass official configuration fields expected by Seeed ReBot RS driver
        driver_kwargs = {
            "id": self.robot_cfg.get("robot_id", "rebot_b601_rs_right"),
            "port": self.robot_cfg.get("robot_port", "can0"),
            "can_adapter": self.robot_cfg.get("can_adapter", "socketcan"),
            "motor_control_mode": self.robot_cfg.get("motor_control_mode", "mit"),
            "gripper_enabled": self.robot_cfg.get("gripper_enabled", True),
            "gripper_control_mode": self.robot_cfg.get("gripper_control_mode", "mit"),
            "mit_kp": self.robot_cfg.get("mit_kp"),
            "mit_kd": self.robot_cfg.get("mit_kd"),
            "mit_torque_limit_nm": self.robot_cfg.get("mit_torque_limit_nm"),
            "gripper_torque_ratio": self.robot_cfg.get("gripper_torque_ratio", 0.2),
            "gripper_mit_kp": self.robot_cfg.get("gripper_mit_kp", 5.0),
            "gripper_mit_kd": self.robot_cfg.get("gripper_mit_kd", 0.3),
        }
        try:
            self._driver = driver_cls(**driver_kwargs)
        except TypeError:
            # Some LeRobot robot drivers take a single config object or minimal args
            self._driver = driver_cls(self.robot_cfg)

        if hasattr(self._driver, "connect"):
            self._driver.connect()
        self._connected = True
        self._estop_triggered = False

    def _read_raw_joint_positions_deg(self) -> np.ndarray:
        if self._driver is None:
            raise RuntimeError("Hardware driver not initialized.")
        if hasattr(self._driver, "get_observation"):
            obs = self._driver.get_observation()
            if isinstance(obs, Mapping):
                if "observation.state" in obs:
                    return np.asarray(obs["observation.state"], dtype=np.float32).reshape(7)
                return np.array(
                    [float(obs[f"{name}.pos"]) if f"{name}.pos" in obs else float(obs[name]) for name in JOINT_NAMES],
                    dtype=np.float32,
                )
        if hasattr(self._driver, "get_joint_positions_deg"):
            return np.asarray(self._driver.get_joint_positions_deg(), dtype=np.float32).reshape(7)
        raise AttributeError(
            f"Driver `{self._driver_module_name}` lacks `get_observation` / `get_joint_positions_deg`."
        )

    def _write_safe_joint_target_deg(self, safe_target_deg: np.ndarray) -> None:
        if self._driver is None:
            raise RuntimeError("Hardware driver not initialized.")
        if hasattr(self._driver, "send_action"):
            action_dict = {f"{name}.pos": float(val) for name, val in zip(JOINT_NAMES, safe_target_deg)}
            self._driver.send_action(action_dict)
            return
        if hasattr(self._driver, "send_joint_positions_deg"):
            self._driver.send_joint_positions_deg(safe_target_deg.tolist())
            return
        raise AttributeError(
            f"Driver `{self._driver_module_name}` lacks `send_action` / `send_joint_positions_deg`."
        )

    def disable_torque(self) -> None:
        if self._driver is None:
            return
        for method_name in ("disable_torque", "stop", "disable"):
            fn = getattr(self._driver, method_name, None)
            if callable(fn):
                fn()
                return

    def disconnect(self) -> None:
        if not self._connected:
            return
        try:
            if not self._estop_triggered and self.robot_cfg.get("return_to_zero_on_exit", True):
                self.return_to_zero()
        finally:
            if self.robot_cfg.get("disable_torque_on_disconnect", True):
                self.disable_torque()
            if self._driver is not None and hasattr(self._driver, "disconnect"):
                self._driver.disconnect()
            self._connected = False
            logger.info("Disconnected from ReBot B601 RS.")


class MockReBotRSInterface(BaseReBotRSInterface):
    """Offline / --dry_run mock robot enforcing the exact same 7D safety guards."""

    def __init__(self, deploy_cfg: Mapping[str, Any]) -> None:
        super().__init__(deploy_cfg)
        self._state_deg = self.initial_pose_deg.copy()
        self.command_history: list[np.ndarray] = []

    def connect(self) -> None:
        self._connected = True
        self._estop_triggered = False
        self._state_deg = self.initial_pose_deg.copy()
        logger.info(
            "[DRY-RUN] Connected to MockReBotRSInterface (robot_id=%s, init_deg=%s)",
            self.robot_cfg.get("robot_id", "rebot_b601_rs_right"),
            np.round(self._state_deg, 2),
        )

    def set_simulated_state_deg(self, state_deg: Sequence[float]) -> None:
        """Inject external joint state (e.g., from HDF5 replay) during dry-run validation."""
        self._state_deg = np.asarray(state_deg, dtype=np.float32).reshape(7).copy()

    def _read_raw_joint_positions_deg(self) -> np.ndarray:
        return self._state_deg.copy()

    def _write_safe_joint_target_deg(self, safe_target_deg: np.ndarray) -> None:
        self._state_deg = safe_target_deg.copy()
        self.command_history.append(safe_target_deg.copy())

    def disable_torque(self) -> None:
        logger.info("[DRY-RUN] Torque disabled (mock).")

    def disconnect(self) -> None:
        if self._connected:
            self._connected = False
            logger.info(
                "[DRY-RUN] Disconnected from MockReBotRSInterface (total commands=%d).",
                len(self.command_history),
            )


def create_robot_interface(
    deploy_cfg: Mapping[str, Any],
    dry_run: bool = False,
) -> BaseReBotRSInterface:
    """Factory creating either MockReBotRSInterface (--dry_run) or real ReBotRSInterface."""
    if dry_run:
        return MockReBotRSInterface(deploy_cfg)
    return ReBotRSInterface(deploy_cfg)
