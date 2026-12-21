"""Official Seeed Studio / ReBot B601 RS Inverse Kinematics (IK) Adapter.

Policy Design Principle:
- Roll-JEPA's primary control path directly predicts 7D absolute joint angle targets (degrees)
  for ReBot B601 RS and DOES NOT require IK during normal policy rollout.
- Any auxiliary Cartesian / end-effector operation (Cartesian reset, EEF micro-adjustment,
  workspace / singularity check) MUST delegate strictly to the official Seeed Studio / ReBot RS
  IK implementation (e.g. `lerobot-teleoperator-rebot-vr` or official ReBot RS SDK).
- Custom / hand-written IK mathematical solvers are strictly prohibited in this module.
"""

from __future__ import annotations

import importlib
import inspect
import logging
import os
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np

logger = logging.getLogger(__name__)

# Candidate official module paths probed in order when REBOT_OFFICIAL_IK_MODULE is not set.
OFFICIAL_IK_CANDIDATE_MODULES: tuple[str, ...] = (
    "lerobot_teleoperator_rebot_vr.ik",
    "lerobot_teleoperator_rebot_vr.kinematics",
    "lerobot_teleoperator_rebot_vr.qp_ik",
    "lerobot_teleoperator_rebot_vr.rebot_vr_teleop",
    "lerobot_teleoperator_rebot_vr",
    "lerobot.teleoperators.rebot_vr.ik",
    "rebot_rs_sdk.ik",
    "rebot_sdk.ik",
)

OFFICIAL_IK_INSTALL_GUIDE = (
    "Official Seeed Studio / ReBot RS IK package was not found.\n"
    "Custom IK solvers are prohibited in rebot_rs_deploy.\n"
    "Please install the official package and retry:\n"
    "  1. Install `lerobot-teleoperator-rebot-vr` (Seeed Studio ReBot RS official VR/IK package)\n"
    "     or the official ReBot RS SDK in the active Python environment.\n"
    "  2. Optionally set environment variable `REBOT_OFFICIAL_IK_MODULE` (e.g.\n"
    "     `export REBOT_OFFICIAL_IK_MODULE=lerobot_teleoperator_rebot_vr.ik`) or configure\n"
    "     `official_ik.module_path` in `rebot_rs_deploy/config_rebot_rs.yaml`.\n"
    "Note: Normal Roll-JEPA 7D joint-space inference does NOT require IK and can run without it."
)


class OfficialIKNotInstalledError(ImportError):
    """Raised when official ReBot RS IK is requested but the official package is not installed."""


@dataclass
class OfficialIKSolution:
    """Standardized return structure wrapping the official IK solver output."""

    joint_positions_deg: np.ndarray
    success: bool
    raw_result: Any = None
    backend_module: str = ""


class OfficialReBotRSIKAdapter:
    """Thin adapter delegating all IK/FK queries strictly to official ReBot RS IK packages.

    No custom Jacobian, damped least-squares, or QP optimization math is implemented here.
    """

    def __init__(
        self,
        ik_config: Mapping[str, Any] | None = None,
        module_path: str | None = None,
        require_available: bool = False,
    ) -> None:
        self.ik_config: dict[str, Any] = dict(ik_config or {})
        self.requested_module: str | None = (
            os.environ.get("REBOT_OFFICIAL_IK_MODULE")
            or module_path
            or self.ik_config.get("module_path")
        )
        self._module: Any = None
        self._module_name: str | None = None
        self._solver: Any = None
        self._import_errors: dict[str, str] = {}

        self._load_official_backend()
        if require_available and not self.is_available:
            raise OfficialIKNotInstalledError(self.availability_report())

    @property
    def is_available(self) -> bool:
        return self._module is not None

    @property
    def backend_module_name(self) -> str | None:
        return self._module_name

    def _candidate_modules(self) -> list[str]:
        candidates: list[str] = []
        if self.requested_module:
            candidates.append(str(self.requested_module).strip())
        for mod in OFFICIAL_IK_CANDIDATE_MODULES:
            if mod not in candidates:
                candidates.append(mod)
        return candidates

    def _load_official_backend(self) -> None:
        for mod_name in self._candidate_modules():
            try:
                module = importlib.import_module(mod_name)
            except Exception as exc:
                self._import_errors[mod_name] = f"{type(exc).__name__}: {exc}"
                continue

            self._module = module
            self._module_name = mod_name
            self._solver = self._instantiate_official_solver(module)
            logger.info("Loaded official ReBot RS IK module: %s", mod_name)
            return

        logger.warning(
            "Official ReBot RS IK package not detected. "
            "7D joint-space Roll-JEPA inference remains fully functional, "
            "but Cartesian/IK helper calls will raise OfficialIKNotInstalledError."
        )

    def _instantiate_official_solver(self, module: Any) -> Any:
        """Instantiate an official IK solver class from the loaded official module if present."""
        candidate_class_names = (
            "ReBotRSIKSolver",
            "ReBotIKSolver",
            "B601RSIKSolver",
            "QPIKSolver",
            "IKSolver",
        )
        for cls_name in candidate_class_names:
            cls = getattr(module, cls_name, None)
            if cls is None or not inspect.isclass(cls):
                continue
            try:
                sig = inspect.signature(cls.__init__)
                accepted = {
                    k: v
                    for k, v in self.ik_config.items()
                    if k in sig.parameters and k != "module_path"
                }
                return cls(**accepted)
            except Exception as exc:
                logger.debug("Could not auto-instantiate %s.%s: %s", self._module_name, cls_name, exc)
        return None

    def availability_report(self) -> str:
        if self.is_available:
            return f"Official ReBot RS IK available via `{self._module_name}`."
        probed = "\n".join(f"  - {m}: {err}" for m, err in self._import_errors.items())
        return f"{OFFICIAL_IK_INSTALL_GUIDE}\nProbed modules:\n{probed}"

    def _require_backend(self) -> None:
        if not self.is_available:
            raise OfficialIKNotInstalledError(self.availability_report())

    def solve_ik(
        self,
        target_position_m: Sequence[float],
        target_orientation: Sequence[float],
        current_joints_deg: Sequence[float],
        **extra_kwargs: Any,
    ) -> OfficialIKSolution:
        """Delegate IK solving strictly to the official ReBot RS IK backend.

        Args:
            target_position_m: Target end-effector position [x, y, z] in meters.
            target_orientation: Target orientation (quaternion [x, y, z, w] or 3x3 matrix / euler)
                in the convention expected by the official SDK.
            current_joints_deg: Current 6D arm (or 7D arm+gripper) joint angles in degrees.
            **extra_kwargs: Additional parameters forwarded directly to the official solver.

        Returns:
            OfficialIKSolution containing 6D arm joint angles in degrees.
        """
        self._require_backend()

        target_pos = np.asarray(target_position_m, dtype=np.float64)
        target_ori = np.asarray(target_orientation, dtype=np.float64)
        q_curr_deg = np.asarray(current_joints_deg, dtype=np.float64)
        q_curr_arm_rad = np.deg2rad(q_curr_deg[:6])

        target_obj = self._solver if self._solver is not None else self._module
        for fn_name in ("solve_ik", "solve", "inverse_kinematics", "compute_ik"):
            fn = getattr(target_obj, fn_name, None)
            if callable(fn):
                raw = fn(target_pos, target_ori, q_curr_arm_rad, **extra_kwargs)
                q_sol_deg = self._extract_solution_deg(raw)
                return OfficialIKSolution(
                    joint_positions_deg=q_sol_deg,
                    success=True,
                    raw_result=raw,
                    backend_module=self._module_name or "",
                )

        raise AttributeError(
            f"Loaded official module `{self._module_name}` does not expose a recognized IK entry "
            f"point (`solve_ik`, `solve`, `inverse_kinematics`, or `compute_ik`). "
            f"Please point REBOT_OFFICIAL_IK_MODULE to the submodule containing the official solver."
        )

    def forward_kinematics(self, joints_deg: Sequence[float], **extra_kwargs: Any) -> Any:
        """Delegate forward kinematics strictly to the official ReBot RS kinematics backend."""
        self._require_backend()
        q_arm_rad = np.deg2rad(np.asarray(joints_deg, dtype=np.float64)[:6])
        target_obj = self._solver if self._solver is not None else self._module
        for fn_name in ("forward_kinematics", "fk", "compute_fk"):
            fn = getattr(target_obj, fn_name, None)
            if callable(fn):
                return fn(q_arm_rad, **extra_kwargs)
        raise AttributeError(
            f"Loaded official module `{self._module_name}` does not expose `forward_kinematics`/`fk`."
        )

    def check_workspace(
        self,
        target_position_m: Sequence[float],
        target_orientation: Sequence[float],
        current_joints_deg: Sequence[float],
    ) -> bool:
        """Check whether a Cartesian target is reachable using the official IK solver."""
        self._require_backend()
        try:
            sol = self.solve_ik(target_position_m, target_orientation, current_joints_deg)
            return bool(sol.success and np.all(np.isfinite(sol.joint_positions_deg)))
        except Exception as exc:
            logger.warning("Official IK workspace check failed: %s", exc)
            return False

    @staticmethod
    def _extract_solution_deg(raw: Any) -> np.ndarray:
        """Convert official solver output (assumed radians unless dict specifies degrees) to degrees."""
        if isinstance(raw, Mapping):
            if "joint_positions_deg" in raw:
                return np.asarray(raw["joint_positions_deg"], dtype=np.float64)
            for key in ("q", "q_rad", "joint_positions", "joint_positions_rad", "solution"):
                if key in raw:
                    return np.rad2deg(np.asarray(raw[key], dtype=np.float64))
        if isinstance(raw, tuple) and len(raw) >= 1:
            return np.rad2deg(np.asarray(raw[0], dtype=np.float64))
        return np.rad2deg(np.asarray(raw, dtype=np.float64))
