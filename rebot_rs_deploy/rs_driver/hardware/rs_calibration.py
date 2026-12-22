# Standalone adaptation: imports and runtime-only subset. See NOTICE.md.
"""Read-only RS calibration checks."""

import hashlib
import json
import math
import os
from pathlib import Path

from ..constants import JOINT_NAMES
from .profiles import RS


ROBOT_TYPE = "rebot_b601_rs_follower"
DEFAULT_ROBOT_ID = "rebot_b601_rs_vr"


class RSCalibrationStore:
    """A completed write/readback record, not proof of physical alignment.

    The plugin owns this schema: gripper travel is not measured by zeroing,
    so do not invent a MotorCalibration range for that axis.
    """

    def __init__(self, robot_id=DEFAULT_ROBOT_ID, directory=None):
        if not isinstance(robot_id, str) or not robot_id or robot_id in (".", "..") or any(
            char in robot_id for char in ("/", "\\")
        ):
            raise ValueError("RS robot.id must be a nonempty filename without path separators")
        if directory is None:
            hf = Path(os.environ.get("HF_HOME", Path(os.environ.get("XDG_CACHE_HOME", "~/.cache")) / "huggingface"))
            home = Path(os.environ.get("HF_LEROBOT_HOME", hf / "lerobot"))
            directory = Path(os.environ.get("HF_LEROBOT_CALIBRATION", home / "calibration")) / "robots" / ROBOT_TYPE
        self.robot_id = robot_id
        self.path = Path(directory).expanduser() / f"{robot_id}.json"

    def identity(self):
        return {
            "schema_version": 1, "robot_type": ROBOT_TYPE, "robot_id": self.robot_id,
            "model_sha256": hashlib.sha256(RS.model_path().read_bytes()).hexdigest(),
            "motors": {name: {"id": i, "host_id": 0xFD,
                              "model": "rs-06" if i <= 3 else "rs-00"}
                       for i, name in enumerate(JOINT_NAMES, 1)},
        }

    def load(self):
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
            if not isinstance(data, dict) or data.get("status") != "complete":
                return {}
            if any(data.get(key) != value for key, value in self.identity().items()):
                return {}
            selected = data.get("zeroed_joints")
            if selected not in (list(JOINT_NAMES[:6]), list(JOINT_NAMES)):
                return {}
            positions = data["positions_deg"]
            if not isinstance(positions, dict) or set(positions) != set(JOINT_NAMES):
                return {}
            if any(type(v) not in (int, float) or not math.isfinite(v) for v in positions.values()):
                return {}
            if any(abs(positions[name]) > .5 for name in selected):
                return {}
            return data
        except (OSError, ValueError, TypeError, KeyError):
            return {}

