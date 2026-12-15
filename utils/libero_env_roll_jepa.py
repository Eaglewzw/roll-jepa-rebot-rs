import os
import sys
from pathlib import Path

import numpy as np

LIBERO_HOME = os.environ.get("LIBERO_HOME", "/root/autodl-tmp/LIBERO-master")
os.environ.setdefault("LIBERO_CONFIG_PATH", os.path.join(LIBERO_HOME, "libero"))
os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("PYOPENGL_PLATFORM", "egl")
if LIBERO_HOME not in sys.path:
    sys.path.insert(0, LIBERO_HOME)

from libero.libero import benchmark, get_libero_path
from libero.libero.envs import OffScreenRenderEnv

LIBERO_DUMMY_ACTION = [0.0] * 6 + [-1.0]
SIM_CAMERA_KEYS = {
    "agentview": "agentview_image",
    "robot0_eye_in_hand": "robot0_eye_in_hand_image",
}


def get_task_suite(task_suite_name):
    return benchmark.get_benchmark_dict()[task_suite_name]()


def create_libero_env(task, resolution=256):
    bddl_file = os.path.join(
        get_libero_path("bddl_files"), task.problem_folder, task.bddl_file
    )
    env = OffScreenRenderEnv(
        bddl_file_name=bddl_file,
        camera_heights=resolution,
        camera_widths=resolution,
    )
    return env, task.language


def get_libero_dummy_action():
    return list(LIBERO_DUMMY_ACTION)


def get_libero_proprio(obs):
    return np.concatenate([
        obs["robot0_eef_pos"], obs["robot0_eef_quat"],
    ]).astype(np.float32)
