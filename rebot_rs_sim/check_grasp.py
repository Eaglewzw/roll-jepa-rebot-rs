"""Check contact dynamics separately from learned policy performance.

The IK reference deliberately knows the initial cube poses. The replay reference
uses the recorded commands. Neither is a policy rollout or a deployment path.
"""

import argparse
import json
from pathlib import Path

import h5py
import mujoco
import numpy as np
from omegaconf import OmegaConf
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from block_layout import estimate_layout
from run_sim_eval import REPO_ROOT, ReBotRSMuJoCoEnv, SimJointSafetyGuard
from utils.run_paths import RUNS, new_run


class DynamicsOnly(ReBotRSMuJoCoEnv):
    def _create_renderer(self):
        return None

    def render_cameras(self):
        return {}


def reference(model, guard, q, layout):
    """Generate joint targets for a known-pose grasp, transfer and release."""
    scratch = mujoco.MjData(model)
    x, y, _ = layout["src_pos"]
    tx, ty, _ = layout["tgt_pos"]
    yaw = np.rad2deg(layout["src_yaw"])
    approach = np.rad2deg(np.arctan2(y, x))
    yaw += round((approach - yaw) / 90) * 90
    place = np.rad2deg(np.arctan2(ty, tx))
    seed = np.array([-approach, 93, 50, 0, 42, 0])
    current = q[:6]
    # Target angle is below the contact opening. Actual jaw travel is constrained
    # by MuJoCo contacts and the same per-step clamp as the policy.
    for u, v, z, angle, grip, steps in [
        (x, y, .127, yaw, 310, 74),
        (x, y, .035, yaw, 310, 32),
        (x, y, .035, yaw, 84, 40),
        (x, y, .135, yaw, 84, 40),
        (tx, ty, .135, place, 84, 78),
        (tx, ty, .073, place, 84, 35),
        (tx, ty, .073, place, 310, 30),
        (tx, ty, .143, place, 310, 36),
    ]:
        rotation = Rotation.from_euler("ZY", [angle, 46], degrees=True).as_matrix()

        def residual(arm):
            scratch.qpos[:6] = np.deg2rad(arm)
            mujoco.mj_fwdPosition(model, scratch)
            tcp = scratch.site("tcp")
            return np.r_[(tcp.xpos - [u, v, z]) * 100, (tcp.xmat - rotation.ravel()) * 3]

        solution = least_squares(
            residual, seed, bounds=(guard.lower_deg[:6], guard.upper_deg[:6]), max_nfev=50
        )
        seed = solution.x
        n = max(steps, int(np.max(abs(seed - current)) / 1.25))
        for t in np.linspace(0, 1, n + 1)[1:]:
            yield np.r_[current + (seed - current) * (.5 - .5 * np.cos(t * np.pi)), grip]
        for _ in range(6):
            yield np.r_[seed, grip]
        current = seed


def evaluate(env, guard, path, mode):
    with h5py.File(path) as episode:
        q = episode["proprio"][0]
        layout = estimate_layout(env.model, env._main_cam_name, episode["observation/main/rgb"][0])
        commands = episode["action"][:] if mode == "replay" else reference(env.model, guard, q, layout)
    _, state, initial = env.reset(init_q_deg=q, **layout)
    trajectory = []
    for command in commands:
        target, _, _ = guard.sanitize_target(command, state)
        _, state, info = env.step(target, render=False)
        trajectory.append(dict(**info, state_deg=state.tolist(), clamped_target_deg=target.tolist()))
    height = initial["src_height_m"]
    return {
        "mode": mode,
        "episode": path.stem,
        "initial": initial,
        "layout": layout,
        "contact": any(t["jaw_contact"] for t in trajectory),
        "lift_20mm": any(t["both_jaws"] and t["src_height_m"] > height + .02 for t in trajectory),
        "max_lift_mm": round(1000 * (max(t["src_height_m"] for t in trajectory) - height), 2),
        "stable": len(trajectory) >= 25 and all(t["released_stack"] for t in trajectory[-25:]),
        "trajectory": trajectory,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("ik", "replay"), required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("episodes", nargs="+", type=Path)
    args = parser.parse_args()
    out = args.output or new_run(RUNS / "sim", "grasp_" + args.mode)
    out.mkdir(exist_ok=True, parents=True)
    guard = SimJointSafetyGuard(OmegaConf.load(REPO_ROOT / "rebot_rs_deploy/config_rebot_rs.yaml").safety)
    envs = {}
    try:
        for path in args.episodes:
            with h5py.File(path) as episode:
                profile = "late" if episode.attrs["episode_index"] >= 20 else "early"
            if profile not in envs:
                envs[profile] = DynamicsOnly(camera_profile=profile)
            result = evaluate(envs[profile], guard, path, args.mode)
            dest = out / f"{args.mode}_{path.stem}.json"
            dest.write_text(json.dumps(result), encoding="utf-8")
            print(path.stem, args.mode, result["max_lift_mm"], result["stable"], flush=True)
    finally:
        for env in envs.values():
            env.close()


if __name__ == "__main__":
    main()
