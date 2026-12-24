"""Evaluate same-pose RGB alignment on B601 HDF5 demos, up to the first grasp."""
import argparse
import json
import re
import sys
from pathlib import Path

import cv2
import h5py
import numpy as np

from mujoco_sim_env import ReBotRSMuJoCoEnv

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from utils.run_paths import RUNS, new_run
from utils.rebot_images import letterbox_rect, resize_rgb


def evaluate(env, episode, out):
    q = episode["proprio"][:]
    opened = q[:, 6] > 180
    close = int(np.flatnonzero(opened[:-1] & ~opened[1:])[0])
    releases = np.flatnonzero(~opened[:-1] & opened[1:])
    release = int(releases[releases > close + 50][0])
    match = re.fullmatch(r"task_\d+_stack_the_(.+)_block_on_the_(.+)_block", episode.attrs["task_slug"])
    source, target = match.groups()

    def position(k):
        # Approximate the initial layout from demonstrations. Never feed these
        # future poses to a policy evaluation. Both cubes remain free in rollouts.
        x, y, _ = env.forward_kinematics_tcp(q[k])
        return [float(x), float(y), .0325]

    src, tgt = position(close), position(release)
    env.reset(source, target, q[0], src, tgt, settle_steps=0)
    index = int(episode.attrs["episode_index"])
    mode = episode.attrs.get("resize_mode", "stretch")
    records = []
    for fraction in (0, .5, .75, .90, 1.):
        k = round(close * fraction)
        env.set_robot_q_deg(q[k])
        cameras = env.render_cameras()
        pair = []
        row = {"episode": index, "step": k}
        for camera, rgb in cameras.items():
            ref = episode[f"observation/{camera}/rgb"][k]
            size = ref.shape[1::-1]
            sim = resize_rgb(rgb, size, mode)
            diff = cv2.absdiff(ref, sim)
            if mode == "letterbox":
                # Matching gray bars must not artificially reduce the error.
                x, y, w, h = letterbox_rect(rgb.shape[1::-1], size)
                diff = diff[y:y+h, x:x+w]
            row[camera] = float(diff.mean())
            if camera == "wrist":
                row["wrist_lower_half"] = float(diff[len(diff)//2:].mean())
            pair.extend((ref, sim))
        records.append(row)
        cv2.imwrite(str(out / f"ep{index:02d}_f{k:03d}.png"), np.hstack(pair)[:, :, ::-1])
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data/rebot_b601_rs_red_green/rebot_b601_rs")
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    if args.output is None:
        args.output = new_run(RUNS / "sim", "alignment")
    args.output.mkdir(parents=True, exist_ok=True)
    paths = sorted(args.data.glob("*/demo_val/data/episode_*.hdf5"))
    if not paths:
        raise FileNotFoundError(f"No validation demos found in {args.data}")
    rows = []
    env = ReBotRSMuJoCoEnv(camera_profile="late")
    try:
        for path in paths:
            with h5py.File(path, "r") as episode:
                rows.extend(evaluate(env, episode, args.output))
    finally:
        env.close()
    summary = {key: float(np.mean([row[key] for row in rows]))
               for key in ("main", "wrist", "wrist_lower_half")}
    print(f"{len(paths)} validation episodes, {len(rows)} poses, RGB MAE (0-255)", summary)
    (args.output / "metrics.json").write_text(json.dumps({"mae": summary, "frames": rows}, indent=2))


if __name__ == "__main__":
    main()
