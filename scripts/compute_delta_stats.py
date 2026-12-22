import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import h5py
import numpy as np
from tqdm import tqdm

from scripts.calculate_stats_roll_jepa import summarize

JOINT_NAMES = [
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_yaw",
    "wrist_roll",
    "gripper",
]


def compute_delta_stats(
    dataset_dir: Path,
    output_path: Path,
    action_chunk_size: int = 16,
    delta_margin_deg: float = 10.0,
):
    files = sorted(dataset_dir.glob("*/demo_clean/data/*.hdf5"))
    if not files:
        raise FileNotFoundError(f"No demo_clean episodes found under {dataset_dir}")

    delta_targets = []
    proprio_all = []
    total_frames = 0

    for path in tqdm(files, desc="Computing delta action stats"):
        with h5py.File(path, "r") as h5f:
            actions = h5f["action"][()].astype(np.float32)
            proprio = h5f["proprio"][:, :7].astype(np.float32)
        length = actions.shape[0]
        total_frames += length
        proprio_all.append(proprio)

        for k in range(action_chunk_size):
            if k >= length:
                break
            chunk_act = actions[k:]
            ref_state = proprio[: length - k]
            target = chunk_act.copy()
            target[:, :6] = chunk_act[:, :6] - ref_state[:, :6]
            delta_targets.append(target)

    all_targets = np.concatenate(delta_targets, axis=0).astype(np.float32)
    all_proprio = np.concatenate(proprio_all, axis=0).astype(np.float32)

    action_stats = summarize(all_targets)
    # Pad the 6 arm delta bounds by +/- delta_margin_deg to cover +/- 3-sigma noisy proprio corrections.
    action_stats["raw_min"] = list(action_stats["min"])
    action_stats["raw_max"] = list(action_stats["max"])
    for i in range(6):
        action_stats["min"][i] = float(action_stats["min"][i] - delta_margin_deg)
        action_stats["max"][i] = float(action_stats["max"][i] + delta_margin_deg)

    proprio_stats = summarize(all_proprio)

    payload = {
        "libero": {
            "meta": {
                "dataset_dir": str(dataset_dir),
                "split": "demo_clean",
                "action_mode": "delta_arm_abs_gripper",
                "action_chunk_size": int(action_chunk_size),
                "delta_margin_deg": float(delta_margin_deg),
                "valid_files": len(files),
                "total_frames": int(total_frames),
                "total_delta_samples": int(all_targets.shape[0]),
                "image_size": [224, 224],
                "color_space": "RGB",
                "joint_names": JOINT_NAMES,
            },
            "action": action_stats,
            "proprio": proprio_stats,
        }
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(
        f"Saved delta stats from {len(files)} episodes ({total_frames} frames, "
        f"{all_targets.shape[0]} chunk pairs) to {output_path}"
    )
    print(f"  arm delta min (padded): {[round(v, 2) for v in action_stats['min'][:6]]}")
    print(f"  arm delta max (padded): {[round(v, 2) for v in action_stats['max'][:6]]}")
    print(
        f"  gripper abs [min, max]: "
        f"[{action_stats['min'][6]:.2f}, {action_stats['max'][6]:.2f}]"
    )


def main():
    parser = argparse.ArgumentParser(
        description="Compute delta-arm + abs-gripper normalization stats for ReBot B601 RS."
    )
    parser.add_argument(
        "--dataset_dir",
        type=Path,
        default=Path("data/rebot_b601_rs_hdf5_224/rebot_b601_rs"),
    )
    parser.add_argument(
        "--output_path",
        type=Path,
        default=Path("data/rebot_b601_rs_hdf5_224_aug20/rebot_b601_stats_proprio7_delta.json"),
    )
    parser.add_argument("--action_chunk_size", type=int, default=16)
    parser.add_argument("--delta_margin_deg", type=float, default=10.0)
    args = parser.parse_args()

    compute_delta_stats(
        dataset_dir=args.dataset_dir,
        output_path=args.output_path,
        action_chunk_size=args.action_chunk_size,
        delta_margin_deg=args.delta_margin_deg,
    )


if __name__ == "__main__":
    main()
