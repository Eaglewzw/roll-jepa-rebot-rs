import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import h5py
import numpy as np
from omegaconf import OmegaConf
from tqdm import tqdm

from scripts.calculate_stats_roll_jepa import summarize


def calculate_joint_stats(config_path, output_path=None, *, if_needed=False):
    config = OmegaConf.load(config_path)
    use_proprio = config.model.use_proprio
    if not isinstance(use_proprio, bool):
        raise ValueError("model.use_proprio must be true or false")
    output_path = Path(output_path or config.dataset.norm_stats_path)
    if if_needed and output_path.is_file():
        # A previous run without pose may have produced action-only statistics.
        with output_path.open(encoding="utf-8") as file:
            saved = json.load(file)["libero"]
        if "action" in saved and (not use_proprio or "proprio" in saved):
            return
    task_suites = list(config.dataset.task_suites)
    dataset_dirs = config.dataset.dataset_dirs
    actions = []
    proprio = []
    valid_files = 0
    for suite in task_suites:
        dataset_dir = Path(dataset_dirs[suite])
        files = sorted(dataset_dir.glob("*/demo_clean/data/*.hdf5"))
        if not files:
            raise FileNotFoundError(f"No converted episodes found for {suite}: {dataset_dir}")
        for path in tqdm(files, desc=f"Reading {suite}"):
            with h5py.File(path, "r") as file:
                actions.append(file["action"][()])
                if use_proprio:
                    proprio.append(file["proprio"][:, :7])
        valid_files += len(files)
    actions = np.concatenate(actions).astype(np.float32)
    result = {
        "libero": {
            "meta": {
                "task_suites": task_suites,
                "dataset_dirs": {suite: str(dataset_dirs[suite]) for suite in task_suites},
                "valid_files": valid_files,
                "total_frames": int(actions.shape[0]),
                "image_size": list(config.dataset.image_size),
                "color_space": "RGB",
            },
            "action": summarize(actions),
        }
    }
    if use_proprio:
        result["libero"]["proprio"] = summarize(np.concatenate(proprio).astype(np.float32))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as file:
        json.dump(result, file, indent=2)
    print(f"Saved {valid_files} episodes, {actions.shape[0]} frames to {output_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/libero_unfreeze30_roll_jepa.yaml")
    parser.add_argument("--output_path", default=None)
    parser.add_argument("--if-needed", action="store_true")
    args = parser.parse_args()
    calculate_joint_stats(args.config, args.output_path, if_needed=args.if_needed)


if __name__ == "__main__":
    main()
