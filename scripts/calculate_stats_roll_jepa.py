import argparse
import json
from pathlib import Path

import h5py
import numpy as np
from tqdm import tqdm


def summarize(values):
    return {
        "min": values.min(axis=0).tolist(),
        "max": values.max(axis=0).tolist(),
        "q01": np.percentile(values, 1, axis=0).tolist(),
        "q99": np.percentile(values, 99, axis=0).tolist(),
        "mean": values.mean(axis=0).tolist(),
        "std": values.std(axis=0).tolist(),
        "dim": int(values.shape[1]),
    }


def calculate_stats(dataset_dir, output_path, *, use_proprio=True):
    dataset_dir = Path(dataset_dir)
    files = sorted(dataset_dir.glob("*/demo_clean/data/*.hdf5"))
    if not files:
        raise FileNotFoundError(f"No converted episodes found under {dataset_dir}")

    actions = []
    proprio = []
    for path in tqdm(files, desc="Reading action/proprio"):
        with h5py.File(path, "r") as file:
            actions.append(file["action"][()])
            if use_proprio:
                proprio.append(file["proprio"][:, :7])
    actions = np.concatenate(actions).astype(np.float32)
    result = {
        "libero": {
            "meta": {
                "dataset_dir": str(dataset_dir),
                "valid_files": len(files),
                "total_frames": int(actions.shape[0]),
                "image_size": [224, 224],
                "color_space": "RGB",
            },
            "action": summarize(actions),
        }
    }
    if use_proprio:
        result["libero"]["proprio"] = summarize(np.concatenate(proprio).astype(np.float32))
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as file:
        json.dump(result, file, indent=2)
    print(f"Saved {len(files)} episodes, {actions.shape[0]} frames to {output_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset_dir", required=True)
    parser.add_argument("--output_path", required=True)
    parser.add_argument("--no_proprio", action="store_true")
    args = parser.parse_args()
    calculate_stats(args.dataset_dir, args.output_path, use_proprio=not args.no_proprio)


if __name__ == "__main__":
    main()
