import argparse
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import cv2
import h5py
import numpy as np
import pandas as pd
from tqdm import tqdm

from scripts.calculate_stats_roll_jepa import summarize
from utils.rebot_images import resize_rgb

CAMERA_MAP = {
    "main": "observation.images.main",
    "wrist": "observation.images.wrist",
}
JOINT_NAMES = [
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_yaw",
    "wrist_roll",
    "gripper",
]


def sanitize_task_name(text: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "_", text.strip().lower()).strip("_")
    return slug or "task"


class SequentialVideoReader:
    """Sequentially reads frames from LeRobot v3.0 mp4 shards without H.264 seek drift."""

    def __init__(self, dataset_dir: Path, fps: float):
        self.dataset_dir = dataset_dir
        self.fps = float(fps)
        self._caps = {}
        self._cursors = {}

    def _get_cap(self, video_key: str, chunk_index: int, file_index: int):
        key = (video_key, int(chunk_index), int(file_index))
        if key not in self._caps:
            mp4_path = (
                self.dataset_dir
                / "videos"
                / video_key
                / f"chunk-{int(chunk_index):03d}"
                / f"file-{int(file_index):03d}.mp4"
            )
            if not mp4_path.is_file():
                raise FileNotFoundError(f"Video file not found: {mp4_path}")
            cap = cv2.VideoCapture(str(mp4_path))
            if not cap.isOpened():
                raise RuntimeError(f"Failed to open video: {mp4_path}")
            self._caps[key] = cap
            self._cursors[key] = 0
        return key, self._caps[key]

    def read_episode_frames(
        self,
        video_key: str,
        chunk_index: int,
        file_index: int,
        from_timestamp: float,
        to_timestamp: float,
        expected_length: int,
        image_size: tuple[int, int],
        resize_mode: str = "letterbox",
    ) -> np.ndarray:
        key, cap = self._get_cap(video_key, chunk_index, file_index)
        start_frame = int(round(float(from_timestamp) * self.fps))
        end_frame = int(round(float(to_timestamp) * self.fps))
        if end_frame - start_frame != expected_length:
            raise ValueError(
                f"{video_key} shard {key}: timestamp frame span {end_frame - start_frame} "
                f"!= expected episode length {expected_length}"
            )
        cursor = self._cursors[key]
        if start_frame < cursor:
            raise RuntimeError(
                f"{video_key} shard {key}: non-monotonic frame access "
                f"(start_frame={start_frame} < cursor={cursor})"
            )
        while cursor < start_frame:
            ok, _ = cap.read()
            if not ok:
                raise RuntimeError(
                    f"{video_key} shard {key}: EOF while advancing from {cursor} to {start_frame}"
                )
            cursor += 1

        width, height = image_size
        frames = np.empty((expected_length, height, width, 3), dtype=np.uint8)
        for i in range(expected_length):
            ok, bgr = cap.read()
            if not ok:
                raise RuntimeError(
                    f"{video_key} shard {key}: EOF at frame {i}/{expected_length} (cursor={cursor})"
                )
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            frames[i] = resize_rgb(rgb, image_size, resize_mode)
            cursor += 1

        self._cursors[key] = cursor
        return frames

    def close(self):
        for cap in self._caps.values():
            cap.release()
        self._caps.clear()
        self._cursors.clear()


def load_tasks(dataset_dir: Path) -> dict[int, str]:
    tasks_df = pd.read_parquet(dataset_dir / "meta" / "tasks.parquet")
    if "task_index" not in tasks_df.columns:
        raise ValueError(f"Expected 'task_index' column in tasks.parquet, got {list(tasks_df.columns)}")
    if "task" in tasks_df.columns:
        instructions = tasks_df["task"].astype(str).tolist()
    else:
        instructions = tasks_df.index.astype(str).tolist()
    task_indices = tasks_df["task_index"].astype(int).tolist()
    return {idx: instr for idx, instr in zip(task_indices, instructions)}


def load_all_parquet_shards(pattern_dir: Path) -> pd.DataFrame:
    files = sorted(pattern_dir.glob("chunk-*/file-*.parquet"))
    if not files:
        raise FileNotFoundError(f"No parquet shards found under {pattern_dir}")
    return pd.concat([pd.read_parquet(path) for path in files], ignore_index=True)


def split_train_val_episodes(episodes_by_task: dict[int, list[int]], min_episodes_for_val: int = 3):
    """Select the last episode of every task with >= min_episodes_for_val episodes for validation."""
    val_episodes = set()
    for task_idx, ep_list in sorted(episodes_by_task.items()):
        ep_sorted = sorted(ep_list)
        if len(ep_sorted) >= min_episodes_for_val:
            val_episodes.add(ep_sorted[-1])
    return val_episodes


def convert_dataset(
    input_dir: Path,
    output_root: Path,
    suite_name: str = "rebot_b601_rs",
    image_size: tuple[int, int] = (224, 224),
    compression: str = "lzf",
    min_episodes_for_val: int = 3,
    resize_mode: str = "letterbox",
):
    info = json.loads((input_dir / "meta" / "info.json").read_text(encoding="utf-8"))
    sizes = {tuple(info["features"][key]["shape"][1::-1]) for key in CAMERA_MAP.values()}
    if len(sizes) != 1:
        raise ValueError("Expected matching main and wrist source dimensions")
    source_size = sizes.pop()
    existing = output_root / "task_mapping.json"
    if existing.exists() and json.loads(existing.read_text()).get("resize_mode", "stretch") != resize_mode:
        raise ValueError(f"Different resize mode in {output_root}. Choose a separate output directory.")
    fps = float(info["fps"])
    task_id_to_instruction = load_tasks(input_dir)

    episodes_df = load_all_parquet_shards(input_dir / "meta" / "episodes")
    episodes_df = episodes_df.sort_values("episode_index").reset_index(drop=True)
    data_df = load_all_parquet_shards(input_dir / "data")

    # Verify episode -> task mapping and build train/val split.
    episode_task_index = {}
    episodes_by_task = defaultdict(list)
    for _, ep_row in episodes_df.iterrows():
        ep_idx = int(ep_row["episode_index"])
        from_idx = int(ep_row["dataset_from_index"])
        to_idx = int(ep_row["dataset_to_index"])
        length = int(ep_row["length"])
        if to_idx - from_idx != length:
            raise ValueError(f"Episode {ep_idx}: dataset index span {to_idx - from_idx} != length {length}")
        ep_slice = data_df.iloc[from_idx:to_idx]
        unique_eps = ep_slice["episode_index"].unique()
        if len(unique_eps) != 1 or int(unique_eps[0]) != ep_idx:
            raise ValueError(f"Episode {ep_idx}: misaligned episode_index in data parquet: {unique_eps}")
        unique_tasks = ep_slice["task_index"].unique()
        if len(unique_tasks) != 1:
            raise ValueError(f"Episode {ep_idx}: expected single task_index, got {unique_tasks}")
        t_idx = int(unique_tasks[0])
        episode_task_index[ep_idx] = t_idx
        episodes_by_task[t_idx].append(ep_idx)

    val_episodes = split_train_val_episodes(episodes_by_task, min_episodes_for_val=min_episodes_for_val)

    # Ensure every task keeps at least 1 training episode.
    for t_idx, ep_list in sorted(episodes_by_task.items()):
        train_count = sum(1 for ep in ep_list if ep not in val_episodes)
        if train_count < 1:
            raise RuntimeError(f"Task {t_idx} has no training episodes after split")

    task_slugs = {
        t_idx: f"task_{t_idx:02d}_{sanitize_task_name(instr)}"
        for t_idx, instr in sorted(task_id_to_instruction.items())
    }

    suite_dir = output_root / suite_name
    suite_dir.mkdir(parents=True, exist_ok=True)

    train_actions = []
    train_proprio = []
    train_ep_ids = []
    val_ep_ids = []
    task_train_eps = defaultdict(list)
    task_val_eps = defaultdict(list)

    hdf5_compression = None if compression.lower() == "none" else compression
    video_reader = SequentialVideoReader(input_dir, fps=fps)

    try:
        for _, ep_row in tqdm(episodes_df.iterrows(), total=len(episodes_df), desc="Converting episodes"):
            ep_idx = int(ep_row["episode_index"])
            from_idx = int(ep_row["dataset_from_index"])
            to_idx = int(ep_row["dataset_to_index"])
            length = int(ep_row["length"])
            t_idx = episode_task_index[ep_idx]
            task_slug = task_slugs[t_idx]
            split_name = "demo_val" if ep_idx in val_episodes else "demo_clean"

            ep_slice = data_df.iloc[from_idx:to_idx]
            frame_indices = ep_slice["frame_index"].to_numpy(dtype=np.int64)
            if not np.array_equal(frame_indices, np.arange(length, dtype=np.int64)):
                raise ValueError(f"Episode {ep_idx}: non-contiguous frame_index")

            action = np.stack(ep_slice["action"].to_numpy()).astype(np.float32)
            proprio = np.stack(ep_slice["observation.state"].to_numpy()).astype(np.float32)
            if action.shape != (length, 7) or proprio.shape != (length, 7):
                raise ValueError(
                    f"Episode {ep_idx}: unexpected shapes action={action.shape}, proprio={proprio.shape}"
                )

            camera_frames = {}
            for cam_short, video_key in CAMERA_MAP.items():
                camera_frames[cam_short] = video_reader.read_episode_frames(
                    video_key=video_key,
                    chunk_index=int(ep_row[f"videos/{video_key}/chunk_index"]),
                    file_index=int(ep_row[f"videos/{video_key}/file_index"]),
                    from_timestamp=float(ep_row[f"videos/{video_key}/from_timestamp"]),
                    to_timestamp=float(ep_row[f"videos/{video_key}/to_timestamp"]),
                    expected_length=length,
                    image_size=image_size,
                    resize_mode=resize_mode,
                )

            out_dir = suite_dir / task_slug / split_name / "data"
            out_dir.mkdir(parents=True, exist_ok=True)
            out_path = out_dir / f"episode_{ep_idx:05d}.hdf5"

            with h5py.File(out_path, "w") as h5f:
                h5f.create_dataset("action", data=action, dtype=np.float32)
                h5f.create_dataset("proprio", data=proprio, dtype=np.float32)
                obs_group = h5f.create_group("observation")
                for cam_short, frames in camera_frames.items():
                    cam_group = obs_group.create_group(cam_short)
                    cam_group.create_dataset(
                        "rgb",
                        data=frames,
                        dtype=np.uint8,
                        chunks=(1, image_size[1], image_size[0], 3),
                        compression=hdf5_compression,
                    )
                h5f.attrs["episode_index"] = ep_idx
                h5f.attrs["task_index"] = t_idx
                h5f.attrs["task_slug"] = task_slug
                h5f.attrs["instruction"] = task_id_to_instruction[t_idx]
                h5f.attrs["split"] = split_name
                h5f.attrs["resize_mode"] = resize_mode
                h5f.attrs["source_size"] = source_size

            if split_name == "demo_clean":
                train_actions.append(action)
                train_proprio.append(proprio)
                train_ep_ids.append(ep_idx)
                task_train_eps[t_idx].append(ep_idx)
            else:
                val_ep_ids.append(ep_idx)
                task_val_eps[t_idx].append(ep_idx)
    finally:
        video_reader.close()

    # Compute normalization statistics strictly from demo_clean training split.
    all_train_actions = np.concatenate(train_actions, axis=0).astype(np.float32)
    all_train_proprio = np.concatenate(train_proprio, axis=0).astype(np.float32)
    stats_path = output_root / "rebot_b601_stats_proprio7.json"
    stats_payload = {
        "libero": {
            "meta": {
                "source_dataset": str(input_dir),
                "task_suites": [suite_name],
                "dataset_dirs": {suite_name: str(suite_dir)},
                "split": "demo_clean",
                "valid_files": len(train_ep_ids),
                "total_frames": int(all_train_actions.shape[0]),
                "image_size": list(image_size),
                "color_space": "RGB",
                "camera_names": list(CAMERA_MAP.keys()),
                "joint_names": JOINT_NAMES,
            },
            "action": summarize(all_train_actions),
            "proprio": summarize(all_train_proprio),
        }
    }
    stats_path.write_text(json.dumps(stats_payload, indent=2), encoding="utf-8")

    # Save task_mapping.json aligned with LiberoJEPAProprioActionDataset alphabetical task_dir order.
    sorted_slugs = sorted(task_slugs.values())
    slug_to_dataset_task_id = {slug: i for i, slug in enumerate(sorted_slugs)}
    tasks_meta = []
    for t_idx in sorted(task_id_to_instruction.keys()):
        slug = task_slugs[t_idx]
        tasks_meta.append(
            {
                "task_id": slug_to_dataset_task_id[slug],
                "original_task_index": t_idx,
                "task_slug": slug,
                "instruction": task_id_to_instruction[t_idx],
                "train_episodes": sorted(task_train_eps[t_idx]),
                "val_episodes": sorted(task_val_eps[t_idx]),
            }
        )
    tasks_meta.sort(key=lambda item: item["task_id"])

    mapping_path = output_root / "task_mapping.json"
    mapping_payload = {
        "suite_name": suite_name,
        "source_dataset": str(input_dir),
        "output_dir": str(suite_dir),
        "stats_path": str(stats_path),
        "joint_names": JOINT_NAMES,
        "camera_names": list(CAMERA_MAP.keys()),
        "image_size": list(image_size),
        "resize_mode": resize_mode,
        "source_size": list(source_size),
        "total_tasks": len(tasks_meta),
        "train_episode_count": len(train_ep_ids),
        "val_episode_count": len(val_ep_ids),
        "train_frames": int(all_train_actions.shape[0]),
        "train_episodes": sorted(train_ep_ids),
        "val_episodes": sorted(val_ep_ids),
        "tasks": tasks_meta,
    }
    mapping_path.write_text(json.dumps(mapping_payload, indent=2), encoding="utf-8")

    print(
        f"Done! train_episodes={len(train_ep_ids)} ({all_train_actions.shape[0]} frames), "
        f"val_episodes={len(val_ep_ids)}, tasks={len(tasks_meta)}"
    )
    print(f"Stats saved to:   {stats_path}")
    print(f"Mapping saved to: {mapping_path}")


def main():
    parser = argparse.ArgumentParser(
        description="Convert ReBot B601 RS LeRobot v3.0 dataset to Roll-JEPA HDF5 format."
    )
    parser.add_argument(
        "--input_dir",
        type=Path,
        default=Path("data/rebot_b601_rs_single_arm_block_stacking"),
    )
    parser.add_argument(
        "--output_root",
        type=Path,
        default=None,
    )
    parser.add_argument("--suite_name", default="rebot_b601_rs")
    parser.add_argument("--image_width", type=int, default=224)
    parser.add_argument("--image_height", type=int, default=224)
    parser.add_argument("--resize_mode", choices=["letterbox"], default="letterbox")
    parser.add_argument("--compression", default="lzf", choices=["lzf", "gzip", "none"])
    parser.add_argument("--min_episodes_for_val", type=int, default=3)
    args = parser.parse_args()

    output_root = args.output_root
    if output_root is None:
        output_root = Path("data/rebot_b601_rs_hdf5_224_letterbox")
    convert_dataset(
        input_dir=args.input_dir,
        output_root=output_root,
        suite_name=args.suite_name,
        image_size=(args.image_width, args.image_height),
        resize_mode=args.resize_mode,
        compression=args.compression,
        min_episodes_for_val=args.min_episodes_for_val,
    )


if __name__ == "__main__":
    main()
