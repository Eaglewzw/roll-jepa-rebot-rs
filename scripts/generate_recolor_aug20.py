import argparse
import json
import os
import re
import shutil
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import cv2
import h5py
import numpy as np
from tqdm import tqdm

ALL_COLORS = ("red", "yellow", "green", "light_blue", "dark_blue")

# Visually validated HSV seed/grow thresholds (do not relax red saturation).
COLOR_RANGES = {
    "red": {
        "seed": {"h": [(0, 10), (168, 179)], "s": (110, 255), "v": (55, 255)},
        "grow": {"h": [(0, 11), (164, 179)], "s": (85, 255), "v": (40, 255)},
    },
    "yellow": {
        "seed": {"h": [(21, 34)], "s": (65, 255), "v": (140, 255)},
        "grow": {"h": [(19, 36)], "s": (55, 255), "v": (115, 255)},
    },
    "green": {
        "seed": {"h": [(74, 91)], "s": (70, 255), "v": (55, 255)},
        "grow": {"h": [(68, 93)], "s": (50, 255), "v": (40, 255)},
    },
    "light_blue": {
        "seed": {"h": [(92, 102)], "s": (100, 255), "v": (125, 255)},
        "grow": {"h": [(88, 105)], "s": (65, 255), "v": (75, 255)},
    },
    "dark_blue": {
        "seed": {"h": [(103, 122)], "s": (110, 255), "v": (45, 255)},
        "grow": {"h": [(96, 128)], "s": (65, 255), "v": (35, 255)},
    },
}

# Target (Hue, Saturation, Value scale) profiles for each block color.
TARGET_PROFILES = {
    "red": (177.0, 180.0, 0.92),
    "yellow": (27.0, 105.0, 1.12),
    "green": (86.0, 145.0, 0.98),
    "light_blue": (97.0, 165.0, 1.05),
    "dark_blue": (108.0, 215.0, 0.80),
}

DILATE_KERNEL = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
INSTRUCTION_RE = re.compile(
    r"^stack the (.+?) block on the (.+?) block$", re.IGNORECASE
)


def parse_instruction_colors(instruction: str) -> tuple[str, str]:
    match = INSTRUCTION_RE.match(instruction.strip())
    if not match:
        raise ValueError(f"Cannot parse colors from instruction: {instruction!r}")
    src = match.group(1).strip().lower().replace(" ", "_")
    tgt = match.group(2).strip().lower().replace(" ", "_")
    if src not in COLOR_RANGES or tgt not in COLOR_RANGES or src == tgt:
        raise ValueError(f"Invalid color pair ({src!r}, {tgt!r}) from {instruction!r}")
    return src, tgt


def build_color_bijection(
    orig_src: str, orig_tgt: str, tgt_src: str, tgt_tgt: str
) -> dict[str, str]:
    """Deterministic 5-color bijection preventing distractor block collisions."""
    mapping = {orig_src: tgt_src, orig_tgt: tgt_tgt}
    rem_src = [c for c in ALL_COLORS if c not in (orig_src, orig_tgt)]
    rem_tgt = [c for c in ALL_COLORS if c not in (tgt_src, tgt_tgt)]
    for s_col, t_col in zip(rem_src, rem_tgt):
        mapping[s_col] = t_col
    if len(set(mapping.values())) != len(ALL_COLORS):
        raise RuntimeError(f"Non-bijective color mapping: {mapping}")
    return mapping


def _in_hsv_range(
    h: np.ndarray, s: np.ndarray, v: np.ndarray, spec: dict
) -> np.ndarray:
    h_mask = np.zeros(h.shape, dtype=bool)
    for h_lo, h_hi in spec["h"]:
        h_mask |= (h >= h_lo) & (h <= h_hi)
    s_lo, s_hi = spec["s"]
    v_lo, v_hi = spec["v"]
    return h_mask & (s >= s_lo) & (s <= s_hi) & (v >= v_lo) & (v <= v_hi)


def extract_color_alpha(
    hsv: np.ndarray, color_name: str, is_main: bool
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float] | None:
    """Extract sparse (ys, xs, alpha_f32, median_core_s) for one color in a frame."""
    h, s, v = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    cfg = COLOR_RANGES[color_name]
    seed_mask = _in_hsv_range(h, s, v, cfg["seed"])
    grow_mask = _in_hsv_range(h, s, v, cfg["grow"])

    if is_main:
        roi = np.zeros(h.shape, dtype=bool)
        roi[48:, 32:196] = True
        seed_mask &= roi
        grow_mask &= roi

    if not np.any(seed_mask):
        return None

    min_area = 12 if is_main else 40
    min_seed = 6 if is_main else 20

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
        grow_mask.astype(np.uint8), connectivity=8
    )
    if num_labels <= 1:
        return None

    seed_counts = np.bincount(labels[seed_mask], minlength=num_labels)
    areas = stats[:, cv2.CC_STAT_AREA]
    valid = (areas >= min_area) & (seed_counts >= min_seed)
    valid[0] = False
    if not np.any(valid):
        return None

    kept = valid[labels]
    core_s_med = float(np.median(s[kept])) if np.any(kept) else 128.0
    kept_u8 = kept.astype(np.uint8) * 255
    dilated = cv2.dilate(kept_u8, DILATE_KERNEL, iterations=1)
    blurred = cv2.GaussianBlur(dilated, (5, 5), 0).astype(np.float32) * (1.0 / 255.0)

    ys, xs = np.nonzero(blurred > 1e-3)
    if ys.size == 0:
        return None
    return ys, xs, blurred[ys, xs], core_s_med


def precompute_camera_masks(frames_rgb: np.ndarray, is_main: bool):
    """Precompute per-frame HSV and sparse 5-color alpha masks once per episode."""
    num_frames = frames_rgb.shape[0]
    hsv_frames = np.empty_like(frames_rgb)
    frame_masks = []
    for t in range(num_frames):
        hsv = cv2.cvtColor(frames_rgb[t], cv2.COLOR_RGB2HSV)
        hsv_frames[t] = hsv
        per_color = {}
        for color in ALL_COLORS:
            extracted = extract_color_alpha(hsv, color, is_main=is_main)
            if extracted is not None:
                per_color[color] = extracted
        frame_masks.append(per_color)
    return hsv_frames, frame_masks


def apply_recolor_camera(
    orig_rgb: np.ndarray,
    hsv_frames: np.ndarray,
    frame_masks: list[dict],
    color_mapping: dict[str, str],
) -> np.ndarray:
    """Apply a 5-color bijection to all frames of one camera using precomputed masks."""
    active_pairs = [(src, dst) for src, dst in color_mapping.items() if src != dst]
    if not active_pairs:
        return orig_rgb

    out_rgb = orig_rgb.copy()
    num_frames = orig_rgb.shape[0]
    for t in range(num_frames):
        per_color = frame_masks[t]
        if not per_color:
            continue
        frame_orig = orig_rgb[t]
        frame_hsv = hsv_frames[t]
        frame_out = None
        for src_col, dst_col in active_pairs:
            entry = per_color.get(src_col)
            if entry is None:
                continue
            ys, xs, alpha, core_s_med = entry
            target_h, target_s, v_scale = TARGET_PROFILES[dst_col]

            pix_hsv = frame_hsv[ys, xs].astype(np.float32)
            s_scale = float(np.clip(target_s / max(core_s_med, 30.0), 0.4, 2.5))
            new_hsv = np.empty((ys.size, 1, 3), dtype=np.uint8)
            new_hsv[:, 0, 0] = np.uint8(np.clip(round(target_h), 0, 179))
            new_hsv[:, 0, 1] = np.clip(pix_hsv[:, 1] * s_scale, 0.0, 255.0).astype(
                np.uint8
            )
            new_hsv[:, 0, 2] = np.clip(pix_hsv[:, 2] * v_scale, 0.0, 255.0).astype(
                np.uint8
            )
            recolored_rgb = cv2.cvtColor(new_hsv, cv2.COLOR_HSV2RGB)[:, 0, :].astype(
                np.float32
            )

            if frame_out is None:
                frame_out = frame_orig.astype(np.float32)
            a = alpha[:, None]
            frame_out[ys, xs] = frame_out[ys, xs] * (1.0 - a) + recolored_rgb * a

        if frame_out is not None:
            out_rgb[t] = np.clip(frame_out, 0.0, 255.0).astype(np.uint8)
    return out_rgb


def _write_hdf5_atomic(
    out_path: Path,
    action: np.ndarray,
    proprio: np.ndarray,
    main_rgb: np.ndarray,
    wrist_rgb: np.ndarray,
    attrs: dict,
    compression: str | None,
):
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(".hdf5.tmp")
    h, w = main_rgb.shape[1], main_rgb.shape[2]
    with h5py.File(tmp_path, "w") as h5f:
        h5f.create_dataset("action", data=action, dtype=np.float32)
        h5f.create_dataset("proprio", data=proprio, dtype=np.float32)
        obs_group = h5f.create_group("observation")
        for cam_name, frames in (("main", main_rgb), ("wrist", wrist_rgb)):
            cam_group = obs_group.create_group(cam_name)
            cam_group.create_dataset(
                "rgb",
                data=frames,
                dtype=np.uint8,
                chunks=(1, h, w, 3),
                compression=compression,
            )
        for k, v in attrs.items():
            h5f.attrs[k] = v
    os.replace(tmp_path, out_path)


def process_train_episode(job: dict) -> dict:
    src_path = Path(job["src_path"])
    out_suite_dir = Path(job["out_suite_dir"])
    orig_ep = int(job["orig_ep"])
    orig_tid = int(job["orig_tid"])
    orig_src = job["orig_src"]
    orig_tgt = job["orig_tgt"]
    tasks_info = job["tasks_info"]
    compression = job["compression"]

    with h5py.File(src_path, "r") as h5f:
        action = h5f["action"][()].astype(np.float32)
        proprio = h5f["proprio"][()].astype(np.float32)
        main_rgb = h5f["observation"]["main"]["rgb"][()]
        wrist_rgb = h5f["observation"]["wrist"]["rgb"][()]

    main_hsv, main_masks = precompute_camera_masks(main_rgb, is_main=True)
    wrist_hsv, wrist_masks = precompute_camera_masks(wrist_rgb, is_main=False)

    generated = []
    for target_task in tasks_info:
        tgt_tid = int(target_task["task_id"])
        tgt_slug = target_task["task_slug"]
        tgt_src = target_task["src_color"]
        tgt_tgt = target_task["tgt_color"]

        out_path = (
            out_suite_dir
            / tgt_slug
            / "demo_clean"
            / "data"
            / f"episode_{orig_ep:05d}_from_t{orig_tid:02d}.hdf5"
        )

        if tgt_tid == orig_tid:
            out_main = main_rgb
            out_wrist = wrist_rgb
            color_mapping = {c: c for c in ALL_COLORS}
        else:
            color_mapping = build_color_bijection(orig_src, orig_tgt, tgt_src, tgt_tgt)
            out_main = apply_recolor_camera(main_rgb, main_hsv, main_masks, color_mapping)
            out_wrist = apply_recolor_camera(
                wrist_rgb, wrist_hsv, wrist_masks, color_mapping
            )

        attrs = {
            "episode_index": orig_ep,
            "orig_task_id": orig_tid,
            "target_task_id": tgt_tid,
            "task_slug": tgt_slug,
            "instruction": target_task["instruction"],
            "split": "demo_clean",
            "is_recolored": tgt_tid != orig_tid,
            "color_mapping_json": json.dumps(color_mapping),
        }
        _write_hdf5_atomic(
            out_path=out_path,
            action=action,
            proprio=proprio,
            main_rgb=out_main,
            wrist_rgb=out_wrist,
            attrs=attrs,
            compression=compression,
        )
        generated.append((tgt_tid, out_path.name))

    return {
        "orig_ep": orig_ep,
        "orig_tid": orig_tid,
        "frames": int(action.shape[0]),
        "generated": generated,
    }


def generate_aug20(
    input_root: Path,
    output_root: Path,
    suite_name: str = "rebot_b601_rs",
    workers: int = 8,
    compression: str = "lzf",
):
    mapping_in_path = input_root / "task_mapping.json"
    stats_in_path = input_root / "rebot_b601_stats_proprio7.json"
    if not mapping_in_path.is_file():
        raise FileNotFoundError(f"Missing task_mapping.json: {mapping_in_path}")
    if not stats_in_path.is_file():
        raise FileNotFoundError(f"Missing stats file: {stats_in_path}")

    mapping_in = json.loads(mapping_in_path.read_text(encoding="utf-8"))
    in_suite_dir = input_root / suite_name
    out_suite_dir = output_root / suite_name
    out_suite_dir.mkdir(parents=True, exist_ok=True)

    tasks_info = []
    for task in mapping_in["tasks"]:
        src_col, tgt_col = parse_instruction_colors(task["instruction"])
        tasks_info.append(
            {
                "task_id": int(task["task_id"]),
                "original_task_index": int(task["original_task_index"]),
                "task_slug": task["task_slug"],
                "instruction": task["instruction"],
                "src_color": src_col,
                "tgt_color": tgt_col,
                "train_episodes": list(task["train_episodes"]),
                "val_episodes": list(task["val_episodes"]),
            }
        )
    tasks_info.sort(key=lambda item: item["task_id"])

    if len(tasks_info) != 20:
        raise ValueError(f"Expected 20 tasks for aug20, found {len(tasks_info)}")

    # 1. Copy validation episodes untouched (strictly no recoloring on demo_val).
    val_copied = 0
    for task in tasks_info:
        slug = task["task_slug"]
        for ep_idx in task["val_episodes"]:
            src_val = in_suite_dir / slug / "demo_val" / "data" / f"episode_{ep_idx:05d}.hdf5"
            if not src_val.is_file():
                raise FileNotFoundError(f"Missing val episode: {src_val}")
            dst_val = out_suite_dir / slug / "demo_val" / "data" / src_val.name
            dst_val.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src_val, dst_val)
            val_copied += 1
    print(f"Copied {val_copied} untouched validation episodes to demo_val.")

    # 2. Build parallel jobs for all demo_clean training episodes.
    hdf5_compression = None if compression.lower() == "none" else compression
    jobs = []
    for task in tasks_info:
        slug = task["task_slug"]
        for ep_idx in task["train_episodes"]:
            src_train = (
                in_suite_dir / slug / "demo_clean" / "data" / f"episode_{ep_idx:05d}.hdf5"
            )
            if not src_train.is_file():
                raise FileNotFoundError(f"Missing train episode: {src_train}")
            jobs.append(
                {
                    "src_path": str(src_train),
                    "out_suite_dir": str(out_suite_dir),
                    "orig_ep": ep_idx,
                    "orig_tid": task["task_id"],
                    "orig_src": task["src_color"],
                    "orig_tgt": task["tgt_color"],
                    "tasks_info": tasks_info,
                    "compression": hdf5_compression,
                }
            )

    print(
        f"Generating {len(jobs)} × {len(tasks_info)} = {len(jobs) * len(tasks_info)} "
        f"augmented training HDF5 files with workers={workers}..."
    )

    per_task_train_files = {t["task_id"]: [] for t in tasks_info}
    total_orig_frames = 0

    if workers <= 1:
        for job in tqdm(jobs, desc="Aug20 episodes"):
            res = process_train_episode(job)
            total_orig_frames += res["frames"]
            for tgt_tid, fname in res["generated"]:
                per_task_train_files[tgt_tid].append(fname)
    else:
        with ProcessPoolExecutor(max_workers=workers) as executor:
            futures = [executor.submit(process_train_episode, job) for job in jobs]
            for fut in tqdm(as_completed(futures), total=len(futures), desc="Aug20 episodes"):
                res = fut.result()
                total_orig_frames += res["frames"]
                for tgt_tid, fname in res["generated"]:
                    per_task_train_files[tgt_tid].append(fname)

    total_aug_files = sum(len(v) for v in per_task_train_files.values())
    total_aug_frames = total_orig_frames * len(tasks_info)

    # 3. Copy normalization stats (identical action/proprio distribution under 20x balanced replication).
    stats_payload = json.loads(stats_in_path.read_text(encoding="utf-8"))
    stats_payload["libero"]["meta"]["dataset_dirs"] = {suite_name: str(out_suite_dir)}
    stats_payload["libero"]["meta"]["valid_files"] = total_aug_files
    stats_payload["libero"]["meta"]["total_frames"] = total_aug_frames
    stats_payload["libero"]["meta"]["augmentation"] = "recolor_aug20_bijection"
    stats_out_path = output_root / "rebot_b601_stats_proprio7.json"
    stats_out_path.write_text(json.dumps(stats_payload, indent=2), encoding="utf-8")

    # 4. Write new task_mapping.json for aug20 dataset.
    tasks_out = []
    for task in tasks_info:
        tid = task["task_id"]
        tasks_out.append(
            {
                "task_id": tid,
                "original_task_index": task["original_task_index"],
                "task_slug": task["task_slug"],
                "instruction": task["instruction"],
                "src_color": task["src_color"],
                "tgt_color": task["tgt_color"],
                "train_file_count": len(per_task_train_files[tid]),
                "train_files": sorted(per_task_train_files[tid]),
                "val_episodes": sorted(task["val_episodes"]),
            }
        )

    mapping_out = {
        "suite_name": suite_name,
        "source_hdf5_root": str(input_root),
        "output_dir": str(out_suite_dir),
        "stats_path": str(stats_out_path),
        "augmentation": "recolor_aug20_bijection",
        "joint_names": mapping_in.get("joint_names", []),
        "camera_names": mapping_in.get("camera_names", ["main", "wrist"]),
        "image_size": mapping_in.get("image_size", [224, 224]),
        "total_tasks": len(tasks_out),
        "orig_train_episode_count": len(jobs),
        "train_episode_count": total_aug_files,
        "val_episode_count": val_copied,
        "train_frames": total_aug_frames,
        "val_episodes": sorted(mapping_in["val_episodes"]),
        "tasks": tasks_out,
    }
    mapping_out_path = output_root / "task_mapping.json"
    mapping_out_path.write_text(json.dumps(mapping_out, indent=2), encoding="utf-8")

    print(
        f"Done! train_files={total_aug_files} ({total_aug_frames} frames), "
        f"val_files={val_copied}, tasks={len(tasks_out)}"
    )
    print(f"Stats saved to:   {stats_out_path}")
    print(f"Mapping saved to: {mapping_out_path}")


def main():
    parser = argparse.ArgumentParser(
        description="Generate 20-pair offline recolored HDF5 dataset (aug20) for ReBot B601 RS."
    )
    parser.add_argument(
        "--input_root",
        type=Path,
        default=Path("data/rebot_b601_rs_hdf5_224"),
    )
    parser.add_argument(
        "--output_root",
        type=Path,
        default=Path("data/rebot_b601_rs_hdf5_224_aug20"),
    )
    parser.add_argument("--suite_name", default="rebot_b601_rs")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--compression", default="lzf", choices=["lzf", "gzip", "none"])
    args = parser.parse_args()

    generate_aug20(
        input_root=args.input_root,
        output_root=args.output_root,
        suite_name=args.suite_name,
        workers=args.workers,
        compression=args.compression,
    )


if __name__ == "__main__":
    main()
