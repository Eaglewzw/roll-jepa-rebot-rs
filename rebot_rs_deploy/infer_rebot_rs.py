#!/usr/bin/env python3
"""Standalone 25Hz Real-Robot Inference Loop for Seeed Studio ReBot B601 RS (Roll-JEPA).

Usage examples:
  1) Dry-run with synthetic images (no robot / no camera required):
     python3 rebot_rs_deploy/infer_rebot_rs.py \
       --checkpoint checkpoints/<run>/checkpoint_epoch_50.pt \
       --task 0 --dry_run --max_steps 50

  2) Dry-run with recorded HDF5 episode replay (computes per-joint MAE & checks safety clamps):
     python3 rebot_rs_deploy/infer_rebot_rs.py \
       --checkpoint checkpoints/<run>/checkpoint_epoch_50.pt \
       --replay_hdf5 data/rebot_b601_rs_hdf5_224/rebot_b601_rs/<task_slug>/demo_val/data/episode_00000.hdf5 \
       --dry_run

  3) Real CAN (can0) 25Hz closed-loop deployment:
     python3 rebot_rs_deploy/infer_rebot_rs.py \
       --checkpoint checkpoints/<run>/checkpoint_epoch_50.pt \
       --task "将浅蓝色方块叠放到绿色方块上" \
       --deploy_config rebot_rs_deploy/config_rebot_rs.yaml
"""

from __future__ import annotations

import argparse
import json
import logging
import re
import signal
import sys
import time
from collections import defaultdict, deque
from pathlib import Path
from typing import Any, Mapping

# Ensure both rebot_rs_deploy/ and the parent Roll-JEPA repository root are importable.
DEPLOY_DIR = Path(__file__).resolve().parent
REPO_ROOT = DEPLOY_DIR.parent
for _path in (str(DEPLOY_DIR), str(REPO_ROOT)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

import cv2
import numpy as np
import torch
from omegaconf import OmegaConf

from models.policy import create_jepa_model
from robot_interface import (
    JOINT_NAMES,
    MockReBotRSInterface,
    create_robot_interface,
)
from utils.training import validate_proprio_mode

logger = logging.getLogger("rebot_rs_deploy")

# Chinese-to-English color keywords for convenience when passing Chinese task instructions.
ZH_COLOR_TO_EN: tuple[tuple[str, str], ...] = (
    ("浅蓝色", "light blue"),
    ("浅蓝", "light blue"),
    ("天蓝色", "light blue"),
    ("深蓝色", "dark blue"),
    ("深蓝", "dark blue"),
    ("蓝色", "blue"),
    ("浅绿色", "light green"),
    ("深绿色", "dark green"),
    ("绿色", "green"),
    ("红色", "red"),
    ("黄色", "yellow"),
    ("橙色", "orange"),
    ("橘色", "orange"),
    ("紫色", "purple"),
    ("粉色", "pink"),
    ("粉红色", "pink"),
    ("白色", "white"),
    ("黑色", "black"),
    ("灰色", "gray"),
    ("棕色", "brown"),
)


def resolve_repo_path(path_str: str | Path) -> Path:
    path = Path(path_str)
    if path.is_absolute() or path.exists():
        return path
    candidate = REPO_ROOT / path
    if candidate.exists():
        return candidate
    return path


def resize_rgb_inter_area(rgb: np.ndarray, image_size: tuple[int, int]) -> np.ndarray:
    """Resize RGB HWC uint8 image to (width, height) using INTER_AREA when downsampling."""
    width, height = int(image_size[0]), int(image_size[1])
    if rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError(f"Expected HWC RGB frame, got shape {rgb.shape}")
    if (rgb.shape[1], rgb.shape[0]) == (width, height):
        return np.ascontiguousarray(rgb)
    shrinking = width <= rgb.shape[1] and height <= rgb.shape[0]
    interp = cv2.INTER_AREA if shrinking else cv2.INTER_LINEAR
    return np.ascontiguousarray(cv2.resize(rgb, (width, height), interpolation=interp))


def _extract_ordered_en_colors_from_zh(text: str) -> list[str]:
    """Extract ordered English color names from a Chinese stacking instruction."""
    found: list[tuple[int, str]] = []
    occupied: list[tuple[int, int]] = []
    for zh, en in ZH_COLOR_TO_EN:
        start = 0
        while True:
            idx = text.find(zh, start)
            if idx == -1:
                break
            end = idx + len(zh)
            if not any(not (end <= s or idx >= e) for s, e in occupied):
                found.append((idx, en))
                occupied.append((idx, end))
            start = end
    found.sort(key=lambda item: item[0])
    return [en for _, en in found]


def resolve_task_id(
    task_query: str | int,
    ckpt_task_names: list[str],
    task_mapping_path: Path | None = None,
) -> tuple[int, str, str]:
    """Resolve user `--task` (integer ID, slug, English or Chinese instruction) to model task_id.

    Returns:
        (model_task_id, task_slug, human_instruction)
    """
    tasks_meta: list[dict[str, Any]] = []
    if task_mapping_path is not None and task_mapping_path.is_file():
        mapping = json.loads(task_mapping_path.read_text(encoding="utf-8"))
        tasks_meta = list(mapping.get("tasks", []))

    slug_to_ckpt_id = {slug: idx for idx, slug in enumerate(ckpt_task_names)}
    slug_to_instr = {t["task_slug"]: t.get("instruction", t["task_slug"]) for t in tasks_meta}

    query_str = str(task_query).strip()

    # 1. Integer task_id (0..N-1)
    if re.fullmatch(r"\d+", query_str):
        req_id = int(query_str)
        # Prefer task_mapping.json lookup so task_id maps cleanly through task_slug -> ckpt_task_names
        for item in tasks_meta:
            if int(item["task_id"]) == req_id and item["task_slug"] in slug_to_ckpt_id:
                slug = item["task_slug"]
                return slug_to_ckpt_id[slug], slug, item.get("instruction", slug)
        if 0 <= req_id < len(ckpt_task_names):
            slug = ckpt_task_names[req_id]
            return req_id, slug, slug_to_instr.get(slug, slug)
        raise ValueError(f"Task ID {req_id} out of range (total tasks={len(ckpt_task_names)}).")

    q_lower = query_str.lower()

    # 2. Exact slug match
    if query_str in slug_to_ckpt_id:
        return slug_to_ckpt_id[query_str], query_str, slug_to_instr.get(query_str, query_str)

    # 3. Exact or substring match on English instruction / slug / optional Chinese field
    matches: list[tuple[int, str, str]] = []
    for item in tasks_meta:
        slug = item["task_slug"]
        if slug not in slug_to_ckpt_id:
            continue
        instr = str(item.get("instruction", ""))
        zh_instr = str(item.get("task_original_zh", ""))
        if q_lower == instr.lower() or (zh_instr and query_str == zh_instr):
            return slug_to_ckpt_id[slug], slug, instr
        if q_lower in instr.lower() or q_lower in slug.lower() or (zh_instr and query_str in zh_instr):
            matches.append((slug_to_ckpt_id[slug], slug, instr))

    if len(matches) == 1:
        return matches[0]
    if len(matches) > 1:
        options = "\n".join(f"  [{tid}] {slug} ({instr})" for tid, slug, instr in matches)
        raise ValueError(f"Ambiguous --task '{task_query}'. Matching tasks:\n{options}")

    # 4. Chinese instruction color-order matching (e.g. "将浅蓝色方块叠放到绿色方块上")
    en_colors = _extract_ordered_en_colors_from_zh(query_str)
    if len(en_colors) >= 2:
        src_color, dst_color = en_colors[0], en_colors[1]
        zh_matches: list[tuple[int, str, str]] = []
        for item in tasks_meta:
            slug = item["task_slug"]
            if slug not in slug_to_ckpt_id:
                continue
            instr_l = str(item.get("instruction", "")).lower()
            p1 = instr_l.find(src_color)
            p2 = instr_l.find(dst_color, p1 + len(src_color)) if p1 != -1 else -1
            if p1 != -1 and p2 != -1:
                zh_matches.append((slug_to_ckpt_id[slug], slug, item.get("instruction", slug)))
        if len(zh_matches) == 1:
            return zh_matches[0]
        if len(zh_matches) > 1:
            # Prefer exact phrase "stack the <src> block on the <dst> block"
            exact_phrase = f"stack the {src_color} block on the {dst_color} block"
            for cand in zh_matches:
                if cand[2].lower() == exact_phrase:
                    return cand
            return zh_matches[0]

    # 5. Fallback substring match directly against ckpt_task_names
    ckpt_matches = [
        (idx, slug, slug_to_instr.get(slug, slug))
        for idx, slug in enumerate(ckpt_task_names)
        if q_lower in slug.lower()
    ]
    if len(ckpt_matches) == 1:
        return ckpt_matches[0]

    available = "\n".join(
        f"  [{idx}] {slug}  |  {slug_to_instr.get(slug, '')}"
        for idx, slug in enumerate(ckpt_task_names)
    )
    raise ValueError(f"Could not resolve --task '{task_query}'. Available tasks:\n{available}")


class ActionChunkController:
    """Manages predicted action chunks with either open-loop horizon queue or temporal ensembling."""

    def __init__(
        self,
        chunk_size: int,
        execution_horizon: int,
        temporal_ensemble_alpha: float = 0.0,
    ) -> None:
        self.chunk_size = int(chunk_size)
        self.execution_horizon = max(1, min(int(execution_horizon), self.chunk_size))
        self.alpha = float(temporal_ensemble_alpha)
        self._queue: deque[np.ndarray] = deque()
        self._ensemble_buffer: dict[int, list[tuple[int, np.ndarray]]] = defaultdict(list)

    @property
    def use_temporal_ensembling(self) -> bool:
        return self.alpha > 0.0

    def needs_inference(self) -> bool:
        if self.use_temporal_ensembling:
            return True
        return len(self._queue) == 0

    def push_chunk(self, step_idx: int, chunk_deg: np.ndarray) -> None:
        """Store a newly predicted (T, 7) action chunk (degrees)."""
        if self.use_temporal_ensembling:
            for offset in range(min(self.chunk_size, len(chunk_deg))):
                self._ensemble_buffer[step_idx + offset].append((step_idx, chunk_deg[offset].copy()))
        else:
            self._queue.clear()
            for offset in range(min(self.execution_horizon, len(chunk_deg))):
                self._queue.append(chunk_deg[offset].copy())

    def pop_action(self, step_idx: int) -> np.ndarray:
        """Return the 7D target action (degrees) for the current control step."""
        if not self.use_temporal_ensembling:
            if not self._queue:
                raise RuntimeError("Action queue is empty; call push_chunk() before pop_action().")
            return self._queue.popleft()

        candidates = self._ensemble_buffer.pop(step_idx, [])
        if not candidates:
            raise RuntimeError(f"No temporal ensemble predictions available for step {step_idx}.")
        # Exponentially decay older predictions: w = exp(-alpha * age)
        weights = np.array(
            [np.exp(-self.alpha * (step_idx - pred_step)) for pred_step, _ in candidates],
            dtype=np.float64,
        )
        weights /= np.sum(weights)
        actions = np.stack([act for _, act in candidates], axis=0).astype(np.float64)
        blended = np.sum(actions * weights[:, None], axis=0)
        return blended.astype(np.float32)


class DualCameraCapture:
    """Captures synchronized RGB frames from main & wrist V4L2/OpenCV cameras."""

    def __init__(self, cameras_cfg: Mapping[str, Any], camera_names: tuple[str, ...]) -> None:
        self.camera_names = camera_names
        self.cameras_cfg = cameras_cfg
        self.max_age_ms = float(cameras_cfg.get("max_camera_age_ms", 100.0))
        self.max_skew_ms = float(cameras_cfg.get("max_camera_skew_ms", 50.0))
        self._caps: dict[str, cv2.VideoCapture] = {}

    def open(self) -> None:
        for name in self.camera_names:
            cfg = self.cameras_cfg.get(name, {})
            device = cfg.get("device", 0 if name == "main" else 2)
            cap = cv2.VideoCapture(device, cv2.CAP_V4L2)
            if not cap.isOpened():
                cap = cv2.VideoCapture(device)
            if not cap.isOpened():
                self.close()
                raise RuntimeError(f"Failed to open camera '{name}' at device={device}")

            fourcc = cfg.get("fourcc")
            if fourcc:
                cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*str(fourcc)))
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, int(cfg.get("width", 640)))
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, int(cfg.get("height", 480)))
            cap.set(cv2.CAP_PROP_FPS, int(cfg.get("fps", 30)))
            if cfg.get("buffer_size") is not None:
                cap.set(cv2.CAP_PROP_BUFFERSIZE, int(cfg["buffer_size"]))
            self._caps[name] = cap
            logger.info(
                "Opened camera '%s' (%s): %dx%d @ %dfps",
                name,
                device,
                int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
                int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
                int(cap.get(cv2.CAP_PROP_FPS)),
            )

    def read_rgb_frames(self) -> dict[str, np.ndarray]:
        frames: dict[str, np.ndarray] = {}
        timestamps_ms: list[float] = []
        for name in self.camera_names:
            cap = self._caps[name]
            ok, bgr = cap.read()
            ts_ms = time.monotonic() * 1000.0
            if not ok or bgr is None:
                raise RuntimeError(f"Failed to read frame from camera '{name}'.")
            frames[name] = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            timestamps_ms.append(ts_ms)

        if len(timestamps_ms) >= 2:
            skew_ms = max(timestamps_ms) - min(timestamps_ms)
            if skew_ms > self.max_skew_ms:
                logger.warning(
                    "Camera inter-frame skew %.1f ms exceeds max_camera_skew_ms=%.1f ms",
                    skew_ms,
                    self.max_skew_ms,
                )
        return frames

    def close(self) -> None:
        for cap in self._caps.values():
            cap.release()
        self._caps.clear()


class SyntheticCameraSource:
    """Generates deterministic 640x480 RGB test frames for --dry_run without cameras."""

    def __init__(self, cameras_cfg: Mapping[str, Any], camera_names: tuple[str, ...]) -> None:
        self.camera_names = camera_names
        self.shapes = {
            name: (
                int(cameras_cfg.get(name, {}).get("height", 480)),
                int(cameras_cfg.get(name, {}).get("width", 640)),
                3,
            )
            for name in camera_names
        }
        self._step = 0

    def open(self) -> None:
        logger.info("[DRY-RUN] Using SyntheticCameraSource (640x480 RGB -> 224x224 INTER_AREA).")

    def read_rgb_frames(self) -> dict[str, np.ndarray]:
        frames: dict[str, np.ndarray] = {}
        for idx, name in enumerate(self.camera_names):
            h, w, c = self.shapes[name]
            val = (self._step * 5 + idx * 60) % 255
            frames[name] = np.full((h, w, c), val, dtype=np.uint8)
        self._step += 1
        return frames

    def close(self) -> None:
        pass


class HDF5ReplaySource:
    """Replays recorded HDF5 episodes during --dry_run to verify policy accuracy & safety."""

    def __init__(self, hdf5_path: Path, camera_names: tuple[str, ...]) -> None:
        import h5py

        self.hdf5_path = hdf5_path
        self.camera_names = camera_names
        self._h5 = h5py.File(hdf5_path, "r")
        self.proprio = self._h5["proprio"][:].astype(np.float32)
        self.gt_action = self._h5["action"][:].astype(np.float32)
        self.length = int(self.proprio.shape[0])
        self.task_slug = str(self._h5.attrs.get("task_slug", ""))
        self.instruction = str(self._h5.attrs.get("instruction", ""))
        self._cursor = 0

    def open(self) -> None:
        logger.info(
            "[DRY-RUN] Replaying HDF5 episode: %s (frames=%d, task_slug='%s')",
            self.hdf5_path,
            self.length,
            self.task_slug,
        )

    def read_step(self) -> tuple[dict[str, np.ndarray], np.ndarray, np.ndarray] | None:
        if self._cursor >= self.length:
            return None
        idx = self._cursor
        frames = {
            cam: self._h5["observation"][cam]["rgb"][idx]
            for cam in self.camera_names
        }
        state = self.proprio[idx]
        gt = self.gt_action[idx]
        self._cursor += 1
        return frames, state, gt

    def close(self) -> None:
        self._h5.close()


class RollJEPAReBotPolicyRunner:
    """Loads Roll-JEPA checkpoint and runs fast GPU/CPU inference for 7D joint-space actions."""

    def __init__(
        self,
        checkpoint_path: Path,
        policy_config_path: Path,
        norm_stats_path: Path | None = None,
        device_str: str | None = None,
    ) -> None:
        self.checkpoint_path = checkpoint_path
        self.policy_config = OmegaConf.load(policy_config_path)

        resolved_stats = (
            resolve_repo_path(norm_stats_path)
            if norm_stats_path is not None
            else resolve_repo_path(self.policy_config.dataset.norm_stats_path)
        )
        if not resolved_stats.is_file():
            raise FileNotFoundError(f"Normalization stats JSON not found: {resolved_stats}")

        if device_str:
            self.device = torch.device(device_str)
        else:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.use_bf16 = self.device.type == "cuda" and torch.cuda.is_bf16_supported()

        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        validate_proprio_mode(self.policy_config, checkpoint)
        self.task_names: list[str] = list(checkpoint["task_names"])

        self.model = create_jepa_model(self.policy_config, self.task_names, str(resolved_stats))
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.model.to(device=self.device, dtype=torch.float32)
        self.model.eval()

        self.camera_names = tuple(self.policy_config.dataset.camera_names)
        self.image_size = (
            int(self.policy_config.dataset.image_size[0]),
            int(self.policy_config.dataset.image_size[1]),
        )
        self.action_chunk_size = int(self.policy_config.common.action_chunk_size)
        self.action_dim = int(self.policy_config.common.action_dim)
        if self.action_dim != 7:
            raise ValueError(f"Expected 7D ReBot B601 RS actions, got action_dim={self.action_dim}")

        logger.info(
            "Loaded Roll-JEPA policy from %s (device=%s, bf16=%s, cameras=%s, chunk=%d, tasks=%d)",
            checkpoint_path,
            self.device,
            self.use_bf16,
            self.camera_names,
            self.action_chunk_size,
            len(self.task_names),
        )

    def predict_chunk_deg(
        self,
        rgb_frames: Mapping[str, np.ndarray],
        joint_state_deg: np.ndarray,
        task_id: int,
    ) -> tuple[np.ndarray, float]:
        """Run one forward pass and return (chunk_deg [T, 7], latency_ms)."""
        t0 = time.perf_counter()

        chw_images = []
        for cam in self.camera_names:
            resized = resize_rgb_inter_area(rgb_frames[cam], self.image_size)
            chw_images.append(np.ascontiguousarray(resized.transpose(2, 0, 1)))
        pixel_values = (
            torch.from_numpy(np.stack(chw_images, axis=0))
            .unsqueeze(0)
            .to(device=self.device, non_blocking=True)
        )

        state_tensor = None
        if self.model.use_proprio:
            state_tensor = (
                torch.from_numpy(np.asarray(joint_state_deg, dtype=np.float32).reshape(1, 1, 7))
                .to(device=self.device, non_blocking=True)
            )
        task_ids = torch.tensor([task_id], dtype=torch.long, device=self.device)

        with torch.no_grad(), torch.amp.autocast(
            "cuda", dtype=torch.bfloat16, enabled=self.use_bf16
        ):
            prediction = self.model(pixel_values, state_tensor, task_ids)
            actions_deg = self.model.denormalize_action(prediction["action"])[0].float().cpu().numpy()

        if self.device.type == "cuda":
            torch.cuda.synchronize()
        latency_ms = (time.perf_counter() - t0) * 1000.0
        return actions_deg.astype(np.float32), latency_ms


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Seeed Studio ReBot B601 RS 25Hz Real-Robot Inference (Roll-JEPA)."
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        required=True,
        help="Path to trained Roll-JEPA checkpoint_epoch_*.pt",
    )
    parser.add_argument(
        "--deploy_config",
        type=Path,
        default=DEPLOY_DIR / "config_rebot_rs.yaml",
        help="Path to ReBot RS deployment YAML config.",
    )
    parser.add_argument(
        "--policy_config",
        type=Path,
        default=None,
        help="Path to training config_roll_jepa.yaml (auto-detected next to checkpoint if omitted).",
    )
    parser.add_argument(
        "--task_mapping",
        type=Path,
        default=None,
        help="Path to task_mapping.json for task ID / EN / ZH resolution.",
    )
    parser.add_argument(
        "--norm_stats",
        type=Path,
        default=None,
        help="Optional override for normalization stats JSON.",
    )
    parser.add_argument(
        "--task",
        type=str,
        default=None,
        help="Task ID (0~19), task_slug, English instruction, or Chinese instruction.",
    )
    parser.add_argument(
        "--dry_run",
        action="store_true",
        help="Run without physical CAN robot hardware (uses MockReBotRSInterface).",
    )
    parser.add_argument(
        "--replay_hdf5",
        type=Path,
        default=None,
        help="Optional HDF5 episode to replay during --dry_run (also computes prediction MAE).",
    )
    parser.add_argument(
        "--max_steps",
        type=int,
        default=0,
        help="Max control steps to execute (0 = run until max_episode_s, EOF, or Ctrl+C).",
    )
    parser.add_argument(
        "--fps",
        type=float,
        default=None,
        help="Override control loop frequency in Hz (default: 25Hz from config_rebot_rs.yaml).",
    )
    parser.add_argument(
        "--action_horizon",
        type=int,
        default=None,
        help="Override action_execution_horizon (default: 8).",
    )
    parser.add_argument(
        "--temporal_ensemble_alpha",
        type=float,
        default=None,
        help="Override temporal_ensemble_alpha (0.0 disables ensembling; >0 enables smoothing).",
    )
    parser.add_argument(
        "--skip_move_to_initial",
        action="store_true",
        help="Skip moving to initial_q_rad before starting closed-loop inference.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="PyTorch device override (e.g. 'cuda', 'cuda:0', 'cpu').",
    )
    parser.add_argument(
        "--log_interval",
        type=int,
        default=25,
        help="Log loop diagnostics every N steps (default: 25 = 1s at 25Hz).",
    )
    return parser


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    args = build_arg_parser().parse_args()

    deploy_cfg = OmegaConf.to_container(OmegaConf.load(args.deploy_config), resolve=True)
    assert isinstance(deploy_cfg, dict)

    # Resolve policy_config path (CLI -> checkpoint dir config_roll_jepa.yaml -> deploy defaults)
    ckpt_path = resolve_repo_path(args.checkpoint)
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    if args.policy_config is not None:
        policy_cfg_path = resolve_repo_path(args.policy_config)
    elif (ckpt_path.parent / "config_roll_jepa.yaml").is_file():
        policy_cfg_path = ckpt_path.parent / "config_roll_jepa.yaml"
    else:
        policy_cfg_path = resolve_repo_path(
            deploy_cfg.get("model_defaults", {}).get(
                "policy_config", "configs/rebot_b601_dual_roll_jepa.yaml"
            )
        )

    task_mapping_path = (
        resolve_repo_path(args.task_mapping)
        if args.task_mapping is not None
        else resolve_repo_path(
            deploy_cfg.get("model_defaults", {}).get(
                "task_mapping", "data/rebot_b601_rs_hdf5_224/task_mapping.json"
            )
        )
    )

    if args.replay_hdf5 is not None and not args.dry_run:
        raise ValueError("--replay_hdf5 is only supported together with --dry_run.")

    # Load Roll-JEPA policy
    policy = RollJEPAReBotPolicyRunner(
        checkpoint_path=ckpt_path,
        policy_config_path=policy_cfg_path,
        norm_stats_path=args.norm_stats,
        device_str=args.device,
    )

    # Initialize visual source (HDF5 replay / synthetic / live dual cameras)
    replay_source: HDF5ReplaySource | None = None
    camera_source: DualCameraCapture | SyntheticCameraSource | None = None
    if args.replay_hdf5 is not None:
        replay_source = HDF5ReplaySource(resolve_repo_path(args.replay_hdf5), policy.camera_names)
    elif args.dry_run:
        camera_source = SyntheticCameraSource(deploy_cfg.get("cameras", {}), policy.camera_names)
    else:
        camera_source = DualCameraCapture(deploy_cfg.get("cameras", {}), policy.camera_names)

    # Resolve task_id
    task_query = args.task
    if task_query is None:
        if replay_source is not None and replay_source.task_slug:
            task_query = replay_source.task_slug
        else:
            raise ValueError("Please specify --task (task_id 0~19, task_slug, EN or ZH name).")

    model_task_id, task_slug, task_instr = resolve_task_id(
        task_query=task_query,
        ckpt_task_names=policy.task_names,
        task_mapping_path=task_mapping_path if task_mapping_path.is_file() else None,
    )
    logger.info("Resolved task: id=%d | slug='%s' | instruction='%s'", model_task_id, task_slug, task_instr)

    # Control parameters
    control_cfg = deploy_cfg.get("control", {})
    safety_cfg = deploy_cfg.get("safety", {})
    fps = float(args.fps if args.fps is not None else control_cfg.get("fps", 25.0))
    dt_target = 1.0 / max(fps, 1.0)
    horizon = int(
        args.action_horizon
        if args.action_horizon is not None
        else control_cfg.get("action_execution_horizon", 8)
    )
    alpha = float(
        args.temporal_ensemble_alpha
        if args.temporal_ensemble_alpha is not None
        else control_cfg.get("temporal_ensemble_alpha", 0.0)
    )
    max_episode_s = float(safety_cfg.get("max_episode_s", 300.0))
    max_steps = args.max_steps if args.max_steps > 0 else int(max_episode_s * fps)

    if bool(control_cfg.get("binarize_gripper", False)):
        raise ValueError("Gripper binarization MUST remain false for ReBot B601 RS (0~310.12 deg).")

    chunk_ctrl = ActionChunkController(
        chunk_size=policy.action_chunk_size,
        execution_horizon=horizon,
        temporal_ensemble_alpha=alpha,
    )
    robot = create_robot_interface(deploy_cfg, dry_run=args.dry_run)

    # Graceful shutdown on SIGINT / SIGTERM
    stop_requested = False

    def _handle_signal(signum: int, _frame: Any) -> None:
        nonlocal stop_requested
        logger.warning("Received signal %d; initiating safe stop...", signum)
        stop_requested = True

    signal.signal(signal.SIGINT, _handle_signal)
    signal.signal(signal.SIGTERM, _handle_signal)

    infer_latencies_ms: list[float] = []
    loop_periods_ms: list[float] = []
    delta_clamp_count = 0
    limit_clamp_count = 0
    replay_abs_errors: list[np.ndarray] = []

    try:
        robot.connect()
        if replay_source is not None:
            replay_source.open()
        elif camera_source is not None:
            camera_source.open()

        if not args.dry_run and not args.skip_move_to_initial:
            if not robot.move_to_initial_pose():
                raise RuntimeError("Failed to reach initial pose safely; aborting rollout.")

        logger.info(
            "Starting %s closed-loop rollout: fps=%.1fHz, horizon=%d, temporal_ensemble_alpha=%.3f, max_steps=%d",
            "DRY-RUN" if args.dry_run else "REAL-ROBOT",
            fps,
            horizon,
            alpha,
            max_steps,
        )

        prev_tick = time.perf_counter()
        step_idx = 0
        while not stop_requested and step_idx < max_steps:
            tick_start = time.perf_counter()

            gt_action: np.ndarray | None = None
            if replay_source is not None:
                step_data = replay_source.read_step()
                if step_data is None:
                    logger.info("Reached end of HDF5 replay episode (%d frames).", replay_source.length)
                    break
                rgb_frames, state_deg, gt_action = step_data
                if isinstance(robot, MockReBotRSInterface):
                    robot.set_simulated_state_deg(state_deg)
            else:
                assert camera_source is not None
                rgb_frames = camera_source.read_rgb_frames()
                state_deg = robot.get_joint_positions_deg()

            if chunk_ctrl.needs_inference():
                pred_chunk_deg, latency_ms = policy.predict_chunk_deg(
                    rgb_frames=rgb_frames,
                    joint_state_deg=state_deg,
                    task_id=model_task_id,
                )
                infer_latencies_ms.append(latency_ms)
                chunk_ctrl.push_chunk(step_idx, pred_chunk_deg)

            target_deg = chunk_ctrl.pop_action(step_idx)
            report = robot.send_joint_target_deg(target_deg, current_state_deg=state_deg)

            if np.any(report.delta_clamped_mask):
                delta_clamp_count += 1
            if np.any(report.limit_clamped_mask):
                limit_clamp_count += 1
            if gt_action is not None:
                replay_abs_errors.append(np.abs(report.raw_target_deg - gt_action))

            step_idx += 1

            # Periodic diagnostics
            if args.log_interval > 0 and step_idx % args.log_interval == 0:
                recent_lat = infer_latencies_ms[-1] if infer_latencies_ms else 0.0
                logger.info(
                    "Step %4d | infer=%.1fms | gripper=%.1f deg | delta_clamps=%d | limit_clamps=%d",
                    step_idx,
                    recent_lat,
                    float(report.clamped_target_deg[6]),
                    delta_clamp_count,
                    limit_clamp_count,
                )

            # Enforce 25Hz pacing (skip sleeping during fast HDF5 offline replay)
            if replay_source is None:
                elapsed = time.perf_counter() - tick_start
                sleep_s = dt_target - elapsed
                if sleep_s > 0.0:
                    time.sleep(sleep_s)

            now = time.perf_counter()
            loop_periods_ms.append((now - prev_tick) * 1000.0)
            prev_tick = now

    except Exception as exc:
        logger.exception("Unhandled error in inference loop: %s", exc)
        robot.emergency_stop(reason=f"Exception in inference loop: {exc}")
        raise
    finally:
        if replay_source is not None:
            replay_source.close()
        if camera_source is not None:
            camera_source.close()
        robot.disconnect()

    # Final summary
    logger.info("=" * 68)
    logger.info("Rollout Summary (%s)", "DRY-RUN" if args.dry_run else "REAL-ROBOT")
    logger.info("  Task: %d (%s)", model_task_id, task_slug)
    logger.info("  Executed steps: %d", len(loop_periods_ms))
    if infer_latencies_ms:
        lat_arr = np.asarray(infer_latencies_ms, dtype=np.float64)
        logger.info(
            "  Inference latency (N=%d): mean=%.2f ms | p95=%.2f ms | max=%.2f ms",
            len(lat_arr),
            float(np.mean(lat_arr)),
            float(np.percentile(lat_arr, 95)),
            float(np.max(lat_arr)),
        )
    if loop_periods_ms:
        per_arr = np.asarray(loop_periods_ms, dtype=np.float64)
        mean_hz = 1000.0 / max(float(np.mean(per_arr)), 1e-6)
        logger.info("  Loop period: mean=%.2f ms (%.1f Hz)", float(np.mean(per_arr)), mean_hz)
    logger.info(
        "  Safety clamps triggered: delta_clamps=%d | joint_limit_clamps=%d",
        delta_clamp_count,
        limit_clamp_count,
    )
    if replay_abs_errors:
        err_mat = np.stack(replay_abs_errors, axis=0)  # (N, 7)
        per_joint_mae = np.mean(err_mat, axis=0)
        arm_mae = float(np.mean(per_joint_mae[:6]))
        grip_mae = float(per_joint_mae[6])
        logger.info(
            "  HDF5 Replay Open-Loop MAE: arm6=%.2f deg | gripper=%.2f deg",
            arm_mae,
            grip_mae,
        )
        for j_name, j_mae in zip(JOINT_NAMES, per_joint_mae):
            logger.info("    - %-14s: %.2f deg", j_name, float(j_mae))
    logger.info("=" * 68)


if __name__ == "__main__":
    main()
