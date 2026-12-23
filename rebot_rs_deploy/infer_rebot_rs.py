#!/usr/bin/env python3
"""Standalone 25Hz Real-Robot Inference & Safety Validation for Seeed Studio ReBot B601 RS (Roll-JEPA).

Progressive verification workflow:
  1) Offline self-test (no robot / no camera):
     .venv/bin/python rebot_rs_deploy/infer_rebot_rs.py \
       --mode selftest \
       --checkpoint results/exp02_recolor_20pairs/checkpoint_epoch_4_infer.pt \
       --task 0

  2) Dual-camera check (verifies MAIN vs WRIST assignment, FPS, and inter-camera skew):
     .venv/bin/python rebot_rs_deploy/infer_rebot_rs.py \
       --mode camera --seconds 5 --save_image logs/camera_check.jpg

  3) Read-only hardware preview (reads CAN feedback + cameras + runs policy & safety guard; NEVER enables motors):
     .venv/bin/python rebot_rs_deploy/infer_rebot_rs.py \
       --mode preview \
       --checkpoint results/exp02_recolor_20pairs/checkpoint_epoch_4_infer.pt \
       --task "将浅蓝色方块叠放到绿色方块上" --seconds 10

  4) Real CAN/MIT deployment:
     # 4a) Staging-only check (home -> initial_q -> 3s hold -> return_to_zero -> disable):
     .venv/bin/python rebot_rs_deploy/infer_rebot_rs.py --mode mit --initial_only --seconds 3

     # 4b) Conservative trial run (5 deg arm / 30 mm TCP / 5 mm/step caps):
     .venv/bin/python rebot_rs_deploy/infer_rebot_rs.py \
       --mode mit --trial \
       --checkpoint results/exp02_recolor_20pairs/checkpoint_epoch_4_infer.pt \
       --task "将浅蓝色方块叠放到绿色方块上"

     # 4c) Full closed-loop rollout (1st Ctrl+C = smooth return-to-zero; 2nd Ctrl+C = immediate disable):
     .venv/bin/python rebot_rs_deploy/infer_rebot_rs.py \
       --mode mit \
       --checkpoint results/exp02_recolor_20pairs/checkpoint_epoch_4_infer.pt \
       --task "将浅蓝色方块叠放到绿色方块上"
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
import logging
import queue
import re
import signal
import sys
import threading
import time
from collections import defaultdict, deque
from datetime import datetime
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
from safety_guard import HardwareFault, ReBotSafetyGuard, TargetLimit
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
    """Resolve user `--task` (integer ID, slug, English or Chinese instruction) to model task_id."""
    tasks_meta: list[dict[str, Any]] = []
    if task_mapping_path is not None and task_mapping_path.is_file():
        mapping = json.loads(task_mapping_path.read_text(encoding="utf-8"))
        tasks_meta = list(mapping.get("tasks", []))
    else:
        # Standalone fallback: derive human-readable instructions directly from checkpoint task_names
        tasks_meta = [
            {"task_id": idx, "task_slug": slug, "instruction": slug.replace("_", " ")}
            for idx, slug in enumerate(ckpt_task_names)
        ]

    slug_to_ckpt_id = {slug: idx for idx, slug in enumerate(ckpt_task_names)}
    slug_to_instr = {t["task_slug"]: t.get("instruction", t["task_slug"]) for t in tasks_meta}

    query_str = str(task_query).strip()

    # 1. Integer task_id (0..N-1)
    if re.fullmatch(r"\d+", query_str):
        req_id = int(query_str)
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
        if self.use_temporal_ensembling:
            for offset in range(min(self.chunk_size, len(chunk_deg))):
                self._ensemble_buffer[step_idx + offset].append((step_idx, chunk_deg[offset].copy()))
        else:
            self._queue.clear()
            for offset in range(min(self.execution_horizon, len(chunk_deg))):
                self._queue.append(chunk_deg[offset].copy())

    def pop_action(self, step_idx: int) -> np.ndarray:
        if not self.use_temporal_ensembling:
            if not self._queue:
                raise RuntimeError("Action queue is empty; call push_chunk() before pop_action().")
            return self._queue.popleft()

        candidates = self._ensemble_buffer.pop(step_idx, [])
        if not candidates:
            raise RuntimeError(f"No temporal ensemble predictions available for step {step_idx}.")
        weights = np.array(
            [np.exp(-self.alpha * (step_idx - pred_step)) for pred_step, _ in candidates],
            dtype=np.float64,
        )
        weights /= np.sum(weights)
        actions = np.stack([act for _, act in candidates], axis=0).astype(np.float64)
        return np.sum(actions * weights[:, None], axis=0).astype(np.float32)


class _CameraThread:
    """Dedicated V4L2 reader thread keeping only the latest decoded RGB frame."""

    def __init__(self, name: str, cfg: Mapping[str, Any]) -> None:
        self.name = name
        self.cfg = dict(cfg)
        self.device = self.cfg.get("device", "/dev/video4" if name == "main" else "/dev/video2")
        self._cap: cv2.VideoCapture | None = None
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._latest_rgb: np.ndarray | None = None
        self._latest_ts_ns: int = 0
        self._seq: int = 0
        self._error: Exception | None = None

    def open(self) -> None:
        cap = cv2.VideoCapture(self.device, cv2.CAP_V4L2)
        if not cap.isOpened():
            cap = cv2.VideoCapture(self.device)
        if not cap.isOpened():
            raise RuntimeError(f"Failed to open camera '{self.name}' at device={self.device}")

        fourcc = self.cfg.get("fourcc", "MJPG")
        if fourcc:
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*str(fourcc)))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, int(self.cfg.get("width", 640)))
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, int(self.cfg.get("height", 480)))
        cap.set(cv2.CAP_PROP_FPS, int(self.cfg.get("fps", 30)))
        if self.cfg.get("buffer_size") is not None:
            cap.set(cv2.CAP_PROP_BUFFERSIZE, int(self.cfg["buffer_size"]))
        self._cap = cap
        logger.info(
            "Opened camera '%s' (%s): %dx%d @ %dfps (req buf=%s, got buf=%s)",
            self.name,
            self.device,
            int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
            int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
            int(cap.get(cv2.CAP_PROP_FPS)),
            self.cfg.get("buffer_size"),
            int(cap.get(cv2.CAP_PROP_BUFFERSIZE)),
        )
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._loop, name=f"cam-{self.name}", daemon=True)
        self._thread.start()

    def _loop(self) -> None:
        assert self._cap is not None
        while not self._stop_event.is_set():
            ok, bgr = self._cap.read()
            ts_ns = time.monotonic_ns()
            if not ok or bgr is None:
                with self._lock:
                    self._error = RuntimeError(f"Camera '{self.name}' ({self.device}) read failed.")
                break
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            with self._lock:
                self._latest_rgb = rgb
                self._latest_ts_ns = ts_ns
                self._seq += 1

    def get_latest(self) -> tuple[np.ndarray | None, int, int, Exception | None]:
        with self._lock:
            return self._latest_rgb, self._latest_ts_ns, self._seq, self._error

    def close(self) -> None:
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=1.0)
            self._thread = None
        if self._cap is not None:
            self._cap.release()
            self._cap = None


class DualCameraCapture:
    """Threaded dual-camera capture with host timestamp skew & freshness checks."""

    def __init__(self, cameras_cfg: Mapping[str, Any], camera_names: tuple[str, ...]) -> None:
        self.camera_names = camera_names
        self.cameras_cfg = cameras_cfg
        self.max_age_ms = float(cameras_cfg.get("max_camera_age_ms", 60.0))
        self.max_skew_ms = float(cameras_cfg.get("max_camera_skew_ms", 25.0))
        self._readers: dict[str, _CameraThread] = {}
        self._last_seqs: dict[str, int] = {name: 0 for name in camera_names}

    def open(self) -> None:
        try:
            for name in self.camera_names:
                reader = _CameraThread(name, self.cameras_cfg.get(name, {}))
                reader.open()
                self._readers[name] = reader
            # Wait up to 3s for first frame from every camera
            deadline = time.monotonic() + 3.0
            while time.monotonic() < deadline:
                ready = True
                for name, reader in self._readers.items():
                    rgb, _, _, err = reader.get_latest()
                    if err is not None:
                        raise err
                    if rgb is None:
                        ready = False
                if ready:
                    return
                time.sleep(0.01)
            raise RuntimeError("Timed out waiting for initial frames from dual cameras.")
        except Exception:
            self.close()
            raise

    def read_synced_frames(
        self,
        *,
        timeout_s: float = 0.16,
        require_new: bool = True,
    ) -> tuple[dict[str, np.ndarray], int, float, float]:
        """Return (rgb_frames, oldest_ts_ns, skew_ms, age_ms)."""
        deadline = time.monotonic() + timeout_s
        while True:
            frames: dict[str, np.ndarray] = {}
            ts_list: list[int] = []
            all_fresh = True
            for name in self.camera_names:
                rgb, ts_ns, seq, err = self._readers[name].get_latest()
                if err is not None:
                    raise err
                if rgb is None or (require_new and seq <= self._last_seqs[name]):
                    all_fresh = False
                    break
                frames[name] = rgb
                ts_list.append(ts_ns)

            if all_fresh:
                now_ns = time.monotonic_ns()
                oldest_ns = min(ts_list)
                skew_ms = (max(ts_list) - oldest_ns) / 1e6
                age_ms = (now_ns - oldest_ns) / 1e6
                for name in self.camera_names:
                    _, _, seq, _ = self._readers[name].get_latest()
                    self._last_seqs[name] = seq
                return frames, oldest_ns, skew_ms, age_ms

            if time.monotonic() >= deadline:
                raise TimeoutError(f"Timed out waiting {timeout_s * 1000:.0f} ms for synced dual-camera frames.")
            time.sleep(0.002)

    def close(self) -> None:
        for reader in self._readers.values():
            reader.close()
        self._readers.clear()


class SyntheticCameraSource:
    """Generates deterministic 640x480 RGB test frames for selftest / --dry_run."""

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

    def read_synced_frames(
        self,
        *,
        timeout_s: float = 0.16,
        require_new: bool = True,
    ) -> tuple[dict[str, np.ndarray], int, float, float]:
        frames: dict[str, np.ndarray] = {}
        for idx, name in enumerate(self.camera_names):
            h, w, c = self.shapes[name]
            val = (self._step * 5 + idx * 60) % 255
            frames[name] = np.full((h, w, c), val, dtype=np.uint8)
        self._step += 1
        return frames, time.monotonic_ns(), 0.0, 0.0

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
        frames = {cam: self._h5["observation"][cam]["rgb"][idx] for cam in self.camera_names}
        state = self.proprio[idx]
        gt = self.gt_action[idx]
        self._cursor += 1
        return frames, state, gt

    def close(self) -> None:
        self._h5.close()


class RollJEPAReBotPolicyRunner:
    """Loads Roll-JEPA checkpoint (standalone without dataset dir) and runs 7D inference."""

    def __init__(
        self,
        checkpoint_path: Path,
        policy_config_path: Path,
        norm_stats_path: Path | None = None,
        device_str: str | None = None,
    ) -> None:
        self.checkpoint_path = checkpoint_path
        self.policy_config = OmegaConf.load(policy_config_path)

        # Standalone support: use external JSON if present, else restore norm stats from checkpoint buffers
        resolved_stats: Path | None = None
        if norm_stats_path is not None:
            resolved_stats = resolve_repo_path(norm_stats_path)
            if not resolved_stats.is_file():
                raise FileNotFoundError(f"Requested --norm_stats JSON not found: {resolved_stats}")
        else:
            cfg_stats = resolve_repo_path(self.policy_config.dataset.norm_stats_path)
            if cfg_stats.is_file():
                resolved_stats = cfg_stats

        if device_str:
            self.device = torch.device(device_str)
        else:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.use_bf16 = self.device.type == "cuda" and torch.cuda.is_bf16_supported()

        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        validate_proprio_mode(self.policy_config, checkpoint)
        self.task_names: list[str] = list(checkpoint["task_names"])

        self.model = create_jepa_model(
            self.policy_config,
            self.task_names,
            str(resolved_stats) if resolved_stats is not None else None,
        )
        self.model.load_state_dict(checkpoint["model_state_dict"])

        # Sanity-check that normalization buffers were populated properly
        if torch.any(self.model.action_max <= self.model.action_min):
            raise RuntimeError(
                "Invalid action normalization buffers (action_max <= action_min). "
                "Pass --norm_stats explicitly."
            )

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
            "Loaded Roll-JEPA policy from %s (device=%s, bf16=%s, stats=%s, cameras=%s, chunk=%d, tasks=%d)",
            checkpoint_path,
            self.device,
            self.use_bf16,
            str(resolved_stats) if resolved_stats is not None else "checkpoint-buffers",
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


def _make_session_dir(
    mode: str,
    log_root: Path,
    *,
    tag: str = "",
) -> Path:
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    folder = f"{ts}_{tag}" if tag else ts
    session_dir = log_root / mode / folder
    session_dir.mkdir(parents=True, exist_ok=True)
    return session_dir


def _append_session_csv(log_root: Path, row: Mapping[str, Any]) -> None:
    """Append one summary row to `<log_root>/sessions.csv` for quick experiment tracking."""
    csv_path = log_root / "sessions.csv"
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "timestamp",
        "mode",
        "model",
        "task_id",
        "task_slug",
        "steps",
        "zero_reason",
        "hold_frames",
        "infer_p50_ms",
        "video_path",
        "session_dir",
    ]
    write_header = not csv_path.exists()
    with csv_path.open("a", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if write_header:
            writer.writeheader()
        writer.writerow({k: row.get(k, "") for k in fieldnames})


class _AsyncDualVideoRecorder:
    """Non-blocking background MP4 writer for synchronized MAIN | WRIST recordings."""

    def __init__(self, out_path: Path, fps: float = 25.0) -> None:
        self.out_path = Path(out_path)
        self.fps = max(1.0, float(fps))
        self._queue: queue.Queue[np.ndarray | None] = queue.Queue(maxsize=64)
        self._thread: threading.Thread | None = None
        self._writer: cv2.VideoWriter | None = None
        self.frames_written = 0
        self.frames_dropped = 0

    def start(self) -> None:
        self.out_path.parent.mkdir(parents=True, exist_ok=True)
        self._thread = threading.Thread(target=self._run, name="video-rec", daemon=True)
        self._thread.start()

    def push_rgb(self, rgb_frame: np.ndarray) -> None:
        if self._thread is None:
            return
        try:
            self._queue.put_nowait(rgb_frame)
        except queue.Full:
            self.frames_dropped += 1

    def _run(self) -> None:
        while True:
            item = self._queue.get()
            if item is None:
                break
            bgr = cv2.cvtColor(item, cv2.COLOR_RGB2BGR)
            if self._writer is None:
                h, w = bgr.shape[:2]
                fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                self._writer = cv2.VideoWriter(str(self.out_path), fourcc, self.fps, (w, h))
            if self._writer.isOpened():
                self._writer.write(bgr)
                self.frames_written += 1
        if self._writer is not None:
            self._writer.release()
            self._writer = None

    def close(self) -> None:
        if self._thread is None:
            return
        try:
            self._queue.put(None, timeout=1.0)
        except queue.Full:
            pass
        self._thread.join(timeout=5.0)
        self._thread = None
        logger.info(
            "Saved dual-camera video: %s (frames=%d, dropped=%d)",
            self.out_path,
            self.frames_written,
            self.frames_dropped,
        )


def _resolve_policy_config(args: argparse.Namespace, deploy_cfg: dict[str, Any], ckpt_path: Path) -> Path:
    if args.policy_config is not None:
        return resolve_repo_path(args.policy_config)
    if (ckpt_path.parent / "config_roll_jepa.yaml").is_file():
        return ckpt_path.parent / "config_roll_jepa.yaml"
    return resolve_repo_path(
        deploy_cfg.get("model_defaults", {}).get(
            "policy_config", "configs/rebot_b601_dual_roll_jepa.yaml"
        )
    )


def _apply_cli_overrides(args: argparse.Namespace, deploy_cfg: dict[str, Any]) -> None:
    cams = deploy_cfg.setdefault("cameras", {})
    if args.main_camera:
        cams.setdefault("main", {})["device"] = args.main_camera
    if args.wrist_camera:
        cams.setdefault("wrist", {})["device"] = args.wrist_camera
    if args.no_require_calibration:
        deploy_cfg.setdefault("robot", {})["require_calibration"] = False


def run_selftest(args: argparse.Namespace, deploy_cfg: dict[str, Any]) -> None:
    """Mode 1: Offline self-test (URDF SHA-256, ReBotSafetyGuard unit checks, GPU inference speed)."""
    logger.info("=== [SELFTEST] 1/3 Verifying URDF SHA-256 & ReBotSafetyGuard ===")
    guard = ReBotSafetyGuard(deploy_cfg.get("safety", {}), deploy_cfg.get("robot", {}))
    if args.workspace is not None:
        guard.apply_workspace_override(args.workspace)
    logger.info("URDF verified (sha256=%s...)", guard.kinematics.sha256[:16])

    init_deg = np.r_[np.rad2deg(guard.initial_arm_rad), guard.gripper_open_deg]
    tcp_init = guard.check_pose_deg(init_deg, preparing=False, measured=False)
    logger.info("Initial pose FK TCP = %s m (within workspace OK)", np.round(tcp_init, 4).tolist())

    # Negative check 1: NaN rejected as TargetLimit
    try:
        guard.shape_policy_target_deg([float("nan")] * 7, init_deg, np.zeros(7), 0.04)
        raise AssertionError("NaN target was NOT rejected!")
    except TargetLimit:
        pass

    # Negative check 2: Gripper overshoot clipped independently without rejecting arm
    rep = guard.shape_policy_target_deg(
        np.r_[init_deg[:6], 350.0], init_deg, np.zeros(7), 0.04, anchor_deg=init_deg
    )
    assert rep.gripper_clipped and rep.clamped_target_deg[6] <= guard.gripper_open_deg + 1e-3

    # Negative check 3: Trial excursion cap blocks > 5 deg displacement
    trial_guard = ReBotSafetyGuard(deploy_cfg.get("safety", {}), deploy_cfg.get("robot", {}))
    trial_guard.enable_trial_mode(arm_excursion_deg=5.0, tcp_excursion_m=0.03, max_tcp_step_m=0.005)
    far_deg = init_deg.copy()
    far_deg[0] += 8.0
    try:
        trial_guard.check_pose_deg(far_deg, anchor_deg=init_deg)
        raise AssertionError("Trial excursion cap did NOT block 8 deg excursion!")
    except ValueError:
        pass
    logger.info("ReBotSafetyGuard negative & positive checks PASSED.")

    if args.checkpoint is None:
        logger.info("No --checkpoint passed; skipping model benchmark.")
        return

    logger.info("=== [SELFTEST] 2/3 Loading Roll-JEPA checkpoint (standalone) ===")
    ckpt_path = resolve_repo_path(args.checkpoint)
    policy_cfg_path = _resolve_policy_config(args, deploy_cfg, ckpt_path)
    policy = RollJEPAReBotPolicyRunner(
        checkpoint_path=ckpt_path,
        policy_config_path=policy_cfg_path,
        norm_stats_path=args.norm_stats,
        device_str=args.device,
    )
    task_id, task_slug, task_instr = resolve_task_id(args.task or "0", policy.task_names)
    logger.info("Task check OK: [%d] %s (%s)", task_id, task_slug, task_instr)

    logger.info("=== [SELFTEST] 3/3 Running 25-step synthetic 25Hz inference benchmark ===")
    cam_src = SyntheticCameraSource(deploy_cfg.get("cameras", {}), policy.camera_names)
    cam_src.open()
    latencies: list[float] = []
    # Warmup
    frames, _, _, _ = cam_src.read_synced_frames()
    policy.predict_chunk_deg(frames, init_deg.astype(np.float32), task_id)
    for _ in range(25):
        frames, _, _, _ = cam_src.read_synced_frames()
        chunk, lat = policy.predict_chunk_deg(frames, init_deg.astype(np.float32), task_id)
        latencies.append(lat)
        assert chunk.shape == (policy.action_chunk_size, 7) and np.all(np.isfinite(chunk))
    cam_src.close()

    arr = np.array(latencies)
    logger.info(
        "SELFTEST PASSED | device=%s | infer P50=%.2f ms, P95=%.2f ms, max=%.2f ms (25Hz budget=40.0 ms)",
        policy.device,
        float(np.percentile(arr, 50)),
        float(np.percentile(arr, 95)),
        float(np.max(arr)),
    )


def run_camera_check(args: argparse.Namespace, deploy_cfg: dict[str, Any]) -> None:
    """Mode 2: Dual-camera verification (MAIN vs WRIST view check, FPS, inter-camera skew)."""
    cam_names = ("main", "wrist")
    cams = DualCameraCapture(deploy_cfg.get("cameras", {}), cam_names)
    cams.open()
    skews: list[float] = []
    ages: list[float] = []
    duration_s = float(args.seconds if args.seconds is not None else 5.0)
    t0 = time.monotonic()
    last_frames: dict[str, np.ndarray] | None = None
    try:
        while time.monotonic() - t0 < duration_s:
            frames, _, skew_ms, age_ms = cams.read_synced_frames(timeout_s=0.5, require_new=True)
            skews.append(skew_ms)
            ages.append(age_ms)
            last_frames = frames
            if args.show:
                vis = _compose_dual_preview(frames, skew_ms)
                cv2.imshow("ReBot RS Dual Camera Check (press Q to close)", cv2.cvtColor(vis, cv2.COLOR_RGB2BGR))
                if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                    break
    finally:
        cams.close()
        if args.show:
            cv2.destroyAllWindows()

    elapsed = max(time.monotonic() - t0, 1e-6)
    fps = len(skews) / elapsed
    logger.info(
        "CAMERA CHECK DONE | pairs=%d | paired_fps=%.1f Hz | skew P50=%.1fms P95=%.1fms max=%.1fms",
        len(skews),
        fps,
        float(np.percentile(skews, 50)) if skews else 0.0,
        float(np.percentile(skews, 95)) if skews else 0.0,
        float(np.max(skews)) if skews else 0.0,
    )
    if last_frames is not None and args.save_image is not None:
        out_path = resolve_repo_path(args.save_image)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        vis = _compose_dual_preview(last_frames, skews[-1] if skews else 0.0)
        cv2.imwrite(str(out_path), cv2.cvtColor(vis, cv2.COLOR_RGB2BGR))
        logger.info("Saved labeled MAIN | WRIST snapshot to %s", out_path)


def _compose_dual_preview(
    frames: Mapping[str, np.ndarray],
    skew_ms: float,
    status_text: str = "",
) -> np.ndarray:
    main_img = frames["main"].copy()
    wrist_img = frames["wrist"].copy()
    cv2.putText(main_img, "MAIN", (16, 36), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2)
    if status_text:
        color = (255, 80, 80) if ("HOLD" in status_text or "BLOCKED" in status_text) else (0, 255, 0)
        cv2.putText(main_img, status_text, (16, 74), cv2.FONT_HERSHEY_SIMPLEX, 0.75, color, 2)
    cv2.putText(
        wrist_img,
        f"WRIST (skew={skew_ms:.1f}ms)",
        (16, 36),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.9,
        (0, 255, 255),
        2,
    )
    return np.concatenate([main_img, wrist_img], axis=1)


def run_preview(args: argparse.Namespace, deploy_cfg: dict[str, Any]) -> None:
    """Mode 3: Read-only hardware preview (CAN feedback + dual cameras + policy + safety guard; NO torque)."""
    if args.checkpoint is None:
        raise ValueError("--mode preview requires --checkpoint.")
    ckpt_path = resolve_repo_path(args.checkpoint)
    policy_cfg_path = _resolve_policy_config(args, deploy_cfg, ckpt_path)
    policy = RollJEPAReBotPolicyRunner(
        checkpoint_path=ckpt_path,
        policy_config_path=policy_cfg_path,
        norm_stats_path=args.norm_stats,
        device_str=args.device,
    )
    task_id, task_slug, task_instr = resolve_task_id(args.task or "0", policy.task_names)
    logger.info("PREVIEW task: [%d] %s (%s)", task_id, task_slug, task_instr)

    robot = create_robot_interface(deploy_cfg, dry_run=args.dry_run, read_only=True)
    if args.workspace is not None:
        robot.safety_guard.apply_workspace_override(args.workspace)
    if args.trial:
        td = deploy_cfg.get("safety", {}).get("trial_defaults", {})
        robot.safety_guard.enable_trial_mode(
            arm_excursion_deg=float(td.get("arm_excursion_deg", 5.0)),
            tcp_excursion_m=float(td.get("tcp_excursion_m", 0.03)),
            max_tcp_step_m=float(td.get("max_tcp_step_m", 0.005)),
        )

    cams: DualCameraCapture | SyntheticCameraSource = (
        SyntheticCameraSource(deploy_cfg.get("cameras", {}), policy.camera_names)
        if args.dry_run
        else DualCameraCapture(deploy_cfg.get("cameras", {}), policy.camera_names)
    )
    model_tag = f"{ckpt_path.parent.name}_task{task_id:02d}"
    session_dir = _make_session_dir("preview", Path(args.log_dir), tag=model_tag)
    pred_log_f = (session_dir / "predictions.jsonl").open("w", encoding="utf-8")
    recorder: _AsyncDualVideoRecorder | None = None
    if not args.no_record_video and not args.dry_run:
        recorder = _AsyncDualVideoRecorder(session_dir / "dual_cam.mp4", fps=25.0)
        recorder.start()

    duration_s = float(args.seconds if args.seconds is not None else 10.0)
    blocked_count = 0
    step = 0
    try:
        robot.connect()
        cams.open()
        t0 = time.monotonic()
        first_q = robot.get_feedback_sample(preparing=False, validate_limits=False).positions_deg
        robot.set_policy_anchor_deg(first_q)
        logger.info("Initial measured q_deg (read-only): %s", np.round(first_q, 2).tolist())

        while time.monotonic() - t0 < duration_s:
            frames, oldest_cam_ns, cam_skew_ms, cam_age_ms = cams.read_synced_frames(timeout_s=0.3)
            fb = robot.get_feedback_sample(preparing=False, validate_limits=False)
            fb_skew_ms = abs(fb.midpoint_ns - oldest_cam_ns) / 1e6
            chunk_deg, infer_ms = policy.predict_chunk_deg(frames, fb.positions_deg, task_id)
            raw_target = chunk_deg[0]

            block_reason: str | None = None
            shaped_deg = None
            try:
                rep = robot.safety_guard.shape_policy_target_deg(
                    raw_target,
                    fb.positions_deg,
                    np.zeros(7),
                    0.04,
                    anchor_deg=robot.policy_anchor_deg,
                )
                shaped_deg = rep.clamped_target_deg.tolist()
            except TargetLimit as exc:
                block_reason = str(exc)
                blocked_count += 1

            pred_log_f.write(
                json.dumps(
                    {
                        "step": step,
                        "measured_deg": np.round(fb.positions_deg, 3).tolist(),
                        "raw_target_deg": np.round(raw_target, 3).tolist(),
                        "shaped_deg": None if shaped_deg is None else [round(v, 3) for v in shaped_deg],
                        "blocked": block_reason,
                        "infer_ms": round(infer_ms, 2),
                        "can_span_ms": round(fb.span_ms, 2),
                        "cam_skew_ms": round(cam_skew_ms, 2),
                        "fb_skew_ms": round(fb_skew_ms, 2),
                        "t_mos_max_c": fb.t_mos_max_c,
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )

            if step % max(1, args.log_interval) == 0:
                logger.info(
                    "[PREVIEW %3d] infer=%.1fms can=%.1fms cam_skew=%.1fms fb_skew=%.1fms | "
                    "q7=%.1f->%.1f deg | %s",
                    step,
                    infer_ms,
                    fb.span_ms,
                    cam_skew_ms,
                    fb_skew_ms,
                    float(fb.positions_deg[6]),
                    float(raw_target[6]),
                    f"BLOCKED: {block_reason}" if block_reason else "OK",
                )
            vis: np.ndarray | None = None
            if args.show or recorder is not None:
                st = "BLOCKED" if block_reason else f"PREVIEW step={step} g={fb.positions_deg[6]:.0f}"
                vis = _compose_dual_preview(frames, cam_skew_ms, status_text=st)
                if recorder is not None:
                    recorder.push_rgb(vis)
            if args.show and vis is not None:
                cv2.imshow("ReBot RS Dual Camera (Q=return-to-zero)", cv2.cvtColor(vis, cv2.COLOR_RGB2BGR))
                if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                    break
            step += 1
            time.sleep(0.04)
    finally:
        pred_log_f.close()
        if recorder is not None:
            recorder.close()
        cams.close()
        if args.show:
            cv2.destroyAllWindows()
        robot.disconnect(return_to_zero=False)
        logger.info("PREVIEW DONE | steps=%d | blocked=%d | log=%s", step, blocked_count, session_dir)


def run_mit_or_dry_run(args: argparse.Namespace, deploy_cfg: dict[str, Any]) -> None:
    """Mode 4: Real CAN/MIT closed-loop rollout (or --dry_run / --replay_hdf5)."""
    robot = create_robot_interface(deploy_cfg, dry_run=args.dry_run, read_only=False)
    if args.workspace is not None:
        robot.safety_guard.apply_workspace_override(args.workspace)
    if args.trial:
        td = deploy_cfg.get("safety", {}).get("trial_defaults", {})
        robot.safety_guard.enable_trial_mode(
            arm_excursion_deg=float(td.get("arm_excursion_deg", 5.0)),
            tcp_excursion_m=float(td.get("tcp_excursion_m", 0.03)),
            max_tcp_step_m=float(td.get("max_tcp_step_m", 0.005)),
        )
        logger.info(
            "TRIAL MODE ACTIVE: arm_excursion<=%.1f deg, tcp_excursion<=%.1f mm, tcp_step<=%.1f mm",
            robot.safety_guard.trial_max_arm_excursion_deg,
            robot.safety_guard.trial_max_tcp_excursion_m * 1000.0,
            robot.safety_guard.max_tcp_step_m * 1000.0,
        )

    # Two-stage Ctrl+C handler: 1st = graceful return-to-zero; 2nd = immediate torque disable
    interrupt_count = 0
    immediate_disable = False

    def _handle_signal(signum: int, _frame: Any) -> None:
        nonlocal interrupt_count, immediate_disable
        if signum == signal.SIGTERM:
            immediate_disable = True
            logger.critical("Received SIGTERM; requesting IMMEDIATE torque disable!")
            return
        interrupt_count += 1
        if interrupt_count == 1:
            logger.warning(
                "Received Ctrl+C (1/2): initiating smooth return-to-zero -> disable. "
                "Press Ctrl+C again to abort return and immediately disable torque."
            )
        else:
            immediate_disable = True
            logger.critical("Received Ctrl+C (2/2): aborting return-to-zero and DISABLING torque immediately!")

    signal.signal(signal.SIGINT, _handle_signal)
    signal.signal(signal.SIGTERM, _handle_signal)

    # Initial-only staging verification (no cameras, no policy model)
    if args.initial_only:
        hold_s = float(args.seconds if args.seconds is not None else 3.0)
        try:
            robot.connect()
            ok = robot.stage_for_policy(
                skip_move_to_initial=False,
                should_stop=lambda: interrupt_count >= 1 or immediate_disable,
            )
            if ok:
                logger.info("INITIAL-ONLY: holding initial pose for %.1fs...", hold_s)
                end_t = time.monotonic() + hold_s
                while time.monotonic() < end_t and interrupt_count == 0 and not immediate_disable:
                    robot.get_feedback_sample(preparing=False)
                    robot.hold_current_pose()
                    time.sleep(0.02)
        finally:
            robot.disconnect(
                return_to_zero=not immediate_disable,
                should_stop=lambda: immediate_disable,
            )
        return

    if args.checkpoint is None:
        raise ValueError("--checkpoint is required unless --initial_only is set.")
    ckpt_path = resolve_repo_path(args.checkpoint)
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")
    policy_cfg_path = _resolve_policy_config(args, deploy_cfg, ckpt_path)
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

    policy = RollJEPAReBotPolicyRunner(
        checkpoint_path=ckpt_path,
        policy_config_path=policy_cfg_path,
        norm_stats_path=args.norm_stats,
        device_str=args.device,
    )

    replay_source: HDF5ReplaySource | None = None
    camera_source: DualCameraCapture | SyntheticCameraSource | None = None
    if args.replay_hdf5 is not None:
        replay_source = HDF5ReplaySource(resolve_repo_path(args.replay_hdf5), policy.camera_names)
    elif args.dry_run:
        camera_source = SyntheticCameraSource(deploy_cfg.get("cameras", {}), policy.camera_names)
    else:
        camera_source = DualCameraCapture(deploy_cfg.get("cameras", {}), policy.camera_names)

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

    control_cfg = deploy_cfg.get("control", {})
    safety_cfg = deploy_cfg.get("safety", {})
    cams_cfg = deploy_cfg.get("cameras", {})
    if bool(control_cfg.get("binarize_gripper", False)):
        raise ValueError("Gripper binarization MUST remain false for ReBot B601 RS (0~310.12 deg).")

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
    max_episode_s = float(args.seconds if args.seconds is not None else safety_cfg.get("max_episode_s", 300.0))
    max_steps = args.max_steps if args.max_steps > 0 else int(max_episode_s * fps)

    max_cam_skew_ms = float(cams_cfg.get("max_camera_skew_ms", 45.0))
    max_fb_skew_ms = float(cams_cfg.get("max_feedback_skew_ms", 60.0))
    max_cam_age_ms = float(cams_cfg.get("max_camera_age_ms", 80.0))
    pred_timeout_ms = float(cams_cfg.get("prediction_timeout_ms", 160.0))

    chunk_ctrl = ActionChunkController(
        chunk_size=policy.action_chunk_size,
        execution_horizon=horizon,
        temporal_ensemble_alpha=alpha,
    )

    model_tag = f"{ckpt_path.parent.name}_task{model_task_id:02d}"
    session_dir = _make_session_dir("dry_run" if args.dry_run else "mit", Path(args.log_dir), tag=model_tag)
    video_path = session_dir / "dual_cam.mp4"
    recorder: _AsyncDualVideoRecorder | None = None
    if not args.no_record_video and replay_source is None:
        recorder = _AsyncDualVideoRecorder(video_path, fps=fps)
        recorder.start()

    (session_dir / "meta.json").write_text(
        json.dumps(
            {
                "mode": "dry_run" if args.dry_run else "mit",
                "model": ckpt_path.parent.name,
                "checkpoint": str(ckpt_path),
                "task_id": model_task_id,
                "task_slug": task_slug,
                "task_instruction": task_instr,
                "fps": fps,
                "horizon": horizon,
                "temporal_ensemble_alpha": alpha,
                "trial": bool(args.trial),
                "urdf_sha256": robot.safety_guard.kinematics.sha256,
                "video_path": str(video_path) if recorder is not None else None,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    pred_log_f = (session_dir / "predictions.jsonl").open("w", encoding="utf-8")

    infer_latencies_ms: list[float] = []
    delta_clamp_count = 0
    limit_clamp_count = 0
    hold_frames = 0
    replay_abs_errors: list[np.ndarray] = []
    zero_reason = "completed"
    step_idx = 0

    gc_was_enabled = gc.isenabled()
    try:
        robot.connect()
        if replay_source is not None:
            replay_source.open()
        elif camera_source is not None:
            camera_source.open()
            # Pre-loop GPU/CUDA warmup BEFORE enabling motors so step-0 never hits prediction_timeout_ms
            warm_frames, _, _, _ = camera_source.read_synced_frames(timeout_s=1.0, require_new=False)
            _, warm_ms = policy.predict_chunk_deg(
                rgb_frames=warm_frames,
                joint_state_deg=robot.initial_pose_deg,
                task_id=model_task_id,
            )
            logger.info("Policy GPU warmup complete (%.1f ms).", warm_ms)

        if not args.dry_run:
            staged = robot.stage_for_policy(
                skip_move_to_initial=args.skip_move_to_initial,
                should_stop=lambda: interrupt_count >= 1 or immediate_disable,
            )
            if not staged:
                zero_reason = "startup_cancelled"
                return
        else:
            robot.stage_for_policy(skip_move_to_initial=True)

        logger.info(
            "Starting %s closed-loop rollout: fps=%.1fHz, horizon=%d, alpha=%.3f, max_steps=%d, log=%s",
            "DRY-RUN" if args.dry_run else "REAL-ROBOT MIT",
            fps,
            horizon,
            alpha,
            max_steps,
            session_dir,
        )

        # Defer cyclic GC during active MIT loop to prevent latency spikes
        if not args.dry_run:
            gc.disable()

        prev_tick = time.perf_counter()
        last_show_s = 0.0
        consecutive_sync_faults = 0
        max_consecutive_sync_faults = 5
        while interrupt_count == 0 and not immediate_disable and step_idx < max_steps:
            tick_start = time.perf_counter()
            dt_actual = max(1e-3, min(tick_start - prev_tick, 0.05))
            prev_tick = tick_start

            gt_action: np.ndarray | None = None
            cam_skew_ms = 0.0
            fb_skew_ms = 0.0
            cam_age_ms = 0.0

            if replay_source is not None:
                step_data = replay_source.read_step()
                if step_data is None:
                    logger.info("Reached end of HDF5 replay episode (%d frames).", replay_source.length)
                    break
                rgb_frames, state_deg, gt_action = step_data
                if isinstance(robot, MockReBotRSInterface):
                    robot.set_simulated_state_deg(state_deg)
                fb = robot.get_feedback_sample(preparing=False, validate_limits=False)
            else:
                assert camera_source is not None
                fb = robot.get_feedback_sample(preparing=False, validate_limits=not args.dry_run)
                state_deg = fb.positions_deg

                # If already latched in MIT HOLD, keep holding & checking telemetry (no auto-recovery)
                if robot.mit_hold_active:
                    robot.hold_current_pose()
                    hold_frames += 1
                    step_idx += 1
                    if args.show:
                        if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                            interrupt_count = max(interrupt_count, 1)
                    if args.log_interval > 0 and step_idx % args.log_interval == 0:
                        logger.warning(
                            "Step %4d | MIT HOLD (%s) — press Ctrl+C to smoothly return to zero.",
                            step_idx,
                            robot.mit_hold_reason,
                        )
                    time.sleep(max(0.0, dt_target - (time.perf_counter() - tick_start)))
                    continue

                try:
                    rgb_frames, oldest_cam_ns, cam_skew_ms, cam_age_ms = camera_source.read_synced_frames(
                        timeout_s=pred_timeout_ms / 1000.0,
                        require_new=not args.dry_run,
                    )
                except (TimeoutError, RuntimeError) as exc:
                    consecutive_sync_faults += 1
                    robot.hold_current_pose()
                    hold_frames += 1
                    if consecutive_sync_faults >= max_consecutive_sync_faults:
                        robot.enter_mit_hold(f"Persistent camera timeout/error: {exc}")
                    else:
                        logger.warning(
                            "Transient camera timeout (%d/%d): %s — holding pose for 1 tick.",
                            consecutive_sync_faults,
                            max_consecutive_sync_faults,
                            exc,
                        )
                    time.sleep(max(0.0, dt_target - (time.perf_counter() - tick_start)))
                    continue

                fb_skew_ms = abs(fb.midpoint_ns - oldest_cam_ns) / 1e6

                if not args.dry_run:
                    if cam_skew_ms > max_cam_skew_ms or cam_age_ms > max_cam_age_ms or fb_skew_ms > max_fb_skew_ms:
                        consecutive_sync_faults += 1
                        robot.hold_current_pose()
                        hold_frames += 1
                        if consecutive_sync_faults >= max_consecutive_sync_faults:
                            robot.enter_mit_hold(
                                f"Persistent sync/freshness violation "
                                f"(cam_skew={cam_skew_ms:.1f}ms, cam_age={cam_age_ms:.1f}ms, fb_skew={fb_skew_ms:.1f}ms)"
                            )
                        else:
                            logger.warning(
                                "Transient sync jitter (%d/%d: cam_skew=%.1fms, cam_age=%.1fms, fb_skew=%.1fms) — holding 1 tick.",
                                consecutive_sync_faults,
                                max_consecutive_sync_faults,
                                cam_skew_ms,
                                cam_age_ms,
                                fb_skew_ms,
                            )
                        time.sleep(max(0.0, dt_target - (time.perf_counter() - tick_start)))
                        continue
                consecutive_sync_faults = 0

            if chunk_ctrl.needs_inference():
                pred_chunk_deg, latency_ms = policy.predict_chunk_deg(
                    rgb_frames=rgb_frames,
                    joint_state_deg=state_deg,
                    task_id=model_task_id,
                )
                infer_latencies_ms.append(latency_ms)
                if not args.dry_run and latency_ms > pred_timeout_ms:
                    robot.enter_mit_hold(
                        f"Inference latency {latency_ms:.1f} ms exceeded {pred_timeout_ms:.1f} ms"
                    )
                    hold_frames += 1
                    continue
                chunk_ctrl.push_chunk(step_idx, pred_chunk_deg)

            target_deg = chunk_ctrl.pop_action(step_idx)
            report, block_reason = robot.send_policy_target_deg(
                target_deg, current_state_deg=state_deg, dt_s=dt_actual
            )

            if report is None:
                hold_frames += 1
            else:
                if np.any(report.delta_clamped_mask):
                    delta_clamp_count += 1
                if np.any(report.limit_clamped_mask):
                    limit_clamp_count += 1
                if gt_action is not None:
                    replay_abs_errors.append(np.abs(report.raw_target_deg - gt_action))

            pred_log_f.write(
                json.dumps(
                    {
                        "step": step_idx,
                        "measured_deg": np.round(state_deg, 3).tolist(),
                        "raw_target_deg": np.round(target_deg, 3).tolist(),
                        "sent_deg": None if report is None else np.round(report.clamped_target_deg, 3).tolist(),
                        "blocked": block_reason,
                        "cam_skew_ms": round(cam_skew_ms, 2),
                        "fb_skew_ms": round(fb_skew_ms, 2),
                        "can_span_ms": round(fb.span_ms, 2),
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )

            step_idx += 1
            if args.log_interval > 0 and step_idx % args.log_interval == 0:
                recent_lat = infer_latencies_ms[-1] if infer_latencies_ms else 0.0
                meas_r = [round(float(x), 1) for x in state_deg]
                pred_r = [round(float(x), 1) for x in target_deg]
                sent_r = (
                    [round(float(x), 1) for x in report.clamped_target_deg]
                    if report is not None
                    else meas_r
                )
                tcp_str = (
                    f"[{report.tcp_m[0]*1000:.0f},{report.tcp_m[1]*1000:.0f},{report.tcp_m[2]*1000:.0f}]mm"
                    if report is not None and report.tcp_m is not None
                    else "n/a"
                )
                arm_diff = float(np.max(np.abs(target_deg[:6] - state_deg[:6])))
                logger.info(
                    "Step %4d | infer=%4.1fms | tcp=%s | max_arm_diff=%4.1f° | hold=%d\n"
                    "  meas=%s\n"
                    "  pred=%s\n"
                    "  sent=%s",
                    step_idx,
                    recent_lat,
                    tcp_str,
                    arm_diff,
                    hold_frames,
                    meas_r,
                    pred_r,
                    sent_r,
                )

            if (args.show or recorder is not None) and rgb_frames is not None:
                now_show_s = time.monotonic()
                need_vis = (recorder is not None) or (now_show_s - last_show_s >= 0.08) or robot.mit_hold_active
                if need_vis:
                    tcp_txt = (
                        f" z={report.tcp_m[2]*1000:.0f}mm"
                        if report is not None and report.tcp_m is not None
                        else ""
                    )
                    st = (
                        "MIT HOLD (Ctrl+C/Q -> zero)"
                        if robot.mit_hold_active
                        else f"MIT s={step_idx} g={state_deg[6]:.0f}{tcp_txt}"
                    )
                    vis = _compose_dual_preview(rgb_frames, cam_skew_ms, status_text=st)
                    if recorder is not None:
                        recorder.push_rgb(vis)
                    if args.show and (now_show_s - last_show_s >= 0.08 or robot.mit_hold_active):
                        cv2.imshow("ReBot RS Dual Camera (Q=return-to-zero)", cv2.cvtColor(vis, cv2.COLOR_RGB2BGR))
                        key = cv2.waitKey(1) & 0xFF
                        if key in (ord("q"), 27):
                            logger.warning("Pressed Q/Esc in preview window: initiating smooth return-to-zero...")
                            interrupt_count = max(interrupt_count, 1)
                        last_show_s = now_show_s

            if replay_source is None:
                sleep_s = dt_target - (time.perf_counter() - tick_start)
                if sleep_s > 0.0:
                    time.sleep(sleep_s)

        if interrupt_count >= 1:
            zero_reason = "ctrl_c"
    except HardwareFault as exc:
        logger.critical("HARDWARE FAULT during rollout (E-STOP active): %s", exc)
        zero_reason = f"hardware_fault: {exc}"
    finally:
        if gc_was_enabled:
            gc.enable()
        pred_log_f.close()
        if recorder is not None:
            recorder.close()
        if replay_source is not None:
            replay_source.close()
        if camera_source is not None:
            camera_source.close()
        if args.show:
            cv2.destroyAllWindows()

        robot.disconnect(
            return_to_zero=not immediate_disable and not robot.estop_active,
            should_stop=lambda: immediate_disable,
        )

        summary: dict[str, Any] = {
            "steps": step_idx,
            "zero_reason": zero_reason,
            "estop_active": robot.estop_active,
            "mit_hold_active": robot.mit_hold_active,
            "mit_hold_reason": robot.mit_hold_reason,
            "hold_frames": hold_frames,
            "delta_clamp_count": delta_clamp_count,
            "limit_clamp_count": limit_clamp_count,
            "infer_p50_ms": float(np.percentile(infer_latencies_ms, 50)) if infer_latencies_ms else None,
            "infer_p95_ms": float(np.percentile(infer_latencies_ms, 95)) if infer_latencies_ms else None,
        }
        if replay_abs_errors:
            err_mat = np.stack(replay_abs_errors, axis=0)
            summary["replay_mae_deg"] = {
                name: round(float(np.mean(err_mat[:, i])), 3) for i, name in enumerate(JOINT_NAMES)
            }
            logger.info("HDF5 replay MAE (deg): %s", summary["replay_mae_deg"])
        (session_dir / "summary.json").write_text(
            json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        _append_session_csv(
            Path(args.log_dir),
            {
                "timestamp": datetime.now().isoformat(timespec="seconds"),
                "mode": "dry_run" if args.dry_run else "mit",
                "model": ckpt_path.parent.name,
                "task_id": model_task_id,
                "task_slug": task_slug,
                "steps": step_idx,
                "zero_reason": zero_reason,
                "hold_frames": hold_frames,
                "infer_p50_ms": round(summary["infer_p50_ms"], 2) if summary["infer_p50_ms"] is not None else "",
                "video_path": str(video_path) if recorder is not None else "",
                "session_dir": str(session_dir),
            },
        )
        logger.info("Session finished (%s) | summary saved to %s", zero_reason, session_dir / "summary.json")


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Seeed Studio ReBot B601 RS 25Hz Real-Robot Inference & Safety Suite (Roll-JEPA)."
    )
    parser.add_argument(
        "--mode",
        type=str,
        choices=("selftest", "camera", "preview", "mit"),
        default="mit",
        help="Execution mode: selftest | camera | preview (read-only CAN) | mit (real/dry-run rollout).",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=None,
        help="Path to trained Roll-JEPA checkpoint_epoch_*.pt",
    )
    parser.add_argument(
        "--deploy_config",
        type=Path,
        default=DEPLOY_DIR / "config_rebot_rs.yaml",
        help="Path to ReBot RS deployment YAML config.",
    )
    parser.add_argument("--policy_config", type=Path, default=None)
    parser.add_argument("--task_mapping", type=Path, default=None)
    parser.add_argument("--norm_stats", type=Path, default=None)
    parser.add_argument(
        "--task",
        type=str,
        default=None,
        help="Task ID (0~19), task_slug, English instruction, or Chinese instruction.",
    )
    parser.add_argument("--main_camera", type=str, default=None, help="Override main camera device path.")
    parser.add_argument("--wrist_camera", type=str, default=None, help="Override wrist camera device path.")
    parser.add_argument(
        "--workspace",
        type=float,
        nargs=6,
        metavar=("XMIN", "XMAX", "YMIN", "YMAX", "ZMIN", "ZMAX"),
        default=None,
        help="Optional tighter TCP workspace bounds in meters (only intersects, never loosens).",
    )
    parser.add_argument(
        "--trial",
        action="store_true",
        help="Enable conservative trial excursion caps (5 deg arm / 30 mm TCP / 5 mm/step).",
    )
    parser.add_argument(
        "--initial_only",
        action="store_true",
        help="In --mode mit, only run home -> initial_q -> hold -> return_to_zero -> disable (no model/cameras).",
    )
    parser.add_argument(
        "--no_require_calibration",
        action="store_true",
        help="Bypass calibration file presence check (use ONLY after manually verifying physical zeros).",
    )
    parser.add_argument("--dry_run", action="store_true", help="Run without physical CAN hardware.")
    parser.add_argument("--replay_hdf5", type=Path, default=None)
    parser.add_argument("--max_steps", type=int, default=0)
    parser.add_argument("--seconds", type=float, default=None, help="Duration in seconds for camera/preview/initial_only/mit.")
    parser.add_argument("--fps", type=float, default=None)
    parser.add_argument("--action_horizon", type=int, default=None)
    parser.add_argument("--temporal_ensemble_alpha", type=float, default=None)
    parser.add_argument("--skip_move_to_initial", action="store_true")
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--log_interval", type=int, default=25)
    parser.add_argument("--log_dir", type=Path, default=REPO_ROOT / "runs" / "deploy")
    parser.add_argument("--no_record_video", action="store_true", help="Disable automatic dual_cam.mp4 recording.")
    parser.add_argument("--save_image", type=Path, default=REPO_ROOT / "runs" / "deploy" / "camera_check.jpg")
    parser.add_argument("--show", action="store_true", help="Show live MAIN | WRIST OpenCV window in camera/preview/mit modes.")
    return parser


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    args = build_arg_parser().parse_args()
    deploy_cfg = OmegaConf.to_container(OmegaConf.load(args.deploy_config), resolve=True)
    assert isinstance(deploy_cfg, dict)
    _apply_cli_overrides(args, deploy_cfg)

    if args.mode == "selftest":
        run_selftest(args, deploy_cfg)
    elif args.mode == "camera":
        run_camera_check(args, deploy_cfg)
    elif args.mode == "preview":
        run_preview(args, deploy_cfg)
    else:
        run_mit_or_dry_run(args, deploy_cfg)


if __name__ == "__main__":
    main()
