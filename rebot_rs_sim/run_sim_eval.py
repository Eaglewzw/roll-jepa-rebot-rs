#!/usr/bin/env python3
"""25Hz Closed-Loop MuJoCo Simulation Evaluation for ReBot B601 RS (Roll-JEPA).

Use --verify_fk to check kinematics against the first recorded episode.
See rebot_rs_sim/README.md for camera profiles and rollout examples.
"""

from __future__ import annotations

import argparse
import glob
import json
import logging
import sys
from pathlib import Path
from typing import Any

SIM_DIR = Path(__file__).resolve().parent
REPO_ROOT = SIM_DIR.parent
DEPLOY_DIR = REPO_ROOT / "rebot_rs_deploy"
for _p in (str(SIM_DIR), str(DEPLOY_DIR), str(REPO_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import cv2
import numpy as np
from omegaconf import OmegaConf

from utils.run_paths import RUNS, new_run, training_dir
from infer_rebot_rs import (
    ActionChunkController,
    RollJEPAReBotPolicyRunner,
    resolve_repo_path,
    resolve_task_id,
)
from mujoco_sim_env import (
    DEFAULT_INIT_Q_DEG,
    DEFAULT_SRC_POS,
    DEFAULT_TGT_POS,
    ReBotRSMuJoCoEnv,
)
from robot_interface import JOINT_NAMES
from block_layout import estimate_layout


class SimJointSafetyGuard:
    """7D per-step delta clamp & software joint limit guard for MuJoCo simulation."""

    def __init__(self, safety_cfg: dict[str, Any]) -> None:
        arm_step = float(safety_cfg.get("max_relative_target_deg", 3.0))
        wrist_step = float(safety_cfg.get("wrist_relative_target_deg", 3.0))
        grip_step = float(safety_cfg.get("gripper_relative_target_deg", 12.0))
        self.max_step_deg = np.array(
            [arm_step, arm_step, arm_step, wrist_step, wrist_step, wrist_step, grip_step],
            dtype=np.float32,
        )
        margin = float(safety_cfg.get("joint_limit_margin_deg", 2.0))
        grip_lo = float(safety_cfg.get("gripper_closed_deg", 0.0))
        grip_hi = float(safety_cfg.get("gripper_open_deg", 310.12))
        limits_cfg = safety_cfg.get("joint_limits_deg", {})
        lows: list[float] = []
        highs: list[float] = []
        for name in JOINT_NAMES:
            if name == "gripper":
                lo, hi = limits_cfg.get(name, [grip_lo, grip_hi])
                lows.append(max(float(lo), grip_lo))
                highs.append(min(float(hi), grip_hi))
            else:
                lo, hi = limits_cfg.get(name, [-180.0, 180.0])
                lows.append(float(lo) + margin)
                highs.append(float(hi) - margin)
        self.lower_deg = np.array(lows, dtype=np.float32)
        self.upper_deg = np.array(highs, dtype=np.float32)

    def sanitize_target(
        self, raw_target_deg: np.ndarray, ref_deg: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        raw = np.asarray(raw_target_deg, dtype=np.float32).reshape(7)
        ref = np.asarray(ref_deg, dtype=np.float32).reshape(7)
        delta = raw - ref
        clamped_delta = np.clip(delta, -self.max_step_deg, self.max_step_deg)
        delta_mask = np.abs(delta - clamped_delta) > 1e-6
        stepped = ref + clamped_delta
        clamped = np.clip(stepped, self.lower_deg, self.upper_deg)
        limit_mask = np.abs(stepped - clamped) > 1e-6
        return clamped.astype(np.float32), delta_mask, limit_mask

logger = logging.getLogger("rebot_rs_sim.eval")

COLOR_PATTERNS: tuple[tuple[str, str], ...] = (
    ("light blue", "light_blue"),
    ("dark blue", "dark_blue"),
    ("red", "red"),
    ("green", "green"),
    ("yellow", "yellow"),
    ("blue", "dark_blue"),
)


def parse_block_colors_from_instruction(instruction: str) -> tuple[str, str]:
    """Extract (src_color, tgt_color) from an English task instruction."""
    text = instruction.lower().replace("_", " ")
    found: list[tuple[int, str]] = []
    occupied: list[tuple[int, int]] = []
    for phrase, color_key in COLOR_PATTERNS:
        start = 0
        while True:
            idx = text.find(phrase, start)
            if idx == -1:
                break
            end = idx + len(phrase)
            if not any(not (end <= s or idx >= e) for s, e in occupied):
                found.append((idx, color_key))
                occupied.append((idx, end))
            start = end
    found.sort(key=lambda item: item[0])
    if len(found) >= 2:
        return found[0][1], found[1][1]
    return "red", "green"


def find_default_episode0_hdf5() -> Path | None:
    pattern = str(
        REPO_ROOT
        / "data"
        / "rebot_b601_rs_red_green"
        / "rebot_b601_rs"
        / "**"
        / "episode_00000.hdf5"
    )
    matches = sorted(glob.glob(pattern, recursive=True))
    return Path(matches[0]) if matches else None


def verify_fk_against_hdf5(env: ReBotRSMuJoCoEnv, hdf5_path: Path) -> dict[str, Any]:
    """Verify MuJoCo FK against real episode_00000.hdf5 keyframes and workspace bounds."""
    import h5py

    with h5py.File(hdf5_path, "r") as h5f:
        proprio = h5f["proprio"][:].astype(np.float32)
        task_slug = str(h5f.attrs.get("task_slug", ""))

    tcp_traj = np.array([env.forward_kinematics_tcp(q) for q in proprio], dtype=np.float64)
    grip = proprio[:, 6]

    z_min_idx = int(np.argmin(tcp_traj[:, 2]))
    close_idxs = np.where((grip[:-1] > 180.0) & (grip[1:] <= 180.0))[0]
    open_idxs = np.where((grip[:-1] < 180.0) & (grip[1:] >= 180.0))[0]

    grasp_idx = int(close_idxs[0]) if len(close_idxs) > 0 else z_min_idx
    place_idx = int(open_idxs[0]) if len(open_idxs) > 0 else len(proprio) - 1

    grasp_tcp = tcp_traj[grasp_idx]
    place_tcp = tcp_traj[place_idx]
    init_tcp = tcp_traj[0]

    report = {
        "hdf5_path": str(hdf5_path),
        "task_slug": task_slug,
        "frames": int(len(proprio)),
        "frame0_q_deg": np.round(proprio[0], 3).tolist(),
        "frame0_tcp_m": np.round(init_tcp, 4).tolist(),
        "tcp_min_xyz_m": np.round(tcp_traj.min(axis=0), 4).tolist(),
        "tcp_max_xyz_m": np.round(tcp_traj.max(axis=0), 4).tolist(),
        "lowest_z_frame": z_min_idx,
        "lowest_z_tcp_m": np.round(tcp_traj[z_min_idx], 4).tolist(),
        "grasp_frame": grasp_idx,
        "grasp_tcp_m": np.round(grasp_tcp, 4).tolist(),
        "place_frame": place_idx,
        "place_tcp_m": np.round(place_tcp, 4).tolist(),
        "sim_default_src_pos_m": DEFAULT_SRC_POS.tolist(),
        "sim_default_tgt_pos_m": DEFAULT_TGT_POS.tolist(),
        "grasp_xy_offset_from_default_src_m": float(np.linalg.norm(grasp_tcp[:2] - DEFAULT_SRC_POS[:2])),
        "place_xy_offset_from_default_tgt_m": float(np.linalg.norm(place_tcp[:2] - DEFAULT_TGT_POS[:2])),
        "table_clearance_ok": bool(tcp_traj[:, 2].min() >= 0.015),
    }

    logger.info("=== MuJoCo FK Verification vs %s ===", hdf5_path.name)
    logger.info("  Frame 0 TCP (m):    %s", report["frame0_tcp_m"])
    logger.info("  Lowest Z (f=%d):    %s (tabletop z=0.015m)", z_min_idx, report["lowest_z_tcp_m"])
    logger.info(
        "  Grasp  (f=%d):      %s | dist to sim src_block XY = %.4f m",
        grasp_idx,
        report["grasp_tcp_m"],
        report["grasp_xy_offset_from_default_src_m"],
    )
    logger.info(
        "  Place  (f=%d):      %s | dist to sim tgt_block XY = %.4f m",
        place_idx,
        report["place_tcp_m"],
        report["place_xy_offset_from_default_tgt_m"],
    )
    logger.info("  Table clearance OK: %s", report["table_clearance_ok"])
    return report


def render_hud_frame(
    main_rgb: np.ndarray,
    wrist_rgb: np.ndarray,
    step_idx: int,
    max_steps: int,
    task_label: str,
    infer_ms: float,
    gripper_deg: float,
    info: dict[str, Any],
) -> np.ndarray:
    """Compose side-by-side (main | wrist) 1280x540 BGR frame with top telemetry HUD."""
    hud_h = 60
    cam_h, cam_w = main_rgb.shape[:2]
    canvas = np.zeros((hud_h + cam_h, cam_w * 2, 3), dtype=np.uint8)
    canvas[:hud_h, :] = (24, 28, 34)  # Dark slate HUD header (BGR)

    main_bgr = cv2.cvtColor(main_rgb, cv2.COLOR_RGB2BGR)
    wrist_bgr = cv2.cvtColor(wrist_rgb, cv2.COLOR_RGB2BGR)
    canvas[hud_h:, :cam_w] = main_bgr
    canvas[hud_h:, cam_w:] = wrist_bgr

    # Divider line between main and wrist views
    cv2.line(canvas, (cam_w, hud_h), (cam_w, hud_h + cam_h), (90, 95, 105), 2)

    # HUD line 1: step, task, latency
    line1 = (
        f"Step {step_idx:03d}/{max_steps:03d} (25Hz) | Task: {task_label} | "
        f"Infer: {infer_ms:.1f} ms"
    )
    # HUD line 2: gripper, distances, stack status
    line2 = (
        f"Gripper: {gripper_deg:6.1f} deg | "
        f"TCP->Src: {info['tcp_to_src_dist_m'] * 100.0:5.1f} cm | "
        f"Src Z: {info['src_height_m'] * 100.0:4.1f} cm | "
        f"Src->Tgt XY: {info['src_to_tgt_xy_dist_m'] * 100.0:5.1f} cm | "
        f"Stacked: {'YES' if info['stacked_success'] else 'NO'}"
    )
    cv2.putText(canvas, line1, (14, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (230, 235, 240), 1, cv2.LINE_AA)
    status_color = (80, 230, 120) if info["stacked_success"] else (120, 215, 255)
    cv2.putText(canvas, line2, (14, 49), cv2.FONT_HERSHEY_SIMPLEX, 0.54, status_color, 1, cv2.LINE_AA)

    # Camera corner labels
    cv2.rectangle(canvas, (8, hud_h + 8), (150, hud_h + 34), (20, 24, 30), -1)
    cv2.putText(canvas, "MAIN (640x480)", (14, hud_h + 27), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (220, 225, 230), 1, cv2.LINE_AA)
    cv2.rectangle(canvas, (cam_w + 8, hud_h + 8), (cam_w + 158, hud_h + 34), (20, 24, 30), -1)
    cv2.putText(canvas, "WRIST (640x480)", (cam_w + 14, hud_h + 27), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (220, 225, 230), 1, cv2.LINE_AA)
    return canvas


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="25Hz Closed-Loop MuJoCo Simulation Evaluation for ReBot B601 RS (Roll-JEPA)."
    )
    parser.add_argument("--checkpoint", type=Path, default=None, help="Path to Roll-JEPA checkpoint_epoch_*.pt")
    parser.add_argument(
        "--deploy_config",
        type=Path,
        default=DEPLOY_DIR / "config_rebot_rs.yaml",
        help="Path to ReBot RS deployment YAML config.",
    )
    parser.add_argument("--policy_config", type=Path, default=None, help="Path to training config_roll_jepa.yaml")
    parser.add_argument("--task_mapping", type=Path, default=None, help="Path to task_mapping.json")
    parser.add_argument("--norm_stats", type=Path, default=None, help="Optional override for normalization stats JSON")
    parser.add_argument("--task", type=str, default="0", help="Task ID (0, red on green), slug, EN or ZH name (default: 0)")
    parser.add_argument("--camera_profile", choices=("auto", "early", "late", "native"), default="auto",
                        help="Training room 0–19 (early), 20+ (late), or plain MuJoCo (native)")
    parser.add_argument("--src_color", type=str, default=None, help="Override source block color")
    parser.add_argument("--tgt_color", type=str, default=None, help="Override target block color")
    parser.add_argument("--max_steps", type=int, default=150, help="Closed-loop simulation steps at 25Hz (default: 150 = 6s)")
    parser.add_argument("--action_horizon", type=int, default=None, help="Override action_execution_horizon")
    parser.add_argument("--temporal_ensemble_alpha", type=float, default=None, help="Override temporal_ensemble_alpha")
    parser.add_argument("--output_video", type=Path, default=None, help="Output MP4 path for main+wrist HUD recording")
    parser.add_argument("--output_json", type=Path, default=None, help="Output JSON path for simulation metrics")
    parser.add_argument("--init_from_hdf5", type=Path, default=None, help="Initialize from the first V4 joint state and main image")
    parser.add_argument("--default_layout", action="store_true", help="Keep XML block layout instead of estimating it from the first image")
    parser.add_argument("--verify_fk", action="store_true", help="Run FK verification against episode_00000.hdf5")
    parser.add_argument("--device", type=str, default=None, help="PyTorch device override (cuda/cpu)")
    return parser


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    args = build_arg_parser().parse_args()
    if args.output_json is None:
        if args.output_video is not None:
            args.output_json = args.output_video.with_suffix(".json")
        else:
            run = new_run(RUNS / "sim", "fk" if args.verify_fk else "sim")
            args.output_json = run / "results.json"
            if not args.verify_fk:
                args.output_video = run / "rollout.mp4"
    profile = args.camera_profile
    if profile == "auto":
        profile = "early"
        if args.init_from_hdf5:
            import h5py

            with h5py.File(resolve_repo_path(args.init_from_hdf5), "r") as h5f:
                if int(h5f.attrs.get("episode_index", 0)) >= 20:
                    profile = "late"
    logger.info("Camera profile: %s", profile)
    env = ReBotRSMuJoCoEnv(camera_profile=profile)

    try:
        fk_report: dict[str, Any] | None = None
        if args.verify_fk:
            ep0 = resolve_repo_path(args.init_from_hdf5) if args.init_from_hdf5 else find_default_episode0_hdf5()
            if ep0 is None or not ep0.is_file():
                raise FileNotFoundError("Could not locate episode_00000.hdf5 for --verify_fk.")
            fk_report = verify_fk_against_hdf5(env, ep0)
            if args.checkpoint is None:
                if args.output_json is not None:
                    args.output_json.parent.mkdir(parents=True, exist_ok=True)
                    args.output_json.write_text(json.dumps({"fk_verification": fk_report}, indent=2), encoding="utf-8")
                return

        if args.checkpoint is None:
            raise ValueError("Please provide --checkpoint (or run with --verify_fk only).")

        deploy_cfg = OmegaConf.to_container(OmegaConf.load(args.deploy_config), resolve=True)
        assert isinstance(deploy_cfg, dict)

        ckpt_path = resolve_repo_path(args.checkpoint)
        if not ckpt_path.is_file():
            raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

        if args.policy_config is not None:
            policy_cfg_path = resolve_repo_path(args.policy_config)
        elif (training_dir(ckpt_path) / "config_roll_jepa.yaml").is_file():
            policy_cfg_path = training_dir(ckpt_path) / "config_roll_jepa.yaml"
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
                    "task_mapping", "data/rebot_b601_rs_red_green/task_mapping.json"
                )
            )
        )

        # Load trained Roll-JEPA policy via the exact deployment runner
        policy = RollJEPAReBotPolicyRunner(
            checkpoint_path=ckpt_path,
            policy_config_path=policy_cfg_path,
            norm_stats_path=args.norm_stats,
            device_str=args.device,
        )
        model_task_id, task_slug, task_instr = resolve_task_id(
            task_query=args.task,
            ckpt_task_names=policy.task_names,
            task_mapping_path=task_mapping_path if task_mapping_path.is_file() else None,
        )

        auto_src_color, auto_tgt_color = parse_block_colors_from_instruction(task_instr)
        src_color = args.src_color or auto_src_color
        tgt_color = args.tgt_color or auto_tgt_color
        logger.info(
            "Sim task: id=%d | slug='%s' | colors=(src=%s, tgt=%s)",
            model_task_id,
            task_slug,
            src_color,
            tgt_color,
        )

        # Determine initial joint pose (optionally from HDF5 frame 0)
        init_q_deg = DEFAULT_INIT_Q_DEG.copy()
        layout = {}
        if args.init_from_hdf5 is not None:
            import h5py

            with h5py.File(resolve_repo_path(args.init_from_hdf5), "r") as h5f:
                init_q_deg = h5f["proprio"][0].astype(np.float32)
                if not args.default_layout:
                    if (src_color, tgt_color) != ("red", "green"):
                        raise ValueError("V4 layout estimation requires red and green. Use --default_layout for other colors.")
                    layout = estimate_layout(env.model, env._main_cam_name, h5f["observation/main/rgb"][0])

        obs_cameras, state_deg, info = env.reset(
            src_color=src_color,
            tgt_color=tgt_color,
            init_q_deg=init_q_deg,
            **layout,
        )

        control_cfg = deploy_cfg.get("control", {})
        safety_guard = SimJointSafetyGuard(deploy_cfg.get("safety", {}))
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
        chunk_ctrl = ActionChunkController(
            chunk_size=policy.action_chunk_size,
            execution_horizon=horizon,
            temporal_ensemble_alpha=alpha,
        )

        video_writer = None
        if args.output_video is not None:
            args.output_video.parent.mkdir(parents=True, exist_ok=True)
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            video_writer = cv2.VideoWriter(str(args.output_video), fourcc, 25.0, (1280, 540))
            if not video_writer.isOpened():
                raise RuntimeError(f"Failed to open VideoWriter at {args.output_video}")

        infer_latencies_ms: list[float] = []
        delta_clamp_count = 0
        limit_clamp_count = 0
        trajectory_records: list[dict[str, Any]] = []
        last_infer_ms = 0.0
        min_tcp_to_src = float(info["tcp_to_src_dist_m"])
        max_src_height = float(info["src_height_m"])
        any_stacked = bool(info["stacked_success"])
        initial_state_deg = state_deg.copy()

        try:
            for step_idx in range(args.max_steps):
                if chunk_ctrl.needs_inference():
                    pred_chunk_deg, last_infer_ms = policy.predict_chunk_deg(
                        rgb_frames=obs_cameras,
                        joint_state_deg=state_deg,
                        task_id=model_task_id,
                    )
                    infer_latencies_ms.append(last_infer_ms)
                    chunk_ctrl.push_chunk(step_idx, pred_chunk_deg)

                raw_target_deg = chunk_ctrl.pop_action(step_idx)
                clamped_target_deg, delta_mask, limit_mask = safety_guard.sanitize_target(
                    raw_target_deg, state_deg
                )
                if np.any(delta_mask):
                    delta_clamp_count += 1
                if np.any(limit_mask):
                    limit_clamp_count += 1

                obs_cameras, state_deg, info = env.step(
                    clamped_target_deg, render=video_writer is not None or chunk_ctrl.needs_inference()
                )

                min_tcp_to_src = min(min_tcp_to_src, float(info["tcp_to_src_dist_m"]))
                max_src_height = max(max_src_height, float(info["src_height_m"]))
                any_stacked = any_stacked or bool(info["stacked_success"])

                trajectory_records.append(
                    {
                        "step": step_idx,
                        "state_deg": [round(float(x), 3) for x in state_deg],
                        "raw_target_deg": [round(float(x), 3) for x in raw_target_deg],
                        "clamped_target_deg": [round(float(x), 3) for x in clamped_target_deg],
                        "tcp_to_src_dist_m": round(float(info["tcp_to_src_dist_m"]), 4),
                        "src_height_m": round(float(info["src_height_m"]), 4),
                        "src_to_tgt_xy_dist_m": round(float(info["src_to_tgt_xy_dist_m"]), 4),
                        "stacked_success": bool(info["stacked_success"]),
                        "jaw_contact": info["jaw_contact"],
                        "both_jaws": info["both_jaws"],
                        "released_stack": info["released_stack"],
                    }
                )

                if video_writer is not None:
                    hud = render_hud_frame(
                        main_rgb=obs_cameras["main"],
                        wrist_rgb=obs_cameras["wrist"],
                        step_idx=step_idx + 1,
                        max_steps=args.max_steps,
                        task_label=f"[{model_task_id}] {src_color}->{tgt_color}",
                        infer_ms=last_infer_ms,
                        gripper_deg=float(state_deg[6]),
                        info=info,
                    )
                    video_writer.write(hud)

                if (step_idx + 1) % 25 == 0 or step_idx == args.max_steps - 1:
                    logger.info(
                        "Step %3d/%3d | infer=%5.1fms | grip=%5.1f deg | tcp->src=%5.1fcm | src_z=%4.1fcm | stacked=%s",
                        step_idx + 1,
                        args.max_steps,
                        last_infer_ms,
                        float(state_deg[6]),
                        float(info["tcp_to_src_dist_m"]) * 100.0,
                        float(info["src_height_m"]) * 100.0,
                        info["stacked_success"],
                    )
        finally:
            if video_writer is not None:
                video_writer.release()

        states_mat = np.array([r["state_deg"] for r in trajectory_records], dtype=np.float32)
        joint_range_deg = (states_mat.max(axis=0) - states_mat.min(axis=0)).tolist()
        lat_arr = np.asarray(infer_latencies_ms, dtype=np.float64)

        summary: dict[str, Any] = {
            "checkpoint": str(ckpt_path),
            "camera_profile": profile,
            "initial_layout": layout or {"src_pos": DEFAULT_SRC_POS.tolist(), "tgt_pos": DEFAULT_TGT_POS.tolist()},
            "physics_dt_s": env.model.opt.timestep,
            "task_id": model_task_id,
            "task_slug": task_slug,
            "instruction": task_instr,
            "src_color": src_color,
            "tgt_color": tgt_color,
            "steps_executed": len(trajectory_records),
            "fps": 25.0,
            "action_execution_horizon": horizon,
            "temporal_ensemble_alpha": alpha,
            "inference_calls": int(len(lat_arr)),
            "inference_latency_ms": {
                "mean": round(float(np.mean(lat_arr)), 3) if len(lat_arr) else 0.0,
                "p95": round(float(np.percentile(lat_arr, 95)), 3) if len(lat_arr) else 0.0,
                "max": round(float(np.max(lat_arr)), 3) if len(lat_arr) else 0.0,
            },
            "safety_clamps": {
                "delta_clamped_steps": delta_clamp_count,
                "limit_clamped_steps": limit_clamp_count,
            },
            "motion_metrics": {
                "joint_names": list(JOINT_NAMES),
                "joint_range_deg": [round(float(x), 3) for x in joint_range_deg],
                "initial_state_deg": [round(float(x), 3) for x in initial_state_deg],
                "final_state_deg": [round(float(x), 3) for x in state_deg],
                "min_tcp_to_src_dist_m": round(min_tcp_to_src, 4),
                "max_src_height_m": round(max_src_height, 4),
                "final_tcp_to_src_dist_m": round(float(info["tcp_to_src_dist_m"]), 4),
                "final_src_to_tgt_xy_dist_m": round(float(info["src_to_tgt_xy_dist_m"]), 4),
                "stacked_success_any": any_stacked,
                "stacked_success_final": bool(info["stacked_success"]),
                "contact_steps": sum(t["jaw_contact"] for t in trajectory_records),
                "bilateral_lift_20mm": any(t["both_jaws"] and t["src_height_m"] > .0525 for t in trajectory_records),
                "released_stack_last_second": len(trajectory_records) >= 25 and all(
                    t["released_stack"] for t in trajectory_records[-25:]
                ),
            },
            "output_video": str(args.output_video) if args.output_video else None,
        }
        if fk_report is not None:
            summary["fk_verification"] = fk_report

        if args.output_json is not None:
            args.output_json.parent.mkdir(parents=True, exist_ok=True)
            payload = {"summary": summary, "trajectory": trajectory_records}
            args.output_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
            logger.info("Saved simulation metrics JSON to %s", args.output_json)

        if args.output_video is not None:
            logger.info("Saved dual-camera HUD rollout video to %s", args.output_video)

        logger.info("=" * 68)
        logger.info(
            "Sim Summary: steps=%d | infer_mean=%.2fms (p95=%.2fms) | min_tcp->src=%.1fcm | max_src_z=%.1fcm | stacked=%s",
            summary["steps_executed"],
            summary["inference_latency_ms"]["mean"],
            summary["inference_latency_ms"]["p95"],
            min_tcp_to_src * 100.0,
            max_src_height * 100.0,
            any_stacked,
        )
        logger.info("=" * 68)
    finally:
        env.close()


if __name__ == "__main__":
    main()
