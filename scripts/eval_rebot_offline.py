import argparse
import inspect
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import torch
from omegaconf import OmegaConf
from torch.utils.data import DataLoader

from dataloader.libero_dataset import LiberoJointJEPAProprioDataset, collate_fn
from models.losses import jepa_action_loss
from models.policy import create_jepa_model
from utils.training import validate_proprio_mode

JOINT_NAMES = [
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_yaw",
    "wrist_roll",
    "gripper",
]


def _denormalize_action_compat(model, pred_norm: torch.Tensor, state: torch.Tensor | None = None) -> torch.Tensor:
    """Call model.denormalize_action with optional state kwarg for backward compatibility."""
    sig = inspect.signature(model.denormalize_action)
    if "state" in sig.parameters:
        return model.denormalize_action(pred_norm, state=state)
    return model.denormalize_action(pred_norm)


def _find_camera_indices(camera_names: list[str]) -> tuple[int | None, int | None]:
    """Return (main_idx, wrist_idx) from config.dataset.camera_names."""
    main_idx = None
    wrist_idx = None
    for idx, name in enumerate(camera_names):
        lower = str(name).lower()
        if "wrist" in lower or "eye_in_hand" in lower or "hand" in lower:
            wrist_idx = idx
        elif "main" in lower or "agentview" in lower or "front" in lower:
            main_idx = idx
    if len(camera_names) == 2:
        if wrist_idx is not None and main_idx is None:
            main_idx = 1 - wrist_idx
        elif main_idx is not None and wrist_idx is None:
            wrist_idx = 1 - main_idx
    return main_idx, wrist_idx


def evaluate(
    config_path: str,
    checkpoint_path: str,
    output_json: str | None,
    batch_size: int,
    num_workers: int,
    eval_visual_sensitivity: bool = True,
    pre_grasp_gripper_threshold_deg: float = 10.0,
    proprio_perturb_deg: float = 3.0,
):
    config = OmegaConf.load(config_path)
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    validate_proprio_mode(config, checkpoint)

    ckpt_task_names = list(checkpoint["task_names"])
    ckpt_task_to_id = {name: idx for idx, name in enumerate(ckpt_task_names)}

    val_dataset = LiberoJointJEPAProprioDataset(
        dataset_dirs=config.dataset.dataset_dirs,
        task_suites=list(config.dataset.task_suites),
        camera_names=list(config.dataset.camera_names),
        image_size=tuple(config.dataset.image_size),
        action_chunk_size=config.common.action_chunk_size,
        data_mode="val",
        use_proprio=config.model.use_proprio,
        hdf5_cache_size=config.system.get("hdf5_cache_size", 16),
    )

    missing_tasks = [name for name in val_dataset.task_names if name not in ckpt_task_to_id]
    if missing_tasks:
        raise ValueError(f"Validation tasks missing from checkpoint task_names: {missing_tasks}")
    local_to_ckpt_ids = torch.tensor(
        [ckpt_task_to_id[name] for name in val_dataset.task_names],
        dtype=torch.long,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=config.system.pin_memory,
        drop_last=False,
        collate_fn=collate_fn,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()

    model = create_jepa_model(config, ckpt_task_names, config.dataset.norm_stats_path)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device=device, dtype=torch.float32)
    model.eval()

    chunk_horizon = int(config.inference.get("action_execution_horizon", 8))
    action_chunk_size = int(config.common.action_chunk_size)
    action_dim = int(config.common.action_dim)
    if action_dim != len(JOINT_NAMES):
        raise ValueError(f"Expected action_dim={len(JOINT_NAMES)}, got {action_dim}")

    camera_names = list(config.dataset.camera_names)
    main_cam_idx, wrist_cam_idx = _find_camera_indices(camera_names)

    total_samples = 0
    loss_sums = {
        "val_total_loss": 0.0,
        "val_current_action_loss": 0.0,
        "val_next_action_loss": 0.0,
        "val_future_feature_loss": 0.0,
    }

    step0_err_sum = torch.zeros(action_dim, dtype=torch.float64)
    step0_count = 0.0
    chunk_err_sum = torch.zeros(action_dim, dtype=torch.float64)
    chunk_count = 0.0
    full_err_sum = torch.zeros(action_dim, dtype=torch.float64)
    full_count = 0.0

    def _new_vs_bucket() -> dict[str, float]:
        return {
            "frames": 0.0,
            "step_count": 0.0,
            "wrist_blackout_gripper_delta_sum": 0.0,
            "wrist_blackout_arm_delta_sum": 0.0,
            "main_blackout_gripper_delta_sum": 0.0,
            "main_blackout_arm_delta_sum": 0.0,
            "proprio_plus_arm_signed_sum": 0.0,
            "proprio_plus_arm_abs_sum": 0.0,
        }

    vs_pre_grasp = _new_vs_bucket()
    vs_all_val = _new_vs_bucket()
    h = min(chunk_horizon, action_chunk_size)

    with torch.no_grad():
        for batch in val_loader:
            batch_n = int(batch["task_id"].shape[0])
            batch["task_id"] = local_to_ckpt_ids[batch["task_id"]]

            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                total_loss, info = jepa_action_loss(model, batch, config)

                pixel_values = batch["pixel_values"].to(device, non_blocking=True)
                state = batch["state"].to(device, non_blocking=True) if model.use_proprio else None
                task_ids = batch["task_id"].to(device, non_blocking=True)
                features_t = model.encode(pixel_values)
                pred_norm = model.predict_action(features_t, state, task_ids)

            loss_sums["val_total_loss"] += float(total_loss.detach()) * batch_n
            loss_sums["val_current_action_loss"] += float(info["current_action_loss"]) * batch_n
            loss_sums["val_next_action_loss"] += float(info["next_action_loss"]) * batch_n
            loss_sums["val_future_feature_loss"] += float(info["future_feature_loss"]) * batch_n
            total_samples += batch_n

            pred_deg = _denormalize_action_compat(model, pred_norm, state=state).float().cpu()
            target_deg = batch["action_sequence"].float().cpu()
            mask = batch["action_mask"].float().cpu()  # (B, T)
            abs_err = (pred_deg - target_deg).abs()  # (B, T, 7)

            # Step 0
            mask_s0 = mask[:, 0]
            step0_err_sum += (abs_err[:, 0, :] * mask_s0[:, None]).sum(dim=0, dtype=torch.float64)
            step0_count += float(mask_s0.sum().item())

            # Execution chunk (first chunk_horizon steps)
            mask_ch = mask[:, :h]
            chunk_err_sum += (abs_err[:, :h, :] * mask_ch[:, :, None]).sum(dim=(0, 1), dtype=torch.float64)
            chunk_count += float(mask_ch.sum().item())

            # Full 16-step chunk
            full_err_sum += (abs_err * mask[:, :, None]).sum(dim=(0, 1), dtype=torch.float64)
            full_count += float(mask.sum().item())

            # Visual Sensitivity Gate evaluation (Exp 03)
            if eval_visual_sensitivity:
                pred_ch = pred_deg[:, :h, :]  # (B, h, 7)

                # Identify pre_grasp / active gripper transition frames: max(|a_{t+k}[6] - s_t[6]|) > threshold
                if "state" in batch and batch["state"] is not None:
                    s0_grip = batch["state"].float().cpu().reshape(batch_n, -1)[:, 6]
                else:
                    s0_grip = target_deg[:, 0, 6]
                grip_activity = ((target_deg[:, :h, 6] - s0_grip[:, None]).abs() * mask_ch).max(dim=1).values
                pre_grasp_mask = grip_activity > pre_grasp_gripper_threshold_deg  # (B,)

                # 1. Wrist camera blackout
                wrist_grip_delta = None
                wrist_arm_delta = None
                if wrist_cam_idx is not None:
                    pv_wrist_black = pixel_values.clone()
                    pv_wrist_black[:, wrist_cam_idx] = 0
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                        feat_wb = model.encode(pv_wrist_black)
                        pred_wb_norm = model.predict_action(feat_wb, state, task_ids)
                    pred_wb_deg = _denormalize_action_compat(model, pred_wb_norm, state=state).float().cpu()
                    diff_wb = (pred_wb_deg[:, :h, :] - pred_ch).abs()
                    wrist_grip_delta = diff_wb[:, :, 6]  # (B, h)
                    wrist_arm_delta = diff_wb[:, :, :6].mean(dim=-1)  # (B, h)

                # 2. Main camera blackout
                main_grip_delta = None
                main_arm_delta = None
                if main_cam_idx is not None:
                    pv_main_black = pixel_values.clone()
                    pv_main_black[:, main_cam_idx] = 0
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                        feat_mb = model.encode(pv_main_black)
                        pred_mb_norm = model.predict_action(feat_mb, state, task_ids)
                    pred_mb_deg = _denormalize_action_compat(model, pred_mb_norm, state=state).float().cpu()
                    diff_mb = (pred_mb_deg[:, :h, :] - pred_ch).abs()
                    main_grip_delta = diff_mb[:, :, 6]  # (B, h)
                    main_arm_delta = diff_mb[:, :, :6].mean(dim=-1)  # (B, h)

                # 3. Proprio +3.0 deg perturbation (reuse features_t since images are unchanged)
                p_arm_signed = None
                p_arm_abs = None
                if model.use_proprio and state is not None:
                    perturbed_state = state.clone()
                    perturbed_state[..., :6] = perturbed_state[..., :6] + proprio_perturb_deg
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                        pred_p_norm = model.predict_action(features_t, perturbed_state, task_ids)
                    pred_p_deg = _denormalize_action_compat(
                        model, pred_p_norm, state=perturbed_state
                    ).float().cpu()
                    diff_p = pred_p_deg[:, :h, :6] - pred_ch[:, :, :6]  # (B, h, 6)
                    p_arm_signed = diff_p.mean(dim=-1)  # (B, h)
                    p_arm_abs = diff_p.abs().mean(dim=-1)  # (B, h)

                def _accumulate_vs(bucket: dict[str, float], sample_sel: torch.Tensor) -> None:
                    n_sel = int(sample_sel.sum().item())
                    if n_sel == 0:
                        return
                    m = mask_ch[sample_sel]  # (N_sel, h)
                    bucket["frames"] += float(n_sel)
                    bucket["step_count"] += float(m.sum().item())
                    if wrist_grip_delta is not None:
                        bucket["wrist_blackout_gripper_delta_sum"] += float((wrist_grip_delta[sample_sel] * m).sum().item())
                        bucket["wrist_blackout_arm_delta_sum"] += float((wrist_arm_delta[sample_sel] * m).sum().item())
                    if main_grip_delta is not None:
                        bucket["main_blackout_gripper_delta_sum"] += float((main_grip_delta[sample_sel] * m).sum().item())
                        bucket["main_blackout_arm_delta_sum"] += float((main_arm_delta[sample_sel] * m).sum().item())
                    if p_arm_signed is not None:
                        bucket["proprio_plus_arm_signed_sum"] += float((p_arm_signed[sample_sel] * m).sum().item())
                        bucket["proprio_plus_arm_abs_sum"] += float((p_arm_abs[sample_sel] * m).sum().item())

                all_sel = torch.ones(batch_n, dtype=torch.bool)
                _accumulate_vs(vs_all_val, all_sel)
                _accumulate_vs(vs_pre_grasp, pre_grasp_mask)

    val_dataset.close()
    if total_samples == 0:
        raise RuntimeError("No validation samples were evaluated")

    step0_per_joint = (step0_err_sum / max(step0_count, 1.0)).tolist()
    chunk_per_joint = (chunk_err_sum / max(chunk_count, 1.0)).tolist()
    full_per_joint = (full_err_sum / max(full_count, 1.0)).tolist()

    results = {
        "checkpoint": str(checkpoint_path),
        "config": str(config_path),
        "epoch": int(checkpoint.get("epoch", -1)),
        "global_step": int(checkpoint.get("global_step", -1)),
        "val_episodes": len(val_dataset.episodes),
        "val_frames": total_samples,
        "val_tasks": len(val_dataset.task_names),
        "action_execution_horizon": chunk_horizon,
        "action_chunk_size": action_chunk_size,
        "val_total_loss": loss_sums["val_total_loss"] / total_samples,
        "val_current_action_loss": loss_sums["val_current_action_loss"] / total_samples,
        "val_next_action_loss": loss_sums["val_next_action_loss"] / total_samples,
        "val_future_feature_loss": loss_sums["val_future_feature_loss"] / total_samples,
        "step0_arm_mae_deg": sum(step0_per_joint[:6]) / 6.0,
        "chunk_arm_mae_deg": sum(chunk_per_joint[:6]) / 6.0,
        "full16_arm_mae_deg": sum(full_per_joint[:6]) / 6.0,
        "step0_gripper_mae_deg": step0_per_joint[6],
        "chunk_gripper_mae_deg": chunk_per_joint[6],
        "full16_gripper_mae_deg": full_per_joint[6],
        "per_joint_step0_mae_deg": dict(zip(JOINT_NAMES, step0_per_joint)),
        "per_joint_chunk_mae_deg": dict(zip(JOINT_NAMES, chunk_per_joint)),
        "per_joint_full16_mae_deg": dict(zip(JOINT_NAMES, full_per_joint)),
    }

    if eval_visual_sensitivity:
        def _finalize_vs(bucket: dict[str, float]) -> dict[str, float | int | None]:
            denom = max(bucket["step_count"], 1.0)
            has_steps = bucket["step_count"] > 0
            signed_drift = (
                bucket["proprio_plus_arm_signed_sum"] / denom
                if (has_steps and model.use_proprio)
                else None
            )
            abs_drift = (
                bucket["proprio_plus_arm_abs_sum"] / denom
                if (has_steps and model.use_proprio)
                else None
            )
            shortcut_ratio = (
                signed_drift / proprio_perturb_deg
                if (signed_drift is not None and abs(proprio_perturb_deg) > 1e-9)
                else None
            )
            return {
                "frames": int(bucket["frames"]),
                "wrist_blackout_gripper_delta_deg": (
                    bucket["wrist_blackout_gripper_delta_sum"] / denom
                    if (has_steps and wrist_cam_idx is not None)
                    else None
                ),
                "wrist_blackout_arm_delta_deg": (
                    bucket["wrist_blackout_arm_delta_sum"] / denom
                    if (has_steps and wrist_cam_idx is not None)
                    else None
                ),
                "main_blackout_gripper_delta_deg": (
                    bucket["main_blackout_gripper_delta_sum"] / denom
                    if (has_steps and main_cam_idx is not None)
                    else None
                ),
                "main_blackout_arm_delta_deg": (
                    bucket["main_blackout_arm_delta_sum"] / denom
                    if (has_steps and main_cam_idx is not None)
                    else None
                ),
                "proprio_plus3_arm_signed_drift_deg": signed_drift,
                "proprio_plus3_arm_abs_drift_deg": abs_drift,
                "proprio_plus3_shortcut_ratio": shortcut_ratio,
            }

        pre_grasp_stats = _finalize_vs(vs_pre_grasp)
        all_val_stats = _finalize_vs(vs_all_val)
        primary_stats = pre_grasp_stats if pre_grasp_stats["frames"] > 0 else all_val_stats
        results["visual_sensitivity"] = {
            "primary_subset": "pre_grasp" if pre_grasp_stats["frames"] > 0 else "all_val",
            "pre_grasp_frames": pre_grasp_stats["frames"],
            "total_val_frames": all_val_stats["frames"],
            "pre_grasp_ratio": pre_grasp_stats["frames"] / max(all_val_stats["frames"], 1),
            "pre_grasp_gripper_threshold_deg": pre_grasp_gripper_threshold_deg,
            "proprio_perturb_deg": proprio_perturb_deg,
            "wrist_blackout_gripper_delta_deg": primary_stats["wrist_blackout_gripper_delta_deg"],
            "wrist_blackout_arm_delta_deg": primary_stats["wrist_blackout_arm_delta_deg"],
            "main_blackout_gripper_delta_deg": primary_stats["main_blackout_gripper_delta_deg"],
            "main_blackout_arm_delta_deg": primary_stats["main_blackout_arm_delta_deg"],
            "proprio_plus3_arm_signed_drift_deg": primary_stats["proprio_plus3_arm_signed_drift_deg"],
            "proprio_plus3_arm_abs_drift_deg": primary_stats["proprio_plus3_arm_abs_drift_deg"],
            "proprio_plus3_shortcut_ratio": primary_stats["proprio_plus3_shortcut_ratio"],
            "pre_grasp": pre_grasp_stats,
            "all_val": all_val_stats,
        }

    if output_json:
        out_path = Path(output_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")

    print(
        f"[Offline Eval] epoch={results['epoch']} val_episodes={results['val_episodes']} "
        f"val_frames={results['val_frames']}"
    )
    print(
        f"  losses: total={results['val_total_loss']:.6f} "
        f"cur_act={results['val_current_action_loss']:.6f} "
        f"next_act={results['val_next_action_loss']:.6f} "
        f"fut_feat={results['val_future_feature_loss']:.6f}"
    )
    print(
        f"  arm MAE (deg):     step0={results['step0_arm_mae_deg']:.3f}  "
        f"chunk{chunk_horizon}={results['chunk_arm_mae_deg']:.3f}  "
        f"full{action_chunk_size}={results['full16_arm_mae_deg']:.3f}"
    )
    print(
        f"  gripper MAE (deg): step0={results['step0_gripper_mae_deg']:.3f}  "
        f"chunk{chunk_horizon}={results['chunk_gripper_mae_deg']:.3f}  "
        f"full{action_chunk_size}={results['full16_gripper_mae_deg']:.3f}"
    )
    print(
        "  per-joint chunk MAE (deg): "
        + ", ".join(f"{name}={val:.3f}" for name, val in results["per_joint_chunk_mae_deg"].items())
    )
    if eval_visual_sensitivity and "visual_sensitivity" in results:
        vs = results["visual_sensitivity"]
        def _fmt(v: float | None, suffix: str = "°") -> str:
            return f"{v:.3f}{suffix}" if v is not None else "N/A"
        sr = vs["proprio_plus3_shortcut_ratio"]
        sr_str = f"{sr * 100.0:.1f}%" if sr is not None else "N/A"
        print(
            f"[Visual Sensitivity Gate] subset={vs['primary_subset']} "
            f"(pre_grasp={vs['pre_grasp_frames']}/{vs['total_val_frames']} frames, "
            f"{vs['pre_grasp_ratio'] * 100.0:.1f}%)"
        )
        print(
            f"  wrist blackout: gripper_delta={_fmt(vs['wrist_blackout_gripper_delta_deg'])} (>=15.0°)  "
            f"arm_delta={_fmt(vs['wrist_blackout_arm_delta_deg'])} (>=4.0°)"
        )
        print(
            f"  main blackout:  gripper_delta={_fmt(vs['main_blackout_gripper_delta_deg'])}  "
            f"arm_delta={_fmt(vs['main_blackout_arm_delta_deg'])}"
        )
        print(
            f"  proprio +{proprio_perturb_deg:.1f}°:  signed_drift={_fmt(vs['proprio_plus3_arm_signed_drift_deg'])}  "
            f"abs_drift={_fmt(vs['proprio_plus3_arm_abs_drift_deg'])} (<=1.5°)  shortcut_ratio={sr_str} (<=50%)"
        )
        av = vs["all_val"]
        print(
            f"  [all_val ref]   wrist_grip={_fmt(av['wrist_blackout_gripper_delta_deg'])}  "
            f"wrist_arm={_fmt(av['wrist_blackout_arm_delta_deg'])}  "
            f"main_grip={_fmt(av['main_blackout_gripper_delta_deg'])}  "
            f"main_arm={_fmt(av['main_blackout_arm_delta_deg'])}  "
            f"p+3_abs={_fmt(av['proprio_plus3_arm_abs_drift_deg'])}"
        )
    if output_json:
        print(f"  saved to: {output_json}")
    return results


def main():
    parser = argparse.ArgumentParser(description="Offline validation evaluator for ReBot B601 RS Roll-JEPA.")
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output_json", default=None)
    parser.add_argument("--batch_size", type=int, default=48)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument(
        "--no_visual_sensitivity",
        action="store_true",
        help="Disable Exp 03 visual sensitivity & proprio perturbation gate evaluation.",
    )
    parser.add_argument(
        "--pre_grasp_gripper_threshold_deg",
        type=float,
        default=10.0,
        help="Active gripper transition threshold in degrees for pre_grasp frame selection (default: 10.0).",
    )
    parser.add_argument(
        "--proprio_perturb_deg",
        type=float,
        default=3.0,
        help="Proprio arm perturbation in degrees for shortcut ratio test (default: 3.0).",
    )
    args = parser.parse_args()
    evaluate(
        args.config,
        args.checkpoint,
        args.output_json,
        args.batch_size,
        args.num_workers,
        eval_visual_sensitivity=not args.no_visual_sensitivity,
        pre_grasp_gripper_threshold_deg=args.pre_grasp_gripper_threshold_deg,
        proprio_perturb_deg=args.proprio_perturb_deg,
    )


if __name__ == "__main__":
    main()
