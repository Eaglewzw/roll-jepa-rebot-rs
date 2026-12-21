import argparse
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


def evaluate(config_path: str, checkpoint_path: str, output_json: str | None, batch_size: int, num_workers: int):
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

            pred_deg = model.denormalize_action(pred_norm).float().cpu()
            target_deg = batch["action_sequence"].float().cpu()
            mask = batch["action_mask"].float().cpu()  # (B, T)
            abs_err = (pred_deg - target_deg).abs()  # (B, T, 7)

            # Step 0
            mask_s0 = mask[:, 0]
            step0_err_sum += (abs_err[:, 0, :] * mask_s0[:, None]).sum(dim=0, dtype=torch.float64)
            step0_count += float(mask_s0.sum().item())

            # Execution chunk (first chunk_horizon steps)
            h = min(chunk_horizon, action_chunk_size)
            mask_ch = mask[:, :h]
            chunk_err_sum += (abs_err[:, :h, :] * mask_ch[:, :, None]).sum(dim=(0, 1), dtype=torch.float64)
            chunk_count += float(mask_ch.sum().item())

            # Full 16-step chunk
            full_err_sum += (abs_err * mask[:, :, None]).sum(dim=(0, 1), dtype=torch.float64)
            full_count += float(mask.sum().item())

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
    args = parser.parse_args()
    evaluate(args.config, args.checkpoint, args.output_json, args.batch_size, args.num_workers)


if __name__ == "__main__":
    main()
