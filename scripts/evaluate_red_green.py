"""Reproduce the V4 offline metrics for the supplied Roll-JEPA checkpoints."""

import argparse
import csv
import sys
from pathlib import Path

import numpy as np
import torch
from omegaconf import OmegaConf
from torch.utils.data import DataLoader

from dataloader.libero_dataset import collate_fn, create_jepa_dataset
from models.losses import jepa_action_loss
from models.policy import create_jepa_model
from utils.training import set_seed, validate_proprio_mode


@torch.inference_mode()
def evaluate(path, device):
    cfg = OmegaConf.load(path.parent / "config_roll_jepa.yaml")
    cfg.dataset.data_mode = "val"
    cfg.model.vision_encoder.pretrained = False
    dataset = create_jepa_dataset(cfg)
    try:
        if len(dataset.episodes) != 11 or len(dataset) != 6078 or not all(
            "demo_val" in Path(p).parts for p, _, _ in dataset.episodes
        ):
            raise ValueError("Expected the 11 V4 validation episodes and 6,078 observations")
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        validate_proprio_mode(cfg, checkpoint)
        if checkpoint["task_names"] != dataset.task_names:
            raise ValueError("Task names differ between checkpoint and dataset")
        model = create_jepa_model(cfg, dataset.task_names, cfg.dataset.norm_stats_path)
        model.load_state_dict(checkpoint["model_state_dict"], strict=True)
        model.to(device).eval()
        epoch = checkpoint["epoch"]
        del checkpoint

        # The official loss calls the action head for the current and next windows.
        # Read the first prediction without changing the training model.
        predictions = []
        model.action_output.register_forward_hook(lambda module, inputs, x: predictions.append(x))
        keys = ("current_action_loss", "next_action_loss", "future_feature_loss")
        masks = ("action_mask", "next_action_mask", "future_observation_mask")
        sums, counts = np.zeros(3), np.zeros(3)
        errors, valid = [], []
        loader = DataLoader(dataset, batch_size=cfg.training.batch_size, shuffle=False,
                            num_workers=4, collate_fn=collate_fn)
        for batch in loader:
            predictions.clear()
            loss, parts = jepa_action_loss(model, batch, cfg)
            if len(predictions) != 2 or not torch.isfinite(loss):
                raise ValueError("Invalid loss or unexpected number of action predictions")
            target = batch["action_sequence"]
            action = model.denormalize_action(predictions[0].reshape(target.shape)).cpu()
            errors.append((action - target).abs().numpy())
            valid.append(batch["action_mask"].numpy())
            n = np.array([batch[k].sum().item() for k in masks])
            sums += n * np.array([parts[k].item() for k in keys])
            counts += n

        err = np.concatenate(errors).astype("float64")
        mask = np.concatenate(valid).astype(bool)
        if not mask[:, 0].all() or not np.isfinite(err).all() or not counts.all():
            raise ValueError("Invalid validation data or predictions")
        values = sums / counts
        total = values @ [1, cfg.training.lambda_next_action, cfg.training.lambda_future_feature]
        actions = err[mask]
        return dict(
            epoch=epoch, validation_loss=total, **dict(zip(keys, values)),
            arm_mae_deg=actions[:, :6].mean(), gripper_mae_deg=actions[:, 6].mean(),
            arm_first_deg=err[:, 0, :6].mean(), gripper_first_deg=err[:, 0, 6].mean(),
        )
    finally:
        dataset.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoints", type=Path, nargs="+")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    torch.set_num_threads(3)
    set_seed(8)
    writer = None
    for path in args.checkpoints:
        row = evaluate(path, args.device)
        if writer is None:
            writer = csv.DictWriter(sys.stdout, fieldnames=row.keys(), lineterminator="\n")
            writer.writeheader()
        writer.writerow(row)


if __name__ == "__main__":
    main()
