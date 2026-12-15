import math
import random

import numpy as np
import torch


class LinearWarmupCosineLR(torch.optim.lr_scheduler.LRScheduler):
    """Ramp each group to its configured LR, then decay to a shared minimum."""

    def __init__(self, optimizer, warmup_steps, total_steps, lr_min):
        self.warmup_steps = warmup_steps
        self.total_steps = total_steps
        self.lr_min = lr_min
        super().__init__(optimizer)

    def get_lr(self):
        # PyTorch initializes last_epoch to 0 before the first optimizer update.
        step = self.last_epoch + 1
        if step <= self.warmup_steps:
            return [lr * (step / self.warmup_steps) for lr in self.base_lrs]
        if step >= self.total_steps:
            return [self.lr_min] * len(self.base_lrs)
        progress = (step - self.warmup_steps) / (self.total_steps - self.warmup_steps)
        factor = 0.5 * (1.0 + math.cos(math.pi * progress))
        return [self.lr_min + (lr - self.lr_min) * factor for lr in self.base_lrs]


def create_lr_scheduler(optimizer, warmup_steps, total_steps, lr_min):
    if type(warmup_steps) is not int or not 0 <= warmup_steps <= total_steps:
        raise ValueError(f"training.warmup_steps must be an integer in [0, {total_steps}]")
    if warmup_steps == 0:
        return torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=total_steps, eta_min=lr_min
        )
    return LinearWarmupCosineLR(optimizer, warmup_steps, total_steps, lr_min)


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def validate_proprio_mode(config, checkpoint):
    if "use_proprio" not in checkpoint:
        raise ValueError("Missing use_proprio in checkpoint. Select a checkpoint from this version.")
    saved = checkpoint["use_proprio"]
    if config.model.use_proprio is not saved:
        raise ValueError(
            f"Checkpoint use_proprio={saved}, config model.use_proprio={config.model.use_proprio}. "
            "Use the YAML saved with this checkpoint."
        )


def save_checkpoint(path, model, optimizer, scheduler, epoch, global_step, task_names, ema_helper=None,
                    backbone_unfreeze_epoch=None):
    checkpoint = {
        "epoch": epoch,
        "use_proprio": model.use_proprio,
        "global_step": global_step,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict(),
        "task_names": list(task_names),
    }
    if backbone_unfreeze_epoch is not None:
        checkpoint["backbone_unfreeze_epoch"] = backbone_unfreeze_epoch
    if ema_helper is not None:
        checkpoint["ema_state_dict"] = ema_helper.state_dict()
    torch.save(checkpoint, path)
