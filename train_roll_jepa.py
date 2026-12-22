import argparse
from datetime import datetime
from pathlib import Path

import torch
from omegaconf import OmegaConf
from torch.utils.data import DataLoader

from dataloader.libero_dataset import collate_fn, create_jepa_dataset
from models.losses import jepa_action_loss
from models.policy import create_jepa_model
from utils.training import create_lr_scheduler, save_checkpoint, set_seed, validate_proprio_mode


def get_backbone_unfreeze_epoch(config):
    encoder_config = config.model.vision_encoder
    unfreeze_epoch = encoder_config.get("unfreeze_epoch", 1)
    if type(unfreeze_epoch) is not int or unfreeze_epoch < 1:
        raise ValueError("model.vision_encoder.unfreeze_epoch must be a positive integer")
    if unfreeze_epoch > 1 and not encoder_config.get("pretrained", False):
        raise ValueError("unfreeze_epoch > 1 requires model.vision_encoder.pretrained=true")
    return unfreeze_epoch


def set_backbone_frozen(model, frozen):
    for backbone in model.iter_vision_backbones():
        for parameter in backbone.parameters():
            parameter.requires_grad = not frozen
        backbone.eval() if frozen else backbone.train()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="./configs/libero_unfreeze30_roll_jepa.yaml")
    parser.add_argument("--save_dir", default="./checkpoints")
    parser.add_argument("--run_name", default=None)
    parser.add_argument("--resume", default=None)
    parser.add_argument("--stop_epoch", type=int, default=None)
    parser.add_argument("--max_batches", type=int, default=0)
    parser.add_argument("--batch_size", type=int, default=None)
    parser.add_argument("--num_workers", type=int, default=None)
    parser.add_argument("--seed", type=int, default=8)
    args = parser.parse_args()

    set_seed(args.seed)
    config = OmegaConf.load(args.config)
    unfreeze_epoch = get_backbone_unfreeze_epoch(config)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
        torch.set_float32_matmul_precision("high")
    dataset = create_jepa_dataset(config)
    batch_size = args.batch_size or config.training.batch_size
    num_workers = config.system.num_workers if args.num_workers is None else args.num_workers
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=config.system.pin_memory,
        drop_last=True,
        collate_fn=collate_fn,
        persistent_workers=num_workers > 0 and config.system.get("persistent_workers", True),
        prefetch_factor=config.system.get("prefetch_factor", 4) if num_workers > 0 else None,
    )
    model = create_jepa_model(config, dataset.task_names, config.dataset.norm_stats_path)
    # AdamW allocates its moments in the parameter dtype.
    model.to(device=device, dtype=torch.float32)
    model.train()
    action_parameters = [
        parameter
        for module in (model.action_mlp, model.action_output_norm, model.action_output)
        for parameter in module.parameters()
        if parameter.requires_grad
    ]
    future_feature_parameters = [
        parameter
        for module in (
            model.future_action_projection,
            model.future_feature_mlp,
            model.future_feature_output_norm,
            model.future_feature_output,
        )
        for parameter in module.parameters()
        if parameter.requires_grad
    ]
    head_parameter_ids = {
        id(parameter) for parameter in action_parameters + future_feature_parameters
    }
    shared_parameters = [
        parameter for parameter in model.parameters()
        if parameter.requires_grad and id(parameter) not in head_parameter_ids
    ]
    trainable_parameters = shared_parameters + action_parameters + future_feature_parameters
    optimizer = torch.optim.AdamW(
        [
            {
                "params": shared_parameters,
                "lr": config.training.vision_learning_rate,
                "group_name": "vision",
            },
            {
                "params": action_parameters,
                "lr": config.training.get(
                    "action_learning_rate", config.training.vision_learning_rate
                ),
                "group_name": "action",
            },
            {
                "params": future_feature_parameters,
                "lr": config.training.get(
                    "future_feature_learning_rate", config.training.vision_learning_rate
                ),
                "group_name": "future_feature",
            },
        ],
        betas=tuple(config.training.betas),
        weight_decay=config.training.weight_decay,
        fused=device.type == "cuda",
    )
    warmup_steps = config.training.get("warmup_steps", 0)
    total_steps = config.training.epochs * len(loader)
    scheduler = create_lr_scheduler(optimizer, warmup_steps, total_steps, config.training.lr_min)

    start_epoch = 0
    global_step = 0
    if args.resume:
        checkpoint = torch.load(args.resume, map_location="cpu", weights_only=False)
        validate_proprio_mode(config, checkpoint)
        if list(checkpoint["task_names"]) != list(dataset.task_names):
            raise ValueError("Checkpoint task names do not match the joint dataset")
        schedule_state = checkpoint["scheduler_state_dict"]
        saved_warmup = schedule_state.get("warmup_steps", 0)
        if saved_warmup != warmup_steps:
            raise ValueError(
                f"Checkpoint uses warmup_steps={saved_warmup}, config uses {warmup_steps}. "
                "Resume with the saved training configuration."
            )
        saved_unfreeze_epoch = checkpoint.get("backbone_unfreeze_epoch", 1)
        if saved_unfreeze_epoch != unfreeze_epoch:
            raise ValueError(
                f"Checkpoint uses unfreeze_epoch={saved_unfreeze_epoch}, config uses {unfreeze_epoch}. "
                "Resume with the saved training configuration."
            )
        model.load_state_dict(checkpoint["model_state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        scheduler.load_state_dict(schedule_state)
        start_epoch = checkpoint["epoch"]
        global_step = checkpoint["global_step"]

    run_name = args.run_name or datetime.now().strftime("roll_jepa_%Y%m%d_%H%M%S")
    run_dir = Path(args.save_dir) / run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    OmegaConf.save(config, run_dir / "config_roll_jepa.yaml")
    end_epoch = min(config.training.epochs, args.stop_epoch or config.training.epochs)
    print(
        f"device={device}, params={model.action_output.weight.dtype}, bf16_autocast={use_bf16}, "
        f"fused_adamw={optimizer.param_groups[0]['fused']}, use_proprio={model.use_proprio}, state_dim={model.state_dim}, "
        f"suites={list(config.dataset.task_suites)}, "
        f"episodes={len(dataset.episodes)}, frames={len(dataset)}, "
        f"tasks={len(dataset.task_names)}, latent_dim={model.latent_dim}, "
        f"action_mlp_input_dim={model.action_mlp_input_dim}, "
        f"future_feature_mlp_input_dim={model.future_feature_mlp_input_dim}, "
        f"future_rollout_steps={model.future_rollout_steps}, "
        f"future_action_chunk_size={model.future_action_chunk_size}, output={run_dir}"
    )

    print(
        f"vision_dropout={config.model.vision_dropout} "
        f"action_dropout={config.model.action_dropout} "
        f"future_feature_dropout={config.model.future_feature_dropout}"
    )
    print(f"warmup_steps={warmup_steps} total_steps={total_steps} global_step={global_step}")
    print(
        f"pretrained_backbone={config.model.vision_encoder.get('pretrained', False)} "
        f"unfreeze_epoch={unfreeze_epoch}"
    )
    print(" ".join(f"lr_{group['group_name']}={group['lr']:.3e}" for group in optimizer.param_groups))

    for epoch in range(start_epoch, end_epoch):
        model.train()
        backbone_frozen = epoch + 1 < unfreeze_epoch
        set_backbone_frozen(model, backbone_frozen)
        if epoch == start_epoch or epoch + 1 == unfreeze_epoch:
            print(f"epoch={epoch + 1} backbone_frozen={backbone_frozen}")
        epoch_loss = torch.zeros((), device=device)
        batches = 0
        for batch_index, batch in enumerate(loader):
            if args.max_batches > 0 and batch_index >= args.max_batches:
                break
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                loss, info = jepa_action_loss(model, batch, config)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                trainable_parameters, config.training.grad_clip_norm
            )
            optimizer.step()
            global_step += 1
            batches += 1
            epoch_loss += loss.detach()
            if global_step % 20 == 0 or global_step in (1, warmup_steps, total_steps):
                print(
                    f"epoch={epoch + 1} step={global_step} loss={float(loss.detach()):.6f} "
                    f"action={info['current_action_loss']:.6f} "
                    f"next_action={info['next_action_loss']:.6f} "
                    f"future_feature={info['future_feature_loss']:.6f} "
                    f"lr_vision={optimizer.param_groups[0]['lr']:.3e} "
                    f"lr_action={optimizer.param_groups[1]['lr']:.3e} "
                    f"lr_future={optimizer.param_groups[2]['lr']:.3e}"
                )
            scheduler.step()
        if batches == 0:
            raise RuntimeError("No training batches were produced")
        print(f"epoch={epoch + 1} mean_loss={float(epoch_loss / batches):.6f}")

        if (epoch + 1) % config.training.save_interval_epoch == 0 or (epoch + 1) == end_epoch:
            checkpoint_path = run_dir / f"checkpoint_epoch_{epoch + 1}.pt"
            save_checkpoint(
                checkpoint_path, model, optimizer, scheduler, epoch + 1,
                global_step, dataset.task_names,
                backbone_unfreeze_epoch=unfreeze_epoch
            )
            print(f"Saved {checkpoint_path}")


if __name__ == "__main__":
    main()
