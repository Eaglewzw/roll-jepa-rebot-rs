import torch
import torch.nn.functional as F


def elementwise_loss(prediction, target, loss_type):
    prediction = prediction.float()
    target = target.float()
    if loss_type == "l1":
        return F.l1_loss(prediction, target, reduction="none")
    if loss_type in ("l2", "mse"):
        return F.mse_loss(prediction, target, reduction="none")
    raise ValueError(f"Unsupported regression loss: {loss_type}")


def action_regression_loss(
    prediction, target, mask, loss_type, use_action_mask, sample_weights=None
):
    per_timestep = elementwise_loss(prediction, target, loss_type).mean(dim=2)
    if sample_weights is None:
        if use_action_mask:
            mask = mask.float()
            return (per_timestep * mask).sum() / mask.sum().clamp_min(1.0)
        return per_timestep.mean()

    weights = sample_weights.float().unsqueeze(1)
    if use_action_mask:
        weights = weights * mask.float()
        return (per_timestep * weights).sum() / weights.sum().clamp_min(1.0)
    return (per_timestep * weights).sum() / (
        weights.sum().clamp_min(1.0) * per_timestep.shape[1]
    )


def feature_regression_loss(prediction, target, mask, loss_type):
    per_sample = elementwise_loss(prediction, target, loss_type).mean(dim=1)
    mask = mask.float()
    return (per_sample * mask).sum() / mask.sum().clamp_min(1.0)


def _compute_gripper_change_weights(raw_actions, clean_state, action_mask, weight, threshold_deg):
    if weight == 1.0 or clean_state is None:
        return None
    ref_grip = clean_state.float()
    if ref_grip.ndim == 2:
        ref_grip = ref_grip.unsqueeze(1)
    delta_grip = (raw_actions.float()[..., 6] - ref_grip[..., 6]).abs()
    delta_grip = delta_grip * action_mask.float()
    max_delta = delta_grip.max(dim=1).values
    return torch.where(
        max_delta > threshold_deg,
        torch.full_like(max_delta, float(weight)),
        torch.ones_like(max_delta),
    )


def _inject_proprio_noise(state, noise_arm, noise_gripper):
    if noise_arm <= 0.0 and noise_gripper <= 0.0:
        return state
    std = torch.tensor(
        [noise_arm] * 6 + [noise_gripper],
        device=state.device,
        dtype=state.dtype,
    ).view(1, 1, 7)
    return state + torch.randn_like(state) * std


def jepa_action_loss(model, batch, config):
    device = model.action_min.device
    pixel_values = batch["pixel_values"].to(device, non_blocking=True)
    future_pixel_values = batch["future_pixel_values"].to(device, non_blocking=True)
    clean_state = clean_future_state = None
    if model.use_proprio:
        clean_state = batch["state"].to(device, non_blocking=True)
        clean_future_state = batch["future_state"].to(device, non_blocking=True)
    task_ids = batch["task_id"].to(device, non_blocking=True)
    raw_actions = batch["action_sequence"].to(device)
    raw_next_actions = batch["next_action_sequence"].to(device)
    action_mask = batch["action_mask"].to(device)
    next_action_mask = batch["next_action_mask"].to(device)

    input_state = clean_state
    input_future_state = clean_future_state
    drop_t = drop_f = None

    if model.training and model.use_proprio:
        noise_arm = float(config.training.get("proprio_noise_std_arm", 0.0))
        noise_gripper = float(config.training.get("proprio_noise_std_gripper", 0.0))
        input_state = _inject_proprio_noise(clean_state, noise_arm, noise_gripper)
        input_future_state = _inject_proprio_noise(
            clean_future_state, noise_arm, noise_gripper
        )
        p_drop = float(config.training.get("proprio_dropout", 0.0))
        if p_drop > 0.0:
            batch_size = clean_state.shape[0]
            drop_t = torch.rand(batch_size, device=device) < p_drop
            drop_f = torch.rand(batch_size, device=device) < p_drop

    if getattr(model, "action_mode", "absolute") == "delta_arm_abs_gripper":
        ref_t = input_state
        ref_f = input_future_state
        if drop_t is not None:
            ref_t = torch.where(drop_t[:, None, None], clean_state, input_state)
        if drop_f is not None:
            ref_f = torch.where(drop_f[:, None, None], clean_future_state, input_future_state)
        actions_target = model.normalize_action(model.to_target_action(raw_actions, ref_t))
        next_actions_target = model.normalize_action(
            model.to_target_action(raw_next_actions, ref_f)
        )
        actions_bptt = model.normalize_action(
            model.to_target_action(raw_actions, clean_state)
        )
    else:
        actions_target = model.normalize_action(raw_actions)
        next_actions_target = model.normalize_action(raw_next_actions)
        actions_bptt = actions_target

    features_t = model.encode(pixel_values)
    features_future = model.encode(future_pixel_values)
    predictions_t = model.predict(
        features_t, input_state, task_ids, actions_bptt, proprio_drop_mask=drop_t
    )
    next_action_prediction = model.predict_action(
        features_future, input_future_state, task_ids, proprio_drop_mask=drop_f
    )

    loss_type = config.training.action_loss
    use_action_mask = config.training.get("use_action_mask", True)
    grip_weight = float(config.training.get("gripper_change_weight", 1.0))
    grip_threshold = float(config.training.get("gripper_change_threshold_deg", 10.0))
    cur_weights = _compute_gripper_change_weights(
        raw_actions, clean_state, action_mask, grip_weight, grip_threshold
    )
    next_weights = _compute_gripper_change_weights(
        raw_next_actions, clean_future_state, next_action_mask, grip_weight, grip_threshold
    )

    current_action_loss = action_regression_loss(
        predictions_t["action"],
        actions_target,
        action_mask,
        loss_type,
        use_action_mask,
        sample_weights=cur_weights,
    )
    next_action_loss = action_regression_loss(
        next_action_prediction,
        next_actions_target,
        next_action_mask,
        loss_type,
        use_action_mask,
        sample_weights=next_weights,
    )
    future_feature_loss = feature_regression_loss(
        predictions_t["future_features"],
        features_future,
        batch["future_observation_mask"].to(device),
        config.training.future_feature_loss,
    )
    total_loss = (
        current_action_loss
        + config.training.lambda_next_action * next_action_loss
        + config.training.lambda_future_feature * future_feature_loss
    )
    return total_loss, {
        "current_action_loss": current_action_loss.detach(),
        "next_action_loss": next_action_loss.detach(),
        "future_feature_loss": future_feature_loss.detach(),
    }
