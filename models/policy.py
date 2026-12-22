import json

import torch
from torch import nn

from models.vision_encoder import create_vision_encoder
from utils.image_preprocess_roll_jepa import IMAGENET_MEAN, IMAGENET_STD


class CNNBPTTPolicy(nn.Module):
    def __init__(self, config, task_names, norm_stats_path):
        super().__init__()
        self.config = config
        self.task_names = list(task_names)
        self.action_chunk_size = config.common.action_chunk_size
        self.action_dim = config.common.action_dim
        self.action_mode = str(config.common.get("action_mode", "absolute"))
        if self.action_mode not in ("absolute", "delta_arm_abs_gripper"):
            raise ValueError(f"Unsupported common.action_mode: {self.action_mode}")
        self._last_state_for_denorm = None
        self.use_proprio = config.model.use_proprio
        if not isinstance(self.use_proprio, bool):
            raise ValueError("model.use_proprio must be a YAML boolean (true or false)")
        self.state_dim = config.common.state_dim if self.use_proprio else 0
        if self.use_proprio and self.state_dim != 7:
            raise ValueError("This policy expects a 7D EEF pose (position and quaternion)")
        if self.action_mode == "delta_arm_abs_gripper" and (
            not self.use_proprio or self.action_dim != 7 or self.state_dim != 7
        ):
            raise ValueError(
                "delta_arm_abs_gripper requires use_proprio=true and 7D action/state"
            )
        self.camera_names = tuple(config.dataset.camera_names)
        self.num_cameras = len(self.camera_names)
        self.embed_dim = config.model.embed_dim
        self.separate_camera_encoders = bool(
            config.model.get("separate_camera_encoders", False)
        )
        if self.separate_camera_encoders:
            self.camera_encoders = nn.ModuleList(
                [create_vision_encoder(config) for _ in range(self.num_cameras)]
            )
            if any(enc.feature_dim != self.embed_dim for enc in self.camera_encoders):
                raise ValueError("model.embed_dim must match the CNN adapter output dimension")
        else:
            self.online_encoder = create_vision_encoder(config)
            if self.online_encoder.feature_dim != self.embed_dim:
                raise ValueError("model.embed_dim must match the CNN adapter output dimension")

        cross_view_cfg = config.model.get("cross_view_attention", {})
        self.cross_view_depth = int(cross_view_cfg.get("depth", 0)) if cross_view_cfg else 0
        if self.cross_view_depth > 0:
            cross_num_heads = int(cross_view_cfg.get("num_heads", 8))
            cross_dropout = float(cross_view_cfg.get("dropout", config.model.vision_dropout))
            self.camera_id_embedding = nn.Parameter(
                torch.empty(1, self.num_cameras, self.embed_dim)
            )
            nn.init.trunc_normal_(self.camera_id_embedding, std=0.02)
            cross_layer = nn.TransformerEncoderLayer(
                self.embed_dim,
                cross_num_heads,
                self.embed_dim * 4,
                dropout=cross_dropout,
                activation="gelu",
                batch_first=True,
                norm_first=True,
            )
            self.cross_view_attention = nn.TransformerEncoder(
                cross_layer, self.cross_view_depth, enable_nested_tensor=False
            )
            self.cross_view_norm = nn.LayerNorm(self.embed_dim)

        self.task_embedding = nn.Embedding(len(self.task_names), self.embed_dim)
        self.task_projection = nn.Linear(self.embed_dim, self.embed_dim)

        self.latent_dim = self.num_cameras * self.embed_dim
        self.action_mlp_input_dim = self.latent_dim + self.embed_dim + self.state_dim
        # Keep the original initialization order for seeded runs and optimizer checkpoints.
        # The chunk-sized BPTT projection replaces this layer below.
        self.future_action_projection = nn.Linear(
            self.action_chunk_size * self.action_dim, self.embed_dim
        )
        self.future_feature_mlp_input_dim = self.latent_dim + self.embed_dim
        self.mlp_input_dim = self.action_mlp_input_dim

        def build_mlp(hidden_dims, input_dim, config_name, *, dropout):
            hidden_dims = list(hidden_dims)
            if not hidden_dims or any(int(dim) <= 0 for dim in hidden_dims):
                raise ValueError(f"{config_name} must contain positive integers")
            layers = []
            for hidden_dim in hidden_dims:
                layers.extend([
                    nn.LayerNorm(input_dim),
                    nn.Linear(input_dim, int(hidden_dim)),
                    nn.GELU(),
                    nn.Dropout(dropout),
                ])
                input_dim = int(hidden_dim)
            return nn.Sequential(*layers), input_dim

        self.action_mlp, action_hidden_dim = build_mlp(
            config.model.action_mlp.hidden_dims,
            self.action_mlp_input_dim,
            "model.action_mlp.hidden_dims",
            dropout=config.model.action_dropout,
        )
        self.action_output_norm = nn.LayerNorm(action_hidden_dim)
        self.action_output = nn.Linear(
            action_hidden_dim, self.action_chunk_size * self.action_dim
        )
        self.future_feature_mlp, future_hidden_dim = build_mlp(
            config.model.future_feature_mlp.hidden_dims,
            self.future_feature_mlp_input_dim,
            "model.future_feature_mlp.hidden_dims",
            dropout=config.model.future_feature_dropout,
        )
        self.future_feature_output_norm = nn.LayerNorm(future_hidden_dim)
        self.future_feature_output = nn.Linear(future_hidden_dim, self.latent_dim)

        self.register_buffer(
            "image_mean", torch.tensor(IMAGENET_MEAN).view(1, 1, 3, 1, 1),
            persistent=False,
        )
        self.register_buffer(
            "image_std", torch.tensor(IMAGENET_STD).view(1, 1, 3, 1, 1),
            persistent=False,
        )
        self.load_norm_stats(norm_stats_path)
        if hasattr(self, "register_load_state_dict_pre_hook"):
            self.register_load_state_dict_pre_hook(self._restore_legacy_norm_stats)
        else:
            # PyTorch 2.2 exposes the same hook through the internal API.
            self._register_load_state_dict_pre_hook(self._restore_legacy_norm_stats, with_module=True)
        bptt_config = config.model.get("future_feature_bptt", {})
        self.future_rollout_steps = int(bptt_config.get("steps", 4))
        self.future_action_chunk_size = int(bptt_config.get("action_chunk_size", 4))
        if self.future_rollout_steps <= 0 or self.future_action_chunk_size <= 0:
            raise ValueError("future_feature_bptt steps and action_chunk_size must be positive")
        expected_chunk_size = self.future_rollout_steps * self.future_action_chunk_size
        if self.action_chunk_size != expected_chunk_size:
            raise ValueError(
                f"common.action_chunk_size must equal BPTT steps × action_chunk_size "
                f"({self.future_rollout_steps} × {self.future_action_chunk_size} = "
                f"{expected_chunk_size}), got {self.action_chunk_size}"
            )
        self.future_action_projection = nn.Linear(
            self.future_action_chunk_size * self.action_dim, self.embed_dim
        )

    def load_norm_stats(self, path):
        dimensions = {"action": self.action_dim}
        if self.use_proprio:
            dimensions["proprio"] = self.state_dim
        self.norm_bounds = tuple(f"{name}_{bound}" for name in dimensions for bound in ("min", "max"))
        if path is None:
            for name, dim in dimensions.items():
                for bound in ("min", "max"):
                    self.register_buffer(f"{name}_{bound}", torch.zeros(dim, dtype=torch.float32))
            return
        with open(path, "r", encoding="utf-8") as file:
            stats = json.load(file)["libero"]
        for name, dim in dimensions.items():
            for bound in ("min", "max"):
                values = torch.tensor(stats[name][bound], dtype=torch.float32)
                if name == "proprio" and values.shape == (8,):
                    values = values[:self.state_dim].clone()
                if values.shape != (dim,):
                    raise ValueError(f"Expected {dim} values in {name}_{bound}, got {values.shape}")
                self.register_buffer(f"{name}_{bound}", values)

    @staticmethod
    def _restore_legacy_norm_stats(module, state_dict, prefix, local_metadata,
                                   strict, missing_keys, unexpected_keys, error_msgs):
        # Older checkpoints rounded normalization bounds along with the model weights.
        for name in module.norm_bounds:
            key = prefix + name
            saved = state_dict.get(key)
            if saved is None or saved.dtype not in (torch.bfloat16, torch.float16):
                continue
            precise = getattr(module, name)
            if not torch.equal(precise.to(saved), saved):
                error_msgs.append(f"{key}: configured bounds do not match the legacy checkpoint")
                continue
            state_dict[key] = precise

    def _apply(self, fn, recurse=True):
        names = ("image_mean", "image_std", *self.norm_bounds)
        fp32_buffers = {name: getattr(self, name) for name in names}
        super()._apply(fn, recurse)
        for name, original in fp32_buffers.items():
            setattr(self, name, original.to(device=self.action_output.weight.device, dtype=torch.float32))
        return self

    def normalize_pixel_values(self, pixel_values):
        if pixel_values.dtype != torch.uint8:
            return pixel_values
        image = pixel_values.float().div_(255.0)
        image = (image - self.image_mean) / self.image_std
        return image.to(self.action_output.weight.dtype)

    def _normalize(self, values, minimum, maximum):
        denominator = (maximum - minimum).clamp_min(1e-6)
        return 2.0 * (values - minimum) / denominator - 1.0

    def iter_vision_backbones(self):
        if self.separate_camera_encoders:
            return [encoder.backbone for encoder in self.camera_encoders]
        return [self.online_encoder.backbone]

    def to_target_action(self, abs_action, ref_state):
        if self.action_mode == "absolute":
            return abs_action
        if ref_state is None:
            raise ValueError("delta_arm_abs_gripper requires ref_state")
        ref = ref_state.to(device=abs_action.device, dtype=torch.float32)
        if ref.ndim == 2:
            ref = ref.unsqueeze(1)
        elif ref.ndim == 3 and ref.shape[1] != 1:
            ref = ref[:, :1, :]
        target = abs_action.float().clone()
        target[..., :6] = target[..., :6] - ref[..., :6]
        return target.to(dtype=abs_action.dtype)

    def normalize_action(self, action):
        return self._normalize(action.float(), self.action_min, self.action_max)

    def normalize_state(self, state):
        return self._normalize(state.float(), self.proprio_min, self.proprio_max)

    def denormalize_action(self, action, state=None):
        denominator = (self.action_max - self.action_min).clamp_min(1e-6)
        denorm = (action.float() + 1.0) * 0.5 * denominator + self.action_min
        if self.action_mode == "delta_arm_abs_gripper":
            ref = state if state is not None else self._last_state_for_denorm
            if ref is None:
                raise ValueError(
                    "delta_arm_abs_gripper requires state for denormalize_action"
                )
            ref = ref.to(device=denorm.device, dtype=torch.float32)
            if ref.ndim == 2:
                ref = ref.unsqueeze(1)
            elif ref.ndim == 3 and ref.shape[1] != 1:
                ref = ref[:, :1, :]
            denorm = denorm.clone()
            denorm[..., :6] = denorm[..., :6] + ref[..., :6]
        return denorm

    def encode(self, pixel_values):
        pixel_values = self.normalize_pixel_values(pixel_values)
        batch, cameras = pixel_values.shape[:2]
        if self.separate_camera_encoders:
            if cameras != self.num_cameras:
                raise ValueError(f"Expected {self.num_cameras} cameras, got {cameras}")
            per_camera = [
                encoder(pixel_values[:, idx])
                for idx, encoder in enumerate(self.camera_encoders)
            ]
            features = torch.stack(per_camera, dim=1)
        else:
            features = self.online_encoder(pixel_values.flatten(0, 1)).reshape(
                batch, cameras, self.embed_dim
            )
        if self.cross_view_depth > 0:
            features = features + self.camera_id_embedding.to(dtype=features.dtype)
            features = self.cross_view_norm(self.cross_view_attention(features))
        return features.reshape(batch, cameras * self.embed_dim)

    def _prepare_mlp_input(self, features, state, task_ids, proprio_drop_mask=None):
        task_features = self.task_projection(self.task_embedding(task_ids))
        inputs = [features.flatten(1), task_features]
        if self.use_proprio:
            if state is None or state.flatten(1).shape[1] != self.state_dim:
                raise ValueError(f"Expected {self.state_dim} proprio values per sample")
            norm_state = self.normalize_state(state.flatten(1)).to(dtype=features.dtype)
            if proprio_drop_mask is not None:
                keep_mask = (~proprio_drop_mask.to(device=norm_state.device, dtype=torch.bool)).to(
                    dtype=norm_state.dtype
                )
                norm_state = norm_state * keep_mask.unsqueeze(1)
            inputs.append(norm_state)
        return torch.cat(inputs, dim=1)

    def predict_action(self, features, state, task_ids, proprio_drop_mask=None):
        self._last_state_for_denorm = state.detach() if state is not None else None
        mlp_input = self._prepare_mlp_input(
            features, state, task_ids, proprio_drop_mask=proprio_drop_mask
        )
        hidden = self.action_output_norm(self.action_mlp(mlp_input))
        return self.action_output(hidden).reshape(
            features.shape[0], self.action_chunk_size, self.action_dim
        )

    def future_feature_step(self, features, action_sequence):
        expected_shape = (
            features.shape[0], self.future_action_chunk_size, self.action_dim
        )
        if tuple(action_sequence.shape) != expected_shape:
            raise ValueError(
                f"Expected action sequence shape {expected_shape}, got {tuple(action_sequence.shape)}"
            )
        action_features = self.future_action_projection(
            action_sequence.flatten(1).to(dtype=features.dtype)
        )
        mlp_input = torch.cat([features, action_features], dim=1)
        hidden = self.future_feature_output_norm(self.future_feature_mlp(mlp_input))
        return self.future_feature_output(hidden)

    def predict_future_feature(self, features, action_sequence):
        expected_shape = (features.shape[0], self.action_chunk_size, self.action_dim)
        if tuple(action_sequence.shape) != expected_shape:
            raise ValueError(
                f"Expected action sequence shape {expected_shape}, got {tuple(action_sequence.shape)}"
            )
        action_chunks = action_sequence.reshape(
            features.shape[0], self.future_rollout_steps,
            self.future_action_chunk_size, self.action_dim,
        )
        predicted_features = features
        for step_actions in action_chunks.unbind(dim=1):
            predicted_features = self.future_feature_step(predicted_features, step_actions)
        return predicted_features

    def predict(self, features, state, task_ids, action_sequence=None, proprio_drop_mask=None):
        self._last_state_for_denorm = state.detach() if state is not None else None
        future_features = None
        if action_sequence is not None:
            future_features = self.predict_future_feature(features, action_sequence)
        return {
            "action": self.predict_action(
                features, state, task_ids, proprio_drop_mask=proprio_drop_mask
            ),
            "future_features": future_features,
        }

    def forward(self, pixel_values, state, task_ids, action_sequence=None, proprio_drop_mask=None):
        return self.predict(
            self.encode(pixel_values),
            state,
            task_ids,
            action_sequence,
            proprio_drop_mask=proprio_drop_mask,
        )


def create_jepa_model(config, task_names, norm_stats_path):
    return CNNBPTTPolicy(config, task_names, norm_stats_path)
