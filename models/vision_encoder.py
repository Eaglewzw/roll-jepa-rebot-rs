import math

import torch
from torch import nn
from torchvision.models import resnet18


def build_2d_sincos_pos_embed(height, width, dim):
    if dim % 4 != 0:
        raise ValueError(f"2D SinCos pos embed dim must be divisible by 4, got {dim}")
    quarter = dim // 4
    omega = torch.arange(quarter, dtype=torch.float32) / float(quarter)
    omega = 1.0 / (10000.0 ** omega)

    grid_y = torch.arange(height, dtype=torch.float32)
    grid_x = torch.arange(width, dtype=torch.float32)
    mesh_y, mesh_x = torch.meshgrid(grid_y, grid_x, indexing="ij")

    out_y = mesh_y.reshape(-1, 1) * omega.reshape(1, -1)
    out_x = mesh_x.reshape(-1, 1) * omega.reshape(1, -1)
    pos_embed = torch.cat(
        [torch.sin(out_y), torch.cos(out_y), torch.sin(out_x), torch.cos(out_x)],
        dim=1,
    )
    return pos_embed.unsqueeze(0)


class SpatialSoftmax(nn.Module):
    def __init__(self, height=7, width=7, temperature=1.0, learnable_temperature=False):
        super().__init__()
        self.height = int(height)
        self.width = int(width)
        if learnable_temperature:
            self.log_temperature = nn.Parameter(
                torch.tensor(math.log(float(temperature)), dtype=torch.float32)
            )
        else:
            self.register_buffer(
                "log_temperature",
                torch.tensor(math.log(float(temperature)), dtype=torch.float32),
                persistent=False,
            )
        pos_x, pos_y = self._make_grid(self.height, self.width)
        self.register_buffer("pos_x", pos_x, persistent=False)
        self.register_buffer("pos_y", pos_y, persistent=False)

    @staticmethod
    def _make_grid(height, width):
        xs = torch.linspace(-1.0, 1.0, width, dtype=torch.float32)
        ys = torch.linspace(-1.0, 1.0, height, dtype=torch.float32)
        mesh_y, mesh_x = torch.meshgrid(ys, xs, indexing="ij")
        return mesh_x.reshape(1, 1, -1), mesh_y.reshape(1, 1, -1)

    def forward(self, feature_map):
        batch, channels, height, width = feature_map.shape
        if height == self.height and width == self.width:
            pos_x = self.pos_x
            pos_y = self.pos_y
        else:
            pos_x, pos_y = self._make_grid(height, width)
            pos_x = pos_x.to(device=feature_map.device)
            pos_y = pos_y.to(device=feature_map.device)

        temperature = self.log_temperature.exp().clamp_min(1e-3)
        logits = feature_map.float().reshape(batch, channels, height * width) / temperature
        attention = torch.softmax(logits, dim=-1)
        expected_x = torch.sum(attention * pos_x, dim=-1)
        expected_y = torch.sum(attention * pos_y, dim=-1)
        return torch.cat([expected_x, expected_y], dim=-1)


class ConcatSelfAttentionAdapter(nn.Module):
    def __init__(self, feat_dim, embed_dim, query_num, depth, num_heads, dropout):
        super().__init__()
        self.query_num = query_num
        self.input_norm = nn.LayerNorm(feat_dim)
        self.feature_proj = nn.Linear(feat_dim, embed_dim)
        self.query_tokens = nn.Parameter(torch.empty(1, query_num, embed_dim))
        nn.init.trunc_normal_(self.query_tokens, std=0.02)
        layer = nn.TransformerEncoderLayer(
            embed_dim,
            num_heads,
            embed_dim * 4,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.self_attention = nn.TransformerEncoder(
            layer, depth, enable_nested_tensor=False
        )
        self.norm = nn.LayerNorm(embed_dim)

    def forward(self, features):
        features = self.feature_proj(self.input_norm(features))
        queries = self.query_tokens.expand(features.shape[0], -1, -1)
        joined = torch.cat([queries, features], dim=1)
        joined = self.self_attention(joined)
        return self.norm(joined[:, :self.query_num])


class ResNet18AdapterEncoder(nn.Module):
    def __init__(self, config):
        super().__init__()
        encoder_config = config.model.vision_encoder
        adapter_config = config.model.adapter
        self.embed_dim = config.model.embed_dim
        self.feature_dim = self.embed_dim
        query_num = adapter_config.get("query_num", 1)
        depth = adapter_config.get("depth", 2)
        num_heads = adapter_config.get("num_heads", 8)
        if not isinstance(query_num, int) or query_num <= 0:
            raise ValueError("model.adapter.query_num must be a positive integer")
        if self.embed_dim % num_heads:
            raise ValueError("model.embed_dim must be divisible by model.adapter.num_heads")
        weights = "DEFAULT" if encoder_config.get("pretrained", False) else None
        self.backbone = resnet18(weights=weights)
        self.backbone.avgpool = nn.Identity()
        self.backbone.fc = nn.Identity()
        feat_dim = self.backbone.layer4[-1].conv2.out_channels

        self.use_2d_pos_embed = bool(encoder_config.get("use_2d_pos_embed", False))
        if self.use_2d_pos_embed:
            self.register_buffer(
                "pos_embed_2d",
                build_2d_sincos_pos_embed(7, 7, feat_dim),
                persistent=False,
            )

        self.use_spatial_softmax = bool(encoder_config.get("use_spatial_softmax", False))
        self.spatial_softmax_channels = int(encoder_config.get("spatial_softmax_channels", 64))
        if self.use_spatial_softmax:
            if self.spatial_softmax_channels <= 0:
                raise ValueError("model.vision_encoder.spatial_softmax_channels must be positive")
            self.spatial_conv = nn.Conv2d(feat_dim, self.spatial_softmax_channels, kernel_size=1)
            self.spatial_softmax = SpatialSoftmax(
                height=7,
                width=7,
                temperature=float(encoder_config.get("spatial_softmax_temperature", 1.0)),
                learnable_temperature=bool(
                    encoder_config.get("spatial_softmax_learnable_temperature", False)
                ),
            )
            spatial_dim = 2 * self.spatial_softmax_channels
            self.spatial_fusion = nn.Sequential(
                nn.LayerNorm(self.embed_dim + spatial_dim),
                nn.Linear(self.embed_dim + spatial_dim, self.embed_dim),
            )

        self.adapter = ConcatSelfAttentionAdapter(
            feat_dim=feat_dim,
            embed_dim=self.embed_dim,
            query_num=query_num,
            depth=depth,
            num_heads=num_heads,
            dropout=config.model.vision_dropout,
        )

    def forward(self, pixel_values):
        backbone = self.backbone
        features = backbone.conv1(pixel_values)
        features = backbone.bn1(features)
        features = backbone.relu(features)
        features = backbone.maxpool(features)
        features = backbone.layer1(features)
        features = backbone.layer2(features)
        features = backbone.layer3(features)
        feat_map = backbone.layer4(features)

        _, _, height, width = feat_map.shape
        tokens = feat_map.flatten(2).transpose(1, 2)
        if self.use_2d_pos_embed:
            if height == 7 and width == 7:
                pos_embed = self.pos_embed_2d
            else:
                pos_embed = build_2d_sincos_pos_embed(height, width, tokens.shape[-1]).to(
                    device=tokens.device
                )
            tokens = tokens + pos_embed.to(dtype=tokens.dtype)

        adapter_out = self.adapter(tokens)
        if adapter_out.shape[1] == 1:
            pooled = adapter_out.squeeze(1)
        else:
            pooled = adapter_out.mean(dim=1)

        if self.use_spatial_softmax:
            spatial_coords = self.spatial_softmax(self.spatial_conv(feat_map))
            fused = torch.cat([pooled, spatial_coords.to(dtype=pooled.dtype)], dim=1)
            return self.spatial_fusion(fused)
        return pooled


def create_vision_encoder(config):
    if config.model.vision_encoder.get("type") != "resnet18":
        raise ValueError("This version only supports vision_encoder.type=resnet18")
    return ResNet18AdapterEncoder(config)
