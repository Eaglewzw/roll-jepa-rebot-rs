import torch
from torch import nn
from torchvision.models import resnet18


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
        self.adapter = ConcatSelfAttentionAdapter(
            feat_dim=self.backbone.layer4[-1].conv2.out_channels,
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
        features = backbone.layer4(features)
        features = features.flatten(2).transpose(1, 2)
        return self.adapter(features).squeeze(1)


def create_vision_encoder(config):
    if config.model.vision_encoder.get("type") != "resnet18":
        raise ValueError("This version only supports vision_encoder.type=resnet18")
    return ResNet18AdapterEncoder(config)
