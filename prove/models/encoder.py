"""Temporal feature pyramid and position encoding."""

import math

import torch
import torch.nn.functional as F
from torch import nn


class PositionEmbeddingSine(nn.Module):
    """Combine sinusoidal temporal positions and learned duration embeddings."""
    def __init__(self, num_pos_feats=64, temperature=10000, normalize=False, scale=None, max_duration=256):
        super().__init__()
        self.num_pos_feats = num_pos_feats
        self.temperature = temperature
        self.normalize = normalize
        if scale is not None and normalize is False:
            raise ValueError("normalize should be True if scale is passed")
        if scale is None:
            scale = 2 * math.pi
        self.scale = scale
        self.max_duration = max_duration
        self.duration_embed_layer = nn.Linear(self.max_duration, self.max_duration)

    def forward(self, mask, duration):
        not_mask = ~mask
        x_embed = not_mask.cumsum(1, dtype=torch.float32)
        if self.normalize:
            eps = 1e-6
            x_embed = (x_embed - 0.5) / (x_embed[:, -1:] + eps) * self.scale

        dim_t = torch.arange(self.num_pos_feats, dtype=torch.float32, device=mask.device)
        dim_t = self.temperature ** (2 * (dim_t // 2) / self.num_pos_feats)
        pos_x = x_embed[:, :, None] / dim_t
        pos_x = torch.stack((pos_x[:, :, 0::2].sin(), pos_x[:, :, 1::2].cos()), dim=3).flatten(2)

        dur_embed = self.duration_embedding(duration).reshape(-1,1,self.max_duration).expand_as(pos_x)
        pos = torch.cat((pos_x, dur_embed), dim=2).permute(0, 2, 1)
        return pos

    def duration_embedding(self, durations):
        out = torch.zeros(len(durations), self.max_duration, device=durations.device)
        durations = durations.int()
        for ii in range(len(durations)):
            out[ii, :durations[ii]] = 1
        out = self.duration_embed_layer(out)
        return out


class BaseEncoder(nn.Module):
    def __init__(self, levels, input_dim, hidden_dim):
        super().__init__()
        projections = [nn.Sequential(nn.Conv1d(input_dim, hidden_dim, 1), nn.GroupNorm(32, hidden_dim))]
        for level in range(1, levels):
            channels = input_dim if level == 1 else hidden_dim
            projections.append(nn.Sequential(
                nn.Conv1d(channels, hidden_dim, 3, stride=2, padding=1),
                nn.GroupNorm(32, hidden_dim),
            ))
        self.input_proj = nn.ModuleList(projections)
        self.pos_embed = PositionEmbeddingSine(hidden_dim // 2, normalize=True, max_duration=hidden_dim // 2)
        for projection in self.input_proj:
            nn.init.xavier_uniform_(projection[0].weight)
            nn.init.zeros_(projection[0].bias)

    def forward(self, features, padding, duration):
        features = features.transpose(1, 2)
        sources, masks, positions = [], [], []
        for level, projection in enumerate(self.input_proj):
            source = projection(features if level < 2 else sources[-1])
            mask = padding if level == 0 else F.interpolate(
                padding[None].float(), size=source.shape[-1:]
            )[0].bool()
            sources.append(source)
            masks.append(mask)
            positions.append(self.pos_embed(mask, duration).to(source.dtype))
        return sources, masks, positions
