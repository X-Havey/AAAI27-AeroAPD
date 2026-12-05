"""Parameter encoding and spatial decoding on the benchmark lattices."""

import math

import torch
from neuralop.models import TFNO
from torch import Tensor, nn
from torch.nn import functional as F


def _operator(shape: tuple[int, int, int], channels: int, layers: int) -> TFNO:
    return TFNO(
        n_modes=tuple(max(1, size // 2) for size in shape),
        in_channels=1,
        out_channels=channels,
        hidden_channels=channels,
        n_layers=layers,
        rank=0.1,
        factorization="Tucker",
        positional_embedding="grid",
    )


def _parameter_grid(vector: Tensor, shape: tuple[int, int, int]) -> Tensor:
    # The final cell is padding. Tile each cell, then crop to the target grid.
    grid = F.pad(vector, (0, 1)).reshape(vector.size(0), 1, 2, 3, 4)
    for axis, size in enumerate(shape, start=2):
        grid = grid.repeat_interleave(math.ceil(size / grid.size(axis)), dim=axis)
    return grid[:, :, :shape[0], :shape[1], :shape[2]]


class ParameterEncoder(nn.Module):
    def __init__(self, shape: tuple[int, int, int], width: int = 1024, n_tokens: int = 96):
        super().__init__()
        self.shape = shape
        self.operator = _operator(shape, channels=40, layers=3)
        pooled_shape = tuple(min(4, size) for size in shape)
        self.pool = nn.AdaptiveAvgPool3d(pooled_shape)
        pooled_width = 40 * math.prod(pooled_shape)
        hidden = min(2048, max(512, pooled_width // 2))
        self.to_features = nn.Sequential(
            nn.Flatten(1), nn.Linear(pooled_width, hidden), nn.GELU(),
            nn.Linear(hidden, width), nn.GELU(),
            nn.Linear(width, width), nn.GELU(), nn.LayerNorm(width),
        )
        self.token_queries = nn.Parameter(torch.empty(n_tokens, width))
        nn.init.trunc_normal_(self.token_queries, std=0.02)

    def forward(self, parameters: Tensor) -> Tensor:
        if parameters.ndim != 2 or parameters.size(1) != 23:
            raise ValueError("parameters must have shape (batch, 23)")
        grid = _parameter_grid(parameters, self.shape)
        features = self.to_features(self.pool(self.operator(grid)))
        return features[:, None, :] + self.token_queries


class _Refinement(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv3d(channels, channels, 3, padding=1), nn.GELU(),
            nn.Conv3d(channels, channels, 3, padding=1), nn.GELU(),
        )

    def forward(self, grid: Tensor) -> Tensor:
        return grid + self.layers(grid)


class FieldDecoder(nn.Module):
    def __init__(self, shape: tuple[int, int, int], width: int = 1024):
        super().__init__()
        self.shape = shape
        self.latent_shape = tuple(max(2, size // 4) for size in shape)
        self.adapter = nn.Sequential(
            nn.Linear(2 * width, 1024), nn.GELU(),
            nn.Linear(1024, 512), nn.GELU(),
            nn.Linear(512, math.prod(self.latent_shape)),
        )
        self.operator = _operator(shape, channels=64, layers=4)
        self.readout = nn.Sequential(
            _Refinement(64), _Refinement(64),
            nn.Conv3d(64, 64, 3, padding=1), nn.GELU(),
            nn.Conv3d(64, 7, 1),
        )

    def forward(self, geometry: Tensor, parameters: Tensor) -> Tensor:
        summary = torch.cat((geometry.mean(dim=1), parameters.mean(dim=1)), dim=-1)
        latent = self.adapter(summary).reshape(summary.size(0), 1, *self.latent_shape)
        grid = F.interpolate(latent, size=self.shape, mode="trilinear", align_corners=False)
        return self.readout(self.operator(grid))
