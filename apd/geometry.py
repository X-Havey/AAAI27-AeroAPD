"""Multi-scale dynamic graph encoder for the sampled surface."""

import torch
from torch import Tensor, nn


@torch.no_grad()
def _neighbors(features: Tensor, count: int) -> Tensor:
    """Exact feature-space kNN, with bounded temporary distance storage."""
    points = features.transpose(1, 2)
    squared_norms = features.square().sum(dim=1, keepdim=True)
    indices = []
    for centers in points.split(256, dim=1):
        # The center norm is constant across candidate neighbors.
        scores = 2 * (centers @ features) - squared_norms
        indices.append(scores.topk(count, dim=-1).indices)
    return torch.cat(indices, dim=1)


def _edge_features(points: Tensor, indices: Tensor, start: int) -> Tensor:
    batch = torch.arange(points.size(0), device=points.device)[:, None, None]
    neighbors = points[batch, indices]
    center = points[:, start : start + indices.size(1), None, :].expand_as(neighbors)
    return torch.cat((neighbors - center, center), dim=-1).permute(0, 3, 1, 2)


class GeometryEncoder(nn.Module):
    """Pool four EdgeConv stages into 12 surface tokens (Appendix E)."""

    def __init__(self, width: int = 1024, n_tokens: int = 12):
        super().__init__()
        self.n_tokens = n_tokens
        channels = (3, 256, 512, 512, 1024)
        self.edge_layers = nn.ModuleList(
            nn.Sequential(
                nn.Conv2d(2 * inputs, outputs, 1, bias=False),
                nn.BatchNorm2d(outputs),
                nn.LeakyReLU(0.2),
            )
            for inputs, outputs in zip(channels, channels[1:])
        )
        self.embedding = nn.Sequential(
            nn.Conv1d(sum(channels[1:]), 512, 1, bias=False),
            nn.BatchNorm1d(512), nn.LeakyReLU(0.2),
        )
        self.to_tokens = nn.Sequential(
            nn.Linear(1024, 1024), nn.GELU(), nn.Dropout(0.2),
            nn.Linear(1024, n_tokens * width),
        )

    def _aggregate(self, features: Tensor, layer: nn.Module) -> Tensor:
        points = features.transpose(1, 2)
        count = min(40, points.size(1))
        nearest = _neighbors(features, count)
        # BatchNorm uses the full point set during training. Its fixed inference
        # statistics allow independent chunks of centers for large surfaces.
        chunk_size = points.size(1) if self.training else 256
        scales = []
        for k in (min(20, count), count):
            chunks = []
            for start in range(0, points.size(1), chunk_size):
                indices = nearest[:, start : start + chunk_size, :k]
                edges = _edge_features(points, indices, start)
                chunks.append(layer(edges).amax(dim=-1))
            scales.append(torch.cat(chunks, dim=-1))
        return (scales[0] + scales[1]) * 0.5

    def forward(self, surface: Tensor) -> Tensor:
        if surface.ndim != 3 or surface.size(1) != 3 or surface.size(2) == 0:
            raise ValueError("surface must have shape (batch, 3, points) with at least one point")
        features = surface
        levels = []
        for layer in self.edge_layers:
            features = self._aggregate(features, layer)
            levels.append(features)
        embedded = self.embedding(torch.cat(levels, dim=1))
        pooled = torch.cat((embedded.amax(dim=2), embedded.mean(dim=2)), dim=1)
        return self.to_tokens(pooled).reshape(surface.size(0), self.n_tokens, -1)
