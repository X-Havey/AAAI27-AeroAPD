"""Token interactions in Eqs. (1)–(3) of Xiao et al., AAAI 2027."""

import math

import torch
from torch import Tensor, nn
from torch.nn import functional as F


def _projector(width: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(width, 2 * width),
        nn.ReLU(),
        nn.Linear(2 * width, width),
        nn.ReLU(),
        nn.LayerNorm(width),
    )


def projection_residual(candidate: Tensor, aligned: Tensor) -> Tensor:
    """Remove the component of each candidate along its aligned summary (Eq. 3)."""
    norm = torch.linalg.vector_norm(aligned, dim=-1, keepdim=True)
    # A zero reference has zero direction and leaves the candidate intact.
    direction = aligned / torch.where(norm == 0, torch.ones_like(norm), norm)
    return candidate - (candidate * direction).sum(dim=-1, keepdim=True) * direction


class AsymmetricPriorDistillation(nn.Module):
    """Condition geometry on parameters, then refine parameters using that geometry.

    Inputs and outputs are pairs of token sequences with shapes (B, Ng, d)
    and (B, Np, d). Ng must be at least two for complementary pooling.
    """

    def __init__(self, width: int = 1024):
        super().__init__()
        self.geometry_query = _projector(width)
        self.parameter_key = _projector(width)
        self.parameter_value = _projector(width)
        self.context_output = _projector(width)
        self.geometry_norm = nn.LayerNorm(width)

        self.parameter_query = _projector(width)
        self.geometry_key = _projector(width)
        self.log_temperature_inverse = nn.Parameter(torch.tensor(math.log(10.0)))
        self.aligned_value = _projector(width)
        self.candidate_value = _projector(width)
        self.aligned_output = _projector(width)
        self.candidate_output = _projector(width)
        self.modulation = nn.Sequential(
            nn.Linear(width, 2 * width), nn.GELU(), nn.Dropout(0.2),
            nn.Linear(2 * width, 2 * width),
        )

    def forward(self, geometry: Tensor, parameters: Tensor) -> tuple[Tensor, Tensor]:
        if geometry.ndim != 3 or parameters.ndim != 3:
            raise ValueError("Expected two token sequences of shape (batch, tokens, width)")
        if geometry.size(0) != parameters.size(0) or geometry.size(2) != parameters.size(2):
            raise ValueError("Token sequences must share batch size and feature width")
        n_geometry = geometry.size(1)
        if n_geometry < 2 or parameters.size(1) == 0:
            raise ValueError("Expected at least two geometry tokens and one parameter token")

        # Eq. (1). Each geometry query retrieves context over parameter tokens.
        query = self.geometry_query(geometry)
        key = self.parameter_key(parameters)
        weights = ((query @ key.transpose(1, 2)) / math.sqrt(key.size(-1))).softmax(dim=-1)
        context = weights @ self.parameter_value(parameters)
        conditioned = self.geometry_norm(geometry + self.context_output(context))

        # Eq. (2). The two distributions pool independently learned geometry values.
        query = F.normalize(self.parameter_query(parameters), dim=-1)
        key = F.normalize(self.geometry_key(conditioned), dim=-1)
        inverse_temperature = self.log_temperature_inverse.exp()
        alignment = ((query @ key.transpose(1, 2)) * inverse_temperature).softmax(dim=-1)
        complement = (1 - alignment) / (n_geometry - 1)
        aligned = self.aligned_output(alignment @ self.aligned_value(conditioned))
        candidate = self.candidate_output(complement @ self.candidate_value(conditioned))

        residual = projection_residual(candidate, aligned)
        scale, shift = self.modulation(residual).chunk(2, dim=-1)
        variance, mean = torch.var_mean(parameters, dim=1, correction=0, keepdim=True)
        normalized = (parameters - mean) * torch.rsqrt(variance + 1e-5)
        return conditioned, (1 + scale) * normalized + shift
