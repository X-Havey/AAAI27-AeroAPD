"""Geometry-to-field model for DrivAerNet++ and AirfRANS."""

import torch
from torch import Tensor, nn

from .fields import FieldDecoder, ParameterEncoder
from .geometry import GeometryEncoder
from .interaction import AsymmetricPriorDistillation


class AerodynamicOperator(nn.Module):
    """Map a surface (B, 3, N) and prepared parameters (B, 23) to seven grid fields."""

    def __init__(self, grid_shape: tuple[int, int, int] = (32, 64, 96)):
        super().__init__()
        if len(grid_shape) != 3 or min(grid_shape) < 1:
            raise ValueError("grid_shape must contain three positive spatial dimensions")
        self.geometry = GeometryEncoder()
        self.parameter_encoder = ParameterEncoder(grid_shape)
        self.interaction = AsymmetricPriorDistillation()
        self.decoder = FieldDecoder(grid_shape)

    def forward(self, surface: Tensor, parameters: Tensor) -> Tensor:
        if surface.size(0) != parameters.size(0):
            raise ValueError("surface and parameters must share a batch dimension")
        geometry_tokens = self.geometry(surface)
        parameter_tokens = self.parameter_encoder(parameters)
        geometry_tokens, parameter_tokens = self.interaction(geometry_tokens, parameter_tokens)
        return self.decoder(geometry_tokens, parameter_tokens)


def decode_airfrans(fields: Tensor) -> Tensor:
    """Map the Appendix D.2 seven-slot encoding to (Ux, Uy, p, turbulent viscosity)."""
    if fields.ndim != 5 or fields.size(1) != 7 or fields.size(2) != 1:
        raise ValueError("Expected AirfRANS lattice fields of shape (B, 7, 1, H, W)")
    viscosity = fields[:, 1:4].mean(dim=1, keepdim=True)
    return torch.cat((fields[:, 4:6], fields[:, :1], viscosity), dim=1)
