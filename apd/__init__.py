"""Asymmetric prior distillation for aerodynamic operator learning."""

from .interaction import AsymmetricPriorDistillation
from .model import AerodynamicOperator, decode_airfrans

__all__ = ["AerodynamicOperator", "AsymmetricPriorDistillation", "decode_airfrans"]
