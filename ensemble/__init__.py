"""Combining validated alphas into a single forecast."""

from .model import default_model
from .walk_forward import walk_forward_forecast

__all__ = ["default_model", "walk_forward_forecast"]
