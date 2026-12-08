"""Simple regression metrics for continuous graph-signal ICL."""

from __future__ import annotations

import torch

from graph_signal_diffusion.icl.types import Tensor


def mae(pred: Tensor, target: Tensor) -> Tensor:
    """Mean absolute error over all elements.

    Args:
        pred: Predicted tensor.
        target: Target tensor with the same shape as ``pred``.

    Returns:
        Scalar MAE tensor.
    """
    return (pred - target).abs().mean()


def rmse(pred: Tensor, target: Tensor) -> Tensor:
    """Root mean squared error over all elements.

    Args:
        pred: Predicted tensor.
        target: Target tensor with the same shape as ``pred``.

    Returns:
        Scalar RMSE tensor.
    """
    return torch.sqrt(((pred - target) ** 2).mean())
