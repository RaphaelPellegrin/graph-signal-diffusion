"""Regression and Gaussian-CRPS metrics for continuous graph-signal ICL."""

from __future__ import annotations

from typing import Any

import numpy as np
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


def mae_np(pred: np.ndarray, target: np.ndarray) -> float:
    """NumPy MAE over all entries."""
    return float(np.mean(np.abs(pred - target)))


def rmse_np(pred: np.ndarray, target: np.ndarray) -> float:
    """NumPy RMSE over all entries."""
    return float(np.sqrt(np.mean((pred - target) ** 2)))


def mae_at_horizon_np(pred: np.ndarray, target: np.ndarray, h: int) -> float:
    """MAE at 1-indexed horizon ``h`` for arrays shaped ``[W, H, N]`` or ``[Q, N, H]``.

    Args:
        pred: Predictions.
        target: Targets.
        h: 1-indexed horizon.

    Returns:
        Scalar MAE at that horizon.
    """
    if pred.ndim != 3:
        raise ValueError(f"expected 3D pred, got {pred.shape}")
    # Detect layout: TabICL uses [W,H,N]; our model uses [Q,N,H].
    if pred.shape[1] == target.shape[1] and pred.shape[2] == target.shape[2]:
        if pred.shape[1] <= 64 and pred.shape[2] >= pred.shape[1]:
            # Heuristic: [Q, N, H] when N >= H typically (Molène N=32, H=12).
            if pred.shape[2] == target.shape[2] and pred.shape[1] != pred.shape[2]:
                return float(np.mean(np.abs(pred[:, :, h - 1] - target[:, :, h - 1])))
        return float(np.mean(np.abs(pred[:, h - 1, :] - target[:, h - 1, :])))
    raise ValueError(f"shape mismatch pred={pred.shape} target={target.shape}")


def mae_horizon_layout(pred: np.ndarray, target: np.ndarray, h: int, layout: str) -> float:
    """MAE at horizon with an explicit layout.

    Args:
        pred: Predictions.
        target: Targets.
        h: 1-indexed horizon.
        layout: ``\"qnh\"`` for ``[Q,N,H]`` or ``\"whn\"`` for ``[W,H,N]``.

    Returns:
        Scalar MAE.
    """
    if layout == "qnh":
        return float(np.mean(np.abs(pred[:, :, h - 1] - target[:, :, h - 1])))
    if layout == "whn":
        return float(np.mean(np.abs(pred[:, h - 1, :] - target[:, h - 1, :])))
    raise ValueError(f"unknown layout {layout}")


def fit_horizon_sigma_qnh(pred: np.ndarray, true: np.ndarray) -> np.ndarray:
    """Per-horizon RMSE σ for ``[Q, N, H]`` arrays.

    Args:
        pred: Validation predictions.
        true: Validation targets.

    Returns:
        σ of shape ``[H]``.
    """
    err = pred - true
    return np.sqrt(np.mean(err**2, axis=(0, 1))).astype(np.float64)


def gaussian_crps_qnh(
    pred: np.ndarray,
    true: np.ndarray,
    sigma: np.ndarray,
    k: int = 50,
    seed: int = 0,
) -> float:
    """Gaussian CRPS† (K-sample) for ``[Q, N, H]`` point forecasts.

    Matches the TabICL / TimeXer wrapper: noise ~ N(0, σ_h) per horizon.

    Args:
        pred: Point predictions ``[Q, N, H]``.
        true: Targets ``[Q, N, H]``.
        sigma: Per-horizon σ ``[H]`` (typically from val RMSE).
        k: Ensemble size.
        seed: RNG seed.

    Returns:
        Scalar CRPS estimate.
    """
    rng = np.random.default_rng(seed)
    noise = rng.normal(0.0, 1.0, size=(k, *pred.shape))
    samples = pred[None, ...] + sigma.reshape(1, 1, 1, -1) * noise
    term1 = np.mean(np.abs(samples - true[None, ...]))
    half = k // 2
    term2 = np.mean(np.abs(samples[:half] - samples[half : 2 * half]))
    return float(term1 - 0.5 * term2)


def summarize_qnh(
    pred: np.ndarray,
    true: np.ndarray,
    sigma: np.ndarray | None = None,
) -> dict[str, Any]:
    """Metrics dict for ``[Q, N, H]`` predictions in physical units.

    Args:
        pred: Predictions.
        true: Targets.
        sigma: Optional per-horizon σ for CRPS†.

    Returns:
        Metrics including MAE/RMSE/horizon MAE and optional CRPS.
    """
    out: dict[str, Any] = {
        "n_windows": int(pred.shape[0]),
        "n_nodes": int(pred.shape[1]),
        "horizon": int(pred.shape[2]),
        "mae": mae_np(pred, true),
        "rmse": rmse_np(pred, true),
        "mae_h3": mae_horizon_layout(pred, true, 3, "qnh"),
        "mae_h6": mae_horizon_layout(pred, true, 6, "qnh"),
        "mae_h12": mae_horizon_layout(pred, true, 12, "qnh"),
    }
    if sigma is not None:
        out["crps_gaussian_k50"] = gaussian_crps_qnh(pred, true, sigma, k=50, seed=0)
        out["sigma_per_horizon"] = sigma.tolist()
    return out
