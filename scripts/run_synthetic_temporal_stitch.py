#!/usr/bin/env python3
"""Train joint H=12 vs H=1 diffusion and evaluate AR-stitch on synthetic temporal ER.

Law (fixed graph G)::

    x_t = (1 - alpha) x_{t-1} + H_tau(G) w_t,  w_t iid

Protocol mirrors Molène ``stitch_eval``: joint samples the full horizon;
AR-stitch rolls an H=1 model for H steps. Writes metrics + PNGs under
``artifacts/synthetic_temporal_stitch/``.

Example::

    conda run -n gsd python scripts/run_synthetic_temporal_stitch.py --device mps --seed 0
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Optional, Sequence

import matplotlib.pyplot as plt
import numpy as np
import torch
from omegaconf import OmegaConf
from torch_geometric.data import Batch, Data
from torch_geometric.loader import DataLoader
from tqdm import tqdm

from graph_signal_diffusion.datasets.synthetic_er.generator import (
    FilterSpec,
    graph_filter,
    sample_noise,
)
from graph_signal_diffusion.datasets.synthetic_er_temporal.datamodule import (
    SyntheticERTemporalBuilder,
)
from graph_signal_diffusion.datasets.synthetic_er_temporal.dataset import (
    SyntheticTemporalWindowDataset,
)
from graph_signal_diffusion.diffusion.ddim import DDIM
from graph_signal_diffusion.models.ugnn import (
    EmbeddingConfig,
    GNNConfig,
    PoolingConfig,
    UGNN,
    UGNNConfig,
)

logger = logging.getLogger("synthetic_temporal_stitch")


@dataclass
class ExperimentConfig:
    """Runtime knobs for the ~2h MPS protocol."""

    out_dir: str = "artifacts/synthetic_temporal_stitch"
    device: str = "mps"
    seed: int = 0
    process: str = "ar1_filter"
    alpha: float = 0.3
    past_window: int = 12
    future_window: int = 12
    num_nodes: int = 20
    epochs_joint: int = 25
    epochs_h1: int = 25
    batch_size: int = 16
    lr: float = 1e-4
    num_timesteps: int = 200
    sampling_timesteps: int = 20
    n_samples: int = 8
    max_train_windows: int = 384
    max_test_windows: int = 32
    base_channels: int = 32
    log_every: int = 5
    gvar_coef_lag1: float = 0.55
    gvar_coef_lag2: float = 0.20
    heat_gamma: float = 0.25
    wave_speed: float = 0.25
    noise_scale: float = 0.35
    wandb: bool = True
    wandb_project: str = "Graph-signal-diffusion"
    wandb_entity: str = "raphaelpellegrin"
    wandb_group: str | None = "synthetic_temporal_stitch"


def set_seed(seed: int) -> None:
    """Seed numpy and torch RNGs."""
    np.random.seed(seed)
    torch.manual_seed(seed)


def build_dataset_cfg(exp: ExperimentConfig, future_window: int) -> Any:
    """OmegaConf dataset config for the temporal builder."""
    return OmegaConf.create(
        {
            "name": "synthetic_er_temporal",
            "batch_size": exp.batch_size,
            "batch_size_val": max(4, exp.batch_size // 2),
            "num_workers": 0,
            "drop_last": True,
            "num_nodes": [exp.num_nodes],
            "mean_degree_range": [3.0, 6.0],
            "filter_types": [0],
            "graph_model": "er",
            "num_train_graphs": 4,
            "num_val_graphs": 2,
            "num_test_graphs": 2,
            "num_train_val_graphs": 1,
            "trajectories_per_graph": 2,
            # Enough room for sliding windows of length L+H (incl. large L=H=48).
            "trajectory_length": max(256, int(exp.past_window + exp.future_window) + 128),
            "burn_in": 50,
            "process": exp.process,
            "alpha": exp.alpha,
            "gvar_coef_lag1": exp.gvar_coef_lag1,
            "gvar_coef_lag2": exp.gvar_coef_lag2,
            "heat_gamma": exp.heat_gamma,
            "wave_speed": exp.wave_speed,
            "noise_scale": exp.noise_scale,
            "filter_order": 2,
            "sum_scale": 8.0,
            "filter_family": "poly",
            "heat_time": 1.0,
            "noise": "gaussian",
            "source_prob": 0.1,
            "gso_scale": 1.0,
            "graph_seed": exp.seed,
            "signal_seed": exp.seed + 1,
            "past_window": exp.past_window,
            "future_window": future_window,
            "train_stride": 1,
            "eval_stride": future_window if future_window > 1 else 1,
            "max_train_windows": exp.max_train_windows,
            "max_val_windows": 64,
            "max_test_windows": exp.max_test_windows,
            "max_train_val_windows": 32,
        }
    )


def build_model(
    past_window: int,
    future_window: int,
    num_timesteps: int,
    base_channels: int,
    *,
    gated: bool = False,
    parallel_dilations: Optional[Sequence[int]] = None,
) -> UGNN:
    """
    Construct a compact U-GNN with temporal mixer for horizon ``future_window``.

    Args:
        past_window: Conditioning history length.
        future_window: Forecast horizon (joint training target length).
        num_timesteps: Diffusion timestep count for time embedding.
        base_channels: UGNN base channel width.
        gated: When True, enable WaveNet-style gated ``TemporalDepthwiseMixer``.
        parallel_dilations: Optional intra-mixer multi-scale dilations
            (e.g. ``(1, 2, 4)``). When set, overrides the single schedule dilation.

    Returns:
        Configured ``UGNN`` instance ready for synthetic fair-suite training.
    """
    dilation = 1 if future_window == 1 else max(1, future_window // 2)
    temporal_mixer: dict[str, Any] = {
        "enabled": True,
        "schedule": "per_block",
        "kernel_size": 3,
        "causal": True,
        "use_pointwise": False,
        "gated": bool(gated),
        "dilations": [dilation],
        "attention": {
            "enabled": False,
            "num_heads": 4,
            "dropout": 0.0,
            "max_timesteps": None,
        },
    }
    if parallel_dilations is not None:
        temporal_mixer["parallel_dilations"] = [int(d) for d in parallel_dilations]
    cfg = UGNNConfig(
        in_channels=1,
        out_channels=1,
        base_channels=base_channels,
        channel_multipliers=[1, 1],
        gnn_config=GNNConfig(
            K=2,
            num_layers=2,
            norm_type="layer",
            dropout=0.05,
            use_strided_conv=False,
            temporal_mixer=temporal_mixer,
        ),
        pooling_config=PoolingConfig(
            gamma=[1, 1],
            selection_method="learned",
            selector_version="v3",
            entropy_reg_weight=0.0,
            selector_kwargs={
                "selection_mode": "ste",
                "temperature": 1.0,
                "use_pooling_gnn": False,
                "hidden_channels": 32,
            },
        ),
        embedding_config=EmbeddingConfig(
            time_embed_dim=64,
            num_timesteps=num_timesteps,
            cond={
                "channels": 1,
                "embed_dim": 64,
                "shared_encoder": {
                    "temporal": {
                        "hidden_channels": [32],
                        "num_layers": 1,
                        "mixer": {
                            "kernel_size": 3,
                            "causal": True,
                            "use_pointwise": False,
                            "dilations": [1],
                        },
                        "output": {
                            "mode": "time_varying",
                            "static": {
                                "pooling": {"method": "mean", "ema": {"alpha_init": 0.8}}
                            },
                            "time_varying": {
                                "method": "learned_projection",
                                "learned_projection": {
                                    "source_timesteps": past_window,
                                    "target_timesteps": future_window,
                                },
                            },
                        },
                    }
                },
                "block_fusion": {
                    "mode": "concat",
                    "projection": {"type": "linear", "per_level": True},
                },
            },
        ),
        num_bottleneck_layers=1,
        compact_skip_cache=True,
    )
    return UGNN(cfg)


@torch.inference_mode()
def eval_denoising_loss(diffusion: DDIM, loader: DataLoader, device: torch.device) -> float:
    """Mean denoising training-loss on ``loader`` (no grad).

    Args:
        diffusion: Trained or mid-train DDIM wrapper.
        loader: Validation (or test) loader.
        device: Torch device.

    Returns:
        Mean scalar loss over batches, or NaN if the loader is empty.
    """
    was_training = diffusion.training
    diffusion.eval()
    losses: list[float] = []
    for batch in loader:
        batch = batch.to(device)
        losses.append(float(diffusion.training_loss(batch).detach().cpu()))
    if was_training:
        diffusion.train()
    return float(np.mean(losses)) if losses else float("nan")


def train_diffusion(
    model: UGNN,
    loader: DataLoader,
    device: torch.device,
    epochs: int,
    lr: float,
    num_timesteps: int,
    sampling_timesteps: int,
    log_every: int,
    tag: str,
    wandb_run: Any | None = None,
    val_loader: DataLoader | None = None,
    step_offset: int = 0,
) -> DDIM:
    """Train a DDIM model and return the wrapped diffusion object.

    Args:
        model: U-GNN denoiser.
        loader: Train loader.
        device: Torch device.
        epochs: Number of epochs.
        lr: AdamW learning rate.
        num_timesteps: Diffusion train timesteps.
        sampling_timesteps: DDIM sample steps (stored on wrapper).
        log_every: Epoch log interval.
        tag: Metric prefix (``joint`` / ``h1``).
        wandb_run: Optional WandB run for epoch losses.
        val_loader: Optional val loader for denoising loss each epoch.
        step_offset: Added to epoch for WandB ``step`` (keeps joint/h1 axes disjoint).
    """
    from graph_signal_diffusion.utils.wandb_run import log_metrics

    model = model.to(device)
    diffusion = DDIM(
        model,
        num_timesteps=num_timesteps,
        beta_schedule="linear",
        beta_start=1e-4,
        beta_end=2e-2,
        loss_type="l2",
        parameterization="eps",
        clip_denoised=False,
        sampling_timesteps=sampling_timesteps,
        ddim_eta=0.0,
    ).to(device)
    opt = torch.optim.AdamW(diffusion.parameters(), lr=lr, weight_decay=1e-4)
    diffusion.train()
    history: list[float] = []
    for epoch in range(1, epochs + 1):
        epoch_t0 = time.time()
        losses: list[float] = []
        for batch in loader:
            batch = batch.to(device)
            opt.zero_grad(set_to_none=True)
            loss = diffusion.training_loss(batch)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(diffusion.parameters(), 1.0)
            opt.step()
            losses.append(float(loss.detach().cpu()))
        mean_loss = float(np.mean(losses)) if losses else float("nan")
        history.append(mean_loss)
        metrics: dict[str, float] = {
            f"train/{tag}_loss": mean_loss,
            f"train/{tag}_epoch_sec": float(time.time() - epoch_t0),
        }
        if val_loader is not None and (
            epoch == 1 or epoch % log_every == 0 or epoch == epochs
        ):
            val_loss = eval_denoising_loss(diffusion, val_loader, device)
            metrics[f"val/{tag}_loss"] = val_loss
        log_metrics(wandb_run, metrics, step=step_offset + epoch)
        if epoch == 1 or epoch % log_every == 0 or epoch == epochs:
            extra = ""
            if f"val/{tag}_loss" in metrics:
                extra = f" val={metrics[f'val/{tag}_loss']:.4f}"
            logger.info(
                "[%s] epoch %d/%d loss=%.4f%s", tag, epoch, epochs, mean_loss, extra
            )
    diffusion.eval()
    diffusion._train_history = history  # type: ignore[attr-defined]
    return diffusion


def clone_item(data: Data) -> Data:
    """Deep-copy a single-graph PyG item onto CPU."""
    return data.clone().cpu()


@torch.inference_mode()
def joint_sample(
    diffusion: DDIM,
    item: Data,
    horizon: int,
    n_samples: int,
    device: torch.device,
    seed: int,
) -> torch.Tensor:
    """Draw a joint ensemble ``[K, H, N]`` from an H-step model."""
    torch.manual_seed(seed)
    n = int(item.num_nodes)
    replicas = [clone_item(item) for _ in range(n_samples)]
    batch = Batch.from_data_list(replicas).to(device)
    samples = diffusion.sample(shape=(n_samples, horizon, n, 1), device=device, data=batch)
    # [K, H, N, 1] -> [K, H, N]
    return samples.squeeze(-1).detach().cpu()


@torch.inference_mode()
def ar_stitch_sample(
    diffusion: DDIM,
    item: Data,
    horizon: int,
    n_samples: int,
    device: torch.device,
    seed: int,
) -> torch.Tensor:
    """AR-stitch ``[K, H, N]`` by rolling an H=1 model."""
    torch.manual_seed(seed)
    n = int(item.num_nodes)
    # Per-member past windows ``[N, L, 1]`` (diverge after the first step).
    pasts: list[torch.Tensor] = [item.x.clone() for _ in range(n_samples)]
    preds: list[torch.Tensor] = []
    for _ in range(horizon):
        replicas: list[Data] = []
        for k in range(n_samples):
            d = clone_item(item)
            d.x = pasts[k].clone()
            d.y = torch.zeros(n, 1, 1, dtype=torch.float32)
            replicas.append(d)
        batch = Batch.from_data_list(replicas).to(device)
        step = diffusion.sample(shape=(n_samples, 1, n, 1), device=device, data=batch)
        step_cpu = step.squeeze(-1).detach().cpu()  # [K, 1, N]
        preds.append(step_cpu[:, 0, :])
        for k in range(n_samples):
            nxt = step_cpu[k, 0, :].view(n, 1, 1)
            pasts[k] = torch.cat([pasts[k][:, 1:, :], nxt], dim=1)
    return torch.stack(preds, dim=1)  # [K, H, N]


def true_process_ensemble(
    item: Data,
    adjacency: np.ndarray,
    filter_type: int,
    spec: FilterSpec,
    alpha: float,
    horizon: int,
    n_samples: int,
    seed: int,
) -> np.ndarray:
    """Sample true AR futures from the last past state (standardized space).

    Args:
        item: Window with ``x`` past ``[N, L, 1]``.
        adjacency: Graph adjacency.
        filter_type: Filter type.
        spec: Filter law.
        alpha: AR mixing weight.
        horizon: Forecast steps.
        n_samples: Ensemble size.
        seed: RNG seed.

    Returns:
        Array ``[K, H, N]``.
    """
    rng = np.random.default_rng(seed)
    h_mat = graph_filter(adjacency, filter_type, spec)
    n = adjacency.shape[0]
    retention = 1.0 - float(alpha)
    # Destandardization not needed: innovations were generated then standardized
    # globally per series. Approximate true conditional in standardized space by
    # using the same AR with innovations scaled by average node std (~1 after zscore).
    past = item.x.numpy()[:, :, 0]  # [N, L]
    out = np.zeros((n_samples, horizon, n), dtype=np.float64)
    for k in range(n_samples):
        state = past[:, -1].astype(np.float64).copy()
        for t in range(horizon):
            innov = sample_noise(spec, (1, n), rng) @ h_mat.T
            # Innovations in raw space; series was z-scored with per-node std.
            std = item.std.numpy() if hasattr(item, "std") else np.ones(n)
            state = retention * state + (innov.reshape(n) / np.maximum(std, 1e-6))
            out[k, t] = state
    return out


def crps_ensemble(ensemble: np.ndarray, target: np.ndarray) -> float:
    """Approximate CRPS from an ensemble (Gaussian-free, per Gneiting).

    Args:
        ensemble: ``[K, ...]``.
        target: Same trailing shape as ``ensemble[0]``.

    Returns:
        Mean CRPS over all trailing elements.
    """
    k = ensemble.shape[0]
    # E|X - y| - 0.5 E|X - X'|
    abs_err = np.mean(np.abs(ensemble - target[None, ...]))
    if k < 2:
        return float(abs_err)
    # pairwise among ensemble (sample estimate)
    diff = 0.0
    count = 0
    for i in range(k):
        for j in range(i + 1, k):
            diff += float(np.mean(np.abs(ensemble[i] - ensemble[j])))
            count += 1
    return float(abs_err - 0.5 * (diff / max(count, 1)))


def mae_rmse(pred: np.ndarray, target: np.ndarray) -> tuple[float, float]:
    """Return (MAE, RMSE) between ``pred`` and ``target``."""
    err = pred - target
    return float(np.mean(np.abs(err))), float(np.sqrt(np.mean(err**2)))


def w2_gaussian_diag(ens_a: np.ndarray, ens_b: np.ndarray) -> float:
    """Diagonal-Gaussian W2 between two ensembles (per-element mean/var).

    Args:
        ens_a: ``[K, ...]``.
        ens_b: ``[K, ...]``.

    Returns:
        Mean closed-form 1D W2 over flattened elements.
    """
    mu_a = ens_a.mean(axis=0)
    mu_b = ens_b.mean(axis=0)
    var_a = ens_a.var(axis=0)
    var_b = ens_b.var(axis=0)
    w2 = (mu_a - mu_b) ** 2 + (np.sqrt(np.maximum(var_a, 0.0)) - np.sqrt(np.maximum(var_b, 0.0))) ** 2
    return float(np.mean(w2))


def plot_mae_by_horizon(out_dir: Path, joint_mae: list[float], stitch_mae: list[float]) -> Path:
    """Save MAE-by-horizon comparison PNG."""
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "mae_by_horizon.png"
    xs = np.arange(1, len(joint_mae) + 1)
    fig, ax = plt.subplots(figsize=(6.5, 4.0), dpi=140)
    ax.plot(xs, joint_mae, marker="o", label="joint H=12")
    ax.plot(xs, stitch_mae, marker="s", label="AR-stitch H=1")
    ax.set_xlabel("Horizon step")
    ax.set_ylabel("MAE (standardized)")
    ax.set_title("Synthetic temporal: joint vs AR-stitch")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return path


def plot_forecast_panel(
    out_dir: Path,
    past: np.ndarray,
    truth: np.ndarray,
    joint_ens: np.ndarray,
    stitch_ens: np.ndarray,
    node: int = 0,
) -> Path:
    """Save a one-node forecast fan chart."""
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "forecast_panel_node0.png"
    l = past.shape[0]
    h = truth.shape[0]
    t_past = np.arange(-l + 1, 1)
    t_fut = np.arange(1, h + 1)
    fig, ax = plt.subplots(figsize=(7.5, 4.0), dpi=140)
    ax.plot(t_past, past[:, node], color="black", lw=2, label="past")
    ax.plot(t_fut, truth[:, node], color="black", lw=2, ls="--", label="truth")
    for name, ens, color in [
        ("joint", joint_ens, "#1f77b4"),
        ("stitch", stitch_ens, "#d62728"),
    ]:
        mean = ens[:, :, node].mean(axis=0)
        lo = np.quantile(ens[:, :, node], 0.1, axis=0)
        hi = np.quantile(ens[:, :, node], 0.9, axis=0)
        ax.plot(t_fut, mean, color=color, label=f"{name} mean")
        ax.fill_between(t_fut, lo, hi, color=color, alpha=0.2)
    ax.axvline(0.5, color="gray", ls=":", lw=1)
    ax.set_xlabel("Time (relative)")
    ax.set_ylabel("Signal (standardized)")
    ax.set_title(f"Node {node}: joint vs AR-stitch ensemble")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return path


def plot_train_curves(out_dir: Path, joint_hist: list[float], h1_hist: list[float]) -> Path:
    """Save training loss curves."""
    path = out_dir / "train_loss.png"
    fig, ax = plt.subplots(figsize=(6.0, 3.8), dpi=140)
    ax.plot(joint_hist, label="joint H=12")
    ax.plot(h1_hist, label="H=1")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Train loss")
    ax.set_title("DDIM training loss")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return path


def evaluate(
    joint: DDIM,
    h1: DDIM,
    test_ds: SyntheticTemporalWindowDataset,
    exp: ExperimentConfig,
    device: torch.device,
    builder_info: dict[str, Any],
) -> dict[str, Any]:
    """Run joint vs AR-stitch on the test windows."""
    horizon = exp.future_window
    rows: list[dict[str, float]] = []
    joint_mae_h = np.zeros(horizon, dtype=np.float64)
    stitch_mae_h = np.zeros(horizon, dtype=np.float64)
    panel_cache: dict[str, Any] | None = None
    spec = FilterSpec(
        order=int(builder_info["filter_order"]),
        sum_scale=float(builder_info["sum_scale"]),
        family=str(builder_info["filter_family"]),
        heat_time=float(builder_info["heat_time"]),
        noise=str(builder_info["noise"]),
        source_prob=float(builder_info["source_prob"]),
    )
    n_windows = min(len(test_ds), exp.max_test_windows)
    for i in tqdm(range(n_windows), desc="eval windows"):
        item = test_ds[i]
        series = test_ds.series_list[test_ds.starts[i][0]]
        target = item.y.numpy()[:, :, 0].T  # [H, N]
        joint_ens = joint_sample(
            joint, item, horizon, exp.n_samples, device, seed=exp.seed + 1000 + i
        ).numpy()
        stitch_ens = ar_stitch_sample(
            h1, item, horizon, exp.n_samples, device, seed=exp.seed + 2000 + i
        ).numpy()
        true_ens = true_process_ensemble(
            item,
            series.adjacency,
            series.filter_type,
            spec,
            exp.alpha,
            horizon,
            exp.n_samples,
            seed=exp.seed + 3000 + i,
        )
        j_mean = joint_ens.mean(axis=0)
        s_mean = stitch_ens.mean(axis=0)
        j_mae, j_rmse = mae_rmse(j_mean, target)
        s_mae, s_rmse = mae_rmse(s_mean, target)
        row = {
            "joint_mae": j_mae,
            "joint_rmse": j_rmse,
            "joint_crps": crps_ensemble(joint_ens, target),
            "joint_w2_true": w2_gaussian_diag(joint_ens, true_ens),
            "stitch_mae": s_mae,
            "stitch_rmse": s_rmse,
            "stitch_crps": crps_ensemble(stitch_ens, target),
            "stitch_w2_true": w2_gaussian_diag(stitch_ens, true_ens),
        }
        rows.append(row)
        joint_mae_h += np.mean(np.abs(j_mean - target), axis=1)
        stitch_mae_h += np.mean(np.abs(s_mean - target), axis=1)
        if panel_cache is None:
            past = item.x.numpy()[:, :, 0].T  # [L, N]
            panel_cache = {
                "past": past,
                "truth": target,
                "joint_ens": joint_ens,
                "stitch_ens": stitch_ens,
            }
        logger.info(
            "window %d/%d joint mae=%.3f stitch mae=%.3f",
            i + 1,
            n_windows,
            j_mae,
            s_mae,
        )
    joint_mae_h /= max(n_windows, 1)
    stitch_mae_h /= max(n_windows, 1)
    agg = {k: float(np.mean([r[k] for r in rows])) for k in rows[0]}
    agg["joint_mae_by_horizon"] = joint_mae_h.tolist()
    agg["stitch_mae_by_horizon"] = stitch_mae_h.tolist()
    agg["n_windows"] = n_windows
    return {"metrics": agg, "panel": panel_cache}


def parse_args() -> ExperimentConfig:
    """Parse CLI into ``ExperimentConfig``."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out-dir", default=ExperimentConfig.out_dir)
    p.add_argument("--device", default="mps")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument(
        "--process",
        type=str,
        default="ar1_filter",
        choices=["ar1_filter", "gvar", "heat", "wave"],
        help="Temporal generative process (chapter 1: ar1_filter; chapter 2: gvar/heat/wave)",
    )
    p.add_argument("--alpha", type=float, default=0.3)
    p.add_argument("--past-window", type=int, default=12, help="Past length L (conditioning)")
    p.add_argument("--future-window", type=int, default=12, help="Forecast horizon H")
    p.add_argument("--epochs-joint", type=int, default=25)
    p.add_argument("--epochs-h1", type=int, default=25)
    p.add_argument("--n-samples", type=int, default=8)
    p.add_argument("--max-test-windows", type=int, default=32)
    p.add_argument("--max-train-windows", type=int, default=384)
    p.add_argument("--base-channels", type=int, default=32)
    p.add_argument("--num-timesteps", type=int, default=200)
    p.add_argument("--sampling-timesteps", type=int, default=20)
    p.add_argument("--heat-gamma", type=float, default=0.25)
    p.add_argument("--wave-speed", type=float, default=0.25)
    p.add_argument("--noise-scale", type=float, default=0.35)
    p.add_argument(
        "--wandb",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Log train/eval to WandB (entity raphaelpellegrin / Graph-signal-diffusion)",
    )
    p.add_argument("--wandb-group", type=str, default="synthetic_temporal_stitch")
    p.add_argument("--wandb-project", type=str, default="Graph-signal-diffusion")
    p.add_argument("--wandb-entity", type=str, default="raphaelpellegrin")
    args = p.parse_args()
    return ExperimentConfig(
        out_dir=args.out_dir,
        device=args.device,
        seed=args.seed,
        process=args.process,
        alpha=args.alpha,
        past_window=args.past_window,
        future_window=args.future_window,
        epochs_joint=args.epochs_joint,
        epochs_h1=args.epochs_h1,
        n_samples=args.n_samples,
        max_test_windows=args.max_test_windows,
        max_train_windows=args.max_train_windows,
        base_channels=args.base_channels,
        heat_gamma=args.heat_gamma,
        wave_speed=args.wave_speed,
        noise_scale=args.noise_scale,
        num_timesteps=args.num_timesteps,
        sampling_timesteps=args.sampling_timesteps,
        wandb=bool(args.wandb),
        wandb_group=args.wandb_group,
        wandb_project=args.wandb_project,
        wandb_entity=args.wandb_entity,
    )


def main() -> None:
    """Run train + stitch-vs-joint evaluation."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    exp = parse_args()
    out_dir = Path(exp.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    set_seed(exp.seed)

    if exp.device == "mps" and not torch.backends.mps.is_available():
        logger.warning("MPS unavailable; falling back to CPU")
        device = torch.device("cpu")
    else:
        device = torch.device(exp.device if exp.device != "cpu" else "cpu")
    logger.info("device=%s seed=%d out=%s wandb=%s", device, exp.seed, out_dir, exp.wandb)

    from graph_signal_diffusion.utils.wandb_run import (
        init_wandb_run,
        log_metrics,
        log_summary,
    )

    run_name = (
        f"{exp.process}_L{exp.past_window}_H{exp.future_window}_s{exp.seed}"
    )
    with init_wandb_run(
        enabled=exp.wandb,
        config=asdict(exp),
        name=run_name,
        group=exp.wandb_group,
        job_type="synthetic_temporal_stitch",
        tags=[
            "synthetic",
            "temporal",
            exp.process,
            f"L{exp.past_window}",
            f"H{exp.future_window}",
        ],
        entity=exp.wandb_entity,
        project=exp.wandb_project,
        dir=str(out_dir),
    ) as wandb_run:
        t0 = time.time()
        # --- joint data ---
        builder_joint = SyntheticERTemporalBuilder()
        cfg_joint = build_dataset_cfg(exp, future_window=exp.future_window)
        ds_joint = builder_joint.build_datasets(cfg_joint)
        loaders_joint = builder_joint.build_loaders(cfg_joint, ds_joint)
        info = builder_joint.get_dataset_info()

        # --- H=1 data (same seeds / graphs via same builder knobs) ---
        builder_h1 = SyntheticERTemporalBuilder()
        cfg_h1 = build_dataset_cfg(exp, future_window=1)
        ds_h1 = builder_h1.build_datasets(cfg_h1)
        loaders_h1 = builder_h1.build_loaders(cfg_h1, ds_h1)

        logger.info(
            "train windows joint=%d h1=%d | test joint=%d",
            len(ds_joint["train"]),
            len(ds_h1["train"]),
            len(ds_joint["test"]),
        )
        log_metrics(
            wandb_run,
            {
                "data/train_windows_joint": len(ds_joint["train"]),
                "data/train_windows_h1": len(ds_h1["train"]),
                "data/test_windows": len(ds_joint["test"]),
            },
        )

        model_joint = build_model(
            exp.past_window, exp.future_window, exp.num_timesteps, exp.base_channels
        )
        model_h1 = build_model(exp.past_window, 1, exp.num_timesteps, exp.base_channels)

        logger.info("Training joint H=%d ...", exp.future_window)
        joint = train_diffusion(
            model_joint,
            loaders_joint["train"],
            device,
            exp.epochs_joint,
            exp.lr,
            exp.num_timesteps,
            exp.sampling_timesteps,
            exp.log_every,
            "joint",
            wandb_run=wandb_run,
            val_loader=loaders_joint.get("val"),
            step_offset=0,
        )
        torch.save({"model": joint.model.state_dict(), "exp": asdict(exp)}, out_dir / "joint.pt")

        logger.info("Training H=1 ...")
        h1 = train_diffusion(
            model_h1,
            loaders_h1["train"],
            device,
            exp.epochs_h1,
            exp.lr,
            exp.num_timesteps,
            exp.sampling_timesteps,
            exp.log_every,
            "h1",
            wandb_run=wandb_run,
            val_loader=loaders_h1.get("val"),
            step_offset=exp.epochs_joint,
        )
        torch.save({"model": h1.model.state_dict(), "exp": asdict(exp)}, out_dir / "h1.pt")

        plot_train_curves(
            out_dir,
            getattr(joint, "_train_history", []),
            getattr(h1, "_train_history", []),
        )

        logger.info("Evaluating stitch vs joint ...")
        result = evaluate(joint, h1, ds_joint["test"], exp, device, info)
        metrics = result["metrics"]
        panel = result["panel"]
        assert panel is not None

        plot_mae_by_horizon(
            out_dir, metrics["joint_mae_by_horizon"], metrics["stitch_mae_by_horizon"]
        )
        plot_forecast_panel(
            out_dir,
            panel["past"],
            panel["truth"],
            panel["joint_ens"],
            panel["stitch_ens"],
            node=0,
        )

        elapsed = time.time() - t0
        law_by_process = {
            "ar1_filter": "x_t = (1-alpha) x_{t-1} + H_tau(G) w_t",
            "gvar": "x_t = a1 S x_{t-1} + a2 S^2 x_{t-2} + sigma w_t",
            "heat": "x_t = (I - gamma L) x_{t-1} + sigma w_t",
            "wave": "x_t = (2-d) x_{t-1} - (1-d) x_{t-2} - c^2 L x_{t-1} + sigma w_t",
        }
        payload = {
            "process": exp.process,
            "law": law_by_process.get(exp.process, exp.process),
            "alpha": exp.alpha,
            "past_window": exp.past_window,
            "future_window": exp.future_window,
            "seed": exp.seed,
            "device": str(device),
            "epochs_joint": exp.epochs_joint,
            "epochs_h1": exp.epochs_h1,
            "num_timesteps": exp.num_timesteps,
            "sampling_timesteps": exp.sampling_timesteps,
            "n_samples": exp.n_samples,
            "elapsed_sec": elapsed,
            "dataset_info": info,
            "metrics": metrics,
        }
        (out_dir / "metrics.json").write_text(json.dumps(payload, indent=2))

        eval_log: dict[str, Any] = {
            "eval/joint_mae": metrics["joint_mae"],
            "eval/stitch_mae": metrics["stitch_mae"],
            "eval/joint_rmse": metrics["joint_rmse"],
            "eval/stitch_rmse": metrics["stitch_rmse"],
            "eval/joint_crps": metrics["joint_crps"],
            "eval/stitch_crps": metrics["stitch_crps"],
            "eval/joint_w2": metrics.get("joint_w2_true"),
            "eval/stitch_w2": metrics.get("stitch_w2_true"),
            "eval/delta_mae_stitch_minus_joint": (
                metrics["stitch_mae"] - metrics["joint_mae"]
            ),
            "eval/delta_crps_stitch_minus_joint": (
                metrics["stitch_crps"] - metrics["joint_crps"]
            ),
            "eval/n_windows": metrics.get("n_windows"),
            "eval/elapsed_sec": elapsed,
        }
        for h_idx, (jm, sm) in enumerate(
            zip(
                metrics["joint_mae_by_horizon"],
                metrics["stitch_mae_by_horizon"],
                strict=True,
            ),
            start=1,
        ):
            eval_log[f"eval/joint_mae_h{h_idx}"] = jm
            eval_log[f"eval/stitch_mae_h{h_idx}"] = sm
        # End-of-run denoising loss on held-out test (not used for selection).
        test_loader = loaders_joint.get("test")
        if test_loader is not None:
            eval_log["test/joint_loss"] = eval_denoising_loss(joint, test_loader, device)
        test_loader_h1 = loaders_h1.get("test")
        if test_loader_h1 is not None:
            eval_log["test/h1_loss"] = eval_denoising_loss(h1, test_loader_h1, device)
        log_metrics(
            wandb_run,
            eval_log,
            step=exp.epochs_joint + exp.epochs_h1,
        )
        log_summary(
            wandb_run,
            {
                **eval_log,
                "mae_winner": (
                    "stitch" if metrics["stitch_mae"] < metrics["joint_mae"] else "joint"
                ),
                "out_dir": str(out_dir.resolve()),
            },
        )
        if wandb_run is not None:
            for fname in (
                "train_loss.png",
                "mae_by_horizon.png",
                "forecast_panel_node0.png",
            ):
                fpath = out_dir / fname
                if fpath.is_file():
                    import wandb as _wandb

                    wandb_run.log({f"plots/{fpath.stem}": _wandb.Image(str(fpath))})

        logger.info(
            "DONE joint_mae=%.4f stitch_mae=%.4f joint_crps=%.4f stitch_crps=%.4f (%.1f min)",
            metrics["joint_mae"],
            metrics["stitch_mae"],
            metrics["joint_crps"],
            metrics["stitch_crps"],
            elapsed / 60.0,
        )


if __name__ == "__main__":
    main()
