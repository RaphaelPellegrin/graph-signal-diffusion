#!/usr/bin/env python3
"""GIFs / panels explaining synthetic temporal law and joint vs AR-stitch.

Produces under ``--out-dir`` (default ``artifacts/synthetic_temporal_viz/``):

- ``law_on_graph.gif`` — AR signal evolving on a fixed ER graph
- ``innovation_filter.gif`` — how graph filter spreads white noise to nodes
- ``ar_stitch_schematic.gif`` — rolling H=1 past window (toy illustration)
- ``forecast_rollout.gif`` — joint vs stitch vs truth over horizon (needs ckpts)
- ``forecast_graph_joint.gif`` / ``forecast_graph_stitch.gif`` — spatial forecast
- ``viz_index.md`` — clickable paths

Example::

    PYTHONPATH=src python scripts/synthetic/make_temporal_viz.py \\
      --ckpt-dir artifacts/synthetic_temporal_stitch_ep60 --device mps
"""

from __future__ import annotations

import argparse
import io
import logging
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import torch
from matplotlib.collections import LineCollection
from omegaconf import OmegaConf
from PIL import Image
from torch_geometric.data import Data

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
if str(_REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "src"))

from graph_signal_diffusion.datasets.synthetic_er.generator import (  # noqa: E402
    FilterSpec,
    graph_filter,
    sample_noise,
    sample_temporal_signals,
)
from graph_signal_diffusion.datasets.synthetic_er_temporal.datamodule import (  # noqa: E402
    SyntheticERTemporalBuilder,
)
from graph_signal_diffusion.diffusion.ddim import DDIM  # noqa: E402
from scripts.run_synthetic_temporal_stitch import (  # noqa: E402
    ExperimentConfig,
    ar_stitch_sample,
    build_dataset_cfg,
    build_model,
    joint_sample,
    set_seed,
)

logger = logging.getLogger("temporal_viz")


@dataclass
class VizConfig:
    """Knobs for temporal visualization exports."""

    out_dir: Path
    ckpt_dir: Path | None
    device: str
    seed: int
    alpha: float
    num_nodes: int
    traj_len: int
    past_window: int
    future_window: int
    n_samples: int
    dpi: int
    fps: int


def _fig_to_pil(fig: plt.Figure, dpi: int) -> Image.Image:
    """Rasterize a matplotlib figure to an RGB PIL image."""
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi, facecolor=fig.get_facecolor())
    plt.close(fig)
    buf.seek(0)
    return Image.open(buf).convert("RGB")


def save_gif(frames: Sequence[Image.Image], path: Path, fps: int) -> Path:
    """Write a looping GIF from PIL frames.

    Args:
        frames: RGB frames (same size).
        path: Output ``.gif`` path.
        fps: Frames per second.

    Returns:
        ``path``.
    """
    if not frames:
        raise ValueError("no frames to save")
    path.parent.mkdir(parents=True, exist_ok=True)
    duration_ms = max(1, int(1000 / max(fps, 1)))
    frames[0].save(
        path,
        save_all=True,
        append_images=list(frames[1:]),
        duration=duration_ms,
        loop=0,
        optimize=False,
    )
    logger.info("wrote %s (%d frames)", path, len(frames))
    return path


def _er_graph(n: int, mean_degree: float, seed: int) -> tuple[np.ndarray, nx.Graph, dict]:
    """Sample an ER adjacency, NetworkX graph, and fixed spring layout."""
    rng = np.random.default_rng(seed)
    p = min(0.9, max(0.05, mean_degree / max(n - 1, 1)))
    g = nx.erdos_renyi_graph(n, p, seed=int(rng.integers(0, 2**31 - 1)))
    # Ensure connected-ish: add a ring so the GIF is readable.
    for i in range(n):
        g.add_edge(i, (i + 1) % n)
    adj = nx.to_numpy_array(g, dtype=np.float64)
    pos = nx.spring_layout(g, seed=seed, k=1.4 / np.sqrt(n))
    return adj, g, pos


def _draw_signal_graph(
    g: nx.Graph,
    pos: dict,
    values: np.ndarray,
    *,
    title: str,
    vmin: float,
    vmax: float,
    dpi: int,
    subtitle: str = "",
) -> Image.Image:
    """One frame: nodes colored by scalar signal."""
    fig, ax = plt.subplots(figsize=(5.2, 4.6), dpi=dpi)
    fig.patch.set_facecolor("#0f1419")
    ax.set_facecolor("#0f1419")
    edges = list(g.edges())
    if edges:
        segs = [[pos[u], pos[v]] for u, v in edges]
        lc = LineCollection(segs, colors="#5a6570", linewidths=1.0, alpha=0.7)
        ax.add_collection(lc)
    nodes = list(g.nodes())
    xy = np.array([pos[i] for i in nodes])
    sc = ax.scatter(
        xy[:, 0],
        xy[:, 1],
        c=values,
        cmap="coolwarm",
        s=220,
        vmin=vmin,
        vmax=vmax,
        edgecolors="white",
        linewidths=0.6,
        zorder=3,
    )
    cbar = fig.colorbar(sc, ax=ax, fraction=0.046, pad=0.04)
    cbar.ax.yaxis.set_tick_params(color="white")
    plt.setp(cbar.ax.yaxis.get_ticklabels(), color="white", fontsize=8)
    ax.set_title(title, color="white", fontsize=12, pad=10)
    if subtitle:
        ax.text(
            0.5,
            -0.02,
            subtitle,
            transform=ax.transAxes,
            ha="center",
            va="top",
            color="#b0b8c0",
            fontsize=9,
        )
    ax.set_aspect("equal")
    ax.axis("off")
    fig.tight_layout()
    return _fig_to_pil(fig, dpi)


def make_law_on_graph_gif(cfg: VizConfig) -> Path:
    """Animate ``x_t = (1-α)x_{t-1} + H w_t`` on a fixed graph."""
    adj, g, pos = _er_graph(cfg.num_nodes, mean_degree=4.0, seed=cfg.seed)
    spec = FilterSpec(order=2, sum_scale=8.0, family="poly")
    rng = np.random.default_rng(cfg.seed + 7)
    traj = sample_temporal_signals(
        adj,
        filter_type=0,
        spec=spec,
        num_steps=cfg.traj_len,
        rng=rng,
        alpha=cfg.alpha,
        burn_in=20,
    )  # [T, N]
    frames_idx = list(range(0, min(40, traj.shape[0])))
    block = traj[frames_idx]
    vmin, vmax = float(np.percentile(block, 2)), float(np.percentile(block, 98))
    frames: list[Image.Image] = []
    for t in frames_idx:
        frames.append(
            _draw_signal_graph(
                g,
                pos,
                traj[t],
                title=rf"$x_t=(1-\alpha)x_{{t-1}}+H_\tau(G)w_t$   α={cfg.alpha:.1f}",
                vmin=vmin,
                vmax=vmax,
                dpi=cfg.dpi,
                subtitle=f"t = {t}   |   node color = signal",
            )
        )
    return save_gif(frames, cfg.out_dir / "law_on_graph.gif", cfg.fps)


def make_innovation_filter_gif(cfg: VizConfig) -> Path:
    """Show white noise → graph-filtered innovation spreading across nodes."""
    adj, g, pos = _er_graph(cfg.num_nodes, mean_degree=4.0, seed=cfg.seed + 1)
    spec = FilterSpec(order=2, sum_scale=8.0, family="poly")
    h_mat = graph_filter(adj, filter_type=0, spec=spec)
    rng = np.random.default_rng(cfg.seed + 11)
    frames: list[Image.Image] = []
    for k in range(16):
        w = sample_noise(spec, (1, cfg.num_nodes), rng).reshape(cfg.num_nodes)
        # Blend from raw noise to filtered over the GIF cycle.
        phase = (k % 8) / 7.0
        if k < 8:
            vals = (1.0 - phase) * w + phase * (h_mat @ w)
            label = f"blend → H w   ({phase:.0%})"
        else:
            vals = h_mat @ w
            label = "filtered innovation H w (new draw)"
        vmax = float(np.max(np.abs(vals)) + 1e-6)
        frames.append(
            _draw_signal_graph(
                g,
                pos,
                vals,
                title="Graph filter turns white noise into spatial structure",
                vmin=-vmax,
                vmax=vmax,
                dpi=cfg.dpi,
                subtitle=label,
            )
        )
    return save_gif(frames, cfg.out_dir / "innovation_filter.gif", max(2, cfg.fps // 2))


def make_ar_stitch_schematic_gif(cfg: VizConfig) -> Path:
    """Toy GIF: past window slides as each predicted step is appended."""
    rng = np.random.default_rng(cfg.seed + 3)
    l, h = cfg.past_window, cfg.future_window
    # One node AR toy series for clarity.
    alpha = cfg.alpha
    x = np.zeros(l + h + 5)
    for t in range(1, len(x)):
        x[t] = (1 - alpha) * x[t - 1] + rng.normal(0, 0.4)
    truth = x[l : l + h].copy()
    # Fake stitch preds = truth + accumulating noise.
    stitch = truth + np.cumsum(rng.normal(0, 0.08, size=h))
    joint = truth + rng.normal(0, 0.25, size=h)  # independent-ish errors
    frames: list[Image.Image] = []
    for step in range(h + 1):
        fig, axes = plt.subplots(2, 1, figsize=(7.2, 5.0), dpi=cfg.dpi, sharex=True)
        fig.patch.set_facecolor("#fafafa")
        # Top: AR-stitch rolling
        ax = axes[0]
        t_past = np.arange(-l + 1, 1)
        past_vals = x[step : step + l] if step == 0 else np.concatenate(
            [x[step:l], stitch[:step]]
        )[-l:]
        ax.plot(t_past, past_vals, color="#222", lw=2.2, label="conditioning past")
        if step > 0:
            ax.plot(np.arange(1, step + 1), stitch[:step], "o-", color="#d62728", label="stitched so far")
        ax.plot(np.arange(1, h + 1), truth, "--", color="gray", alpha=0.7, label="truth")
        ax.axvline(0.5, color="#888", ls=":", lw=1)
        ax.set_ylabel("signal")
        ax.set_title(f"AR-stitch: sample 1 step, append, repeat  ({step}/{h})")
        ax.legend(loc="upper left", fontsize=8, frameon=False)
        ax.set_ylim(np.min(x) - 0.5, np.max(x) + 0.5)
        # Bottom: joint (all-at-once)
        ax2 = axes[1]
        ax2.plot(t_past, x[:l], color="#222", lw=2.2, label="past (fixed)")
        ax2.plot(np.arange(1, h + 1), truth, "--", color="gray", alpha=0.7, label="truth")
        if step == 0:
            ax2.text(0.5, 0.5, "joint waits…", transform=ax2.transAxes, ha="center", color="#1f77b4")
        else:
            # Reveal joint gradually for visual parallel, but conceptually one shot.
            reveal = min(step, h)
            ax2.plot(
                np.arange(1, reveal + 1),
                joint[:reveal],
                "s-",
                color="#1f77b4",
                label="joint (full horizon in one sample)",
            )
        ax2.axvline(0.5, color="#888", ls=":", lw=1)
        ax2.set_xlabel("relative time")
        ax2.set_ylabel("signal")
        ax2.set_title("Joint: denoise the whole future window at once")
        ax2.legend(loc="upper left", fontsize=8, frameon=False)
        ax2.set_ylim(np.min(x) - 0.5, np.max(x) + 0.5)
        fig.tight_layout()
        frames.append(_fig_to_pil(fig, cfg.dpi))
    return save_gif(frames, cfg.out_dir / "ar_stitch_schematic.gif", max(2, cfg.fps // 2))


def _load_diffusion_from_ckpt(
    ckpt_path: Path,
    past_window: int,
    future_window: int,
    device: torch.device,
) -> DDIM:
    """Rebuild U-GNN+DDIM and load ``model`` weights from a stitch experiment ckpt."""
    blob = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    exp = blob.get("exp", {})
    num_timesteps = int(exp.get("num_timesteps", 200))
    sampling_timesteps = int(exp.get("sampling_timesteps", 20))
    base_channels = int(exp.get("base_channels", 32))
    model = build_model(past_window, future_window, num_timesteps, base_channels)
    model.load_state_dict(blob["model"])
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
    diffusion.eval()
    return diffusion


def _pick_test_item(cfg: VizConfig) -> tuple[Data, np.ndarray, nx.Graph, dict]:
    """Build a tiny temporal test set and return one window + graph layout."""
    exp = ExperimentConfig(
        out_dir=str(cfg.out_dir),
        device=cfg.device,
        seed=cfg.seed,
        alpha=cfg.alpha,
        past_window=cfg.past_window,
        future_window=cfg.future_window,
        num_nodes=cfg.num_nodes,
        max_test_windows=8,
        n_samples=cfg.n_samples,
    )
    builder = SyntheticERTemporalBuilder()
    ds_cfg = build_dataset_cfg(exp, future_window=cfg.future_window)
    # Keep graphs tiny for viz.
    ds_cfg = OmegaConf.merge(
        ds_cfg,
        OmegaConf.create(
            {
                "num_train_graphs": 2,
                "num_val_graphs": 1,
                "num_test_graphs": 1,
                "num_train_val_graphs": 1,
                "trajectories_per_graph": 1,
                "trajectory_length": 160,
                "max_train_windows": 32,
                "max_test_windows": 4,
            }
        ),
    )
    datasets = builder.build_datasets(ds_cfg)
    item = datasets["test"][0]
    series = builder._series["test"][0]
    adj = series.adjacency
    g = nx.from_numpy_array(adj)
    pos = nx.spring_layout(g, seed=cfg.seed, k=1.4 / np.sqrt(cfg.num_nodes))
    return item, adj, g, pos


def make_forecast_gifs(cfg: VizConfig) -> list[Path]:
    """Sample joint/stitch from checkpoints and animate forecast rollout."""
    if cfg.ckpt_dir is None:
        logger.warning("no --ckpt-dir; skipping forecast GIFs")
        return []
    joint_path = cfg.ckpt_dir / "joint.pt"
    h1_path = cfg.ckpt_dir / "h1.pt"
    if not joint_path.is_file() or not h1_path.is_file():
        logger.warning("missing ckpts in %s; skipping forecast GIFs", cfg.ckpt_dir)
        return []

    device = torch.device(
        cfg.device if cfg.device != "mps" or torch.backends.mps.is_available() else "cpu"
    )
    set_seed(cfg.seed)
    item, _adj, g, pos = _pick_test_item(cfg)
    joint = _load_diffusion_from_ckpt(joint_path, cfg.past_window, cfg.future_window, device)
    h1 = _load_diffusion_from_ckpt(h1_path, cfg.past_window, 1, device)

    logger.info("sampling joint + stitch ensembles for viz (K=%d) ...", cfg.n_samples)
    joint_ens = joint_sample(
        joint, item, cfg.future_window, cfg.n_samples, device, cfg.seed
    ).numpy()
    stitch_ens = ar_stitch_sample(
        h1, item, cfg.future_window, cfg.n_samples, device, cfg.seed
    ).numpy()
    past = item.x.numpy()[:, :, 0].T  # [L, N]
    truth = item.y.numpy()[:, :, 0].T  # [H, N]
    node = 0

    # --- 1) time-series fan rollout GIF ---
    l, h = past.shape[0], truth.shape[0]
    t_past = np.arange(-l + 1, 1)
    frames: list[Image.Image] = []
    for step in range(1, h + 1):
        fig, ax = plt.subplots(figsize=(7.5, 4.2), dpi=cfg.dpi)
        ax.plot(t_past, past[:, node], color="black", lw=2, label="past")
        ax.plot(np.arange(1, h + 1), truth[:, node], color="black", ls="--", lw=1.8, label="truth")
        for name, ens, color in [
            ("joint", joint_ens, "#1f77b4"),
            ("stitch", stitch_ens, "#d62728"),
        ]:
            mean = ens[:, :step, node].mean(axis=0)
            lo = np.quantile(ens[:, :step, node], 0.1, axis=0)
            hi = np.quantile(ens[:, :step, node], 0.9, axis=0)
            xs = np.arange(1, step + 1)
            ax.plot(xs, mean, color=color, lw=2, label=f"{name} mean")
            ax.fill_between(xs, lo, hi, color=color, alpha=0.22)
        ax.axvline(0.5, color="gray", ls=":", lw=1)
        ax.set_xlim(-l, h + 0.5)
        ymin = float(min(past[:, node].min(), truth[:, node].min(), joint_ens[:, :, node].min()) - 0.3)
        ymax = float(max(past[:, node].max(), truth[:, node].max(), joint_ens[:, :, node].max()) + 0.3)
        ax.set_ylim(ymin, ymax)
        ax.set_xlabel("relative time")
        ax.set_ylabel(f"node {node} (standardized)")
        ax.set_title(f"Forecast rollout — revealing step {step}/{h}")
        ax.legend(loc="upper left", fontsize=8, frameon=False, ncol=2)
        ax.grid(True, alpha=0.25)
        fig.tight_layout()
        frames.append(_fig_to_pil(fig, cfg.dpi))
    paths = [save_gif(frames, cfg.out_dir / "forecast_rollout.gif", max(2, cfg.fps // 2))]

    # --- 2) spatial GIFs: truth / joint median / stitch median ---
    j_med = np.median(joint_ens, axis=0)  # [H, N]
    s_med = np.median(stitch_ens, axis=0)
    # Shared color scale across methods for fair comparison.
    stack = np.concatenate([truth, j_med, s_med], axis=0)
    vmin, vmax = float(np.percentile(stack, 5)), float(np.percentile(stack, 95))

    def _spatial_gif(arr: np.ndarray, name: str, title: str) -> Path:
        fr: list[Image.Image] = []
        for t in range(h):
            fr.append(
                _draw_signal_graph(
                    g,
                    pos,
                    arr[t],
                    title=f"{title}  |  horizon t+{t + 1}",
                    vmin=vmin,
                    vmax=vmax,
                    dpi=cfg.dpi,
                    subtitle="node color = predicted / true signal",
                )
            )
        return save_gif(fr, cfg.out_dir / name, max(2, cfg.fps // 2))

    paths.append(_spatial_gif(truth, "forecast_graph_truth.gif", "Ground truth future"))
    paths.append(_spatial_gif(j_med, "forecast_graph_joint.gif", "Joint median forecast"))
    paths.append(_spatial_gif(s_med, "forecast_graph_stitch.gif", "AR-stitch median forecast"))

    # Static side-by-side at mid horizon.
    mid = h // 2
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.8), dpi=cfg.dpi)
    fig.patch.set_facecolor("#0f1419")
    for ax, arr, title in [
        (axes[0], truth[mid], f"truth t+{mid + 1}"),
        (axes[1], j_med[mid], f"joint median t+{mid + 1}"),
        (axes[2], s_med[mid], f"stitch median t+{mid + 1}"),
    ]:
        ax.set_facecolor("#0f1419")
        edges = list(g.edges())
        if edges:
            segs = [[pos[u], pos[v]] for u, v in edges]
            ax.add_collection(LineCollection(segs, colors="#5a6570", linewidths=0.9, alpha=0.7))
        nodes = list(g.nodes())
        xy = np.array([pos[i] for i in nodes])
        sc = ax.scatter(
            xy[:, 0],
            xy[:, 1],
            c=arr,
            cmap="coolwarm",
            s=160,
            vmin=vmin,
            vmax=vmax,
            edgecolors="white",
            linewidths=0.5,
            zorder=3,
        )
        ax.set_title(title, color="white", fontsize=11)
        ax.set_aspect("equal")
        ax.axis("off")
    fig.colorbar(sc, ax=axes.ravel().tolist(), fraction=0.02, pad=0.02)
    fig.suptitle("Same horizon, three views", color="white", fontsize=13, y=1.02)
    fig.tight_layout()
    panel = cfg.out_dir / "forecast_graph_panel_mid.png"
    fig.savefig(panel, dpi=cfg.dpi, facecolor=fig.get_facecolor(), bbox_inches="tight")
    plt.close(fig)
    paths.append(panel)
    logger.info("wrote %s", panel)
    return paths


def write_index(cfg: VizConfig, paths: Sequence[Path]) -> Path:
    """Write a markdown index with absolute file links."""
    index = cfg.out_dir / "viz_index.md"
    lines = [
        "# Synthetic temporal visuals",
        "",
        "Click a path to open the file locally.",
        "",
    ]
    for p in paths:
        lines.append(f"- [{p.name}]({p.resolve().as_uri()})")
    index.write_text("\n".join(lines) + "\n")
    return index


def parse_args() -> VizConfig:
    """CLI → ``VizConfig``."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out-dir", type=str, default="artifacts/synthetic_temporal_viz")
    p.add_argument(
        "--ckpt-dir",
        type=str,
        default="artifacts/synthetic_temporal_stitch_ep60",
        help="Directory with joint.pt / h1.pt (empty string to skip forecast GIFs)",
    )
    p.add_argument("--device", type=str, default="mps")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--alpha", type=float, default=0.3)
    p.add_argument("--num-nodes", type=int, default=20)
    p.add_argument("--traj-len", type=int, default=80)
    p.add_argument("--past-window", type=int, default=12)
    p.add_argument("--future-window", type=int, default=12)
    p.add_argument("--n-samples", type=int, default=6)
    p.add_argument("--dpi", type=int, default=120)
    p.add_argument("--fps", type=int, default=4)
    args = p.parse_args()
    ckpt = Path(args.ckpt_dir) if args.ckpt_dir else None
    return VizConfig(
        out_dir=Path(args.out_dir),
        ckpt_dir=ckpt,
        device=args.device,
        seed=args.seed,
        alpha=args.alpha,
        num_nodes=args.num_nodes,
        traj_len=args.traj_len,
        past_window=args.past_window,
        future_window=args.future_window,
        n_samples=args.n_samples,
        dpi=args.dpi,
        fps=args.fps,
    )


def main() -> None:
    """Generate all explanatory GIFs / panels."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    cfg = parse_args()
    cfg.out_dir.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []
    paths.append(make_law_on_graph_gif(cfg))
    paths.append(make_innovation_filter_gif(cfg))
    paths.append(make_ar_stitch_schematic_gif(cfg))
    paths.extend(make_forecast_gifs(cfg))
    index = write_index(cfg, paths)
    paths.append(index)
    logger.info("done — index at %s", index.resolve())


if __name__ == "__main__":
    main()
