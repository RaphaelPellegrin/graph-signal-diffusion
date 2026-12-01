#!/usr/bin/env python3
"""Chapter-2 GIFs: compare temporal laws (GVAR / heat / wave / AR1) on one graph.

Writes under ``artifacts/synthetic_temporal_ch2_viz/``:

- ``law_<process>.gif`` — each process evolving on a shared ER layout
- ``laws_side_by_side.gif`` — 2×2 montage of the four processes
- ``node0_timeseries.png`` — one-node traces for all processes

Example::

    PYTHONPATH=src python scripts/synthetic/make_chapter2_viz.py
"""

from __future__ import annotations

import argparse
import io
import logging
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
from matplotlib.collections import LineCollection
from PIL import Image

_REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_REPO / "src"))

from graph_signal_diffusion.datasets.synthetic_er.generator import (  # noqa: E402
    FilterSpec,
    sample_temporal_process,
)

logger = logging.getLogger("ch2_viz")

PROCESSES = ("ar1_filter", "gvar", "heat", "wave")
TITLES = {
    "ar1_filter": r"Ch1: AR1+filter  $x_t=(1-\alpha)x_{t-1}+Hw_t$",
    "gvar": r"Ch2: GVAR  $x_t=a_1 S x_{t-1}+a_2 S^2 x_{t-2}+\sigma w_t$",
    "heat": r"Ch2: heat  $x_t=(I-\gamma L)x_{t-1}+\sigma w_t$",
    "wave": r"Ch2: wave  $x_t\approx 2x_{t-1}-x_{t-2}-c^2 L x_{t-1}$",
}


def _er_graph(n: int, seed: int) -> tuple[np.ndarray, nx.Graph, dict]:
    """Shared ER graph + spring layout for fair visual comparison."""
    rng = np.random.default_rng(seed)
    p = min(0.9, 4.0 / max(n - 1, 1))
    g = nx.erdos_renyi_graph(n, p, seed=int(rng.integers(0, 2**31 - 1)))
    for i in range(n):
        g.add_edge(i, (i + 1) % n)
    adj = nx.to_numpy_array(g, dtype=np.float64)
    pos = nx.spring_layout(g, seed=seed, k=1.4 / np.sqrt(n))
    return adj, g, pos


def _fig_to_pil(fig: plt.Figure, dpi: int) -> Image.Image:
    """Rasterize figure to RGB PIL."""
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi, facecolor=fig.get_facecolor())
    plt.close(fig)
    buf.seek(0)
    return Image.open(buf).convert("RGB")


def save_gif(frames: list[Image.Image], path: Path, fps: int) -> Path:
    """Write looping GIF."""
    path.parent.mkdir(parents=True, exist_ok=True)
    duration = max(1, int(1000 / max(fps, 1)))
    frames[0].save(
        path, save_all=True, append_images=frames[1:], duration=duration, loop=0
    )
    logger.info("wrote %s (%d frames)", path, len(frames))
    return path


def _draw_graph(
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
    """One dark-theme graph frame."""
    fig, ax = plt.subplots(figsize=(5.0, 4.4), dpi=dpi)
    fig.patch.set_facecolor("#0f1419")
    ax.set_facecolor("#0f1419")
    edges = list(g.edges())
    if edges:
        segs = [[pos[u], pos[v]] for u, v in edges]
        ax.add_collection(LineCollection(segs, colors="#5a6570", linewidths=1.0, alpha=0.7))
    nodes = list(g.nodes())
    xy = np.array([pos[i] for i in nodes])
    sc = ax.scatter(
        xy[:, 0],
        xy[:, 1],
        c=values,
        cmap="coolwarm",
        s=200,
        vmin=vmin,
        vmax=vmax,
        edgecolors="white",
        linewidths=0.5,
        zorder=3,
    )
    cbar = fig.colorbar(sc, ax=ax, fraction=0.046, pad=0.04)
    cbar.ax.yaxis.set_tick_params(color="white")
    plt.setp(cbar.ax.yaxis.get_ticklabels(), color="white", fontsize=7)
    ax.set_title(title, color="white", fontsize=10, pad=8)
    if subtitle:
        ax.text(
            0.5,
            -0.03,
            subtitle,
            transform=ax.transAxes,
            ha="center",
            color="#b0b8c0",
            fontsize=8,
        )
    ax.set_aspect("equal")
    ax.axis("off")
    fig.tight_layout()
    return _fig_to_pil(fig, dpi)


def main() -> None:
    """Generate chapter-2 process comparison visuals."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out-dir", default="artifacts/synthetic_temporal_ch2_viz")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--num-nodes", type=int, default=20)
    p.add_argument("--num-steps", type=int, default=48)
    p.add_argument("--fps", type=int, default=4)
    p.add_argument("--dpi", type=int, default=110)
    args = p.parse_args()
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    adj, g, pos = _er_graph(args.num_nodes, args.seed)
    spec = FilterSpec(order=2, sum_scale=8.0, family="poly")
    trajs: dict[str, np.ndarray] = {}
    for process in PROCESSES:
        rng = np.random.default_rng(args.seed + 17 + hash(process) % 1000)
        trajs[process] = sample_temporal_process(
            adj,
            filter_type=0,
            spec=spec,
            num_steps=args.num_steps,
            rng=rng,
            process=process,
            alpha=0.3,
            burn_in=30,
        )

    # Per-process GIFs
    for process, traj in trajs.items():
        vmin, vmax = float(np.percentile(traj, 3)), float(np.percentile(traj, 97))
        frames = [
            _draw_graph(
                g,
                pos,
                traj[t],
                title=TITLES[process],
                vmin=vmin,
                vmax=vmax,
                dpi=args.dpi,
                subtitle=f"t={t}",
            )
            for t in range(min(36, traj.shape[0]))
        ]
        save_gif(frames, out / f"law_{process}.gif", args.fps)

    # Side-by-side montage GIF
    n_frames = min(36, min(t.shape[0] for t in trajs.values()))
    scales = {
        proc: (float(np.percentile(tr, 3)), float(np.percentile(tr, 97)))
        for proc, tr in trajs.items()
    }
    montage: list[Image.Image] = []
    for t in range(n_frames):
        fig, axes = plt.subplots(2, 2, figsize=(9.0, 8.0), dpi=args.dpi)
        fig.patch.set_facecolor("#0f1419")
        for ax, process in zip(axes.ravel(), PROCESSES):
            ax.set_facecolor("#0f1419")
            vmin, vmax = scales[process]
            edges = list(g.edges())
            if edges:
                segs = [[pos[u], pos[v]] for u, v in edges]
                ax.add_collection(
                    LineCollection(segs, colors="#5a6570", linewidths=0.8, alpha=0.7)
                )
            nodes = list(g.nodes())
            xy = np.array([pos[i] for i in nodes])
            ax.scatter(
                xy[:, 0],
                xy[:, 1],
                c=trajs[process][t],
                cmap="coolwarm",
                s=120,
                vmin=vmin,
                vmax=vmax,
                edgecolors="white",
                linewidths=0.4,
                zorder=3,
            )
            ax.set_title(process, color="white", fontsize=11)
            ax.set_aspect("equal")
            ax.axis("off")
        fig.suptitle(f"Chapter 2 processes  |  t={t}", color="white", fontsize=13)
        fig.tight_layout()
        montage.append(_fig_to_pil(fig, args.dpi))
    save_gif(montage, out / "laws_side_by_side.gif", args.fps)

    # One-node time series comparison
    fig, ax = plt.subplots(figsize=(8.0, 4.0), dpi=140)
    for process, traj in trajs.items():
        ax.plot(traj[:, 0], label=process, lw=1.6)
    ax.set_xlabel("t")
    ax.set_ylabel("node 0 signal")
    ax.set_title("Same graph, different temporal laws (node 0)")
    ax.legend(frameon=False, fontsize=9)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    path = out / "node0_timeseries.png"
    fig.savefig(path)
    plt.close(fig)
    logger.info("wrote %s", path)

    index = out / "viz_index.md"
    lines = ["# Chapter 2 temporal-law visuals", ""]
    for name in [
        "laws_side_by_side.gif",
        "node0_timeseries.png",
        *[f"law_{p}.gif" for p in PROCESSES],
    ]:
        pth = (out / name).resolve()
        lines.append(f"- [{name}]({pth.as_uri()})")
    index.write_text("\n".join(lines) + "\n")
    logger.info("done → %s", index)


if __name__ == "__main__":
    main()
