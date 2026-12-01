#!/usr/bin/env python3
"""Cartesian L×H sweep for synthetic temporal stitch vs joint.

Runs ``L,H ∈ {6,12,24,48}`` (16 cells) with the Ch1 ``ar1_filter`` law by default.
Writes per-cell artifacts under ``--root/L{L}_H{H}/`` and a summary JSON + heatmaps.

Example::

    PYTHONPATH=src python scripts/synthetic/run_lh_cartesian_sweep.py --device mps
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import subprocess
import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

logger = logging.getLogger("lh_sweep")

DEFAULT_GRID = (6, 12, 24, 48)


def run_one(
    *,
    python: str,
    repo: Path,
    out_dir: Path,
    device: str,
    seed: int,
    process: str,
    past: int,
    future: int,
    epochs: int,
    n_samples: int,
    sampling_timesteps: int,
) -> dict:
    """Launch one ``run_synthetic_temporal_stitch`` job and load metrics."""
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / "run.log"
    cmd = [
        python,
        "-u",
        str(repo / "scripts" / "run_synthetic_temporal_stitch.py"),
        "--device",
        device,
        "--seed",
        str(seed),
        "--process",
        process,
        "--past-window",
        str(past),
        "--future-window",
        str(future),
        "--epochs-joint",
        str(epochs),
        "--epochs-h1",
        str(epochs),
        "--n-samples",
        str(n_samples),
        "--sampling-timesteps",
        str(sampling_timesteps),
        "--out-dir",
        str(out_dir),
        "--wandb",
        "--wandb-group",
        "synthetic_temporal_lh_sweep",
    ]
    logger.info("RUN L=%d H=%d → %s", past, future, out_dir)
    t0 = time.time()
    with log_path.open("w") as logf:
        env = os.environ.copy()
        env["PYTHONPATH"] = "src"
        env["PYTHONUNBUFFERED"] = "1"
        proc = subprocess.run(
            cmd,
            cwd=str(repo),
            env=env,
            stdout=logf,
            stderr=subprocess.STDOUT,
            check=False,
        )
    elapsed = time.time() - t0
    metrics_path = out_dir / "metrics.json"
    if proc.returncode != 0 or not metrics_path.is_file():
        logger.error("FAILED L=%d H=%d rc=%d (see %s)", past, future, proc.returncode, log_path)
        return {
            "past_window": past,
            "future_window": future,
            "ok": False,
            "returncode": proc.returncode,
            "elapsed_sec": elapsed,
        }
    payload = json.loads(metrics_path.read_text())
    met = payload["metrics"]
    row = {
        "past_window": past,
        "future_window": future,
        "ok": True,
        "elapsed_sec": elapsed,
        "process": payload.get("process", process),
        "joint_mae": met["joint_mae"],
        "stitch_mae": met["stitch_mae"],
        "joint_crps": met["joint_crps"],
        "stitch_crps": met["stitch_crps"],
        "joint_rmse": met["joint_rmse"],
        "stitch_rmse": met["stitch_rmse"],
        "mae_winner": "stitch" if met["stitch_mae"] < met["joint_mae"] else "joint",
        "crps_winner": "stitch" if met["stitch_crps"] < met["joint_crps"] else "joint",
        "delta_mae_stitch_minus_joint": met["stitch_mae"] - met["joint_mae"],
    }
    logger.info(
        "DONE L=%d H=%d joint_mae=%.4f stitch_mae=%.4f winner=%s (%.1f min)",
        past,
        future,
        row["joint_mae"],
        row["stitch_mae"],
        row["mae_winner"],
        elapsed / 60.0,
    )
    return row


def plot_heatmaps(rows: list[dict], grid: tuple[int, ...], out_dir: Path) -> list[Path]:
    """Write MAE delta and winner heatmaps over the L×H grid."""
    out_dir.mkdir(parents=True, exist_ok=True)
    n = len(grid)
    idx = {v: i for i, v in enumerate(grid)}
    delta = np.full((n, n), np.nan)
    joint = np.full((n, n), np.nan)
    stitch = np.full((n, n), np.nan)
    for r in rows:
        if not r.get("ok"):
            continue
        i, j = idx[r["past_window"]], idx[r["future_window"]]
        delta[i, j] = r["delta_mae_stitch_minus_joint"]
        joint[i, j] = r["joint_mae"]
        stitch[i, j] = r["stitch_mae"]

    paths: list[Path] = []

    def _heat(mat: np.ndarray, title: str, fname: str, cmap: str, center0: bool = False) -> Path:
        fig, ax = plt.subplots(figsize=(5.6, 4.6), dpi=140)
        if center0:
            vmax = float(np.nanmax(np.abs(mat))) if np.isfinite(mat).any() else 1.0
            im = ax.imshow(mat, cmap=cmap, vmin=-vmax, vmax=vmax)
        else:
            im = ax.imshow(mat, cmap=cmap)
        ax.set_xticks(range(n))
        ax.set_yticks(range(n))
        ax.set_xticklabels([str(v) for v in grid])
        ax.set_yticklabels([str(v) for v in grid])
        ax.set_xlabel("H (forecast horizon)")
        ax.set_ylabel("L (past window)")
        ax.set_title(title)
        for i in range(n):
            for j in range(n):
                val = mat[i, j]
                if np.isfinite(val):
                    ax.text(j, i, f"{val:.3f}", ha="center", va="center", fontsize=8, color="black")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        fig.tight_layout()
        path = out_dir / fname
        fig.savefig(path)
        plt.close(fig)
        paths.append(path)
        return path

    _heat(
        delta,
        "ΔMAE = stitch − joint  (<0 ⇒ stitch better)",
        "heatmap_delta_mae.png",
        "coolwarm",
        center0=True,
    )
    _heat(joint, "Joint MAE", "heatmap_joint_mae.png", "viridis")
    _heat(stitch, "AR-stitch MAE", "heatmap_stitch_mae.png", "viridis")
    return paths


def parse_args() -> argparse.Namespace:
    """CLI."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=str, default="artifacts/synthetic_temporal_lh_sweep")
    p.add_argument("--device", type=str, default="mps")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--process", type=str, default="ar1_filter")
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--n-samples", type=int, default=4)
    p.add_argument("--sampling-timesteps", type=int, default=15)
    p.add_argument("--grid", type=int, nargs="+", default=list(DEFAULT_GRID))
    p.add_argument(
        "--python",
        type=str,
        default=sys.executable,
        help="Python interpreter (default: current)",
    )
    return p.parse_args()


def main() -> None:
    """Run full L×H cartesian sweep and write summary artifacts."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = parse_args()
    repo = Path(__file__).resolve().parents[2]
    root = Path(args.root)
    root.mkdir(parents=True, exist_ok=True)
    grid = tuple(int(x) for x in args.grid)

    rows: list[dict] = []
    t_all = time.time()
    for past in grid:
        for future in grid:
            cell = root / f"L{past}_H{future}"
            # Resume: skip if metrics already present.
            existing = cell / "metrics.json"
            if existing.is_file():
                payload = json.loads(existing.read_text())
                met = payload["metrics"]
                rows.append(
                    {
                        "past_window": past,
                        "future_window": future,
                        "ok": True,
                        "elapsed_sec": payload.get("elapsed_sec", 0.0),
                        "process": payload.get("process", args.process),
                        "joint_mae": met["joint_mae"],
                        "stitch_mae": met["stitch_mae"],
                        "joint_crps": met["joint_crps"],
                        "stitch_crps": met["stitch_crps"],
                        "joint_rmse": met["joint_rmse"],
                        "stitch_rmse": met["stitch_rmse"],
                        "mae_winner": "stitch" if met["stitch_mae"] < met["joint_mae"] else "joint",
                        "crps_winner": "stitch" if met["stitch_crps"] < met["joint_crps"] else "joint",
                        "delta_mae_stitch_minus_joint": met["stitch_mae"] - met["joint_mae"],
                        "resumed": True,
                    }
                )
                logger.info("SKIP (resume) L=%d H=%d", past, future)
                continue
            rows.append(
                run_one(
                    python=args.python,
                    repo=repo,
                    out_dir=cell,
                    device=args.device,
                    seed=args.seed,
                    process=args.process,
                    past=past,
                    future=future,
                    epochs=args.epochs,
                    n_samples=args.n_samples,
                    sampling_timesteps=args.sampling_timesteps,
                )
            )
            (root / "summary_partial.json").write_text(json.dumps({"rows": rows}, indent=2))

    plot_paths = plot_heatmaps(rows, grid, root)
    summary = {
        "grid": list(grid),
        "process": args.process,
        "epochs": args.epochs,
        "n_samples": args.n_samples,
        "device": args.device,
        "seed": args.seed,
        "elapsed_sec_total": time.time() - t_all,
        "rows": rows,
        "plots": [str(p) for p in plot_paths],
    }
    (root / "summary.json").write_text(json.dumps(summary, indent=2))
    logger.info("ALL DONE → %s (%.1f min)", root / "summary.json", (time.time() - t_all) / 60.0)


if __name__ == "__main__":
    main()
