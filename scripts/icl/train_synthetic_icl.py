#!/usr/bin/env python3
"""Pretrain GraphSignalICL on synthetic ER temporal episodes.

Prefer CPU — do not contend with evo MPS jobs.

Example::

    PYTHONPATH=src conda run -n gsd python scripts/icl/train_synthetic_icl.py \\
      --device cpu --steps 10000 --out artifacts/graph_signal_icl/pretrain_10k
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import torch
from torch import nn

from graph_signal_diffusion.icl.collate import collate_episodes, move_batch
from graph_signal_diffusion.icl.episodes import SyntheticEpisodeSampler
from graph_signal_diffusion.icl.metrics import mae, rmse
from graph_signal_diffusion.icl.model import GraphSignalICL, GraphSignalICLConfig

logger = logging.getLogger("train_synthetic_icl")


def _resolve_device(name: str) -> torch.device:
    """Map a device string to a ``torch.device``, falling back safely.

    Args:
        name: ``cpu``, ``mps``, or ``cuda``.

    Returns:
        Usable torch device.
    """
    key = name.lower()
    if key == "mps":
        if torch.backends.mps.is_available():
            return torch.device("mps")
        logger.warning("MPS requested but unavailable; using CPU")
        return torch.device("cpu")
    if key == "cuda":
        if torch.cuda.is_available():
            return torch.device("cuda")
        logger.warning("CUDA requested but unavailable; using CPU")
        return torch.device("cpu")
    return torch.device("cpu")


def _sample_batch(
    sampler: SyntheticEpisodeSampler,
    batch_size: int,
    k_min: int,
    k_max: int,
    n_query: int,
) -> list[Any]:
    """Draw episodes with a shared random ``K`` in ``[k_min, k_max]``.

    Args:
        sampler: Synthetic episode factory.
        batch_size: Episodes per step.
        k_min: Inclusive minimum support size.
        k_max: Inclusive maximum support size.
        n_query: Queries per episode.

    Returns:
        List of ``GraphSignalEpisode``.
    """
    k = int(torch.randint(k_min, k_max + 1, (1,)).item())
    return [sampler.sample(k_support=k, n_query=n_query) for _ in range(batch_size)]


def _forward_batch(model: GraphSignalICL, batch: Any) -> torch.Tensor:
    """Run the model on each episode in a collated batch.

    Args:
        model: ICL model.
        batch: ``EpisodeBatch`` on the model device.

    Returns:
        Predictions ``[B, Q, N, H]``.
    """
    preds: list[torch.Tensor] = []
    for i in range(batch.support_past.shape[0]):
        e = int(batch.edge_counts[i].item())
        preds.append(
            model(
                batch.support_past[i],
                batch.support_future[i],
                batch.query_past[i],
                batch.edge_index[i, :, :e],
                batch.edge_weight[i, :e],
            )
        )
    return torch.stack(preds, dim=0)


@torch.no_grad()
def eval_mae_vs_k(
    model: GraphSignalICL,
    sampler: SyntheticEpisodeSampler,
    k_list: list[int],
    n_episodes: int,
    n_query: int,
    device: torch.device,
) -> dict[str, dict[str, float]]:
    """Held-out synthetic MAE/RMSE vs support size ``K``.

    Args:
        model: Trained model.
        sampler: Episode sampler (fresh graphs/processes).
        k_list: Support sizes to evaluate.
        n_episodes: Episodes per ``K``.
        n_query: Queries per episode.
        device: Torch device.

    Returns:
        Mapping ``str(K) -> {mae, rmse}``.
    """
    model.eval()
    out: dict[str, dict[str, float]] = {}
    for k in k_list:
        maes: list[float] = []
        rmses: list[float] = []
        for _ in range(n_episodes):
            ep = sampler.sample(k_support=int(k), n_query=n_query)
            pred = model(
                ep.support_past.to(device),
                ep.support_future.to(device),
                ep.query_past.to(device),
                ep.edge_index.to(device),
                ep.edge_weight.to(device),
            )
            tgt = ep.query_future.to(device)
            maes.append(float(mae(pred, tgt).item()))
            rmses.append(float(rmse(pred, tgt).item()))
        out[str(k)] = {
            "mae": float(sum(maes) / max(len(maes), 1)),
            "rmse": float(sum(rmses) / max(len(rmses), 1)),
        }
    return out


def _plot_curves(history: list[dict[str, float]], out_path: Path) -> None:
    """Save a train-loss / MAE curve PNG.

    Args:
        history: Logged rows with ``step``, ``loss``, ``mae``.
        out_path: Output PNG path.
    """
    if not history:
        return
    steps = [r["step"] for r in history]
    fig, ax = plt.subplots(1, 2, figsize=(8, 3))
    ax[0].plot(steps, [r["loss"] for r in history], color="#1f4e79")
    ax[0].set_title("Train loss")
    ax[0].set_xlabel("step")
    ax[1].plot(steps, [r["mae"] for r in history], color="#c45c26")
    ax[1].set_title("Train MAE")
    ax[1].set_xlabel("step")
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)


def train(args: argparse.Namespace) -> dict[str, Any]:
    """Run online pretraining on synthetic episodes.

    Args:
        args: Parsed CLI arguments.

    Returns:
        Metrics / paths dictionary written to ``metrics.json``.
    """
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = _resolve_device(args.device)
    torch.manual_seed(int(args.seed))

    sampler = SyntheticEpisodeSampler(
        past_window=int(args.past_window),
        future_window=int(args.future_window),
        num_nodes=int(args.num_nodes),
        trajectory_length=int(args.trajectory_length),
        seed=int(args.seed),
    )
    config = GraphSignalICLConfig(
        past_window=int(args.past_window),
        future_window=int(args.future_window),
        d_model=int(args.d_model),
        n_heads=int(args.n_heads),
        n_icl_layers=int(args.n_icl_layers),
        n_gnn_layers=int(args.n_gnn_layers),
        dropout=float(args.dropout),
        use_gnn=not bool(args.no_gnn),
    )
    model = GraphSignalICL(config).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=float(args.lr), weight_decay=1e-4)
    loss_fn = nn.MSELoss()

    history: list[dict[str, float]] = []
    t0 = time.time()
    model.train()
    for step in range(1, int(args.steps) + 1):
        episodes = _sample_batch(
            sampler,
            batch_size=int(args.batch_size),
            k_min=int(args.k_min),
            k_max=int(args.k_max),
            n_query=int(args.n_query),
        )
        batch = move_batch(collate_episodes(episodes), device)
        pred = _forward_batch(model, batch)
        loss = loss_fn(pred, batch.query_future)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        if step % int(args.log_every) == 0 or step == 1 or step == int(args.steps):
            with torch.no_grad():
                row = {
                    "step": float(step),
                    "loss": float(loss.item()),
                    "mae": float(mae(pred, batch.query_future).item()),
                    "rmse": float(rmse(pred, batch.query_future).item()),
                }
            history.append(row)
            logger.info(
                "step %d loss=%.4f mae=%.4f rmse=%.4f",
                step,
                row["loss"],
                row["mae"],
                row["rmse"],
            )

    ckpt_path = out_dir / "model.pt"
    torch.save(
        {
            "model": model.state_dict(),
            "config": config.__dict__,
            "args": vars(args),
        },
        ckpt_path,
    )
    _plot_curves(history, out_dir / "train_curves.png")

    k_list = [int(x) for x in str(args.eval_k_list).split(",") if x.strip()]
    mae_vs_k = eval_mae_vs_k(
        model,
        sampler,
        k_list=k_list,
        n_episodes=int(args.eval_episodes),
        n_query=int(args.n_query),
        device=device,
    )
    logger.info("synthetic MAE vs K: %s", json.dumps(mae_vs_k))

    metrics: dict[str, Any] = {
        "device": str(device),
        "steps": int(args.steps),
        "seconds": time.time() - t0,
        "checkpoint": str(ckpt_path),
        "use_gnn": bool(config.use_gnn),
        "num_params": int(sum(p.numel() for p in model.parameters())),
        "config": config.__dict__,
        "train_history": history,
        "synthetic_mae_vs_k": mae_vs_k,
    }
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))
    logger.info("wrote %s and %s", ckpt_path, out_dir / "metrics.json")
    return metrics


def build_parser() -> argparse.ArgumentParser:
    """Create the CLI parser.

    Returns:
        Configured argument parser.
    """
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=str, default="artifacts/graph_signal_icl/pretrain_10k")
    p.add_argument("--device", type=str, default="cpu")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--steps", type=int, default=10000)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--past-window", type=int, default=12)
    p.add_argument("--future-window", type=int, default=12)
    p.add_argument("--num-nodes", type=int, default=16)
    p.add_argument("--trajectory-length", type=int, default=224)
    p.add_argument("--k-min", type=int, default=1)
    p.add_argument("--k-max", type=int, default=8)
    p.add_argument("--n-query", type=int, default=1)
    p.add_argument("--d-model", type=int, default=96)
    p.add_argument("--n-heads", type=int, default=4)
    p.add_argument("--n-icl-layers", type=int, default=3)
    p.add_argument("--n-gnn-layers", type=int, default=2)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--no-gnn", action="store_true", help="Structure-blind ablation")
    p.add_argument("--log-every", type=int, default=200)
    p.add_argument("--eval-episodes", type=int, default=32)
    p.add_argument("--eval-k-list", type=str, default="0,1,2,4,8")
    return p


def main() -> None:
    """CLI entry point."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = build_parser().parse_args()
    train(args)


if __name__ == "__main__":
    main()
