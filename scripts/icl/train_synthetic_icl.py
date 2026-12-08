#!/usr/bin/env python3
"""Pretrain GraphSignalICL on synthetic ER temporal episodes.

Prefer CPU / small MPS — do not contend with evo MPS jobs.

Example::

    python scripts/icl/train_synthetic_icl.py --device cpu --steps 200 --out artifacts/graph_signal_icl/smoke
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path
from typing import Any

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
    """Draw a list of episodes with a shared random ``K`` in ``[k_min, k_max]``.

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
        preds_list: list[torch.Tensor] = []
        for i in range(batch.support_past.shape[0]):
            e = int(batch.edge_counts[i].item())
            preds_list.append(
                model(
                    batch.support_past[i],
                    batch.support_future[i],
                    batch.query_past[i],
                    batch.edge_index[i, :, :e],
                    batch.edge_weight[i, :e],
                )
            )
        pred = torch.stack(preds_list, dim=0)
        loss = loss_fn(pred, batch.query_future)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        if step % int(args.log_every) == 0 or step == 1:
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

    # Quick held-out eval: fixed K on fresh episodes.
    model.eval()
    eval_maes: list[float] = []
    eval_rmses: list[float] = []
    with torch.no_grad():
        for _ in range(int(args.eval_episodes)):
            ep = sampler.sample(k_support=int(args.eval_k), n_query=int(args.n_query))
            pred_e = model(
                ep.support_past.to(device),
                ep.support_future.to(device),
                ep.query_past.to(device),
                ep.edge_index.to(device),
                ep.edge_weight.to(device),
            )
            tgt = ep.query_future.to(device)
            eval_maes.append(float(mae(pred_e, tgt).item()))
            eval_rmses.append(float(rmse(pred_e, tgt).item()))

    metrics: dict[str, Any] = {
        "device": str(device),
        "steps": int(args.steps),
        "seconds": time.time() - t0,
        "checkpoint": str(ckpt_path),
        "train_history": history,
        "eval_k": int(args.eval_k),
        "eval_mae_mean": float(sum(eval_maes) / max(len(eval_maes), 1)),
        "eval_rmse_mean": float(sum(eval_rmses) / max(len(eval_rmses), 1)),
        "num_params": int(sum(p.numel() for p in model.parameters())),
    }
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))
    logger.info(
        "done: eval_mae=%.4f eval_rmse=%.4f ckpt=%s",
        metrics["eval_mae_mean"],
        metrics["eval_rmse_mean"],
        ckpt_path,
    )
    return metrics


def build_parser() -> argparse.ArgumentParser:
    """Create the CLI parser.

    Returns:
        Configured argument parser.
    """
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=str, default="artifacts/graph_signal_icl/smoke")
    p.add_argument("--device", type=str, default="cpu")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--steps", type=int, default=200)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--past-window", type=int, default=12)
    p.add_argument("--future-window", type=int, default=12)
    p.add_argument("--num-nodes", type=int, default=12)
    p.add_argument("--trajectory-length", type=int, default=192)
    p.add_argument("--k-min", type=int, default=1)
    p.add_argument("--k-max", type=int, default=4)
    p.add_argument("--n-query", type=int, default=1)
    p.add_argument("--d-model", type=int, default=64)
    p.add_argument("--n-heads", type=int, default=4)
    p.add_argument("--n-icl-layers", type=int, default=2)
    p.add_argument("--n-gnn-layers", type=int, default=2)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--log-every", type=int, default=20)
    p.add_argument("--eval-episodes", type=int, default=16)
    p.add_argument("--eval-k", type=int, default=4)
    return p


def main() -> None:
    """CLI entry point."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = build_parser().parse_args()
    train(args)


if __name__ == "__main__":
    main()
