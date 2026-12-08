#!/usr/bin/env python3
"""Evaluate a frozen GraphSignalICL checkpoint on Molène L=12→H=12 transfer.

Protocol: train windows = context; test pasts = queries; no weight updates.

Example::

    python scripts/icl/eval_molene_icl.py \\
        --ckpt artifacts/graph_signal_icl/smoke/model.pt \\
        --data-dir data/sensor/molene \\
        --device cpu
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any

import torch

from graph_signal_diffusion.icl.episodes import MoleneWindowBank
from graph_signal_diffusion.icl.metrics import mae, rmse
from graph_signal_diffusion.icl.model import GraphSignalICL, GraphSignalICLConfig

logger = logging.getLogger("eval_molene_icl")


def _resolve_device(name: str) -> torch.device:
    """Map a device string to a usable ``torch.device``.

    Args:
        name: ``cpu``, ``mps``, or ``cuda``.

    Returns:
        Torch device.
    """
    key = name.lower()
    if key == "mps" and torch.backends.mps.is_available():
        return torch.device("mps")
    if key == "cuda" and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def _context_mean_baseline(episode_support_future: torch.Tensor, n_query: int) -> torch.Tensor:
    """Predict the mean of support futures for every query.

    Args:
        episode_support_future: ``[K, N, H]``.
        n_query: Number of queries.

    Returns:
        ``[Q, N, H]`` constant prediction.
    """
    mean_fut = episode_support_future.mean(dim=0, keepdim=True)  # [1, N, H]
    return mean_fut.expand(n_query, -1, -1).contiguous()


def evaluate(args: argparse.Namespace) -> dict[str, Any]:
    """Run Molène transfer eval for one or more context sizes.

    Args:
        args: Parsed CLI args.

    Returns:
        Metrics dictionary.
    """
    device = _resolve_device(args.device)
    ckpt = torch.load(args.ckpt, map_location="cpu")
    cfg_dict = dict(ckpt["config"])
    config = GraphSignalICLConfig(**cfg_dict)
    model = GraphSignalICL(config)
    model.load_state_dict(ckpt["model"])
    model.to(device)
    model.eval()

    bank = MoleneWindowBank(
        data_dir=args.data_dir,
        past_window=int(config.past_window),
        future_window=int(config.future_window),
        train_frac=float(args.train_frac),
        stride=int(args.stride),
    )
    logger.info(
        "Molène bank: train_windows=%d test_windows=%d N=%d",
        len(bank.train_starts),
        len(bank.test_starts),
        bank.num_nodes,
    )

    k_list = [int(x) for x in args.k_list.split(",") if x.strip()]
    results: dict[str, Any] = {
        "ckpt": str(args.ckpt),
        "device": str(device),
        "n_train_windows": len(bank.train_starts),
        "n_test_windows": len(bank.test_starts),
        "by_k": {},
    }

    for k in k_list:
        ep = bank.make_episode(
            k_support=k,
            max_queries=int(args.max_queries) if args.max_queries > 0 else None,
            seed=int(args.seed),
        )
        # Weights are N-agnostic (per-node ICL + shared GNN), so synthetic
        # pretraining at a different N still runs on Molène N=32.
        with torch.no_grad():
            baseline = _context_mean_baseline(ep.support_future, ep.query_past.shape[0])
            base_mae = float(mae(baseline, ep.query_future).item())
            base_rmse = float(rmse(baseline, ep.query_future).item())

            pred = model(
                ep.support_past.to(device),
                ep.support_future.to(device),
                ep.query_past.to(device),
                ep.edge_index.to(device),
                ep.edge_weight.to(device),
            )
            tgt = ep.query_future.to(device)
            row: dict[str, Any] = {
                "k": k,
                "n_query": int(ep.query_past.shape[0]),
                "context_mean_mae": base_mae,
                "context_mean_rmse": base_rmse,
                "model_mae": float(mae(pred, tgt).item()),
                "model_rmse": float(rmse(pred, tgt).item()),
                "neural_evaluated": True,
                "train_num_nodes": ckpt.get("args", {}).get("num_nodes"),
                "molene_num_nodes": ep.num_nodes,
            }

        results["by_k"][str(k)] = row
        logger.info("k=%d metrics=%s", k, json.dumps(row))

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2))
    logger.info("wrote %s", out_path)
    return results


def build_parser() -> argparse.ArgumentParser:
    """Create the CLI parser.

    Returns:
        Argument parser.
    """
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ckpt", type=str, required=True)
    p.add_argument("--data-dir", type=str, default="data/sensor/molene")
    p.add_argument("--out", type=str, default="artifacts/graph_signal_icl/molene_eval.json")
    p.add_argument("--device", type=str, default="cpu")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--train-frac", type=float, default=0.7)
    p.add_argument("--stride", type=int, default=12)
    p.add_argument("--k-list", type=str, default="1,4,8")
    p.add_argument("--max-queries", type=int, default=32)
    return p


def main() -> None:
    """CLI entry point."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = build_parser().parse_args()
    evaluate(args)


if __name__ == "__main__":
    main()
