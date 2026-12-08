#!/usr/bin/env python3
"""Frozen GraphSignalICL transfer on Molène L=12→H=12 (°C).

Protocol matches TabICL / TimeXer / Notion:
  timesteps 521/74/149 → windows 498/51/126; context = train windows;
  queries = test (and val for σ); no weight updates.

Example::

    PYTHONPATH=src conda run -n gsd python scripts/icl/eval_molene_icl.py \\
      --ckpt artifacts/graph_signal_icl/pretrain_10k/model.pt \\
      --data-dir data/sensor/molene --device cpu \\
      --k-list 1,4,8,16,32,64,498
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import torch

from graph_signal_diffusion.icl.episodes import MoleneWindowBank
from graph_signal_diffusion.icl.metrics import (
    fit_horizon_sigma_qnh,
    mae_np,
    summarize_qnh,
)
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


def _context_mean_baseline(support_future_c: np.ndarray, n_query: int) -> np.ndarray:
    """Predict the mean of support futures (°C) for every query.

    Args:
        support_future_c: ``[K, N, H]`` in °C.
        n_query: Number of queries.

    Returns:
        ``[Q, N, H]``.
    """
    mean_fut = support_future_c.mean(axis=0, keepdims=True)
    return np.repeat(mean_fut, n_query, axis=0)


@torch.no_grad()
def _predict_celsius(
    model: GraphSignalICL,
    bank: MoleneWindowBank,
    k_support: int,
    query_split: str,
    device: torch.device,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Run frozen ICL and inverse-transform to °C.

    Args:
        model: Checkpointed model.
        bank: Molène window bank.
        k_support: Context size (``>=498`` uses all train windows).
        query_split: ``val`` or ``test``.
        device: Torch device.
        seed: Support subsample seed.

    Returns:
        ``(pred_c, true_c, support_future_c)`` with shapes ``[Q,N,H]``, ``[Q,N,H]``, ``[K,N,H]``.
    """
    ep = bank.make_episode(
        k_support=k_support,
        query_split=query_split,
        seed=seed,
        units="standardized",
    )
    pred_z = model(
        ep.support_past.to(device),
        ep.support_future.to(device),
        ep.query_past.to(device),
        ep.edge_index.to(device),
        ep.edge_weight.to(device),
    )
    pred_c = bank.inverse_transform(pred_z.cpu().numpy())
    true_c = bank.inverse_transform(ep.query_future.numpy())
    support_c = bank.inverse_transform(ep.support_future.numpy())
    return pred_c, true_c, support_c


def evaluate(args: argparse.Namespace) -> dict[str, Any]:
    """Run Molène °C transfer eval for one or more context sizes.

    Args:
        args: Parsed CLI args.

    Returns:
        Metrics dictionary.
    """
    device = _resolve_device(args.device)
    ckpt = torch.load(args.ckpt, map_location="cpu")
    cfg_dict = dict(ckpt["config"])
    # Backward-compat for smoke checkpoints without use_gnn.
    cfg_dict.setdefault("use_gnn", True)
    config = GraphSignalICLConfig(**{k: v for k, v in cfg_dict.items() if k in GraphSignalICLConfig.__dataclass_fields__})
    model = GraphSignalICL(config)
    model.load_state_dict(ckpt["model"])
    model.to(device)
    model.eval()

    bank = MoleneWindowBank(
        data_dir=args.data_dir,
        past_window=int(config.past_window),
        future_window=int(config.future_window),
        stride=1,
    )
    logger.info(
        "Molène bank: train=%d val=%d test=%d N=%d use_gnn=%s",
        len(bank.train_starts),
        len(bank.val_starts),
        len(bank.test_starts),
        bank.num_nodes,
        config.use_gnn,
    )

    k_list = [int(x) for x in args.k_list.split(",") if x.strip()]
    results: dict[str, Any] = {
        "ckpt": str(args.ckpt),
        "device": str(device),
        "units": "celsius",
        "protocol": {
            "timestep_borders": {"train": 521, "val": 74, "test": 149},
            "windows": {
                "train": len(bank.train_starts),
                "val": len(bank.val_starts),
                "test": len(bank.test_starts),
            },
            "L": int(config.past_window),
            "H": int(config.future_window),
        },
        "use_gnn": bool(config.use_gnn),
        "by_k": {},
        "baselines_reference": {
            "graph_AR": {"mae": 1.530, "rmse": 1.896, "crps": 1.118},
            "TimeXer": {"mae": 1.583, "rmse": 2.118, "crps": 1.183},
            "U_GNN_TAG": {"mae": 1.722, "rmse": 2.087, "crps": 1.272},
            "TabICL": {"mae": 1.766, "rmse": 2.410, "crps": 1.310},
            "TabPFN": {"mae": 1.861, "rmse": 2.586, "crps": 1.390},
        },
    }

    # Fit σ once at the largest requested K (or full train) on val.
    sigma_k = max(k_list) if k_list else len(bank.train_starts)
    val_pred, val_true, _ = _predict_celsius(
        model, bank, k_support=sigma_k, query_split="val", device=device, seed=int(args.seed)
    )
    sigma = fit_horizon_sigma_qnh(val_pred, val_true)
    results["val_at_sigma_k"] = summarize_qnh(val_pred, val_true, sigma=sigma)
    results["sigma_k"] = int(sigma_k)

    for k in k_list:
        pred, true, support_c = _predict_celsius(
            model, bank, k_support=k, query_split="test", device=device, seed=int(args.seed)
        )
        row = summarize_qnh(pred, true, sigma=sigma)
        baseline = _context_mean_baseline(support_c, pred.shape[0])
        row["k"] = int(min(k, len(bank.train_starts)) if k > 0 else len(bank.train_starts))
        if k <= 0 or k >= len(bank.train_starts):
            row["k"] = len(bank.train_starts)
        else:
            row["k"] = int(k)
        row["context_mean_mae"] = mae_np(baseline, true)
        row["requested_k"] = int(k)
        results["by_k"][str(k)] = row
        logger.info(
            "k=%s test MAE=%.4f RMSE=%.4f CRPS†=%.4f (context-mean MAE=%.4f)",
            k,
            row["mae"],
            row["rmse"],
            row.get("crps_gaussian_k50", float("nan")),
            row["context_mean_mae"],
        )

    # MAE vs K plot
    ks = [results["by_k"][str(k)]["k"] for k in k_list]
    maes = [results["by_k"][str(k)]["mae"] for k in k_list]
    fig, ax = plt.subplots(figsize=(5, 3.2))
    ax.plot(ks, maes, marker="o", color="#1f4e79", label="GraphSignalICL")
    ax.axhline(1.766, color="#888", ls="--", lw=1, label="TabICL 1.766")
    ax.axhline(1.530, color="#2a9d8f", ls=":", lw=1, label="graph AR 1.530")
    ax.set_xlabel("K (train context windows)")
    ax.set_ylabel("Molène test MAE (°C)")
    ax.set_title("Frozen ICL transfer vs K")
    ax.legend(fontsize=8)
    fig.tight_layout()
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plot_path = out_path.with_suffix(".mae_vs_k.png")
    fig.savefig(plot_path, dpi=120)
    plt.close(fig)
    results["mae_vs_k_plot"] = str(plot_path)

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
    p.add_argument("--out", type=str, default="artifacts/graph_signal_icl/molene_eval_c.json")
    p.add_argument("--device", type=str, default="cpu")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--k-list", type=str, default="1,4,8,16,32,64,498")
    return p


def main() -> None:
    """CLI entry point."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = build_parser().parse_args()
    evaluate(args)


if __name__ == "__main__":
    main()
