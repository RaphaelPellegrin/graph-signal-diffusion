#!/usr/bin/env python3
"""Aggregate fair stitch-vs-joint ``metrics.json`` files into a summary table.

Looks under ``artifacts/synthetic_temporal_fair_*`` (including the legacy
``synthetic_temporal_fair_L12H12_s0`` path) and writes mean±std over seeds
per process, plus a flat per-run table.
"""

from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Any


_FAIR_RE = re.compile(
    r"synthetic_temporal_fair_(?P<process>ar1_filter|gvar|heat|wave)"
    r"_L(?P<L>\d+)H(?P<H>\d+)_s(?P<seed>\d+)$"
)
_LEGACY_RE = re.compile(r"synthetic_temporal_fair_L(?P<L>\d+)H(?P<H>\d+)_s(?P<seed>\d+)$")


def _load_run(metrics_path: Path) -> dict[str, Any] | None:
    """Load one metrics.json; return None if unreadable."""
    try:
        payload = json.loads(metrics_path.read_text())
    except (OSError, json.JSONDecodeError):
        return None
    metrics = payload.get("metrics") or {}
    if "joint_mae" not in metrics or "stitch_mae" not in metrics:
        return None
    return payload


def discover_runs(root: Path) -> list[dict[str, Any]]:
    """Discover completed fair runs under ``root``."""
    rows: list[dict[str, Any]] = []
    for metrics_path in sorted(root.glob("synthetic_temporal_fair*/metrics.json")):
        parent = metrics_path.parent.name
        m = _FAIR_RE.match(parent)
        process: str
        past: int
        future: int
        seed: int
        if m:
            process = m.group("process")
            past = int(m.group("L"))
            future = int(m.group("H"))
            seed = int(m.group("seed"))
        else:
            m2 = _LEGACY_RE.match(parent)
            if not m2:
                continue
            process = str((json.loads(metrics_path.read_text()) or {}).get("process", "ar1_filter"))
            past = int(m2.group("L"))
            future = int(m2.group("H"))
            seed = int(m2.group("seed"))
        payload = _load_run(metrics_path)
        if payload is None:
            continue
        metrics = payload["metrics"]
        rows.append(
            {
                "process": process,
                "past_window": past,
                "future_window": future,
                "seed": seed,
                "path": str(metrics_path.parent),
                "joint_mae": metrics["joint_mae"],
                "stitch_mae": metrics["stitch_mae"],
                "joint_rmse": metrics.get("joint_rmse"),
                "stitch_rmse": metrics.get("stitch_rmse"),
                "joint_crps": metrics.get("joint_crps"),
                "stitch_crps": metrics.get("stitch_crps"),
                "joint_w2": metrics.get("joint_w2_true"),
                "stitch_w2": metrics.get("stitch_w2_true"),
                "delta_mae": metrics["stitch_mae"] - metrics["joint_mae"],
                "mae_winner": (
                    "stitch" if metrics["stitch_mae"] < metrics["joint_mae"] else "joint"
                ),
                "elapsed_sec": payload.get("elapsed_sec"),
            }
        )
    return rows


def _mean_std(vals: list[float]) -> dict[str, float]:
    """Return mean and sample std (ddof=1 if n>1)."""
    import statistics

    if not vals:
        return {"mean": float("nan"), "std": float("nan"), "n": 0}
    mean = float(statistics.fmean(vals))
    std = float(statistics.stdev(vals)) if len(vals) > 1 else 0.0
    return {"mean": mean, "std": std, "n": len(vals)}


def aggregate(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Mean±std over seeds for each process / L / H."""
    groups: dict[tuple[str, int, int], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        key = (row["process"], int(row["past_window"]), int(row["future_window"]))
        groups[key].append(row)
    out: list[dict[str, Any]] = []
    for (process, past, future), items in sorted(groups.items()):
        entry: dict[str, Any] = {
            "process": process,
            "past_window": past,
            "future_window": future,
            "seeds": sorted(int(x["seed"]) for x in items),
        }
        for metric in (
            "joint_mae",
            "stitch_mae",
            "joint_crps",
            "stitch_crps",
            "joint_rmse",
            "stitch_rmse",
            "joint_w2",
            "stitch_w2",
            "delta_mae",
        ):
            vals = [float(x[metric]) for x in items if x.get(metric) is not None]
            entry[metric] = _mean_std(vals)
        # Majority winner across seeds
        winners = [x["mae_winner"] for x in items]
        entry["mae_winner_majority"] = max(set(winners), key=winners.count)
        out.append(entry)
    return out


def main() -> None:
    """CLI entrypoint."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("artifacts"))
    p.add_argument(
        "--out",
        type=Path,
        default=Path("artifacts/synthetic_temporal_fair_suite/summary.json"),
    )
    args = p.parse_args()
    rows = discover_runs(args.root)
    summary = {
        "n_runs": len(rows),
        "runs": rows,
        "by_process": aggregate(rows),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(summary, indent=2))
    md_path = args.out.with_suffix(".md")
    lines = [
        "# Fair stitch vs joint summary",
        "",
        f"Completed runs: **{len(rows)}**",
        "",
        "| process | L | H | n | joint MAE | stitch MAE | ΔMAE (s−j) | winner |",
        "|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    for g in summary["by_process"]:
        jm = g["joint_mae"]
        sm = g["stitch_mae"]
        dm = g["delta_mae"]
        lines.append(
            f"| {g['process']} | {g['past_window']} | {g['future_window']} | {jm['n']} | "
            f"{jm['mean']:.4f}±{jm['std']:.4f} | {sm['mean']:.4f}±{sm['std']:.4f} | "
            f"{dm['mean']:+.4f}±{dm['std']:.4f} | {g['mae_winner_majority']} |"
        )
    md_path.write_text("\n".join(lines) + "\n")
    print(f"wrote {args.out} and {md_path} ({len(rows)} runs)")


if __name__ == "__main__":
    main()
