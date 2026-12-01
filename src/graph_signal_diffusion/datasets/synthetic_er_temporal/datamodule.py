"""Dataset builder for time-varying synthetic ER graph signals.

Registered under ``synthetic_er_temporal``. Generates in-memory AR trajectories
on fixed random graphs and exposes Molène-style ``(past L, future H)`` windows.
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
import torch
from omegaconf import DictConfig, OmegaConf
from torch_geometric.loader import DataLoader

from graph_signal_diffusion.datasets.synthetic_er.generator import (
    FilterSpec,
    GraphRecord,
    sample_graph_family,
    sample_temporal_process,
)
from graph_signal_diffusion.datasets.synthetic_er_temporal.dataset import (
    SyntheticTemporalWindowDataset,
    TemporalGraphSeries,
    adjacency_to_edge_index,
)

logger = logging.getLogger(__name__)


def _cfg_get(cfg: DictConfig | dict[str, Any], key: str, default: Any) -> Any:
    """Read ``key`` from an OmegaConf or plain-dict config with a default."""
    if isinstance(cfg, dict):
        return cfg.get(key, default)
    return OmegaConf.select(cfg, key, default=default)


def spec_from_cfg(cfg: DictConfig | dict[str, Any]) -> FilterSpec:
    """Build filter-law parameters from a dataset config.

    Args:
        cfg: Mapping with optional ``filter_order``, ``sum_scale``, ``filter_family``,
            ``heat_time``, ``noise`` and ``source_prob``.

    Returns:
        ``FilterSpec``.
    """
    return FilterSpec(
        order=int(_cfg_get(cfg, "filter_order", 2)),
        sum_scale=float(_cfg_get(cfg, "sum_scale", 8.0)),
        family=str(_cfg_get(cfg, "filter_family", "poly")),
        heat_time=float(_cfg_get(cfg, "heat_time", 1.0)),
        noise=str(_cfg_get(cfg, "noise", "gaussian")),
        source_prob=float(_cfg_get(cfg, "source_prob", 0.1)),
    )


class SyntheticERTemporalBuilder:
    """Build train/val/test windows for AR graph-filtered temporal signals."""

    def __init__(self) -> None:
        """Initialize empty builder state."""
        self._info: dict[str, Any] = {}
        self._series: dict[str, list[TemporalGraphSeries]] = {}

    def build_records(self, cfg: DictConfig | dict[str, Any]) -> dict[str, list[GraphRecord]]:
        """Sample disjoint graph families for all splits.

        Args:
            cfg: Dataset config.

        Returns:
            Mapping split -> list of graphs.
        """
        rng = np.random.default_rng(int(_cfg_get(cfg, "graph_seed", 0)))
        num_nodes = list(_cfg_get(cfg, "num_nodes", [20]))
        mean_degree_range = tuple(_cfg_get(cfg, "mean_degree_range", [3.0, 6.0]))
        filter_types = list(_cfg_get(cfg, "filter_types", [0]))
        graph_model = str(_cfg_get(cfg, "graph_model", "er"))
        counts = {
            "train": int(_cfg_get(cfg, "num_train_graphs", 4)),
            "val": int(_cfg_get(cfg, "num_val_graphs", 2)),
            "test": int(_cfg_get(cfg, "num_test_graphs", 2)),
            "train-val": int(_cfg_get(cfg, "num_train_val_graphs", 1)),
        }
        records: dict[str, list[GraphRecord]] = {}
        next_id = 0
        for split, n_graphs in counts.items():
            records[split] = sample_graph_family(
                num_graphs=n_graphs,
                num_nodes_choices=num_nodes,
                mean_degree_range=(float(mean_degree_range[0]), float(mean_degree_range[1])),
                filter_types=filter_types,
                rng=rng,
                first_graph_id=next_id,
                graph_model=graph_model,
            )
            next_id += n_graphs
        return records

    def _make_series(
        self,
        records: list[GraphRecord],
        cfg: DictConfig | dict[str, Any],
        signal_seed: int,
        train_means: dict[int, np.ndarray] | None = None,
        train_stds: dict[int, np.ndarray] | None = None,
    ) -> list[TemporalGraphSeries]:
        """Generate and optionally standardize trajectories for ``records``."""
        spec = spec_from_cfg(cfg)
        alpha = float(_cfg_get(cfg, "alpha", 0.3))
        process = str(_cfg_get(cfg, "process", "ar1_filter"))
        traj_len = int(_cfg_get(cfg, "trajectory_length", 256))
        burn_in = int(_cfg_get(cfg, "burn_in", 50))
        gso_scale = float(_cfg_get(cfg, "gso_scale", 1.0) or 1.0)
        trajs_per_graph = int(_cfg_get(cfg, "trajectories_per_graph", 1))
        rng = np.random.default_rng(signal_seed)
        out: list[TemporalGraphSeries] = []
        for record in records:
            edge_index = adjacency_to_edge_index(record.adjacency)
            edge_weight = torch.ones(edge_index.shape[1], dtype=torch.float32) / gso_scale
            for _ in range(trajs_per_graph):
                raw = sample_temporal_process(
                    adjacency=record.adjacency,
                    filter_type=record.filter_type,
                    spec=spec,
                    num_steps=traj_len,
                    rng=rng,
                    process=process,
                    alpha=alpha,
                    burn_in=burn_in,
                    gvar_coef_lag1=float(_cfg_get(cfg, "gvar_coef_lag1", 0.55)),
                    gvar_coef_lag2=float(_cfg_get(cfg, "gvar_coef_lag2", 0.20)),
                    heat_gamma=float(_cfg_get(cfg, "heat_gamma", 0.25)),
                    wave_speed=float(_cfg_get(cfg, "wave_speed", 0.35)),
                    noise_scale=float(_cfg_get(cfg, "noise_scale", 0.35)),
                )
                if train_means is None or train_stds is None:
                    mean = raw.mean(axis=0)
                    std = raw.std(axis=0)
                    std = np.where(std < 1e-6, 1.0, std)
                else:
                    mean = train_means[record.graph_id]
                    std = train_stds[record.graph_id]
                values = ((raw - mean) / std).astype(np.float32)
                out.append(
                    TemporalGraphSeries(
                        graph_id=record.graph_id,
                        adjacency=record.adjacency,
                        filter_type=record.filter_type,
                        values=values,
                        mean=mean.astype(np.float32),
                        std=std.astype(np.float32),
                        edge_index=edge_index,
                        edge_weight=edge_weight,
                    )
                )
        return out

    def _window_starts(
        self,
        series_list: list[TemporalGraphSeries],
        past_window: int,
        future_window: int,
        stride: int,
        max_windows: int | None,
    ) -> list[tuple[int, int]]:
        """Enumerate valid ``(series_index, t0)`` anchors."""
        starts: list[tuple[int, int]] = []
        need = past_window + future_window
        for s_idx, series in enumerate(series_list):
            t_max = series.values.shape[0] - need + 1
            for t0 in range(0, max(t_max, 0), stride):
                starts.append((s_idx, t0))
        if max_windows is not None and max_windows > 0 and len(starts) > max_windows:
            starts = starts[: int(max_windows)]
        return starts

    def build_datasets(self, cfg: DictConfig) -> dict[str, SyntheticTemporalWindowDataset]:
        """Generate trajectories and create windowed splits.

        Args:
            cfg: Dataset config (see ``conf/dataset/synthetic_er_temporal.yaml``).

        Returns:
            Mapping with ``train``, ``val``, ``test`` and ``train-val`` datasets.
        """
        records = self.build_records(cfg)
        past_window = int(_cfg_get(cfg, "past_window", 12))
        future_window = int(_cfg_get(cfg, "future_window", 12))
        train_stride = int(_cfg_get(cfg, "train_stride", 1))
        eval_stride = int(_cfg_get(cfg, "eval_stride", future_window))

        train_series = self._make_series(
            records["train"], cfg, signal_seed=int(_cfg_get(cfg, "signal_seed", 1))
        )
        train_means = {s.graph_id: s.mean for s in train_series}
        train_stds = {s.graph_id: s.std for s in train_series}
        # Eval graphs get their own trajectories; standardize with per-series stats
        # when the graph was not seen in train (disjoint graphs).
        series_by_split: dict[str, list[TemporalGraphSeries]] = {"train": train_series}
        seed0 = int(_cfg_get(cfg, "signal_seed", 1))
        for split, offset in [("val", 10_000), ("test", 20_000), ("train-val", 30_000)]:
            series_by_split[split] = self._make_series(
                records[split],
                cfg,
                signal_seed=seed0 + offset,
                train_means=None,
                train_stds=None,
            )

        datasets: dict[str, SyntheticTemporalWindowDataset] = {}
        for split, series_list in series_by_split.items():
            stride = train_stride if split == "train" else eval_stride
            max_key = {
                "train": "max_train_windows",
                "val": "max_val_windows",
                "test": "max_test_windows",
                "train-val": "max_train_val_windows",
            }[split]
            max_windows = _cfg_get(cfg, max_key, None)
            max_windows_i = int(max_windows) if max_windows is not None else None
            starts = self._window_starts(
                series_list, past_window, future_window, stride, max_windows_i
            )
            datasets[split] = SyntheticTemporalWindowDataset(
                series_list=series_list,
                past_window=past_window,
                future_window=future_window,
                starts=starts,
                dataset_name=str(_cfg_get(cfg, "name", "synthetic_er_temporal")),
            )
            logger.info(
                "synthetic_er_temporal %s: %d windows (series=%d, L=%d, H=%d)",
                split,
                len(starts),
                len(series_list),
                past_window,
                future_window,
            )

        self._series = series_by_split
        self._info = {
            "process": str(_cfg_get(cfg, "process", "ar1_filter")),
            "filter_order": int(_cfg_get(cfg, "filter_order", 2)),
            "sum_scale": float(_cfg_get(cfg, "sum_scale", 8.0)),
            "filter_family": str(_cfg_get(cfg, "filter_family", "poly")),
            "heat_time": float(_cfg_get(cfg, "heat_time", 1.0)),
            "noise": str(_cfg_get(cfg, "noise", "gaussian")),
            "source_prob": float(_cfg_get(cfg, "source_prob", 0.1)),
            "alpha": float(_cfg_get(cfg, "alpha", 0.3)),
            "gvar_coef_lag1": float(_cfg_get(cfg, "gvar_coef_lag1", 0.55)),
            "gvar_coef_lag2": float(_cfg_get(cfg, "gvar_coef_lag2", 0.20)),
            "heat_gamma": float(_cfg_get(cfg, "heat_gamma", 0.25)),
            "wave_speed": float(_cfg_get(cfg, "wave_speed", 0.35)),
            "noise_scale": float(_cfg_get(cfg, "noise_scale", 0.35)),
            "past_window": past_window,
            "future_window": future_window,
            "model_in_timesteps": future_window,
            "model_obs_timesteps": past_window,
            "model_out_timesteps": future_window,
            "model_cond_channels": 1,
        }
        return datasets

    def build_loaders(
        self, cfg: DictConfig, datasets: dict[str, SyntheticTemporalWindowDataset]
    ) -> dict[str, DataLoader]:
        """Create PyG loaders for each split.

        Args:
            cfg: Dataset config.
            datasets: Output of ``build_datasets``.

        Returns:
            Mapping of loaders.
        """
        batch_size = int(_cfg_get(cfg, "batch_size", 16))
        batch_size_val = int(_cfg_get(cfg, "batch_size_val", 8))
        num_workers = int(_cfg_get(cfg, "num_workers", 0))
        loaders: dict[str, DataLoader] = {}
        for split, ds in datasets.items():
            bs = batch_size if split == "train" else batch_size_val
            loaders[split] = DataLoader(
                ds,
                batch_size=bs,
                shuffle=(split == "train"),
                num_workers=num_workers,
                drop_last=(split == "train" and bool(_cfg_get(cfg, "drop_last", True))),
            )
        return loaders

    def get_dataset_info(self) -> dict[str, Any]:
        """Return generator / window metadata for the task.

        Returns:
            Dict with filter law, ``alpha``, and model timestep fields.
        """
        if not self._info:
            raise RuntimeError("build_datasets must be called before get_dataset_info.")
        return dict(self._info)
