"""Episode construction for graph-signal ICL.

An episode mirrors PhysICL's context/query split, adapted to windowed
graph signals on a fixed graph ``G``:

* **Support / context**: ``K`` labeled ``(past L → future H)`` windows.
* **Query**: ``Q`` past-only windows whose futures are held out.
* Support and query windows never overlap in time (no future leakage).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
import torch

from graph_signal_diffusion.datasets.synthetic_er.generator import (
    TEMPORAL_PROCESSES,
    FilterSpec,
    sample_graph_family,
    sample_temporal_process,
)
from graph_signal_diffusion.datasets.synthetic_er_temporal.dataset import (
    adjacency_to_edge_index,
)
from graph_signal_diffusion.icl.types import Tensor


@dataclass
class GraphSignalEpisode:
    """One ICL episode on a fixed graph.

    Attributes:
        support_past: Support past windows ``[K, N, L]``.
        support_future: Support future windows ``[K, N, H]``.
        query_past: Query past windows ``[Q, N, L]``.
        query_future: Query future targets ``[Q, N, H]`` (training / eval labels).
        edge_index: Undirected edge index ``[2, E]``.
        edge_weight: Edge weights ``[E]``.
        process: Temporal process name used to generate the series.
        graph_id: Integer graph identifier.
        num_nodes: Number of nodes ``N``.
    """

    support_past: Tensor
    support_future: Tensor
    query_past: Tensor
    query_future: Tensor
    edge_index: Tensor
    edge_weight: Tensor
    process: str
    graph_id: int
    num_nodes: int


def windows_nonoverlapping(
    starts: Sequence[int],
    past_window: int,
    future_window: int,
) -> bool:
    """Return whether window intervals ``[t0, t0+L+H)`` are pairwise disjoint.

    Args:
        starts: Window start indices.
        past_window: Past length ``L``.
        future_window: Future length ``H``.

    Returns:
        ``True`` if no two windows share any time index.
    """
    span = int(past_window) + int(future_window)
    intervals = sorted((int(s), int(s) + span) for s in starts)
    for i in range(1, len(intervals)):
        if intervals[i][0] < intervals[i - 1][1]:
            return False
    return True


def _standardize_trajectory(values: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Z-score a ``[T, N]`` trajectory with per-node train stats.

    Args:
        values: Raw trajectory.

    Returns:
        Standardized values, per-node mean, per-node std.
    """
    mean = values.mean(axis=0)
    std = values.std(axis=0)
    std = np.where(std < 1e-6, 1.0, std)
    out = ((values - mean) / std).astype(np.float32)
    return out, mean.astype(np.float32), std.astype(np.float32)


def _slice_window(
    values: np.ndarray,
    t0: int,
    past_window: int,
    future_window: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Extract one ``(past, future)`` window as ``[N, L]`` / ``[N, H]``.

    Args:
        values: Standardized trajectory ``[T, N]``.
        t0: Start of the past window.
        past_window: ``L``.
        future_window: ``H``.

    Returns:
        Past and future arrays with node-first layout.
    """
    past = values[t0 : t0 + past_window].T  # [N, L]
    future = values[t0 + past_window : t0 + past_window + future_window].T  # [N, H]
    return past.astype(np.float32), future.astype(np.float32)


class SyntheticEpisodeSampler:
    """Sample ICL episodes from synthetic ER temporal processes.

    Each call draws a fresh graph and process (or a fixed process), generates a
    long trajectory, then samples non-overlapping support/query windows.

    Args:
        past_window: Conditioning length ``L``.
        future_window: Forecast horizon ``H``.
        num_nodes: Node count for sampled graphs.
        mean_degree: Target ER mean degree.
        trajectory_length: Length of the generated series (after burn-in).
        burn_in: Discarded warm-up steps.
        processes: Process names to sample from (default: all temporal laws).
        seed: RNG seed.
    """

    def __init__(
        self,
        past_window: int = 12,
        future_window: int = 12,
        num_nodes: int = 16,
        mean_degree: float = 4.0,
        trajectory_length: int = 256,
        burn_in: int = 40,
        processes: Sequence[str] | None = None,
        seed: int = 0,
    ) -> None:
        """Store sampler hyperparameters."""
        self.past_window = int(past_window)
        self.future_window = int(future_window)
        self.num_nodes = int(num_nodes)
        self.mean_degree = float(mean_degree)
        self.trajectory_length = int(trajectory_length)
        self.burn_in = int(burn_in)
        procs = list(processes) if processes is not None else list(TEMPORAL_PROCESSES)
        unknown = [p for p in procs if p not in TEMPORAL_PROCESSES]
        if unknown:
            raise ValueError(f"Unknown processes {unknown}; expected subset of {TEMPORAL_PROCESSES}.")
        self.processes = procs
        self._rng = np.random.default_rng(int(seed))
        self._next_graph_id = 0
        self._spec = FilterSpec(order=2, sum_scale=8.0, family="poly", noise="gaussian")

    def sample(
        self,
        k_support: int,
        n_query: int = 1,
        process: str | None = None,
    ) -> GraphSignalEpisode:
        """Draw one episode with ``k_support`` labeled windows and ``n_query`` queries.

        Args:
            k_support: Number of context / support windows ``K``.
            n_query: Number of query windows ``Q``.
            process: Optional fixed process name; otherwise sampled uniformly.

        Returns:
            A ``GraphSignalEpisode`` on CPU tensors.
        """
        k = int(k_support)
        q = int(n_query)
        if k < 0 or q < 1:
            raise ValueError(f"Need k_support >= 0 and n_query >= 1, got k={k}, q={q}")

        process_name = process if process is not None else str(self._rng.choice(self.processes))
        records = sample_graph_family(
            num_graphs=1,
            num_nodes_choices=[self.num_nodes],
            mean_degree_range=(self.mean_degree, self.mean_degree),
            filter_types=[0],
            rng=self._rng,
            first_graph_id=self._next_graph_id,
            graph_model="er",
        )
        record = records[0]
        self._next_graph_id += 1

        raw = sample_temporal_process(
            adjacency=record.adjacency,
            filter_type=record.filter_type,
            spec=self._spec,
            num_steps=self.trajectory_length,
            rng=self._rng,
            process=process_name,
            alpha=0.3,
            burn_in=self.burn_in,
        )
        values, _, _ = _standardize_trajectory(raw)

        need = self.past_window + self.future_window
        max_start = values.shape[0] - need
        if max_start < 0:
            raise RuntimeError("trajectory_length too short for L+H windows")

        total = k + q
        # Greedy non-overlapping sampling with retries.
        starts: list[int] = []
        for _ in range(200):
            candidates = self._rng.choice(max_start + 1, size=min(total * 4, max_start + 1), replace=False)
            starts = []
            for t0 in sorted(int(x) for x in candidates):
                trial = starts + [t0]
                if windows_nonoverlapping(trial, self.past_window, self.future_window):
                    starts.append(t0)
                if len(starts) == total:
                    break
            if len(starts) == total:
                break
        if len(starts) < total:
            # Fallback: stride-separated windows (may truncate total).
            stride = need
            starts = list(range(0, max_start + 1, stride))[:total]
        if len(starts) < total:
            raise RuntimeError(
                f"Could not place {total} non-overlapping windows "
                f"(traj={values.shape[0]}, L+H={need})."
            )

        self._rng.shuffle(starts)
        support_starts = sorted(starts[:k])
        query_starts = sorted(starts[k : k + q])

        support_past: list[np.ndarray] = []
        support_future: list[np.ndarray] = []
        for t0 in support_starts:
            past, future = _slice_window(values, t0, self.past_window, self.future_window)
            support_past.append(past)
            support_future.append(future)

        query_past: list[np.ndarray] = []
        query_future: list[np.ndarray] = []
        for t0 in query_starts:
            past, future = _slice_window(values, t0, self.past_window, self.future_window)
            query_past.append(past)
            query_future.append(future)

        # Zero-shot: empty support tensors with K=0.
        if k == 0:
            sp = torch.zeros(0, self.num_nodes, self.past_window, dtype=torch.float32)
            sf = torch.zeros(0, self.num_nodes, self.future_window, dtype=torch.float32)
        else:
            sp = torch.as_tensor(np.stack(support_past, axis=0), dtype=torch.float32)
            sf = torch.as_tensor(np.stack(support_future, axis=0), dtype=torch.float32)

        qp = torch.as_tensor(np.stack(query_past, axis=0), dtype=torch.float32)
        qf = torch.as_tensor(np.stack(query_future, axis=0), dtype=torch.float32)
        edge_index = adjacency_to_edge_index(record.adjacency)
        edge_weight = torch.ones(edge_index.shape[1], dtype=torch.float32)

        return GraphSignalEpisode(
            support_past=sp,
            support_future=sf,
            query_past=qp,
            query_future=qf,
            edge_index=edge_index,
            edge_weight=edge_weight,
            process=process_name,
            graph_id=int(record.graph_id),
            num_nodes=self.num_nodes,
        )


class MoleneWindowBank:
    """Build Molène train-context / test-query ICL episodes from on-disk npy files.

    Protocol (temporal transfer, no finetune):
    train windows supply labeled context; test pasts are queries.

    Args:
        data_dir: Directory with ``values.npy``, ``adj.npy``, optional ``mask.npy``.
        past_window: ``L`` (default 12).
        future_window: ``H`` (default 12).
        train_frac: Fraction of time used for train / context windows.
        stride: Sliding-window stride.
    """

    def __init__(
        self,
        data_dir: str | Path,
        past_window: int = 12,
        future_window: int = 12,
        train_frac: float = 0.7,
        stride: int = 12,
    ) -> None:
        """Load Molène arrays and precompute window banks."""
        root = Path(data_dir)
        values = np.load(root / "values.npy")  # [T, N, F]
        if values.ndim == 3:
            values = values[..., 0]
        adj = np.load(root / "adj.npy")
        mask_path = root / "mask.npy"
        if mask_path.exists():
            obs = np.load(mask_path).astype(bool)
            # Fill missing with node-wise train means later; mark NaN for now.
            values = values.astype(np.float32).copy()
            values[~obs] = np.nan
        else:
            values = values.astype(np.float32)

        self.past_window = int(past_window)
        self.future_window = int(future_window)
        self.stride = int(stride)
        self.num_nodes = int(values.shape[1])
        t_len = int(values.shape[0])
        split = int(t_len * float(train_frac))

        # Impute NaNs with train-period node means, then standardize on train.
        train_slice = values[:split]
        node_mean = np.nanmean(train_slice, axis=0)
        node_mean = np.where(np.isfinite(node_mean), node_mean, 0.0)
        filled = values.copy()
        nan_idx = ~np.isfinite(filled)
        filled[nan_idx] = np.take(node_mean, np.where(nan_idx)[1])
        std = np.nanstd(filled[:split], axis=0)
        std = np.where(std < 1e-6, 1.0, std)
        self.values = ((filled - node_mean) / std).astype(np.float32)

        edge_index = adjacency_to_edge_index((adj > 0).astype(np.float32))
        self.edge_index = edge_index
        self.edge_weight = torch.ones(edge_index.shape[1], dtype=torch.float32)

        need = self.past_window + self.future_window
        self.train_starts = list(range(0, max(split - need + 1, 0), self.stride))
        self.test_starts = list(range(split, max(t_len - need + 1, 0), self.stride))
        if not self.train_starts:
            raise RuntimeError("No Molène train windows; check L/H/train_frac.")
        if not self.test_starts:
            raise RuntimeError("No Molène test windows; check L/H/train_frac.")

    def make_episode(
        self,
        k_support: int,
        query_indices: Sequence[int] | None = None,
        max_queries: int | None = None,
        seed: int = 0,
    ) -> GraphSignalEpisode:
        """Build one Molène episode: train windows as context, test pasts as queries.

        Args:
            k_support: Number of labeled train windows in the context.
            query_indices: Optional indices into ``test_starts``; default = all (or capped).
            max_queries: Optional cap on the number of query windows.
            seed: RNG seed for support subsampling.

        Returns:
            Episode with frozen-weight transfer labels on query futures.
        """
        rng = np.random.default_rng(int(seed))
        k = min(int(k_support), len(self.train_starts))
        if k < 1:
            raise ValueError("Molène transfer episodes need k_support >= 1")
        support_starts = sorted(rng.choice(self.train_starts, size=k, replace=False).tolist())

        if query_indices is None:
            q_starts = list(self.test_starts)
        else:
            q_starts = [self.test_starts[i] for i in query_indices]
        if max_queries is not None and len(q_starts) > int(max_queries):
            q_starts = q_starts[: int(max_queries)]

        support_past: list[np.ndarray] = []
        support_future: list[np.ndarray] = []
        for t0 in support_starts:
            past, future = _slice_window(self.values, t0, self.past_window, self.future_window)
            support_past.append(past)
            support_future.append(future)

        query_past: list[np.ndarray] = []
        query_future: list[np.ndarray] = []
        for t0 in q_starts:
            past, future = _slice_window(self.values, t0, self.past_window, self.future_window)
            query_past.append(past)
            query_future.append(future)

        return GraphSignalEpisode(
            support_past=torch.as_tensor(np.stack(support_past, axis=0), dtype=torch.float32),
            support_future=torch.as_tensor(np.stack(support_future, axis=0), dtype=torch.float32),
            query_past=torch.as_tensor(np.stack(query_past, axis=0), dtype=torch.float32),
            query_future=torch.as_tensor(np.stack(query_future, axis=0), dtype=torch.float32),
            edge_index=self.edge_index.clone(),
            edge_weight=self.edge_weight.clone(),
            process="molene",
            graph_id=0,
            num_nodes=self.num_nodes,
        )
