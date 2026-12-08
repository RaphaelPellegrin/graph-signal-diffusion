"""Batching helpers for fixed-``N`` graph-signal ICL episodes."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from graph_signal_diffusion.icl.episodes import GraphSignalEpisode
from graph_signal_diffusion.icl.types import Tensor


@dataclass
class EpisodeBatch:
    """Stacked episodes that share ``N``, ``L``, ``H``, ``K``, ``Q``.

    Attributes:
        support_past: ``[B, K, N, L]``.
        support_future: ``[B, K, N, H]``.
        query_past: ``[B, Q, N, L]``.
        query_future: ``[B, Q, N, H]``.
        edge_index: ``[B, 2, E_max]`` (zero-padded).
        edge_weight: ``[B, E_max]``.
        edge_counts: ``[B]`` true edge counts before padding.
        processes: Process name per episode.
    """

    support_past: Tensor
    support_future: Tensor
    query_past: Tensor
    query_future: Tensor
    edge_index: Tensor
    edge_weight: Tensor
    edge_counts: Tensor
    processes: list[str]


def collate_episodes(episodes: list[GraphSignalEpisode]) -> EpisodeBatch:
    """Collate same-shaped episodes; pad edge lists to the batch max.

    Args:
        episodes: Non-empty list with matching ``N/L/H/K/Q``.

    Returns:
        An ``EpisodeBatch``.

    Raises:
        ValueError: If shapes disagree across episodes.
    """
    if not episodes:
        raise ValueError("collate_episodes requires at least one episode")

    k = episodes[0].support_past.shape[0]
    q = episodes[0].query_past.shape[0]
    n = episodes[0].num_nodes
    l = episodes[0].support_past.shape[-1] if k > 0 else episodes[0].query_past.shape[-1]
    h = episodes[0].query_future.shape[-1]

    for ep in episodes:
        if ep.num_nodes != n:
            raise ValueError("All episodes in a batch must share N")
        if ep.support_past.shape[0] != k or ep.query_past.shape[0] != q:
            raise ValueError("All episodes in a batch must share K and Q")
        if ep.query_past.shape[-1] != l or ep.query_future.shape[-1] != h:
            raise ValueError("All episodes in a batch must share L and H")

    e_max = max(int(ep.edge_index.shape[1]) for ep in episodes)
    b = len(episodes)
    edge_index = torch.zeros(b, 2, e_max, dtype=torch.long)
    edge_weight = torch.zeros(b, e_max, dtype=torch.float32)
    edge_counts = torch.zeros(b, dtype=torch.long)
    for i, ep in enumerate(episodes):
        e = int(ep.edge_index.shape[1])
        edge_index[i, :, :e] = ep.edge_index
        edge_weight[i, :e] = ep.edge_weight
        edge_counts[i] = e

    return EpisodeBatch(
        support_past=torch.stack([ep.support_past for ep in episodes], dim=0),
        support_future=torch.stack([ep.support_future for ep in episodes], dim=0),
        query_past=torch.stack([ep.query_past for ep in episodes], dim=0),
        query_future=torch.stack([ep.query_future for ep in episodes], dim=0),
        edge_index=edge_index,
        edge_weight=edge_weight,
        edge_counts=edge_counts,
        processes=[ep.process for ep in episodes],
    )


def move_batch(batch: EpisodeBatch, device: torch.device) -> EpisodeBatch:
    """Copy batch tensors to ``device``.

    Args:
        batch: CPU or CUDA batch.
        device: Destination device.

    Returns:
        Batch with tensors on ``device``.
    """
    return EpisodeBatch(
        support_past=batch.support_past.to(device),
        support_future=batch.support_future.to(device),
        query_past=batch.query_past.to(device),
        query_future=batch.query_future.to(device),
        edge_index=batch.edge_index.to(device),
        edge_weight=batch.edge_weight.to(device),
        edge_counts=batch.edge_counts.to(device),
        processes=list(batch.processes),
    )
