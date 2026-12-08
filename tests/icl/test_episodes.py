"""Unit tests for graph-signal ICL episode sampling."""

from __future__ import annotations

import torch

from graph_signal_diffusion.icl.episodes import (
    MoleneWindowBank,
    SyntheticEpisodeSampler,
    windows_nonoverlapping,
)
from graph_signal_diffusion.icl.collate import collate_episodes


def test_windows_nonoverlapping() -> None:
    """Disjoint and overlapping intervals are detected."""
    assert windows_nonoverlapping([0, 24], past_window=12, future_window=12)
    assert not windows_nonoverlapping([0, 12], past_window=12, future_window=12)


def test_synthetic_episode_shapes() -> None:
    """Sampler returns consistent tensor layouts."""
    sampler = SyntheticEpisodeSampler(
        past_window=12,
        future_window=12,
        num_nodes=10,
        trajectory_length=160,
        seed=1,
    )
    ep = sampler.sample(k_support=3, n_query=2, process="heat")
    assert ep.support_past.shape == (3, 10, 12)
    assert ep.support_future.shape == (3, 10, 12)
    assert ep.query_past.shape == (2, 10, 12)
    assert ep.query_future.shape == (2, 10, 12)
    assert ep.edge_index.ndim == 2 and ep.edge_index.shape[0] == 2
    assert ep.process == "heat"


def test_collate_episodes() -> None:
    """Collate stacks fixed-shape episodes and pads edges."""
    sampler = SyntheticEpisodeSampler(num_nodes=8, trajectory_length=128, seed=2)
    eps = [sampler.sample(k_support=2, n_query=1) for _ in range(3)]
    batch = collate_episodes(eps)
    assert batch.support_past.shape[0] == 3
    assert batch.edge_index.shape[0] == 3
    assert batch.edge_counts.shape == (3,)


def test_molene_bank_episode() -> None:
    """Molène npy bank builds a train-context / test-query episode."""
    bank = MoleneWindowBank(
        data_dir="data/sensor/molene",
        past_window=12,
        future_window=12,
        train_frac=0.7,
        stride=12,
    )
    ep = bank.make_episode(k_support=4, max_queries=5, seed=0)
    assert ep.num_nodes == 32
    assert ep.support_past.shape[0] == 4
    assert ep.query_past.shape[0] == 5
    assert torch.isfinite(ep.support_past).all()
    assert torch.isfinite(ep.query_future).all()
