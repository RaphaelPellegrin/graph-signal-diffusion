"""Unit tests for graph-signal ICL episode sampling."""

from __future__ import annotations

import torch

from graph_signal_diffusion.icl.collate import collate_episodes
from graph_signal_diffusion.icl.episodes import (
    MoleneWindowBank,
    SyntheticEpisodeSampler,
    windows_nonoverlapping,
)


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


def test_molene_bank_tabicl_protocol() -> None:
    """Molène bank matches TabICL 498/51/126 windows and °C inverse."""
    bank = MoleneWindowBank(data_dir="data/sensor/molene", past_window=12, future_window=12, stride=1)
    assert (len(bank.train_starts), len(bank.val_starts), len(bank.test_starts)) == (498, 51, 126)
    ep = bank.make_episode(k_support=4, query_split="test", seed=0)
    assert ep.num_nodes == 32
    assert ep.support_past.shape[0] == 4
    assert ep.query_past.shape[0] == 126
    assert torch.isfinite(ep.support_past).all()
    full = bank.make_episode(k_support=498, query_split="val", seed=0)
    assert full.support_past.shape[0] == 498
    assert full.query_past.shape[0] == 51
    z = ep.query_future.numpy()
    c = bank.inverse_transform(z)
    assert c.shape == z.shape
    # Rough physical range for January Brittany temps.
    assert float(c.mean()) < 20.0
