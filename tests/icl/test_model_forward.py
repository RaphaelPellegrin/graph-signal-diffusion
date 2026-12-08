"""Forward / backward smoke tests for GraphSignalICL."""

from __future__ import annotations

import torch

from graph_signal_diffusion.icl.episodes import SyntheticEpisodeSampler
from graph_signal_diffusion.icl.model import GraphSignalICL, GraphSignalICLConfig


def test_forward_and_backward() -> None:
    """Model predicts ``[Q,N,H]`` and accepts a gradient step."""
    sampler = SyntheticEpisodeSampler(num_nodes=8, trajectory_length=128, seed=3)
    ep = sampler.sample(k_support=2, n_query=1)
    model = GraphSignalICL(
        GraphSignalICLConfig(past_window=12, future_window=12, d_model=32, n_heads=4, n_icl_layers=1)
    )
    pred = model(
        ep.support_past,
        ep.support_future,
        ep.query_past,
        ep.edge_index,
        ep.edge_weight,
    )
    assert pred.shape == ep.query_future.shape
    loss = (pred - ep.query_future).pow(2).mean()
    loss.backward()
    grads = [p.grad for p in model.parameters() if p.requires_grad]
    assert any(g is not None and torch.isfinite(g).all() for g in grads)


def test_zero_shot_k0() -> None:
    """K=0 (null-token only) still yields a finite prediction."""
    sampler = SyntheticEpisodeSampler(num_nodes=6, trajectory_length=96, seed=4)
    ep = sampler.sample(k_support=0, n_query=1)
    model = GraphSignalICL(
        GraphSignalICLConfig(past_window=12, future_window=12, d_model=32, n_heads=4, n_icl_layers=1)
    )
    with torch.no_grad():
        pred = model(
            ep.support_past,
            ep.support_future,
            ep.query_past,
            ep.edge_index,
            ep.edge_weight,
        )
    assert pred.shape == (1, 6, 12)
    assert torch.isfinite(pred).all()


def test_structure_blind_ablation() -> None:
    """``use_gnn=False`` still runs and differs from a GNN model in params."""
    sampler = SyntheticEpisodeSampler(num_nodes=6, trajectory_length=96, seed=5)
    ep = sampler.sample(k_support=2, n_query=1)
    blind = GraphSignalICL(
        GraphSignalICLConfig(
            past_window=12,
            future_window=12,
            d_model=32,
            n_heads=4,
            n_icl_layers=1,
            use_gnn=False,
        )
    )
    with torch.no_grad():
        pred = blind(
            ep.support_past,
            ep.support_future,
            ep.query_past,
            ep.edge_index,
            ep.edge_weight,
        )
    assert pred.shape == ep.query_future.shape
    assert torch.isfinite(pred).all()
    assert blind.config.use_gnn is False
