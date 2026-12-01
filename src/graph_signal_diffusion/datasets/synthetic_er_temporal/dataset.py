"""Windowed conditional-forecasting dataset over fixed synthetic temporal graphs.

Each item matches the sensor / stock contract used by DDIM + U-GNN:

* ``x``: ``[N, L, F_obs]`` standardized past window (conditioning).
* ``y``: ``[N, H, 1]`` standardized future target.
* ``y_mask``: ``[N, H, 1]`` ones (fully observed synthetic series).
* ``edge_index`` / ``edge_weight``: static graph.
* ``network_id``: graph id.
* ``window_start``: index of the first past step in the trajectory.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch_geometric.data import Data


def adjacency_to_edge_index(adjacency: np.ndarray) -> torch.Tensor:
    """Convert a dense symmetric adjacency into a ``[2, E]`` edge index.

    Args:
        adjacency: ``[n, n]`` adjacency.

    Returns:
        Long tensor of shape ``[2, E]`` (both directions, no self-loops).
    """
    src, dst = np.nonzero(np.triu(adjacency, k=1) > 0)
    row = np.concatenate([src, dst])
    col = np.concatenate([dst, src])
    return torch.as_tensor(np.stack([row, col], axis=0), dtype=torch.long)


@dataclass
class TemporalGraphSeries:
    """One fixed graph with a long standardized trajectory.

    Attributes:
        graph_id: Integer graph identifier.
        adjacency: ``[N, N]`` binary adjacency.
        filter_type: Filter type used to generate the series.
        values: Standardized trajectory ``[T, N]``.
        mean: Per-node training mean ``[N]`` (physical units).
        std: Per-node training std ``[N]``.
        edge_index: PyG edge index.
        edge_weight: Edge weights (ones / gso_scale).
    """

    graph_id: int
    adjacency: np.ndarray
    filter_type: int
    values: np.ndarray
    mean: np.ndarray
    std: np.ndarray
    edge_index: torch.Tensor
    edge_weight: torch.Tensor


class SyntheticTemporalWindowDataset(torch.utils.data.Dataset):
    """Sliding windows ``(past L, future H)`` on synthetic temporal series.

    Args:
        series_list: Trajectories with shared or varying graphs.
        past_window: Conditioning length ``L``.
        future_window: Forecast horizon ``H``.
        starts: List of ``(series_index, start_time)`` window anchors.
        dataset_name: Name stored on each item.
    """

    def __init__(
        self,
        series_list: list[TemporalGraphSeries],
        past_window: int,
        future_window: int,
        starts: list[tuple[int, int]],
        dataset_name: str = "synthetic_er_temporal",
    ) -> None:
        """Store window metadata."""
        self.series_list = series_list
        self.past_window = int(past_window)
        self.future_window = int(future_window)
        self.starts = list(starts)
        self.dataset_name = dataset_name

    def __len__(self) -> int:
        """Number of windows."""
        return len(self.starts)

    def __getitem__(self, idx: int) -> Data:
        """Build the window starting at ``self.starts[idx]``.

        Args:
            idx: Window index.

        Returns:
            A PyG ``Data`` item (see module docstring).
        """
        series_idx, t0 = self.starts[idx]
        series = self.series_list[series_idx]
        l = self.past_window
        h = self.future_window
        past = series.values[t0 : t0 + l]  # [L, N]
        future = series.values[t0 + l : t0 + l + h]  # [H, N]
        # Layout: [N, T, F]
        x = torch.as_tensor(past.T[:, :, None], dtype=torch.float32)  # [N, L, 1]
        y = torch.as_tensor(future.T[:, :, None], dtype=torch.float32)  # [N, H, 1]
        y_mask = torch.ones_like(y)
        n = series.adjacency.shape[0]
        return Data(
            x=x,
            y=y,
            y_mask=y_mask,
            edge_index=series.edge_index,
            edge_weight=series.edge_weight,
            network_id=torch.tensor([series.graph_id], dtype=torch.long),
            filter_type=torch.tensor([series.filter_type], dtype=torch.long),
            window_start=torch.tensor([t0], dtype=torch.long),
            num_nodes=n,
            dataset_name=self.dataset_name,
            mean=torch.as_tensor(series.mean, dtype=torch.float32),
            std=torch.as_tensor(series.std, dtype=torch.float32),
        )
