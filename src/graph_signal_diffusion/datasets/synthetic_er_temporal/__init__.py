"""Time-varying synthetic ER graph signals with Molène-style forecast windows."""

from graph_signal_diffusion.datasets.synthetic_er_temporal.datamodule import (
    SyntheticERTemporalBuilder,
)
from graph_signal_diffusion.datasets.synthetic_er_temporal.dataset import (
    SyntheticTemporalWindowDataset,
)

__all__ = [
    "SyntheticERTemporalBuilder",
    "SyntheticTemporalWindowDataset",
]
