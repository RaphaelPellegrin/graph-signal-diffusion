"""Lightweight WandB helpers for non-Hydra training scripts.

Personal default project: ``raphaelpellegrin/Graph-signal-diffusion``.
Requires ``wandb login`` (or ``WANDB_API_KEY``); never hard-code API keys.
"""

from __future__ import annotations

import logging
from contextlib import AbstractContextManager, nullcontext
from typing import Any, Mapping, Optional

logger = logging.getLogger(__name__)

DEFAULT_ENTITY = "raphaelpellegrin"
DEFAULT_PROJECT = "Graph-signal-diffusion"


def init_wandb_run(
    *,
    enabled: bool,
    config: Mapping[str, Any] | None = None,
    name: str | None = None,
    group: str | None = None,
    job_type: str | None = None,
    tags: list[str] | None = None,
    notes: str | None = None,
    entity: str = DEFAULT_ENTITY,
    project: str = DEFAULT_PROJECT,
    mode: str = "online",
    dir: str | None = None,
) -> AbstractContextManager[Any]:
    """Return a ``wandb.init`` context manager, or ``nullcontext`` if disabled.

    Args:
        enabled: When False, returns ``nullcontext()`` (yields ``None``).
        config: Run config dict (hyperparameters / experiment knobs).
        name: Optional run name.
        group: Optional group (e.g. ``synthetic_temporal_lh``).
        job_type: Optional job type (e.g. ``train`` / ``eval``).
        tags: Optional tags.
        notes: Freeform notes.
        entity: WandB entity (personal user or team).
        project: WandB project name.
        mode: ``online`` | ``offline`` | ``disabled``.
        dir: Local directory for wandb files.

    Returns:
        Context manager yielding a ``wandb.Run`` or ``None``.
    """
    if not enabled or mode == "disabled":
        return nullcontext()

    try:
        import wandb
    except ImportError as exc:  # pragma: no cover
        raise ImportError(
            "wandb is required for logging; install via pyproject / `pip install wandb`."
        ) from exc

    # Non-interactive credential check (API key env or prior `wandb login`).
    try:
        ok = wandb.login(relogin=False)
    except Exception as exc:  # noqa: BLE001
        logger.warning("wandb.login failed (%s); continuing without WandB", exc)
        return nullcontext()
    if not ok:
        logger.warning("WandB credentials missing; run `wandb login` or set WANDB_API_KEY")
        return nullcontext()

    try:
        return wandb.init(
            project=project,
            entity=entity,
            name=name,
            group=group,
            job_type=job_type,
            tags=list(tags or []),
            notes=notes,
            mode=mode,
            config=dict(config or {}),
            dir=dir,
        )
    except Exception as exc:  # noqa: BLE001
        # Common when the key cannot create/access ``entity/project``.
        logger.warning(
            "wandb.init failed for %s/%s (%s); continuing without WandB. "
            "Check `wandb login` and that the project exists under your account.",
            entity,
            project,
            exc,
        )
        return nullcontext()


def log_metrics(run: Any, metrics: Mapping[str, Any], *, step: Optional[int] = None) -> None:
    """Log a flat metric dict to ``run`` if it is not ``None``.

    Args:
        run: WandB run or ``None``.
        metrics: Scalar metrics.
        step: Optional step (epoch).
    """
    if run is None:
        return
    clean = {k: v for k, v in metrics.items() if v is not None}
    if step is None:
        run.log(clean)
    else:
        run.log(clean, step=step)


def log_summary(run: Any, summary: Mapping[str, Any]) -> None:
    """Write keys into ``run.summary`` if ``run`` is not ``None``.

    Args:
        run: WandB run or ``None``.
        summary: Summary key/values (final metrics, winners, paths).
    """
    if run is None:
        return
    for key, value in summary.items():
        if value is not None:
            run.summary[key] = value
