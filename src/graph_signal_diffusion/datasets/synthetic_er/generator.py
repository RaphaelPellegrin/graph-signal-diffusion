"""Random graphs and graph-filtered signals with an exactly known law.

A signal on graph ``G`` with filter type ``tau`` is ``x = H_tau(G) w`` where ``w``
has i.i.d. zero-mean, unit-variance entries. Hence ``Sigma = H H^T`` is known
exactly, and so are the per-node moments used to detect non-Gaussian structure.

Filter families (``FilterSpec.family``); both types mirror the GCN-vs-GIN routing
tasks of SiGMA (GNNPlus):

* ``poly`` (order ``K``, local: reaches ``K`` hops)

  - ``tau = 0`` (normalized): ``H = ((I + A_hat) / 2)^K`` with
    ``A_hat = D~^{-1/2} (A + I) D~^{-1/2}``. Node variance roughly independent of degree.
  - ``tau = 1`` (sum): ``H = (I + A / c)^K``. Variance and correlation grow with degree.

* ``heat`` (heat kernel with diffusion time ``s``; effective range grows with ``s``)

  - ``tau = 0``: ``H = exp(-s (I - A_hat))`` (normalized Laplacian with self-loops).
  - ``tau = 1``: ``H = exp(-s (D - A) / c)`` (combinatorial Laplacian).

Source noise (``FilterSpec.noise``), all with unit variance:

* ``gaussian``: ``w ~ N(0, I)`` (``x`` is Gaussian);
* ``laplace``: Laplace entries (excess kurtosis 3);
* ``bernoulli_gaussian``: sparse sources ``w_i = b_i g_i / sqrt(p)`` with
  ``b_i ~ Bernoulli(p)`` and ``g_i ~ N(0, 1)`` (excess kurtosis ``3 / p - 3``).

Graph models (``sample_graph_family``): Erdos-Renyi ``er`` (small diameter,
``~ log n``) and random geometric ``rgg`` (unit square, diameter ``~ sqrt(n)``),
the latter for long-range filters.

Temporal processes on a fixed graph ``G`` (see ``TEMPORAL_PROCESSES``):

* ``ar1_filter`` (chapter 1): ``x_t = (1-α) x_{t-1} + H_τ(G) w_t``
* ``gvar`` (chapter 2): graph-polynomial VAR
  ``x_t = H_1(S) x_{t-1} + H_2(S) x_{t-2} + σ w_t`` (white innovations)
* ``heat`` (chapter 2): noisy graph heat / diffusion
  ``x_t = (I - γ L) x_{t-1} + σ w_t``
* ``wave`` (chapter 2): discrete wave on the graph
  ``x_t = (2I - c² L) x_{t-1} - x_{t-2} + σ w_t``

Static sampling is the special case ``T=1`` (no AR term).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

FILTER_NAMES: dict[int, str] = {0: "normalized", 1: "sum"}
FILTER_FAMILIES: tuple[str, ...] = ("poly", "heat")
NOISE_TYPES: tuple[str, ...] = ("gaussian", "laplace", "bernoulli_gaussian")
GRAPH_MODELS: tuple[str, ...] = ("er", "rgg")
TEMPORAL_PROCESSES: tuple[str, ...] = ("ar1_filter", "gvar", "heat", "wave")


@dataclass
class FilterSpec:
    """Parameters of the signal law shared by the generator and the evaluator.

    Attributes:
        order: Polynomial order ``K`` of the ``poly`` filters.
        sum_scale: Constant ``c`` of the sum filter / combinatorial Laplacian.
        family: ``poly`` or ``heat``.
        heat_time: Diffusion time ``s`` of the ``heat`` filters.
        noise: Source noise type (see module docstring).
        source_prob: Activation probability ``p`` of ``bernoulli_gaussian`` sources.
    """

    order: int = 2
    sum_scale: float = 8.0
    family: str = "poly"
    heat_time: float = 1.0
    noise: str = "gaussian"
    source_prob: float = 0.1

    def __post_init__(self) -> None:
        """Validate the categorical fields."""
        if self.family not in FILTER_FAMILIES:
            raise ValueError(
                f"Unknown filter family {self.family}; expected one of {FILTER_FAMILIES}."
            )
        if self.noise not in NOISE_TYPES:
            raise ValueError(f"Unknown noise {self.noise}; expected one of {NOISE_TYPES}.")
        if not (0.0 < self.source_prob <= 1.0):
            raise ValueError(f"source_prob must be in (0, 1], got {self.source_prob}")


@dataclass
class GraphRecord:
    """One random graph of the family.

    Attributes:
        graph_id: Unique id across all splits (seeds oracle sampling).
        adjacency: Symmetric binary ``[n, n]`` adjacency without self-loops.
        filter_type: ``0`` (normalized) or ``1`` (sum).
        edge_prob: Graph parameter: ER edge probability, or RGG connection radius.
        positions: ``[n, 2]`` node coordinates for ``rgg`` graphs, else ``None``.
    """

    graph_id: int
    adjacency: np.ndarray
    filter_type: int
    edge_prob: float
    positions: np.ndarray | None = None

    @property
    def num_nodes(self) -> int:
        """Number of nodes ``n``."""
        return int(self.adjacency.shape[0])

    @property
    def mean_degree(self) -> float:
        """Average node degree."""
        return float(self.adjacency.sum() / max(self.num_nodes, 1))


def sample_er_adjacency(
    num_nodes: int, edge_prob: float, rng: np.random.Generator
) -> np.ndarray:
    """Draw a symmetric binary adjacency from ``G(n, p)`` without self-loops.

    Args:
        num_nodes: Number of nodes ``n``.
        edge_prob: Independent edge probability ``p``.
        rng: Numpy random generator.

    Returns:
        ``[n, n]`` float64 adjacency matrix.
    """
    upper = np.triu(rng.random((num_nodes, num_nodes)) < edge_prob, 1)
    adjacency = (upper | upper.T).astype(np.float64)
    return adjacency


def is_connected(adjacency: np.ndarray) -> bool:
    """Whether an undirected graph is connected (breadth-first search from node 0).

    Args:
        adjacency: Symmetric ``[n, n]`` adjacency.

    Returns:
        ``True`` if every node is reachable from node 0.
    """
    num_nodes = adjacency.shape[0]
    seen = np.zeros(num_nodes, dtype=bool)
    frontier = np.array([0], dtype=int)
    seen[0] = True
    while frontier.size > 0:
        reached = adjacency[frontier].any(axis=0)
        new = np.flatnonzero(reached & ~seen)
        seen[new] = True
        frontier = new
    return bool(seen.all())


def sample_rgg_adjacency(
    num_nodes: int,
    radius: float,
    rng: np.random.Generator,
    max_tries: int = 200,
) -> tuple[np.ndarray, np.ndarray]:
    """Draw a connected random geometric graph on the unit square.

    Positions are redrawn until the graph is connected: isolated nodes keep unit
    variance under heat filters while connected nodes shrink, which would let a
    few nodes dominate every trace-normalized metric.

    Args:
        num_nodes: Number of nodes ``n``.
        radius: Nodes closer than ``radius`` are connected.
        rng: Numpy random generator.
        max_tries: Maximum number of redraws before giving up.

    Returns:
        ``([n, n] adjacency, [n, 2] positions)``.

    Raises:
        RuntimeError: If no connected graph is found (radius too small).
    """
    for _ in range(max_tries):
        positions = rng.random((num_nodes, 2))
        dist = np.linalg.norm(positions[:, None, :] - positions[None, :, :], axis=-1)
        adjacency = (dist < radius).astype(np.float64)
        np.fill_diagonal(adjacency, 0.0)
        if is_connected(adjacency):
            return adjacency, positions
    raise RuntimeError(
        f"No connected RGG with n={num_nodes}, r={radius:.3f} in {max_tries} tries."
    )


def _normalized_adjacency(adjacency: np.ndarray) -> np.ndarray:
    """``D~^{-1/2} (A + I) D~^{-1/2}`` (self-loops keep isolated nodes well defined)."""
    a_tilde = adjacency + np.eye(adjacency.shape[0])
    inv_sqrt_deg = 1.0 / np.sqrt(a_tilde.sum(axis=1))
    return inv_sqrt_deg[:, None] * a_tilde * inv_sqrt_deg[None, :]


def normalized_laplacian(adjacency: np.ndarray) -> np.ndarray:
    """Normalized Laplacian ``L = I - A_hat`` with self-looped ``A_hat``.

    Args:
        adjacency: Symmetric ``[n, n]`` adjacency.

    Returns:
        ``[n, n]`` SPD Laplacian used by heat / wave processes.
    """
    a_hat = _normalized_adjacency(adjacency)
    return np.eye(adjacency.shape[0], dtype=np.float64) - a_hat


def _sym_expm(matrix: np.ndarray) -> np.ndarray:
    """Matrix exponential of a symmetric matrix via its eigendecomposition."""
    vals, vecs = np.linalg.eigh(0.5 * (matrix + matrix.T))
    return vecs * np.exp(vals) @ vecs.T


def graph_filter(adjacency: np.ndarray, filter_type: int, spec: FilterSpec) -> np.ndarray:
    """Return the dense filter matrix ``H_tau(A)``.

    Args:
        adjacency: Symmetric ``[n, n]`` adjacency.
        filter_type: ``0`` (normalized) or ``1`` (sum).
        spec: Filter family and parameters.

    Returns:
        Symmetric ``[n, n]`` filter matrix.
    """
    if filter_type not in FILTER_NAMES:
        raise ValueError(f"Unknown filter_type {filter_type}; expected 0 or 1.")
    eye = np.eye(adjacency.shape[0])
    if spec.family == "heat":
        if filter_type == 0:
            laplacian = eye - _normalized_adjacency(adjacency)
        else:
            laplacian = (np.diag(adjacency.sum(axis=1)) - adjacency) / spec.sum_scale
        return _sym_expm(-spec.heat_time * laplacian)
    if filter_type == 0:
        base = 0.5 * (eye + _normalized_adjacency(adjacency))
    else:
        base = eye + adjacency / spec.sum_scale
    return np.linalg.matrix_power(base, spec.order)


def signal_covariance(
    adjacency: np.ndarray, filter_type: int, spec: FilterSpec
) -> np.ndarray:
    """Exact covariance ``Sigma = H H^T`` of ``x = H w`` (unit-variance sources).

    Args:
        adjacency: Symmetric ``[n, n]`` adjacency.
        filter_type: ``0`` (normalized) or ``1`` (sum).
        spec: Filter parameters.

    Returns:
        ``[n, n]`` covariance matrix.
    """
    h = graph_filter(adjacency, filter_type, spec)
    return h @ h.T


def noise_excess_kurtosis(spec: FilterSpec) -> float:
    """Excess kurtosis of one source entry ``w_i``.

    Args:
        spec: Signal law parameters.

    Returns:
        ``E[w^4] - 3`` (sources have unit variance).
    """
    if spec.noise == "laplace":
        return 3.0
    if spec.noise == "bernoulli_gaussian":
        return 3.0 / spec.source_prob - 3.0
    return 0.0


def node_excess_kurtosis(
    adjacency: np.ndarray, filter_type: int, spec: FilterSpec
) -> np.ndarray:
    """Exact excess kurtosis of every node of ``x = H w``.

    For independent sources, cumulants add: ``kappa_4(x_i) = kappa_w sum_j H_ij^4``
    and ``Var(x_i) = sum_j H_ij^2``.

    Args:
        adjacency: Symmetric ``[n, n]`` adjacency.
        filter_type: ``0`` or ``1``.
        spec: Signal law parameters.

    Returns:
        ``[n]`` excess kurtosis (zeros for Gaussian sources).
    """
    h = graph_filter(adjacency, filter_type, spec)
    variance = np.clip(np.sum(h**2, axis=1), 1e-300, None)
    return noise_excess_kurtosis(spec) * np.sum(h**4, axis=1) / (variance**2)


def sample_noise(
    spec: FilterSpec, shape: tuple[int, int], rng: np.random.Generator
) -> np.ndarray:
    """Draw i.i.d. unit-variance source noise.

    Args:
        spec: Signal law parameters (``noise``, ``source_prob``).
        shape: Output shape ``(num_samples, n)``.
        rng: Numpy random generator.

    Returns:
        Array of shape ``shape``.
    """
    if spec.noise == "laplace":
        return rng.laplace(0.0, 1.0 / np.sqrt(2.0), size=shape)
    if spec.noise == "bernoulli_gaussian":
        active = rng.random(shape) < spec.source_prob
        return active * rng.standard_normal(shape) / np.sqrt(spec.source_prob)
    return rng.standard_normal(shape)


def sample_signals(
    adjacency: np.ndarray,
    filter_type: int,
    spec: FilterSpec,
    num_samples: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Draw ``num_samples`` signals ``x = H w`` on one graph.

    Args:
        adjacency: Symmetric ``[n, n]`` adjacency.
        filter_type: ``0`` (normalized) or ``1`` (sum).
        spec: Signal law parameters.
        num_samples: Number of independent signals.
        rng: Numpy random generator.

    Returns:
        ``[num_samples, n]`` signals (unscaled).
    """
    h = graph_filter(adjacency, filter_type, spec)
    sources = sample_noise(spec, (num_samples, adjacency.shape[0]), rng)
    return sources @ h.T


def sample_temporal_signals(
    adjacency: np.ndarray,
    filter_type: int,
    spec: FilterSpec,
    num_steps: int,
    rng: np.random.Generator,
    alpha: float = 0.3,
    x0: np.ndarray | None = None,
    burn_in: int = 0,
) -> np.ndarray:
    """Draw an AR trajectory ``x_t = (1-α) x_{t-1} + H_τ(G) w_t``.

    Args:
        adjacency: Symmetric ``[n, n]`` adjacency (fixed graph).
        filter_type: ``0`` (normalized) or ``1`` (sum).
        spec: Filter / noise parameters for the innovation ``H w_t``.
        num_steps: Number of returned time steps ``T``.
        rng: Numpy random generator.
        alpha: Innovation mixing weight in ``[0, 1]``; retention is ``1-alpha``.
        x0: Optional initial state ``[n]`` before the first update. Defaults to zeros.
        burn_in: Extra steps discarded before the returned window.

    Returns:
        Trajectory of shape ``[T, n]``.
    """
    if not (0.0 <= alpha <= 1.0):
        raise ValueError(f"alpha must be in [0, 1], got {alpha}")
    if num_steps < 1:
        raise ValueError(f"num_steps must be >= 1, got {num_steps}")
    if burn_in < 0:
        raise ValueError(f"burn_in must be >= 0, got {burn_in}")
    h = graph_filter(adjacency, filter_type, spec)
    n = int(adjacency.shape[0])
    total = int(num_steps + burn_in)
    innovations = sample_noise(spec, (total, n), rng) @ h.T
    if x0 is None:
        state = np.zeros(n, dtype=np.float64)
    else:
        state = np.asarray(x0, dtype=np.float64).reshape(n).copy()
    retention = 1.0 - float(alpha)
    traj = np.empty((num_steps, n), dtype=np.float64)
    out_t = 0
    for t in range(total):
        state = retention * state + innovations[t]
        if t >= burn_in:
            traj[out_t] = state
            out_t += 1
    return traj


def sample_gvar_signals(
    adjacency: np.ndarray,
    num_steps: int,
    rng: np.random.Generator,
    *,
    coef_lag1: float = 0.55,
    coef_lag2: float = 0.20,
    noise_scale: float = 0.35,
    burn_in: int = 0,
) -> np.ndarray:
    """Graph-polynomial VAR (GVAR / GPVAR-style) process.

    Uses the shift ``S = (I + A_hat) / 2``::

        x_t = a1 S x_{t-1} + a2 S^2 x_{t-2} + σ w_t,   w_t ~ N(0, I)

    Spatial structure sits in the **AR operators** (unlike ``ar1_filter``, where
    space enters only through filtered innovations). See Isufi/GVAR and
    Zambon et al. GPVAR.

    Args:
        adjacency: Symmetric ``[n, n]`` adjacency.
        num_steps: Returned length ``T``.
        rng: Numpy RNG.
        coef_lag1: Coefficient ``a1`` on ``S x_{t-1}``.
        coef_lag2: Coefficient ``a2`` on ``S^2 x_{t-2}``.
        noise_scale: Innovation std ``σ``.
        burn_in: Discarded warm-up steps.

    Returns:
        Trajectory ``[T, n]``.
    """
    if num_steps < 1:
        raise ValueError(f"num_steps must be >= 1, got {num_steps}")
    # Shift S = (I + A_hat) / 2 with spectrum in (0, 1].
    s1 = 0.5 * (np.eye(adjacency.shape[0]) + _normalized_adjacency(adjacency))
    s2 = s1 @ s1
    n = int(adjacency.shape[0])
    total = int(num_steps + burn_in)
    x_prev2 = rng.normal(0.0, noise_scale, size=n)
    x_prev1 = rng.normal(0.0, noise_scale, size=n)
    traj = np.empty((num_steps, n), dtype=np.float64)
    out_t = 0
    for t in range(total):
        w = rng.normal(0.0, 1.0, size=n)
        state = coef_lag1 * (s1 @ x_prev1) + coef_lag2 * (s2 @ x_prev2) + noise_scale * w
        x_prev2, x_prev1 = x_prev1, state
        if t >= burn_in:
            traj[out_t] = state
            out_t += 1
    return traj


def sample_heat_process_signals(
    adjacency: np.ndarray,
    num_steps: int,
    rng: np.random.Generator,
    *,
    gamma: float = 0.25,
    noise_scale: float = 0.35,
    burn_in: int = 0,
) -> np.ndarray:
    """Noisy discrete heat / diffusion on the graph.

    ::

        x_t = (I - γ L) x_{t-1} + σ w_t,   L = I - A_hat

    Matches the discrete graph heat equation used in PDE-based temporal-graph
    benchmarks (diffusion of a scalar field with additive noise).

    Args:
        adjacency: Symmetric ``[n, n]`` adjacency.
        num_steps: Returned length ``T``.
        rng: Numpy RNG.
        gamma: Diffusion step size in ``(0, 1]`` (stability: ``γ ≤ 1`` for
            normalized ``L`` with spectrum in ``[0, 2]`` prefers ``γ ≤ 0.5``).
        noise_scale: Innovation std ``σ``.
        burn_in: Discarded warm-up steps.

    Returns:
        Trajectory ``[T, n]``.
    """
    if not (0.0 < gamma <= 1.0):
        raise ValueError(f"gamma must be in (0, 1], got {gamma}")
    if num_steps < 1:
        raise ValueError(f"num_steps must be >= 1, got {num_steps}")
    lap = normalized_laplacian(adjacency)
    prop = np.eye(adjacency.shape[0]) - float(gamma) * lap
    n = int(adjacency.shape[0])
    total = int(num_steps + burn_in)
    state = rng.normal(0.0, noise_scale, size=n)
    traj = np.empty((num_steps, n), dtype=np.float64)
    out_t = 0
    for t in range(total):
        state = prop @ state + noise_scale * rng.normal(0.0, 1.0, size=n)
        if t >= burn_in:
            traj[out_t] = state
            out_t += 1
    return traj


def sample_wave_process_signals(
    adjacency: np.ndarray,
    num_steps: int,
    rng: np.random.Generator,
    *,
    wave_speed: float = 0.25,
    noise_scale: float = 0.12,
    damp: float = 0.08,
    burn_in: int = 0,
) -> np.ndarray:
    """Discrete wave equation on the graph (second-order in time).

    ::

        x_t = (2 - d)(I - c² L / 2) wait — we use the standard form

        x_t = 2 x_{t-1} - x_{t-2} - c² L x_{t-1} - d (x_{t-1} - x_{t-2}) + σ w_t

    which rearranges to a damped leapfrog step. Produces oscillatory /
    traveling patterns unlike pure AR heat.

    Args:
        adjacency: Symmetric ``[n, n]`` adjacency.
        num_steps: Returned length ``T``.
        rng: Numpy RNG.
        wave_speed: Wave speed ``c`` (keep small, e.g. ``≤ 0.5``).
        noise_scale: Innovation std ``σ``.
        damp: Linear damping in ``[0, 1)``.
        burn_in: Discarded warm-up steps.

    Returns:
        Trajectory ``[T, n]``.
    """
    if num_steps < 1:
        raise ValueError(f"num_steps must be >= 1, got {num_steps}")
    if not (0.0 <= damp < 1.0):
        raise ValueError(f"damp must be in [0, 1), got {damp}")
    lap = normalized_laplacian(adjacency)
    n = int(adjacency.shape[0])
    c2 = float(wave_speed) ** 2
    total = int(num_steps + burn_in)
    x_prev2 = rng.normal(0.0, noise_scale, size=n)
    x_prev1 = x_prev2 + rng.normal(0.0, 0.1 * noise_scale, size=n)
    traj = np.empty((num_steps, n), dtype=np.float64)
    out_t = 0
    for t in range(total):
        state = (
            (2.0 - damp) * x_prev1
            - (1.0 - damp) * x_prev2
            - c2 * (lap @ x_prev1)
            + noise_scale * rng.normal(0.0, 1.0, size=n)
        )
        x_prev2, x_prev1 = x_prev1, state
        if t >= burn_in:
            traj[out_t] = state
            out_t += 1
    return traj


def sample_temporal_process(
    adjacency: np.ndarray,
    filter_type: int,
    spec: FilterSpec,
    num_steps: int,
    rng: np.random.Generator,
    *,
    process: str = "ar1_filter",
    alpha: float = 0.3,
    burn_in: int = 0,
    gvar_coef_lag1: float = 0.55,
    gvar_coef_lag2: float = 0.20,
    heat_gamma: float = 0.25,
    wave_speed: float = 0.35,
    noise_scale: float = 0.35,
) -> np.ndarray:
    """Dispatch to a named temporal process on ``adjacency``.

    Args:
        adjacency: Symmetric ``[n, n]`` adjacency.
        filter_type: Used by ``ar1_filter`` only.
        spec: Filter / noise law for ``ar1_filter``.
        num_steps: Returned length ``T``.
        rng: Numpy RNG.
        process: One of ``TEMPORAL_PROCESSES``.
        alpha: Innovation weight for ``ar1_filter``.
        burn_in: Warm-up steps.
        gvar_coef_lag1: GVAR ``a1``.
        gvar_coef_lag2: GVAR ``a2``.
        heat_gamma: Heat diffusion step.
        wave_speed: Wave speed ``c``.
        noise_scale: Innovation scale for GVAR / heat / wave.

    Returns:
        Trajectory ``[T, n]``.
    """
    if process not in TEMPORAL_PROCESSES:
        raise ValueError(
            f"Unknown process {process!r}; expected one of {TEMPORAL_PROCESSES}."
        )
    if process == "ar1_filter":
        return sample_temporal_signals(
            adjacency,
            filter_type,
            spec,
            num_steps=num_steps,
            rng=rng,
            alpha=alpha,
            burn_in=burn_in,
        )
    if process == "gvar":
        return sample_gvar_signals(
            adjacency,
            num_steps,
            rng,
            coef_lag1=gvar_coef_lag1,
            coef_lag2=gvar_coef_lag2,
            noise_scale=noise_scale,
            burn_in=burn_in,
        )
    if process == "heat":
        return sample_heat_process_signals(
            adjacency,
            num_steps,
            rng,
            gamma=heat_gamma,
            noise_scale=noise_scale,
            burn_in=burn_in,
        )
    return sample_wave_process_signals(
        adjacency,
        num_steps,
        rng,
        wave_speed=wave_speed,
        noise_scale=max(0.05, 0.4 * noise_scale),
        burn_in=burn_in,
    )


def sample_trajectories(
    adjacency: np.ndarray,
    filter_type: int,
    spec: FilterSpec,
    *,
    num_trajectories: int,
    num_timesteps: int,
    ar_coef: float,
    rng: np.random.Generator,
    burn_in: int = 32,
    process: str = "ar1_filter",
) -> np.ndarray:
    """Draw many trajectories for a named temporal process.

    Wrapper around ``sample_temporal_process``. ``ar_coef`` is the innovation
    weight ``α`` when ``process='ar1_filter'``.

    Args:
        adjacency: Symmetric ``[n, n]`` adjacency.
        filter_type: ``0`` or ``1``.
        spec: Spatial filter / noise parameters.
        num_trajectories: Number of independent trajectories.
        num_timesteps: Length ``T`` after burn-in.
        ar_coef: Innovation mixing weight ``α`` in ``[0, 1]``.
        rng: Numpy random generator.
        burn_in: Steps discarded before the returned window.
        process: Temporal process name.

    Returns:
        Array of shape ``[num_trajectories, T, n]``.
    """
    rows = [
        sample_temporal_process(
            adjacency,
            filter_type,
            spec,
            num_steps=num_timesteps,
            rng=rng,
            process=process,
            alpha=ar_coef,
            burn_in=burn_in,
        )
        for _ in range(int(num_trajectories))
    ]
    return np.stack(rows, axis=0)


def sample_graph_family(
    num_graphs: int,
    num_nodes_choices: list[int],
    mean_degree_range: tuple[float, float],
    filter_types: list[int],
    rng: np.random.Generator,
    first_graph_id: int = 0,
    graph_model: str = "er",
) -> list[GraphRecord]:
    """Sample a family of random graphs with balanced filter types.

    Each graph draws ``n`` uniformly from ``num_nodes_choices`` and a target mean
    degree ``d ~ U(mean_degree_range)``. ER graphs use ``p = d / (n - 1)``; RGG
    graphs use the radius ``r = sqrt(d / (pi (n - 1)))`` (boundary effects make the
    realized degree slightly smaller). Filter types cycle through ``filter_types``.

    Args:
        num_graphs: Number of graphs.
        num_nodes_choices: Candidate graph sizes.
        mean_degree_range: ``(d_min, d_max)`` for the expected mean degree.
        filter_types: Filter types to cycle through (e.g. ``[0, 1]``).
        rng: Numpy random generator.
        first_graph_id: Id assigned to the first graph.
        graph_model: ``er`` or ``rgg``.

    Returns:
        List of ``GraphRecord``.
    """
    if graph_model not in GRAPH_MODELS:
        raise ValueError(
            f"Unknown graph_model {graph_model!r}; expected one of {GRAPH_MODELS}."
        )
    d_min, d_max = mean_degree_range
    records: list[GraphRecord] = []
    for i in range(num_graphs):
        n = int(rng.choice(num_nodes_choices))
        degree = float(rng.uniform(d_min, d_max))
        positions: np.ndarray | None = None
        if graph_model == "rgg":
            param = float(np.sqrt(degree / (np.pi * max(n - 1, 1))))
            adjacency, positions = sample_rgg_adjacency(n, param, rng)
        else:
            param = min(1.0, degree / max(n - 1, 1))
            adjacency = sample_er_adjacency(n, param, rng)
        records.append(
            GraphRecord(
                graph_id=first_graph_id + i,
                adjacency=adjacency,
                filter_type=int(filter_types[i % len(filter_types)]),
                edge_prob=param,
                positions=positions,
            )
        )
    return records


def mean_node_variance(records: list[GraphRecord], spec: FilterSpec) -> float:
    """Average exact per-node variance ``tr(Sigma) / n`` over a set of graphs.

    Args:
        records: Graphs with their filter types.
        spec: Filter parameters.

    Returns:
        Mean node variance (used as the global target scale squared).
    """
    values = [
        float(np.trace(signal_covariance(r.adjacency, r.filter_type, spec)) / r.num_nodes)
        for r in records
    ]
    return float(np.mean(values)) if values else 1.0
