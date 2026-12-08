"""PhysICL-inspired ICL model for windowed continuous graph signals.

Architecture (scaffold):

1. **Window encoder** — MLP over past (and future for support) → node features.
2. **Graph mixer** — shared message-passing over ``G`` within each window.
3. **ICL transformer** — tokens = windows; queries attend only to support
   (TabPFN / TabICL / PhysICL training-rows-only mask).
4. **Readout** — MLP maps query tokens (+ query past) → continuous ``[N, H]``.

This is intentionally smaller than PhysICL (no mesh patches / quantiles) but
keeps the same episode protocol: frozen weights, variable ``K``, graph ``G``
inside the model.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from graph_signal_diffusion.icl.types import Tensor


@dataclass
class GraphSignalICLConfig:
    """Hyperparameters for ``GraphSignalICL``.

    Attributes:
        past_window: Past length ``L``.
        future_window: Horizon ``H``.
        d_model: Token / hidden width.
        n_heads: Attention heads in the ICL transformer.
        n_icl_layers: Number of ICL transformer blocks.
        n_gnn_layers: Message-passing depth per window.
        dropout: Dropout probability.
    """

    past_window: int = 12
    future_window: int = 12
    d_model: int = 64
    n_heads: int = 4
    n_icl_layers: int = 2
    n_gnn_layers: int = 2
    dropout: float = 0.1


class _GraphConv(nn.Module):
    """Degree-normalized message passing with a linear transform."""

    def __init__(self, d_model: int) -> None:
        """Create weight matrices for self and neighbor paths.

        Args:
            d_model: Feature dimension.
        """
        super().__init__()
        self.lin_self = nn.Linear(d_model, d_model)
        self.lin_nei = nn.Linear(d_model, d_model)

    def forward(self, x: Tensor, edge_index: Tensor, edge_weight: Tensor | None = None) -> Tensor:
        """Apply one graph convolution on a single graph.

        Args:
            x: Node features ``[N, D]``.
            edge_index: ``[2, E]`` long tensor.
            edge_weight: Optional ``[E]`` weights (default ones).

        Returns:
            Updated features ``[N, D]``.
        """
        n_nodes = x.shape[0]
        row, col = edge_index[0], edge_index[1]
        if edge_weight is None:
            edge_weight = torch.ones(row.shape[0], dtype=x.dtype, device=x.device)
        # Symmetric degree normalization.
        deg = torch.zeros(n_nodes, dtype=x.dtype, device=x.device)
        deg.scatter_add_(0, row, edge_weight)
        deg_inv_sqrt = deg.clamp(min=1e-6).pow(-0.5)
        norm = deg_inv_sqrt[row] * edge_weight * deg_inv_sqrt[col]
        messages = x[col] * norm.unsqueeze(-1)
        agg = torch.zeros_like(x)
        agg.index_add_(0, row, messages)
        return self.lin_self(x) + self.lin_nei(agg)


class GraphSignalICL(nn.Module):
    """In-context learner for continuous multi-node forecast windows.

    Args:
        config: Model hyperparameters.
    """

    def __init__(self, config: GraphSignalICLConfig) -> None:
        """Build encoders, GNN stack, ICL transformer, and readout."""
        super().__init__()
        self.config = config
        d = int(config.d_model)
        l = int(config.past_window)
        h = int(config.future_window)

        # Past always present; future channels zero-filled for queries.
        self.past_proj = nn.Linear(l, d)
        self.future_proj = nn.Linear(h, d)
        self.role_embed = nn.Embedding(2, d)  # 0=support, 1=query
        self.has_label_embed = nn.Embedding(2, d)  # 1 iff future observed

        self.gnn_layers = nn.ModuleList([_GraphConv(d) for _ in range(int(config.n_gnn_layers))])
        self.gnn_norms = nn.ModuleList([nn.LayerNorm(d) for _ in range(int(config.n_gnn_layers))])

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d,
            nhead=int(config.n_heads),
            dim_feedforward=4 * d,
            dropout=float(config.dropout),
            batch_first=True,
            activation="gelu",
            norm_first=True,
        )
        self.icl = nn.TransformerEncoder(encoder_layer, num_layers=int(config.n_icl_layers))
        self.null_token = nn.Parameter(torch.zeros(1, 1, d))
        nn.init.normal_(self.null_token, std=0.02)

        self.readout = nn.Sequential(
            nn.LayerNorm(d + l),
            nn.Linear(d + l, d),
            nn.GELU(),
            nn.Dropout(float(config.dropout)),
            nn.Linear(d, h),
        )

    def _encode_windows(
        self,
        past: Tensor,
        future: Tensor | None,
        is_query: bool,
        edge_index: Tensor,
        edge_weight: Tensor | None,
    ) -> Tensor:
        """Encode a stack of windows into node tokens.

        Args:
            past: ``[W, N, L]``.
            future: ``[W, N, H]`` or ``None`` (zeros for queries).
            is_query: Whether these windows are queries.
            edge_index: Shared graph edges.
            edge_weight: Optional edge weights.

        Returns:
            Tokens ``[W, N, D]``.
        """
        w, n, _ = past.shape
        d = self.config.d_model
        device = past.device
        h = past.new_zeros(w, n, self.config.future_window) if future is None else future
        tokens = self.past_proj(past) + self.future_proj(h)
        role = torch.full((w,), 1 if is_query else 0, dtype=torch.long, device=device)
        has_label = torch.full(
            (w,),
            0 if is_query else 1,
            dtype=torch.long,
            device=device,
        )
        tokens = tokens + self.role_embed(role)[:, None, :] + self.has_label_embed(has_label)[:, None, :]

        # Message passing per window (shared G).
        out = tokens.new_zeros(w, n, d)
        for wi in range(w):
            x = tokens[wi]
            for conv, norm in zip(self.gnn_layers, self.gnn_norms, strict=True):
                x = norm(x + F.gelu(conv(x, edge_index, edge_weight)))
            out[wi] = x
        return out

    def _icl_mask(self, n_support: int, n_query: int, device: torch.device) -> Tensor:
        """Build an attention mask: queries see support (+ null), not other queries.

        Layout of sequence: ``[null, support_0..K-1, query_0..Q-1]``.

        Args:
            n_support: ``K``.
            n_query: ``Q``.
            device: Target device.

        Returns:
            Additive float mask ``[T, T]`` (0 = allow, ``-inf`` = block) for
            ``nn.TransformerEncoder``.
        """
        t = 1 + n_support + n_query
        # PyTorch TransformerEncoder uses src_mask with True = blocked when bool,
        # or additive float. Use float additive for clarity.
        mask = torch.zeros(t, t, device=device)
        # Queries cannot attend to other queries (or themselves as label sources).
        q0 = 1 + n_support
        if n_query > 0:
            mask[q0:, q0:] = float("-inf")
            # Queries may attend to null + all support.
            # Support may attend to null + all support (not queries).
        if n_support > 0:
            mask[1:q0, q0:] = float("-inf")
        # Null attends to everyone (including queries) — harmless; keep open.
        return mask

    def forward(
        self,
        support_past: Tensor,
        support_future: Tensor,
        query_past: Tensor,
        edge_index: Tensor,
        edge_weight: Tensor | None = None,
    ) -> Tensor:
        """Predict query futures from support context and the graph.

        Args:
            support_past: ``[K, N, L]`` (``K`` may be 0).
            support_future: ``[K, N, H]``.
            query_past: ``[Q, N, L]``.
            edge_index: ``[2, E]``.
            edge_weight: Optional ``[E]``.

        Returns:
            Predicted query futures ``[Q, N, H]``.
        """
        if query_past.dim() != 3:
            raise ValueError(f"query_past must be [Q,N,L], got {tuple(query_past.shape)}")
        q, n, _ = query_past.shape
        k = int(support_past.shape[0])
        device = query_past.device

        pieces: list[Tensor] = []
        if k > 0:
            pieces.append(
                self._encode_windows(
                    support_past, support_future, is_query=False, edge_index=edge_index, edge_weight=edge_weight
                )
            )
        pieces.append(
            self._encode_windows(
                query_past, None, is_query=True, edge_index=edge_index, edge_weight=edge_weight
            )
        )
        window_tokens = torch.cat(pieces, dim=0)  # [K+Q, N, D]

        # ICL over windows, independently per node (shared weights).
        # Sequence: null + windows → [N, 1+K+Q, D]
        null = self.null_token.expand(n, 1, -1)
        seq = torch.cat([null, window_tokens.transpose(0, 1)], dim=1)
        attn_mask = self._icl_mask(k, q, device=device)
        encoded = self.icl(seq, mask=attn_mask)  # [N, 1+K+Q, D]
        query_tok = encoded[:, 1 + k :, :]  # [N, Q, D]
        query_tok = query_tok.transpose(0, 1)  # [Q, N, D]

        readout_in = torch.cat([query_tok, query_past], dim=-1)
        return self.readout(readout_in)

    def predict_batch(
        self,
        support_past: Tensor,
        support_future: Tensor,
        query_past: Tensor,
        edge_index: Tensor,
        edge_weight: Tensor | None = None,
    ) -> Tensor:
        """Batched forward over independent episodes with a shared ``N``.

        Args:
            support_past: ``[B, K, N, L]``.
            support_future: ``[B, K, N, H]``.
            query_past: ``[B, Q, N, L]``.
            edge_index: ``[B, 2, E]`` or ``[2, E]`` broadcast.
            edge_weight: Optional ``[B, E]`` or ``[E]``.

        Returns:
            ``[B, Q, N, H]`` predictions.
        """
        if support_past.dim() != 4:
            raise ValueError("predict_batch expects 4D support_past [B,K,N,L]")
        b = support_past.shape[0]
        outs: list[Tensor] = []
        for i in range(b):
            ei = edge_index[i] if edge_index.dim() == 3 else edge_index
            ew: Tensor | None
            if edge_weight is None:
                ew = None
            elif edge_weight.dim() == 2:
                ew = edge_weight[i]
            else:
                ew = edge_weight
            outs.append(
                self.forward(
                    support_past[i],
                    support_future[i],
                    query_past[i],
                    ei,
                    ew,
                )
            )
        return torch.stack(outs, dim=0)
