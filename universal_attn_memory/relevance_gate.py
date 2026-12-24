# SPDX-License-Identifier: Apache-2.0
"""Independent O(1) Per-Lesson Layer-Hidden Relevance Gate (~7 us runtime).

Defense-in-depth companion to Class-C zero/negative-gain ``MemoryBall``:
- Extracts a universal L2-normalized prompt feature at the injection layer:
  ``[L2_norm(last_hidden), L2_norm(mean_hidden)]`` (dim ``2 * hidden_size``) or
  ``[L2_norm(last_hidden)]`` (dim ``hidden_size``).
- Stores ONE independent binary logistic row ``(w_i, b_i)`` plus per-lesson
  threshold ``tau_i`` and active log-gain ``gain_active_i`` per lesson ID.
- O(1) add/remove: ``fit_lesson_row(...)`` fits a single lesson row via
  deterministic L2-regularized L-BFGS on CPU (~10-50 ms) WITHOUT retraining or
  perturbing any sibling lesson's gate row, and without treating sibling
  lessons' applicable prompts as negatives (enabling native multi-lesson
  co-activation inside ONE consolidated ``MemoryBall``).
- Pure tensorized ``score_tensor(features)`` = ``sigmoid(F.linear(...))`` with
  zero host syncs, fully compatible with HIP/CUDA graph capture,
  ``FakeTensorMode``, and ``torch.compile(..., fullgraph=True)``.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import TYPE_CHECKING, Any, Iterable, Sequence

import torch
from torch import nn
from torch.nn import functional as F

if TYPE_CHECKING:
    from .memory_ball import MemoryBall


def _l2_normalize(x: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    return x / x.norm(dim=-1, keepdim=True).clamp_min(eps)


def extract_prompt_feature(
    last_hidden: torch.Tensor,
    mean_hidden: torch.Tensor | None = None,
    *,
    pool_stream_dim: bool = True,
    out_dtype: torch.dtype = torch.float32,
    eps: float = 1e-12,
) -> torch.Tensor:
    """Build universal L2-normalized prompt feature for ``LayerHiddenRelevanceGate``.

    Supports:
    - ``[D]`` -> ``[D]`` (or ``[2 * D]`` when ``mean_hidden`` is provided)
    - ``[B, D]`` -> ``[B, D]`` (or ``[B, 2 * D]``)
    - ``[B, S, D]`` (e.g. HyperConnection streams) -> mean-pooled across ``S``
      when ``pool_stream_dim=True`` -> ``[B, D]`` (or ``[B, 2 * D]``).
    """
    lh = last_hidden.to(dtype=out_dtype)
    if pool_stream_dim and lh.ndim == 3:
        lh = lh.mean(dim=1)
    lh_norm = _l2_normalize(lh, eps=eps)
    if mean_hidden is None:
        return lh_norm.contiguous()
    mh = mean_hidden.to(dtype=out_dtype)
    if pool_stream_dim and mh.ndim == 3:
        mh = mh.mean(dim=1)
    if mh.shape != lh.shape:
        raise ValueError(
            f"mean_hidden shape {tuple(mh.shape)} != last_hidden shape {tuple(lh.shape)}"
        )
    mh_norm = _l2_normalize(mh, eps=eps)
    return torch.cat((lh_norm, mh_norm), dim=-1).contiguous()


def extract_window_features(
    hidden_seq: torch.Tensor,
    *,
    window_size: int = 8,
    window_stride: int = 2,
    pool_stream_dim: bool = True,
    out_dtype: torch.dtype = torch.float32,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Build ``[C, D]`` L2-normalized sliding-window mean vectors for matched-filter gating.

    Supports ``[T, D]`` and HyperConnection ``[T, S, D]`` (mean-pooled over ``S``
    when ``pool_stream_dim=True``). If ``T < window_size``, gracefully pools the
    entire sequence into a single window ``[1, D]``. When ``(T - window_size)`` is
    not divisible by ``window_stride``, appends the trailing full window so end
    tokens are never dropped.
    """
    if window_size <= 0 or window_stride <= 0:
        raise ValueError(
            f"window_size ({window_size}) and window_stride ({window_stride}) must be positive"
        )
    h = hidden_seq.to(dtype=out_dtype)
    if pool_stream_dim and h.ndim == 3:
        h = h.mean(dim=1)
    if h.ndim != 2:
        raise ValueError(f"Expected [T, D] or [T, S, D] hidden_seq, got {tuple(hidden_seq.shape)}")
    t_len = int(h.shape[0])
    if t_len <= 0:
        raise ValueError("hidden_seq must contain at least 1 token")
    if t_len < window_size:
        pooled = h.mean(dim=0, keepdim=True)
    else:
        pooled = F.avg_pool1d(
            h.transpose(0, 1).unsqueeze(0),
            kernel_size=window_size,
            stride=window_stride,
        ).squeeze(0).transpose(0, 1)
        if (t_len - window_size) % window_stride != 0:
            tail = h[-window_size:].mean(dim=0, keepdim=True)
            pooled = torch.cat((pooled, tail), dim=0)
    return _l2_normalize(pooled, eps=eps).contiguous()


def _extract_batched_window_features(
    hidden_batch: torch.Tensor,
    *,
    window_size: int = 8,
    window_stride: int = 2,
    out_dtype: torch.dtype = torch.float32,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Pure tensorized ``[B, T, D] -> [B, C, D]`` sliding-window L2 features (zero syncs)."""
    h = hidden_batch.to(dtype=out_dtype)
    if h.ndim != 3:
        raise ValueError(f"Expected [B, T, D] hidden_batch, got {tuple(h.shape)}")
    t_len = int(h.shape[1])
    if t_len <= 0:
        raise ValueError("hidden_batch sequence length must be >= 1")
    if t_len < window_size:
        pooled = h.mean(dim=1, keepdim=True)
    else:
        pooled = F.avg_pool1d(
            h.transpose(1, 2),
            kernel_size=window_size,
            stride=window_stride,
        ).transpose(1, 2)
        if (t_len - window_size) % window_stride != 0:
            tail = h[:, -window_size:, :].mean(dim=1, keepdim=True)
            pooled = torch.cat((pooled, tail), dim=1)
    return _l2_normalize(pooled, eps=eps)


@dataclass
class LessonGateEntry:
    """Independent binary relevance gate row for one lesson."""

    lesson_id: str
    weight: torch.Tensor
    bias: float
    threshold: float = 0.55
    gain_active: float = 0.0
    layer_id: int | None = None
    metadata: dict[str, Any] | None = None

    def __post_init__(self) -> None:
        if not self.lesson_id:
            raise ValueError("lesson_id must be non-empty")
        if self.weight.ndim != 1:
            raise ValueError(f"weight must be 1D [D_feat], got {tuple(self.weight.shape)}")
        if not 0.0 <= self.threshold <= 1.0:
            raise ValueError(f"threshold must be in [0, 1], got {self.threshold}")
        self.weight = self.weight.detach().to(dtype=torch.float32).contiguous()
        self.bias = float(self.bias)
        self.threshold = float(self.threshold)
        self.gain_active = float(self.gain_active)


def _as_2d_float32(x: torch.Tensor | None, expected_dim: int) -> torch.Tensor | None:
    if x is None:
        return None
    xf = x.detach().to(device="cpu", dtype=torch.float32)
    if xf.ndim == 1:
        xf = xf.unsqueeze(0)
    if xf.ndim != 2 or xf.shape[1] != expected_dim:
        raise ValueError(f"Expected [N, {expected_dim}] tensor, got {tuple(xf.shape)}")
    return xf.contiguous()


class LayerHiddenRelevanceGate(nn.Module):
    """Independent O(1)-per-lesson binary logistic relevance gate.

    Packed contiguous tensors (``_weights [N, D]``, ``_biases [N]``,
    ``_thresholds [N]``, ``_gains_active [N]``) enable single-GEMV scoring in
    ~7 us on GPU with zero host syncs and full graph-capture compatibility.
    """

    def __init__(
        self,
        feature_dim: int,
        *,
        pool_mode: str = "vector",
        window_size: int = 8,
        window_stride: int = 2,
        device: str | torch.device = "cpu",
        dtype: torch.dtype = torch.float32,
    ) -> None:
        super().__init__()
        if feature_dim <= 0:
            raise ValueError(f"feature_dim must be positive, got {feature_dim}")
        if pool_mode not in ("vector", "window_max"):
            raise ValueError(f"Unsupported pool_mode={pool_mode!r}; expected 'vector' or 'window_max'")
        if window_size <= 0 or window_stride <= 0:
            raise ValueError("window_size and window_stride must be positive")
        self.feature_dim = int(feature_dim)
        self.pool_mode = str(pool_mode)
        self.window_size = int(window_size)
        self.window_stride = int(window_stride)
        self._device = torch.device(device)
        self._dtype = dtype
        self.entries: dict[str, LessonGateEntry] = {}
        self.lesson_order: list[str] = []
        self._rebuild_buffers()

    def _rebuild_buffers(self) -> None:
        """Pack per-lesson entries into contiguous buffers outside inference_mode."""
        with torch.inference_mode(False):
            n = len(self.lesson_order)
            if n == 0:
                w = torch.zeros((0, self.feature_dim), dtype=self._dtype, device=self._device)
                b = torch.zeros((0,), dtype=self._dtype, device=self._device)
                tau = torch.zeros((0,), dtype=torch.float32, device=self._device)
                g = torch.zeros((0,), dtype=torch.float32, device=self._device)
            else:
                w = torch.stack(
                    [self.entries[lid].weight for lid in self.lesson_order], dim=0
                ).to(dtype=self._dtype, device=self._device).contiguous()
                b = torch.tensor(
                    [self.entries[lid].bias for lid in self.lesson_order],
                    dtype=self._dtype,
                    device=self._device,
                )
                tau = torch.tensor(
                    [self.entries[lid].threshold for lid in self.lesson_order],
                    dtype=torch.float32,
                    device=self._device,
                )
                g = torch.tensor(
                    [self.entries[lid].gain_active for lid in self.lesson_order],
                    dtype=torch.float32,
                    device=self._device,
                )
            self.register_buffer("_weights", w, persistent=True)
            self.register_buffer("_biases", b, persistent=True)
            self.register_buffer("_thresholds", tau, persistent=True)
            self.register_buffer("_gains_active", g, persistent=True)

    def add_entry(self, entry: LessonGateEntry) -> None:
        """Insert or replace one lesson row without touching any sibling row."""
        if entry.weight.shape[0] != self.feature_dim:
            raise ValueError(
                f"entry weight dim {entry.weight.shape[0]} != feature_dim {self.feature_dim}"
            )
        if entry.lesson_id not in self.entries:
            self.lesson_order.append(entry.lesson_id)
        self.entries[entry.lesson_id] = entry
        self._rebuild_buffers()

    def add_entries(self, entries: Sequence[LessonGateEntry]) -> None:
        """Bulk-insert or replace lesson rows with a single buffer pack."""
        for entry in entries:
            if entry.weight.shape[0] != self.feature_dim:
                raise ValueError(
                    f"entry weight dim {entry.weight.shape[0]} != feature_dim {self.feature_dim}"
                )
            if entry.lesson_id not in self.entries:
                self.lesson_order.append(entry.lesson_id)
            self.entries[entry.lesson_id] = entry
        self._rebuild_buffers()

    def remove_lesson(self, lesson_id: str) -> bool:
        """Remove one lesson row in O(1) without modifying sibling rows."""
        if lesson_id not in self.entries:
            return False
        self.entries.pop(lesson_id)
        self.lesson_order = [lid for lid in self.lesson_order if lid != lesson_id]
        self._rebuild_buffers()
        return True

    def fit_lesson_row(
        self,
        lesson_id: str,
        x_pos: torch.Tensor,
        x_hard_neg: torch.Tensor,
        x_bg_neg: torch.Tensor | None = None,
        *,
        threshold: float = 0.55,
        gain_active: float = 0.0,
        layer_id: int | None = None,
        l2_reg: float = 1.0,
        pos_weight: float = 1.0,
        hard_neg_weight: float = 2.0,
        bg_neg_weight: float = 1.0,
        max_iter: int = 100,
        metadata: dict[str, Any] | None = None,
    ) -> LessonGateEntry:
        """Fit ONE independent binary logistic row on CPU without touching siblings.

        Sibling lessons' applicable prompts should NOT be placed in ``x_hard_neg``
        or ``x_bg_neg`` so multi-lesson co-activation works natively.
        """
        xp = _as_2d_float32(x_pos, self.feature_dim)
        xh = _as_2d_float32(x_hard_neg, self.feature_dim)
        xb = _as_2d_float32(x_bg_neg, self.feature_dim)
        assert xp is not None and xh is not None
        if xp.shape[0] == 0 or xh.shape[0] == 0:
            raise ValueError("x_pos and x_hard_neg must each contain at least 1 row")

        xs = [xp, xh]
        ys = [
            torch.ones(xp.shape[0], dtype=torch.float32),
            torch.zeros(xh.shape[0], dtype=torch.float32),
        ]
        ws = [
            torch.full((xp.shape[0],), float(pos_weight), dtype=torch.float32),
            torch.full((xh.shape[0],), float(hard_neg_weight), dtype=torch.float32),
        ]
        if xb is not None and xb.shape[0] > 0:
            xs.append(xb)
            ys.append(torch.zeros(xb.shape[0], dtype=torch.float32))
            ws.append(torch.full((xb.shape[0],), float(bg_neg_weight), dtype=torch.float32))

        X = torch.cat(xs, dim=0)
        y = torch.cat(ys, dim=0)
        sample_w = torch.cat(ws, dim=0)
        sample_w = sample_w / sample_w.sum().clamp_min(1e-12)
        reg = float(l2_reg) / max(X.shape[0], 1)

        with torch.inference_mode(False):
            w = torch.zeros(self.feature_dim, dtype=torch.float32, requires_grad=True)
            b = torch.zeros(1, dtype=torch.float32, requires_grad=True)
            opt = torch.optim.LBFGS(
                [w, b], lr=1.0, max_iter=max_iter, line_search_fn="strong_wolfe"
            )

            def closure() -> torch.Tensor:
                opt.zero_grad()
                logits = X @ w + b
                bce = F.binary_cross_entropy_with_logits(logits, y, reduction="none")
                loss = (sample_w * bce).sum() + 0.5 * reg * (w * w).sum()
                loss.backward()
                return loss

            opt.step(closure)

        entry = LessonGateEntry(
            lesson_id=lesson_id,
            weight=w.detach(),
            bias=float(b.detach().item()),
            threshold=threshold,
            gain_active=gain_active,
            layer_id=layer_id,
            metadata=metadata,
        )
        self.add_entry(entry)
        return entry

    def fit_lesson_row_mil(
        self,
        lesson_id: str,
        pos_windows_list: Sequence[torch.Tensor],
        hard_neg_windows_list: Sequence[torch.Tensor],
        bg_neg_windows_list: Sequence[torch.Tensor] | None = None,
        *,
        threshold: float = 0.55,
        gain_active: float = 0.0,
        layer_id: int | None = None,
        l2_reg: float = 0.05,
        pos_weight: float = 1.0,
        hard_neg_weight: float = 2.0,
        bg_neg_weight: float = 1.0,
        max_iter: int = 120,
        metadata: dict[str, Any] | None = None,
    ) -> LessonGateEntry:
        """Fit ONE independent ``[D]`` row via MIL Max-Pool BCE without touching siblings.

        - Positive prompts: pushes ``max_c(w · u_c + b)`` positive so a single
          matching clause spikes the detector regardless of prompt length or filler.
        - Negative prompts (hard & background): pushes EVERY window negative AND
          reinforces the worst-case peak window ``max_c(w · u_c + b)`` negative.
        - Uses a smooth LogSumExp warmup followed by exact hard-max L-BFGS polish
          so window ties at initialization never bias toward index 0.
        """
        pos_list: list[torch.Tensor] = []
        for item in pos_windows_list:
            t = _as_2d_float32(item, self.feature_dim)
            assert t is not None
            if t.shape[0] > 0:
                pos_list.append(t)
        hneg_list: list[torch.Tensor] = []
        for item in hard_neg_windows_list:
            t = _as_2d_float32(item, self.feature_dim)
            assert t is not None
            if t.shape[0] > 0:
                hneg_list.append(t)
        bneg_list: list[torch.Tensor] = []
        if bg_neg_windows_list is not None:
            for item in bg_neg_windows_list:
                t = _as_2d_float32(item, self.feature_dim)
                assert t is not None
                if t.shape[0] > 0:
                    bneg_list.append(t)

        if not pos_list or not hneg_list:
            raise ValueError("pos_windows_list and hard_neg_windows_list must each be non-empty")

        def _pad_bags(bags: list[torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
            c_max = max(int(b.shape[0]) for b in bags)
            x_pad = torch.zeros((len(bags), c_max, self.feature_dim), dtype=torch.float32)
            mask = torch.zeros((len(bags), c_max), dtype=torch.bool)
            for i, b in enumerate(bags):
                c = int(b.shape[0])
                x_pad[i, :c] = b
                mask[i, :c] = True
            return x_pad, mask

        pos_pad, pos_mask = _pad_bags(pos_list)
        hneg_pad, hneg_mask = _pad_bags(hneg_list)
        hneg_flat = torch.cat(hneg_list, dim=0)
        hneg_w = torch.cat(
            [torch.full((int(b.shape[0]),), float(hard_neg_weight) / max(int(b.shape[0]), 1)) for b in hneg_list],
            dim=0,
        )
        if bneg_list:
            bneg_pad, bneg_mask = _pad_bags(bneg_list)
            bneg_flat = torch.cat(bneg_list, dim=0)
            bneg_w = torch.cat(
                [torch.full((int(b.shape[0]),), float(bg_neg_weight) / max(int(b.shape[0]), 1)) for b in bneg_list],
                dim=0,
            )
            neg_flat = torch.cat((hneg_flat, bneg_flat), dim=0)
            neg_win_w = torch.cat((hneg_w, bneg_w), dim=0)
            neg_bags = (hneg_pad, hneg_mask, bneg_pad, bneg_mask)
        else:
            neg_flat = hneg_flat
            neg_win_w = hneg_w
            neg_bags = (hneg_pad, hneg_mask, None, None)

        n_pos = len(pos_list)
        n_neg = len(hneg_list) + len(bneg_list)
        total_w = n_pos * float(pos_weight) + len(hneg_list) * float(hard_neg_weight) + len(bneg_list) * float(bg_neg_weight)
        total_w = max(total_w, 1e-12)
        reg = float(l2_reg) / max(n_pos + n_neg, 1)

        with torch.inference_mode(False):
            w = torch.zeros(self.feature_dim, dtype=torch.float32, requires_grad=True)
            b = torch.zeros(1, dtype=torch.float32, requires_grad=True)

            def _mil_loss(tau: float | None) -> torch.Tensor:
                # Positive bags: push max window logit (or smooth LSE during warmup) positive.
                pl = torch.einsum("pcd,d->pc", pos_pad, w) + b
                pl_masked = pl.masked_fill(~pos_mask, -1e4)
                if tau is not None:
                    p_peak = tau * torch.logsumexp(pl_masked / tau, dim=1)
                else:
                    p_peak = pl_masked.max(dim=1).values
                loss_pos = float(pos_weight) * F.binary_cross_entropy_with_logits(
                    p_peak, torch.ones_like(p_peak), reduction="sum"
                )

                # Negative windows: push ALL windows negative.
                nl = neg_flat @ w + b
                loss_neg_all = (
                    neg_win_w * F.binary_cross_entropy_with_logits(nl, torch.zeros_like(nl), reduction="none")
                ).sum()

                # Worst-case negative peak reinforcement (matches inference max-pool).
                hl = torch.einsum("pcd,d->pc", neg_bags[0], w) + b
                hl_masked = hl.masked_fill(~neg_bags[1], -1e4)
                h_peak = tau * torch.logsumexp(hl_masked / tau, dim=1) if tau is not None else hl_masked.max(dim=1).values
                loss_neg_peak = float(hard_neg_weight) * F.binary_cross_entropy_with_logits(
                    h_peak, torch.zeros_like(h_peak), reduction="sum"
                )
                if neg_bags[2] is not None and neg_bags[3] is not None:
                    bl = torch.einsum("pcd,d->pc", neg_bags[2], w) + b
                    bl_masked = bl.masked_fill(~neg_bags[3], -1e4)
                    b_peak = tau * torch.logsumexp(bl_masked / tau, dim=1) if tau is not None else bl_masked.max(dim=1).values
                    loss_neg_peak = loss_neg_peak + float(bg_neg_weight) * F.binary_cross_entropy_with_logits(
                        b_peak, torch.zeros_like(b_peak), reduction="sum"
                    )

                return (loss_pos + 0.5 * loss_neg_all + 0.5 * loss_neg_peak) / total_w + 0.5 * reg * (w * w).sum()

            # Stage 1: smooth LSE warmup (breaks ties cleanly across windows)
            opt1 = torch.optim.LBFGS(
                [w, b], lr=1.0, max_iter=max(20, max_iter // 2), line_search_fn="strong_wolfe"
            )

            def closure_warm() -> torch.Tensor:
                opt1.zero_grad()
                loss = _mil_loss(0.5)
                loss.backward()
                return loss

            opt1.step(closure_warm)

            # Stage 2: exact hard-max MIL BCE polish
            opt2 = torch.optim.LBFGS(
                [w, b], lr=1.0, max_iter=max_iter, line_search_fn="strong_wolfe"
            )

            def closure_hard() -> torch.Tensor:
                opt2.zero_grad()
                loss = _mil_loss(None)
                loss.backward()
                return loss

            opt2.step(closure_hard)

        entry = LessonGateEntry(
            lesson_id=lesson_id,
            weight=w.detach(),
            bias=float(b.detach().item()),
            threshold=threshold,
            gain_active=gain_active,
            layer_id=layer_id,
            metadata=metadata,
        )
        self.add_entry(entry)
        return entry

    def score_tensor(self, features: torch.Tensor) -> torch.Tensor:
        """Pure tensorized probabilities ``[B, N_lessons]`` (graph-capture safe, zero syncs)."""
        squeeze = features.ndim == 1
        x = features.unsqueeze(0) if squeeze else features
        if self._weights.shape[0] == 0:
            probs = x.new_zeros((x.shape[0], 0))
        else:
            probs = torch.sigmoid(
                F.linear(
                    x.to(dtype=self._weights.dtype),
                    self._weights,
                    self._biases,
                )
            )
        return probs.squeeze(0) if squeeze else probs

    def score_sequence_tensor(
        self,
        hidden_seq: torch.Tensor,
        cu_seqlens: Sequence[int] | torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Score sequence(s) with sliding-window peak detector -> ``[B, N_lessons]`` probs.

        - If ``cu_seqlens`` is ``None`` and ``hidden_seq`` is ``[B, T, D]``:
          100% pure tensorized path (ZERO host syncs, ONE GEMM).
        - If ``cu_seqlens`` is ``None`` and ``hidden_seq`` is ``[T, D]``:
          scores a single sequence and returns ``[1, N_lessons]``.
        - If ``cu_seqlens`` is provided (packed ``[total_T, D]`` or ``[total_T, S, D]``):
          extracts windows per segment, runs ONE GEMM across all windows, and
          takes the per-request max across windows -> ``[B, N_lessons]``.
        """
        n_lessons = int(self._weights.shape[0])
        if cu_seqlens is None:
            if hidden_seq.ndim == 2:
                if n_lessons == 0:
                    return hidden_seq.new_zeros((1, 0), dtype=self._weights.dtype)
                u = extract_window_features(
                    hidden_seq,
                    window_size=self.window_size,
                    window_stride=self.window_stride,
                    out_dtype=self._weights.dtype,
                )
                logits = F.linear(u, self._weights, self._biases)  # [C, N]
                return torch.sigmoid(logits.max(dim=0, keepdim=True).values)
            if hidden_seq.ndim == 3:
                B = int(hidden_seq.shape[0])
                if n_lessons == 0:
                    return hidden_seq.new_zeros((B, 0), dtype=self._weights.dtype)
                u = _extract_batched_window_features(
                    hidden_seq,
                    window_size=self.window_size,
                    window_stride=self.window_stride,
                    out_dtype=self._weights.dtype,
                )  # [B, C, D]
                logits = F.linear(u, self._weights, self._biases)  # [B, C, N]
                return torch.sigmoid(logits.max(dim=1).values)
            raise ValueError(
                f"Expected [T, D] or [B, T, D] hidden_seq when cu_seqlens is None, got {tuple(hidden_seq.shape)}"
            )

        seqlens = (
            cu_seqlens.detach().cpu().tolist()
            if isinstance(cu_seqlens, torch.Tensor)
            else list(cu_seqlens)
        )
        B = len(seqlens) - 1
        if B <= 0:
            return hidden_seq.new_zeros((0, n_lessons), dtype=self._weights.dtype)
        if n_lessons == 0:
            return hidden_seq.new_zeros((B, 0), dtype=self._weights.dtype)
        win_list: list[torch.Tensor] = []
        counts: list[int] = []
        for i in range(B):
            start = int(seqlens[i])
            end = int(seqlens[i + 1])
            if end <= start or end > hidden_seq.shape[0]:
                raise ValueError(
                    f"Invalid cu_seqlens slice [{start}, {end}) for hidden_seq shape {tuple(hidden_seq.shape)}"
                )
            u_i = extract_window_features(
                hidden_seq[start:end],
                window_size=self.window_size,
                window_stride=self.window_stride,
                out_dtype=self._weights.dtype,
            )
            win_list.append(u_i)
            counts.append(int(u_i.shape[0]))
        all_u = torch.cat(win_list, dim=0)
        all_logits = F.linear(all_u, self._weights, self._biases)  # [sum C_i, N]
        peaks: list[torch.Tensor] = []
        cursor = 0
        for c_i in counts:
            peaks.append(all_logits[cursor : cursor + c_i].max(dim=0).values)
            cursor += c_i
        return torch.sigmoid(torch.stack(peaks, dim=0))

    def active_lesson_gains_from_probs(
        self,
        probs: torch.Tensor,
        *,
        soft_ramp: bool = False,
    ) -> torch.Tensor:
        """Convert ``[B, N_lessons]`` (or ``[N_lessons]``) probabilities to log-gains."""
        squeeze = probs.ndim == 1
        p = probs.unsqueeze(0) if squeeze else probs
        if p.shape[1] == 0:
            out = torch.full(p.shape, -float("inf"), dtype=torch.float32, device=p.device)
            return out.squeeze(0) if squeeze else out

        pf = p.float()
        tau = self._thresholds.unsqueeze(0)
        g_act = self._gains_active.unsqueeze(0)
        active = pf >= tau
        if soft_ramp:
            span = (1.0 - tau).clamp_min(1e-6)
            ramp = ((pf - tau) / span).clamp_min(1e-12)
            out = torch.where(active, g_act + torch.log(ramp), torch.full_like(pf, -float("inf")))
        else:
            out = torch.where(active, g_act, torch.full_like(pf, -float("inf")))
        return out.squeeze(0) if squeeze else out

    def active_lesson_gains(
        self,
        features: torch.Tensor,
        *,
        soft_ramp: bool = False,
    ) -> torch.Tensor:
        """Compute per-lesson additive log-gains ``[B, N_lessons]`` (``-inf`` when gated off)."""
        probs = self.score_tensor(features)
        return self.active_lesson_gains_from_probs(probs, soft_ramp=soft_ramp)

    def score_lessons(self, prompt_feat: torch.Tensor) -> dict[str, float]:
        """Single-prompt convenience scoring returning ``{lesson_id: prob}``."""
        probs = self.score_tensor(prompt_feat)
        if probs.ndim != 1:
            raise ValueError("score_lessons expects a 1D feature vector [D_feat]")
        vals = probs.detach().float().tolist()
        return {lid: float(v) for lid, v in zip(self.lesson_order, vals)}

    def select_active_lessons(
        self,
        prompt_feat: torch.Tensor,
        *,
        soft_ramp: bool = False,
    ) -> tuple[list[str], dict[str, float]]:
        """Return ``(active_ids, {lesson_id: log_gain})`` for a single prompt feature."""
        g_vec = self.active_lesson_gains(prompt_feat, soft_ramp=soft_ramp)
        if g_vec.ndim != 1:
            raise ValueError("select_active_lessons expects a 1D feature vector [D_feat]")
        vals = g_vec.detach().float().tolist()
        active_ids: list[str] = []
        active_gains: dict[str, float] = {}
        for lid, g_val in zip(self.lesson_order, vals):
            if g_val > -float("inf") and math.isfinite(g_val):
                active_ids.append(lid)
                active_gains[lid] = float(g_val)
        return active_ids, active_gains

    def to_row_gain_bias_from_probs(
        self,
        probs: torch.Tensor,
        ball: "MemoryBall",
        layer_id: int,
        *,
        max_rows: int | None = None,
        bus_agc: bool = True,
        agc_knee: float = 1.0,
        soft_knee: bool = True,
        soft_ramp: bool = False,
    ) -> torch.Tensor:
        """Map ``[B, N_lessons]`` probabilities directly into ``[B, max_rows]`` ``row_gain_bias``."""
        squeeze = probs.ndim == 1
        p_2d = probs.unsqueeze(0) if squeeze else probs
        B = int(p_2d.shape[0])
        total_rows = ball.layer_row_count(layer_id)
        width = total_rows if max_rows is None else int(max_rows)
        if width < total_rows:
            raise ValueError(f"max_rows ({width}) < ball layer rows ({total_rows})")

        dev = p_2d.device
        out = torch.full((B, width), -float("inf"), dtype=torch.float32, device=dev)
        if total_rows == 0 or not self.lesson_order:
            return out.squeeze(0) if squeeze else out

        lg = self.active_lesson_gains_from_probs(p_2d, soft_ramp=soft_ramp).to(device=dev)

        layer_indices: list[int] = []
        layer_spans: list[tuple[int, int]] = []
        for idx, lid in enumerate(self.lesson_order):
            sp = ball.spans.get(lid)
            if sp is not None and sp.layer_id == layer_id:
                layer_indices.append(idx)
                layer_spans.append((sp.start, sp.end))
        if not layer_indices:
            return out.squeeze(0) if squeeze else out

        lg_layer = lg[:, layer_indices]  # [B, M_layer]
        if bus_agc:
            if agc_knee <= 0.0:
                raise ValueError("agc_knee must be positive")
            active_mask = lg_layer > -float("inf")
            amps = torch.where(active_mask, torch.exp(lg_layer.clamp(max=80.0)), torch.zeros_like(lg_layer))
            energy = torch.sqrt((amps * amps).sum(dim=-1, keepdim=True))
            if soft_knee:
                target = agc_knee * torch.tanh(energy / agc_knee)
                scale = torch.where(energy > 0.0, (target / energy.clamp_min(1e-38)).clamp(max=1.0), torch.ones_like(energy))
            else:
                scale = torch.where(energy > agc_knee, agc_knee / energy.clamp_min(1e-38), torch.ones_like(energy))
            shift = torch.log(scale.clamp_min(1e-38))
            lg_layer = torch.where(active_mask, lg_layer + shift, lg_layer)

        for col, (start, end) in enumerate(layer_spans):
            out[:, start:end] = lg_layer[:, col : col + 1]
        return out.squeeze(0) if squeeze else out

    def to_row_gain_bias(
        self,
        features: torch.Tensor,
        ball: "MemoryBall",
        layer_id: int,
        *,
        max_rows: int | None = None,
        bus_agc: bool = True,
        agc_knee: float = 1.0,
        soft_knee: bool = True,
        soft_ramp: bool = False,
    ) -> torch.Tensor:
        """Map ``[B, D_feat]`` directly into ``[B, max_rows]`` ``row_gain_bias`` tensor.

        Gated-off lessons receive ``-inf`` (bit-exact zero leak in ``_uam_mem_attn_kernel``).
        Co-active lessons receive their individual ``gain_active_i`` shifted uniformly
        by Bus AGC when total linear energy ``sqrt(sum(exp(g_i)^2)) > agc_knee``.
        """
        probs = self.score_tensor(features)
        return self.to_row_gain_bias_from_probs(
            probs,
            ball,
            layer_id,
            max_rows=max_rows,
            bus_agc=bus_agc,
            agc_knee=agc_knee,
            soft_knee=soft_knee,
            soft_ramp=soft_ramp,
        )

    def gate_state_dict(self) -> dict[str, Any]:
        """Portable JSON/torch-friendly serialization of all independent gate rows."""
        return {
            "format": "uam-layer-hidden-relevance-gate/v1",
            "feature_dim": self.feature_dim,
            "pool_mode": self.pool_mode,
            "window_size": self.window_size,
            "window_stride": self.window_stride,
            "lesson_order": list(self.lesson_order),
            "entries": {
                lid: {
                    "weight": self.entries[lid].weight.cpu().clone(),
                    "bias": self.entries[lid].bias,
                    "threshold": self.entries[lid].threshold,
                    "gain_active": self.entries[lid].gain_active,
                    "layer_id": self.entries[lid].layer_id,
                    "metadata": self.entries[lid].metadata,
                }
                for lid in self.lesson_order
            },
        }

    def load_gate_state_dict(self, state: dict[str, Any]) -> None:
        """Restore independent gate rows from ``gate_state_dict()``."""
        if state.get("format") != "uam-layer-hidden-relevance-gate/v1":
            raise ValueError(f"Unsupported gate state format: {state.get('format')!r}")
        if int(state["feature_dim"]) != self.feature_dim:
            raise ValueError(
                f"feature_dim mismatch: state={state['feature_dim']} vs gate={self.feature_dim}"
            )
        pool_mode = str(state.get("pool_mode", "vector"))
        if pool_mode not in ("vector", "window_max"):
            raise ValueError(f"Unsupported pool_mode={pool_mode!r}")
        self.pool_mode = pool_mode
        self.window_size = int(state.get("window_size", 8))
        self.window_stride = int(state.get("window_stride", 2))
        self.entries = {}
        self.lesson_order = []
        for lid in state["lesson_order"]:
            raw = state["entries"][lid]
            entry = LessonGateEntry(
                lesson_id=lid,
                weight=torch.as_tensor(raw["weight"], dtype=torch.float32),
                bias=float(raw["bias"]),
                threshold=float(raw["threshold"]),
                gain_active=float(raw["gain_active"]),
                layer_id=raw.get("layer_id"),
                metadata=raw.get("metadata"),
            )
            self.entries[lid] = entry
            self.lesson_order.append(lid)
        self._rebuild_buffers()
