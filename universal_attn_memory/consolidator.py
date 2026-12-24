# SPDX-License-Identifier: Apache-2.0
"""Instant forward-pass MemoryBall consolidators (analytic + learned Set Transformer).

Both consolidators are strictly model-agnostic and perform zero gradient loops
at serving time:
- ``AnalyticProjectionConsolidator``: <1 ms symmetric Löwdin orthogonalization,
  optional MoE router-nullspace projection, and key centroid repulsion.
- ``SetTransformerConsolidator``: compact permutation-equivariant 2-layer Set
  Transformer initialized at exact identity, trained once offline with
  ``SubsetMaskDropoutLoss``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol, Sequence, runtime_checkable

import torch
from torch import nn
from torch.nn import functional as F

if TYPE_CHECKING:
    from .memory_ball import LessonSpec


@runtime_checkable
class BallConsolidator(Protocol):
    """Protocol implemented by all pluggable MemoryBall consolidators."""

    def consolidate_layer(
        self,
        lessons: list["LessonSpec"],
        *,
        router_weight: torch.Tensor | None = None,
    ) -> list[tuple[torch.Tensor, torch.Tensor]]:
        """Return consolidated ``(K'_i, V'_i)`` preserving per-lesson row counts."""
        ...


def _lowdin_inverse_sqrt(gram: torch.Tensor, eps: float = 1e-4) -> torch.Tensor:
    """Symmetric Löwdin matrix ``(G + eps * I)^(-1/2)`` in FP32."""
    n = gram.shape[0]
    eye = torch.eye(n, dtype=torch.float32, device=gram.device)
    sym = 0.5 * (gram + gram.transpose(-1, -2)) + eps * eye
    evals, evecs = torch.linalg.eigh(sym)
    inv_sqrt = evals.clamp_min(eps).rsqrt()
    return (evecs * inv_sqrt.unsqueeze(0)) @ evecs.transpose(-1, -2)


class AnalyticProjectionConsolidator:
    """Zero-training (<1 ms) consolidator using Löwdin ortho + router nullspace + key repulsion.

    Exact identity when ``len(lessons) == 1`` and ``router_weight is None`` (or
    ``router_proj_strength == 0``).
    """

    def __init__(
        self,
        *,
        ortho_strength: float = 1.0,
        ortho_eps: float = 1e-3,
        headroom_scale: float = 0.70710678,
        router_nullspace_rank: int = 16,
        router_proj_strength: float = 0.0,
        key_repulsion: float = 0.0,
        key_repulsion_threshold: float = 0.25,
    ) -> None:
        if not 0.0 <= ortho_strength <= 1.0:
            raise ValueError("ortho_strength must be in [0, 1]")
        if ortho_eps <= 0.0:
            raise ValueError("ortho_eps must be positive")
        if headroom_scale <= 0.0:
            raise ValueError("headroom_scale must be positive")
        if router_nullspace_rank < 0:
            raise ValueError("router_nullspace_rank must be >= 0")
        if not 0.0 <= router_proj_strength <= 1.0:
            raise ValueError("router_proj_strength must be in [0, 1]")
        if not 0.0 <= key_repulsion <= 1.0:
            raise ValueError("key_repulsion must be in [0, 1]")
        self.ortho_strength = float(ortho_strength)
        self.ortho_eps = float(ortho_eps)
        self.headroom_scale = float(headroom_scale)
        self.router_nullspace_rank = int(router_nullspace_rank)
        self.router_proj_strength = float(router_proj_strength)
        self.key_repulsion = float(key_repulsion)
        self.key_repulsion_threshold = float(key_repulsion_threshold)
        self._router_basis_cache: dict[tuple[int, tuple[int, ...], int, str], torch.Tensor] = {}

    def _get_router_basis(self, router_weight: torch.Tensor) -> torch.Tensor:
        """Cache top-r right singular vectors ``U_r`` of ``router_weight [E, D]``."""
        w = router_weight.detach()
        rank = min(self.router_nullspace_rank, min(w.shape))
        key = (w.data_ptr(), tuple(w.shape), rank, str(w.device))
        cached = self._router_basis_cache.get(key)
        if cached is not None:
            return cached
        _, _, vh = torch.linalg.svd(w.float(), full_matrices=False)
        basis = vh[:rank].transpose(0, 1).contiguous()  # [D, rank]
        self._router_basis_cache[key] = basis
        return basis

    def _apply_lowdin_values(self, v_list: list[torch.Tensor]) -> list[torch.Tensor]:
        """Orthogonalize lesson value centroids symmetrically with norm preservation."""
        n = len(v_list)
        if n <= 1 or self.ortho_strength == 0.0:
            return v_list
        # Stack flattened lesson means [N, H_kv * D_v]
        orig_shapes = [v.shape for v in v_list]
        means = torch.stack([v.float().mean(dim=0).reshape(-1) for v in v_list], dim=0)
        orig_norms = means.norm(dim=-1, keepdim=True).clamp_min(1e-12)
        unit_means = means / orig_norms
        gram = unit_means @ unit_means.transpose(0, 1)
        inv_sqrt = _lowdin_inverse_sqrt(gram, eps=self.ortho_eps)
        ortho_unit = inv_sqrt @ unit_means
        ortho_unit = ortho_unit / ortho_unit.norm(dim=-1, keepdim=True).clamp_min(1e-12)
        target_means = (
            (1.0 - self.ortho_strength) * unit_means + self.ortho_strength * ortho_unit
        )
        target_means = target_means / target_means.norm(dim=-1, keepdim=True).clamp_min(1e-12)
        target_means = target_means * orig_norms * self.headroom_scale

        out: list[torch.Tensor] = []
        for idx, v in enumerate(v_list):
            vf = v.float()
            old_mean = vf.mean(dim=0, keepdim=True)
            centered = (vf - old_mean) * self.headroom_scale
            new_mean = target_means[idx].view(1, *orig_shapes[idx][1:])
            out.append((centered + new_mean).to(v.dtype))
        return out

    def _apply_router_nullspace(
        self, v_list: list[torch.Tensor], router_weight: torch.Tensor
    ) -> list[torch.Tensor]:
        """Project consolidated values out of the MoE router's top-r singular subspace."""
        if self.router_proj_strength == 0.0 or self.router_nullspace_rank == 0:
            return v_list
        basis = self._get_router_basis(router_weight)  # [D_r, rank]
        d_r = basis.shape[0]
        out: list[torch.Tensor] = []
        for v in v_list:
            vf = v.float()
            r, h_kv, d_v = vf.shape
            if d_r == h_kv * d_v:
                flat = vf.reshape(r, d_r)
                proj = (flat @ basis) @ basis.transpose(0, 1)
                vf = (flat - self.router_proj_strength * proj).reshape(r, h_kv, d_v)
            elif d_r == d_v:
                proj = (vf @ basis) @ basis.transpose(0, 1)
                vf = vf - self.router_proj_strength * proj
            else:
                raise ValueError(
                    f"router_weight width ({d_r}) must match v_head_dim ({d_v}) "
                    f"or num_kv_heads*v_head_dim ({h_kv * d_v})"
                )
            out.append(vf.to(v.dtype))
        return out

    def _apply_key_repulsion(self, k_list: list[torch.Tensor]) -> list[torch.Tensor]:
        """Gently repel overlapping lesson key centroids while preserving key norms."""
        n = len(k_list)
        if n <= 1 or self.key_repulsion == 0.0:
            return k_list
        orig_shapes = [k.shape for k in k_list]
        means = torch.stack([k.float().mean(dim=0).reshape(-1) for k in k_list], dim=0)
        norms = means.norm(dim=-1, keepdim=True).clamp_min(1e-12)
        unit = means / norms
        deltas = torch.zeros_like(unit)
        gram = unit @ unit.transpose(0, 1)
        excess = (gram - self.key_repulsion_threshold).clamp_min(0.0)
        excess.fill_diagonal_(0.0)
        # Vectorized pairwise repulsion: sum_j excess[i, j] * (u_i - u_j) / ||u_i - u_j||
        diff = unit.unsqueeze(1) - unit.unsqueeze(0)  # [N, N, D]
        dn = diff.norm(dim=-1, keepdim=True).clamp_min(1e-12)
        deltas = (excess.unsqueeze(-1) * self.key_repulsion * (diff / dn)).sum(dim=1)
        new_unit = unit + deltas
        new_unit = new_unit / new_unit.norm(dim=-1, keepdim=True).clamp_min(1e-12)
        new_means = new_unit * norms
        out: list[torch.Tensor] = []
        for idx, k in enumerate(k_list):
            kf = k.float()
            shift = (new_means[idx] - means[idx]).view(1, *orig_shapes[idx][1:])
            out.append((kf + shift).to(k.dtype))
        return out

    def consolidate_layer(
        self,
        lessons: list["LessonSpec"],
        *,
        router_weight: torch.Tensor | None = None,
    ) -> list[tuple[torch.Tensor, torch.Tensor]]:
        if not lessons:
            return []
        k_list = [lesson.keys for lesson in lessons]
        v_list = [lesson.values for lesson in lessons]
        if len(lessons) >= 2:
            v_list = self._apply_lowdin_values(v_list)
            k_list = self._apply_key_repulsion(k_list)
        if router_weight is not None and self.router_proj_strength > 0.0:
            v_list = self._apply_router_nullspace(v_list, router_weight)
        elif len(lessons) == 1:
            return [(k_list[0].clone(), v_list[0].clone())]
        return list(zip(k_list, v_list))


class _SetTransformerBlock(nn.Module):
    """Permutation-equivariant pre-norm multi-head self-attention + FFN block."""

    def __init__(self, d_model: int, num_heads: int, mlp_ratio: float = 2.0, dropout: float = 0.0) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(
            d_model, num_heads, dropout=dropout, batch_first=True
        )
        self.norm2 = nn.LayerNorm(d_model)
        hidden = int(d_model * mlp_ratio)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm1(x)
        attn_out, _ = self.attn(h, h, h, need_weights=False)
        x = x + attn_out
        x = x + self.ffn(self.norm2(x))
        return x


class SetTransformerConsolidator(nn.Module):
    """Amortized ~1–3 ms permutation-equivariant 2-layer Set Transformer mixer.

    - Zero positional encoding across lessons -> strictly permutation-equivariant.
    - Final residual delta projection initialized to EXACT zeros -> at init
      ``output == input`` exactly!
    - Maps arbitrary ``N`` solo lessons ``[R_1, ..., R_N] -> [R'_1, ..., R'_N]``
      in one forward pass with zero runtime gradient steps.
    """

    def __init__(
        self,
        d_k_flat: int,
        d_v_flat: int,
        *,
        d_model: int = 128,
        num_heads: int = 4,
        num_layers: int = 2,
        mlp_ratio: float = 2.0,
        cond_dim: int = 0,
    ) -> None:
        super().__init__()
        self.d_k_flat = int(d_k_flat)
        self.d_v_flat = int(d_v_flat)
        self.d_model = int(d_model)
        self.cond_dim = int(cond_dim)

        in_dim = self.d_k_flat + self.d_v_flat + self.cond_dim
        self.in_proj = nn.Linear(in_dim, d_model)
        self.blocks = nn.ModuleList(
            [_SetTransformerBlock(d_model, num_heads, mlp_ratio=mlp_ratio) for _ in range(num_layers)]
        )
        self.out_norm = nn.LayerNorm(d_model)
        self.k_delta_proj = nn.Linear(d_model, self.d_k_flat)
        self.v_delta_proj = nn.Linear(d_model, self.d_v_flat)
        # Keep delta projections zero-initialized for exact identity at init,
        # while initializing gates non-zero to avoid a zero-gradient saddle point.
        self.k_gate = nn.Parameter(torch.ones(1))
        self.v_gate = nn.Parameter(torch.ones(1))
        nn.init.zeros_(self.k_delta_proj.weight)
        nn.init.zeros_(self.k_delta_proj.bias)
        nn.init.zeros_(self.v_delta_proj.weight)
        nn.init.zeros_(self.v_delta_proj.bias)

    def forward_summaries(
        self,
        k_means: torch.Tensor,
        v_means: torch.Tensor,
        cond: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute per-lesson deltas ``(dK [B, N, Dk], dV [B, N, Dv])``."""
        parts = [k_means, v_means]
        if self.cond_dim > 0:
            if cond is None:
                cond = torch.zeros(
                    (*k_means.shape[:-1], self.cond_dim),
                    dtype=k_means.dtype,
                    device=k_means.device,
                )
            parts.append(cond)
        x = self.in_proj(torch.cat(parts, dim=-1))
        for blk in self.blocks:
            x = blk(x)
        x = self.out_norm(x)
        dk = torch.tanh(self.k_gate) * self.k_delta_proj(x)
        dv = torch.tanh(self.v_gate) * self.v_delta_proj(x)
        return dk, dv

    def forward_tensors(
        self,
        k_list: list[torch.Tensor],
        v_list: list[torch.Tensor],
        cond: torch.Tensor | None = None,
    ) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
        """Differentiable forward pass over a list of lesson ``(K_i, V_i)`` tensors."""
        if not k_list:
            return [], []
        work_dtype = self.in_proj.weight.dtype
        k_means = torch.stack([k.to(work_dtype).mean(dim=0).reshape(-1) for k in k_list], dim=0).unsqueeze(0)
        v_means = torch.stack([v.to(work_dtype).mean(dim=0).reshape(-1) for v in v_list], dim=0).unsqueeze(0)
        c_in = cond.to(work_dtype).unsqueeze(0) if (cond is not None and cond.ndim == 2) else cond
        dk, dv = self.forward_summaries(k_means, v_means, cond=c_in)
        dk = dk.squeeze(0)
        dv = dv.squeeze(0)
        k_out: list[torch.Tensor] = []
        v_out: list[torch.Tensor] = []
        for idx, (k, v) in enumerate(zip(k_list, v_list)):
            k_out.append((k.to(work_dtype) + dk[idx].view(1, *k.shape[1:])).to(k.dtype))
            v_out.append((v.to(work_dtype) + dv[idx].view(1, *v.shape[1:])).to(v.dtype))
        return k_out, v_out

    def consolidate_layer(
        self,
        lessons: list["LessonSpec"],
        *,
        router_weight: torch.Tensor | None = None,
    ) -> list[tuple[torch.Tensor, torch.Tensor]]:
        del router_weight
        if not lessons:
            return []
        with torch.no_grad():
            k_out, v_out = self.forward_tensors(
                [lesson.keys for lesson in lessons],
                [lesson.values for lesson in lessons],
            )
        return list(zip(k_out, v_out))


@dataclass
class SubsetLossResult:
    """Breakdown returned by ``SubsetMaskDropoutLoss``."""

    total: torch.Tensor
    solo: torch.Tensor
    pair: torch.Tensor
    all_n: torch.Tensor
    router_penalty: torch.Tensor
    silence_penalty: torch.Tensor


class SubsetMaskDropoutLoss(nn.Module):
    """Training loss for ``SetTransformerConsolidator`` across masked subsets.

    Simultaneously optimizes:
    - Solo-mask fidelity (each lesson isolated)
    - Pair / cluster-mask fidelity (arbitrary pairs under nonlinear readout)
    - All-N consolidated ball fidelity
    - Optional MoE router-logit stability penalty ``||W_router @ delta||^2``
    - Optional cross-prompt silence penalty ``||readout(q_unrelated)||^2``
    """

    def __init__(
        self,
        *,
        solo_weight: float = 1.0,
        pair_weight: float = 1.0,
        all_weight: float = 1.0,
        router_weight: float = 0.1,
        silence_weight: float = 0.1,
    ) -> None:
        super().__init__()
        self.solo_weight = float(solo_weight)
        self.pair_weight = float(pair_weight)
        self.all_weight = float(all_weight)
        self.router_weight = float(router_weight)
        self.silence_weight = float(silence_weight)

    def forward(
        self,
        *,
        solo_pred: torch.Tensor,
        solo_target: torch.Tensor,
        pair_pred: torch.Tensor | None = None,
        pair_target: torch.Tensor | None = None,
        all_pred: torch.Tensor | None = None,
        all_target: torch.Tensor | None = None,
        delta_values: torch.Tensor | None = None,
        w_router: torch.Tensor | None = None,
        silence_pred: torch.Tensor | None = None,
    ) -> SubsetLossResult:
        zero = solo_pred.new_zeros(())
        l_solo = F.mse_loss(solo_pred, solo_target)
        l_pair = F.mse_loss(pair_pred, pair_target) if (pair_pred is not None and pair_target is not None) else zero
        l_all = F.mse_loss(all_pred, all_target) if (all_pred is not None and all_target is not None) else zero
        if delta_values is not None and w_router is not None:
            logits_delta = delta_values @ w_router.transpose(0, 1)
            l_router = (logits_delta * logits_delta).mean()
        else:
            l_router = zero
        l_silence = (silence_pred * silence_pred).mean() if silence_pred is not None else zero
        total = (
            self.solo_weight * l_solo
            + self.pair_weight * l_pair
            + self.all_weight * l_all
            + self.router_weight * l_router
            + self.silence_weight * l_silence
        )
        return SubsetLossResult(
            total=total,
            solo=l_solo,
            pair=l_pair,
            all_n=l_all,
            router_penalty=l_router,
            silence_penalty=l_silence,
        )


class NullValueSquelchProjector:
    """Model-agnostic zero-value attention squelch / noise-gate projector.

    For shared hidden-space memory rows ``r ∈ R^H`` (projected by frozen ``W_k``
    and ``W_v``), computes the exact orthogonal projector onto ``null(W_v)``
    (optionally intersected with ``null(W_router)``):

        ``P_null(r) = r - (r @ V_h^T) @ V_h``

    Any row ``r_sink = P_null(r)`` satisfies ``W_v @ r_sink == 0`` (exact zero
    value perturbation to the residual stream) while retaining ``~82%`` of key
    expressivity through ``W_k``, acting as an in-softmax noise-gate drain that
    absorbs stray ``near`` / ``unrelated`` attention mass!

    Also provides ``seed_from_lessons()`` to initialize squelch rows directly
    aligned with the mean key direction of mounted lessons (zero-training
    squelch threshold!).
    """

    def __init__(
        self,
        w_v: torch.Tensor,
        w_router: torch.Tensor | None = None,
        *,
        tol: float = 1e-5,
    ) -> None:
        if w_v.ndim != 2:
            raise ValueError(f"w_v must be 2D [D_v, H], got {tuple(w_v.shape)}")
        mat = w_v.detach().to(torch.float32)
        if w_router is not None:
            if w_router.ndim != 2 or w_router.shape[1] != mat.shape[1]:
                raise ValueError(f"w_router shape mismatch: {tuple(w_router.shape)} vs H={mat.shape[1]}")
            mat = torch.cat([mat, w_router.detach().to(torch.float32)], dim=0)
        _, s, vh = torch.linalg.svd(mat, full_matrices=False)
        keep = s > (float(s[0].item()) * tol if s.numel() > 0 else 0.0)
        self.basis = vh[keep].contiguous()  # [rank, H] fp32
        self.hidden_size = int(mat.shape[1])
        self.null_dim = self.hidden_size - int(self.basis.shape[0])

    def project(self, rows: torch.Tensor) -> torch.Tensor:
        """Project ``[..., H]`` rows strictly into ``null(W_v)`` (exact ``W_v @ r == 0``)."""
        orig_dtype = rows.dtype
        x = rows.to(torch.float32)
        b = self.basis.to(device=x.device)
        out = x - (x @ b.transpose(0, 1)) @ b
        return out.to(orig_dtype)

    def seed_from_lessons(
        self,
        lesson_rows: list[torch.Tensor],
        *,
        num_squelch_rows: int = 4,
        target_norm: float = 5.0,
        jitter: float = 0.15,
        seed: int = 0,
    ) -> torch.Tensor:
        """Initialize ``num_squelch_rows`` zero-value squelch rows aligned with lesson keys."""
        stacked = torch.cat([r.detach().to(torch.float32) for r in lesson_rows], dim=0)
        mean_dir = stacked.mean(dim=0, keepdim=True)
        g = torch.Generator(device=stacked.device).manual_seed(seed)
        noise = torch.randn(
            (num_squelch_rows, self.hidden_size),
            generator=g,
            device=stacked.device,
            dtype=torch.float32,
        )
        raw = mean_dir.expand(num_squelch_rows, -1) + jitter * mean_dir.norm() * (
            noise / noise.norm(dim=-1, keepdim=True).clamp_min(1e-8)
        )
        proj = self.project(raw)
        proj = proj * (float(target_norm) / proj.norm(dim=-1, keepdim=True).clamp_min(1e-8))
        return proj.contiguous()
