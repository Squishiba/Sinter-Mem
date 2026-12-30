# SPDX-License-Identifier: Apache-2.0
"""Model-agnostic canonical latent bridge & versioned weight-pad snapshots.

Foundation for Stage 0+ of the persistent neural weight-pad architecture:
- ``CanonicalSpec``: pins canonical multi-slot space ``Z in R^{S x d_z}``.
- ``deterministic_slot_pool``: zero-parameter order-preserving multi-slot
  pooling (slot 0 = global mean, slots 1..S-1 = soft Gaussian span windows)
  for frozen universal encoders (Arm Z1).
- ``HostBridgeIn``: Perceiver cross-attention encoder mapping host Peak-1
  hidden states ``[B, T, D_host]`` into canonical slots ``[B, S, d_z]``.
- ``HostBridgeOut``: Perceiver cross-attention hypernetwork (generalizing
  ``LessonWriterHead``) mapping canonical slots ``[B, S, d_z]`` into
  host-native Layer-L Sinter residual memory rows ``[B, R, D_host]`` with
  calibrated soft norm cap and optional learnable ``row_gain_bias``.
- ``DifferentiableSinterInjector``: context manager attaching live
  differentiable ``(k_mem, v_mem, row_bias)`` at Layer L via Sinter's
  exact SDPA hook while keeping layers ``0..L-1`` frozen and zero-grad.
- ``VersionedPadCheckpointStore``: atomic, SHA-256 verified snapshot and
  rollback store for evolving weight-pad / bridge states.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import time
from typing import Any, Sequence

import torch
from torch import nn
from torch.nn import functional as F

from .adapters.hf_transformers import (
    _TLS,
    _acquire_sdpa_patch,
    _discover_layer_attn,
    _get_input_norm,
    _get_layer_types,
    _release_sdpa_patch,
    _resolve_fallback_proj_attn,
    discover_hf_layers,
    project_residual_rows_for_hf_layer,
)

BRIDGE_FORMAT = "sinter-canonical-bridge/v1"
SNAPSHOT_FORMAT = "sinter-pad-snapshot/v1"


@dataclass(frozen=True)
class CanonicalSpec:
    """Pins the shared model-agnostic canonical latent interface Z."""

    num_slots: int = 8
    canonical_dim: int = 384
    anchor_kind: str = "z1_encoder"  # "z1_encoder" | "z2_midlayer"
    anchor_id: str = "sentence-transformers/all-MiniLM-L6-v2"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def deterministic_slot_pool(
    token_hidden: torch.Tensor,
    attention_mask: torch.Tensor | None = None,
    *,
    num_slots: int = 8,
    sigma: float = 0.20,
    normalize: bool = True,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Zero-parameter order-preserving pooling ``[B, T, D] -> [B, S, D]``.

    Slot 0 is the masked mean over all tokens (global summary).
    Slots ``1..S-1`` are soft Gaussian positional pools centered evenly across
    ``[0, 1]`` along each example's valid token span so sequential structure
    (e.g. trigger condition vs. required action) is preserved without any
    learned parameters.
    """
    squeeze = False
    x = token_hidden
    if x.ndim == 2:
        x = x.unsqueeze(0)
        squeeze = True
    if x.ndim != 3:
        raise ValueError(f"Expected 2D or 3D token_hidden, got shape {tuple(x.shape)}")
    b, t_len, d = x.shape
    if num_slots <= 0:
        raise ValueError("num_slots must be positive")
    if t_len <= 0:
        raise ValueError("token_hidden sequence length must be >= 1")

    if attention_mask is None:
        mask = torch.ones((b, t_len), dtype=torch.bool, device=x.device)
    else:
        mask = attention_mask
        if mask.ndim == 1:
            mask = mask.unsqueeze(0)
        mask = mask.to(dtype=torch.bool, device=x.device)

    xf = x.float()
    mf = mask.float()
    lengths = mf.sum(dim=-1).clamp_min(1.0)  # [B]

    # Slot 0: global masked mean
    global_mean = (xf * mf.unsqueeze(-1)).sum(dim=1, keepdim=True) / lengths.view(b, 1, 1)
    if num_slots == 1:
        out = global_mean
    else:
        # Normalized position in [0, 1] over each sequence's valid span
        pos = torch.arange(t_len, device=x.device, dtype=torch.float32).unsqueeze(0).expand(b, -1)
        denom = (lengths - 1.0).clamp_min(1.0).unsqueeze(-1)
        rel_pos = (pos / denom).clamp(0.0, 1.0)  # [B, T]

        k_span = num_slots - 1
        centers = (
            torch.linspace(0.0, 1.0, steps=k_span, device=x.device, dtype=torch.float32)
            if k_span > 1
            else torch.tensor([0.5], device=x.device, dtype=torch.float32)
        )  # [K]
        # Log-weights [B, K, T]
        diff = rel_pos.unsqueeze(1) - centers.view(1, k_span, 1)
        logits = -(diff * diff) / (2.0 * float(sigma) * float(sigma))
        logits = logits.masked_fill(~mask.unsqueeze(1), -1e9)
        weights = torch.softmax(logits, dim=-1)  # [B, K, T]
        span_slots = torch.matmul(weights, xf)  # [B, K, D]
        out = torch.cat((global_mean, span_slots), dim=1)  # [B, S, D]

    if normalize:
        out = out / out.norm(dim=-1, keepdim=True).clamp_min(eps)
    out = out.to(dtype=x.dtype)
    return out.squeeze(0) if squeeze else out


def _safe_cross_attn(
    q_proj: nn.Linear,
    k_proj: nn.Linear,
    v_proj: nn.Linear,
    o_proj: nn.Linear,
    q: torch.Tensor,
    kv: torch.Tensor,
    num_heads: int,
    key_padding_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """ROCm/CUDA/CPU-safe explicit FP32 multi-head cross-attention (zero masked-SDPA NaN)."""
    b, l_q, d = q.shape
    l_k = int(kv.shape[1])
    hd = d // num_heads
    qh = q_proj(q).view(b, l_q, num_heads, hd).transpose(1, 2)
    kh = k_proj(kv).view(b, l_k, num_heads, hd).transpose(1, 2)
    vh = v_proj(kv).view(b, l_k, num_heads, hd).transpose(1, 2)
    scores = torch.matmul(qh, kh.transpose(-1, -2)) * (hd ** -0.5)
    if key_padding_mask is not None:
        # key_padding_mask: [B, L_k], True where padded/ignored
        scores = scores.masked_fill(key_padding_mask.view(b, 1, 1, l_k), -1e9)
    attn = torch.softmax(scores, dim=-1)
    out = torch.matmul(attn, vh).transpose(1, 2).contiguous().view(b, l_q, d)
    return o_proj(out)


class _PerceiverBlock(nn.Module):
    """Single ROCm-safe cross-attention + Pre-LN FFN block with dropout."""

    def __init__(self, latent_dim: int, num_heads: int, ffn_mult: float = 2.0, dropout: float = 0.0) -> None:
        super().__init__()
        self.num_heads = int(num_heads)
        self.q_norm = nn.LayerNorm(latent_dim)
        self.attn_q = nn.Linear(latent_dim, latent_dim, bias=False)
        self.attn_k = nn.Linear(latent_dim, latent_dim, bias=False)
        self.attn_v = nn.Linear(latent_dim, latent_dim, bias=False)
        self.attn_o = nn.Linear(latent_dim, latent_dim, bias=False)
        self.attn_drop = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()

        ffn_h = max(latent_dim, int(round(latent_dim * float(ffn_mult))))
        self.ffn_norm = nn.LayerNorm(latent_dim)
        self.ffn = nn.Sequential(
            nn.Linear(latent_dim, ffn_h),
            nn.GELU(),
            nn.Dropout(dropout) if dropout > 0.0 else nn.Identity(),
            nn.Linear(ffn_h, latent_dim),
            nn.Dropout(dropout) if dropout > 0.0 else nn.Identity(),
        )

    def forward(
        self,
        q: torch.Tensor,
        kv: torch.Tensor,
        key_padding_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        attn_out = _safe_cross_attn(
            self.attn_q, self.attn_k, self.attn_v, self.attn_o,
            self.q_norm(q), kv, self.num_heads, key_padding_mask=key_padding_mask,
        )
        h = q + self.attn_drop(attn_out)
        h = h + self.ffn(self.ffn_norm(h))
        return h


class HostBridgeIn(nn.Module):
    """Perceiver encoder mapping host Peak-1 hidden states ``[B, T, D_host] -> [B, S, d_z]``."""

    def __init__(
        self,
        host_dim: int,
        canonical_dim: int = 384,
        *,
        num_slots: int = 8,
        latent_dim: int = 512,
        num_heads: int = 8,
        num_layers: int = 1,
        ffn_mult: float = 2.0,
        dropout: float = 0.0,
        normalize_output: bool = True,
    ) -> None:
        super().__init__()
        if latent_dim % num_heads != 0:
            raise ValueError(f"latent_dim ({latent_dim}) must be divisible by num_heads ({num_heads})")
        self.host_dim = int(host_dim)
        self.canonical_dim = int(canonical_dim)
        self.num_slots = int(num_slots)
        self.latent_dim = int(latent_dim)
        self.num_heads = int(num_heads)
        self.num_layers = int(num_layers)
        self.normalize_output = bool(normalize_output)

        self.in_norm = nn.LayerNorm(self.host_dim)
        self.kv_proj = nn.Linear(self.host_dim, self.latent_dim, bias=False)
        self.kv_norm = nn.LayerNorm(self.latent_dim)

        self.slot_queries = nn.Parameter(torch.randn(1, self.num_slots, self.latent_dim) * 0.02)
        self.blocks = nn.ModuleList(
            [_PerceiverBlock(self.latent_dim, self.num_heads, ffn_mult=ffn_mult, dropout=dropout) for _ in range(self.num_layers)]
        )
        self.out_norm = nn.LayerNorm(self.latent_dim)
        self.out_proj = nn.Linear(self.latent_dim, self.canonical_dim, bias=False)

    def forward(
        self,
        host_hidden: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        squeeze = False
        x = host_hidden
        if x.ndim == 2:
            x = x.unsqueeze(0)
            squeeze = True
        b = int(x.shape[0])
        kv = self.kv_norm(self.kv_proj(self.in_norm(x.float())))
        h = self.slot_queries.expand(b, -1, -1)

        key_padding_mask = None
        if attention_mask is not None:
            m = attention_mask.unsqueeze(0) if attention_mask.ndim == 1 else attention_mask
            key_padding_mask = ~m.to(dtype=torch.bool, device=x.device)

        for blk in self.blocks:
            h = blk(h, kv, key_padding_mask=key_padding_mask)
        z = self.out_proj(self.out_norm(h))
        if self.normalize_output:
            z = F.normalize(z, p=2, dim=-1, eps=1e-6)
        return z.squeeze(0) if squeeze else z


class HostBridgeOut(nn.Module):
    """Perceiver decoder mapping canonical slots ``[B, S, d_z]`` -> Sinter Layer-L rows ``[B, R, D_host]``.

    Directly generalizes Sinter's ``LessonWriterHead`` so any frozen host LLM
    can read from a model-agnostic canonical space Z via Layer-L LSE merge.
    """

    def __init__(
        self,
        canonical_dim: int,
        host_dim: int,
        *,
        num_rows: int = 8,
        latent_dim: int = 512,
        num_heads: int = 8,
        num_layers: int = 1,
        ffn_mult: float = 2.0,
        dropout: float = 0.0,
        max_row_norm: float = 12.0,
        soft_norm_cap: bool = True,
        init_row_gain: float = 0.0,
        learnable_row_gain: bool = True,
    ) -> None:
        super().__init__()
        if latent_dim % num_heads != 0:
            raise ValueError(f"latent_dim ({latent_dim}) must be divisible by num_heads ({num_heads})")
        self.canonical_dim = int(canonical_dim)
        self.host_dim = int(host_dim)
        self.num_rows = int(num_rows)
        self.latent_dim = int(latent_dim)
        self.num_heads = int(num_heads)
        self.num_layers = int(num_layers)
        self.max_row_norm = float(max_row_norm)
        self.soft_norm_cap = bool(soft_norm_cap)

        self.in_norm = nn.LayerNorm(self.canonical_dim)
        self.kv_proj = nn.Linear(self.canonical_dim, self.latent_dim, bias=False)
        self.kv_norm = nn.LayerNorm(self.latent_dim)

        self.row_queries = nn.Parameter(torch.randn(1, self.num_rows, self.latent_dim) * 0.02)
        self.blocks = nn.ModuleList(
            [_PerceiverBlock(self.latent_dim, self.num_heads, ffn_mult=ffn_mult, dropout=dropout) for _ in range(self.num_layers)]
        )
        self.out_norm = nn.LayerNorm(self.latent_dim)
        self.out_proj = nn.Linear(self.latent_dim, self.host_dim, bias=False)
        nn.init.normal_(self.out_proj.weight, std=0.02)

        gain_tensor = torch.full((self.num_rows,), float(init_row_gain), dtype=torch.float32)
        if learnable_row_gain:
            self.row_gain = nn.Parameter(gain_tensor)
        else:
            self.register_buffer("row_gain", gain_tensor)

    def _apply_norm_cap(self, rows: torch.Tensor) -> torch.Tensor:
        rn = rows.norm(dim=-1, keepdim=True).clamp_min(1e-12)
        cap = self.max_row_norm
        if self.soft_norm_cap:
            scale = (cap * torch.tanh(rn / cap)) / rn
        else:
            scale = torch.clamp(cap / rn, max=1.0)
        return rows * scale

    def forward(self, z_slots: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return ``(memory_rows [B, R, D_host] or [R, D_host], row_gain [R])``."""
        squeeze = False
        z = z_slots
        if z.ndim == 2:
            z = z.unsqueeze(0)
            squeeze = True
        b = int(z.shape[0])
        kv = self.kv_norm(self.kv_proj(self.in_norm(z.float())))
        h = self.row_queries.expand(b, -1, -1)
        for blk in self.blocks:
            h = blk(h, kv, key_padding_mask=None)
        raw_rows = self.out_proj(self.out_norm(h)) * (0.25 * self.max_row_norm)
        rows = self._apply_norm_cap(raw_rows)
        if squeeze:
            rows = rows.squeeze(0)
        return rows, self.row_gain


class MultiLayerHostBridgeOut(nn.Module):
    """Multi-depth Perceiver decoder emitting calibrated Sinter KV rows for K host layers.

    Spreads the memory payload across K depths (e.g. 35%, 50%, 65%) with a
    shared latent trunk + per-layer output projections and layer-calibrated
    norm caps, maximizing bandwidth while minimizing per-layer distortion.
    """

    def __init__(
        self,
        canonical_dim: int,
        host_dim: int,
        layer_ids: Sequence[int],
        max_row_norms: Sequence[float],
        *,
        rows_per_layer: int = 8,
        latent_dim: int = 512,
        num_heads: int = 8,
        num_layers: int = 2,
        ffn_mult: float = 2.0,
        dropout: float = 0.1,
        soft_norm_cap: bool = True,
        init_row_gain: float = 0.0,
    ) -> None:
        super().__init__()
        if len(layer_ids) == 0 or len(layer_ids) != len(max_row_norms):
            raise ValueError("layer_ids and max_row_norms must be non-empty and same length")
        self.canonical_dim = int(canonical_dim)
        self.host_dim = int(host_dim)
        self.layer_ids = [int(x) for x in layer_ids]
        self.max_row_norms = [float(x) for x in max_row_norms]
        self.rows_per_layer = int(rows_per_layer)
        self.latent_dim = int(latent_dim)
        self.soft_norm_cap = bool(soft_norm_cap)
        n_sites = len(self.layer_ids)

        self.in_norm = nn.LayerNorm(self.canonical_dim)
        self.kv_proj = nn.Linear(self.canonical_dim, self.latent_dim, bias=False)
        self.kv_norm = nn.LayerNorm(self.latent_dim)

        # Joint queries across all K layers so depths can coordinate cleanly!
        self.row_queries = nn.Parameter(
            torch.randn(1, n_sites * self.rows_per_layer, self.latent_dim) * 0.02
        )
        self.blocks = nn.ModuleList(
            [_PerceiverBlock(self.latent_dim, int(num_heads), ffn_mult=ffn_mult, dropout=dropout) for _ in range(int(num_layers))]
        )
        self.out_norms = nn.ModuleList([nn.LayerNorm(self.latent_dim) for _ in range(n_sites)])
        self.out_projs = nn.ModuleList([nn.Linear(self.latent_dim, self.host_dim, bias=False) for _ in range(n_sites)])
        for proj in self.out_projs:
            nn.init.normal_(proj.weight, std=0.02)
        self.row_gains = nn.ParameterList(
            [nn.Parameter(torch.full((self.rows_per_layer,), float(init_row_gain), dtype=torch.float32)) for _ in range(n_sites)]
        )

    def _cap(self, rows: torch.Tensor, cap: float) -> torch.Tensor:
        rn = rows.norm(dim=-1, keepdim=True).clamp_min(1e-12)
        if self.soft_norm_cap:
            scale = (cap * torch.tanh(rn / cap)) / rn
        else:
            scale = torch.clamp(cap / rn, max=1.0)
        return rows * scale

    def forward(self, z_slots: torch.Tensor) -> dict[int, tuple[torch.Tensor, torch.Tensor]]:
        """Return ``{layer_id: (rows [R, D_host], row_gain [R])}``."""
        squeeze = False
        z = z_slots
        if z.ndim == 2:
            z = z.unsqueeze(0)
            squeeze = True
        b = int(z.shape[0])
        kv = self.kv_norm(self.kv_proj(self.in_norm(z.float())))
        h = self.row_queries.expand(b, -1, -1)
        for blk in self.blocks:
            h = blk(h, kv, key_padding_mask=None)

        out: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        r = self.rows_per_layer
        for si, lid in enumerate(self.layer_ids):
            hs = h[:, si * r : (si + 1) * r, :]
            cap = self.max_row_norms[si]
            raw = self.out_projs[si](self.out_norms[si](hs)) * (0.20 * cap)
            rows = self._cap(raw, cap)
            if squeeze:
                rows = rows.squeeze(0)
            out[lid] = (rows, self.row_gains[si])
        return out


class MultiLayerDifferentiableSinterInjector:
    """Attach live differentiable Sinter injection across multiple host layers simultaneously."""

    def __init__(
        self,
        model: nn.Module,
        layer_ids: Sequence[int],
        *,
        injection_mode: str = "sdpa_prepend",
    ) -> None:
        self.layer_ids = [int(x) for x in layer_ids]
        self._injectors = {
            lid: DifferentiableSinterInjector(model, lid, injection_mode=injection_mode)
            for lid in self.layer_ids
        }

    def attach(self) -> "MultiLayerDifferentiableSinterInjector":
        for inj in self._injectors.values():
            inj.attach()
        return self

    def detach(self) -> None:
        for inj in self._injectors.values():
            inj.detach()

    def set_memories(
        self,
        layer_map: dict[int, tuple[torch.Tensor, torch.Tensor]] | None,
        *,
        gain_offset: float = 0.0,
    ) -> None:
        if layer_map is None:
            self.clear_memories()
            return
        for lid, inj in self._injectors.items():
            if lid in layer_map:
                rows, gain = layer_map[lid]
                inj.set_memory(rows, gain, gain_offset=gain_offset)
            else:
                inj.clear_memory()

    def clear_memories(self) -> None:
        for inj in self._injectors.values():
            inj.clear_memory()

    def __enter__(self) -> "MultiLayerDifferentiableSinterInjector":
        return self.attach()

    def __exit__(self, *exc: Any) -> None:
        self.detach()


class DifferentiableSinterInjector:
    """Attach live differentiable Sinter memory rows to a frozen HF layer.

    When active inside ``with injector.inject(rows, row_gain): ...``, gradients
    flow cleanly from the model output back through ``layers[layer_id..N-1]``
    into ``rows`` and ``row_gain``, while ``layers[0..layer_id-1]`` stay
    zero-grad. When not inside ``inject(...)``, the model is bit-for-bit
    untouched.
    """

    def __init__(
        self,
        model: nn.Module,
        layer_id: int,
        *,
        injection_mode: str = "sdpa_prepend",
    ) -> None:
        if injection_mode not in ("sdpa_prepend", "lse_merge"):
            raise ValueError(f"Unsupported injection_mode={injection_mode!r}")
        self.model = model
        self.layers = discover_hf_layers(model)
        self.layer_id = int(layer_id)
        if not (0 <= self.layer_id < len(self.layers)):
            raise ValueError(f"layer_id={self.layer_id} out of range [0, {len(self.layers)})")
        self.injection_mode = injection_mode
        self.layer = self.layers[self.layer_id]
        self.attn_mod = _discover_layer_attn(self.layer)
        self.in_norm = _get_input_norm(self.layer)
        self.layer_types = _get_layer_types(model)
        self.layer_type = (
            self.layer_types[self.layer_id]
            if (self.layer_types is not None and self.layer_id < len(self.layer_types))
            else None
        )
        self.fallback_attn = (
            _resolve_fallback_proj_attn(self.layers, self.layer_id, self.layer_types)
            if getattr(self.attn_mod, "k_proj", None) is None
            else None
        )
        self.model_cfg = getattr(model, "config", None)
        first_p = next(self.attn_mod.parameters(), None)
        self.target_dtype = first_p.dtype if first_p is not None else torch.float32
        self.target_device = first_p.device if first_p is not None else torch.device("cpu")

        self._active_state: dict[str, Any] | None = None
        self._hooks: list[Any] = []
        self._attached = False

    def attach(self) -> "DifferentiableSinterInjector":
        if self._attached:
            return self
        _acquire_sdpa_patch()

        def _pre(_mod: nn.Module, _args: tuple[Any, ...]) -> None:
            _TLS.active = self._active_state

        def _post(_mod: nn.Module, _args: tuple[Any, ...], _out: Any) -> None:
            _TLS.active = None

        self._hooks.append(self.attn_mod.register_forward_pre_hook(_pre))
        self._hooks.append(self.attn_mod.register_forward_hook(_post))
        self._attached = True
        return self

    def detach(self) -> None:
        if not self._attached:
            return
        self._active_state = None
        _TLS.active = None
        for h in self._hooks:
            h.remove()
        self._hooks.clear()
        _release_sdpa_patch()
        self._attached = False

    def project_rows(self, residual_rows: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Differentiably project ``[R, D_host]`` or ``[B, R, D_host]`` through Layer-L norm & K/V proj."""
        is_batched = residual_rows.ndim == 3
        if is_batched:
            b, r, d = residual_rows.shape
            flat = residual_rows.reshape(b * r, d)
        else:
            flat = residual_rows
        rows_cast = flat.to(dtype=self.target_dtype, device=self.target_device)
        normed = self.in_norm(rows_cast) if self.in_norm is not None else rows_cast
        km, vm = project_residual_rows_for_hf_layer(
            self.attn_mod,
            normed,
            model_config=self.model_cfg,
            fallback_proj_attn=self.fallback_attn,
            layer_idx=self.layer_id,
            layer_type=self.layer_type,
        )
        if is_batched:
            km = km.view(b, r, km.shape[1], km.shape[2])
            vm = vm.view(b, r, vm.shape[1], vm.shape[2])
        return km, vm

    def set_memory(
        self,
        residual_rows: torch.Tensor | None,
        row_gain: torch.Tensor | None = None,
        *,
        gain_offset: float = 0.0,
    ) -> None:
        """Set live differentiable memory state (or ``None`` to disable)."""
        if residual_rows is None:
            self._active_state = None
            return
        km, vm = self.project_rows(residual_rows)
        r = int(km.shape[1]) if km.ndim == 4 else int(km.shape[0])
        if row_gain is None:
            rb = torch.full((r,), float(gain_offset), dtype=torch.float32, device=km.device)
        else:
            rb = row_gain.to(dtype=torch.float32, device=km.device) + float(gain_offset)
        self._active_state = {
            "enabled": True,
            "mode": self.injection_mode,
            "k_mem": km,
            "v_mem": vm,
            "row_bias": rb,
        }

    def clear_memory(self) -> None:
        self._active_state = None
        _TLS.active = None

    def __enter__(self) -> "DifferentiableSinterInjector":
        return self.attach()

    def __exit__(self, *exc: Any) -> None:
        self.detach()


def capture_layer_hidden(
    model: nn.Module,
    layer_id: int,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Capture pre-layer hidden states ``[B, T, D]`` entering ``layers[layer_id]``."""
    layers = discover_hf_layers(model)
    if not (0 <= layer_id < len(layers)):
        raise ValueError(f"layer_id={layer_id} out of bounds for {len(layers)} layers")
    captured: list[torch.Tensor] = []

    def _hook(_mod: nn.Module, args: tuple[Any, ...], kwargs: dict[str, Any]) -> None:
        h = args[0] if args else kwargs.get("hidden_states")
        if isinstance(h, torch.Tensor):
            captured.append(h.detach())

    handle = layers[layer_id].register_forward_pre_hook(_hook, with_kwargs=True)
    try:
        with torch.no_grad():
            kwargs: dict[str, Any] = {"use_cache": False}
            if attention_mask is not None:
                kwargs["attention_mask"] = attention_mask
            try:
                _ = model(input_ids, **kwargs)
            except TypeError:
                _ = model(input_ids)
    finally:
        handle.remove()
    if not captured:
        raise RuntimeError(f"Failed to capture hidden states at layer {layer_id}")
    return captured[-1]


# ---------------------------------------------------------------------------
# Versioned atomic checkpoint & rollback store for M_theta / bridge weights
# ---------------------------------------------------------------------------


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


@dataclass(frozen=True)
class SnapshotRecord:
    version: int
    snapshot_id: str
    filename: str
    sha256: str
    created_at: float
    tag: str
    parent_version: int | None
    metrics: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class VersionedPadCheckpointStore:
    """Atomic, SHA-256 checksummed versioned snapshot store with rollback.

    Every update to a persistent weight-pad (or bridge) can be committed as an
    immutable versioned snapshot. Rolling back creates a new active pointer
    (without destroying history) so a destabilizing online update can never
    permanently corrupt a long-lived pad.
    """

    def __init__(self, root_dir: str | os.PathLike[str]) -> None:
        self.root = Path(root_dir)
        self.root.mkdir(parents=True, exist_ok=True)
        self.manifest_path = self.root / "manifest.json"
        if not self.manifest_path.exists():
            self._write_manifest({"format": SNAPSHOT_FORMAT, "active_version": None, "snapshots": []})

    def _read_manifest(self) -> dict[str, Any]:
        with self.manifest_path.open("r", encoding="utf-8") as f:
            return json.load(f)

    def _write_manifest(self, data: dict[str, Any]) -> None:
        tmp = self.manifest_path.with_suffix(".json.tmp")
        with tmp.open("w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, sort_keys=True)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, self.manifest_path)

    def save_snapshot(
        self,
        payload: dict[str, Any],
        *,
        tag: str = "checkpoint",
        metrics: dict[str, Any] | None = None,
    ) -> SnapshotRecord:
        manifest = self._read_manifest()
        snaps: list[dict[str, Any]] = manifest.get("snapshots", [])
        next_ver = (max((int(s["version"]) for s in snaps), default=0)) + 1
        parent = manifest.get("active_version")
        safe_tag = "".join(c if (c.isalnum() or c in "-_") else "_" for c in tag)[:40] or "snap"
        snap_id = f"v{next_ver:04d}_{safe_tag}"
        filename = f"{snap_id}.pt"
        dst = self.root / filename
        tmp = self.root / f".{filename}.tmp"

        torch.save(payload, tmp)
        with tmp.open("rb") as f:
            os.fsync(f.fileno())
        os.replace(tmp, dst)
        digest = _sha256_file(dst)

        rec = SnapshotRecord(
            version=next_ver,
            snapshot_id=snap_id,
            filename=filename,
            sha256=digest,
            created_at=time.time(),
            tag=tag,
            parent_version=parent,
            metrics=dict(metrics or {}),
        )
        snaps.append(asdict(rec))
        manifest["snapshots"] = snaps
        manifest["active_version"] = next_ver
        self._write_manifest(manifest)
        return rec

    def list_snapshots(self) -> list[SnapshotRecord]:
        manifest = self._read_manifest()
        return [SnapshotRecord(**s) for s in manifest.get("snapshots", [])]

    @property
    def active_version(self) -> int | None:
        return self._read_manifest().get("active_version")

    def load_snapshot(
        self,
        version: int | None = None,
        *,
        map_location: Any = "cpu",
        verify_sha256: bool = True,
    ) -> tuple[SnapshotRecord, dict[str, Any]]:
        manifest = self._read_manifest()
        target = manifest.get("active_version") if version is None else int(version)
        if target is None:
            raise FileNotFoundError("No snapshots available in store")
        match = next((s for s in manifest.get("snapshots", []) if int(s["version"]) == target), None)
        if match is None:
            raise KeyError(f"Snapshot version {target} not found")
        rec = SnapshotRecord(**match)
        path = self.root / rec.filename
        if not path.exists():
            raise FileNotFoundError(f"Snapshot file missing: {path}")
        if verify_sha256:
            actual = _sha256_file(path)
            if actual != rec.sha256:
                raise ValueError(
                    f"SHA-256 mismatch on {rec.filename}: expected {rec.sha256}, got {actual}"
                )
        payload = torch.load(path, map_location=map_location, weights_only=False)
        return rec, payload

    def rollback(self, target_version: int) -> SnapshotRecord:
        """Atomically move ``active_version`` back to an earlier verified snapshot."""
        rec, _ = self.load_snapshot(target_version, map_location="cpu", verify_sha256=True)
        manifest = self._read_manifest()
        manifest["active_version"] = rec.version
        self._write_manifest(manifest)
        return rec

    def prune_snapshots(
        self,
        *,
        keep_auto: int = 4,
        keep_total: int = 12,
        drop_auto_before_version: int | None = None,
        auto_tag_prefixes: tuple[str, ...] = (
            "auto_",
            "reheat_",
            "remember",
            "pin",
            "supersede",
            "fade_",
            "continuous",
        ),
    ) -> dict[str, int]:
        """Ring-buffer prune older snapshots (and matching window sidecars) while NEVER deleting ``active_version``.

        Preserves the latest ``keep_auto`` rolling auto-snapshots and manual/tagged
        checkpoints up to ``keep_total`` total snapshots on disk.
        """
        manifest = self._read_manifest()
        snaps: list[dict[str, Any]] = list(manifest.get("snapshots", []))
        if not snaps:
            return {"removed": 0, "freed_bytes": 0, "remaining": 0}

        active_ver = manifest.get("active_version")
        snaps.sort(key=lambda s: int(s["version"]))

        def _is_auto(rec_d: dict[str, Any]) -> bool:
            tag = str(rec_d.get("tag") or "")
            return any(tag.startswith(p) for p in auto_tag_prefixes)

        auto_snaps = [
            s
            for s in snaps
            if _is_auto(s)
            and (drop_auto_before_version is None or int(s["version"]) >= int(drop_auto_before_version))
        ]
        manual_snaps = [s for s in snaps if not _is_auto(s)]

        keep_versions: set[int] = set()
        if active_ver is not None:
            keep_versions.add(int(active_ver))
        for s in auto_snaps[-max(1, int(keep_auto)) :]:
            keep_versions.add(int(s["version"]))
        for s in manual_snaps:
            keep_versions.add(int(s["version"]))

        # Enforce hard upper bound keep_total (newest first, always preserving active_version)
        max_tot = max(1, int(keep_total))
        if len(keep_versions) > max_tot:
            ordered_keep = sorted(keep_versions)
            while len(ordered_keep) > max_tot:
                victim = next((v for v in ordered_keep if v != active_ver), None)
                if victim is None:
                    break
                ordered_keep.remove(victim)
            keep_versions = set(ordered_keep)

        kept: list[dict[str, Any]] = []
        removed = 0
        freed_bytes = 0
        for s in snaps:
            ver = int(s["version"])
            if ver in keep_versions:
                kept.append(s)
                continue
            removed += 1
            for cand in (
                self.root / str(s.get("filename") or ""),
                self.root / f"session_window_v{ver:04d}.json",
            ):
                try:
                    if cand.is_file():
                        freed_bytes += cand.stat().st_size
                        cand.unlink()
                except OSError:
                    pass

        if removed > 0:
            manifest["snapshots"] = kept
            self._write_manifest(manifest)
        return {"removed": removed, "freed_bytes": freed_bytes, "remaining": len(kept)}

    def total_disk_bytes(self) -> int:
        total = 0
        try:
            for p in self.root.iterdir():
                if p.is_file():
                    total += p.stat().st_size
        except OSError:
            pass
        return total
