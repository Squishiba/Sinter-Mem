# SPDX-License-Identifier: Apache-2.0
"""Zero-Dreaming Instant Lesson Writer (< 5 ms forward pass, zero runtime gradients).

Universal Perceiver-style cross-attention hypernetwork that maps a model's OWN
Layer-L contextualized hidden states of a 1-sentence lesson rule into BOTH:
1. ``memory_rows`` (``[num_rows, D]`` or ``[B, num_rows, D]``) — learned memory
   queries cross-attend over L2-normalized lesson tokens -> Pre-LN residual FFN
   -> output projection with smooth soft/hard norm cap (and optional cached
   MoE router-nullspace projection at inference).
2. ``gate_weight`` (``[D]``) & ``gate_bias`` (``[1]``) — zero-shot relevance
   gate row initialized at ``L2_norm(mean(lesson_hidden))`` so semantic cosine
   matching works immediately even before meta-training.

Fully differentiable for external meta-training:
- Backprop ``memory_rows.backward(grad_from_model)`` from an external vLLM grad server.
- Backprop MIL Max-Pool BCE through ``(gate_weight, gate_bias)`` over real prompt windows.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
from torch import nn
from torch.nn import functional as F

from .adapter import MemoryAttentionAdapter
from .memory_ball import LessonSpec
from .relevance_gate import LessonGateEntry

WRITER_FORMAT = "uam-lesson-writer/v1"


@dataclass
class LessonWriterOutput:
    """Differentiable output emitted by ``LessonWriterHead.forward``."""

    memory_rows: torch.Tensor
    gate_weight: torch.Tensor
    gate_bias: torch.Tensor


def _l2_norm(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    return x / x.norm(dim=-1, keepdim=True).clamp_min(eps)


class LessonWriterHead(nn.Module):
    """Perceiver cross-attention hypernetwork emitting memory rows + zero-shot gate row."""

    def __init__(
        self,
        hidden_dim: int,
        *,
        num_rows: int = 4,
        latent_dim: int | None = None,
        num_heads: int = 8,
        ffn_mult: float = 2.0,
        dropout: float = 0.0,
        max_row_norm: float = 1.0,
        soft_norm_cap: bool = True,
        router_nullspace_rank: int = 16,
        router_proj_strength: float = 1.0,
        init_gate_bias: float = 0.0,
        init_gate_scale: float = 1.0,
    ) -> None:
        super().__init__()
        if hidden_dim <= 0 or num_rows <= 0:
            raise ValueError("hidden_dim and num_rows must be positive")
        lat = min(hidden_dim, 512) if latent_dim is None else int(latent_dim)
        if lat <= 0:
            raise ValueError("latent_dim must be positive")
        if lat % num_heads != 0:
            raise ValueError(f"latent_dim ({lat}) must be divisible by num_heads ({num_heads})")
        if max_row_norm <= 0.0:
            raise ValueError("max_row_norm must be positive")
        if not 0.0 <= router_proj_strength <= 1.0:
            raise ValueError("router_proj_strength must be in [0, 1]")

        self.hidden_dim = int(hidden_dim)
        self.num_rows = int(num_rows)
        self.latent_dim = lat
        self.num_heads = int(num_heads)
        self.ffn_mult = float(ffn_mult)
        self.dropout = float(dropout)
        self.max_row_norm = float(max_row_norm)
        self.soft_norm_cap = bool(soft_norm_cap)
        self.router_nullspace_rank = int(router_nullspace_rank)
        self.router_proj_strength = float(router_proj_strength)
        self.init_gate_bias = float(init_gate_bias)
        self.init_gate_scale = float(init_gate_scale)

        # Bottleneck token encoder for < 5 ms CPU / < 0.1 ms GPU execution even at D=2048+.
        self.kv_in_proj = nn.Linear(self.hidden_dim, lat, bias=False)
        self.kv_norm = nn.LayerNorm(lat)

        # Learned Perceiver queries: [num_rows] memory queries + [1] gate query.
        self.mem_queries = nn.Parameter(torch.randn(1, self.num_rows, lat) * 0.02)
        self.gate_query = nn.Parameter(torch.randn(1, 1, lat) * 0.02)
        self.q_norm = nn.LayerNorm(lat)

        self.cross_attn = nn.MultiheadAttention(
            embed_dim=lat,
            num_heads=self.num_heads,
            dropout=self.dropout,
            batch_first=True,
        )

        # Residual Pre-LN FFN operating on memory latents.
        ffn_hidden = max(lat, int(round(lat * self.ffn_mult)))
        self.mem_ffn_norm = nn.LayerNorm(lat)
        self.mem_ffn = nn.Sequential(
            nn.Linear(lat, ffn_hidden),
            nn.GELU(),
            nn.Dropout(self.dropout) if self.dropout > 0.0 else nn.Identity(),
            nn.Linear(ffn_hidden, lat),
        )
        self.mem_out_norm = nn.LayerNorm(lat)
        self.mem_out_proj = nn.Linear(lat, self.hidden_dim, bias=False)
        nn.init.normal_(self.mem_out_proj.weight, std=0.02)

        # Zero-shot gate head: exact L2_norm(mean(lesson_hidden)) residual skip at init!
        self.gate_ffn_norm = nn.LayerNorm(lat)
        self.gate_ffn = nn.Sequential(
            nn.Linear(lat, ffn_hidden),
            nn.GELU(),
            nn.Linear(ffn_hidden, lat),
        )
        self.gate_out_norm = nn.LayerNorm(lat)
        self.gate_out_proj = nn.Linear(lat, self.hidden_dim, bias=False)
        nn.init.zeros_(self.gate_out_proj.weight)
        self.gate_bias_head = nn.Linear(lat, 1, bias=False)
        nn.init.zeros_(self.gate_bias_head.weight)
        self.gate_scale = nn.Parameter(torch.tensor(self.init_gate_scale, dtype=torch.float32))
        self.gate_base_bias = nn.Parameter(torch.tensor(self.init_gate_bias, dtype=torch.float32))

        self._router_basis_cache: dict[tuple[int, tuple[int, ...], int, str], torch.Tensor] = {}

    def _normalize_input(
        self,
        lesson_hidden: torch.Tensor,
        attention_mask: torch.Tensor | None,
        *,
        is_hc: bool | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None, bool]:
        """Normalize ``[T_L, D]``, ``[B, T_L, D]``, ``[T_L, S, D]``, or ``[B, T_L, S, D]``."""
        x = lesson_hidden
        squeeze = False
        if x.ndim == 2:
            x = x.unsqueeze(0)
            squeeze = True
        elif x.ndim == 3:
            if is_hc is True:
                # [T_L, S, D] -> mean over HC stream dim S -> [1, T_L, D]
                x = x.mean(dim=1).unsqueeze(0)
                squeeze = True
        elif x.ndim == 4:
            # [B, T_L, S, D] -> mean over HC stream dim S -> [B, T_L, D]
            x = x.mean(dim=2)
        else:
            raise ValueError(
                f"Expected 2D/3D/4D lesson_hidden ending in D={self.hidden_dim}, got {tuple(x.shape)}"
            )
        if int(x.shape[-1]) != self.hidden_dim:
            raise ValueError(
                f"lesson_hidden last dim {x.shape[-1]} != hidden_dim {self.hidden_dim}"
            )
        if int(x.shape[1]) <= 0:
            raise ValueError("lesson_hidden sequence length must be >= 1")

        mask_bool: torch.Tensor | None = None
        if attention_mask is not None:
            m = attention_mask
            if m.ndim == 1:
                m = m.unsqueeze(0)
            if m.shape != x.shape[:2]:
                raise ValueError(
                    f"attention_mask shape {tuple(m.shape)} incompatible with {tuple(x.shape[:2])}"
                )
            mask_bool = m.to(dtype=torch.bool, device=x.device)
        return x, mask_bool, squeeze

    def _apply_norm_cap(self, rows: torch.Tensor) -> torch.Tensor:
        rn = rows.norm(dim=-1, keepdim=True).clamp_min(1e-12)
        cap = self.max_row_norm
        if self.soft_norm_cap:
            scale = (cap * torch.tanh(rn / cap)) / rn
        else:
            scale = torch.clamp(cap / rn, max=1.0)
        return rows * scale

    def _get_router_basis(self, router_weight: torch.Tensor, rank: int | None = None) -> torch.Tensor:
        w = router_weight.detach()
        r = self.router_nullspace_rank if rank is None else int(rank)
        r = min(r, min(w.shape))
        key = (w.data_ptr(), tuple(w.shape), r, str(w.device))
        cached = self._router_basis_cache.get(key)
        if cached is not None:
            return cached
        _, _, vh = torch.linalg.svd(w.float(), full_matrices=False)
        basis = vh[:r].transpose(0, 1).contiguous()
        self._router_basis_cache[key] = basis
        return basis

    def project_router_nullspace(
        self,
        rows: torch.Tensor,
        router_weight: torch.Tensor,
        *,
        rank: int | None = None,
        strength: float | None = None,
    ) -> torch.Tensor:
        """Project emitted ``memory_rows`` out of the top-r MoE router subspace."""
        eff_strength = self.router_proj_strength if strength is None else float(strength)
        if eff_strength <= 0.0:
            return rows
        basis = self._get_router_basis(router_weight, rank=rank).to(device=rows.device, dtype=torch.float32)
        rf = rows.float()
        proj = (rf @ basis) @ basis.transpose(0, 1)
        out = rf - eff_strength * proj
        return out.to(dtype=rows.dtype)

    def forward(
        self,
        lesson_hidden: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        *,
        is_hc: bool | None = None,
    ) -> LessonWriterOutput:
        """Single forward pass emitting ``(memory_rows, gate_weight, gate_bias)``."""
        x_raw, mask_bool, squeeze = self._normalize_input(
            lesson_hidden, attention_mask, is_hc=is_hc
        )
        weight_dtype = self.kv_in_proj.weight.dtype
        x = x_raw.to(dtype=weight_dtype)
        # L2-normalize lesson tokens before cross-attention.
        x_norm = _l2_norm(x)

        # Masked mean -> exact L2_norm(mean(lesson_hidden)) zero-shot gate anchor.
        if mask_bool is not None:
            mf = mask_bool.to(dtype=weight_dtype).unsqueeze(-1)
            denom = mf.sum(dim=1).clamp_min(1.0)
            mean_tok = (x_norm * mf).sum(dim=1) / denom
            key_padding_mask = ~mask_bool  # True = ignored by MultiheadAttention
        else:
            mean_tok = x_norm.mean(dim=1)
            key_padding_mask = None
        gate_base = _l2_norm(mean_tok)  # [B, D]

        B = int(x_norm.shape[0])
        kv = self.kv_norm(self.kv_in_proj(x_norm))  # [B, T_L, lat]
        queries = torch.cat(
            (self.mem_queries.expand(B, -1, -1), self.gate_query.expand(B, -1, -1)),
            dim=1,
        )
        q_in = self.q_norm(queries)
        attn_out, _ = self.cross_attn(
            q_in,
            kv,
            kv,
            key_padding_mask=key_padding_mask,
            need_weights=False,
        )
        lat_all = queries + attn_out
        mem_lat = lat_all[:, : self.num_rows, :]
        gate_lat = lat_all[:, self.num_rows :, :]  # [B, 1, lat]

        # Memory branch: Pre-LN FFN -> projection -> norm cap.
        mem_lat = mem_lat + self.mem_ffn(self.mem_ffn_norm(mem_lat))
        mem_rows = self.mem_out_proj(self.mem_out_norm(mem_lat))
        mem_rows = self._apply_norm_cap(mem_rows)

        # Gate branch: exact residual skip from L2_norm(mean(lesson_hidden)).
        gate_lat = gate_lat + self.gate_ffn(self.gate_ffn_norm(gate_lat))
        gate_h = self.gate_out_norm(gate_lat.squeeze(1))  # [B, lat]
        gate_delta = self.gate_out_proj(gate_h)  # zero-init -> 0 at step 0
        gate_w = self.gate_scale.to(dtype=weight_dtype) * gate_base + gate_delta
        gate_b = self.gate_base_bias.to(dtype=weight_dtype).expand(B, 1) + self.gate_bias_head(gate_h)

        if squeeze:
            return LessonWriterOutput(
                memory_rows=mem_rows.squeeze(0),
                gate_weight=gate_w.squeeze(0),
                gate_bias=gate_b.squeeze(0),
            )
        return LessonWriterOutput(
            memory_rows=mem_rows,
            gate_weight=gate_w,
            gate_bias=gate_b,
        )

    @torch.no_grad()
    def mint_lesson(
        self,
        lesson_id: str,
        lesson_hidden: torch.Tensor,
        *,
        layer_id: int,
        attention_mask: torch.Tensor | None = None,
        is_hc: bool | None = None,
        threshold: float = 0.55,
        gain_active: float = 5.0,
        router_weight: torch.Tensor | None = None,
        router_nullspace_rank: int | None = None,
        router_proj_strength: float | None = None,
        adapter: MemoryAttentionAdapter | None = None,
        w_k: torch.Tensor | None = None,
        w_v: torch.Tensor | None = None,
        k_norm_weight: torch.Tensor | None = None,
        norm_eps: float = 1e-6,
        metadata: dict[str, Any] | None = None,
    ) -> tuple[LessonSpec, LessonGateEntry]:
        """One-call zero-dreaming mint emitting ``(LessonSpec, LessonGateEntry)``."""
        if is_hc is None and lesson_hidden.ndim == 3:
            # Single-lesson minting: treat 3D input unambiguously as HC [T_L, S, D].
            is_hc = True
        if lesson_hidden.ndim == 4 or (lesson_hidden.ndim == 3 and is_hc is False and lesson_hidden.shape[0] != 1):
            raise ValueError("mint_lesson expects a single lesson hidden tensor")

        was_training = self.training
        self.eval()
        try:
            out = self.forward(lesson_hidden, attention_mask=attention_mask, is_hc=is_hc)
        finally:
            if was_training:
                self.train()

        rows = out.memory_rows
        if rows.ndim == 3:
            rows = rows.squeeze(0)
        if router_weight is not None:
            rows = self.project_router_nullspace(
                rows,
                router_weight,
                rank=router_nullspace_rank,
                strength=router_proj_strength,
            )
            rows = self._apply_norm_cap(rows)

        if adapter is not None and w_k is not None and w_v is not None:
            k_mem, v_mem = adapter.project_memory_rows(
                rows, w_k, w_v, k_norm_weight=k_norm_weight, norm_eps=norm_eps
            )
        else:
            # Residual-row fallback [num_rows, 1, D] compatible with generic adapters.
            k_mem = rows.unsqueeze(1).contiguous()
            v_mem = rows.unsqueeze(1).contiguous()

        gw = out.gate_weight.squeeze(0) if out.gate_weight.ndim == 2 else out.gate_weight
        gb = float(out.gate_bias.reshape(-1)[0].item())

        spec = LessonSpec(
            lesson_id=lesson_id,
            keys=k_mem.detach().contiguous(),
            values=v_mem.detach().contiguous(),
            layer_id=int(layer_id),
            metadata=dict(metadata) if metadata is not None else None,
        )
        gate_entry = LessonGateEntry(
            lesson_id=lesson_id,
            weight=gw.detach().float().contiguous(),
            bias=gb,
            threshold=float(threshold),
            gain_active=float(gain_active),
            layer_id=int(layer_id),
            metadata=dict(metadata) if metadata is not None else None,
        )
        return spec, gate_entry

    def writer_config(self) -> dict[str, Any]:
        return {
            "hidden_dim": self.hidden_dim,
            "num_rows": self.num_rows,
            "latent_dim": self.latent_dim,
            "num_heads": self.num_heads,
            "ffn_mult": self.ffn_mult,
            "dropout": self.dropout,
            "max_row_norm": self.max_row_norm,
            "soft_norm_cap": self.soft_norm_cap,
            "router_nullspace_rank": self.router_nullspace_rank,
            "router_proj_strength": self.router_proj_strength,
            "init_gate_bias": self.init_gate_bias,
            "init_gate_scale": self.init_gate_scale,
        }

    def writer_state_dict(self) -> dict[str, Any]:
        """Portable checkpoint dict tagged with ``uam-lesson-writer/v1``."""
        return {
            "format": WRITER_FORMAT,
            "config": self.writer_config(),
            "state_dict": {k: v.detach().cpu().clone() for k, v in self.state_dict().items()},
        }

    def load_writer_state_dict(self, state: dict[str, Any]) -> None:
        if state.get("format") != WRITER_FORMAT:
            raise ValueError(
                f"Unsupported writer state format {state.get('format')!r}; expected {WRITER_FORMAT!r}"
            )
        cfg = state.get("config", {})
        if int(cfg.get("hidden_dim", self.hidden_dim)) != self.hidden_dim:
            raise ValueError(
                f"hidden_dim mismatch: state={cfg.get('hidden_dim')} vs writer={self.hidden_dim}"
            )
        if int(cfg.get("num_rows", self.num_rows)) != self.num_rows:
            raise ValueError(
                f"num_rows mismatch: state={cfg.get('num_rows')} vs writer={self.num_rows}"
            )
        if int(cfg.get("latent_dim", self.latent_dim)) != self.latent_dim:
            raise ValueError(
                f"latent_dim mismatch: state={cfg.get('latent_dim')} vs writer={self.latent_dim}"
            )
        self.load_state_dict(state["state_dict"], strict=True)

    @classmethod
    def from_state_dict(
        cls,
        state: dict[str, Any],
        *,
        device: str | torch.device = "cpu",
    ) -> "LessonWriterHead":
        if state.get("format") != WRITER_FORMAT:
            raise ValueError(
                f"Unsupported writer state format {state.get('format')!r}; expected {WRITER_FORMAT!r}"
            )
        writer = cls(**state["config"]).to(device=device)
        writer.load_writer_state_dict(state)
        return writer
