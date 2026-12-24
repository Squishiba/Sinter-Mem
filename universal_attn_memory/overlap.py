# SPDX-License-Identifier: Apache-2.0
"""Zero-overhead attention-memory hiding engines for Universal Attention Memory.

Provides two model-agnostic mechanisms:
1. ``AuxStreamOverlapEngine`` — runs ``_uam_mem_attn_kernel`` on a dedicated
   auxiliary HIP/CUDA stream **concurrently with context attention** using
   graph-capturable fork/join events:
       main_ev.record(main)
       aux.wait_event(main_ev)
       _uam_mem_attn_kernel(..., stream=aux)
       aux_ev.record(aux)
       # ... context attention runs on main concurrently ...
       main.wait_event(aux_ev)
       _uam_lse_merge_kernel(o_ctx, lse_ctx, o_mem, lse_mem, stream=main)
   Exposes opaque ``torch.ops.uam.mem_attn`` and ``torch.ops.uam.lse_merge``
   custom ops with full ``register_fake`` / ``FakeTensor`` support so
   ``torch.compile(backend="eager", dynamic=True, fullgraph=True)`` traces cleanly.

2. ``SinglePassVirtualTileHelper`` — tile descriptor & exact online-softmax
   reference helper for custom paged kernels (e.g. QSA / DSA) that append memory
   rows directly as 1 virtual KV tile inside their existing KV loop (0 extra
   kernel launches, 0 extra Q loads).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import torch

from .bank import UniversalMemoryBankPool
from .kernels import uam_lse_merge, uam_mem_attn

# ---------------------------------------------------------------------------
# Opaque custom ops (torch.compile / FakeTensor / graph-capture safe)
# ---------------------------------------------------------------------------

_UAM_OPS_REGISTERED = False


def _ensure_uam_custom_ops() -> None:
    global _UAM_OPS_REGISTERED
    if _UAM_OPS_REGISTERED:
        return
    _UAM_OPS_REGISTERED = True

    @torch.library.custom_op("uam::mem_attn", mutates_args=())
    def _mem_attn_op(
        q: torch.Tensor,
        keys: torch.Tensor,
        values: torch.Tensor,
        lengths: torch.Tensor,
        slot_map: torch.Tensor,
        gains: torch.Tensor,
        scale: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return uam_mem_attn(q, keys, values, lengths, slot_map, gains, scale)

    @_mem_attn_op.register_fake
    def _mem_attn_fake(
        q: torch.Tensor,
        keys: torch.Tensor,
        values: torch.Tensor,
        lengths: torch.Tensor,
        slot_map: torch.Tensor,
        gains: torch.Tensor,
        scale: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        del lengths, slot_map, gains, scale
        M, H_q, _ = q.shape
        D_v = values.shape[3]
        return (
            torch.empty((M, H_q, D_v), dtype=q.dtype, device=q.device),
            torch.empty((M, H_q), dtype=torch.float32, device=q.device),
        )

    @torch.library.custom_op("uam::lse_merge", mutates_args=())
    def _lse_merge_op(
        o_ctx: torch.Tensor,
        lse_ctx: torch.Tensor,
        o_mem: torch.Tensor,
        lse_mem: torch.Tensor,
    ) -> torch.Tensor:
        out = o_ctx.clone()
        uam_lse_merge(out, lse_ctx, o_mem, lse_mem, update_lse=False)
        return out

    @_lse_merge_op.register_fake
    def _lse_merge_fake(
        o_ctx: torch.Tensor,
        lse_ctx: torch.Tensor,
        o_mem: torch.Tensor,
        lse_mem: torch.Tensor,
    ) -> torch.Tensor:
        del lse_ctx, o_mem, lse_mem
        return torch.empty_like(o_ctx)


_ensure_uam_custom_ops()


@dataclass
class OverlapHandle:
    """Lightweight handle returned by ``AuxStreamOverlapEngine.launch_async``."""

    layer_id: int
    has_active_memory: bool
    out_mem: torch.Tensor | None = None
    lse_mem: torch.Tensor | None = None
    done_event: object | None = None


class AuxStreamOverlapEngine:
    """Concurrent aux-stream memory attention engine compatible with any backend.

    HIP/CUDA Graph Fork/Join Semantics:
    - During capture on ``main_stream``, recording ``fork_event`` on ``main``
      and waiting on it from ``aux_stream`` forks a parallel DAG branch inside
      the captured graph; waiting on ``done_event`` on ``main`` joins it back
      before ``_uam_lse_merge_kernel`` runs.
    - All output buffers (``out_mem``, ``lse_mem``) are pre-allocated per layer
      so addresses remain identical across every graph replay.
    """

    def __init__(
        self,
        pools: dict[int, UniversalMemoryBankPool] | Sequence[UniversalMemoryBankPool] | UniversalMemoryBankPool,
        *,
        device: str | torch.device | None = None,
    ) -> None:
        if isinstance(pools, UniversalMemoryBankPool):
            self.pools = {pools.adapter.layer_id: pools}
        elif isinstance(pools, dict):
            self.pools = dict(pools)
        else:
            self.pools = {p.adapter.layer_id: p for p in pools}
        if not self.pools:
            raise ValueError("AuxStreamOverlapEngine requires at least one bank pool")
        first = next(iter(self.pools.values()))
        self.device = torch.device(device) if device is not None else first.device
        self._is_cuda = self.device.type == "cuda"
        self._aux_stream = torch.cuda.Stream(device=self.device) if self._is_cuda else None
        self._fork_event = torch.cuda.Event() if self._is_cuda else None
        self._done_events: dict[int, object] = {
            lid: torch.cuda.Event() for lid in self.pools
        } if self._is_cuda else {}
        self._out_bufs: dict[int, torch.Tensor] = {}
        self._lse_bufs: dict[int, torch.Tensor] = {}
        with torch.inference_mode(False):
            for lid, pool in self.pools.items():
                ad = pool.adapter
                dtype = torch.float16 if ad.is_quantized_kv else ad.storage_dtype
                self._out_bufs[lid] = torch.zeros(
                    (pool.max_batch_tokens, ad.num_q_heads, ad.v_head_dim),
                    dtype=dtype,
                    device=self.device,
                )
                self._lse_bufs[lid] = torch.full(
                    (pool.max_batch_tokens, ad.num_q_heads),
                    -float("inf"),
                    dtype=torch.float32,
                    device=self.device,
                )

    def launch_async(
        self,
        q: torch.Tensor,
        slot_map: torch.Tensor | None,
        layer_id: int,
        *,
        gains: torch.Tensor | None = None,
        row_gain_bias: torch.Tensor | None = None,
        has_active_memory: bool = True,
    ) -> OverlapHandle:
        """Launch memory-bank attention concurrently on the auxiliary stream.

        Pass ``has_active_memory=False`` (when no request in the batch has a
        lease) to skip both event recording and kernel launch completely.
        """
        if not has_active_memory or slot_map is None or q.shape[0] == 0:
            return OverlapHandle(layer_id=layer_id, has_active_memory=False)
        pool = self.pools[layer_id]
        ad = pool.adapter
        M = int(q.shape[0])
        if M > pool.max_batch_tokens:
            raise ValueError(
                f"Batch tokens ({M}) exceed persistent buffer cap ({pool.max_batch_tokens})"
            )
        out_view = self._out_bufs[layer_id][:M]
        lse_view = self._lse_bufs[layer_id][:M]
        g_view = pool.gains[:M] if gains is None else gains[:M]
        rb_view = None if row_gain_bias is None else (
            row_gain_bias[:M] if row_gain_bias.ndim == 2 else row_gain_bias
        )

        if self._is_cuda and self._aux_stream is not None and self._fork_event is not None:
            main_stream = torch.cuda.current_stream(self.device)
            self._fork_event.record(main_stream)
            self._aux_stream.wait_event(self._fork_event)
            with torch.cuda.stream(self._aux_stream):
                uam_mem_attn(
                    q,
                    pool.keys,
                    pool.values,
                    pool.lengths,
                    slot_map[:M],
                    g_view,
                    ad.scaling,
                    k_scales=pool.k_scales,
                    v_scales=pool.v_scales,
                    row_gain_bias=rb_view,
                    out_mem=out_view,
                    lse_mem=lse_view,
                )
            done_ev = self._done_events[layer_id]
            done_ev.record(self._aux_stream)  # type: ignore[attr-defined]
            return OverlapHandle(
                layer_id=layer_id,
                has_active_memory=True,
                out_mem=out_view,
                lse_mem=lse_view,
                done_event=done_ev,
            )

        # CPU / synchronous fallback executing the exact same math.
        uam_mem_attn(
            q,
            pool.keys,
            pool.values,
            pool.lengths,
            slot_map[:M],
            g_view,
            ad.scaling,
            k_scales=pool.k_scales,
            v_scales=pool.v_scales,
            row_gain_bias=rb_view,
            out_mem=out_view,
            lse_mem=lse_view,
        )
        return OverlapHandle(
            layer_id=layer_id,
            has_active_memory=True,
            out_mem=out_view,
            lse_mem=lse_view,
            done_event=None,
        )

    def join_and_merge(
        self,
        o_ctx: torch.Tensor,
        lse_ctx: torch.Tensor,
        handle: OverlapHandle,
        *,
        update_lse: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Join the auxiliary stream and combine ``(O_ctx, LSE_ctx) ⊕ (O_mem, LSE_mem)``."""
        if not handle.has_active_memory or handle.out_mem is None or handle.lse_mem is None:
            return o_ctx, lse_ctx
        if self._is_cuda and handle.done_event is not None:
            main_stream = torch.cuda.current_stream(self.device)
            main_stream.wait_event(handle.done_event)  # type: ignore[attr-defined]
        return uam_lse_merge(
            o_ctx,
            lse_ctx,
            handle.out_mem,
            handle.lse_mem,
            update_lse=update_lse,
        )

    def forward_traced(
        self,
        q: torch.Tensor,
        o_ctx: torch.Tensor,
        lse_ctx: torch.Tensor,
        slot_map: torch.Tensor,
        gains: torch.Tensor,
        layer_id: int,
    ) -> torch.Tensor:
        """Graph-traceable ``torch.compile(..., dynamic=True, fullgraph=True)`` entrypoint."""
        pool = self.pools[layer_id]
        o_mem, lse_mem = torch.ops.uam.mem_attn(
            q, pool.keys, pool.values, pool.lengths, slot_map, gains, float(pool.adapter.scaling)
        )
        return torch.ops.uam.lse_merge(o_ctx, lse_ctx, o_mem, lse_mem)


# ---------------------------------------------------------------------------
# Single-Pass Virtual Tile Helper (for custom QSA / DSA paged kernels)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class VirtualKVTileDescriptor:
    """Descriptor allowing a paged attention kernel to treat a bank slot as 1 extra KV tile."""

    slot_id: int
    row_offset: int
    num_rows: int
    gain: float
    is_active: bool


class SinglePassVirtualTileHelper:
    """Reference helper for folding memory rows into a single-pass online-softmax loop."""

    @staticmethod
    def build_descriptors(
        slot_map: Sequence[int],
        lengths: Sequence[int],
        gains: Sequence[float] | None = None,
    ) -> list[VirtualKVTileDescriptor]:
        out: list[VirtualKVTileDescriptor] = []
        for idx, slot in enumerate(slot_map):
            g_val = 0.0 if gains is None else float(gains[idx])
            if slot < 0 or slot >= len(lengths) or lengths[slot] <= 0:
                out.append(VirtualKVTileDescriptor(-1, 0, 0, 0.0, False))
            else:
                out.append(VirtualKVTileDescriptor(int(slot), 0, int(lengths[slot]), g_val, True))
        return out

    @staticmethod
    def online_softmax_append_virtual_tile(
        acc: torch.Tensor,
        m_i: torch.Tensor,
        l_i: torch.Tensor,
        q: torch.Tensor,
        k_mem: torch.Tensor,
        v_mem: torch.Tensor,
        scale: float,
        gain: float = 0.0,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Fold one virtual memory KV tile into running ``(acc, m_i, l_i)`` in FP32.

        Mathematically identical to appending ``(k_mem, v_mem)`` directly onto the
        paged context KV sequence before softmax normalization.
        """
        scores = torch.einsum("hd,rd->hr", q.float(), k_mem.float()) * scale + gain
        m_ij = scores.max(dim=-1).values
        m_new = torch.maximum(m_i.float(), m_ij)
        alpha = torch.where(m_i.float() > -float("inf"), torch.exp(m_i.float() - m_new), torch.zeros_like(m_new))
        p = torch.exp(scores - m_new.unsqueeze(-1))
        l_new = l_i.float() * alpha + p.sum(dim=-1)
        acc_new = acc.float() * alpha.unsqueeze(-1) + torch.einsum("hr,rd->hd", p, v_mem.float())
        return acc_new, m_new, l_new
