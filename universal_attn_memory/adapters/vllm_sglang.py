# SPDX-License-Identifier: Apache-2.0
"""Universal upstream vLLM & SGLang adapter for Sinter (zero external deps).

Works identically with:
- vLLM (FlashAttention / FlashInfer / ROCm Triton attention)
- SGLang (FlashInfer / Triton attention with ``return_lse=True``)
Both runtimes share fixed-address ``<= 32``-row active slots (HIP/CUDA graph safe).
"""

from __future__ import annotations

import threading
from typing import Any, Sequence

import torch

from ..engine import SinterEngine, SinterTurnResult
from ..kernels import uam_lse_merge, uam_mem_attn


class VLLMSGLangSinterAdapter:
    """Request-slot lifecycle + LSE-merge adapter for upstream vLLM & SGLang."""

    def __init__(self, engine: SinterEngine) -> None:
        self.engine = engine
        self._lock = threading.RLock()
        self._free_slots: list[int] = list(range(engine.runtime.num_slots - 1, -1, -1))
        self._req_to_slot: dict[str, int] = {}
        self.last_results: dict[str, SinterTurnResult] = {}

    def _alloc_slot(self, req_id: str) -> int:
        with self._lock:
            existing = self._req_to_slot.get(req_id)
            if existing is not None:
                return existing
            if not self._free_slots:
                raise RuntimeError(
                    f"VLLMSGLangSinterAdapter slots exhausted (num_slots={self.engine.runtime.num_slots})"
                )
            slot = self._free_slots.pop()
            self._req_to_slot[req_id] = slot
            return slot

    def get_slot(self, req_id: str) -> int:
        with self._lock:
            return self._req_to_slot.get(req_id, -1)

    def on_prefill_hidden(
        self,
        req_id: str,
        hidden_states: torch.Tensor,
        *,
        turn_start_idx: int = 0,
        force_lesson_ids: Sequence[str] | None = None,
        mode: str = "exact_prune",
        router_weight: torch.Tensor | None = None,
    ) -> SinterTurnResult:
        """Allocate/reuse a fixed active slot and JIT-sinter firing lessons for ``req_id``."""
        slot = self._alloc_slot(req_id)
        res = self.engine.prepare_turn(
            hidden_states,
            slot_idx=slot,
            turn_start_idx=turn_start_idx,
            force_lesson_ids=force_lesson_ids,
            router_weight=router_weight,
            mode=mode,
        )
        with self._lock:
            self.last_results[req_id] = res
        return res

    def apply_lse_merge(
        self,
        req_ids: Sequence[str | None],
        q: torch.Tensor,
        o_ctx: torch.Tensor,
        lse_ctx: torch.Tensor,
        *,
        scale: float | None = None,
        update_lse: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute ``(O_mem, LSE_mem)`` on active ``<= 32`` rows and merge online into ``o_ctx``."""
        M = int(q.shape[0])
        if len(req_ids) != M:
            raise ValueError(f"req_ids length ({len(req_ids)}) != q batch tokens ({M})")
        pool = self.engine.pool
        slots = [(-1 if rid is None else self.get_slot(rid)) for rid in req_ids]
        slot_map = torch.tensor(slots, dtype=torch.int32, device=q.device)
        # Skip completely when no request in the batch has an active slot.
        if all(s < 0 or int(pool.lengths[s].item()) == 0 for s in slots):
            return o_ctx, lse_ctx

        # Build [M, max_active_rows] row_gain_bias view from fixed pool slots.
        safe_idx = torch.tensor([max(0, s) for s in slots], dtype=torch.long, device=pool.device)
        valid = torch.tensor([s >= 0 for s in slots], dtype=torch.bool, device=pool.device).unsqueeze(-1)
        rb_2d = torch.where(
            valid,
            pool.row_biases.index_select(0, safe_idx),
            torch.full((M, pool.max_rows), -float("inf"), dtype=torch.float32, device=pool.device),
        ).to(device=q.device)

        eff_scale = float(pool.adapter.scaling) if scale is None else float(scale)
        o_mem, lse_mem = uam_mem_attn(
            q,
            pool.keys.to(device=q.device),
            pool.values.to(device=q.device),
            pool.lengths.to(device=q.device),
            slot_map,
            None,
            eff_scale,
            k_scales=(pool.k_scales.to(device=q.device) if pool.k_scales is not None else None),
            v_scales=(pool.v_scales.to(device=q.device) if pool.v_scales is not None else None),
            row_gain_bias=rb_2d,
        )
        return uam_lse_merge(o_ctx, lse_ctx, o_mem, lse_mem, update_lse=update_lse)

    def apply_kv_injection(
        self,
        req_ids: Sequence[str | None],
        q: torch.Tensor,
        o_ctx: torch.Tensor,
        lse_ctx: torch.Tensor,
        **kwargs: Any,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return self.apply_lse_merge(req_ids, q, o_ctx, lse_ctx, **kwargs)

    def format_micro_recall(self, micro_recall_text: str) -> str:
        return micro_recall_text

    def on_request_finish(self, req_id: str) -> bool:
        """Scrub active slot to 0 / -inf and return it to the free list."""
        with self._lock:
            slot = self._req_to_slot.pop(req_id, None)
            self.last_results.pop(req_id, None)
            if slot is None:
                return False
            with torch.inference_mode(False):
                self.engine.pool.lengths[slot] = 0
                self.engine.pool.row_biases[slot].fill_(-float("inf"))
            self._free_slots.append(slot)
            return True


def vllm_integration_snippet() -> str:
    """Return the exact ~12-line upstream vLLM integration snippet."""
    return (
        "from sinter import SinterEngine, VLLMSGLangSinterAdapter\n"
        "adapter = VLLMSGLangSinterAdapter(SinterEngine.from_bundle('model.ball.pt'))\n"
        "# Inside target attention layer (e.g. layer 19):\n"
        "if is_prefill:\n"
        "    for rid, h_seg in zip(req_ids, split_hidden(hidden_states, cu_seqlens)):\n"
        "        adapter.on_prefill_hidden(rid, h_seg)\n"
        "o_ctx, lse_ctx = flash_attn_varlen(..., return_softmax_lse=True)\n"
        "o_out, _ = adapter.apply_lse_merge(token_req_ids, q, o_ctx, lse_ctx)\n"
        "# On request completion:\n"
        "adapter.on_request_finish(req_id)\n"
    )


def sglang_integration_snippet() -> str:
    """Return the exact ~12-line upstream SGLang integration snippet."""
    return (
        "from sinter import SinterEngine, VLLMSGLangSinterAdapter\n"
        "adapter = VLLMSGLangSinterAdapter(SinterEngine.from_bundle('model.ball.pt'))\n"
        "# Inside RadixAttention forward at target layer:\n"
        "if forward_batch.forward_mode.is_extend():\n"
        "    for rid, h_seg in zip(req_ids, extend_segments):\n"
        "        adapter.on_prefill_hidden(rid, h_seg)\n"
        "o_ctx, lse_ctx = flashinfer_attn(..., return_lse=True)\n"
        "o_out, _ = adapter.apply_lse_merge(token_req_ids, q, o_ctx, lse_ctx)\n"
        "# On finish:\n"
        "adapter.on_request_finish(req_id)\n"
    )
