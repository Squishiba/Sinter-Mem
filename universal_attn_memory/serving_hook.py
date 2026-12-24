# SPDX-License-Identifier: Apache-2.0
"""Model-agnostic live vLLM serving hook for Universal Attention Memory.

Combines:
1. ``MemoryBallBundle`` — versioned `.ball.pt` serialization packaging
   consolidated ball tensors, ``LessonSpan`` metadata,
   ``LayerHiddenRelevanceGate.gate_state_dict()``, and optional raw solo lessons
   for millisecond hot-add/hot-remove reconsolidation.
2. ``RequestBiasTable`` — fixed-address ``[max_slots, max_rows]`` FP32 GPU table
   allocated strictly outside ``inference_mode``. Prefill computes each
   request's relevance gate ONCE (~7-19 us) and writes its row bias vector into
   a persistent slot; decode reuses the cached vector with ZERO gate recompute,
   ZERO host syncs, and full HIP/CUDA graph capture safety.
3. ``UniversalMemoryServingRuntime`` — single zero-restart hot-swap controller
   binding ``(adapter, pool, overlap_engine, ball, gate, bias_table)`` across
   one or more layers with an adapter-agnostic ``step_layer(...)`` entrypoint.
4. ``load_qwen4_r4_checkpoint`` — clean projection helper routing raw residual
   memory rows (e.g. ``r4_crown_ball4.pt``) through ``adapter.project_memory_rows``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import pathlib
import threading
from typing import Any, Sequence

import torch

from .adapter import MemoryAttentionAdapter
from .bank import UniversalMemoryBankPool
from .consolidator import AnalyticProjectionConsolidator, BallConsolidator
from .kernels import uam_lse_merge, uam_mem_attn
from .memory_ball import LessonSpan, LessonSpec, MemoryBall, _quantize_int8_per_token_head
from .overlap import AuxStreamOverlapEngine
from .relevance_gate import (
    LayerHiddenRelevanceGate,
    LessonGateEntry,
    extract_prompt_feature,
    extract_window_features,
)

BUNDLE_FORMAT = "uam-memory-ball-bundle/v1"


# ---------------------------------------------------------------------------
# 1. Versioned Bundle Serialization (.ball.pt)
# ---------------------------------------------------------------------------

def _assert_finite(t: torch.Tensor, label: str) -> None:
    if t.is_floating_point() and not bool(torch.isfinite(t).all().item()):
        raise ValueError(f"Non-finite values detected in {label}")


@dataclass
class MemoryBallBundle:
    """Validated, portable bundle packaging a consolidated ball + relevance gate."""

    layer_ids: tuple[int, ...]
    placement: str
    adapter_info: dict[str, Any]
    consolidated_by_layer: dict[int, tuple[torch.Tensor, torch.Tensor]]
    spans: dict[str, LessonSpan]
    gate_state: dict[str, Any] | None = None
    raw_lessons: dict[str, LessonSpec] | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_components(
        cls,
        ball: MemoryBall,
        adapter: MemoryAttentionAdapter,
        gate: LayerHiddenRelevanceGate | None = None,
        *,
        include_raw_lessons: bool = True,
        metadata: dict[str, Any] | None = None,
    ) -> "MemoryBallBundle":
        if ball._dirty:
            raise ValueError("MemoryBall has unconsolidated changes; call ball.consolidate() first")
        cons = {
            int(lid): (k.detach().cpu().contiguous(), v.detach().cpu().contiguous())
            for lid, (k, v) in ball.consolidated_by_layer.items()
        }
        raw = None
        if include_raw_lessons:
            raw = {
                spec_id: LessonSpec(
                    lesson_id=spec.lesson_id,
                    keys=spec.keys.detach().cpu().contiguous(),
                    values=spec.values.detach().cpu().contiguous(),
                    layer_id=ball.lesson_layers.get(spec_id, spec.layer_id),
                    metadata=dict(spec.metadata) if spec.metadata is not None else None,
                )
                for spec_id, spec in ball.lessons.items()
            }
        info = {
            "layer_id": int(adapter.layer_id),
            "num_q_heads": int(adapter.num_q_heads),
            "num_kv_heads": int(adapter.num_kv_heads),
            "head_dim": int(adapter.head_dim),
            "v_head_dim": int(adapter.v_head_dim),
            "kv_dtype": str(adapter.kv_dtype),
            "rope_mode": str(adapter.rope_mode),
        }
        bundle = cls(
            layer_ids=tuple(int(l) for l in ball.layer_ids),
            placement=ball.placement,
            adapter_info=info,
            consolidated_by_layer=cons,
            spans={k: LessonSpan(v.lesson_id, int(v.layer_id), int(v.start), int(v.end)) for k, v in ball.spans.items()},
            gate_state=(gate.gate_state_dict() if gate is not None else None),
            raw_lessons=raw,
            metadata=dict(metadata) if metadata is not None else {},
        )
        bundle.validate()
        return bundle

    def validate(self, expected_adapter: MemoryAttentionAdapter | None = None) -> None:
        if not self.layer_ids:
            raise ValueError("Bundle layer_ids must be non-empty")
        layer_set = set(self.layer_ids)
        h_kv = int(self.adapter_info["num_kv_heads"])
        d_k = int(self.adapter_info["head_dim"])
        d_v = int(self.adapter_info["v_head_dim"])
        if expected_adapter is not None:
            if (
                h_kv != expected_adapter.num_kv_heads
                or d_k != expected_adapter.head_dim
                or d_v != expected_adapter.v_head_dim
            ):
                raise ValueError(
                    f"Bundle geometry ({h_kv}, {d_k}, {d_v}) != adapter "
                    f"({expected_adapter.num_kv_heads}, {expected_adapter.head_dim}, {expected_adapter.v_head_dim})"
                )

        row_counts: dict[int, int] = {}
        for lid, (k, v) in self.consolidated_by_layer.items():
            if int(lid) not in layer_set:
                raise ValueError(f"Consolidated layer_id={lid} not in layer_ids={self.layer_ids}")
            if k.ndim != 3 or v.ndim != 3:
                raise ValueError(f"Consolidated K/V at layer {lid} must be 3D")
            if k.shape[0] != v.shape[0]:
                raise ValueError(f"Consolidated K/V row mismatch at layer {lid}")
            if k.shape[1:] != (h_kv, d_k) or v.shape[1:] != (h_kv, d_v):
                raise ValueError(
                    f"Consolidated K/V shape mismatch at layer {lid}: "
                    f"{tuple(k.shape)} / {tuple(v.shape)} vs ({h_kv}, {d_k}) / ({h_kv}, {d_v})"
                )
            _assert_finite(k, f"consolidated_by_layer[{lid}].keys")
            _assert_finite(v, f"consolidated_by_layer[{lid}].values")
            row_counts[int(lid)] = int(k.shape[0])

        for lesson_id, sp in self.spans.items():
            if sp.layer_id not in layer_set:
                raise ValueError(f"Span {lesson_id!r} references unknown layer_id={sp.layer_id}")
            max_r = row_counts.get(sp.layer_id, 0)
            if not (0 <= sp.start <= sp.end <= max_r):
                raise ValueError(
                    f"Span {lesson_id!r} [{sp.start}, {sp.end}) out of bounds for layer "
                    f"{sp.layer_id} (rows={max_r})"
                )

        if self.raw_lessons is not None:
            for lesson_id, spec in self.raw_lessons.items():
                if spec.keys.shape[1:] != (h_kv, d_k) or spec.values.shape[1:] != (h_kv, d_v):
                    raise ValueError(f"Raw lesson {lesson_id!r} shape mismatch")
                _assert_finite(spec.keys, f"raw_lessons[{lesson_id}].keys")
                _assert_finite(spec.values, f"raw_lessons[{lesson_id}].values")

        if self.gate_state is not None:
            if self.gate_state.get("format") != "uam-layer-hidden-relevance-gate/v1":
                raise ValueError(f"Unsupported gate_state format: {self.gate_state.get('format')!r}")
            feat_dim = int(self.gate_state["feature_dim"])
            if feat_dim <= 0:
                raise ValueError(f"Invalid gate_state feature_dim={feat_dim}")
            for lid, entry in self.gate_state["entries"].items():
                w = torch.as_tensor(entry["weight"], dtype=torch.float32)
                if w.shape != (feat_dim,):
                    raise ValueError(f"Gate entry {lid!r} weight shape {tuple(w.shape)} != ({feat_dim},)")
                _assert_finite(w, f"gate_state.entries[{lid}].weight")
                if not torch.isfinite(torch.tensor(float(entry["bias"]))).item():
                    raise ValueError(f"Non-finite bias in gate_state.entries[{lid}]")

    def to_dict(self) -> dict[str, Any]:
        raw_dict = None
        if self.raw_lessons is not None:
            raw_dict = {
                lid: {
                    "lesson_id": spec.lesson_id,
                    "keys": spec.keys.detach().cpu(),
                    "values": spec.values.detach().cpu(),
                    "layer_id": spec.layer_id,
                    "metadata": spec.metadata,
                }
                for lid, spec in self.raw_lessons.items()
            }
        return {
            "format": BUNDLE_FORMAT,
            "layer_ids": list(self.layer_ids),
            "placement": self.placement,
            "adapter_info": dict(self.adapter_info),
            "consolidated_by_layer": {
                int(lid): (k.detach().cpu(), v.detach().cpu())
                for lid, (k, v) in self.consolidated_by_layer.items()
            },
            "spans": {
                lid: {
                    "lesson_id": sp.lesson_id,
                    "layer_id": sp.layer_id,
                    "start": sp.start,
                    "end": sp.end,
                }
                for lid, sp in self.spans.items()
            },
            "gate_state": self.gate_state,
            "raw_lessons": raw_dict,
            "metadata": dict(self.metadata),
        }

    @classmethod
    def from_dict(
        cls,
        payload: dict[str, Any],
        *,
        expected_adapter: MemoryAttentionAdapter | None = None,
    ) -> "MemoryBallBundle":
        if payload.get("format") != BUNDLE_FORMAT:
            raise ValueError(
                f"Unsupported bundle format {payload.get('format')!r}; expected {BUNDLE_FORMAT!r}"
            )
        raw_lessons = None
        if payload.get("raw_lessons") is not None:
            raw_lessons = {
                lid: LessonSpec(
                    lesson_id=item["lesson_id"],
                    keys=torch.as_tensor(item["keys"]),
                    values=torch.as_tensor(item["values"]),
                    layer_id=item.get("layer_id"),
                    metadata=item.get("metadata"),
                )
                for lid, item in payload["raw_lessons"].items()
            }
        spans = {
            lid: LessonSpan(
                lesson_id=sp["lesson_id"],
                layer_id=int(sp["layer_id"]),
                start=int(sp["start"]),
                end=int(sp["end"]),
            )
            for lid, sp in payload["spans"].items()
        }
        cons = {
            int(lid): (torch.as_tensor(pair[0]), torch.as_tensor(pair[1]))
            for lid, pair in payload["consolidated_by_layer"].items()
        }
        bundle = cls(
            layer_ids=tuple(int(l) for l in payload["layer_ids"]),
            placement=str(payload.get("placement", "round_robin")),
            adapter_info=dict(payload["adapter_info"]),
            consolidated_by_layer=cons,
            spans=spans,
            gate_state=payload.get("gate_state"),
            raw_lessons=raw_lessons,
            metadata=dict(payload.get("metadata", {})),
        )
        bundle.validate(expected_adapter=expected_adapter)
        return bundle

    def save(self, path: str | pathlib.Path) -> pathlib.Path:
        self.validate()
        p = pathlib.Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        torch.save(self.to_dict(), str(p))
        return p

    @classmethod
    def load(
        cls,
        path: str | pathlib.Path,
        *,
        expected_adapter: MemoryAttentionAdapter | None = None,
    ) -> "MemoryBallBundle":
        payload = torch.load(str(path), map_location="cpu", weights_only=False)
        if not isinstance(payload, dict):
            raise ValueError(f"Expected dict payload in {path}, got {type(payload).__name__}")
        return cls.from_dict(payload, expected_adapter=expected_adapter)

    def materialize(
        self,
        *,
        device: str | torch.device = "cpu",
        gate_dtype: torch.dtype = torch.float32,
    ) -> tuple[MemoryBall, LayerHiddenRelevanceGate | None]:
        """Reconstruct ``(MemoryBall, LayerHiddenRelevanceGate | None)`` from this bundle."""
        ball = MemoryBall(layer_ids=self.layer_ids, placement=self.placement)
        if self.raw_lessons is not None:
            for spec in self.raw_lessons.values():
                ball.add_lesson(spec)
        ball.consolidated_by_layer = {
            int(lid): (k.detach().clone(), v.detach().clone())
            for lid, (k, v) in self.consolidated_by_layer.items()
        }
        ball.spans = dict(self.spans)
        ball._dirty = False

        gate: LayerHiddenRelevanceGate | None = None
        if self.gate_state is not None:
            gate = LayerHiddenRelevanceGate(
                feature_dim=int(self.gate_state["feature_dim"]),
                device=device,
                dtype=gate_dtype,
            )
            gate.load_gate_state_dict(self.gate_state)
        return ball, gate


# ---------------------------------------------------------------------------
# 2. Fixed-Address Per-Request Gate Cache (RequestBiasTable)
# ---------------------------------------------------------------------------

class RequestBiasTable:
    """Fixed-address ``[max_slots, max_rows]`` per-request ``row_gain_bias`` cache.

    - Prefill runs ``on_prefill_hidden(...)`` ONCE per request to compute and
      store that request's additive log-gain mask (``-inf`` for gated-off lessons).
    - Decode gathers cached rows into ``pool.row_biases[:M]`` via zero-alloc
      ``index_select(..., out=...)`` — ZERO gate recompute, ZERO host syncs,
      100% HIP/CUDA graph capture safe.
    """

    def __init__(
        self,
        max_slots: int,
        max_rows: int,
        *,
        device: str | torch.device = "cpu",
    ) -> None:
        if max_slots <= 0 or max_rows <= 0:
            raise ValueError("max_slots and max_rows must be positive")
        self.max_slots = int(max_slots)
        self.max_rows = int(max_rows)
        self.device = torch.device(device)
        self._lock = threading.RLock()
        with torch.inference_mode(False):
            self.table = torch.full(
                (self.max_slots, self.max_rows),
                -float("inf"),
                dtype=torch.float32,
                device=self.device,
            )
        self._free_slots: list[int] = list(range(self.max_slots - 1, -1, -1))
        self._req_to_slot: dict[str, int] = {}
        self._req_features: dict[str, torch.Tensor] = {}
        self._req_window_features: dict[str, torch.Tensor] = {}
        self.prefill_gate_calls = 0

    def alloc_slot(self, req_id: str) -> int:
        with self._lock:
            existing = self._req_to_slot.get(req_id)
            if existing is not None:
                return existing
            if not self._free_slots:
                raise RuntimeError(f"RequestBiasTable exhausted (max_slots={self.max_slots})")
            slot = self._free_slots.pop()
            self._req_to_slot[req_id] = slot
            return slot

    def get_slot(self, req_id: str) -> int:
        with self._lock:
            return self._req_to_slot.get(req_id, -1)

    def active_request_ids(self) -> list[str]:
        with self._lock:
            return list(self._req_to_slot.keys())

    def release_request(self, req_id: str) -> bool:
        """Reset slot to all ``-inf`` and return it to the free list."""
        with self._lock:
            slot = self._req_to_slot.pop(req_id, None)
            self._req_features.pop(req_id, None)
            self._req_window_features.pop(req_id, None)
            if slot is None:
                return False
            with torch.inference_mode(False):
                self.table[slot].fill_(-float("inf"))
            self._free_slots.append(slot)
            return True

    def clear_all_biases(self) -> None:
        with self._lock:
            with torch.inference_mode(False):
                self.table.fill_(-float("inf"))

    def on_prefill_hidden(
        self,
        req_ids: Sequence[str],
        hidden_states: torch.Tensor,
        cu_seqlens: Sequence[int] | torch.Tensor,
        *,
        gate: LayerHiddenRelevanceGate | None,
        ball: MemoryBall,
        layer_id: int,
        bus_agc: bool = True,
        agc_knee: float = 1.0,
        soft_knee: bool = True,
        soft_ramp: bool = False,
        cache_features: bool = True,
    ) -> list[int]:
        """Run relevance gate ONCE per newly prefilled request and cache biases."""
        n_reqs = len(req_ids)
        if n_reqs == 0:
            return []
        seqlens = (
            cu_seqlens.detach().cpu().tolist()
            if isinstance(cu_seqlens, torch.Tensor)
            else list(cu_seqlens)
        )
        if len(seqlens) != n_reqs + 1:
            raise ValueError(
                f"cu_seqlens length ({len(seqlens)}) != len(req_ids) + 1 ({n_reqs + 1})"
            )

        last_list: list[torch.Tensor] = []
        mean_list: list[torch.Tensor] = []
        for i in range(n_reqs):
            start = int(seqlens[i])
            end = int(seqlens[i + 1])
            if end <= start or end > hidden_states.shape[0]:
                raise ValueError(
                    f"Invalid prefill slice [{start}, {end}) for hidden_states shape "
                    f"{tuple(hidden_states.shape)}"
                )
            seg = hidden_states[start:end]
            last_list.append(seg[-1])
            mean_list.append(seg.mean(dim=0))

        last_batch = torch.stack(last_list, dim=0)
        mean_batch = torch.stack(mean_list, dim=0)

        slots = [self.alloc_slot(rid) for rid in req_ids]
        if gate is None:
            with torch.inference_mode(False):
                for s in slots:
                    self.table[s].fill_(-float("inf"))
            return slots

        if gate.pool_mode == "window_max":
            h_dim = int(last_batch.shape[-1])
            if gate.feature_dim != h_dim:
                raise ValueError(
                    f"window_max gate feature_dim={gate.feature_dim} != hidden dim {h_dim}"
                )
            win_list: list[torch.Tensor] = []
            counts: list[int] = []
            for i in range(n_reqs):
                seg = hidden_states[int(seqlens[i]) : int(seqlens[i + 1])]
                u_i = extract_window_features(
                    seg,
                    window_size=gate.window_size,
                    window_stride=gate.window_stride,
                    out_dtype=gate._weights.dtype,
                ).to(device=self.device)
                win_list.append(u_i)
                counts.append(int(u_i.shape[0]))
            if gate._weights.shape[0] == 0:
                probs = torch.zeros((n_reqs, 0), dtype=torch.float32, device=self.device)
            else:
                all_u = torch.cat(win_list, dim=0)
                all_logits = torch.nn.functional.linear(all_u, gate._weights, gate._biases)
                peaks: list[torch.Tensor] = []
                cursor = 0
                for c_i in counts:
                    peaks.append(all_logits[cursor : cursor + c_i].max(dim=0).values)
                    cursor += c_i
                probs = torch.sigmoid(torch.stack(peaks, dim=0))
            row_biases = gate.to_row_gain_bias_from_probs(
                probs,
                ball,
                layer_id,
                max_rows=self.max_rows,
                bus_agc=bus_agc,
                agc_knee=agc_knee,
                soft_knee=soft_knee,
                soft_ramp=soft_ramp,
            )
            with self._lock:
                self.prefill_gate_calls += 1
                with torch.inference_mode(False):
                    for i, (rid, slot) in enumerate(zip(req_ids, slots)):
                        self.table[slot].copy_(row_biases[i])
                        if cache_features:
                            self._req_window_features[rid] = win_list[i].detach().clone()
            return slots

        # Auto-match gate.feature_dim: [last, mean] (2*D) vs [last] (D).
        h_dim = int(last_batch.shape[-1])
        if gate.feature_dim == 2 * h_dim:
            feats = extract_prompt_feature(last_batch, mean_batch)
        elif gate.feature_dim == h_dim:
            feats = extract_prompt_feature(last_batch)
        else:
            raise ValueError(
                f"Gate feature_dim={gate.feature_dim} incompatible with hidden dim {h_dim} "
                f"(expected {h_dim} or {2 * h_dim})"
            )

        feats = feats.to(device=self.device)
        row_biases = gate.to_row_gain_bias(
            feats,
            ball,
            layer_id,
            max_rows=self.max_rows,
            bus_agc=bus_agc,
            agc_knee=agc_knee,
            soft_knee=soft_knee,
            soft_ramp=soft_ramp,
        )
        with self._lock:
            self.prefill_gate_calls += 1
            with torch.inference_mode(False):
                for i, (rid, slot) in enumerate(zip(req_ids, slots)):
                    self.table[slot].copy_(row_biases[i])
                    if cache_features:
                        self._req_features[rid] = feats[i].detach().clone()
        return slots

    def refresh_from_features(
        self,
        *,
        gate: LayerHiddenRelevanceGate | None,
        ball: MemoryBall,
        layer_id: int,
        bus_agc: bool = True,
        agc_knee: float = 1.0,
        soft_knee: bool = True,
        soft_ramp: bool = False,
    ) -> int:
        """Recompute cached biases for active requests (used after hot-add/hot-remove)."""
        with self._lock:
            if gate is None:
                with torch.inference_mode(False):
                    self.table.fill_(-float("inf"))
                return 0
            if gate.pool_mode == "window_max":
                rids = [rid for rid in self._req_to_slot if rid in self._req_window_features]
                if not rids:
                    with torch.inference_mode(False):
                        self.table.fill_(-float("inf"))
                    return 0
                if gate._weights.shape[0] == 0:
                    probs = torch.zeros((len(rids), 0), dtype=torch.float32, device=self.device)
                else:
                    win_list = [self._req_window_features[rid].to(device=self.device, dtype=gate._weights.dtype) for rid in rids]
                    all_u = torch.cat(win_list, dim=0)
                    all_logits = torch.nn.functional.linear(all_u, gate._weights, gate._biases)
                    peaks: list[torch.Tensor] = []
                    cursor = 0
                    for u_i in win_list:
                        c_i = int(u_i.shape[0])
                        peaks.append(all_logits[cursor : cursor + c_i].max(dim=0).values)
                        cursor += c_i
                    probs = torch.sigmoid(torch.stack(peaks, dim=0))
                biases = gate.to_row_gain_bias_from_probs(
                    probs,
                    ball,
                    layer_id,
                    max_rows=self.max_rows,
                    bus_agc=bus_agc,
                    agc_knee=agc_knee,
                    soft_knee=soft_knee,
                    soft_ramp=soft_ramp,
                )
                with torch.inference_mode(False):
                    for i, rid in enumerate(rids):
                        self.table[self._req_to_slot[rid]].copy_(biases[i])
                return len(rids)
            if not self._req_features:
                with torch.inference_mode(False):
                    self.table.fill_(-float("inf"))
                return 0
            rids = [rid for rid in self._req_to_slot if rid in self._req_features]
            if not rids:
                with torch.inference_mode(False):
                    self.table.fill_(-float("inf"))
                return 0
            feats = torch.stack([self._req_features[rid] for rid in rids], dim=0).to(
                device=self.device
            )
            biases = gate.to_row_gain_bias(
                feats,
                ball,
                layer_id,
                max_rows=self.max_rows,
                bus_agc=bus_agc,
                agc_knee=agc_knee,
                soft_knee=soft_knee,
                soft_ramp=soft_ramp,
            )
            with torch.inference_mode(False):
                for i, rid in enumerate(rids):
                    self.table[self._req_to_slot[rid]].copy_(biases[i])
            return len(rids)

    def gather_into(
        self,
        slot_indices: torch.Tensor,
        out: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Zero-sync, graph-traceable lookup ``table[slot_indices]`` (``-1`` -> ``-inf``).

        Compatible with ``torch.compile(..., fullgraph=True)`` and ``FakeTensorMode``.
        """
        return self.gather_graph_safe(slot_indices, out=out)

    def gather_graph_safe(
        self,
        slot_indices: torch.Tensor,
        out: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Pure branchless gather for ``torch.compile(fullgraph=True)`` & HIP graphs."""
        idx_i64 = slot_indices.to(dtype=torch.int64)
        valid = (idx_i64 >= 0).unsqueeze(-1)
        safe_idx = torch.clamp(idx_i64, min=0, max=self.max_slots - 1)
        gathered = torch.index_select(self.table, 0, safe_idx)
        masked = torch.where(valid, gathered, -float("inf"))
        if out is not None:
            out.copy_(masked)
            return out
        return masked

    def sync_pool_row_biases(
        self,
        pool: UniversalMemoryBankPool,
        slot_indices: torch.Tensor,
    ) -> torch.Tensor:
        """Gather cached biases in-place into ``pool.row_biases[:M]`` (zero VRAM realloc)."""
        M = int(slot_indices.shape[0])
        if M > pool.max_batch_tokens:
            raise ValueError(
                f"Batch tokens ({M}) exceed pool.max_batch_tokens ({pool.max_batch_tokens})"
            )
        view = pool.row_biases[:M]
        with torch.inference_mode(False):
            return self.gather_graph_safe(slot_indices, out=view)


# ---------------------------------------------------------------------------
# 3. Zero-Restart Hot-Swap Controller (UniversalMemoryServingRuntime)
# ---------------------------------------------------------------------------

@dataclass
class _LayerRuntimeState:
    adapter: MemoryAttentionAdapter
    pool: UniversalMemoryBankPool
    bias_table: RequestBiasTable
    lease_id: str = "ball"
    ball_slot: int = -1
    bus_agc: bool = True
    agc_knee: float = 1.0
    soft_knee: bool = True
    soft_ramp: bool = False


class UniversalMemoryServingRuntime:
    """Zero-restart serving controller binding pools, ball, gate, bias tables & overlap."""

    def __init__(
        self,
        adapters: MemoryAttentionAdapter | Sequence[MemoryAttentionAdapter],
        *,
        pools: dict[int, UniversalMemoryBankPool] | None = None,
        overlap_engine: AuxStreamOverlapEngine | None = None,
        capacity: int = 8,
        max_rows: int = 256,
        max_batch_tokens: int = 512,
        max_request_slots: int = 64,
        device: str | torch.device = "cpu",
        bus_agc: bool = True,
        agc_knee: float = 1.0,
        soft_knee: bool = True,
        soft_ramp: bool = False,
        ball_lease_id: str = "ball",
    ) -> None:
        ad_list = [adapters] if not isinstance(adapters, Sequence) else list(adapters)
        if not ad_list:
            raise ValueError("UniversalMemoryServingRuntime requires at least one adapter")
        self.device = torch.device(device)
        self.max_rows = int(max_rows)
        self.layers: dict[int, _LayerRuntimeState] = {}
        pool_map: dict[int, UniversalMemoryBankPool] = {}
        for ad in ad_list:
            lid = int(ad.layer_id)
            pool = (
                pools[lid]
                if (pools is not None and lid in pools)
                else UniversalMemoryBankPool(
                    ad,
                    capacity=capacity,
                    max_rows=max_rows,
                    max_batch_tokens=max_batch_tokens,
                    device=self.device,
                )
            )
            bias_table = RequestBiasTable(
                max_slots=max_request_slots,
                max_rows=pool.max_rows,
                device=pool.device,
            )
            self.layers[lid] = _LayerRuntimeState(
                adapter=ad,
                pool=pool,
                bias_table=bias_table,
                lease_id=ball_lease_id,
                bus_agc=bus_agc,
                agc_knee=agc_knee,
                soft_knee=soft_knee,
                soft_ramp=soft_ramp,
            )
            pool_map[lid] = pool
        self.overlap_engine = (
            overlap_engine if overlap_engine is not None else AuxStreamOverlapEngine(pool_map, device=self.device)
        )
        self.ball = MemoryBall(layer_ids=tuple(self.layers.keys()))
        self.gate: LayerHiddenRelevanceGate | None = None
        self._lock = threading.RLock()

    @property
    def gate_call_count(self) -> int:
        return sum(st.bias_table.prefill_gate_calls for st in self.layers.values())

    def _write_ball_layer_in_place(self, layer_id: int) -> int:
        """Write consolidated K/V for ``layer_id`` into the existing fixed-address pool slot."""
        st = self.layers[layer_id]
        pool = st.pool
        pair = self.ball.consolidated_by_layer.get(layer_id)
        if st.ball_slot < 0:
            with pool._lock:
                if st.lease_id in pool._leases:
                    st.ball_slot = pool._leases[st.lease_id].slot_id
                else:
                    slot = pool._alloc_slot_locked()
                    from .bank import LeaseEntry

                    pool._leases[st.lease_id] = LeaseEntry(
                        lease_id=st.lease_id,
                        slot_id=slot,
                        num_rows=0,
                        gain=0.0,
                        ready=True,
                    )
                    st.ball_slot = slot
        slot = st.ball_slot
        if pair is None or pair[0].shape[0] == 0:
            with torch.inference_mode(False):
                pool.lengths[slot] = 0
            with pool._lock:
                pool._leases[st.lease_id].num_rows = 0
                pool._leases[st.lease_id].ready = True
            return slot

        k_c, v_c = pair
        n_rows = int(k_c.shape[0])
        if n_rows > pool.max_rows:
            raise ValueError(
                f"Consolidated layer {layer_id} rows ({n_rows}) exceed pool.max_rows ({pool.max_rows})"
            )
        with torch.inference_mode(False):
            if pool.adapter.is_quantized_kv:
                kq, ks = _quantize_int8_per_token_head(k_c)
                vq, vs = _quantize_int8_per_token_head(v_c)
                pool._copy_tensors_to_slot(
                    slot, n_rows, kq.to(pool.device), vq.to(pool.device),
                    ks.to(pool.device), vs.to(pool.device), non_blocking=False,
                )
            else:
                pool._copy_tensors_to_slot(
                    slot, n_rows, k_c.to(pool.device), v_c.to(pool.device),
                    None, None, non_blocking=False,
                )
        with pool._lock:
            entry = pool._leases[st.lease_id]
            entry.num_rows = n_rows
            entry.ready = True
        return slot

    def _sync_all_layers_in_place(self, *, refresh_active_slots: bool = True) -> None:
        for lid, st in self.layers.items():
            self._write_ball_layer_in_place(lid)
            if refresh_active_slots:
                st.bias_table.refresh_from_features(
                    gate=self.gate,
                    ball=self.ball,
                    layer_id=lid,
                    bus_agc=st.bus_agc,
                    agc_knee=st.agc_knee,
                    soft_knee=st.soft_knee,
                    soft_ramp=st.soft_ramp,
                )
            else:
                st.bias_table.clear_all_biases()

    def load_bundle(
        self,
        path_or_bundle: str | pathlib.Path | MemoryBallBundle,
        *,
        refresh_active_slots: bool = True,
    ) -> MemoryBallBundle:
        """Load a validated ``MemoryBallBundle`` in-place (zero VRAM reallocation)."""
        bundle = (
            path_or_bundle
            if isinstance(path_or_bundle, MemoryBallBundle)
            else MemoryBallBundle.load(path_or_bundle)
        )
        # Validate against matching layer adapters.
        for lid in bundle.layer_ids:
            if lid in self.layers:
                bundle.validate(expected_adapter=self.layers[lid].adapter)
        with self._lock:
            ball, gate = bundle.materialize(device=self.device)
            self.ball = ball
            self.gate = gate
            self._sync_all_layers_in_place(refresh_active_slots=refresh_active_slots)
        return bundle

    def hot_add_lesson(
        self,
        lesson_spec: LessonSpec,
        gate_entry: LessonGateEntry | None = None,
        *,
        consolidator: BallConsolidator | None = None,
        router_weight: torch.Tensor | None = None,
        router_weights_by_layer: dict[int, torch.Tensor] | None = None,
        refresh_active_slots: bool = True,
    ) -> int:
        """Hot-add one lesson and reconsolidate in-place (zero VRAM realloc, zero restart)."""
        with self._lock:
            if self.ball.lessons and self.ball._dirty:
                pass
            elif (
                self.ball.spans
                and not self.ball.lessons
            ):
                raise ValueError(
                    "Current bundle lacks raw solo lessons; save with include_raw_lessons=True to hot-add"
                )
            assigned_layer = self.ball.add_lesson(lesson_spec)
            rw_map = dict(router_weights_by_layer) if router_weights_by_layer else {}
            if router_weight is not None:
                rw_map[assigned_layer] = router_weight
            self.ball.consolidate(
                consolidator or AnalyticProjectionConsolidator(),
                router_weights_by_layer=(rw_map or None),
            )
            if gate_entry is not None:
                if self.gate is None:
                    self.gate = LayerHiddenRelevanceGate(
                        feature_dim=int(gate_entry.weight.shape[0]),
                        device=self.device,
                    )
                self.gate.add_entry(gate_entry)
            self._sync_all_layers_in_place(refresh_active_slots=refresh_active_slots)
            return assigned_layer

    def hot_remove_lesson(
        self,
        lesson_id: str,
        *,
        consolidator: BallConsolidator | None = None,
        router_weights_by_layer: dict[int, torch.Tensor] | None = None,
        refresh_active_slots: bool = True,
    ) -> bool:
        """Hot-remove one lesson and reconsolidate in-place (zero VRAM realloc, zero restart)."""
        with self._lock:
            if self.ball.spans and not self.ball.lessons:
                raise ValueError(
                    "Current bundle lacks raw solo lessons; save with include_raw_lessons=True to hot-remove"
                )
            removed = self.ball.remove_lesson(lesson_id)
            if self.gate is not None:
                self.gate.remove_lesson(lesson_id)
            if not removed:
                return False
            self.ball.consolidate(
                consolidator or AnalyticProjectionConsolidator(),
                router_weights_by_layer=router_weights_by_layer,
            )
            self._sync_all_layers_in_place(refresh_active_slots=refresh_active_slots)
            return True

    def release_request(self, req_id: str) -> None:
        """Release a finished request across every attached layer."""
        for st in self.layers.values():
            st.bias_table.release_request(req_id)

    def step_layer(
        self,
        layer_id: int,
        q: torch.Tensor,
        ctx_out: torch.Tensor,
        ctx_lse: torch.Tensor,
        slot_map: torch.Tensor,
        *,
        req_bias_slots: Sequence[int] | torch.Tensor | None = None,
        hidden_for_prefill: torch.Tensor | None = None,
        prefill_req_ids: Sequence[str] | None = None,
        prefill_cu_seqlens: Sequence[int] | torch.Tensor | None = None,
        use_aux_overlap: bool = True,
        update_lse: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Unified prefill-gate + decode-cached-bias + memory-attention + LSE-merge hook.

        - If ``hidden_for_prefill`` is supplied, runs the relevance gate ONCE
          for each request in ``prefill_req_ids`` and caches biases in
          ``bias_table``.
        - During decode (``hidden_for_prefill=None``), performs ZERO gate calls:
          gathers cached biases via ``req_bias_slots`` into ``pool.row_biases[:M]``
          and dispatches memory attention (aux-stream overlap on GPU or exact
          CPU ref on CPU) + bit-exact zero-leak LSE merge.
        """
        st = self.layers[int(layer_id)]
        pool = st.pool
        M = int(q.shape[0])

        # 1. Optional one-shot prefill gating.
        prefill_slots: list[int] | None = None
        if hidden_for_prefill is not None:
            if prefill_req_ids is None or prefill_cu_seqlens is None:
                raise ValueError(
                    "hidden_for_prefill requires both prefill_req_ids and prefill_cu_seqlens"
                )
            prefill_slots = st.bias_table.on_prefill_hidden(
                prefill_req_ids,
                hidden_for_prefill,
                prefill_cu_seqlens,
                gate=self.gate,
                ball=self.ball,
                layer_id=int(layer_id),
                bus_agc=st.bus_agc,
                agc_knee=st.agc_knee,
                soft_knee=st.soft_knee,
                soft_ramp=st.soft_ramp,
            )

        # 2. Gather per-token cached row biases (ZERO gate recompute!).
        row_bias_view: torch.Tensor | None = None
        if req_bias_slots is not None:
            idx_t = (
                req_bias_slots
                if isinstance(req_bias_slots, torch.Tensor)
                else torch.tensor(list(req_bias_slots), dtype=torch.int64, device=pool.device)
            )
            row_bias_view = st.bias_table.sync_pool_row_biases(pool, idx_t[:M])
        elif prefill_slots is not None and prefill_cu_seqlens is not None:
            seqlens = (
                prefill_cu_seqlens.detach().cpu().tolist()
                if isinstance(prefill_cu_seqlens, torch.Tensor)
                else list(prefill_cu_seqlens)
            )
            if int(seqlens[-1]) == M:
                tok_slots: list[int] = []
                for i, s_idx in enumerate(prefill_slots):
                    tok_slots.extend([s_idx] * (int(seqlens[i + 1]) - int(seqlens[i])))
                idx_t = torch.tensor(tok_slots, dtype=torch.int64, device=pool.device)
                row_bias_view = st.bias_table.sync_pool_row_biases(pool, idx_t)

        # 3. Memory attention + online LSE merge.
        if use_aux_overlap:
            handle = self.overlap_engine.launch_async(
                q,
                slot_map[:M],
                int(layer_id),
                gains=pool.gains[:M],
                row_gain_bias=row_bias_view,
                has_active_memory=True,
            )
            return self.overlap_engine.join_and_merge(
                ctx_out, ctx_lse, handle, update_lse=update_lse
            )

        o_mem, lse_mem = uam_mem_attn(
            q,
            pool.keys,
            pool.values,
            pool.lengths,
            slot_map[:M],
            pool.gains[:M],
            pool.adapter.scaling,
            k_scales=pool.k_scales,
            v_scales=pool.v_scales,
            row_gain_bias=row_bias_view,
        )
        return uam_lse_merge(ctx_out, ctx_lse, o_mem, lse_mem, update_lse=update_lse)


# ---------------------------------------------------------------------------
# 4. Adapter-Agnostic Residual Memory Row Checkpoint Loader
# ---------------------------------------------------------------------------

def load_qwen4_r4_checkpoint(
    path: str | pathlib.Path,
    adapter: MemoryAttentionAdapter,
    w_k: torch.Tensor,
    w_v: torch.Tensor,
    *,
    k_norm_weight: torch.Tensor | None = None,
    norm_eps: float = 1e-6,
    layer_id: int | None = None,
    default_lesson_prefix: str = "lesson",
) -> list[LessonSpec]:
    """Load raw residual memory rows (e.g. ``r4_crown_ball4.pt``) via ``adapter.project_memory_rows``.

    Supports common checkpoint layouts without any Qwen4-specific imports:
    - ``{"lessons": {lesson_id: tensor [R, D] | {"rows": [R, D], ...}}}``
    - ``{"raw_rows": [R, D]}`` or ``{"mem_rows": [R, D]}``
    - plain ``torch.Tensor`` of shape ``[R, D]``
    """
    payload = torch.load(str(path), map_location="cpu", weights_only=False)
    target_layer = adapter.layer_id if layer_id is None else int(layer_id)
    specs: list[LessonSpec] = []

    def _convert(lid: str, rows: torch.Tensor, meta: dict[str, Any] | None = None) -> LessonSpec:
        k_mem, v_mem = adapter.project_memory_rows(
            rows, w_k, w_v, k_norm_weight=k_norm_weight, norm_eps=norm_eps
        )
        return LessonSpec(
            lesson_id=lid,
            keys=k_mem,
            values=v_mem,
            layer_id=target_layer,
            metadata=meta,
        )

    if isinstance(payload, torch.Tensor):
        specs.append(_convert(f"{default_lesson_prefix}_0", payload))
    elif isinstance(payload, dict):
        if "lessons" in payload and isinstance(payload["lessons"], dict):
            for lid, val in payload["lessons"].items():
                if isinstance(val, torch.Tensor):
                    specs.append(_convert(str(lid), val))
                elif isinstance(val, dict):
                    rows = val.get("rows", val.get("raw_rows", val.get("mem_rows")))
                    if rows is None:
                        raise ValueError(f"Lesson {lid!r} dict missing 'rows'/'raw_rows'/'mem_rows'")
                    meta = {k: v for k, v in val.items() if k not in ("rows", "raw_rows", "mem_rows")}
                    specs.append(_convert(str(lid), torch.as_tensor(rows), meta or None))
                else:
                    raise ValueError(f"Unsupported lesson value type for {lid!r}: {type(val).__name__}")
        elif "raw_rows" in payload:
            specs.append(_convert(f"{default_lesson_prefix}_0", torch.as_tensor(payload["raw_rows"]), payload.get("metadata")))
        elif "mem_rows" in payload:
            specs.append(_convert(f"{default_lesson_prefix}_0", torch.as_tensor(payload["mem_rows"]), payload.get("metadata")))
        else:
            raise ValueError(
                f"Unrecognized checkpoint keys in {path}: {sorted(payload.keys())}"
            )
    else:
        raise ValueError(f"Unsupported checkpoint payload type: {type(payload).__name__}")
    return specs
