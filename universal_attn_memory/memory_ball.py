# SPDX-License-Identifier: Apache-2.0
"""Universal MemoryBall with multi-layer spread, O(1) selective masking & Bus AGC.

Holds raw solo ``LessonSpec`` entries alongside a partitioned consolidated ball
``[R'_1 | R'_2 | ... | R'_N]`` produced by any ``BallConsolidator`` in a single
millisecond forward pass. Mixed batches share ONE mounted ball in GPU VRAM via
per-request additive log-gain masks (``0.0`` keep, ``log(g)`` attenuate, ``-inf`` mask out).
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Iterable, Sequence

import torch

from .bank import UniversalMemoryBankPool
from .consolidator import AnalyticProjectionConsolidator, BallConsolidator


@dataclass(frozen=True)
class LessonSpec:
    """Raw solo lesson K/V rows ``[R, H_kv, D_k]`` / ``[R, H_kv, D_v]``."""

    lesson_id: str
    keys: torch.Tensor
    values: torch.Tensor
    layer_id: int | None = None
    metadata: dict[str, Any] | None = None

    def __post_init__(self) -> None:
        if not self.lesson_id:
            raise ValueError("lesson_id must be non-empty")
        if self.keys.ndim != 3 or self.values.ndim != 3:
            raise ValueError("LessonSpec keys/values must be 3D [R, H_kv, D]")
        if self.keys.shape[0] != self.values.shape[0] or self.keys.shape[1] != self.values.shape[1]:
            raise ValueError(
                f"LessonSpec keys/values shape mismatch: {tuple(self.keys.shape)} vs {tuple(self.values.shape)}"
            )


@dataclass(frozen=True)
class LessonSpan:
    """Row span ``[start, end)`` of one lesson inside a layer's partitioned ball."""

    lesson_id: str
    layer_id: int
    start: int
    end: int


def _quantize_int8_per_token_head(t: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    f = t.float()
    sc = (f.abs().amax(dim=-1, keepdim=True) / 127.0).clamp_min(1e-6)
    q = (f / sc).round().clamp(-128, 127).to(torch.int8)
    return q, sc.squeeze(-1)


class MemoryBall:
    """Partitioned multi-layer consolidated memory ball with selective masking & Bus AGC."""

    def __init__(
        self,
        layer_ids: Sequence[int] = (0,),
        *,
        placement: str = "round_robin",
    ) -> None:
        if not layer_ids:
            raise ValueError("layer_ids must be non-empty")
        if placement not in ("round_robin", "least_loaded"):
            raise ValueError(f"Unsupported placement={placement!r}")
        self.layer_ids: tuple[int, ...] = tuple(int(l) for l in layer_ids)
        self.placement = placement
        self.lessons: dict[str, LessonSpec] = {}
        self.lesson_layers: dict[str, int] = {}
        self._rr_cursor = 0
        # Populated by consolidate()
        self.consolidated_by_layer: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        self.spans: dict[str, LessonSpan] = {}
        self._dirty = True

    def _pick_layer(self, explicit_layer_id: int | None) -> int:
        if explicit_layer_id is not None:
            lid = int(explicit_layer_id)
            if lid not in self.layer_ids:
                raise ValueError(f"layer_id={lid} not in ball layer_ids={self.layer_ids}")
            return lid
        if self.placement == "round_robin":
            lid = self.layer_ids[self._rr_cursor % len(self.layer_ids)]
            self._rr_cursor += 1
            return lid
        # least_loaded: fewest total rows currently assigned
        counts = {lid: 0 for lid in self.layer_ids}
        for lesson_id, lid in self.lesson_layers.items():
            counts[lid] += int(self.lessons[lesson_id].keys.shape[0])
        return min(self.layer_ids, key=lambda lid: counts[lid])

    def add_lesson(self, lesson: LessonSpec) -> int:
        """Register a raw solo lesson and assign its target layer; returns assigned layer_id."""
        lid = self._pick_layer(lesson.layer_id)
        self.lessons[lesson.lesson_id] = lesson
        self.lesson_layers[lesson.lesson_id] = lid
        self._dirty = True
        return lid

    def remove_lesson(self, lesson_id: str) -> bool:
        """Remove a lesson from raw storage (marks ball dirty for next consolidate)."""
        if lesson_id not in self.lessons:
            return False
        self.lessons.pop(lesson_id)
        self.lesson_layers.pop(lesson_id, None)
        self.spans.pop(lesson_id, None)
        self._dirty = True
        return True

    def layer_lessons(self, layer_id: int) -> list[LessonSpec]:
        """Return raw solo lessons assigned to ``layer_id`` in deterministic order."""
        return [
            self.lessons[lid]
            for lid, assigned in self.lesson_layers.items()
            if assigned == layer_id
        ]

    def consolidate(
        self,
        consolidator: BallConsolidator | None = None,
        *,
        router_weights_by_layer: dict[int, torch.Tensor] | None = None,
    ) -> dict[int, tuple[torch.Tensor, torch.Tensor]]:
        """Run the pluggable forward-pass consolidator per layer without dropping solo copies."""
        if consolidator is None:
            consolidator = AnalyticProjectionConsolidator()
        new_balls: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        new_spans: dict[str, LessonSpan] = {}
        for layer_id in self.layer_ids:
            items = self.layer_lessons(layer_id)
            if not items:
                continue
            rw = router_weights_by_layer.get(layer_id) if router_weights_by_layer else None
            pairs = consolidator.consolidate_layer(items, router_weight=rw)
            if len(pairs) != len(items):
                raise RuntimeError("consolidator returned mismatched lesson count")
            ks: list[torch.Tensor] = []
            vs: list[torch.Tensor] = []
            cursor = 0
            for lesson, (k_c, v_c) in zip(items, pairs):
                r = int(k_c.shape[0])
                ks.append(k_c)
                vs.append(v_c)
                new_spans[lesson.lesson_id] = LessonSpan(
                    lesson_id=lesson.lesson_id,
                    layer_id=layer_id,
                    start=cursor,
                    end=cursor + r,
                )
                cursor += r
            new_balls[layer_id] = (torch.cat(ks, dim=0), torch.cat(vs, dim=0))
        self.consolidated_by_layer = new_balls
        self.spans = new_spans
        self._dirty = False
        return self.consolidated_by_layer

    def layer_row_count(self, layer_id: int) -> int:
        pair = self.consolidated_by_layer.get(layer_id)
        return 0 if pair is None else int(pair[0].shape[0])

    @staticmethod
    def apply_bus_agc(
        gains: dict[str, float],
        *,
        max_total_energy: float = 1.0,
        soft_knee: bool = True,
    ) -> dict[str, float]:
        """Smoothly compress lesson gains when ``sqrt(sum(g_i^2)) > max_total_energy``."""
        if max_total_energy <= 0.0:
            raise ValueError("max_total_energy must be positive")
        energy = math.sqrt(sum(max(0.0, float(g)) ** 2 for g in gains.values()))
        if energy <= 0.0:
            return {k: 0.0 for k in gains}
        if soft_knee:
            target = max_total_energy * math.tanh(energy / max_total_energy)
            scale = min(1.0, target / energy)
        else:
            scale = 1.0 if energy <= max_total_energy else (max_total_energy / energy)
        return {k: max(0.0, float(g)) * scale for k, g in gains.items()}

    def build_row_mask_and_gains(
        self,
        active_lessons: Iterable[str],
        *,
        layer_id: int | None = None,
        gains: dict[str, float] | None = None,
        max_total_energy: float = 1.0,
        soft_knee: bool = True,
        pad_to: int | None = None,
        device: str | torch.device = "cpu",
    ) -> torch.Tensor:
        """Return O(1) per-row additive log-gain bias ``[total_rows]`` (FP32).

        Active rows get ``log(g_eff)`` (``0.0`` when ``g_eff == 1.0``); masked-out
        or padding rows get ``-inf``.
        """
        target_layer = self.layer_ids[0] if layer_id is None else int(layer_id)
        total_rows = self.layer_row_count(target_layer)
        width = total_rows if pad_to is None else int(pad_to)
        if width < total_rows:
            raise ValueError(f"pad_to ({width}) < ball layer rows ({total_rows})")
        bias = torch.full((width,), -float("inf"), dtype=torch.float32, device=device)
        if total_rows == 0:
            return bias

        active_set = [
            lid for lid in dict.fromkeys(active_lessons)
            if lid in self.spans and self.spans[lid].layer_id == target_layer
        ]
        if not active_set:
            return bias
        raw_gains = {
            lid: (1.0 if gains is None else float(gains.get(lid, 1.0)))
            for lid in active_set
        }
        eff_gains = self.apply_bus_agc(
            raw_gains, max_total_energy=max_total_energy, soft_knee=soft_knee
        )
        for lid, g_val in eff_gains.items():
            sp = self.spans[lid]
            if g_val <= 0.0:
                bias[sp.start : sp.end] = -float("inf")
            else:
                bias[sp.start : sp.end] = math.log(g_val)
        return bias

    def build_batch_row_biases(
        self,
        per_request_active: Sequence[Iterable[str]],
        *,
        layer_id: int,
        per_request_gains: Sequence[dict[str, float] | None] | None = None,
        max_total_energy: float = 1.0,
        soft_knee: bool = True,
        pad_to: int | None = None,
        device: str | torch.device = "cpu",
    ) -> torch.Tensor:
        """Build ``[B, width]`` per-request additive log-gain biases for ONE mounted ball."""
        if per_request_gains is not None and len(per_request_gains) != len(per_request_active):
            raise ValueError("per_request_gains length must match per_request_active")
        rows = [
            self.build_row_mask_and_gains(
                active,
                layer_id=layer_id,
                gains=(None if per_request_gains is None else per_request_gains[i]),
                max_total_energy=max_total_energy,
                soft_knee=soft_knee,
                pad_to=pad_to,
                device=device,
            )
            for i, active in enumerate(per_request_active)
        ]
        return torch.stack(rows, dim=0)

    def build_gated_row_biases(
        self,
        layer_id: int,
        active_gains: dict[str, float],
        *,
        bus_agc: bool = True,
        agc_knee: float = 1.0,
        soft_knee: bool = True,
        max_rows: int | None = None,
        device: str | torch.device = "cpu",
    ) -> torch.Tensor:
        """Build ``[max_rows]`` additive log-gain ``row_gain_bias`` from gated lessons.

        Unlike ``build_row_mask_and_gains`` (which takes linear gains in ``[0, 1]``),
        ``active_gains`` holds **additive natural-log gains** (e.g. ``{"PB-01": 0.0,
        "HW-01": 5.0}`` — supporting Class-C zero/negative gains natively!).
        Lessons absent from ``active_gains`` (or mapped to ``-inf``) receive ``-inf``.
        When ``bus_agc=True`` and total linear energy ``sqrt(sum(exp(g_i)^2)) > agc_knee``,
        all active log-gains are shifted down uniformly by ``log(scale)``, preserving
        exact relative lesson balance while bounding total headroom.
        """
        target_layer = int(layer_id)
        total_rows = self.layer_row_count(target_layer)
        width = total_rows if max_rows is None else int(max_rows)
        if width < total_rows:
            raise ValueError(f"max_rows ({width}) < ball layer rows ({total_rows})")
        bias = torch.full((width,), -float("inf"), dtype=torch.float32, device=device)
        if total_rows == 0 or not active_gains:
            return bias

        filtered = {
            lid: float(g)
            for lid, g in active_gains.items()
            if lid in self.spans
            and self.spans[lid].layer_id == target_layer
            and math.isfinite(float(g))
        }
        if not filtered:
            return bias

        shift = 0.0
        if bus_agc:
            if agc_knee <= 0.0:
                raise ValueError("agc_knee must be positive")
            energy = math.sqrt(sum(math.exp(min(g, 80.0)) ** 2 for g in filtered.values()))
            if energy > 0.0:
                if soft_knee:
                    target = agc_knee * math.tanh(energy / agc_knee)
                    scale = min(1.0, target / energy)
                else:
                    scale = 1.0 if energy <= agc_knee else (agc_knee / energy)
                shift = math.log(max(scale, 1e-38))

        for lid, g in filtered.items():
            sp = self.spans[lid]
            bias[sp.start : sp.end] = g + shift
        return bias

    def build_batch_gated_row_biases(
        self,
        layer_id: int,
        per_request_active_gains: Sequence[dict[str, float]],
        *,
        bus_agc: bool = True,
        agc_knee: float = 1.0,
        soft_knee: bool = True,
        max_rows: int | None = None,
        device: str | torch.device = "cpu",
    ) -> torch.Tensor:
        """Build ``[B, max_rows]`` gated ``row_gain_bias`` tensor for mixed batches."""
        rows = [
            self.build_gated_row_biases(
                layer_id,
                ag,
                bus_agc=bus_agc,
                agc_knee=agc_knee,
                soft_knee=soft_knee,
                max_rows=max_rows,
                device=device,
            )
            for ag in per_request_active_gains
        ]
        return torch.stack(rows, dim=0)

    def mount_into_pool(
        self,
        pool: UniversalMemoryBankPool,
        *,
        lease_id: str = "ball",
        layer_id: int | None = None,
        active_lessons: Iterable[str] | None = None,
        gain: float = 0.0,
    ) -> int:
        """Mount this layer's consolidated ball (or masked subset) into ``pool``.

        Works transparently for FP16/BF16/FP32 and ``int8_per_token_head`` pools.
        Returns the mounted ``slot_id``.
        """
        target_layer = pool.adapter.layer_id if layer_id is None else int(layer_id)
        if self._dirty:
            self.consolidate()
        pair = self.consolidated_by_layer.get(target_layer)
        if pair is None:
            raise ValueError(f"No consolidated rows in MemoryBall for layer_id={target_layer}")
        k_ball, v_ball = pair
        if active_lessons is not None:
            idx_list: list[int] = []
            for lid in dict.fromkeys(active_lessons):
                sp = self.spans.get(lid)
                if sp is not None and sp.layer_id == target_layer:
                    idx_list.extend(range(sp.start, sp.end))
            if not idx_list:
                raise ValueError("active_lessons selected zero rows for this layer")
            sel = torch.tensor(idx_list, dtype=torch.long, device=k_ball.device)
            k_ball = k_ball.index_select(0, sel)
            v_ball = v_ball.index_select(0, sel)

        if pool.adapter.is_quantized_kv:
            ki, ks = _quantize_int8_per_token_head(k_ball)
            vi, vs = _quantize_int8_per_token_head(v_ball)
            entry = pool.mount(lease_id, ki, vi, k_scales=ks, v_scales=vs, gain=gain)
        else:
            entry = pool.mount(
                lease_id,
                k_ball.to(pool.keys.dtype),
                v_ball.to(pool.values.dtype),
                gain=gain,
            )
        return entry.slot_id
