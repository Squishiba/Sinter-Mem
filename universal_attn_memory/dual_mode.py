# SPDX-License-Identifier: Apache-2.0
"""Dual-Mode Sinter: Behavior Layer-19 KV rows + Exact-Fact Verbatim Micro-Recall.

Routes each admitted memory by ``memory_type`` while sharing the EXACT SAME
``LessonAdmissionHead`` (~330 us) and ``LayerHiddenRelevanceGate`` (~30 us):
- ``"behavior"``   -> Sintered Layer-19 KV rows inside ``MemoryBall`` (0 prompt tokens).
- ``"exact_fact"`` -> Verbatim 1-line micro-recall stored in ``ExactFactStore``,
                      injected ONLY when its relevance gate fires (100% bit-exact
                      digits/names on active turns, 0 tokens on all other turns).
"""

from __future__ import annotations

from dataclasses import dataclass, field
import re
import time
from typing import TYPE_CHECKING, Any, Sequence

import torch

from .memory_ball import MemoryBall
from .relevance_gate import (
    LayerHiddenRelevanceGate,
    LessonGateEntry,
    extract_prompt_feature,
)

if TYPE_CHECKING:
    from .serving_hook import UniversalMemoryServingRuntime

MEMORY_TYPES: tuple[str, str, str] = ("behavior", "exact_fact", "skill")

_BEHAVIOR_LEAD_RE = re.compile(
    r"^\s*(?:always|never|when\s+\w+ing|start|begin|prefix|quote|report|prefer|"
    r"avoid|verify|use|check|ensure|include|format|flag|cite|pass|wrap|handle|"
    r"emit|output|write|keep|do\s+not|don't|make\s+sure)\b",
    re.IGNORECASE,
)
_FACT_HARD_RE = re.compile(
    r"(?:\b(?:\d{1,3}\.){3}\d{1,3}\b"          # IPv4 address
    r"|:\d{2,5}\b"                              # :port
    r"|https?://\S+"                            # URL
    r"|\bport\s+\d{1,5}\b"                      # "port 9443"
    r"|\buser'?s\s+[\w\s]{1,32}?\s+is\b"        # "user's cat is / user's home NAS is"
    r"|\b(?:named|codenamed|lives?\s+in|located\s+in|hosted\s+at|based\s+in|"
    r"works?\s+at|favorite\s+\w+\s+is)\b"       # explicit personal/fact markers
    r"|\b\d{4}-\d{2}-\d{2}\b)",                 # ISO date
    re.IGNORECASE,
)
_FACT_HARD_NON_BEHAVIOR_RE = re.compile(
    r"(?:\b(?:\d{1,3}\.){3}\d{1,3}\b|:\d{2,5}\b|https?://\S+|\bport\s+\d{1,5}\b"
    r"|\buser'?s\s+[\w\s]{1,32}?\s+is\b|\b(?:named|codenamed|lives?\s+in|hosted\s+at)\b)",
    re.IGNORECASE,
)


def classify_memory_type(rule_text: str, explicit_type: str | None = None) -> str:
    """Classify a rule/memory as ``"exact_fact"`` or ``"behavior"``."""
    if explicit_type is not None:
        et = str(explicit_type).strip().lower()
        if et in MEMORY_TYPES:
            return et
    text = rule_text.strip()
    if not text:
        return "behavior"
    # Unambiguous verbatim fact markers (IPs, ports, URLs, personal entity facts).
    if _FACT_HARD_NON_BEHAVIOR_RE.search(text):
        return "exact_fact"
    # Behavioral imperatives (e.g. HW-01, SC2-31, SC2-51, MK2-05).
    if _BEHAVIOR_LEAD_RE.search(text):
        return "behavior"
    if _FACT_HARD_RE.search(text):
        return "exact_fact"
    return "behavior"


@dataclass
class ExactFactEntry:
    """One verbatim fact stored outside lossy Layer-19 KV compression."""

    fact_id: str
    fact_text: str
    applies_when: str = ""
    not_when: str = ""
    threshold: float = 0.55
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.fact_id:
            raise ValueError("fact_id must be non-empty")
        if not self.fact_text:
            raise ValueError("fact_text must be non-empty")
        if not 0.0 <= self.threshold <= 1.0:
            raise ValueError(f"threshold must be in [0, 1], got {self.threshold}")
        self.threshold = float(self.threshold)

    def to_dict(self) -> dict[str, Any]:
        return {
            "fact_id": self.fact_id,
            "fact_text": self.fact_text,
            "applies_when": self.applies_when,
            "not_when": self.not_when,
            "threshold": self.threshold,
            "metadata": dict(self.metadata),
        }

    @classmethod
    def from_dict(cls, obj: dict[str, Any]) -> "ExactFactEntry":
        return cls(
            fact_id=str(obj["fact_id"]),
            fact_text=str(obj["fact_text"]),
            applies_when=str(obj.get("applies_when", "")),
            not_when=str(obj.get("not_when", "")),
            threshold=float(obj.get("threshold", 0.55)),
            metadata=dict(obj.get("metadata") or {}),
        )


def _score_gate_probs(
    gate: LayerHiddenRelevanceGate,
    hidden_states: torch.Tensor,
    *,
    is_hc: bool = False,
) -> torch.Tensor:
    """Score a single prompt ``[T, D]`` / ``[T, S, D]`` / ``[D]`` -> ``[N_lessons]`` probs."""
    x = hidden_states
    if x.ndim == 3 and is_hc:
        x = x.mean(dim=1)
    if gate.pool_mode == "window_max":
        if x.ndim == 1:
            x = x.unsqueeze(0)
        return gate.score_sequence_tensor(x)[0].detach().float()
    if x.ndim == 2:
        last_h, mean_h = x[-1], x.mean(dim=0)
        feat = (
            extract_prompt_feature(last_h, mean_h)
            if gate.feature_dim == 2 * int(last_h.shape[-1])
            else extract_prompt_feature(last_h)
        )
    else:
        feat = extract_prompt_feature(x)
    return gate.score_tensor(feat).detach().float()


class ExactFactStore:
    """Gated verbatim micro-recall store sharing ``LayerHiddenRelevanceGate``."""

    def __init__(
        self,
        feature_dim: int | None = None,
        *,
        gate: LayerHiddenRelevanceGate | None = None,
        pool_mode: str = "window_max",
        window_size: int = 8,
        window_stride: int = 2,
        device: str | torch.device = "cpu",
    ) -> None:
        if gate is None:
            if feature_dim is None:
                raise ValueError("Provide either gate or feature_dim")
            gate = LayerHiddenRelevanceGate(
                feature_dim=int(feature_dim),
                pool_mode=pool_mode,
                window_size=window_size,
                window_stride=window_stride,
                device=device,
            )
        self.gate = gate
        self.entries: dict[str, ExactFactEntry] = {}

    def add_fact(self, entry: ExactFactEntry, gate_entry: LessonGateEntry) -> None:
        if gate_entry.lesson_id != entry.fact_id:
            gate_entry = LessonGateEntry(
                lesson_id=entry.fact_id,
                weight=gate_entry.weight,
                bias=gate_entry.bias,
                threshold=entry.threshold,
                gain_active=gate_entry.gain_active,
                layer_id=gate_entry.layer_id,
                metadata=gate_entry.metadata,
            )
        self.entries[entry.fact_id] = entry
        self.gate.add_entry(gate_entry)

    def remove_fact(self, fact_id: str) -> bool:
        removed = self.entries.pop(fact_id, None) is not None
        self.gate.remove_lesson(fact_id)
        return removed

    def select_facts(
        self,
        hidden_states: torch.Tensor,
        *,
        max_facts: int = 4,
        is_hc: bool = False,
    ) -> list[tuple[ExactFactEntry, float]]:
        if not self.entries or not self.gate.lesson_order or max_facts <= 0:
            return []
        probs = _score_gate_probs(self.gate, hidden_states, is_hc=is_hc).tolist()
        hits: list[tuple[ExactFactEntry, float]] = []
        for lid, p in zip(self.gate.lesson_order, probs):
            entry = self.entries.get(lid)
            if entry is not None and float(p) >= entry.threshold:
                hits.append((entry, float(p)))
        hits.sort(key=lambda pair: pair[1], reverse=True)
        return hits[: int(max_facts)]

    @staticmethod
    def format_micro_recall(selected: Sequence[tuple[ExactFactEntry, float]]) -> str:
        """Return ``""`` (0 tokens!) when empty, else a compact verbatim memory block."""
        if not selected:
            return ""
        lines = ["[Verified Memory]"]
        for entry, _ in selected:
            lines.append(f"- {entry.fact_text}")
        return "\n".join(lines)

    def to_dict(self) -> dict[str, Any]:
        return {
            "format": "uam-exact-fact-store/v1",
            "entries": {fid: e.to_dict() for fid, e in self.entries.items()},
            "gate_state": self.gate.gate_state_dict(),
        }

    @classmethod
    def from_dict(
        cls,
        payload: dict[str, Any],
        *,
        device: str | torch.device = "cpu",
    ) -> "ExactFactStore":
        if payload.get("format") != "uam-exact-fact-store/v1":
            raise ValueError(f"Unsupported ExactFactStore format: {payload.get('format')!r}")
        gs = payload["gate_state"]
        gate = LayerHiddenRelevanceGate(
            feature_dim=int(gs["feature_dim"]),
            pool_mode=str(gs.get("pool_mode", "window_max")),
            window_size=int(gs.get("window_size", 8)),
            window_stride=int(gs.get("window_stride", 2)),
            device=device,
        )
        gate.load_gate_state_dict(gs)
        store = cls(gate=gate)
        for fid, raw in payload.get("entries", {}).items():
            store.entries[fid] = ExactFactEntry.from_dict(raw)
        return store


@dataclass(frozen=True)
class DualModeRouteResult:
    """Unified routing decision across Sinter behavior KV rows & exact-fact recall."""

    active_behavior_ids: list[str]
    behavior_row_biases: torch.Tensor | None
    active_facts: list[tuple[ExactFactEntry, float]]
    micro_recall_text: str
    extra_prompt_tokens_est: int
    latency_us: float


class DualModeMemoryRouter:
    """Routes each turn across behavior KV rows (0 prompt tok) & exact-fact micro-recall."""

    def __init__(
        self,
        *,
        behavior_runtime: "UniversalMemoryServingRuntime | None" = None,
        behavior_ball: MemoryBall | None = None,
        behavior_gate: LayerHiddenRelevanceGate | None = None,
        exact_fact_store: ExactFactStore | None = None,
        layer_id: int | None = None,
        max_rows: int | None = None,
        bus_agc: bool = True,
        agc_knee: float = 1.0,
        soft_knee: bool = True,
    ) -> None:
        self.behavior_runtime = behavior_runtime
        self._behavior_ball = behavior_ball
        self._behavior_gate = behavior_gate
        self.exact_fact_store = exact_fact_store
        self.layer_id = layer_id
        self.max_rows = max_rows
        self.bus_agc = bool(bus_agc)
        self.agc_knee = float(agc_knee)
        self.soft_knee = bool(soft_knee)

    def _get_behavior_pair(self) -> tuple[MemoryBall | None, LayerHiddenRelevanceGate | None, int | None]:
        if self.behavior_runtime is not None:
            lid = self.layer_id if self.layer_id is not None else next(iter(self.behavior_runtime.layers))
            return self.behavior_runtime.ball, self.behavior_runtime.gate, int(lid)
        lid = self.layer_id
        if lid is None and self._behavior_ball is not None:
            lid = self._behavior_ball.layer_ids[0]
        return self._behavior_ball, self._behavior_gate, lid

    @torch.no_grad()
    def route_turn(
        self,
        hidden_states: torch.Tensor,
        *,
        max_facts: int = 4,
        is_hc: bool = False,
    ) -> DualModeRouteResult:
        """Evaluate both behavior gate and exact-fact gate in one fast pass."""
        t0 = time.perf_counter()
        active_behavior_ids: list[str] = []
        behavior_row_biases: torch.Tensor | None = None

        ball, b_gate, lid = self._get_behavior_pair()
        if ball is not None and b_gate is not None and lid is not None:
            probs = _score_gate_probs(b_gate, hidden_states, is_hc=is_hc)
            for idx, lesson_id in enumerate(b_gate.lesson_order):
                sp = ball.spans.get(lesson_id)
                if sp is not None and sp.layer_id == lid:
                    if float(probs[idx].item()) >= float(b_gate._thresholds[idx].item()):
                        active_behavior_ids.append(lesson_id)
            width = self.max_rows
            if width is None and self.behavior_runtime is not None and lid in self.behavior_runtime.layers:
                width = self.behavior_runtime.layers[lid].pool.max_rows
            if width is None:
                width = ball.layer_row_count(lid)
            behavior_row_biases = b_gate.to_row_gain_bias_from_probs(
                probs.unsqueeze(0),
                ball,
                lid,
                max_rows=width,
                bus_agc=self.bus_agc,
                agc_knee=self.agc_knee,
                soft_knee=self.soft_knee,
            ).squeeze(0)

        active_facts: list[tuple[ExactFactEntry, float]] = []
        micro_recall = ""
        if self.exact_fact_store is not None:
            active_facts = self.exact_fact_store.select_facts(
                hidden_states, max_facts=max_facts, is_hc=is_hc
            )
            micro_recall = ExactFactStore.format_micro_recall(active_facts)

        est_tokens = 0 if not micro_recall else max(1, (len(micro_recall) + 3) // 4)
        latency_us = (time.perf_counter() - t0) * 1e6
        return DualModeRouteResult(
            active_behavior_ids=active_behavior_ids,
            behavior_row_biases=behavior_row_biases,
            active_facts=active_facts,
            micro_recall_text=micro_recall,
            extra_prompt_tokens_est=est_tokens,
            latency_us=float(latency_us),
        )
