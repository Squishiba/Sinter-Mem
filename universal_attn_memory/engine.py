# SPDX-License-Identifier: Apache-2.0
"""Unified Serving-Agnostic Facade: ``SinterEngine`` & ``SinterServingAdapter``.

Drop-in across any inference runtime:
- HuggingFace ``transformers`` / pure PyTorch (``adapters/hf_transformers.py``)
- Upstream ``vLLM`` / ``SGLang`` (``adapters/vllm_sglang.py``)
- Zero-Python ``llama.cpp`` / ``ggml`` C99 via ``export_sinter_bin(...)`` + ``c/sinter_ggml.h``
"""

from __future__ import annotations

from dataclasses import dataclass, field
import pathlib
from typing import Any, Protocol, Sequence, runtime_checkable

import torch

from .adapter import GenericGQAMemoryAdapter, MemoryAttentionAdapter
from .admission_head import AdmissionDecision, LessonAdmissionHead
from .auto_mint import AutoMintController
from .consolidator import AnalyticProjectionConsolidator
from .dual_mode import ExactFactEntry, ExactFactStore
from .lifecycle import MemoryLifecycleManager
from .memory_ball import LessonSpec
from .relevance_gate import LayerHiddenRelevanceGate, LessonGateEntry
from .scalable_index import ActiveSlotSinterRuntime
from .serving_hook import MemoryBallBundle
from .sinter_bin import export_sinter_bin as _export_sinter_bin
from .skills import SkillEntry, SkillRouter


@runtime_checkable
class SinterServingAdapter(Protocol):
    """Minimal 3-hook contract any serving stack implements to host Sinter."""

    def on_prefill_hidden(self, req_id: str, hidden_states: torch.Tensor, **kwargs: Any) -> Any: ...

    def apply_kv_injection(self, *args: Any, **kwargs: Any) -> Any: ...

    def format_micro_recall(self, micro_recall_text: str) -> str: ...


@dataclass(frozen=True)
class SinterTurnResult:
    """Unified telemetry returned by ``SinterEngine.prepare_turn(...)``."""

    active_behavior_ids: list[str]
    active_fact_ids: list[str]
    micro_recall_text: str
    agc_shift: float
    active_rows: int
    lookup_ms: float
    sinter_ms: float
    admission_decision: AdmissionDecision | None = None
    mode_used: str = "brute_force"
    clusters_scanned: int = 0
    lessons_scored: int = 0
    active_skill_ids: list[str] = field(default_factory=list)
    maybe_skill_ids: list[str] = field(default_factory=list)
    skill_context_text: str = ""
    skill_probs: dict[str, float] = field(default_factory=dict)
    extra: dict[str, Any] = field(default_factory=dict)


class SinterEngine:
    """Top-level serving-agnostic controller wrapping runtime, index, facts & admission."""

    def __init__(
        self,
        adapter: MemoryAttentionAdapter,
        *,
        max_active: int = 4,
        rows_per_lesson: int = 8,
        num_slots: int = 8,
        max_batch_tokens: int = 512,
        device: str | torch.device = "cpu",
        consolidator: AnalyticProjectionConsolidator | None = None,
        exact_fact_store: ExactFactStore | None = None,
        admission_head: LessonAdmissionHead | None = None,
        auto_mint_controller: AutoMintController | None = None,
        lifecycle: MemoryLifecycleManager | None = None,
        skill_router: SkillRouter | None = None,
        model_fingerprint: str | None = None,
        ivf_min_lessons: int = 128,
        nprobe: int = 8,
        force_ivf: bool = False,
        agc_knee: float = 1.0,
        soft_knee: bool = False,
        pool_mode: str = "window_max",
        window_size: int = 8,
        window_stride: int = 2,
        admission_threshold: float = 0.65,
    ) -> None:
        self.adapter = adapter
        self.device = torch.device(device)
        self.exact_fact_store = exact_fact_store
        self.admission_head = admission_head
        self.auto_mint_controller = auto_mint_controller
        self.lifecycle = lifecycle
        self.skill_router = skill_router
        self.model_fingerprint = model_fingerprint
        self.admission_threshold = float(admission_threshold)
        self.runtime = ActiveSlotSinterRuntime(
            adapter,
            max_active=max_active,
            rows_per_lesson=rows_per_lesson,
            num_slots=num_slots,
            max_batch_tokens=max_batch_tokens,
            device=device,
            consolidator=consolidator,
            ivf_min_lessons=ivf_min_lessons,
            nprobe=nprobe,
            force_ivf=force_ivf,
            agc_knee=agc_knee,
            soft_knee=soft_knee,
            pool_mode=pool_mode,
            window_size=window_size,
            window_stride=window_stride,
        )

    @property
    def layer_id(self) -> int:
        return int(self.adapter.layer_id)

    @property
    def index(self):
        return self.runtime.index

    @property
    def pool(self):
        return self.runtime.pool

    @property
    def gate(self) -> LayerHiddenRelevanceGate | None:
        return self.runtime.gate

    @classmethod
    def from_bundle(
        cls,
        path_or_bundle: str | pathlib.Path | MemoryBallBundle,
        adapter: MemoryAttentionAdapter | None = None,
        *,
        device: str | torch.device = "cpu",
        max_active: int = 4,
        num_slots: int = 8,
        **kwargs: Any,
    ) -> "SinterEngine":
        """Build a ``SinterEngine`` directly from a ``.ball.pt`` ``MemoryBallBundle``."""
        bundle = (
            path_or_bundle
            if isinstance(path_or_bundle, MemoryBallBundle)
            else MemoryBallBundle.load(path_or_bundle)
        )
        if adapter is None:
            info = bundle.adapter_info
            adapter = GenericGQAMemoryAdapter(
                layer_id=int(info["layer_id"]),
                num_q_heads=int(info["num_q_heads"]),
                num_kv_heads=int(info["num_kv_heads"]),
                head_dim=int(info["head_dim"]),
                v_head_dim=int(info["v_head_dim"]),
                kv_dtype=str(info["kv_dtype"]),
                rope_mode=str(info["rope_mode"]),
            )
        bundle.validate(expected_adapter=adapter)
        ball, gate = bundle.materialize(device=device)
        if bundle.raw_lessons is None:
            raise ValueError("Bundle must include raw_lessons to populate SinterEngine")
        rows_r = max((int(sp.keys.shape[0]) for sp in bundle.raw_lessons.values()), default=8)
        pool_mode = gate.pool_mode if gate is not None else "window_max"
        w_sz = gate.window_size if gate is not None else 8
        w_st = gate.window_stride if gate is not None else 2
        engine = cls(
            adapter,
            max_active=max_active,
            rows_per_lesson=rows_r,
            num_slots=num_slots,
            device=device,
            pool_mode=pool_mode,
            window_size=w_sz,
            window_stride=w_st,
            **kwargs,
        )
        if gate is not None:
            for lid in gate.lesson_order:
                if lid in ball.lessons:
                    engine.add_behavior_lesson(ball.lessons[lid], gate.entries[lid])
        return engine

    def set_model_fingerprint(self, model_fingerprint: str | None) -> None:
        self.model_fingerprint = model_fingerprint

    def add_behavior_lesson(
        self,
        spec: LessonSpec,
        gate_entry: LessonGateEntry,
        *,
        project_id: str | None = None,
        model_scope: str | None = None,
    ) -> None:
        self.runtime.add_lesson(spec, gate_entry)
        if self.lifecycle is not None:
            self.lifecycle.register(
                spec.lesson_id,
                memory_type="behavior",
                project_id=project_id,
                model_scope=model_scope,
            )

    def add_exact_fact(
        self,
        entry: ExactFactEntry,
        gate_entry: LessonGateEntry,
        *,
        project_id: str | None = None,
        model_scope: str | None = None,
    ) -> None:
        if self.exact_fact_store is None:
            self.exact_fact_store = ExactFactStore(
                feature_dim=int(gate_entry.weight.shape[0]),
                pool_mode=self.runtime.pool_mode,
                window_size=self.runtime.window_size,
                window_stride=self.runtime.window_stride,
                device=self.device,
            )
        self.exact_fact_store.add_fact(entry, gate_entry)
        if self.lifecycle is not None:
            self.lifecycle.register(
                entry.fact_id,
                memory_type="exact_fact",
                project_id=project_id,
                model_scope=model_scope,
            )

    def _is_in_project_scope(self, lesson_id: str, project_id: str | None) -> bool:
        if project_id is None or self.lifecycle is None:
            return True
        rec = self.lifecycle.records.get(lesson_id)
        if rec is None:
            return True
        return rec.project_id in ("global", project_id)

    def _is_in_model_scope(self, lesson_id: str, model_fingerprint: str | None) -> bool:
        if model_fingerprint is None or self.lifecycle is None:
            return True
        rec = self.lifecycle.records.get(lesson_id)
        if rec is None:
            return True
        return rec.model_scope in ("all", model_fingerprint)

    def add_skill(
        self,
        entry: SkillEntry,
        *,
        gate_entry: LessonGateEntry | None = None,
        project_id: str | None = None,
        model_scope: str | None = None,
    ) -> None:
        if self.skill_router is None:
            if gate_entry is None:
                raise ValueError("Provide skill_router on SinterEngine or supply gate_entry to infer feature_dim")
            self.skill_router = SkillRouter(
                feature_dim=int(gate_entry.weight.shape[0]),
                pool_mode=self.runtime.pool_mode,
                window_size=self.runtime.window_size,
                window_stride=self.runtime.window_stride,
                device=self.device,
            )
        if project_id is not None:
            entry.project_id = str(project_id)
        self.skill_router.add_skill(entry, gate_entry=gate_entry)
        if self.lifecycle is not None:
            self.lifecycle.register(
                entry.skill_id,
                memory_type="skill",
                pinned=entry.pinned,
                project_id=entry.project_id,
                model_scope=model_scope,
            )

    def remove_lesson(self, lesson_id: str) -> bool:
        removed_b = self.runtime.remove_lesson(lesson_id)
        removed_f = self.exact_fact_store.remove_fact(lesson_id) if self.exact_fact_store else False
        removed_s = self.skill_router.remove_skill(lesson_id) if self.skill_router else False
        return bool(removed_b or removed_f or removed_s)

    def prepare_turn(
        self,
        hidden_states: torch.Tensor | None = None,
        *,
        slot_idx: int = 0,
        turn_start_idx: int = 0,
        force_lesson_ids: Sequence[str] | None = None,
        project_id: str | None = None,
        model_fingerprint: str | None = None,
        user_text: str = "",
        session_id: str = "default",
        router_weight: torch.Tensor | None = None,
        mode: str = "exact_prune",
        nprobe: int | None = None,
        max_facts: int = 4,
        is_hc: bool = False,
    ) -> SinterTurnResult:
        """Select active behaviors + exact facts and JIT-sinter into fixed ``slot_idx``."""
        eff_model_fp = model_fingerprint if model_fingerprint is not None else self.model_fingerprint
        if project_id is not None and self.lifecycle is not None:
            self.lifecycle.record_turn(project_id)

        adm_dec: AdmissionDecision | None = None
        if self.admission_head is not None and hidden_states is not None:
            adm_dec = self.admission_head.decide(
                hidden_states, threshold=self.admission_threshold, is_hc=is_hc
            )

        need_scope_filter = (project_id is not None or eff_model_fp is not None) and self.lifecycle is not None
        if need_scope_filter and force_lesson_ids is None and hidden_states is not None:
            # Query candidates first so out-of-scope lessons never consume KV rows or AGC.
            qres = self.runtime.index.query_turn(
                hidden_states,
                turn_start_idx=turn_start_idx,
                window_size=(self.runtime.gate.window_size if self.runtime.gate is not None else self.runtime.window_size),
                window_stride=(self.runtime.gate.window_stride if self.runtime.gate is not None else self.runtime.window_stride),
                pool_mode=(self.runtime.gate.pool_mode if self.runtime.gate is not None else self.runtime.pool_mode),
                mode=mode,
                nprobe=nprobe,
                top_k=None,
                is_hc=is_hc,
            )
            in_scope_ids = [
                lid for lid in qres.active_lesson_ids
                if lid in self.runtime.library
                and self._is_in_project_scope(lid, project_id)
                and self._is_in_model_scope(lid, eff_model_fp)
            ][: self.runtime.max_active]
            sel = self.runtime.prepare_request(
                hidden_states,
                slot_idx=slot_idx,
                turn_start_idx=turn_start_idx,
                force_lesson_ids=in_scope_ids,
                router_weight=router_weight,
                mode=mode,
                nprobe=nprobe,
                is_hc=is_hc,
            )
        else:
            eff_force = (
                [
                    lid for lid in force_lesson_ids
                    if self._is_in_project_scope(lid, project_id) and self._is_in_model_scope(lid, eff_model_fp)
                ]
                if (force_lesson_ids is not None and need_scope_filter)
                else force_lesson_ids
            )
            sel = self.runtime.prepare_request(
                hidden_states,
                slot_idx=slot_idx,
                turn_start_idx=turn_start_idx,
                force_lesson_ids=eff_force,
                router_weight=router_weight,
                mode=mode,
                nprobe=nprobe,
                is_hc=is_hc,
            )

        active_fact_ids: list[str] = []
        micro_recall_text = ""
        if self.exact_fact_store is not None and hidden_states is not None:
            raw_hits = self.exact_fact_store.select_facts(
                hidden_states,
                max_facts=(max_facts if not need_scope_filter else max(max_facts, len(self.exact_fact_store.entries))),
                is_hc=is_hc,
            )
            hits = [
                (e, p) for e, p in raw_hits
                if self._is_in_project_scope(e.fact_id, project_id)
                and self._is_in_model_scope(e.fact_id, eff_model_fp)
            ][: max(0, int(max_facts))]
            active_fact_ids = [e.fact_id for e, _ in hits]
            micro_recall_text = ExactFactStore.format_micro_recall(hits)

        active_skill_ids: list[str] = []
        maybe_skill_ids: list[str] = []
        skill_context_text = ""
        skill_probs: dict[str, float] = {}
        if self.skill_router is not None and (hidden_states is not None or user_text):
            allowed_skills: list[str] | None = None
            if self.lifecycle is not None:
                allowed_skills = [
                    sid for sid in self.skill_router.skills
                    if (
                        (sid not in self.lifecycle.records or self.lifecycle.records[sid].status == "active")
                        and self._is_in_model_scope(sid, eff_model_fp)
                    )
                ]
            eff_proj = project_id or "global"
            if hidden_states is not None:
                sres = self.skill_router.route_hidden(
                    hidden_states,
                    user_text=user_text,
                    project_id=eff_proj,
                    session_id=session_id,
                    allowed_skill_ids=allowed_skills,
                    is_hc=is_hc,
                )
            else:
                sres = self.skill_router.route_text(
                    user_text,
                    project_id=eff_proj,
                    session_id=session_id,
                    allowed_skill_ids=allowed_skills,
                )
            active_skill_ids = list(sres.full_skill_ids)
            maybe_skill_ids = list(sres.maybe_skill_ids)
            skill_context_text = sres.injected_text
            skill_probs = dict(sres.probs)

        fired_all = list(sel.active_lesson_ids) + list(active_fact_ids) + list(active_skill_ids)
        if self.lifecycle is not None and fired_all:
            self.lifecycle.record_fire(fired_all, project_id=project_id)

        return SinterTurnResult(
            active_behavior_ids=list(sel.active_lesson_ids),
            active_fact_ids=active_fact_ids,
            micro_recall_text=micro_recall_text,
            agc_shift=sel.agc_shift,
            active_rows=sel.active_rows,
            lookup_ms=sel.lookup_ms,
            sinter_ms=sel.sinter_ms,
            admission_decision=adm_dec,
            mode_used=sel.mode_used,
            clusters_scanned=sel.clusters_scanned,
            lessons_scored=sel.lessons_scored,
            active_skill_ids=active_skill_ids,
            maybe_skill_ids=maybe_skill_ids,
            skill_context_text=skill_context_text,
            skill_probs=skill_probs,
        )

    def get_active_kv(self, slot_idx: int = 0) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return active ``(K [R, H_kv, D_k], V [R, H_kv, D_v], row_bias [R])`` for ``slot_idx``."""
        r = int(self.runtime.pool.lengths[slot_idx].item())
        k = self.runtime.pool.keys[slot_idx, :r]
        v = self.runtime.pool.values[slot_idx, :r]
        rb = self.runtime.pool.row_biases[slot_idx, :r]
        return k, v, rb

    def export_sinter_bin(
        self,
        path: str | pathlib.Path,
        *,
        model_hint: str = "",
        rope_mode: str = "nope",
        extra_metadata: dict[str, Any] | None = None,
    ) -> pathlib.Path:
        """Export this engine's behavior library + gate to a portable `.sinter.bin` file."""
        if self.runtime.gate is None:
            raise ValueError("Cannot export .sinter.bin without a populated relevance gate")
        cons = self.runtime.consolidator
        return _export_sinter_bin(
            path,
            layer_id=self.layer_id,
            lessons=self.runtime.library,
            gate=self.runtime.gate,
            model_hint=model_hint,
            rope_mode=rope_mode,
            ortho_strength=cons.ortho_strength,
            headroom_scale=cons.headroom_scale,
            extra_metadata=extra_metadata,
        )
