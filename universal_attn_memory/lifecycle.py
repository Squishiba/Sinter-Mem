# SPDX-License-Identifier: Apache-2.0
"""Zero-Dreaming Memory Lifecycle, Pruning & Self-Healing Manager.

Tracks per-lesson status, usage telemetry, pinned protection, reversible
tombstones, domain-conflict detection, and online pushback self-healing:
- O(1) ``record_fire(...)`` telemetry updates with zero inference overhead.
- Pushback self-healing: strikes below ``quarantine_after`` apply an anchored
  CPU-only hard-negative BCE step to ONLY the offending lesson's independent
  gate row (zero perturbation to any sibling row) plus a threshold bump; strike
  ``quarantine_after`` auto-quarantines unpinned lessons with instant O(1)
  removal (``0.000000`` residual leak).
- Reversible tombstones (``archived``, ``quarantined``, ``superseded``,
  ``forgotten``) instead of irreversible hard deletes, with ``restore(...)``.
- Domain conflict detection separating true duplicates from contradictory
  rules sharing the same trigger cone.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import os
import pathlib
import threading
import time
from typing import TYPE_CHECKING, Any, Iterable, Sequence

import torch
from torch.nn import functional as F

from .compiler import _cosine_sim, _rule_text_similarity
from .relevance_gate import (
    LayerHiddenRelevanceGate,
    LessonGateEntry,
    extract_prompt_feature,
    extract_window_features,
)

if TYPE_CHECKING:
    from .dual_mode import ExactFactEntry
    from .engine import SinterEngine
    from .memory_ball import LessonSpec
    from .skills import SkillRouter
    from .store import LessonStore

LESSON_STATUSES: tuple[str, ...] = (
    "active",
    "archived",
    "quarantined",
    "superseded",
    "forgotten",
)
FADE_MODES: tuple[str, str] = ("fade_unused", "keep_forever")
LIFECYCLE_FORMAT = "uam-lifecycle/v1"


def _now_ts(now: float | None) -> float:
    return float(time.time() if now is None else now)


def _atomic_write_text(path: pathlib.Path, content: str) -> pathlib.Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + f".tmp.{os.getpid()}.{threading.get_ident()}")
    tmp_path.write_text(content, encoding="utf-8")
    os.replace(tmp_path, path)
    return path


@dataclass
class ProjectConfig:
    """Per-project activity clock and smart-timer fade settings."""

    project_id: str = "global"
    name: str = "Global"
    fade_mode: str = "fade_unused"
    active_turns: int = 0
    initial_stability_turns: float = 30.0
    growth_factor: float = 1.5
    max_stability_turns: float = 1000.0
    archive_threshold: float = 0.15
    created_at: float = field(default_factory=time.time)
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.project_id:
            raise ValueError("project_id must be non-empty")
        if self.fade_mode not in FADE_MODES:
            raise ValueError(f"Invalid fade_mode {self.fade_mode!r}; expected one of {FADE_MODES}")
        if int(self.active_turns) < 0:
            raise ValueError(f"active_turns must be >= 0, got {self.active_turns}")
        if float(self.initial_stability_turns) <= 0.0:
            raise ValueError(f"initial_stability_turns must be > 0, got {self.initial_stability_turns}")
        if float(self.growth_factor) < 1.0:
            raise ValueError(f"growth_factor must be >= 1.0, got {self.growth_factor}")
        if float(self.max_stability_turns) < float(self.initial_stability_turns):
            raise ValueError("max_stability_turns must be >= initial_stability_turns")
        if not 0.0 <= float(self.archive_threshold) <= 1.0:
            raise ValueError(f"archive_threshold must be in [0, 1], got {self.archive_threshold}")
        self.active_turns = int(self.active_turns)
        self.initial_stability_turns = float(self.initial_stability_turns)
        self.growth_factor = float(self.growth_factor)
        self.max_stability_turns = float(self.max_stability_turns)
        self.archive_threshold = float(self.archive_threshold)
        self.created_at = float(self.created_at)

    def to_dict(self) -> dict[str, Any]:
        return {
            "project_id": self.project_id,
            "name": self.name,
            "fade_mode": self.fade_mode,
            "active_turns": self.active_turns,
            "initial_stability_turns": self.initial_stability_turns,
            "growth_factor": self.growth_factor,
            "max_stability_turns": self.max_stability_turns,
            "archive_threshold": self.archive_threshold,
            "created_at": self.created_at,
            "metadata": dict(self.metadata),
        }

    @classmethod
    def from_dict(cls, obj: dict[str, Any]) -> "ProjectConfig":
        pid = str(obj.get("project_id") or "global")
        return cls(
            project_id=pid,
            name=str(obj.get("name") or pid.title()),
            fade_mode=str(obj.get("fade_mode", "fade_unused")),
            active_turns=int(obj.get("active_turns", 0)),
            initial_stability_turns=float(obj.get("initial_stability_turns", 30.0)),
            growth_factor=float(obj.get("growth_factor", 1.5)),
            max_stability_turns=float(obj.get("max_stability_turns", 1000.0)),
            archive_threshold=float(obj.get("archive_threshold", 0.15)),
            created_at=float(obj.get("created_at", time.time())),
            metadata=dict(obj.get("metadata") or {}),
        )


@dataclass
class LessonLifecycleRecord:
    """Mutable lifecycle metadata and audit trail for one lesson or exact fact."""

    lesson_id: str
    status: str = "active"
    memory_type: str = "behavior"
    pinned: bool = False
    created_at: float = field(default_factory=time.time)
    last_fired_at: float | None = None
    fire_count: int = 0
    pushback_count: int = 0
    superseded_by: str | None = None
    reason: str = ""
    project_id: str = "global"
    stability_turns: float = 30.0
    last_fired_turn: int = 0
    miss_count: int = 0
    custom_threshold: float | None = None
    model_scope: str = "all"
    history: list[dict[str, Any]] = field(default_factory=list)

    def __post_init__(self) -> None:
        if not self.lesson_id:
            raise ValueError("lesson_id must be non-empty")
        if self.status not in LESSON_STATUSES:
            raise ValueError(f"Invalid status {self.status!r}; expected one of {LESSON_STATUSES}")
        if not self.project_id:
            self.project_id = "global"
        if not self.model_scope:
            self.model_scope = "all"
        self.created_at = float(self.created_at)
        self.last_fired_at = None if self.last_fired_at is None else float(self.last_fired_at)
        self.fire_count = int(self.fire_count)
        self.pushback_count = int(self.pushback_count)
        self.miss_count = int(self.miss_count)
        self.custom_threshold = None if self.custom_threshold is None else float(self.custom_threshold)
        self.pinned = bool(self.pinned)
        self.stability_turns = max(1e-6, float(self.stability_turns))
        self.last_fired_turn = max(0, int(self.last_fired_turn))

    def _log(self, event: str, *, now: float, reason: str = "", **extra: Any) -> None:
        entry: dict[str, Any] = {"ts": float(now), "event": str(event)}
        if reason:
            entry["reason"] = str(reason)
        if extra:
            entry.update(extra)
        self.history.append(entry)

    def to_dict(self) -> dict[str, Any]:
        return {
            "lesson_id": self.lesson_id,
            "status": self.status,
            "memory_type": self.memory_type,
            "pinned": self.pinned,
            "created_at": self.created_at,
            "last_fired_at": self.last_fired_at,
            "fire_count": self.fire_count,
            "pushback_count": self.pushback_count,
            "miss_count": self.miss_count,
            "custom_threshold": self.custom_threshold,
            "superseded_by": self.superseded_by,
            "reason": self.reason,
            "project_id": self.project_id,
            "model_scope": self.model_scope,
            "stability_turns": self.stability_turns,
            "last_fired_turn": self.last_fired_turn,
            "history": list(self.history),
        }

    @classmethod
    def from_dict(cls, obj: dict[str, Any]) -> "LessonLifecycleRecord":
        lid = obj.get("lesson_id") or obj.get("id")
        if not lid:
            raise ValueError("LessonLifecycleRecord dict missing lesson_id")
        status = str(obj.get("status", "active"))
        if status not in LESSON_STATUSES:
            status = "active"
        last_fired = obj.get("last_fired_at")
        raw_ct = obj.get("custom_threshold")
        return cls(
            lesson_id=str(lid),
            status=status,
            memory_type=str(obj.get("memory_type", "behavior")),
            pinned=bool(obj.get("pinned", False)),
            created_at=float(obj.get("created_at", time.time())),
            last_fired_at=(None if last_fired is None else float(last_fired)),
            fire_count=int(obj.get("fire_count", 0)),
            pushback_count=int(obj.get("pushback_count", 0)),
            superseded_by=(None if obj.get("superseded_by") is None else str(obj["superseded_by"])),
            reason=str(obj.get("reason", "")),
            project_id=str(obj.get("project_id") or "global"),
            stability_turns=float(obj.get("stability_turns", 30.0)),
            last_fired_turn=int(obj.get("last_fired_turn", 0)),
            miss_count=int(obj.get("miss_count", 0)),
            custom_threshold=(None if raw_ct is None else float(raw_ct)),
            model_scope=str(obj.get("model_scope") or "all"),
            history=list(obj.get("history") or []),
        )


def compute_retention(record: LessonLifecycleRecord, project: ProjectConfig) -> float:
    """Pure project-activity timer retention in ``(0, 1]`` (never scales KV gain!)."""
    if record.pinned or project.fade_mode == "keep_forever":
        return 1.0
    dt = max(0, int(project.active_turns) - int(record.last_fired_turn))
    stab = max(float(record.stability_turns), 1e-6)
    return float(2.0 ** (-dt / stab))


@dataclass(frozen=True)
class ConflictCandidate:
    """Potential rule conflict sharing a high-cosine trigger cone with distinct text."""

    existing_id: str
    gate_cos: float
    text_sim: float
    existing_rule: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "existing_id": self.existing_id,
            "gate_cos": round(float(self.gate_cos), 6),
            "text_sim": round(float(self.text_sim), 6),
            "existing_rule": self.existing_rule,
        }


@dataclass(frozen=True)
class LifecycleReport:
    """Summary returned by ``MemoryLifecycleManager.prune_stale(...)``."""

    archived_ids: list[str]
    kept_ids: list[str]
    pinned_protected_ids: list[str]
    dry_run: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "archived_ids": list(self.archived_ids),
            "kept_ids": list(self.kept_ids),
            "pinned_protected_ids": list(self.pinned_protected_ids),
            "dry_run": bool(self.dry_run),
        }


def _extract_negative_features_for_gate(
    gate: LayerHiddenRelevanceGate,
    hidden_states: torch.Tensor,
) -> torch.Tensor:
    """Return ``[C, D_feat]`` CPU float32 feature rows matching ``gate``'s pool mode."""
    x = hidden_states.detach().to(device="cpu", dtype=torch.float32)
    if gate.pool_mode == "window_max":
        if x.ndim == 1:
            x = x.unsqueeze(0)
        return extract_window_features(
            x,
            window_size=gate.window_size,
            window_stride=gate.window_stride,
            out_dtype=torch.float32,
        )
    if x.ndim == 3:
        x = x.mean(dim=1)
    if x.ndim == 2:
        last_h, mean_h = x[-1], x.mean(dim=0)
        feat = (
            extract_prompt_feature(last_h, mean_h)
            if gate.feature_dim == 2 * int(last_h.shape[-1])
            else extract_prompt_feature(last_h)
        )
        return feat.unsqueeze(0)
    if x.ndim == 1:
        return extract_prompt_feature(x).unsqueeze(0)
    raise ValueError(f"Unsupported hidden_states shape {tuple(hidden_states.shape)}")


class MemoryLifecycleManager:
    """Thread-safe lifecycle, pruning, conflict detection, and self-healing manager."""

    def __init__(
        self,
        records: dict[str, LessonLifecycleRecord] | None = None,
        *,
        store: "LessonStore | None" = None,
        load_from_store: bool = True,
        projects: dict[str, ProjectConfig] | None = None,
    ) -> None:
        self._lock = threading.RLock()
        self.store: "LessonStore | None" = store
        self.projects: dict[str, ProjectConfig] = dict(projects or {})
        if "global" not in self.projects:
            self.projects["global"] = ProjectConfig(project_id="global", name="Global")
        self.records: dict[str, LessonLifecycleRecord] = dict(records or {})
        if self.store is not None and load_from_store:
            for proj in self.store.list_projects():
                self.projects[proj.project_id] = proj
            for stored in self.store.list_lessons():
                if stored.lesson_id not in self.records:
                    self.records[stored.lesson_id] = stored.to_lifecycle_record()

    def configure_project(self, cfg: ProjectConfig) -> ProjectConfig:
        with self._lock:
            self.projects[cfg.project_id] = cfg
            if self.store is not None:
                self.store.put_project(cfg)
            return cfg

    def get_project(self, project_id: str) -> ProjectConfig:
        pid = str(project_id or "global")
        with self._lock:
            proj = self.projects.get(pid)
            if proj is None:
                proj = ProjectConfig(project_id=pid, name=pid.title())
                self.projects[pid] = proj
                if self.store is not None:
                    self.store.put_project(proj)
            return proj

    def list_projects(self) -> list[ProjectConfig]:
        with self._lock:
            return list(self.projects.values())

    def set_project(
        self,
        lesson_id: str,
        project_id: str,
        *,
        now: float | None = None,
    ) -> LessonLifecycleRecord:
        ts = _now_ts(now)
        with self._lock:
            proj = self.get_project(project_id)
            rec = self._ensure_record(lesson_id, now=ts)
            old_pid = rec.project_id
            rec.project_id = proj.project_id
            rec.last_fired_turn = proj.active_turns
            rec._log("set_project", now=ts, from_project=old_pid, to_project=proj.project_id)
            self._sync_record_to_store(
                rec,
                event_type="set_project",
                detail={"from_project": old_pid, "to_project": proj.project_id},
                ts=ts,
            )
            return rec

    def set_model_scope(
        self,
        lesson_id: str,
        model_scope: str,
        *,
        now: float | None = None,
    ) -> LessonLifecycleRecord:
        ts = _now_ts(now)
        scope = str(model_scope or "all").strip() or "all"
        with self._lock:
            rec = self._ensure_record(lesson_id, now=ts)
            old_scope = rec.model_scope
            rec.model_scope = scope
            rec._log("set_model_scope", now=ts, from_scope=old_scope, to_scope=scope)
            self._sync_record_to_store(
                rec,
                event_type="set_model_scope",
                detail={"from_scope": old_scope, "to_scope": scope},
                ts=ts,
            )
            return rec

    def record_turn(self, project_id: str = "global", *, delta: int = 1) -> int:
        pid = str(project_id or "global")
        with self._lock:
            proj = self.get_project(pid)
            proj.active_turns += int(delta)
            if proj.active_turns < 0:
                proj.active_turns = 0
            if self.store is not None:
                self.store.increment_project_turn(pid, delta=int(delta))
            return proj.active_turns

    def _sync_record_to_store(
        self,
        rec: LessonLifecycleRecord,
        *,
        event_type: str | None = None,
        detail: dict[str, Any] | None = None,
        ts: float | None = None,
    ) -> None:
        if self.store is None:
            return
        self.store.update_lifecycle(
            rec.lesson_id,
            memory_type=rec.memory_type,
            status=rec.status,
            pinned=rec.pinned,
            created_at=rec.created_at,
            last_fired_at=rec.last_fired_at,
            fire_count=rec.fire_count,
            pushback_count=rec.pushback_count,
            superseded_by=rec.superseded_by,
            reason=rec.reason,
            project_id=rec.project_id,
            stability_turns=rec.stability_turns,
            last_fired_turn=rec.last_fired_turn,
            miss_count=rec.miss_count,
            custom_threshold=rec.custom_threshold,
            model_scope=rec.model_scope,
        )
        if event_type is not None:
            self.store.append_event(rec.lesson_id, event_type, detail=detail, ts=ts)

    def register(
        self,
        lesson_id: str,
        *,
        memory_type: str = "behavior",
        pinned: bool = False,
        project_id: str | None = None,
        model_scope: str | None = None,
        stability_turns: float | None = None,
        now: float | None = None,
        reason: str = "registered",
    ) -> LessonLifecycleRecord:
        ts = _now_ts(now)
        with self._lock:
            existing = self.records.get(lesson_id)
            if existing is not None:
                existing.memory_type = str(memory_type)
                if pinned:
                    existing.pinned = True
                if project_id is not None and project_id != existing.project_id:
                    proj = self.get_project(project_id)
                    existing.project_id = proj.project_id
                    existing.last_fired_turn = proj.active_turns
                if model_scope is not None:
                    existing.model_scope = str(model_scope or "all").strip() or "all"
                if stability_turns is not None:
                    existing.stability_turns = max(1e-6, float(stability_turns))
                if existing.status != "active":
                    proj = self.get_project(existing.project_id)
                    existing.status = "active"
                    existing.pushback_count = 0
                    existing.superseded_by = None
                    existing.last_fired_turn = proj.active_turns
                    existing.reason = str(reason)
                    existing._log("re_registered", now=ts, reason=reason)
                    self._sync_record_to_store(existing, event_type="re_registered", detail={"reason": reason}, ts=ts)
                else:
                    self._sync_record_to_store(existing)
                return existing
            pid = str(project_id or "global")
            proj = self.get_project(pid)
            stab = float(proj.initial_stability_turns if stability_turns is None else stability_turns)
            mscope = str(model_scope or "all").strip() or "all"
            rec = LessonLifecycleRecord(
                lesson_id=lesson_id,
                status="active",
                memory_type=str(memory_type),
                pinned=bool(pinned),
                created_at=ts,
                reason=str(reason),
                project_id=proj.project_id,
                model_scope=mscope,
                stability_turns=stab,
                last_fired_turn=proj.active_turns,
            )
            rec._log("registered", now=ts, reason=reason)
            self.records[lesson_id] = rec
            self._sync_record_to_store(rec, event_type="registered", detail={"reason": reason, "project_id": proj.project_id}, ts=ts)
            return rec

    def _ensure_record(self, lesson_id: str, *, now: float) -> LessonLifecycleRecord:
        rec = self.records.get(lesson_id)
        if rec is None:
            rec = LessonLifecycleRecord(lesson_id=lesson_id, status="active", created_at=now)
            self.records[lesson_id] = rec
        return rec

    def pin(self, lesson_id: str, pinned: bool = True, *, now: float | None = None) -> LessonLifecycleRecord:
        ts = _now_ts(now)
        with self._lock:
            rec = self._ensure_record(lesson_id, now=ts)
            rec.pinned = bool(pinned)
            ev = "pin" if pinned else "unpin"
            rec._log(ev, now=ts)
            self._sync_record_to_store(rec, event_type=ev, ts=ts)
            return rec

    def active_ids(self) -> list[str]:
        with self._lock:
            return [lid for lid, rec in self.records.items() if rec.status == "active"]

    def list_by_status(self, status: str) -> list[LessonLifecycleRecord]:
        if status not in LESSON_STATUSES:
            raise ValueError(f"Invalid status {status!r}; expected one of {LESSON_STATUSES}")
        with self._lock:
            return [rec for rec in self.records.values() if rec.status == status]

    def record_fire(
        self,
        lesson_ids: Iterable[str],
        *,
        project_id: str | None = None,
        now: float | None = None,
    ) -> None:
        ts = _now_ts(now)
        fired_list: list[str] = []
        with self._lock:
            for lid in lesson_ids:
                rec = self.records.get(lid)
                if rec is None:
                    proj_new = self.get_project(project_id or "global")
                    rec = LessonLifecycleRecord(
                        lesson_id=lid,
                        status="active",
                        created_at=ts,
                        project_id=proj_new.project_id,
                        stability_turns=proj_new.initial_stability_turns,
                        last_fired_turn=proj_new.active_turns,
                    )
                    self.records[lid] = rec
                proj = self.get_project(rec.project_id)
                rec.fire_count += 1
                rec.last_fired_at = ts
                rec.last_fired_turn = proj.active_turns
                rec.stability_turns = min(
                    proj.max_stability_turns,
                    rec.stability_turns * proj.growth_factor,
                )
                fired_list.append(lid)
                if self.store is not None:
                    self.store.update_lifecycle(
                        rec.lesson_id,
                        fire_count=rec.fire_count,
                        last_fired_at=rec.last_fired_at,
                        last_fired_turn=rec.last_fired_turn,
                        stability_turns=rec.stability_turns,
                    )

    def get_retention(self, lesson_id: str) -> float:
        with self._lock:
            rec = self.records.get(lesson_id)
            if rec is None:
                return 0.0
            return compute_retention(rec, self.get_project(rec.project_id))

    def retention_map(self, *, project_id: str | None = None) -> dict[str, float]:
        with self._lock:
            out: dict[str, float] = {}
            for lid, rec in self.records.items():
                if rec.status != "active":
                    continue
                if project_id is not None and rec.project_id != project_id:
                    continue
                out[lid] = compute_retention(rec, self.get_project(rec.project_id))
            return out

    def _resolve_gate_and_engine_row(
        self,
        lesson_id: str,
        *,
        gate: LayerHiddenRelevanceGate | None,
        engine: "SinterEngine | None",
        skill_router: "SkillRouter | None" = None,
    ) -> tuple[LayerHiddenRelevanceGate | None, bool, "SkillRouter | None"]:
        """Return ``(target_gate, is_behavior_runtime_gate, target_skill_router)``."""
        eff_sr = skill_router if skill_router is not None else getattr(engine, "skill_router", None)
        if gate is not None and lesson_id in gate.entries:
            is_beh = bool(engine is not None and gate is engine.gate)
            sr_hit = eff_sr if (eff_sr is not None and gate is eff_sr.gate) else None
            return gate, is_beh, sr_hit
        if engine is not None:
            if engine.gate is not None and lesson_id in engine.gate.entries:
                return engine.gate, True, None
            if engine.exact_fact_store is not None and lesson_id in engine.exact_fact_store.gate.entries:
                return engine.exact_fact_store.gate, False, None
        if eff_sr is not None and lesson_id in eff_sr.gate.entries:
            return eff_sr.gate, False, eff_sr
        return None, False, None

    def record_pushback(
        self,
        lesson_id: str,
        *,
        hidden_states: torch.Tensor | None = None,
        engine: "SinterEngine | None" = None,
        gate: LayerHiddenRelevanceGate | None = None,
        skill_router: "SkillRouter | None" = None,
        tau_step: float = 0.06,
        max_tau: float = 0.85,
        quarantine_after: int = 3,
        neg_steps: int = 15,
        neg_lr: float = 0.25,
        anchor_lambda: float = 1.0,
        force_quarantine: bool = False,
        reason: str = "user_pushback",
        now: float | None = None,
    ) -> dict[str, Any]:
        """Handle user pushback: tighten ONLY the offending row, or auto-quarantine."""
        ts = _now_ts(now)
        with self._lock:
            rec = self._ensure_record(lesson_id, now=ts)
            rec.pushback_count += 1

            should_quarantine = (
                force_quarantine
                or (rec.pushback_count >= int(quarantine_after) and not rec.pinned)
            )
            if should_quarantine:
                rec.status = "quarantined"
                rec.reason = str(reason)
                rec._log(
                    "quarantined",
                    now=ts,
                    reason=reason,
                    pushback_count=rec.pushback_count,
                )
                removed = False
                if engine is not None:
                    removed = bool(engine.remove_lesson(lesson_id))
                elif skill_router is not None:
                    removed = bool(skill_router.remove_skill(lesson_id))
                self._sync_record_to_store(
                    rec,
                    event_type="quarantined",
                    detail={"reason": reason, "pushback_count": rec.pushback_count},
                    ts=ts,
                )
                return {
                    "lesson_id": lesson_id,
                    "action": "quarantined",
                    "status": rec.status,
                    "pushback_count": rec.pushback_count,
                    "removed_from_engine": removed,
                }

            pinned_protected = bool(rec.pushback_count >= int(quarantine_after) and rec.pinned)
            tightened = False
            old_threshold: float | None = None
            new_threshold: float | None = None
            neg_prob_before: float | None = None
            neg_prob_after: float | None = None

            target_gate, is_beh, target_sr = self._resolve_gate_and_engine_row(
                lesson_id, gate=gate, engine=engine, skill_router=skill_router
            )
            if target_gate is not None:
                entry = target_gate.entries[lesson_id]
                old_threshold = float(entry.threshold)
                new_threshold = float(min(float(max_tau), old_threshold + float(tau_step)))
                new_w = entry.weight.detach().to(device="cpu", dtype=torch.float32).clone()
                new_b = float(entry.bias)

                if hidden_states is not None:
                    x_neg = _extract_negative_features_for_gate(target_gate, hidden_states)
                    with torch.inference_mode(False):
                        w_orig = new_w.clone()
                        b_orig = torch.tensor(new_b, dtype=torch.float32)
                        w_param = new_w.clone().requires_grad_(True)
                        b_param = torch.tensor(new_b, dtype=torch.float32, requires_grad=True)
                        with torch.no_grad():
                            init_logits = x_neg @ w_param + b_param
                            neg_prob_before = float(torch.sigmoid(init_logits.max()).item())
                        zeros = torch.zeros_like(init_logits)
                        lr = float(neg_lr)
                        anc = float(anchor_lambda)
                        for _ in range(max(0, int(neg_steps))):
                            logits = x_neg @ w_param + b_param
                            bce = F.binary_cross_entropy_with_logits(logits, zeros, reduction="mean")
                            anchor = 0.5 * anc * ((w_param - w_orig) ** 2).sum() + 0.125 * anc * ((b_param - b_orig) ** 2)
                            loss = bce + anchor
                            loss.backward()
                            with torch.no_grad():
                                if w_param.grad is not None:
                                    w_param -= lr * w_param.grad
                                    w_param.grad.zero_()
                                if b_param.grad is not None:
                                    b_param -= lr * b_param.grad
                                    b_param.grad.zero_()
                        with torch.no_grad():
                            final_logits = x_neg @ w_param + b_param
                            neg_prob_after = float(torch.sigmoid(final_logits.max()).item())
                        new_w = w_param.detach().clone()
                        new_b = float(b_param.detach().item())

                updated = LessonGateEntry(
                    lesson_id=entry.lesson_id,
                    weight=new_w,
                    bias=new_b,
                    threshold=new_threshold,
                    gain_active=entry.gain_active,
                    layer_id=entry.layer_id,
                    metadata=(None if entry.metadata is None else dict(entry.metadata)),
                )
                target_gate.add_entry(updated)
                rec.custom_threshold = new_threshold
                if engine is not None:
                    if is_beh:
                        engine.index.add_lesson(updated)
                    elif engine.exact_fact_store is not None and lesson_id in engine.exact_fact_store.entries:
                        engine.exact_fact_store.entries[lesson_id].threshold = new_threshold
                if target_sr is not None and lesson_id in target_sr.skills:
                    target_sr.skills[lesson_id].tau_high = new_threshold
                tightened = True

            ev_name = "tightened" if tightened else "pushback"
            rec._log(
                ev_name,
                now=ts,
                reason=reason,
                pushback_count=rec.pushback_count,
                old_threshold=old_threshold,
                new_threshold=new_threshold,
                pinned_protected=pinned_protected,
            )
            self._sync_record_to_store(
                rec,
                event_type=ev_name,
                detail={
                    "reason": reason,
                    "pushback_count": rec.pushback_count,
                    "old_threshold": old_threshold,
                    "new_threshold": new_threshold,
                    "pinned_protected": pinned_protected,
                },
                ts=ts,
            )
            return {
                "lesson_id": lesson_id,
                "action": "tightened" if tightened else "pushback_recorded",
                "status": rec.status,
                "pushback_count": rec.pushback_count,
                "pinned_protected": pinned_protected,
                "old_threshold": old_threshold,
                "new_threshold": new_threshold,
                "neg_prob_before": neg_prob_before,
                "neg_prob_after": neg_prob_after,
            }

    def record_miss(
        self,
        lesson_id: str,
        *,
        hidden_states: torch.Tensor | None = None,
        engine: "SinterEngine | None" = None,
        gate: LayerHiddenRelevanceGate | None = None,
        skill_router: "SkillRouter | None" = None,
        tau_step: float = 0.05,
        min_tau: float = 0.15,
        pos_steps: int = 15,
        pos_lr: float = 0.25,
        anchor_lambda: float = 1.0,
        reason: str = "user_missed_fire",
        now: float | None = None,
    ) -> dict[str, Any]:
        """Symmetric mirror of ``record_pushback``: boost ONLY the offending row."""
        ts = _now_ts(now)
        with self._lock:
            rec = self._ensure_record(lesson_id, now=ts)
            rec.miss_count += 1

            boosted = False
            old_threshold: float | None = None
            new_threshold: float | None = None
            pos_prob_before: float | None = None
            pos_prob_after: float | None = None

            target_gate, is_beh, target_sr = self._resolve_gate_and_engine_row(
                lesson_id, gate=gate, engine=engine, skill_router=skill_router
            )
            if target_gate is not None:
                entry = target_gate.entries[lesson_id]
                old_threshold = float(entry.threshold)
                new_threshold = float(max(float(min_tau), old_threshold - float(tau_step)))
                new_w = entry.weight.detach().to(device="cpu", dtype=torch.float32).clone()
                new_b = float(entry.bias)

                if hidden_states is not None:
                    x_pos = _extract_negative_features_for_gate(target_gate, hidden_states)
                    with torch.inference_mode(False):
                        w_orig = new_w.clone()
                        b_orig = torch.tensor(new_b, dtype=torch.float32)
                        w_param = new_w.clone().requires_grad_(True)
                        b_param = torch.tensor(new_b, dtype=torch.float32, requires_grad=True)
                        with torch.no_grad():
                            init_logits = x_pos @ w_param + b_param
                            pos_prob_before = float(torch.sigmoid(init_logits.max()).item())
                        lr = float(pos_lr)
                        anc = float(anchor_lambda)
                        for _ in range(max(0, int(pos_steps))):
                            logits = x_pos @ w_param + b_param
                            peak = logits.max()
                            bce = F.binary_cross_entropy_with_logits(peak, torch.ones_like(peak))
                            anchor = 0.5 * anc * ((w_param - w_orig) ** 2).sum() + 0.125 * anc * ((b_param - b_orig) ** 2)
                            loss = bce + anchor
                            loss.backward()
                            with torch.no_grad():
                                if w_param.grad is not None:
                                    w_param -= lr * w_param.grad
                                    w_param.grad.zero_()
                                if b_param.grad is not None:
                                    b_param -= lr * b_param.grad
                                    b_param.grad.zero_()
                        with torch.no_grad():
                            final_logits = x_pos @ w_param + b_param
                            pos_prob_after = float(torch.sigmoid(final_logits.max()).item())
                        new_w = w_param.detach().clone()
                        new_b = float(b_param.detach().item())

                updated = LessonGateEntry(
                    lesson_id=entry.lesson_id,
                    weight=new_w,
                    bias=new_b,
                    threshold=new_threshold,
                    gain_active=entry.gain_active,
                    layer_id=entry.layer_id,
                    metadata=(None if entry.metadata is None else dict(entry.metadata)),
                )
                target_gate.add_entry(updated)
                rec.custom_threshold = new_threshold
                if engine is not None:
                    if is_beh:
                        engine.index.add_lesson(updated)
                    elif engine.exact_fact_store is not None and lesson_id in engine.exact_fact_store.entries:
                        engine.exact_fact_store.entries[lesson_id].threshold = new_threshold
                if target_sr is not None and lesson_id in target_sr.skills:
                    target_sr.skills[lesson_id].tau_high = new_threshold
                boosted = True

            rec._log(
                "miss_boost",
                now=ts,
                reason=reason,
                miss_count=rec.miss_count,
                old_threshold=old_threshold,
                new_threshold=new_threshold,
            )
            self._sync_record_to_store(
                rec,
                event_type="miss_boost",
                detail={
                    "reason": reason,
                    "miss_count": rec.miss_count,
                    "old_threshold": old_threshold,
                    "new_threshold": new_threshold,
                },
                ts=ts,
            )
            return {
                "lesson_id": lesson_id,
                "action": "miss_boosted" if boosted else "miss_recorded",
                "status": rec.status,
                "miss_count": rec.miss_count,
                "old_threshold": old_threshold,
                "new_threshold": new_threshold,
                "pos_prob_before": pos_prob_before,
                "pos_prob_after": pos_prob_after,
            }

    def reset_tuning(
        self,
        lesson_id: str,
        *,
        default_threshold: float | None = None,
        engine: "SinterEngine | None" = None,
        gate: LayerHiddenRelevanceGate | None = None,
        skill_router: "SkillRouter | None" = None,
        now: float | None = None,
    ) -> dict[str, Any]:
        """Reset a lesson/skill threshold back to its default and clear ``custom_threshold``."""
        ts = _now_ts(now)
        with self._lock:
            rec = self._ensure_record(lesson_id, now=ts)
            target_gate, is_beh, target_sr = self._resolve_gate_and_engine_row(
                lesson_id, gate=gate, engine=engine, skill_router=skill_router
            )
            if default_threshold is None:
                eff_default = 0.42 if (rec.memory_type == "skill" or target_sr is not None) else 0.50
            else:
                eff_default = float(default_threshold)
            rec.custom_threshold = None
            old_threshold: float | None = None
            if target_gate is not None:
                entry = target_gate.entries[lesson_id]
                old_threshold = float(entry.threshold)
                updated = LessonGateEntry(
                    lesson_id=entry.lesson_id,
                    weight=entry.weight.clone(),
                    bias=entry.bias,
                    threshold=eff_default,
                    gain_active=entry.gain_active,
                    layer_id=entry.layer_id,
                    metadata=(None if entry.metadata is None else dict(entry.metadata)),
                )
                target_gate.add_entry(updated)
                if engine is not None:
                    if is_beh:
                        engine.index.add_lesson(updated)
                    elif engine.exact_fact_store is not None and lesson_id in engine.exact_fact_store.entries:
                        engine.exact_fact_store.entries[lesson_id].threshold = eff_default
            if target_sr is not None and lesson_id in target_sr.skills:
                target_sr.skills[lesson_id].tau_high = None
            rec._log(
                "tuning_reset",
                now=ts,
                old_threshold=old_threshold,
                new_threshold=eff_default,
            )
            self._sync_record_to_store(
                rec,
                event_type="tuning_reset",
                detail={"old_threshold": old_threshold, "new_threshold": eff_default},
                ts=ts,
            )
            return {
                "lesson_id": lesson_id,
                "action": "tuning_reset",
                "old_threshold": old_threshold,
                "new_threshold": eff_default,
                "custom_threshold": None,
            }

    def _transition(
        self,
        lesson_id: str,
        target_status: str,
        *,
        engine: "SinterEngine | None" = None,
        reason: str = "",
        superseded_by: str | None = None,
        now: float | None = None,
    ) -> LessonLifecycleRecord:
        ts = _now_ts(now)
        with self._lock:
            rec = self._ensure_record(lesson_id, now=ts)
            rec.status = target_status
            rec.reason = str(reason)
            if superseded_by is not None:
                rec.superseded_by = str(superseded_by)
            rec._log(
                target_status,
                now=ts,
                reason=reason,
                **({"superseded_by": str(superseded_by)} if superseded_by is not None else {}),
            )
            if engine is not None:
                engine.remove_lesson(lesson_id)
            detail: dict[str, Any] = {}
            if reason:
                detail["reason"] = str(reason)
            if superseded_by is not None:
                detail["superseded_by"] = str(superseded_by)
            self._sync_record_to_store(rec, event_type=target_status, detail=detail, ts=ts)
            return rec

    def forget(
        self,
        lesson_id: str,
        *,
        engine: "SinterEngine | None" = None,
        reason: str = "user_forget",
        now: float | None = None,
    ) -> LessonLifecycleRecord:
        return self._transition(lesson_id, "forgotten", engine=engine, reason=reason, now=now)

    def supersede(
        self,
        old_id: str,
        new_id: str,
        *,
        engine: "SinterEngine | None" = None,
        reason: str = "superseded",
        now: float | None = None,
    ) -> LessonLifecycleRecord:
        return self._transition(
            old_id,
            "superseded",
            engine=engine,
            reason=reason,
            superseded_by=new_id,
            now=now,
        )

    def archive(
        self,
        lesson_id: str,
        *,
        engine: "SinterEngine | None" = None,
        reason: str = "manual_archive",
        now: float | None = None,
    ) -> LessonLifecycleRecord:
        return self._transition(lesson_id, "archived", engine=engine, reason=reason, now=now)

    def restore(
        self,
        lesson_id: str,
        *,
        spec: "LessonSpec | None" = None,
        gate_entry: LessonGateEntry | None = None,
        fact_entry: "ExactFactEntry | None" = None,
        engine: "SinterEngine | None" = None,
        reason: str = "restored",
        now: float | None = None,
    ) -> LessonLifecycleRecord:
        ts = _now_ts(now)
        with self._lock:
            rec = self._ensure_record(lesson_id, now=ts)
            prev_status = rec.status
            rec.status = "active"
            rec.pushback_count = 0
            rec.superseded_by = None
            rec.last_fired_turn = self.get_project(rec.project_id).active_turns
            rec.reason = str(reason)
            rec._log("restored", now=ts, reason=reason, previous_status=prev_status)
            if engine is not None and gate_entry is not None:
                if fact_entry is not None:
                    engine.add_exact_fact(fact_entry, gate_entry)
                elif spec is not None:
                    engine.add_behavior_lesson(spec, gate_entry)
            self._sync_record_to_store(
                rec,
                event_type="restored",
                detail={"reason": reason, "previous_status": prev_status},
                ts=ts,
            )
            return rec

    def detect_conflicts(
        self,
        candidate_weight: torch.Tensor,
        candidate_rule: str,
        *,
        gate: LayerHiddenRelevanceGate | None,
        rule_texts: dict[str, str] | None = None,
        conflict_cos_threshold: float = 0.85,
        max_duplicate_text_sim: float = 0.30,
        exclude_ids: Iterable[str] = (),
    ) -> list[ConflictCandidate]:
        """Flag active lessons with high gate cosine and low rule-text Jaccard similarity."""
        if gate is None or not gate.entries:
            return []
        excluded = set(exclude_ids)
        hits: list[ConflictCandidate] = []
        with self._lock:
            for existing_id, entry in gate.entries.items():
                if existing_id in excluded:
                    continue
                rec = self.records.get(existing_id)
                if rec is not None and rec.status != "active":
                    continue
                if entry.weight.shape != candidate_weight.shape:
                    continue
                cos = _cosine_sim(candidate_weight, entry.weight)
                if cos < float(conflict_cos_threshold):
                    continue
                existing_rule = ""
                if rule_texts and existing_id in rule_texts:
                    existing_rule = str(rule_texts[existing_id])
                elif entry.metadata:
                    existing_rule = str(
                        entry.metadata.get("lesson_text")
                        or entry.metadata.get("fact_text")
                        or ""
                    )
                if not existing_rule:
                    continue
                text_sim = _rule_text_similarity(candidate_rule, existing_rule)
                if text_sim < float(max_duplicate_text_sim):
                    hits.append(
                        ConflictCandidate(
                            existing_id=existing_id,
                            gate_cos=float(cos),
                            text_sim=float(text_sim),
                            existing_rule=existing_rule,
                        )
                    )
        hits.sort(key=lambda c: c.gate_cos, reverse=True)
        return hits

    def prune_stale(
        self,
        *,
        max_idle_days: float = 60.0,
        engine: "SinterEngine | None" = None,
        now: float | None = None,
        dry_run: bool = False,
    ) -> LifecycleReport:
        ts = _now_ts(now)
        max_idle_s = float(max_idle_days) * 86400.0
        archived_ids: list[str] = []
        kept_ids: list[str] = []
        pinned_protected_ids: list[str] = []
        with self._lock:
            for lid, rec in list(self.records.items()):
                if rec.status != "active":
                    continue
                last_active = rec.last_fired_at if rec.last_fired_at is not None else rec.created_at
                idle_s = ts - last_active
                if rec.pinned:
                    pinned_protected_ids.append(lid)
                    kept_ids.append(lid)
                elif idle_s > max_idle_s:
                    archived_ids.append(lid)
                    if not dry_run:
                        rec.status = "archived"
                        rec.reason = f"stale_idle_{idle_s / 86400.0:.1f}d"
                        rec._log("archived", now=ts, reason=rec.reason)
                        if engine is not None:
                            engine.remove_lesson(lid)
                        self._sync_record_to_store(
                            rec,
                            event_type="archived",
                            detail={"reason": rec.reason},
                            ts=ts,
                        )
                else:
                    kept_ids.append(lid)
        return LifecycleReport(
            archived_ids=archived_ids,
            kept_ids=kept_ids,
            pinned_protected_ids=pinned_protected_ids,
            dry_run=bool(dry_run),
        )

    def prune_faded(
        self,
        *,
        project_id: str | None = None,
        engine: "SinterEngine | None" = None,
        dry_run: bool = False,
        now: float | None = None,
    ) -> LifecycleReport:
        """Archive active lessons whose project-activity retention fell below threshold."""
        ts = _now_ts(now)
        archived_ids: list[str] = []
        kept_ids: list[str] = []
        pinned_protected_ids: list[str] = []
        with self._lock:
            for lid, rec in list(self.records.items()):
                if rec.status != "active":
                    continue
                if project_id is not None and rec.project_id != project_id:
                    continue
                proj = self.get_project(rec.project_id)
                if rec.pinned:
                    pinned_protected_ids.append(lid)
                    kept_ids.append(lid)
                    continue
                if proj.fade_mode == "keep_forever":
                    kept_ids.append(lid)
                    continue
                ret = compute_retention(rec, proj)
                if ret < proj.archive_threshold:
                    archived_ids.append(lid)
                    if not dry_run:
                        rec.status = "archived"
                        rec.reason = f"faded_ret_{ret:.3f}"
                        rec._log("archived", now=ts, reason=rec.reason, retention=round(ret, 4))
                        if engine is not None:
                            engine.remove_lesson(lid)
                        self._sync_record_to_store(
                            rec,
                            event_type="archived",
                            detail={"reason": rec.reason, "retention": round(ret, 4), "project_id": proj.project_id},
                            ts=ts,
                        )
                else:
                    kept_ids.append(lid)
        return LifecycleReport(
            archived_ids=archived_ids,
            kept_ids=kept_ids,
            pinned_protected_ids=pinned_protected_ids,
            dry_run=bool(dry_run),
        )

    def state_dict(self) -> dict[str, Any]:
        with self._lock:
            return {
                "format": LIFECYCLE_FORMAT,
                "projects": {pid: p.to_dict() for pid, p in self.projects.items()},
                "records": {lid: rec.to_dict() for lid, rec in self.records.items()},
            }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        if state.get("format") not in (None, LIFECYCLE_FORMAT):
            raise ValueError(f"Unsupported lifecycle format: {state.get('format')!r}")
        raw_projs = state.get("projects") or {}
        raw_recs = state.get("records", {})
        with self._lock:
            projs = {str(pid): ProjectConfig.from_dict(obj) for pid, obj in raw_projs.items()}
            if "global" not in projs:
                projs["global"] = ProjectConfig(project_id="global", name="Global")
            self.projects = projs
            self.records = {
                str(lid): LessonLifecycleRecord.from_dict(obj)
                for lid, obj in raw_recs.items()
            }

    def save_json(self, path: str | pathlib.Path) -> pathlib.Path:
        return _atomic_write_text(
            pathlib.Path(path),
            json.dumps(self.state_dict(), indent=2, ensure_ascii=False) + "\n",
        )

    @classmethod
    def load_json(cls, path: str | pathlib.Path) -> "MemoryLifecycleManager":
        data = json.loads(pathlib.Path(path).read_text(encoding="utf-8"))
        mgr = cls()
        mgr.load_state_dict(data)
        return mgr

    def sync_jsonl(self, jsonl_path: str | pathlib.Path) -> int:
        """Overlay lifecycle fields onto matching entries inside a ``lessons.jsonl`` file."""
        p = pathlib.Path(jsonl_path)
        if not p.exists():
            return 0
        raw_lines = p.read_text(encoding="utf-8").splitlines()
        out_lines: list[str] = []
        updated_count = 0
        with self._lock:
            for line in raw_lines:
                stripped = line.strip()
                if not stripped or stripped.startswith("#"):
                    out_lines.append(line)
                    continue
                try:
                    obj = json.loads(stripped)
                except json.JSONDecodeError:
                    out_lines.append(line)
                    continue
                lid = str(obj.get("lesson_id") or obj.get("id") or "")
                rec = self.records.get(lid)
                if rec is not None and isinstance(obj, dict):
                    obj["status"] = rec.status
                    obj["pinned"] = rec.pinned
                    obj["fire_count"] = rec.fire_count
                    obj["last_fired_at"] = rec.last_fired_at
                    obj["pushback_count"] = rec.pushback_count
                    obj["superseded_by"] = rec.superseded_by
                    obj["reason"] = rec.reason
                    updated_count += 1
                    out_lines.append(json.dumps(obj, ensure_ascii=False))
                else:
                    out_lines.append(line)
        _atomic_write_text(p, "\n".join(out_lines) + ("\n" if out_lines else ""))
        return updated_count

    def load_from_jsonl(self, jsonl_path: str | pathlib.Path, *, now: float | None = None) -> int:
        """Load or merge lifecycle fields from ``lessons.jsonl`` (backwards-compatible)."""
        p = pathlib.Path(jsonl_path)
        if not p.exists():
            return 0
        ts = _now_ts(now)
        loaded = 0
        with self._lock:
            for raw_line in p.read_text(encoding="utf-8").splitlines():
                stripped = raw_line.strip()
                if not stripped or stripped.startswith("#"):
                    continue
                try:
                    obj = json.loads(stripped)
                except json.JSONDecodeError:
                    continue
                if not isinstance(obj, dict):
                    continue
                lid = str(obj.get("lesson_id") or obj.get("id") or "")
                if not lid:
                    continue
                meta = obj.get("metadata") if isinstance(obj.get("metadata"), dict) else {}
                mt = str(obj.get("memory_type") or meta.get("memory_type") or "behavior")
                rec_payload = {
                    "lesson_id": lid,
                    "status": obj.get("status", "active"),
                    "memory_type": mt,
                    "pinned": obj.get("pinned", False),
                    "created_at": obj.get("created_at", ts),
                    "last_fired_at": obj.get("last_fired_at"),
                    "fire_count": obj.get("fire_count", 0),
                    "pushback_count": obj.get("pushback_count", 0),
                    "superseded_by": obj.get("superseded_by"),
                    "reason": obj.get("reason", ""),
                    "history": obj.get("history", []),
                }
                self.records[lid] = LessonLifecycleRecord.from_dict(rec_payload)
                loaded += 1
        return loaded
