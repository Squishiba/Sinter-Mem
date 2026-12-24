# SPDX-License-Identifier: Apache-2.0
"""Stage 2 Async Self-Distill + Self-Veto + Instant Mint Coordinator.

Connects Stage 1 ``LessonAdmissionHead`` (~50 us hardware interrupt) to:
1. Optional deterministic hard-veto phrase check ("don't remember this", etc.).
2. Self-distillation callback ``distill_fn(prompt) -> raw_json`` (with a
   zero-dependency stdlib ``make_openai_distill_fn`` helper).
3. Robust JSON extraction & self-veto (``keep=False`` or ``scope="disposable"``).
4. ``LessonCompiler.admit_candidate(...)`` (native OFF_KL skip + duplicate
   cosine merge) -> portable ``lessons.jsonl`` append -> live zero-realloc
   ``UniversalMemoryServingRuntime.hot_add_lesson(...)``.
"""

from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
import hashlib
import json
import os
import pathlib
import re
import threading
import time
import urllib.request
from typing import Any, Callable, Sequence

import torch

from .adapter import MemoryAttentionAdapter
from .admission_head import AdmissionDecision, LessonAdmissionHead
from .compiler import CompileDecision, LessonCompiler, LessonSourceRecord
from .dual_mode import (
    MEMORY_TYPES,
    ExactFactEntry,
    ExactFactStore,
    classify_memory_type,
)
from .lifecycle import MemoryLifecycleManager
from .memory_ball import LessonSpec
from .relevance_gate import LessonGateEntry
from .serving_hook import MemoryBallBundle, UniversalMemoryServingRuntime

DISTILL_SYSTEM_PROMPT = (
    "You are a memory admission curator. Given a conversation turn (and optional "
    "prior assistant message or tool output), decide whether it contains a durable, "
    "reusable lesson, user preference, or durable compiler/API/tool/environment "
    "discovery appearing in TOOL_OUTPUT worth storing, OR an explicit request to "
    "replace or forget an existing memory. Reject ordinary green tool outputs, "
    "one-off instructions, temporary facts, and explicit requests not to remember. "
    "Return STRICT JSON only with keys: action ('add'|'replace'|'forget'), "
    "target_id (optional string ID of an existing memory when replacing/forgetting), "
    "keep (bool), scope ('durable_lesson'|'session'|'disposable'), "
    "memory_type ('behavior'|'exact_fact'), rule (concise imperative or verbatim fact "
    "string; may be empty for action='forget'), applies_when (string), "
    "not_when (string), reason (string). Use 'exact_fact' for specific "
    "digits/IPs/ports/URLs/names/dates/codenames and 'behavior' for reusable "
    "procedural or stylistic habits."
)

DEFAULT_HARD_VETO_PHRASES: tuple[str, ...] = (
    "don't remember this",
    "do not remember this",
    "don't save this",
    "do not save this",
    "forget this",
    "forget that",
    "just for this reply",
    "just for this one reply",
    "only for this message",
    "just for this message",
    "do not persist",
    "don't persist",
)


def build_distill_prompt(
    turn_text: str,
    prior_assistant_text: str | None = None,
    tool_output: str | None = None,
    existing_lessons: Sequence[tuple[str, str]] | None = None,
) -> str:
    """Format a turn (+ optional assistant/tool/existing memory context) for Stage-2."""
    parts: list[str] = [DISTILL_SYSTEM_PROMPT, ""]
    if existing_lessons:
        lines = [f"- [{lid}] {txt}" for lid, txt in existing_lessons]
        parts.append("EXISTING_MEMORIES:\n" + "\n".join(lines) + "\n")
    if prior_assistant_text:
        parts.append(f"PRIOR_ASSISTANT:\n{prior_assistant_text.strip()}\n")
    if tool_output:
        parts.append(f"TOOL_OUTPUT:\n{tool_output.strip()}\n")
    parts.append(f"USER_TURN:\n{turn_text.strip()}\n")
    parts.append("JSON:")
    return "\n".join(parts)


@dataclass(frozen=True)
class DistillCandidate:
    """Parsed JSON decision returned by the Stage-2 self-distillation model."""

    keep: bool
    scope: str  # "durable_lesson" | "session" | "disposable"
    rule: str
    applies_when: str = ""
    not_when: str = ""
    reason: str = ""
    memory_type: str = "behavior"
    action: str = "add"  # "add" | "replace" | "forget"
    target_id: str | None = None
    raw_text: str = ""


_FENCE_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL | re.IGNORECASE)


def _extract_json_object(raw_text: str) -> dict[str, Any] | None:
    text = raw_text.strip()
    if not text:
        return None
    # 1. Direct parse
    try:
        obj = json.loads(text)
        if isinstance(obj, dict):
            return obj
    except json.JSONDecodeError:
        pass
    # 2. Markdown code fence
    m = _FENCE_RE.search(text)
    if m:
        try:
            obj = json.loads(m.group(1))
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            pass
    # 3. Scan first '{' to matching '}' for prose-wrapped JSON
    start = text.find("{")
    while start != -1:
        depth = 0
        in_str = False
        esc = False
        for i in range(start, len(text)):
            ch = text[i]
            if esc:
                esc = False
                continue
            if ch == "\\" and in_str:
                esc = True
                continue
            if ch == '"':
                in_str = not in_str
                continue
            if in_str:
                continue
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    try:
                        obj = json.loads(text[start : i + 1])
                        if isinstance(obj, dict):
                            return obj
                    except json.JSONDecodeError:
                        break
        start = text.find("{", start + 1)
    return None


def parse_distill_response(raw_text: str) -> DistillCandidate | None:
    """Robustly parse Stage-2 JSON response; returns ``None`` if malformed or empty rule."""
    obj = _extract_json_object(raw_text)
    if obj is None or ("keep" not in obj and "action" not in obj):
        return None
    action = str(obj.get("action", "add")).strip().lower()
    if action not in ("add", "replace", "forget"):
        action = "add"
    raw_tid = obj.get("target_id")
    target_id = str(raw_tid).strip() if raw_tid is not None and str(raw_tid).strip() else None

    keep_raw = obj.get("keep", action in ("add", "replace"))
    if isinstance(keep_raw, str):
        keep = keep_raw.strip().lower() in ("true", "1", "yes")
    else:
        keep = bool(keep_raw)
    scope = str(obj.get("scope", "durable_lesson" if keep or action == "forget" else "disposable")).strip().lower()
    if scope not in ("durable_lesson", "session", "disposable"):
        scope = "durable_lesson" if keep else "disposable"
    rule = str(obj.get("rule", "")).strip()
    if action == "forget":
        if not target_id:
            return None
        mem_type = str(obj.get("memory_type") or "behavior").strip().lower()
        if mem_type not in MEMORY_TYPES:
            mem_type = "behavior"
    else:
        if keep and not rule:
            return None
        raw_mt = obj.get("memory_type")
        mem_type = classify_memory_type(rule, explicit_type=(str(raw_mt) if raw_mt is not None else None))
    return DistillCandidate(
        keep=keep,
        scope=scope,
        rule=rule,
        applies_when=str(obj.get("applies_when", "")).strip(),
        not_when=str(obj.get("not_when", "")).strip(),
        reason=str(obj.get("reason", "")).strip(),
        memory_type=mem_type,
        action=action,
        target_id=target_id,
        raw_text=raw_text,
    )


def has_hard_veto_phrase(
    text: str,
    phrases: Sequence[str] = DEFAULT_HARD_VETO_PHRASES,
) -> str | None:
    """Return matched hard-veto phrase (lowercased) or ``None``."""
    low = text.lower()
    for p in phrases:
        if p.lower() in low:
            return p
    return None


def make_openai_distill_fn(
    base_url: str,
    model: str,
    *,
    api_key: str | None = None,
    temperature: float = 0.0,
    max_tokens: int = 256,
    timeout_s: float = 30.0,
    extra_body: dict[str, Any] | None = None,
) -> Callable[[str], str]:
    """Zero-dependency stdlib OpenAI-compatible ``distill_fn`` callback."""
    url = base_url.rstrip("/") + "/v1/chat/completions"

    def _call(prompt: str) -> str:
        payload: dict[str, Any] = {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": float(temperature),
            "max_tokens": int(max_tokens),
        }
        if extra_body:
            payload.update(extra_body)
        headers = {"Content-Type": "application/json"}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        return str(data["choices"][0]["message"]["content"])

    return _call


@dataclass(frozen=True)
class AutoMintEvent:
    """Structured telemetry event emitted by ``AutoMintController.process_turn``."""

    triggered: bool
    admission: AdmissionDecision
    distilled: DistillCandidate | None = None
    vetoed: bool = False
    decision: CompileDecision | None = None
    lesson_id: str | None = None
    elapsed_ms: float = 0.0
    error: str | None = None
    action: str | None = None
    detail: dict[str, Any] = field(default_factory=dict)


def _auto_lesson_id(rule: str, prefix: str = "auto") -> str:
    digest = hashlib.sha1(rule.strip().lower().encode("utf-8")).hexdigest()[:8]
    return f"{prefix}_{digest}"


def _atomic_append_jsonl(path: pathlib.Path, record: LessonSourceRecord) -> bool:
    """Atomically append ``record`` to ``path`` if ``lesson_id`` is not already present."""
    path.parent.mkdir(parents=True, exist_ok=True)
    existing_lines: list[str] = []
    if path.exists():
        raw_lines = path.read_text(encoding="utf-8").splitlines()
        for line in raw_lines:
            stripped = line.strip()
            if not stripped:
                continue
            try:
                obj = json.loads(stripped)
                if str(obj.get("lesson_id") or obj.get("id") or "") == record.lesson_id:
                    return False
            except json.JSONDecodeError:
                pass
            existing_lines.append(line)
    existing_lines.append(json.dumps(record.to_dict(), ensure_ascii=False))
    tmp_path = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    tmp_path.write_text("\n".join(existing_lines) + "\n", encoding="utf-8")
    os.replace(tmp_path, path)
    return True


class AutoMintController:
    """2-stage hardware-interrupt -> async self-distill -> self-veto -> instant-mint loop."""

    def __init__(
        self,
        admission_head: LessonAdmissionHead,
        distill_fn: Callable[[str], str],
        compiler: LessonCompiler,
        *,
        admission_threshold: float = 0.65,
        include_session: bool = False,
        lessons_jsonl_path: str | pathlib.Path | None = None,
        bundle: MemoryBallBundle | None = None,
        runtime: UniversalMemoryServingRuntime | None = None,
        exact_fact_store: ExactFactStore | None = None,
        lifecycle: MemoryLifecycleManager | None = None,
        default_gain_active: float = 5.0,
        default_threshold: float = 0.55,
        enable_hard_veto: bool = True,
        hard_veto_phrases: Sequence[str] = DEFAULT_HARD_VETO_PHRASES,
        auto_slug_prefix: str = "auto",
    ) -> None:
        self.admission_head = admission_head
        self.distill_fn = distill_fn
        self.compiler = compiler
        self.admission_threshold = float(admission_threshold)
        self.include_session = bool(include_session)
        self.lessons_jsonl_path = (
            pathlib.Path(lessons_jsonl_path) if lessons_jsonl_path is not None else None
        )
        self.bundle = bundle
        self.runtime = runtime
        self.exact_fact_store = exact_fact_store
        self.lifecycle = lifecycle
        self.default_gain_active = float(default_gain_active)
        self.default_threshold = float(default_threshold)
        self.enable_hard_veto = bool(enable_hard_veto)
        self.hard_veto_phrases = tuple(hard_veto_phrases)
        self.auto_slug_prefix = str(auto_slug_prefix)
        self._lock = threading.RLock()
        self._executor: ThreadPoolExecutor | None = None

    def _get_executor(self) -> ThreadPoolExecutor:
        with self._lock:
            if self._executor is None:
                self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="uam-automint")
            return self._executor

    def close(self) -> None:
        with self._lock:
            if self._executor is not None:
                self._executor.shutdown(wait=True)
                self._executor = None

    def _remove_from_bundle_locked(self, target_id: str) -> bool:
        if self.bundle is None or self.bundle.raw_lessons is None:
            return False
        if target_id not in self.bundle.raw_lessons:
            return False
        ball, gate = self.bundle.materialize(device="cpu")
        removed = ball.remove_lesson(target_id)
        if gate is not None:
            gate.remove_lesson(target_id)
        if removed:
            ball.consolidate(self.compiler.consolidator)
        else:
            ball._dirty = False
        from .compiler import _adapter_from_bundle
        adapter = _adapter_from_bundle(self.bundle, self.compiler.layer_id)
        self.bundle = MemoryBallBundle.from_components(
            ball, adapter, gate, include_raw_lessons=True, metadata=self.bundle.metadata
        )
        return removed

    def _run_stage2(
        self,
        t0: float,
        adm: AdmissionDecision,
        turn_text: str,
        *,
        prior_assistant_text: str | None,
        tool_output: str | None,
        existing_lessons: Sequence[tuple[str, str]] | None = None,
        capture_rule_hidden_fn: Callable[[LessonSourceRecord], torch.Tensor] | None,
        measure_off_kl_fn: Callable[[LessonSourceRecord], float] | None,
        fallback_mint_fn: Callable[[LessonSourceRecord], tuple[LessonSpec, LessonGateEntry]] | None,
        router_weight: torch.Tensor | None,
        adapter: MemoryAttentionAdapter | None,
        w_k: torch.Tensor | None,
        w_v: torch.Tensor | None,
        k_norm_weight: torch.Tensor | None,
        runtime: UniversalMemoryServingRuntime | None,
    ) -> AutoMintEvent:
        try:
            prompt = build_distill_prompt(
                turn_text,
                prior_assistant_text=prior_assistant_text,
                tool_output=tool_output,
                existing_lessons=existing_lessons,
            )
            raw_resp = self.distill_fn(prompt)
            cand = parse_distill_response(raw_resp)
            if cand is None:
                return AutoMintEvent(
                    triggered=True,
                    admission=adm,
                    distilled=None,
                    vetoed=True,
                    elapsed_ms=(time.perf_counter() - t0) * 1e3,
                    error="malformed_distill_json",
                )

            eff_rt = runtime if runtime is not None else self.runtime

            # Reversible forget tombstone path (never hard-deletes JSONL history!).
            if cand.action == "forget" and cand.target_id:
                tid = cand.target_id
                with self._lock:
                    removed_fact = (
                        self.exact_fact_store.remove_fact(tid)
                        if self.exact_fact_store is not None
                        else False
                    )
                    removed_bundle = self._remove_from_bundle_locked(tid)
                    removed_rt = False
                    if eff_rt is not None and hasattr(eff_rt, "hot_remove_lesson"):
                        removed_rt = bool(eff_rt.hot_remove_lesson(tid, consolidator=self.compiler.consolidator))
                    if self.lifecycle is not None:
                        self.lifecycle.forget(tid, reason=cand.reason or "auto_mint_forget")
                        if self.lessons_jsonl_path is not None:
                            self.lifecycle.sync_jsonl(self.lessons_jsonl_path)
                return AutoMintEvent(
                    triggered=True,
                    admission=adm,
                    distilled=cand,
                    vetoed=False,
                    lesson_id=tid,
                    elapsed_ms=(time.perf_counter() - t0) * 1e3,
                    action="forget",
                    detail={
                        "removed_fact": removed_fact,
                        "removed_bundle": removed_bundle,
                        "removed_runtime": removed_rt,
                    },
                )

            scope_veto = cand.scope == "disposable" or (
                cand.scope == "session" and not self.include_session
            )
            if not cand.keep or scope_veto:
                return AutoMintEvent(
                    triggered=True,
                    admission=adm,
                    distilled=cand,
                    vetoed=True,
                    elapsed_ms=(time.perf_counter() - t0) * 1e3,
                    action=cand.action,
                )

            lid = _auto_lesson_id(cand.rule, prefix=self.auto_slug_prefix)
            rec = LessonSourceRecord(
                lesson_id=lid,
                lesson_text=cand.rule,
                applicable_prompts=([cand.applies_when] if cand.applies_when else []),
                near_miss_prompts=([cand.not_when] if cand.not_when else []),
                gain_active=self.default_gain_active,
                threshold=self.default_threshold,
                metadata={
                    "scope": cand.scope,
                    "memory_type": cand.memory_type,
                    "reason": cand.reason,
                    "source_turn": turn_text[:240],
                },
            )
            old_replace_id = cand.target_id if (cand.action == "replace" and cand.target_id and cand.target_id != lid) else None
            detail: dict[str, Any] = {}
            if old_replace_id is not None:
                detail["superseded"] = old_replace_id

            # Dual-Mode route: exact_fact -> ExactFactStore (verbatim micro-recall, zero KV loss!).
            if cand.memory_type == "exact_fact" and self.exact_fact_store is not None:
                with self._lock:
                    if self.compiler.writer is not None and capture_rule_hidden_fn is not None:
                        _, gate_entry = self.compiler.writer.mint_lesson(
                            lid,
                            capture_rule_hidden_fn(rec),
                            layer_id=self.compiler.layer_id,
                            threshold=self.default_threshold,
                            gain_active=0.0,
                            metadata={"memory_type": "exact_fact", "lesson_text": cand.rule},
                        )
                    elif fallback_mint_fn is not None:
                        _, gate_entry = fallback_mint_fn(rec)
                    else:
                        raise ValueError(
                            "exact_fact auto-mint requires (writer + capture_rule_hidden_fn) or fallback_mint_fn"
                        )
                    if self.lifecycle is not None:
                        conflicts = self.lifecycle.detect_conflicts(
                            gate_entry.weight,
                            cand.rule,
                            gate=self.exact_fact_store.gate,
                            exclude_ids=([old_replace_id] if old_replace_id else ()),
                        )
                        if conflicts:
                            detail["conflicts"] = [c.to_dict() for c in conflicts]
                    fact_entry = ExactFactEntry(
                        fact_id=lid,
                        fact_text=cand.rule,
                        applies_when=cand.applies_when,
                        not_when=cand.not_when,
                        threshold=self.default_threshold,
                        metadata=dict(rec.metadata),
                    )
                    if old_replace_id is not None:
                        self.exact_fact_store.remove_fact(old_replace_id)
                        if self.lifecycle is not None:
                            self.lifecycle.supersede(old_replace_id, lid, reason=cand.reason or "auto_mint_replace")
                    self.exact_fact_store.add_fact(fact_entry, gate_entry)
                    if self.lifecycle is not None:
                        self.lifecycle.register(lid, memory_type="exact_fact", reason=cand.action)
                    if self.lessons_jsonl_path is not None:
                        _atomic_append_jsonl(self.lessons_jsonl_path, rec)
                        if self.lifecycle is not None:
                            self.lifecycle.sync_jsonl(self.lessons_jsonl_path)
                dec = CompileDecision(
                    lesson_id=lid,
                    action="compiled_exact_fact",
                    elapsed_ms=(time.perf_counter() - t0) * 1e3,
                    reason="routed to ExactFactStore verbatim micro-recall",
                )
                return AutoMintEvent(
                    triggered=True,
                    admission=adm,
                    distilled=cand,
                    vetoed=False,
                    decision=dec,
                    lesson_id=lid,
                    elapsed_ms=(time.perf_counter() - t0) * 1e3,
                    action=cand.action,
                    detail=detail,
                )

            with self._lock:
                if old_replace_id is not None:
                    self._remove_from_bundle_locked(old_replace_id)
                    if eff_rt is not None and hasattr(eff_rt, "hot_remove_lesson"):
                        eff_rt.hot_remove_lesson(old_replace_id, consolidator=self.compiler.consolidator)
                    if self.lifecycle is not None:
                        self.lifecycle.supersede(old_replace_id, lid, reason=cand.reason or "auto_mint_replace")

                prev_gate_snapshot = None
                if self.lifecycle is not None and self.bundle is not None:
                    _, prev_gate_snapshot = self.bundle.materialize(device="cpu")

                if self.bundle is None:
                    new_bundle, report = self.compiler.compile_sources(
                        [rec],
                        get_lesson_hidden=capture_rule_hidden_fn,
                        measure_off_kl=measure_off_kl_fn,
                        fallback_mint=fallback_mint_fn,
                        router_weight=router_weight,
                        adapter=adapter,
                        w_k=w_k,
                        w_v=w_v,
                        k_norm_weight=k_norm_weight,
                    )
                    dec = report.decisions[0]
                else:
                    new_bundle, dec = self.compiler.admit_candidate(
                        rec,
                        self.bundle,
                        get_lesson_hidden=capture_rule_hidden_fn,
                        measure_off_kl=measure_off_kl_fn,
                        fallback_mint=fallback_mint_fn,
                        router_weight=router_weight,
                        adapter=adapter,
                        w_k=w_k,
                        w_v=w_v,
                        k_norm_weight=k_norm_weight,
                    )
                self.bundle = new_bundle

                target_id = dec.duplicate_of if dec.action == "merged_duplicate" and dec.duplicate_of else lid
                if self.lifecycle is not None and dec.action in ("compiled_writer", "compiled_fallback"):
                    self.lifecycle.register(target_id, memory_type="behavior", reason=cand.action)
                    if prev_gate_snapshot is not None and new_bundle.gate_state is not None:
                        raw_ge_chk = new_bundle.gate_state["entries"].get(target_id)
                        if raw_ge_chk is not None:
                            cw = torch.as_tensor(raw_ge_chk["weight"], dtype=torch.float32)
                            conflicts = self.lifecycle.detect_conflicts(
                                cw,
                                cand.rule,
                                gate=prev_gate_snapshot,
                                exclude_ids=([old_replace_id, target_id] if old_replace_id else [target_id]),
                            )
                            if conflicts:
                                detail["conflicts"] = [c.to_dict() for c in conflicts]

                # Persist to portable lessons.jsonl only when newly compiled (not skipped/dup).
                if (
                    self.lessons_jsonl_path is not None
                    and dec.action in ("compiled_writer", "compiled_fallback")
                ):
                    _atomic_append_jsonl(self.lessons_jsonl_path, rec)
                if self.lessons_jsonl_path is not None and self.lifecycle is not None:
                    self.lifecycle.sync_jsonl(self.lessons_jsonl_path)

                # Hot-update live serving runtime atomically with zero VRAM reallocation.
                if eff_rt is not None and dec.action in ("compiled_writer", "compiled_fallback", "merged_duplicate"):
                    assert new_bundle.raw_lessons is not None and new_bundle.gate_state is not None
                    spec = new_bundle.raw_lessons[target_id]
                    raw_ge = new_bundle.gate_state["entries"][target_id]
                    ge = LessonGateEntry(
                        lesson_id=target_id,
                        weight=torch.as_tensor(raw_ge["weight"], dtype=torch.float32),
                        bias=float(raw_ge["bias"]),
                        threshold=float(raw_ge["threshold"]),
                        gain_active=float(raw_ge["gain_active"]),
                        layer_id=raw_ge.get("layer_id"),
                        metadata=raw_ge.get("metadata"),
                    )
                    eff_rt.hot_add_lesson(
                        spec,
                        ge,
                        consolidator=self.compiler.consolidator,
                        router_weight=router_weight,
                    )

            return AutoMintEvent(
                triggered=True,
                admission=adm,
                distilled=cand,
                vetoed=False,
                decision=dec,
                lesson_id=target_id,
                elapsed_ms=(time.perf_counter() - t0) * 1e3,
                action=cand.action,
                detail=detail,
            )
        except Exception as exc:
            return AutoMintEvent(
                triggered=True,
                admission=adm,
                vetoed=True,
                elapsed_ms=(time.perf_counter() - t0) * 1e3,
                error=f"{type(exc).__name__}: {exc}",
            )

    def process_turn(
        self,
        hidden_states: torch.Tensor,
        turn_text: str,
        *,
        prior_assistant_text: str | None = None,
        tool_output: str | None = None,
        existing_lessons: Sequence[tuple[str, str]] | None = None,
        capture_rule_hidden_fn: Callable[[LessonSourceRecord], torch.Tensor] | None = None,
        measure_off_kl_fn: Callable[[LessonSourceRecord], float] | None = None,
        fallback_mint_fn: Callable[[LessonSourceRecord], tuple[LessonSpec, LessonGateEntry]] | None = None,
        router_weight: torch.Tensor | None = None,
        adapter: MemoryAttentionAdapter | None = None,
        w_k: torch.Tensor | None = None,
        w_v: torch.Tensor | None = None,
        k_norm_weight: torch.Tensor | None = None,
        runtime: UniversalMemoryServingRuntime | None = None,
        async_exec: bool = False,
        is_hc: bool = False,
    ) -> AutoMintEvent | Future[AutoMintEvent]:
        """Run Stage-1 admission interrupt; trigger Stage-2 distill+veto+mint when positive."""
        t0 = time.perf_counter()
        adm = self.admission_head.decide(
            hidden_states,
            threshold=self.admission_threshold,
            include_session=self.include_session,
            is_hc=is_hc,
        )
        if not adm.triggered:
            return AutoMintEvent(
                triggered=False,
                admission=adm,
                elapsed_ms=(time.perf_counter() - t0) * 1e3,
            )

        if self.enable_hard_veto:
            matched = has_hard_veto_phrase(turn_text, self.hard_veto_phrases)
            if matched is not None:
                return AutoMintEvent(
                    triggered=True,
                    admission=adm,
                    vetoed=True,
                    elapsed_ms=(time.perf_counter() - t0) * 1e3,
                    error=f"hard_veto:{matched}",
                )

        kwargs = dict(
            prior_assistant_text=prior_assistant_text,
            tool_output=tool_output,
            existing_lessons=existing_lessons,
            capture_rule_hidden_fn=capture_rule_hidden_fn,
            measure_off_kl_fn=measure_off_kl_fn,
            fallback_mint_fn=fallback_mint_fn,
            router_weight=router_weight,
            adapter=adapter,
            w_k=w_k,
            w_v=w_v,
            k_norm_weight=k_norm_weight,
            runtime=runtime,
        )
        if async_exec:
            return self._get_executor().submit(self._run_stage2, t0, adm, turn_text, **kwargs)
        return self._run_stage2(t0, adm, turn_text, **kwargs)
