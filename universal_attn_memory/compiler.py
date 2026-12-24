# SPDX-License-Identifier: Apache-2.0
"""Model-agnostic Lesson Compiler: portable lessons.jsonl -> <model>.ball.pt.

Treats human-readable lesson rules (``LessonSourceRecord`` in JSONL) as source
code and compiles them into a model-specific ``MemoryBallBundle`` (``.ball.pt``):
- Auto-skips lessons the base model already handles natively (``OFF_KL < threshold``).
- Mints ``(LessonSpec, LessonGateEntry)`` in milliseconds via ``LessonWriterHead``
  or via a caller-supplied ``fallback_mint`` callback for models without a writer.
- Detects near-duplicate lessons via ``gate_weight`` cosine similarity and merges /
  replaces them cleanly instead of stacking redundant rows.
- Consolidates all admitted lessons in one pass via ``AnalyticProjectionConsolidator``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import pathlib
import re
import time
from typing import Any, Callable, Sequence

import torch

from .adapter import GenericGQAMemoryAdapter, MemoryAttentionAdapter
from .consolidator import AnalyticProjectionConsolidator, BallConsolidator
from .lesson_writer import LessonWriterHead
from .memory_ball import LessonSpec, MemoryBall
from .relevance_gate import LayerHiddenRelevanceGate, LessonGateEntry
from .serving_hook import MemoryBallBundle


@dataclass
class LessonSourceRecord:
    """Portable lesson source entry compatible with POOL_v2 / custom_lessons.jsonl."""

    lesson_id: str
    lesson_text: str
    applicable_prompts: list[str] = field(default_factory=list)
    near_miss_prompts: list[str] = field(default_factory=list)
    family: str | None = None
    gain_active: float = 5.0
    threshold: float = 0.55
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.lesson_id:
            raise ValueError("lesson_id must be non-empty")
        if not self.lesson_text:
            raise ValueError("lesson_text must be non-empty")
        self.gain_active = float(self.gain_active)
        self.threshold = float(self.threshold)

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "lesson_id": self.lesson_id,
            "lesson_text": self.lesson_text,
            "applicable_prompts": list(self.applicable_prompts),
            "near_miss_prompts": list(self.near_miss_prompts),
            "gain_active": self.gain_active,
            "threshold": self.threshold,
        }
        if self.family is not None:
            out["family"] = self.family
        if self.metadata:
            out["metadata"] = dict(self.metadata)
        return out

    @classmethod
    def from_dict(cls, obj: dict[str, Any]) -> "LessonSourceRecord":
        lid = obj.get("lesson_id") or obj.get("id")
        text = obj.get("lesson_text") or obj.get("rule") or obj.get("text")
        if not lid or not text:
            raise ValueError(f"Lesson source record missing id/text: {sorted(obj.keys())}")
        app = obj.get("applicable_prompts", obj.get("applicable", obj.get("pos_prompts", [])))
        nm = obj.get("near_miss_prompts", obj.get("near_miss", obj.get("hard_neg_prompts", [])))
        known_keys = {
            "lesson_id", "id", "lesson_text", "rule", "text",
            "applicable_prompts", "applicable", "pos_prompts",
            "near_miss_prompts", "near_miss", "hard_neg_prompts",
            "family", "gain_active", "threshold", "metadata",
        }
        meta = dict(obj.get("metadata") or {})
        for k, v in obj.items():
            if k not in known_keys:
                meta[k] = v
        return cls(
            lesson_id=str(lid),
            lesson_text=str(text),
            applicable_prompts=[str(x) for x in app],
            near_miss_prompts=[str(x) for x in nm],
            family=(None if obj.get("family") is None else str(obj["family"])),
            gain_active=float(obj.get("gain_active", 5.0)),
            threshold=float(obj.get("threshold", 0.55)),
            metadata=meta,
        )


def load_lesson_sources_jsonl(path: str | pathlib.Path) -> list[LessonSourceRecord]:
    """Load portable ``LessonSourceRecord`` entries from a JSONL file."""
    records: list[LessonSourceRecord] = []
    with pathlib.Path(path).open("r", encoding="utf-8") as fh:
        for line_no, raw in enumerate(fh, start=1):
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON at {path}:{line_no}: {exc}") from exc
            if not isinstance(obj, dict):
                raise ValueError(f"Expected JSON object at {path}:{line_no}")
            records.append(LessonSourceRecord.from_dict(obj))
    return records


def save_lesson_sources_jsonl(
    path: str | pathlib.Path,
    records: Sequence[LessonSourceRecord],
) -> pathlib.Path:
    """Write ``LessonSourceRecord`` entries cleanly to a UTF-8 JSONL file."""
    p = pathlib.Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(rec.to_dict(), ensure_ascii=False) + "\n")
    return p


@dataclass(frozen=True)
class CompileDecision:
    """Per-lesson decision emitted by ``LessonCompiler``."""

    lesson_id: str
    action: str  # "compiled_writer" | "compiled_fallback" | "skipped_native" | "merged_duplicate"
    off_kl: float | None = None
    duplicate_of: str | None = None
    duplicate_cos: float | None = None
    elapsed_ms: float = 0.0
    reason: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "lesson_id": self.lesson_id,
            "action": self.action,
            "off_kl": self.off_kl,
            "duplicate_of": self.duplicate_of,
            "duplicate_cos": self.duplicate_cos,
            "elapsed_ms": round(self.elapsed_ms, 3),
            "reason": self.reason,
        }


@dataclass
class CompileReport:
    """Summary report produced by ``LessonCompiler.compile_sources``."""

    compiled_count: int
    skipped_native_count: int
    merged_duplicate_count: int
    total_ms: float
    decisions: list[CompileDecision] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "compiled_count": self.compiled_count,
            "skipped_native_count": self.skipped_native_count,
            "merged_duplicate_count": self.merged_duplicate_count,
            "total_ms": round(self.total_ms, 3),
            "decisions": [d.to_dict() for d in self.decisions],
        }


_RULE_STOPWORDS: frozenset[str] = frozenset({
    "always", "when", "never", "the", "a", "an", "to", "in", "for", "with",
    "you", "your", "this", "that", "is", "are", "be", "of", "on", "as", "by",
    "all", "must", "should",
})
_TOKEN_RE = re.compile(r"[a-z0-9_]+")


def _rule_text_similarity(text_a: str, text_b: str) -> float:
    """Stopword-filtered token-Jaccard similarity between two rule strings."""
    toks_a = {t for t in _TOKEN_RE.findall(text_a.lower()) if t not in _RULE_STOPWORDS}
    toks_b = {t for t in _TOKEN_RE.findall(text_b.lower()) if t not in _RULE_STOPWORDS}
    if not toks_a or not toks_b:
        return 0.0
    return len(toks_a & toks_b) / len(toks_a | toks_b)


def _cosine_sim(a: torch.Tensor, b: torch.Tensor, eps: float = 1e-12) -> float:
    af = a.detach().float().reshape(-1)
    bf = b.detach().float().reshape(-1)
    denom = float(af.norm().item()) * float(bf.norm().item())
    if denom <= eps:
        return 0.0
    return float(torch.dot(af, bf).item()) / denom


def _adapter_from_bundle(bundle: MemoryBallBundle, fallback_layer_id: int) -> MemoryAttentionAdapter:
    info = bundle.adapter_info
    return GenericGQAMemoryAdapter(
        layer_id=int(info.get("layer_id", fallback_layer_id)),
        num_q_heads=int(info["num_q_heads"]),
        num_kv_heads=int(info["num_kv_heads"]),
        head_dim=int(info["head_dim"]),
        v_head_dim=int(info["v_head_dim"]),
        kv_dtype=str(info["kv_dtype"]),
        rope_mode=str(info["rope_mode"]),
    )


class LessonCompiler:
    """Callback-driven, model-agnostic compiler from ``LessonSourceRecord`` to ``.ball.pt``."""

    def __init__(
        self,
        layer_id: int,
        *,
        writer: LessonWriterHead | None = None,
        consolidator: BallConsolidator | None = None,
        off_kl_threshold: float = 2.5,
        duplicate_cos_threshold: float = 0.92,
        min_duplicate_text_sim: float = 0.30,
        centered_duplicate_cos_threshold: float = 0.96,
        pool_mode: str = "window_max",
        window_size: int = 8,
        window_stride: int = 2,
    ) -> None:
        if pool_mode not in ("vector", "window_max"):
            raise ValueError(f"Unsupported pool_mode={pool_mode!r}")
        if not -1.0 <= duplicate_cos_threshold <= 1.0:
            raise ValueError("duplicate_cos_threshold must be in [-1, 1]")
        if not 0.0 <= min_duplicate_text_sim <= 1.0:
            raise ValueError("min_duplicate_text_sim must be in [0, 1]")
        if not -1.0 <= centered_duplicate_cos_threshold <= 1.0:
            raise ValueError("centered_duplicate_cos_threshold must be in [-1, 1]")
        self.layer_id = int(layer_id)
        self.writer = writer
        self.consolidator: BallConsolidator = (
            consolidator if consolidator is not None else AnalyticProjectionConsolidator()
        )
        self.off_kl_threshold = float(off_kl_threshold)
        self.duplicate_cos_threshold = float(duplicate_cos_threshold)
        self.min_duplicate_text_sim = float(min_duplicate_text_sim)
        self.centered_duplicate_cos_threshold = float(centered_duplicate_cos_threshold)
        self.pool_mode = str(pool_mode)
        self.window_size = int(window_size)
        self.window_stride = int(window_stride)

    def _find_duplicate(
        self,
        candidate_id: str,
        candidate_weight: torch.Tensor,
        gate: LayerHiddenRelevanceGate | None,
        *,
        candidate_text: str | None = None,
        ball: MemoryBall | None = None,
    ) -> tuple[str | None, float]:
        if gate is None or not gate.entries:
            return None, 0.0
        other_ids = [eid for eid in gate.entries if eid != candidate_id and gate.entries[eid].weight.shape == candidate_weight.shape]
        if not other_ids:
            return None, 0.0

        # Subtract shared anisotropic base cone mean when >= 3 existing entries exist.
        use_centered = len(gate.entries) >= 3
        mu: torch.Tensor | None = None
        if use_centered:
            stacked = torch.stack([gate.entries[eid].weight.detach().float() for eid in other_ids] + [candidate_weight.detach().float()], dim=0)
            mu = stacked.mean(dim=0)

        best_dup_id: str | None = None
        best_dup_cos = -2.0
        max_raw_cos = -2.0
        for existing_id in other_ids:
            entry = gate.entries[existing_id]
            raw_cos = _cosine_sim(candidate_weight, entry.weight)
            if raw_cos > max_raw_cos:
                max_raw_cos = raw_cos
            centered_cos = -2.0
            if use_centered and mu is not None:
                centered_cos = _cosine_sim(candidate_weight.detach().float() - mu, entry.weight.detach().float() - mu)

            existing_text = (entry.metadata or {}).get("lesson_text")
            if existing_text is None and ball is not None and existing_id in ball.lessons:
                existing_text = (ball.lessons[existing_id].metadata or {}).get("lesson_text")

            if candidate_text and existing_text:
                text_ok = _rule_text_similarity(candidate_text, str(existing_text)) >= self.min_duplicate_text_sim
            else:
                text_ok = True

            is_dup = (raw_cos >= self.duplicate_cos_threshold and text_ok) or (
                use_centered and centered_cos >= self.centered_duplicate_cos_threshold
            )
            if is_dup and raw_cos > best_dup_cos:
                best_dup_cos = raw_cos
                best_dup_id = existing_id
        if best_dup_id is not None:
            return best_dup_id, best_dup_cos
        return None, max(max_raw_cos, 0.0)

    def compile_sources(
        self,
        sources: Sequence[LessonSourceRecord],
        *,
        get_lesson_hidden: Callable[[LessonSourceRecord], torch.Tensor] | None = None,
        measure_off_kl: Callable[[LessonSourceRecord], float] | None = None,
        fallback_mint: Callable[[LessonSourceRecord], tuple[LessonSpec, LessonGateEntry]] | None = None,
        router_weight: torch.Tensor | None = None,
        adapter: MemoryAttentionAdapter | None = None,
        w_k: torch.Tensor | None = None,
        w_v: torch.Tensor | None = None,
        k_norm_weight: torch.Tensor | None = None,
        existing_bundle: MemoryBallBundle | None = None,
        bundle_metadata: dict[str, Any] | None = None,
    ) -> tuple[MemoryBallBundle, CompileReport]:
        """Compile source records into a validated, consolidated ``MemoryBallBundle``."""
        t_start = time.perf_counter()

        if existing_bundle is not None:
            if existing_bundle.raw_lessons is None:
                raise ValueError("existing_bundle lacks raw_lessons; cannot reconsolidate")
            ball, gate = existing_bundle.materialize(device="cpu")
            if self.layer_id not in ball.layer_ids:
                raise ValueError(
                    f"compiler layer_id={self.layer_id} not in bundle layer_ids={ball.layer_ids}"
                )
            eff_adapter = (
                adapter if adapter is not None else _adapter_from_bundle(existing_bundle, self.layer_id)
            )
        else:
            ball = MemoryBall(layer_ids=(self.layer_id,))
            gate = None
            eff_adapter = adapter

        decisions: list[CompileDecision] = []
        compiled_count = 0
        skipped_count = 0
        merged_count = 0
        dirty_any = False

        for rec in sources:
            t_rec = time.perf_counter()
            off_kl: float | None = None

            # 1. Native-capability skip gate.
            if measure_off_kl is not None:
                off_kl = float(measure_off_kl(rec))
                if off_kl < self.off_kl_threshold:
                    skipped_count += 1
                    decisions.append(
                        CompileDecision(
                            lesson_id=rec.lesson_id,
                            action="skipped_native",
                            off_kl=off_kl,
                            elapsed_ms=(time.perf_counter() - t_rec) * 1e3,
                            reason=f"off_kl={off_kl:.3f} < threshold={self.off_kl_threshold:.3f}",
                        )
                    )
                    continue

            # 2. Mint (LessonSpec, LessonGateEntry) via writer or fallback.
            if self.writer is not None:
                if get_lesson_hidden is None:
                    raise ValueError("get_lesson_hidden callback is required when writer is set")
                hidden = get_lesson_hidden(rec)
                spec, entry = self.writer.mint_lesson(
                    rec.lesson_id,
                    hidden,
                    layer_id=self.layer_id,
                    threshold=rec.threshold,
                    gain_active=rec.gain_active,
                    router_weight=router_weight,
                    adapter=(eff_adapter if (eff_adapter is not None and w_k is not None and w_v is not None) else None),
                    w_k=w_k,
                    w_v=w_v,
                    k_norm_weight=k_norm_weight,
                    metadata={
                        **rec.metadata,
                        "lesson_text": rec.lesson_text,
                        **({"family": rec.family} if rec.family else {}),
                    },
                )
                base_action = "compiled_writer"
            elif fallback_mint is not None:
                spec, entry = fallback_mint(rec)
                if entry.metadata is None:
                    entry.metadata = {"lesson_text": rec.lesson_text}
                elif "lesson_text" not in entry.metadata:
                    entry.metadata = {**entry.metadata, "lesson_text": rec.lesson_text}
                base_action = "compiled_fallback"
            else:
                raise ValueError("LessonCompiler requires either writer or fallback_mint callback")

            if gate is None:
                gate = LayerHiddenRelevanceGate(
                    feature_dim=int(entry.weight.shape[0]),
                    pool_mode=self.pool_mode,
                    window_size=self.window_size,
                    window_stride=self.window_stride,
                )

            if eff_adapter is None:
                eff_adapter = GenericGQAMemoryAdapter(
                    layer_id=self.layer_id,
                    num_q_heads=int(spec.keys.shape[1]),
                    num_kv_heads=int(spec.keys.shape[1]),
                    head_dim=int(spec.keys.shape[2]),
                    v_head_dim=int(spec.values.shape[2]),
                    kv_dtype="float32",
                    rope_mode="none",
                )

            # 3. Near-duplicate detection via gate_weight cosine + lexical check (anisotropic-cone safe).
            dup_id, dup_cos = self._find_duplicate(
                rec.lesson_id,
                entry.weight,
                gate,
                candidate_text=rec.lesson_text,
                ball=ball,
            )
            if dup_id is not None:
                merged_meta = dict(spec.metadata or {})
                merged_meta["merged_from"] = rec.lesson_id
                merged_meta["duplicate_cos"] = round(dup_cos, 4)
                merged_spec = LessonSpec(
                    lesson_id=dup_id,
                    keys=spec.keys,
                    values=spec.values,
                    layer_id=self.layer_id,
                    metadata=merged_meta,
                )
                merged_entry = LessonGateEntry(
                    lesson_id=dup_id,
                    weight=entry.weight,
                    bias=entry.bias,
                    threshold=entry.threshold,
                    gain_active=entry.gain_active,
                    layer_id=self.layer_id,
                    metadata=merged_meta,
                )
                ball.add_lesson(merged_spec)
                gate.add_entry(merged_entry)
                dirty_any = True
                merged_count += 1
                decisions.append(
                    CompileDecision(
                        lesson_id=rec.lesson_id,
                        action="merged_duplicate",
                        off_kl=off_kl,
                        duplicate_of=dup_id,
                        duplicate_cos=dup_cos,
                        elapsed_ms=(time.perf_counter() - t_rec) * 1e3,
                        reason=f"cos={dup_cos:.4f} >= threshold={self.duplicate_cos_threshold:.4f}",
                    )
                )
            else:
                ball.add_lesson(spec)
                gate.add_entry(entry)
                dirty_any = True
                compiled_count += 1
                decisions.append(
                    CompileDecision(
                        lesson_id=rec.lesson_id,
                        action=base_action,
                        off_kl=off_kl,
                        duplicate_cos=(dup_cos if dup_cos > 0.0 else None),
                        elapsed_ms=(time.perf_counter() - t_rec) * 1e3,
                        reason=base_action,
                    )
                )

        # 4. Consolidate once if any lesson was added/updated.
        if dirty_any or (ball.lessons and ball._dirty):
            rw_map = {self.layer_id: router_weight} if router_weight is not None else None
            ball.consolidate(self.consolidator, router_weights_by_layer=rw_map)
        else:
            ball._dirty = False

        if eff_adapter is None:
            feat_dim = self.writer.hidden_dim if self.writer is not None else 1
            eff_adapter = GenericGQAMemoryAdapter(
                layer_id=self.layer_id,
                num_q_heads=1,
                num_kv_heads=1,
                head_dim=feat_dim,
                v_head_dim=feat_dim,
                kv_dtype="float32",
                rope_mode="none",
            )

        meta = dict(existing_bundle.metadata) if existing_bundle is not None else {}
        if bundle_metadata:
            meta.update(bundle_metadata)
        bundle = MemoryBallBundle.from_components(
            ball, eff_adapter, gate, include_raw_lessons=True, metadata=meta
        )
        total_ms = (time.perf_counter() - t_start) * 1e3
        report = CompileReport(
            compiled_count=compiled_count,
            skipped_native_count=skipped_count,
            merged_duplicate_count=merged_count,
            total_ms=total_ms,
            decisions=decisions,
        )
        return bundle, report

    def admit_candidate(
        self,
        candidate: LessonSourceRecord,
        bundle: MemoryBallBundle,
        *,
        get_lesson_hidden: Callable[[LessonSourceRecord], torch.Tensor] | None = None,
        measure_off_kl: Callable[[LessonSourceRecord], float] | None = None,
        fallback_mint: Callable[[LessonSourceRecord], tuple[LessonSpec, LessonGateEntry]] | None = None,
        router_weight: torch.Tensor | None = None,
        adapter: MemoryAttentionAdapter | None = None,
        w_k: torch.Tensor | None = None,
        w_v: torch.Tensor | None = None,
        k_norm_weight: torch.Tensor | None = None,
    ) -> tuple[MemoryBallBundle, CompileDecision]:
        """Incrementally admit one candidate lesson into an existing ``MemoryBallBundle``."""
        updated, report = self.compile_sources(
            [candidate],
            get_lesson_hidden=get_lesson_hidden,
            measure_off_kl=measure_off_kl,
            fallback_mint=fallback_mint,
            router_weight=router_weight,
            adapter=adapter,
            w_k=w_k,
            w_v=w_v,
            k_norm_weight=k_norm_weight,
            existing_bundle=bundle,
        )
        return updated, report.decisions[0]

    def calibrate_layer(
        self,
        candidate_layers: Sequence[int],
        probe_fn: Callable[[int], "LayerProbeMetrics"],
        *,
        num_layers: int,
        model_hint: str = "",
    ) -> "LayerCalibrationResult":
        """Engine-agnostic one-time layer & norm calibration probe.

        Calls ``probe_fn(layer_id)`` for each candidate layer, scores with
        ``score_layer_probe`` if not already populated, and picks the winner
        (breaking ties toward ``~50%`` depth).
        """
        if not candidate_layers:
            raise ValueError("candidate_layers must be non-empty")
        probes: list[LayerProbeMetrics] = []
        for lid in candidate_layers:
            pm = probe_fn(int(lid))
            probes.append(pm)
        # Select highest composite_score; break ties toward 50% depth.
        best = max(probes, key=lambda p: (round(p.composite_score, 9), -abs(p.depth_pct - 0.50)))
        return LayerCalibrationResult(
            best_layer_id=best.layer_id,
            best_depth_pct=best.depth_pct,
            recommended_max_norm=best.recommended_max_norm,
            num_layers=int(num_layers),
            candidate_layers=[int(l) for l in candidate_layers],
            probes=probes,
            model_hint=str(model_hint),
        )


# ---------------------------------------------------------------------------
# Layer-Relative Norm Scaling & Automatic Layer Calibration Helpers
# ---------------------------------------------------------------------------

_FULL_ATTN_KEYWORDS = ("full_attention", "global_attention", "full_attn", "global_attn", "dsa", "qsa")
_NON_GLOBAL_KEYWORDS = (
    "linear_attention", "sliding_attention", "sliding_window", "deltanet",
    "gdn", "gdp", "mamba", "swa", "local_attention", "chunk",
)


def compute_relative_max_norm(
    hidden_seq: torch.Tensor,
    *,
    norm_multiplier: float = 1.5,
    min_norm: float = 1.0,
    max_cap: float = 64.0,
) -> tuple[float, float]:
    """Compute ``(recommended_max_norm, median_token_norm)`` in FP32.

    Supports ``[T, D]``, ``[B, T, D]``, and HyperConnection ``[T, S, D]``
    (mean-pooled across stream dim ``S`` when ``ndim == 3`` and ``is_hc`` style,
    Wait: for general ``[B, T, D]`` or ``[T, S, D]`` token norms are taken over
    the final feature dim ``D`` across all entries).
    """
    if norm_multiplier <= 0.0:
        raise ValueError("norm_multiplier must be positive")
    if hidden_seq.numel() == 0:
        raise ValueError("hidden_seq must be non-empty")
    hf = hidden_seq.detach().float()
    norms = hf.norm(dim=-1).reshape(-1)
    med = float(torch.median(norms).item())
    rec = float(max(min_norm, min(max_cap, med * float(norm_multiplier))))
    return rec, med


def _is_global_attention_type(layer_type: str) -> bool:
    low = str(layer_type).strip().lower()
    if any(k in low for k in _NON_GLOBAL_KEYWORDS):
        return False
    if any(k in low for k in _FULL_ATTN_KEYWORDS):
        return True
    return low == "attention" or low == "full"


def select_candidate_layers(
    num_layers: int,
    *,
    layer_types: Sequence[str] | None = None,
    num_candidates: int = 5,
    target_depths: Sequence[float] = (0.15, 0.35, 0.50, 0.70, 0.90),
) -> list[int]:
    """Pick evenly spaced unique candidate layers, preferring full/global attention layers."""
    if num_layers <= 0:
        raise ValueError(f"num_layers must be positive, got {num_layers}")
    if num_candidates <= 0:
        raise ValueError(f"num_candidates must be positive, got {num_candidates}")

    pool: list[int]
    if layer_types is not None and len(layer_types) == num_layers:
        global_ids = [i for i, lt in enumerate(layer_types) if _is_global_attention_type(lt)]
        pool = global_ids if global_ids else list(range(num_layers))
    else:
        pool = list(range(num_layers))

    if len(pool) <= num_candidates:
        return pool

    # Map target_depths onto available pool indices without duplicates.
    depths = list(target_depths)
    if len(depths) != num_candidates:
        if num_candidates == 1:
            depths = [0.50]
        else:
            depths = [0.15 + (0.75 * i) / (num_candidates - 1) for i in range(num_candidates)]

    picked: list[int] = []
    for d in depths:
        target_layer = int(round(max(0.0, min(1.0, float(d))) * (num_layers - 1)))
        # Choose closest unused layer inside eligible global pool.
        unused = [lid for lid in pool if lid not in picked]
        if not unused:
            break
        best = min(unused, key=lambda lid: (abs(lid - target_layer), lid))
        picked.append(best)
    picked.sort()
    return picked


def score_layer_probe(
    off_kl: float,
    opt_kl: float,
    gate_tpr: float,
    gate_fpr: float,
    *,
    blowup_weight: float = 2.0,
    gate_weight: float = 0.5,
) -> tuple[float, float, float]:
    """Compute ``(kl_drop, kl_blowup_penalty, composite_score)`` for one layer probe.

    Rewards normalized clean KL drop ``(off_kl - opt_kl) / max(off_kl, 1e-6)``
    plus gate separability ``(gate_tpr - gate_fpr)``, while explicitly
    penalizing over-steering / fluency blowup whenever ``opt_kl > off_kl``.
    """
    denom = max(abs(float(off_kl)), 1e-6)
    raw_drop = float(off_kl) - float(opt_kl)
    if raw_drop >= 0.0:
        kl_drop = raw_drop
        blowup_pen = 0.0
        norm_drop = raw_drop / denom
    else:
        kl_drop = raw_drop
        blowup_pen = float(blowup_weight) * (abs(raw_drop) / denom)
        norm_drop = 0.0
    sep = float(gate_tpr) - float(gate_fpr)
    score = norm_drop + float(gate_weight) * sep - blowup_pen
    return kl_drop, blowup_pen, score


@dataclass(frozen=True)
class LayerProbeMetrics:
    """Measured calibration metrics for one candidate injection layer."""

    layer_id: int
    depth_pct: float
    median_hidden_norm: float
    recommended_max_norm: float
    off_kl: float
    opt_kl: float
    kl_drop: float
    kl_blowup_penalty: float
    gate_tpr: float
    gate_fpr: float
    composite_score: float
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "layer_id": int(self.layer_id),
            "depth_pct": round(float(self.depth_pct), 4),
            "median_hidden_norm": round(float(self.median_hidden_norm), 4),
            "recommended_max_norm": round(float(self.recommended_max_norm), 4),
            "off_kl": round(float(self.off_kl), 4),
            "opt_kl": round(float(self.opt_kl), 4),
            "kl_drop": round(float(self.kl_drop), 4),
            "kl_blowup_penalty": round(float(self.kl_blowup_penalty), 4),
            "gate_tpr": round(float(self.gate_tpr), 4),
            "gate_fpr": round(float(self.gate_fpr), 4),
            "composite_score": round(float(self.composite_score), 4),
            "details": dict(self.details),
        }

    @classmethod
    def from_dict(cls, obj: dict[str, Any]) -> "LayerProbeMetrics":
        return cls(
            layer_id=int(obj["layer_id"]),
            depth_pct=float(obj["depth_pct"]),
            median_hidden_norm=float(obj["median_hidden_norm"]),
            recommended_max_norm=float(obj["recommended_max_norm"]),
            off_kl=float(obj["off_kl"]),
            opt_kl=float(obj["opt_kl"]),
            kl_drop=float(obj["kl_drop"]),
            kl_blowup_penalty=float(obj["kl_blowup_penalty"]),
            gate_tpr=float(obj["gate_tpr"]),
            gate_fpr=float(obj["gate_fpr"]),
            composite_score=float(obj["composite_score"]),
            details=dict(obj.get("details") or {}),
        )


@dataclass(frozen=True)
class LayerCalibrationResult:
    """Result of automatic one-time layer & norm calibration."""

    best_layer_id: int
    best_depth_pct: float
    recommended_max_norm: float
    num_layers: int
    candidate_layers: list[int]
    probes: list[LayerProbeMetrics]
    model_hint: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "best_layer_id": int(self.best_layer_id),
            "best_depth_pct": round(float(self.best_depth_pct), 4),
            "recommended_max_norm": round(float(self.recommended_max_norm), 4),
            "num_layers": int(self.num_layers),
            "candidate_layers": [int(x) for x in self.candidate_layers],
            "probes": [p.to_dict() for p in self.probes],
            "model_hint": self.model_hint,
        }

    @classmethod
    def from_dict(cls, obj: dict[str, Any]) -> "LayerCalibrationResult":
        return cls(
            best_layer_id=int(obj["best_layer_id"]),
            best_depth_pct=float(obj["best_depth_pct"]),
            recommended_max_norm=float(obj["recommended_max_norm"]),
            num_layers=int(obj["num_layers"]),
            candidate_layers=[int(x) for x in obj["candidate_layers"]],
            probes=[LayerProbeMetrics.from_dict(p) for p in obj["probes"]],
            model_hint=str(obj.get("model_hint", "")),
        )
