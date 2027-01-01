# SPDX-License-Identifier: Apache-2.0
"""Stage 3 — Continuous Sinter Session (SinterDualCodec + PersistentMoEWeightPad + UnifiedStateSnapshotEngine).

Delivers a genuinely continuous, model-agnostic local LLM experience without
abrupt context-compaction cliffs or per-model bridge training:
  1. **Isotropic Canonical Space (``SinterDualCodec`` or any Sinter ``TextEmbedder``):**
     Encodes turns, facts, and queries into a frozen model-agnostic space.
  2. **Never-Erased Multi-Timescale Weight-Pad (``PersistentMoEWeightPad``):**
     ``W_fast`` (smooth exponential decay + exact Delta Rule supersession),
     ``W_med`` (organic Sparse MoE banks with per-bank & per-anchor smooth heat
     decay and reconsolidation on recall), ``W_slow`` (spaced-repetition core
     consolidation), and SHA-256 atomic versioned snapshots + instant rollback.
  3. **Zero-Training Host Attachment (``UnifiedStateSnapshotEngine``):**
     Captures native all-layer Attention KV + Mamba-2/SSM clean-branch snapshots
     for every active anchor in ~45-50 ms/memory (~2s cold mount/hot-swap across
     architectures) and invalidates stale snapshots automatically on supersession.
  4. **Gradual-Fade Rolling Context Window (Zero Compaction Cliffs):**
     Keeps the most recent ``recent_window_turns`` verbatim; as older turns roll
     off the window they graduate smoothly into ``M_theta`` + KV snapshots and
     decay gradually unless cued and reheated.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import hashlib
import json
import math
from pathlib import Path
import re
import shutil
import threading
import time
from typing import Any, Callable, Sequence

import torch
from torch.nn import functional as F

from .canonical_bridge import CanonicalSpec, VersionedPadCheckpointStore
from .moe_weight_pad import (
    PadConfig,
    PadReadResult,
    PersistentMoEWeightPad,
    _PAD_STOPWORDS,
    _PAD_TOK_RE,
    _pad_stem,
    _pad_tokenize,
    split_memory_sentences,
)
from .sinter_codec import EmbedderPadAdapter
from .state_snapshot import (
    AssociativeTransitionTracker,
    SystemDelimiters,
    UnifiedStateSnapshot,
    UnifiedStateSnapshotEngine,
    clone_dynamic_cache,
    compute_model_fingerprint,
    content_sha256,
    detect_system_delimiters,
)

DEFAULT_SYSTEM_PROMPT = (
    "You are a helpful assistant with continuous persistent memory across sessions. "
    "Answer naturally, accurately, and concisely using remembered context when relevant."
)


@dataclass
class ContinuousSessionConfig:
    """Configuration for ``ContinuousSinterSession``."""

    system_prompt: str = DEFAULT_SYSTEM_PROMPT
    memory_prefix: str = "Remember this lived memory:"
    # Rolling context window -> gradual graduation into M_theta (zero compaction cliffs)
    recent_window_turns: int = 6
    graduate_old_turns: bool = True
    graduated_turn_heat: float = 0.85
    max_graduated_chars: int = 320
    # Continuous retrieval & Adaptive Margin Gating (prevents cross-entity bleed!)
    recall_top_k: int = 3
    recall_min_cos: float = 0.35
    recall_margin: float = 0.22
    recall_min_secondary_cos: float = 0.38
    use_heat_weighting: bool = True
    # Zero-LLM Memory Engram Table + 2-Hop Bridge Expansion & Chronological Neighbor Stitching
    enable_engram_recall: bool = True
    enable_two_hop_recall: bool = True
    two_hop_bridge_terms: int = 6
    two_hop_candidate_k: int = 10
    two_hop_query_blend: float = 0.35
    enable_neighbor_expansion: bool = True
    stitch_top_neighbors: int = 2
    # Generation defaults for local HF PyTorch hosts
    max_new_tokens: int = 128
    # Zero-invalidation persistent live KV + SSM cache (front-splice + M-mask + snip/shift)
    zero_invalidation_live_cache: bool = True
    # Checkpoint autosave cadence (0 = manual save only)
    autosave_every_turns: int = 0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class HostWarmupReport:
    """Summary returned when attaching or hot-swapping a local host model."""

    host_name: str
    model_fingerprint: str
    delimiters_family: str
    anchors_total: int
    snapshots_captured: int
    snapshots_reused: int
    warmup_s: float
    ms_per_snapshot: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class ContinuousTurnResult:
    """Rich per-turn result returned by ``ContinuousSinterSession.chat()``."""

    reply: str
    turn: int
    availability: float
    recommended_gain_bias: float
    active_bank_ids: list[int]
    recalled_anchors: list[dict[str, Any]]
    snapshots_stacked: int
    graduated_turn: dict[str, Any] | None
    host_fingerprint: str
    latency_ms: float
    pad_status: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _as_int_list(out: Any) -> list[int]:
    if isinstance(out, dict) or hasattr(out, "get"):
        val = out.get("input_ids", out)
    elif hasattr(out, "input_ids"):
        val = out.input_ids
    else:
        val = out
    if isinstance(val, torch.Tensor):
        val = val.reshape(-1).tolist()
    elif isinstance(val, list) and val and isinstance(val[0], list):
        val = val[0]
    return [int(x) for x in val]


def _encode_messages_for_branch(
    tokenizer: Any,
    messages: list[dict[str, str]],
    delims: SystemDelimiters,
    *,
    has_stacked_snapshots: bool,
) -> list[int]:
    """Encode multi-turn dialogue cleanly so it appends seamlessly onto stacked KV snapshots."""
    apply_fn = getattr(tokenizer, "apply_chat_template", None)
    if callable(apply_fn):
        try:
            ids = _as_int_list(apply_fn(messages, tokenize=True, add_generation_prompt=True))
        except Exception:
            ids = _as_int_list(apply_fn(messages, tokenize=True, add_generation_prompt=False))
    else:
        rendered = "\n".join(f"{m['role'].capitalize()}: {m['content']}" for m in messages) + "\nAssistant:"
        ids = _as_int_list(tokenizer.encode(rendered, add_special_tokens=True))

    if not has_stacked_snapshots:
        return ids

    # If the chat template injected an implicit default system block (e.g. Llama-3.2),
    # strip that redundant default block so stacked Sinter snapshots act as the sole system block!
    sys_open = delims.sys_open_ids
    sys_close = delims.sys_close_ids
    if sys_open and len(ids) > len(sys_open) and ids[: len(sys_open)] == sys_open:
        if sys_close:
            close_len = len(sys_close)
            for idx in range(len(sys_open), len(ids) - close_len + 1):
                if ids[idx : idx + close_len] == sys_close:
                    tail = ids[idx + close_len :]
                    if tail:
                        return tail
                    break

    # Otherwise simply strip leading BOS (the stacked snapshot already starts with BOS).
    if delims.bos_len > 0 and len(ids) > delims.bos_len:
        return ids[delims.bos_len :]
    return ids


def _format_graduated_turn(user_text: str, assistant_text: str, max_chars: int = 320) -> str:
    u = " ".join(user_text.strip().split())
    a = " ".join(assistant_text.strip().split())
    half = max(48, (max_chars - 36) // 2)
    if len(u) > half:
        u = u[: half - 1].rstrip() + "…"
    if len(a) > half:
        a = a[: half - 1].rstrip() + "…"
    return f"Earlier exchange — User: {u} | Assistant: {a}"


class ContinuousSinterSession:
    """Continuous, model-agnostic Sinter session backed by ``PersistentMoEWeightPad`` + ``UnifiedStateSnapshotEngine``."""

    def __init__(
        self,
        encoder: Any,
        *,
        pad_dir: str | Path | None = None,
        pad: PersistentMoEWeightPad | None = None,
        pad_config: PadConfig | None = None,
        session_config: ContinuousSessionConfig | None = None,
        device: str | torch.device = "cpu",
        distill_turn_fn: Callable[[str, str], str | None] | None = None,
        reranker: Any = None,
    ) -> None:
        target_slots = (
            pad.cfg.num_slots
            if pad is not None
            else (pad_config.num_slots if pad_config is not None else getattr(encoder, "num_slots", 16))
        )
        self.encoder = EmbedderPadAdapter(encoder, num_slots=int(target_slots))
        self.cfg = session_config or ContinuousSessionConfig()
        self.device = torch.device(device)
        self.distill_turn_fn = distill_turn_fn
        self.reranker = reranker

        self.pad_dir = Path(pad_dir) if pad_dir is not None else None
        self.store = VersionedPadCheckpointStore(self.pad_dir) if self.pad_dir is not None else None

        if pad is not None:
            self.pad = pad.to(self.device)
        else:
            p_cfg = pad_config or PadConfig(
                num_slots=self.encoder.num_slots,
                canonical_dim=self.encoder.dim,
                max_banks=128,
                spawn_cos_threshold=0.68,
            )
            spec = CanonicalSpec(
                num_slots=p_cfg.num_slots,
                canonical_dim=p_cfg.canonical_dim,
                anchor_kind="z_sinter_codec",
                anchor_id=self.encoder.name,
            )
            self.pad = PersistentMoEWeightPad(config=p_cfg, canonical_spec=spec).to(self.device)

        # Rolling active dialogue window (user/assistant exchanges before gradual graduation)
        self.recent_turns: list[dict[str, Any]] = []

        # Attached host state (either local HF PyTorch model or black-box callable)
        self.snap_engine = UnifiedStateSnapshotEngine()
        self._model: Any = None
        self._tokenizer: Any = None
        self._host_name: str = "unattached"
        self._host_fingerprint: str = ""
        self._host_delims: SystemDelimiters | None = None
        self._host_device: torch.device = self.device
        self._custom_generate_fn: Callable[[list[str], list[dict[str, str]], str], str] | None = None

        # Per-host native snapshot cache: (model_fingerprint, anchor_id, content_sha256) -> UnifiedStateSnapshot
        self._snap_cache: dict[tuple[str, str, str], UnifiedStateSnapshot] = {}

        # Zero-invalidation persistent live chat cache (memory-free base KV + SSM + associative M-mask)
        self._live_chat_cache: Any = None
        self._live_pin_len: int = 0
        self._live_turn_spans: list[int] = []
        self._live_messages: list[dict[str, str]] = []
        self._live_token_ids: list[int] = []
        self._live_transition_tracker = AssociativeTransitionTracker()
        self.live_cache_hits: int = 0
        self.live_cache_snips: int = 0

    def reset_live_cache(self) -> None:
        """Reset the persistent zero-invalidation live chat cache and M-mask tracker."""
        self._live_chat_cache = None
        self._live_pin_len = 0
        self._live_turn_spans = []
        self._live_messages = []
        self._live_token_ids = []
        self._live_transition_tracker.detach()
        self._live_transition_tracker.reset()

    @classmethod
    def open(
        cls,
        pad_dir: str | Path,
        encoder: Any,
        *,
        version: int | None = None,
        pad_config: PadConfig | None = None,
        session_config: ContinuousSessionConfig | None = None,
        device: str | torch.device = "cpu",
        distill_turn_fn: Callable[[str, str], str | None] | None = None,
        reranker: Any = None,
    ) -> "ContinuousSinterSession":
        """Open an existing persistent pad directory (restoring latest SHA-256 snapshot + rolling window) or start fresh."""
        pdir = Path(pad_dir)
        store = VersionedPadCheckpointStore(pdir)
        snaps = store.list_snapshots()
        if snaps:
            rec, loaded_pad = PersistentMoEWeightPad.load_checkpoint(store, version=version, device=device)
            sess = cls(
                encoder=encoder,
                pad_dir=pdir,
                pad=loaded_pad,
                session_config=session_config,
                device=device,
                distill_turn_fn=distill_turn_fn,
                reranker=reranker,
            )
            sess._load_window_sidecar(rec.version)
            return sess
        return cls(
            encoder=encoder,
            pad_dir=pdir,
            pad_config=pad_config,
            session_config=session_config,
            device=device,
            distill_turn_fn=distill_turn_fn,
            reranker=reranker,
        )

    def _window_sidecar_path(self, version: int) -> Path | None:
        if self.pad_dir is None:
            return None
        return self.pad_dir / f"session_window_v{int(version):04d}.json"

    def _save_window_sidecar(self, version: int) -> None:
        path = self._window_sidecar_path(version)
        if path is None:
            return
        payload = {
            "version": int(version),
            "session_config": self.cfg.to_dict(),
            "recent_turns": self.recent_turns,
        }
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        tmp.replace(path)

    def _load_window_sidecar(self, version: int) -> None:
        path = self._window_sidecar_path(version)
        if path is not None and path.exists():
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
                self.recent_turns = list(data.get("recent_turns", []))
            except Exception:
                self.recent_turns = []

    def _snapshot_rule_text(self, memory_text: str) -> str:
        prefix = self.cfg.memory_prefix.strip()
        sys_p = self.cfg.system_prompt.strip()
        if sys_p and prefix:
            return f"{sys_p}\n{prefix} {memory_text}"
        if prefix:
            return f"{prefix} {memory_text}"
        return memory_text

    def _ensure_anchor_snapshot(self, anchor: dict[str, Any]) -> tuple[UnifiedStateSnapshot | None, bool]:
        """Return ``(snapshot, captured_now)`` for an anchor on the currently attached local HF host."""
        if self._model is None or self._tokenizer is None or not self._host_fingerprint:
            return None, False
        aid = str(anchor["anchor_id"])
        txt = str(anchor["text"])
        rule_text = self._snapshot_rule_text(txt)
        chash = content_sha256(rule_text)
        cache_key = (self._host_fingerprint, aid, chash)
        cached = self._snap_cache.get(cache_key)
        if cached is not None:
            return cached, False
        snap = self.snap_engine.capture_snapshot(
            self._model,
            self._tokenizer,
            rule_text,
            lesson_id=aid,
            model_fingerprint=self._host_fingerprint,
            delimiters=self._host_delims,
        )
        self._snap_cache[cache_key] = snap
        return snap, True

    def attach_host(
        self,
        model: Any,
        tokenizer: Any,
        *,
        host_name: str | None = None,
        device: str | torch.device | None = None,
        warmup: bool = True,
    ) -> HostWarmupReport:
        """Attach or hot-swap a local PyTorch/HF model and warm up native all-layer snapshots."""
        t0 = time.perf_counter()
        self.reset_live_cache()
        self._custom_generate_fn = None
        self._model = model
        self._tokenizer = tokenizer
        fp_obj = compute_model_fingerprint(model, model_id=host_name)
        self._host_fingerprint = fp_obj.fingerprint
        self._host_name = host_name or fp_obj.model_id or fp_obj.architecture
        self._host_delims = detect_system_delimiters(tokenizer, getattr(model, "config", None))
        if device is not None:
            self._host_device = torch.device(device)
        else:
            try:
                self._host_device = next(model.parameters()).device
            except (StopIteration, AttributeError):
                self._host_device = self.device

        captured = 0
        reused = 0
        if warmup:
            for anc in self.pad.exact_anchors:
                self.pad._normalize_anchor_fields(anc)
                _, was_new = self._ensure_anchor_snapshot(anc)
                if was_new:
                    captured += 1
                else:
                    reused += 1
        elapsed = time.perf_counter() - t0
        ms_per = (1000.0 * elapsed / captured) if captured > 0 else 0.0
        return HostWarmupReport(
            host_name=self._host_name,
            model_fingerprint=self._host_fingerprint,
            delimiters_family=self._host_delims.family if self._host_delims else "unknown",
            anchors_total=len(self.pad.exact_anchors),
            snapshots_captured=captured,
            snapshots_reused=reused,
            warmup_s=round(elapsed, 3),
            ms_per_snapshot=round(ms_per, 1),
        )

    def attach_callable_host(
        self,
        generate_fn: Callable[[list[str], list[dict[str, str]], str], str],
        *,
        host_name: str = "callable-host",
    ) -> None:
        """Attach a custom or remote text-generation callable ``(recalled_memories, history_msgs, user_msg) -> reply``."""
        self.reset_live_cache()
        self._model = None
        self._tokenizer = None
        self._host_delims = None
        self._custom_generate_fn = generate_fn
        self._host_name = host_name
        self._host_fingerprint = f"callable:{host_name}"

    def detach_host(self) -> None:
        """Detach active model while keeping the portable lived weight-pad intact."""
        self.reset_live_cache()
        self._model = None
        self._tokenizer = None
        self._host_delims = None
        self._custom_generate_fn = None
        self._host_name = "unattached"
        self._host_fingerprint = ""

    def remember(
        self,
        text: str,
        *,
        topic_hint: str | None = None,
        pinned: bool = False,
        initial_heat: float = 1.0,
        supersede_cos: float | None = None,
        meta: dict[str, Any] | None = None,
        advance_turn: bool = False,
        consolidate_slow: bool = False,
    ) -> dict[str, Any]:
        """Store or supersede a lived memory in ``M_theta`` and sync its native host snapshot."""
        clean = " ".join(text.strip().split())
        if not clean:
            raise ValueError("Memory text must be non-empty")
        sub_sents = split_memory_sentences(clean)
        if sub_sents:
            encoded_all = self.encoder.encode_slots([clean] + sub_sents)
            slots = encoded_all[0]  # [S, d_z]
            sub_key_vecs = encoded_all[1:, 0, :]  # [M, d_z]
        else:
            slots = self.encoder.encode_slots([clean])[0]  # [S, d_z]
            sub_key_vecs = None
        if topic_hint and topic_hint.strip():
            hint_key = self.encoder.encode_slots([topic_hint.strip()])[0][0]
            key = F.normalize(0.5 * slots[0] + 0.5 * hint_key, p=2, dim=-1, eps=1e-6)
        else:
            key = slots[0]

        info = self.pad.write(
            key,
            slots,
            exact_fact_text=clean,
            exact_fact_meta=meta,
            sub_key_vecs=sub_key_vecs,
            pinned=pinned,
            initial_heat=initial_heat,
            supersede_cos=supersede_cos,
            advance_turn=advance_turn,
            consolidate_slow=consolidate_slow,
        )
        # Immediately warm up / refresh native host snapshot for the written/superseded anchor!
        aid = info.get("anchor_id")
        snap_captured = False
        if aid and self._model is not None:
            for anc in self.pad.exact_anchors:
                if anc.get("anchor_id") == aid:
                    _, snap_captured = self._ensure_anchor_snapshot(anc)
                    break
        info["snapshot_captured"] = snap_captured
        return info

    def supersede(
        self,
        old_text_or_topic: str,
        new_text: str,
        *,
        pinned: bool = False,
        meta: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Explicitly supersede an older fact/decision so old snapshots never resurface."""
        z_old = self.encoder.encode_slots([old_text_or_topic.strip()])[0]
        z_new = self.encoder.encode_slots([new_text.strip()])[0]
        # Blend keys so both old and new phrasings resolve to the updated trace; match existing anchor cleanly.
        key = F.normalize(0.5 * z_old[0] + 0.5 * z_new[0], p=2, dim=-1, eps=1e-6)

        # Find best matching existing anchor to ensure clean in-place supersession even when wording changes sharply.
        target_aid: str | None = None
        best_cos = 0.0
        for anc in self.pad.exact_anchors:
            self.pad._normalize_anchor_fields(anc)
            sc = max(
                float(torch.dot(anc["key_vec"], z_old[0]).item()),
                float(torch.dot(anc["key_vec"], key).item()),
            )
            if sc > best_cos:
                best_cos = sc
                target_aid = str(anc["anchor_id"])
        if best_cos < 0.55:
            target_aid = None

        new_clean = new_text.strip()
        sub_sents = split_memory_sentences(new_clean)
        sub_key_vecs = self.encoder.encode_slots(sub_sents)[:, 0, :] if sub_sents else None
        info = self.pad.write(
            key,
            z_new,
            exact_fact_text=new_clean,
            exact_fact_meta=meta,
            sub_key_vecs=sub_key_vecs,
            anchor_id=target_aid,
            pinned=pinned,
            advance_turn=False,
        )
        aid = info.get("anchor_id")
        if aid and self._model is not None:
            for anc in self.pad.exact_anchors:
                if anc.get("anchor_id") == aid:
                    self._ensure_anchor_snapshot(anc)
                    break
        info["matched_prior_cos"] = round(best_cos, 4)
        return info

    def simulate_turns_passing(self, num_turns: int) -> dict[str, Any]:
        """Advance the continuous clock by ``num_turns`` so older memories fade smoothly."""
        for _ in range(max(0, int(num_turns))):
            self.pad.step_time_decay()
        return self.pad.status_summary()

    def recall(
        self,
        query: str,
        *,
        reheat: bool = True,
        top_k: int | None = None,
        min_cos: float | None = None,
        margin: float | None = None,
        min_secondary_cos: float | None = None,
        rerank_candidates: int = 20,
        rerank_min_logit: float = -0.5,
    ) -> PadReadResult:
        """Query ``M_theta`` with adaptive margin gating, optional Stage-2 reranking, and reconsolidation."""
        enc_q = getattr(self.encoder, "encode_query_slots", None)
        q_key = (enc_q([query])[0][0] if callable(enc_q) else self.encoder.encode_slots([query])[0][0])
        eff_k = self.cfg.recall_top_k if top_k is None else int(top_k)
        eff_min_cos = self.cfg.recall_min_cos if min_cos is None else float(min_cos)
        eff_margin = self.cfg.recall_margin if margin is None else margin
        eff_min_sec = self.cfg.recall_min_secondary_cos if min_secondary_cos is None else float(min_secondary_cos)

        if self.reranker is not None and eff_k > 0 and self.pad.exact_anchors:
            cand_k = max(int(rerank_candidates), eff_k * 5)
            stage1_min = max(0.0, eff_min_cos - 0.15)
            stage1 = self.pad.read(
                q_key,
                query_text=query,
                reheat=False,
                exact_top_k=cand_k,
                exact_min_cos=stage1_min,
                exact_margin=None,
                exact_min_secondary_cos=0.0,
                exact_use_heat_weighting=self.cfg.use_heat_weighting,
            )
            rr_cache: dict[str, float] = {}
            cands = stage1.exact_anchors
            if cands and (self.cfg.enable_engram_recall or self.cfg.enable_two_hop_recall or self.cfg.enable_neighbor_expansion):
                cands = _expand_two_hop_and_neighbors(
                    self.pad,
                    self.encoder,
                    q_key,
                    query,
                    cands,
                    reranker=self.reranker,
                    enable_engram=self.cfg.enable_engram_recall,
                    enable_two_hop=self.cfg.enable_two_hop_recall,
                    bridge_terms_k=self.cfg.two_hop_bridge_terms,
                    hop2_top_k=self.cfg.two_hop_candidate_k,
                    hop2_min_cos=stage1_min,
                    query_blend=self.cfg.two_hop_query_blend,
                    use_heat_weighting=self.cfg.use_heat_weighting,
                    enable_neighbor_expansion=self.cfg.enable_neighbor_expansion,
                    rerank_min_logit=rerank_min_logit,
                    rerank_score_cache=rr_cache,
                )
            reranked = _rerank_anchor_hits(
                self.reranker,
                query,
                cands,
                top_k=eff_k,
                min_logit=rerank_min_logit,
                score_cache=rr_cache,
            )
            if reranked and self.cfg.stitch_top_neighbors > 0:
                reranked = _stitch_chronological_neighbors(
                    self.pad,
                    q_key,
                    query,
                    reranked,
                    reranker=self.reranker,
                    max_stitch_parents=self.cfg.stitch_top_neighbors,
                    rerank_score_cache=rr_cache,
                )
            if reheat and reranked:
                updated = self.pad.reheat_anchors(
                    [str(h["anchor_id"]) for h in reranked],
                    z_slots=stage1.z_slots,
                )
                for h in reranked:
                    aid = str(h["anchor_id"])
                    if aid in updated:
                        h["heat"] = updated[aid]
            stage1.exact_anchors = reranked
            return stage1

        if (
            eff_k > 0
            and len(self.pad.exact_anchors) >= 2
            and (self.cfg.enable_two_hop_recall or self.cfg.stitch_top_neighbors > 0)
        ):
            stage1 = self.pad.read(
                q_key,
                query_text=query,
                reheat=False,
                exact_top_k=max(eff_k, 8),
                exact_min_cos=eff_min_cos,
                exact_margin=None,
                exact_min_secondary_cos=0.0,
                exact_use_heat_weighting=self.cfg.use_heat_weighting,
            )
            if not stage1.exact_anchors:
                return stage1
            cands = stage1.exact_anchors
            if self.cfg.enable_engram_recall or self.cfg.enable_two_hop_recall:
                cands = _expand_two_hop_and_neighbors(
                    self.pad,
                    self.encoder,
                    q_key,
                    query,
                    cands,
                    reranker=None,
                    enable_engram=self.cfg.enable_engram_recall,
                    enable_two_hop=self.cfg.enable_two_hop_recall,
                    bridge_terms_k=self.cfg.two_hop_bridge_terms,
                    hop2_top_k=self.cfg.two_hop_candidate_k,
                    hop2_min_cos=eff_min_cos,
                    query_blend=self.cfg.two_hop_query_blend,
                    use_heat_weighting=self.cfg.use_heat_weighting,
                    enable_neighbor_expansion=False,
                )
            cands.sort(key=lambda h: float(h.get("eff_score", h.get("score", 0.0))), reverse=True)
            selected: list[dict[str, Any]] = [cands[0]]
            top1_cos = float(cands[0].get("score", 0.0))
            for h in cands[1:]:
                if len(selected) >= eff_k:
                    break
                raw_cos = float(h.get("score", 0.0))
                if eff_margin is not None:
                    if raw_cos < top1_cos - float(eff_margin):
                        continue
                    if raw_cos < max(float(eff_min_cos), float(eff_min_sec)):
                        continue
                selected.append(h)
            if selected and self.cfg.stitch_top_neighbors > 0:
                selected = _stitch_chronological_neighbors(
                    self.pad,
                    q_key,
                    query,
                    selected,
                    reranker=None,
                    max_stitch_parents=self.cfg.stitch_top_neighbors,
                )
            if reheat and selected:
                updated = self.pad.reheat_anchors(
                    [str(h["anchor_id"]) for h in selected],
                    z_slots=stage1.z_slots,
                )
                for h in selected:
                    aid = str(h["anchor_id"])
                    if aid in updated:
                        h["heat"] = updated[aid]
            stage1.exact_anchors = selected
            return stage1

        return self.pad.read(
            q_key,
            query_text=query,
            reheat=reheat,
            exact_top_k=eff_k,
            exact_min_cos=eff_min_cos,
            exact_margin=eff_margin,
            exact_min_secondary_cos=eff_min_sec,
            exact_use_heat_weighting=self.cfg.use_heat_weighting,
        )

    def _graduate_oldest_turn_if_needed(self) -> dict[str, Any] | None:
        """Gradually migrate oldest rolling-window turn into ``M_theta`` (zero compaction cliffs)."""
        if not self.cfg.graduate_old_turns:
            if len(self.recent_turns) > self.cfg.recent_window_turns:
                while len(self.recent_turns) > self.cfg.recent_window_turns:
                    self.recent_turns.pop(0)
                    self._snip_oldest_live_turn()
            return None
        if len(self.recent_turns) <= self.cfg.recent_window_turns:
            return None
        oldest = self.recent_turns.pop(0)
        self._snip_oldest_live_turn()
        u_txt = str(oldest.get("user", ""))
        a_txt = str(oldest.get("assistant", ""))
        if self.distill_turn_fn is not None:
            grad_text = self.distill_turn_fn(u_txt, a_txt)
        else:
            grad_text = _format_graduated_turn(u_txt, a_txt, max_chars=self.cfg.max_graduated_chars)
        if not grad_text or not grad_text.strip():
            return None
        info = self.remember(
            grad_text,
            initial_heat=self.cfg.graduated_turn_heat,
            meta={"kind": "graduated_turn", "origin_turn": int(oldest.get("turn", 0))},
            advance_turn=False,
        )
        return {"text": grad_text, "origin_turn": int(oldest.get("turn", 0)), "anchor_id": info.get("anchor_id")}

    def _encode_chat_ids(self, messages: list[dict[str, str]], *, add_generation_prompt: bool) -> list[int] | None:
        tok = self._tokenizer
        apply_fn = getattr(tok, "apply_chat_template", None)
        if callable(apply_fn):
            try:
                return _as_int_list(apply_fn(messages, tokenize=True, add_generation_prompt=add_generation_prompt))
            except Exception:
                return None
        rendered = "\n".join(f"{m['role'].capitalize()}: {m['content']}" for m in messages)
        if add_generation_prompt:
            rendered += "\nAssistant:"
        return _as_int_list(tok.encode(rendered, add_special_tokens=True))

    @torch.no_grad()
    def _ensure_live_chat_cache(self) -> bool:
        """Lazily initialize the memory-free persistent base KV/SSM cache for the attached host."""
        if self._model is None or self._tokenizer is None:
            return False
        if self._live_chat_cache is not None:
            return True
        if self.recent_turns:
            # Session reopened with existing text recent_turns: prefill system + recent turns once.
            base_msgs: list[dict[str, str]] = []
            if self.cfg.system_prompt.strip():
                base_msgs.append({"role": "system", "content": self.cfg.system_prompt.strip()})
            sys_ids = self._encode_chat_ids(base_msgs, add_generation_prompt=False) if base_msgs else None
            pin_len = len(sys_ids) if sys_ids else max(1, self._host_delims.bos_len if self._host_delims else 1)
            cur_msgs = list(base_msgs)
            cur_ids = list(sys_ids) if sys_ids else []
            spans: list[int] = []
            for ex in self.recent_turns:
                nxt_msgs = cur_msgs + [
                    {"role": "user", "content": str(ex["user"])},
                    {"role": "assistant", "content": str(ex["assistant"])},
                ]
                nxt_ids = self._encode_chat_ids(nxt_msgs, add_generation_prompt=False)
                if nxt_ids is None or (cur_ids and nxt_ids[: len(cur_ids)] != cur_ids):
                    return False
                spans.append(len(nxt_ids) - (len(cur_ids) if cur_ids else pin_len))
                cur_msgs = nxt_msgs
                cur_ids = nxt_ids
            if not cur_ids:
                return False
            dev = self._host_device
            # Prefill pinned prefix first (M-mask starts tracking ONLY after pin_len!), then turns!
            inp_pin = torch.tensor([cur_ids[:pin_len]], dtype=torch.long, device=dev)
            out_pin = self._model(
                input_ids=inp_pin,
                attention_mask=torch.ones((1, pin_len), dtype=torch.long, device=dev),
                cache_position=torch.arange(0, pin_len, dtype=torch.long, device=dev),
                use_cache=True,
            )
            cache = out_pin.past_key_values
            if len(cur_ids) > pin_len:
                tail = cur_ids[pin_len:]
                with self._live_transition_tracker.track(self._model):
                    out_t = self._model(
                        input_ids=torch.tensor([tail], dtype=torch.long, device=dev),
                        attention_mask=torch.ones((1, len(cur_ids)), dtype=torch.long, device=dev),
                        past_key_values=cache,
                        cache_position=torch.arange(pin_len, len(cur_ids), dtype=torch.long, device=dev),
                        use_cache=True,
                    )
                    cache = out_t.past_key_values
            self._live_chat_cache = cache
            self._live_pin_len = pin_len
            self._live_turn_spans = spans
            self._live_messages = cur_msgs
            self._live_token_ids = cur_ids
            return True

        # Fresh session: prefill pinned [system_prompt] once.
        if not self.cfg.system_prompt.strip():
            return False
        sys_msgs = [{"role": "system", "content": self.cfg.system_prompt.strip()}]
        sys_ids = self._encode_chat_ids(sys_msgs, add_generation_prompt=False)
        if not sys_ids:
            return False
        dev = self._host_device
        out = self._model(
            input_ids=torch.tensor([sys_ids], dtype=torch.long, device=dev),
            attention_mask=torch.ones((1, len(sys_ids)), dtype=torch.long, device=dev),
            cache_position=torch.arange(0, len(sys_ids), dtype=torch.long, device=dev),
            use_cache=True,
        )
        self._live_chat_cache = out.past_key_values
        self._live_pin_len = len(sys_ids)
        self._live_turn_spans = []
        self._live_messages = sys_msgs
        self._live_token_ids = list(sys_ids)
        self._live_transition_tracker.reset()
        return True

    def _snip_oldest_live_turn(self) -> None:
        """Zero-invalidation sliding-window trim of the oldest turn out of ``_live_chat_cache``."""
        if self._live_chat_cache is None or not self._live_turn_spans or self._model is None:
            return
        drop_toks = self._live_turn_spans.pop(0)
        if drop_toks <= 0:
            return
        self._live_chat_cache = self.snap_engine.snip_and_shift_cache(
            self._live_chat_cache,
            self._model,
            pin_len=self._live_pin_len,
            drop_end=self._live_pin_len + drop_toks,
            device=self._host_device,
        )
        # Drop the oldest user+assistant pair after any leading system message
        start_idx = 1 if (self._live_messages and self._live_messages[0].get("role") == "system") else 0
        if len(self._live_messages) >= start_idx + 2:
            self._live_messages = self._live_messages[:start_idx] + self._live_messages[start_idx + 2 :]
            new_ids = self._encode_chat_ids(self._live_messages, add_generation_prompt=False)
            if new_ids is not None and len(new_ids) == self.snap_engine._get_base_attn_len(self._live_chat_cache):
                self._live_token_ids = new_ids
            else:
                # Re-sync token IDs cleanly if template boundary differs
                self._live_token_ids = self._live_token_ids[: self._live_pin_len] + self._live_token_ids[self._live_pin_len + drop_toks :]
        self.live_cache_snips += 1

    @torch.no_grad()
    def _generate_local_hf_live(
        self,
        active_snaps: list[UnifiedStateSnapshot],
        user_message: str,
        *,
        max_new_tokens: int,
        record_turn: bool,
    ) -> str | None:
        """Zero-invalidation generation: front-splice snapshots onto live cache -> prefill ONLY new user turn."""
        if not self._ensure_live_chat_cache():
            return None
        model = self._model
        tok = self._tokenizer
        dev = self._host_device

        q_msgs = self._live_messages + [{"role": "user", "content": user_message}]
        full_q_ids = self._encode_chat_ids(q_msgs, add_generation_prompt=True)
        if full_q_ids is None or len(full_q_ids) <= len(self._live_token_ids):
            return None
        if full_q_ids[: len(self._live_token_ids)] != self._live_token_ids:
            return None
        q_tail_ids = full_q_ids[len(self._live_token_ids) :]

        # Build ephemeral branch in <1 ms via zero-invalidation front-splice (0% chat recompute!)
        if active_snaps:
            branch_cache = self.snap_engine.front_splice_onto_cache(
                self._live_chat_cache,
                active_snaps,
                model,
                pin_len=self._live_pin_len,
                transition_masks=self._live_transition_tracker.masks,
                device=dev,
            )
        else:
            branch_cache = clone_dynamic_cache(self._live_chat_cache, getattr(model, "config", None), device=dev)
        past_len = self.snap_engine._get_base_attn_len(branch_cache)

        inp = torch.tensor([q_tail_ids], dtype=torch.long, device=dev)
        attn_mask = torch.ones((1, past_len + len(q_tail_ids)), dtype=torch.long, device=dev)
        cache_pos = torch.arange(past_len, past_len + len(q_tail_ids), dtype=torch.long, device=dev)

        out = model(
            input_ids=inp,
            attention_mask=attn_mask,
            past_key_values=branch_cache,
            cache_position=cache_pos,
            use_cache=True,
        )
        pkv = out.past_key_values
        next_tok = int(out.logits[0, -1].argmax().item())

        raw_eos = getattr(tok, "eos_token_id", None)
        if isinstance(raw_eos, int):
            eos_ids = {raw_eos}
        elif isinstance(raw_eos, (list, tuple, set)):
            eos_ids = {int(x) for x in raw_eos}
        else:
            eos_ids = set()
        pad_id = getattr(tok, "pad_token_id", None)
        gen_ids: list[int] = []
        cur_pos = past_len + len(q_tail_ids)

        for _ in range(int(max_new_tokens)):
            if next_tok in eos_ids or (pad_id is not None and next_tok == int(pad_id)):
                break
            gen_ids.append(next_tok)
            step_in = torch.tensor([[next_tok]], dtype=torch.long, device=dev)
            cur_mask = torch.ones((1, cur_pos + 1), dtype=torch.long, device=dev)
            step_pos = torch.tensor([cur_pos], dtype=torch.long, device=dev)
            out = model(
                input_ids=step_in,
                attention_mask=cur_mask,
                past_key_values=pkv,
                cache_position=step_pos,
                use_cache=True,
            )
            pkv = out.past_key_values
            next_tok = int(out.logits[0, -1].argmax().item())
            cur_pos += 1

        reply = str(tok.decode(gen_ids, skip_special_tokens=True)).strip()
        self.live_cache_hits += 1

        # Advance the pure (memory-free) live chat cache by ONLY the new turn while tracking M_l!
        if record_turn:
            done_msgs = q_msgs + [{"role": "assistant", "content": reply}]
            full_done_ids = self._encode_chat_ids(done_msgs, add_generation_prompt=False)
            if full_done_ids is not None and full_done_ids[: len(self._live_token_ids)] == self._live_token_ids:
                turn_delta = full_done_ids[len(self._live_token_ids) :]
                if turn_delta:
                    base_past = self.snap_engine._get_base_attn_len(self._live_chat_cache)
                    with self._live_transition_tracker.track(model):
                        adv = model(
                            input_ids=torch.tensor([turn_delta], dtype=torch.long, device=dev),
                            attention_mask=torch.ones((1, base_past + len(turn_delta)), dtype=torch.long, device=dev),
                            past_key_values=self._live_chat_cache,
                            cache_position=torch.arange(base_past, base_past + len(turn_delta), dtype=torch.long, device=dev),
                            use_cache=True,
                        )
                        self._live_chat_cache = adv.past_key_values
                    self._live_turn_spans.append(len(turn_delta))
                    self._live_messages = done_msgs
                    self._live_token_ids = full_done_ids
            else:
                self.reset_live_cache()

        return reply

    @torch.no_grad()
    def _generate_local_hf(
        self,
        active_snaps: list[UnifiedStateSnapshot],
        history_messages: list[dict[str, str]],
        *,
        max_new_tokens: int,
    ) -> str:
        """Ephemerally stack Sinter all-layer snapshots onto a clean branch and generate greedily."""
        model = self._model
        tok = self._tokenizer
        delims = self._host_delims or detect_system_delimiters(tok, getattr(model, "config", None))
        dev = self._host_device

        msgs = list(history_messages)
        if not active_snaps and self.cfg.system_prompt.strip():
            msgs = [{"role": "system", "content": self.cfg.system_prompt.strip()}] + msgs

        turn_ids = _encode_messages_for_branch(
            tok,
            msgs,
            delims,
            has_stacked_snapshots=bool(active_snaps),
        )

        if active_snaps:
            branch_cache = self.snap_engine.stack_onto_cache(None, active_snaps, model, device=dev)
            past_len = self.snap_engine._get_base_attn_len(branch_cache)
        else:
            branch_cache = None
            past_len = 0

        inp = torch.tensor([turn_ids], dtype=torch.long, device=dev)
        attn_mask = torch.ones((1, past_len + len(turn_ids)), dtype=torch.long, device=dev)
        cache_pos = torch.arange(past_len, past_len + len(turn_ids), dtype=torch.long, device=dev)

        out = model(
            input_ids=inp,
            attention_mask=attn_mask,
            past_key_values=branch_cache,
            cache_position=cache_pos,
            use_cache=True,
        )
        pkv = out.past_key_values
        next_tok = int(out.logits[0, -1].argmax().item())

        raw_eos = getattr(tok, "eos_token_id", None)
        if isinstance(raw_eos, int):
            eos_ids = {raw_eos}
        elif isinstance(raw_eos, (list, tuple, set)):
            eos_ids = {int(x) for x in raw_eos}
        else:
            eos_ids = set()
        pad_id = getattr(tok, "pad_token_id", None)
        gen_ids: list[int] = []
        cur_pos = past_len + len(turn_ids)

        for _ in range(int(max_new_tokens)):
            if next_tok in eos_ids or (pad_id is not None and next_tok == int(pad_id)):
                break
            gen_ids.append(next_tok)
            step_in = torch.tensor([[next_tok]], dtype=torch.long, device=dev)
            cur_mask = torch.ones((1, cur_pos + 1), dtype=torch.long, device=dev)
            step_pos = torch.tensor([cur_pos], dtype=torch.long, device=dev)
            out = model(
                input_ids=step_in,
                attention_mask=cur_mask,
                past_key_values=pkv,
                cache_position=step_pos,
                use_cache=True,
            )
            pkv = out.past_key_values
            next_tok = int(out.logits[0, -1].argmax().item())
            cur_pos += 1

        return str(tok.decode(gen_ids, skip_special_tokens=True)).strip()

    def chat(
        self,
        user_message: str,
        *,
        max_new_tokens: int | None = None,
        reheat: bool = True,
        advance_clock: bool = True,
        record_turn: bool = True,
    ) -> ContinuousTurnResult:
        """Run one continuous turn: fade clock -> recall/reheat -> clean-branch generation -> graduate oldest turn."""
        if self._model is None and self._custom_generate_fn is None:
            raise RuntimeError("No host attached; call attach_host(model, tok) or attach_callable_host(fn) first.")

        t0 = time.perf_counter()
        if advance_clock:
            self.pad.step_time_decay()
        turn = int(self.pad.turn_counter.item())

        # 1. Read & reheat M_theta with Adaptive Margin Gating
        rr = self.recall(user_message, reheat=reheat)

        # 2. Build rolling dialogue messages (recent active turns + current user prompt)
        history_msgs: list[dict[str, str]] = []
        for ex in self.recent_turns:
            history_msgs.append({"role": "user", "content": str(ex["user"])})
            history_msgs.append({"role": "assistant", "content": str(ex["assistant"])})
        history_msgs.append({"role": "user", "content": user_message})

        # 3. Generate reply via native clean-branch snapshots OR callable host
        snaps_stacked = 0
        if self._model is not None:
            active_snaps: list[UnifiedStateSnapshot] = []
            anc_by_id = {
                self.pad._normalize_anchor_fields(a)["anchor_id"]: a for a in self.pad.exact_anchors
            }
            seen_snap_ids: set[str] = set()
            for hit in rr.exact_anchors:
                for aid in (
                    hit["anchor_id"],
                    (hit.get("stitched_neighbor") or {}).get("anchor_id"),
                ):
                    if not aid or str(aid) in seen_snap_ids:
                        continue
                    anc = anc_by_id.get(str(aid))
                    if anc is not None:
                        snap, _ = self._ensure_anchor_snapshot(anc)
                        if snap is not None:
                            active_snaps.append(snap)
                            seen_snap_ids.add(str(aid))
            snaps_stacked = len(active_snaps)
            eff_max_new = self.cfg.max_new_tokens if max_new_tokens is None else int(max_new_tokens)
            live_reply: str | None = None
            if self.cfg.zero_invalidation_live_cache:
                live_reply = self._generate_local_hf_live(
                    active_snaps,
                    user_message,
                    max_new_tokens=eff_max_new,
                    record_turn=record_turn,
                )
            if live_reply is not None:
                reply = live_reply
            else:
                reply = self._generate_local_hf(
                    active_snaps,
                    history_msgs,
                    max_new_tokens=eff_max_new,
                )
        else:
            assert self._custom_generate_fn is not None
            recalled_texts: list[str] = []
            seen_txt: set[str] = set()
            for h in rr.exact_anchors:
                t = str(h["text"])
                if t not in seen_txt:
                    recalled_texts.append(t)
                    seen_txt.add(t)
                nb = h.get("stitched_neighbor")
                if isinstance(nb, dict) and nb.get("text"):
                    nt = str(nb["text"])
                    if nt not in seen_txt:
                        recalled_texts.append(nt)
                        seen_txt.add(nt)
            reply = str(self._custom_generate_fn(recalled_texts, history_msgs[:-1], user_message)).strip()

        # 4. Append turn to rolling window & smoothly graduate oldest turn into M_theta if over capacity
        graduated: dict[str, Any] | None = None
        if record_turn:
            self.recent_turns.append({"turn": turn, "user": user_message, "assistant": reply})
            graduated = self._graduate_oldest_turn_if_needed()

        if self.store is not None and self.cfg.autosave_every_turns > 0:
            if turn % int(self.cfg.autosave_every_turns) == 0:
                self.save_checkpoint(tag=f"auto_t{turn}")

        latency_ms = (time.perf_counter() - t0) * 1000.0
        return ContinuousTurnResult(
            reply=reply,
            turn=turn,
            availability=round(rr.availability, 4),
            recommended_gain_bias=rr.recommended_gain_bias,
            active_bank_ids=list(rr.active_bank_ids),
            recalled_anchors=list(rr.exact_anchors),
            snapshots_stacked=snaps_stacked,
            graduated_turn=graduated,
            host_fingerprint=self._host_fingerprint,
            latency_ms=round(latency_ms, 1),
            pad_status=self.pad.status_summary(),
        )

    def save_checkpoint(self, *, tag: str = "session", metrics: dict[str, Any] | None = None) -> Any:
        """Atomically persist ``M_theta`` (SHA-256 verified) + rolling window."""
        if self.store is None:
            raise RuntimeError("No pad_dir configured for this session.")
        meta = dict(metrics or {})
        meta["pad_status"] = self.pad.status_summary()
        meta["host_name"] = self._host_name
        rec = self.pad.save_checkpoint(self.store, tag=tag, metrics=meta)
        self._save_window_sidecar(rec.version)
        return rec

    def list_snapshots(self) -> list[Any]:
        if self.store is None:
            return []
        return self.store.list_snapshots()

    def rollback(self, *, version: int | None = None, warmup_host: bool = True) -> Any:
        """Atomically roll back ``M_theta`` + rolling window to a verified SHA-256 snapshot and re-sync host KV."""
        if self.store is None:
            raise RuntimeError("No pad_dir configured for this session.")
        rec, loaded_pad = PersistentMoEWeightPad.load_checkpoint(self.store, version=version, device=self.device)
        self.pad = loaded_pad
        self._load_window_sidecar(rec.version)
        self.reset_live_cache()
        if warmup_host and self._model is not None:
            for anc in self.pad.exact_anchors:
                self.pad._normalize_anchor_fields(anc)
                self._ensure_anchor_snapshot(anc)
        return rec

    def list_memories(self, *, sort_by: str = "heat") -> list[dict[str, Any]]:
        """Return structured view of all active anchors (with heat, core/pinned status, and supersession history)."""
        rows: list[dict[str, Any]] = []
        for anc in self.pad.exact_anchors:
            self.pad._normalize_anchor_fields(anc)
            rows.append(
                {
                    "anchor_id": anc["anchor_id"],
                    "text": anc["text"],
                    "heat": round(float(anc["heat"]), 4),
                    "pinned": bool(anc["pinned"]),
                    "core": bool(anc["core"]),
                    "recall_count": int(anc["recall_count"]),
                    "bank_id": int(anc["bank_id"]),
                    "turn": int(anc["turn"]),
                    "created_turn": int(anc["created_turn"]),
                    "superseded_history": list(anc["superseded_history"]),
                    "meta": dict(anc["meta"]),
                }
            )
        if sort_by == "turn":
            rows.sort(key=lambda r: r["turn"], reverse=True)
        else:
            rows.sort(key=lambda r: (1 if r["pinned"] else 0, r["heat"], r["turn"]), reverse=True)
        return rows


_CONTINUOUS_CMD_RE = re.compile(r"^\s*([/!])continuous(?:\s+(.*))?$", re.IGNORECASE | re.DOTALL)
_CORE_NAME_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,39}$")


def _normalize_core_name(name: str) -> str:
    slug = str(name or "").strip().lower().lstrip("@")
    if not _CORE_NAME_RE.match(slug):
        raise ValueError(
            f"Invalid core name {name!r}: use 1-40 lowercase letters, digits, '-' or '_' (starting with letter/digit)."
        )
    return slug


def _parse_core_spec_token(tok: str) -> tuple[str, float]:
    raw = tok.strip()
    if ":" in raw:
        n_s, w_s = raw.rsplit(":", 1)
        w = float(w_s)
    else:
        n_s, w = raw, 1.0
    if not (0.05 <= w <= 2.0):
        raise ValueError(f"Core weight must be in [0.05, 2.0], got {w}")
    return _normalize_core_name(n_s), round(float(w), 3)


def parse_continuous_command(text: str) -> tuple[str, str] | None:
    """Parse ``/continuous ...`` or ``!continuous ...`` into ``(subcommand, argument)``.

    Returns ``None`` if ``text`` is not a continuous-mode control command.
    Bare ``/continuous`` or ``!continuous`` maps to ``("toggle", "")``.
    """
    m = _CONTINUOUS_CMD_RE.match(str(text or ""))
    if not m:
        return None
    rest = (m.group(2) or "").strip()
    if not rest:
        return ("toggle", "")
    parts = rest.split(None, 1)
    sub = parts[0].strip().lower()
    arg = parts[1].strip() if len(parts) > 1 else ""
    return (sub, arg)


def _heat_bar_text(heat: float, width: int = 8) -> str:
    h = min(1.0, max(0.0, float(heat)))
    filled = int(round(h * width))
    return "[" + ("#" * filled) + ("-" * (width - filled)) + f"] {h:.2f}"


def _msg_content_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, dict) and item.get("type") in ("text", "input_text", "output_text"):
                parts.append(str(item.get("text") or ""))
            elif isinstance(item, str):
                parts.append(item)
        return "\n".join(p for p in parts if p)
    return ""


def _is_tool_result_msg(msg: dict[str, Any]) -> bool:
    """True when ``msg`` carries OpenAI ``tool`` or Anthropic ``tool_result`` blocks."""
    role = str(msg.get("role") or "")
    if role == "tool" or msg.get("tool_call_id"):
        return True
    content = msg.get("content")
    if isinstance(content, list):
        for blk in content:
            if isinstance(blk, dict) and blk.get("type") == "tool_result":
                return True
    return False


def _is_human_turn_start(msg: dict[str, Any]) -> bool:
    """True when ``msg`` opens a new human/status user turn (not an Anthropic tool_result carrier)."""
    return isinstance(msg, dict) and str(msg.get("role") or "") == "user" and not _is_tool_result_msg(msg)


def _extract_tool_names_from_msg(msg: dict[str, Any]) -> list[str]:
    names: list[str] = []
    tcs = msg.get("tool_calls")
    if isinstance(tcs, list):
        for tc in tcs:
            if isinstance(tc, dict):
                fn = tc.get("function")
                nm = fn.get("name") if isinstance(fn, dict) else tc.get("name")
                if nm:
                    names.append(str(nm))
    fc = msg.get("function_call")
    if isinstance(fc, dict) and fc.get("name"):
        names.append(str(fc["name"]))
    content = msg.get("content")
    if isinstance(content, list):
        for blk in content:
            if isinstance(blk, dict) and blk.get("type") == "tool_use" and blk.get("name"):
                names.append(str(blk["name"]))
    return names


def _group_completed_turn_units(msgs: list[Any]) -> list[list[int]]:
    """Group completed conversation turns as atomic index spans:
    ``[human_user_msg, assistant(tool_calls/text), tool_results..., final_assistant_reply]``.

    - System/developer messages are never included in any turn span.
    - Anthropic ``role="user"`` messages carrying ``tool_result`` blocks stay attached to
      their parent turn so ``tool_use``/``tool_result`` pairs are NEVER split or orphaned.
    - The final/active turn (containing the current prompt at ``msgs[-1]``) is never included.
    """
    n = len(msgs)
    if n < 2:
        return []
    # Find the index of the latest human user turn start (current active prompt)
    last_human_idx = -1
    for idx in range(n - 1, -1, -1):
        if _is_human_turn_start(msgs[idx]):
            last_human_idx = idx
            break
    if last_human_idx <= 0:
        return []

    units: list[list[int]] = []
    cur: list[int] = []
    for idx in range(0, last_human_idx):
        m = msgs[idx]
        if not isinstance(m, dict):
            continue
        role = str(m.get("role") or "")
        if role in ("system", "developer"):
            if cur:
                if any(str(msgs[j].get("role") or "") == "assistant" for j in cur):
                    units.append(cur)
                cur = []
            continue
        if _is_human_turn_start(m):
            if cur and any(str(msgs[j].get("role") or "") == "assistant" for j in cur):
                units.append(cur)
            cur = [idx]
        elif cur:
            # Attach assistant tool calls, tool outputs, Anthropic tool_result user msgs, and final reply atomically
            cur.append(idx)

    if cur and any(str(msgs[j].get("role") or "") == "assistant" for j in cur):
        units.append(cur)
    return units


def _estimate_span_tokens(msgs: list[Any], span: list[int]) -> int:
    """Deterministic ~4 chars/token estimate for an atomic turn unit (incl. tool calls/results)."""
    chars = 0
    for idx in span:
        if 0 <= idx < len(msgs):
            m = msgs[idx]
            if isinstance(m, dict):
                try:
                    chars += len(json.dumps(m, ensure_ascii=False, separators=(",", ":")))
                except Exception:
                    chars += len(str(m))
            else:
                chars += len(str(m))
    return max(4 * max(len(span), 1), chars // 4)


def _compute_epoch_trim_count(
    unit_tokens: list[int],
    max_window_tokens: int,
    min_keep_turns: int = 2,
) -> int:
    """Deterministic forward-scan Epoch Reset trim count.

    Walks completed turn units left-to-right maintaining the active epoch
    ``[epoch_start .. i]``. Whenever adding unit ``i`` exceeds ``max_window_tokens``,
    graduates the epoch and resets ``epoch_start = max(epoch_start + 1, i - min_keep_turns + 1)``.

    Because the decision at step ``i`` depends ONLY on the prefix ``unit_tokens[0..i]``,
    ``epoch_start`` remains IDENTICAL on every subsequent turn in the new epoch until
    the new epoch itself crosses ``max_window_tokens`` — preserving 100% upstream KV
    prefix cache hits across the entire epoch (~9x less wasted prefill than rolling trims!).
    """
    n = len(unit_tokens)
    if n == 0 or max_window_tokens <= 0:
        return 0
    keep = max(1, int(min_keep_turns))
    epoch_start = 0
    epoch_toks = 0
    for i, t in enumerate(unit_tokens):
        if epoch_toks + t > max_window_tokens and (i - epoch_start) >= keep:
            new_start = max(epoch_start + 1, i - keep + 1)
            epoch_start = new_start
            epoch_toks = sum(unit_tokens[epoch_start : i + 1])
        else:
            epoch_toks += t
    return epoch_start


def _are_chronological_neighbors(a: dict[str, Any], b: dict[str, Any]) -> bool:
    """Return True iff two adjacent anchors belong to the same sequential dialogue thread.

    Prevents unrelated standalone ``remember()`` facts from being force-stitched together
    while cleanly linking sequential session turns (``session_id``/``sess``) and graduated
    rolling-window dialogue turns (``kind == "graduated_turn"``).
    """
    ma = a.get("meta") if isinstance(a.get("meta"), dict) else {}
    mb = b.get("meta") if isinstance(b.get("meta"), dict) else {}
    sa = ma.get("session_id") or ma.get("sess")
    sb = mb.get("session_id") or mb.get("sess")
    if sa or sb:
        return bool(sa and sb and str(sa) == str(sb))
    if ma.get("kind") == "graduated_turn" and mb.get("kind") == "graduated_turn":
        sca = ma.get("scope")
        scb = mb.get("scope")
        if (sca or scb) and str(sca or "") != str(scb or ""):
            return False
        if "origin_turn" in ma and "origin_turn" in mb:
            try:
                return abs(int(ma["origin_turn"]) - int(mb["origin_turn"])) <= 2
            except Exception:
                pass
        ta = ma.get("turn", a.get("turn", 0))
        tb = mb.get("turn", b.get("turn", 0))
        try:
            return abs(int(ta) - int(tb)) <= 12
        except Exception:
            return True
    return False


def _anchor_to_hit_dict(
    anc: dict[str, Any],
    *,
    score: float,
    eff_score: float,
) -> dict[str, Any]:
    """Format a raw pad anchor dict into the standard ``PadReadResult.exact_anchors`` hit schema."""
    heat = float(anc.get("heat", 1.0))
    return {
        "anchor_id": str(anc["anchor_id"]),
        "score": round(float(score), 4),
        "eff_score": round(float(eff_score), 4),
        "heat": round(heat, 4),
        "heat_before": round(heat, 4),
        "recall_count": int(anc.get("recall_count", 0)),
        "pinned": bool(anc.get("pinned", False)),
        "core": bool(anc.get("core", False)),
        "bank_id": int(anc.get("bank_id", -1)),
        "text": str(anc.get("text") or ""),
        "turn": int(anc.get("turn", 0)),
        "meta": anc.get("meta") if isinstance(anc.get("meta"), dict) else {},
    }


def _expand_two_hop_and_neighbors(
    pad: PersistentMoEWeightPad,
    encoder: Any,
    q_key: torch.Tensor,
    query: str,
    stage1_hits: list[dict[str, Any]],
    *,
    reranker: Any = None,
    enable_engram: bool = True,
    enable_two_hop: bool = True,
    bridge_terms_k: int = 6,
    hop2_top_k: int = 10,
    hop2_min_cos: float = 0.0,
    query_blend: float = 0.35,
    use_heat_weighting: bool = True,
    enable_neighbor_expansion: bool = True,
    neighbor_seed_limit: int = 8,
    rerank_min_logit: float = -0.5,
    rerank_score_cache: dict[str, float] | None = None,
) -> list[dict[str, Any]]:
    """O(1) Memory Engram Expansion + Zero-LLM 2-Hop Bridge + Chronological Neighbor Expansion.

    Strictly idle-safe: if Stage-1 returns no candidates (or all seed logits are clearly
    irrelevant under the Cross-Encoder), skips expansion with zero extra work and zero FPR.
    When the Engram table already supplies O(1) co-occurrence bridges under a reranker, skips
    the redundant second embedding pass (faster & avoids candidate-pool dilution!).
    """
    if not stage1_hits or len(pad.exact_anchors) < 2:
        return list(stage1_hits)

    id_to_idx: dict[str, int] = {}
    for idx_a, anc in enumerate(pad.exact_anchors):
        pad._normalize_anchor_fields(anc)
        id_to_idx[str(anc["anchor_id"])] = idx_a

    cand_map: dict[str, dict[str, Any]] = {str(h["anchor_id"]): dict(h) for h in stage1_hits}

    # 0. Idle-turn Cross-Encoder guard before any expansion work
    best_seed = stage1_hits[0]
    if reranker is not None:
        seed_pool = stage1_hits[: min(8, len(stage1_hits))]
        seed_logits = reranker.score(query, [str(h.get("text") or "") for h in seed_pool])
        if rerank_score_cache is not None:
            for sh, lg in zip(seed_pool, seed_logits):
                rerank_score_cache[str(sh["anchor_id"])] = float(lg)
        best_i = max(range(len(seed_logits)), key=lambda i: float(seed_logits[i]))
        if float(seed_logits[best_i]) < float(rerank_min_logit) - 1.0:
            # Check if Engram has a razor-sharp exact identifier hit missed by Stage-1 top-8;
            # otherwise short-circuit cleanly on idle turns with 0 extra work!
            if not (enable_engram and getattr(pad, "engram", None) is not None and pad.engram.has_any_hit(query)):
                return list(stage1_hits)
            best_seed = seed_pool[best_i]
            # Still bail if even direct Engram hits are empty
            eg_probe = pad.engram.lookup(query, top_k=8, use_heat_weighting=use_heat_weighting, include_co_bridges=False)
            if not eg_probe["direct_scores"]:
                return list(stage1_hits)
        else:
            best_seed = seed_pool[best_i]

    # 1. O(1) Memory Engram Table lookup: exact n-grams + co-occurrence bridges + diverse entity profile
    engram_supplied_bridges = False
    eg_tbl = getattr(pad, "engram", None)
    if enable_engram and eg_tbl is not None and eg_tbl.total_docs > 0:
        eg = eg_tbl.lookup(
            query,
            top_k=16,
            use_heat_weighting=use_heat_weighting,
            include_co_bridges=True,
            max_bridge_hops=8,
        )
        # 1a. Exact 1/2/3-gram direct hits
        for aid, esc in list(eg["direct_scores"].items())[:14]:
            idx_a = id_to_idx.get(aid)
            if idx_a is None:
                continue
            if aid in cand_map:
                cand_map[aid]["score"] = round(min(1.0, float(cand_map[aid].get("score", 0.0)) + 0.18 * float(esc)), 4)
                cand_map[aid]["eff_score"] = round(
                    min(1.0, float(cand_map[aid].get("eff_score", 0.0)) + 0.14 * float(esc)), 4
                )
            elif reranker is not None:
                h_eg = _anchor_to_hit_dict(
                    pad.exact_anchors[idx_a],
                    score=0.55 * float(esc),
                    eff_score=0.55 * float(esc),
                )
                h_eg["engram_direct"] = True
                cand_map[aid] = h_eg

        # 1b. O(1) Co-occurrence bridge hits (multi-hop without a second embedder pass!)
        if eg["bridge_scores"] and reranker is not None:
            added_b = 0
            for aid, bsc in list(eg["bridge_scores"].items())[:8]:
                idx_a = id_to_idx.get(aid)
                if idx_a is None or aid in cand_map:
                    continue
                h_br = _anchor_to_hit_dict(
                    pad.exact_anchors[idx_a],
                    score=0.45 * float(bsc),
                    eff_score=0.45 * float(bsc),
                )
                h_br["hop"] = 2
                h_br["engram_bridge"] = True
                cand_map[aid] = h_br
                added_b += 1
            if added_b > 0:
                engram_supplied_bridges = True

        # 1c. Diversity-aware entity profile anchors (spread across sessions/threads!)
        if eg["entity_profile_anchors"] and reranker is not None:
            for aid in eg["entity_profile_anchors"][:6]:
                idx_a = id_to_idx.get(aid)
                if idx_a is None or aid in cand_map:
                    continue
                h_ep = _anchor_to_hit_dict(
                    pad.exact_anchors[idx_a],
                    score=0.35,
                    eff_score=0.35,
                )
                h_ep["engram_profile"] = True
                cand_map[aid] = h_ep

    # 2. Dense 2-Hop Bridge Expansion (runs when no reranker, or as fallback when Engram had no co-occurrence bridges)
    run_dense_2hop = enable_two_hop and bridge_terms_k > 0 and (reranker is None or not engram_supplied_bridges)
    if run_dense_2hop:
        n_docs = len(pad.exact_anchors)
        df: dict[str, int] = {}
        for anc in pad.exact_anchors:
            for tok in set(_pad_tokenize(str(anc.get("text") or ""))):
                df[tok] = df.get(tok, 0) + 1

        q_toks = set(_pad_tokenize(query))
        seed_text = str(best_seed.get("text") or "")
        # Map stemmed token -> original surface word so neural & n-gram embedders see clean words
        stem_to_surface: dict[str, str] = {}
        for raw_w in _PAD_TOK_RE.findall(seed_text.lower()):
            if len(raw_w) < 3 or raw_w.isdigit() or raw_w in _PAD_STOPWORDS:
                continue
            st = _pad_stem(raw_w)
            if st not in q_toks and st not in stem_to_surface:
                stem_to_surface[st] = raw_w
        bterms = sorted(
            stem_to_surface.keys(),
            key=lambda t: (math.log(1.0 + n_docs / (df.get(t, 0) + 1.0)), t),
            reverse=True,
        )
        chosen = [stem_to_surface[t] for t in bterms[: max(1, int(bridge_terms_k))]]
        if chosen:
            q2 = f"{query} {' '.join(chosen)}"
            enc_q = getattr(encoder, "encode_query_slots", None)
            q2_key = enc_q([q2])[0][0] if callable(enc_q) else encoder.encode_slots([q2])[0][0]
            alpha = min(0.80, max(0.05, float(query_blend)))
            q_blend = F.normalize(
                (1.0 - alpha) * q_key.float() + alpha * q2_key.float(),
                p=2,
                dim=-1,
                eps=1e-6,
            )
            hop2 = pad.read(
                q_blend,
                query_text=q2,
                reheat=False,
                exact_top_k=max(1, int(hop2_top_k)),
                exact_min_cos=float(hop2_min_cos),
                exact_margin=None,
                exact_min_secondary_cos=0.0,
                exact_use_heat_weighting=use_heat_weighting,
            )
            for h2 in hop2.exact_anchors:
                aid2 = str(h2["anchor_id"])
                if aid2 not in cand_map:
                    hc = dict(h2)
                    hc["hop"] = 2
                    cand_map[aid2] = hc

    # 3. Chronological Neighbor Pool Expansion (adjacent dialogue turns within same thread/session)
    if enable_neighbor_expansion and neighbor_seed_limit > 0:
        n_anc = len(pad.exact_anchors)
        for h in list(cand_map.values())[: int(neighbor_seed_limit)]:
            idx0 = id_to_idx.get(str(h["anchor_id"]))
            if idx0 is None:
                continue
            anc0 = pad.exact_anchors[idx0]
            for nb in (idx0 - 1, idx0 + 1):
                if 0 <= nb < n_anc:
                    anc_nb = pad.exact_anchors[nb]
                    aid_nb = str(anc_nb["anchor_id"])
                    if aid_nb not in cand_map and _are_chronological_neighbors(anc0, anc_nb):
                        nb_hit = _anchor_to_hit_dict(
                            anc_nb,
                            score=float(h.get("score", 0.0)) * 0.88,
                            eff_score=float(h.get("eff_score", 0.0)) * 0.88,
                        )
                        nb_hit["neighbor_of"] = str(h["anchor_id"])
                        cand_map[aid_nb] = nb_hit

    return list(cand_map.values())


def _stitch_chronological_neighbors(
    pad: PersistentMoEWeightPad,
    q_key: torch.Tensor,
    query: str,
    winners: list[dict[str, Any]],
    *,
    reranker: Any = None,
    max_stitch_parents: int = 2,
    rerank_score_cache: dict[str, float] | None = None,
    exclude_anchor_ids: set[str] | None = None,
) -> list[dict[str, Any]]:
    """Attach the single best immediate chronological dialogue neighbor onto top surviving hits."""
    if not winners or max_stitch_parents <= 0 or len(pad.exact_anchors) < 2:
        return winners

    id_to_idx: dict[str, int] = {}
    for idx_a, anc in enumerate(pad.exact_anchors):
        pad._normalize_anchor_fields(anc)
        id_to_idx[str(anc["anchor_id"])] = idx_a

    claimed_ids = {str(h["anchor_id"]) for h in winners}
    if exclude_anchor_ids:
        claimed_ids.update(str(x) for x in exclude_anchor_ids)
    n_anc = len(pad.exact_anchors)
    k_cpu = q_key.detach().float().cpu()
    out = [dict(h) for h in winners]

    for i in range(min(int(max_stitch_parents), len(out))):
        hit = out[i]
        idx0 = id_to_idx.get(str(hit["anchor_id"]))
        if idx0 is None:
            continue
        anc0 = pad.exact_anchors[idx0]
        nbs: list[int] = []
        for nb in (idx0 - 1, idx0 + 1):
            if 0 <= nb < n_anc:
                anc_nb = pad.exact_anchors[nb]
                aid_nb = str(anc_nb["anchor_id"])
                if aid_nb not in claimed_ids and _are_chronological_neighbors(anc0, anc_nb):
                    nbs.append(nb)
        if not nbs:
            continue
        if len(nbs) == 1:
            best_nb = nbs[0]
        elif reranker is not None:
            scores_nb: list[float] = []
            missing_pos: list[int] = []
            missing_docs: list[str] = []
            for pos, nb in enumerate(nbs):
                aid_nb = str(pad.exact_anchors[nb]["anchor_id"])
                if rerank_score_cache is not None and aid_nb in rerank_score_cache:
                    scores_nb.append(rerank_score_cache[aid_nb])
                else:
                    scores_nb.append(0.0)
                    missing_pos.append(pos)
                    missing_docs.append(str(pad.exact_anchors[nb].get("text") or ""))
            if missing_docs:
                new_logits = reranker.score(query, missing_docs)
                for pos, lg in zip(missing_pos, new_logits):
                    lg_f = float(lg)
                    scores_nb[pos] = lg_f
                    if rerank_score_cache is not None:
                        rerank_score_cache[str(pad.exact_anchors[nbs[pos]]["anchor_id"])] = lg_f
            best_nb = nbs[max(range(len(nbs)), key=lambda j: scores_nb[j])]
        else:
            best_nb = max(
                nbs,
                key=lambda nb: float(torch.dot(pad.exact_anchors[nb]["key_vec"].float().cpu(), k_cpu).item()),
            )
        anc_best = pad.exact_anchors[best_nb]
        aid_best = str(anc_best["anchor_id"])
        claimed_ids.add(aid_best)
        hit["stitched_neighbor"] = {
            "anchor_id": aid_best,
            "text": str(anc_best.get("text") or ""),
            "offset": int(best_nb - idx0),
            "turn": int(anc_best.get("turn", 0)),
            "meta": anc_best.get("meta") if isinstance(anc_best.get("meta"), dict) else {},
        }
    return out


def _rerank_anchor_hits(
    reranker: Any,
    query: str,
    hits: list[dict[str, Any]],
    *,
    top_k: int,
    min_logit: float = -0.5,
    fuse_alpha: float = 0.25,
    score_cache: dict[str, float] | None = None,
) -> list[dict[str, Any]]:
    """Stage-2 Cross-Encoder reranking + Stage-1/2 probability fusion."""
    if not hits or top_k <= 0:
        return []
    logits: list[float] = [0.0] * len(hits)
    uncached_idx: list[int] = []
    uncached_docs: list[str] = []
    for i, h in enumerate(hits):
        aid = str(h.get("anchor_id") or "")
        if score_cache is not None and aid and aid in score_cache:
            logits[i] = float(score_cache[aid])
        else:
            uncached_idx.append(i)
            uncached_docs.append(str(h.get("text") or ""))
    if uncached_docs:
        new_logits = reranker.score(query, uncached_docs)
        for i, lg in zip(uncached_idx, new_logits):
            lg_f = float(lg)
            logits[i] = lg_f
            if score_cache is not None:
                aid = str(hits[i].get("anchor_id") or "")
                if aid:
                    score_cache[aid] = lg_f
    scored: list[tuple[float, float, dict[str, Any]]] = []
    for h, lg_f in zip(hits, logits):
        if lg_f < float(min_logit):
            continue
        prob = 1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, lg_f))))
        s1 = float(h.get("eff_score", h.get("score", 0.0)))
        fused = (1.0 - float(fuse_alpha)) * prob + float(fuse_alpha) * s1
        hc = dict(h)
        hc["rerank_logit"] = round(lg_f, 4)
        hc["eff_score"] = round(fused, 4)
        scored.append((fused, lg_f, hc))
    scored.sort(key=lambda x: (x[0], x[1]), reverse=True)
    return [x[2] for x in scored[:top_k]]


def _format_graduated_turn_unit(
    msgs: list[Any],
    unit_indices: list[int],
    *,
    max_chars: int = 320,
) -> str:
    """Summarize one atomic turn unit (user prompt + optional tools used + final assistant reply)."""
    u_txt = _msg_content_text(msgs[unit_indices[0]].get("content")).strip()
    tool_names: list[str] = []
    seen_tools: set[str] = set()
    final_a_txt = ""
    for j in unit_indices[1:]:
        m = msgs[j]
        if not isinstance(m, dict):
            continue
        for tn in _extract_tool_names_from_msg(m):
            if tn not in seen_tools:
                seen_tools.add(tn)
                tool_names.append(tn)
        if str(m.get("role") or "") == "assistant":
            at = _msg_content_text(m.get("content")).strip()
            if at:
                final_a_txt = at
    if not u_txt and not final_a_txt and not tool_names:
        return ""
    u_clean = " ".join(u_txt.split())
    a_clean = " ".join(final_a_txt.split())
    t_str = (", ".join(tool_names[:6]) + ("…" if len(tool_names) > 6 else "")) if tool_names else ""
    overhead = 40 + (len(t_str) + 10 if t_str else 0)
    half = max(44, (max_chars - overhead) // 2)
    if len(u_clean) > half:
        u_clean = u_clean[: half - 1].rstrip() + "…"
    if len(a_clean) > half:
        a_clean = a_clean[: half - 1].rstrip() + "…"
    parts = [f"Earlier exchange — User: {u_clean}"]
    if t_str:
        parts.append(f"Tools: {t_str}")
    if a_clean:
        parts.append(f"Assistant: {a_clean}")
    return " | ".join(parts)


def format_continuous_wire_response(
    text: str,
    *,
    api_format: str = "openai",
    stream: bool = False,
    model: str = "sinter-continuous",
) -> tuple[str, bytes]:
    """Build a 0-upstream-token OpenAI/Anthropic/Responses JSON or SSE HTTP reply."""
    now = int(time.time())
    rid = f"sinter-cont-{now}"
    if api_format == "anthropic":
        if stream:
            events = [
                f"event: message_start\ndata: {json.dumps({'type': 'message_start', 'message': {'id': rid, 'type': 'message', 'role': 'assistant', 'model': model, 'content': [], 'stop_reason': None, 'usage': {'input_tokens': 0, 'output_tokens': 0}}})}\n\n",
                f"event: content_block_start\ndata: {json.dumps({'type': 'content_block_start', 'index': 0, 'content_block': {'type': 'text', 'text': ''}})}\n\n",
                f"event: content_block_delta\ndata: {json.dumps({'type': 'content_block_delta', 'index': 0, 'delta': {'type': 'text_delta', 'text': text}})}\n\n",
                f"event: content_block_stop\ndata: {json.dumps({'type': 'content_block_stop', 'index': 0})}\n\n",
                f"event: message_delta\ndata: {json.dumps({'type': 'message_delta', 'delta': {'stop_reason': 'end_turn'}, 'usage': {'output_tokens': 0}})}\n\n",
                f"event: message_stop\ndata: {json.dumps({'type': 'message_stop'})}\n\n",
            ]
            return "text/event-stream; charset=utf-8", "".join(events).encode("utf-8")
        body = {
            "id": rid,
            "type": "message",
            "role": "assistant",
            "model": model,
            "content": [{"type": "text", "text": text}],
            "stop_reason": "end_turn",
            "usage": {"input_tokens": 0, "output_tokens": 0},
        }
        return "application/json", json.dumps(body).encode("utf-8")

    if api_format == "responses":
        body = {
            "id": rid,
            "object": "response",
            "created_at": now,
            "status": "completed",
            "model": model,
            "output": [
                {
                    "id": f"msg-{now}",
                    "type": "message",
                    "role": "assistant",
                    "status": "completed",
                    "content": [{"type": "output_text", "text": text}],
                }
            ],
            "output_text": text,
            "usage": {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0},
        }
        if stream:
            sse = (
                f"event: response.output_text.delta\ndata: {json.dumps({'type': 'response.output_text.delta', 'delta': text})}\n\n"
                f"event: response.completed\ndata: {json.dumps({'type': 'response.completed', 'response': body})}\n\n"
            )
            return "text/event-stream; charset=utf-8", sse.encode("utf-8")
        return "application/json", json.dumps(body).encode("utf-8")

    # Standard OpenAI /v1/chat/completions
    if stream:
        c1 = {
            "id": rid,
            "object": "chat.completion.chunk",
            "created": now,
            "model": model,
            "choices": [{"index": 0, "delta": {"role": "assistant", "content": text}, "finish_reason": None}],
        }
        c2 = {
            "id": rid,
            "object": "chat.completion.chunk",
            "created": now,
            "model": model,
            "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
        }
        sse = f"data: {json.dumps(c1)}\n\ndata: {json.dumps(c2)}\n\ndata: [DONE]\n\n"
        return "text/event-stream; charset=utf-8", sse.encode("utf-8")

    body = {
        "id": rid,
        "object": "chat.completion",
        "created": now,
        "model": model,
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": text},
                "finish_reason": "stop",
            }
        ],
        "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
    }
    return "application/json", json.dumps(body).encode("utf-8")


class ContinuousModeController:
    """Cross-process shared controller powering ``/continuous`` across Proxy, Gateway UI, and MCP.

    Stores toggle state in ``<pad_dir>/continuous_state.json`` and lived memory
    weights in ``<pad_dir>`` via SHA-256 ``VersionedPadCheckpointStore``, so
    toggling Continuous Mode in ``sinter-mcp`` is immediately visible to
    ``sinter-gateway`` (and vice versa) with zero per-harness plugins.
    """

    def __init__(
        self,
        pad_dir: str | Path,
        encoder: Any,
        *,
        default_enabled: bool = False,
        recent_window_turns: int = 12,
        trim_stride: int = 6,
        trim_graduated_messages: bool = True,
        max_window_tokens: int = 0,
        min_keep_turns: int = 2,
        reranker: Any = None,
        autosave_every_turns: int = 5,
        max_auto_snapshots: int = 4,
        max_total_snapshots: int = 12,
        pad_num_slots: int = 1,
        pad_bank_hidden_dim: int = 32,
        pad_max_banks: int = 32,
        pad_spawn_cos_threshold: float = 0.45,
    ) -> None:
        self.pad_dir = Path(pad_dir)
        self.pad_dir.mkdir(parents=True, exist_ok=True)
        self.state_path = self.pad_dir / "continuous_state.json"
        self.encoder = encoder
        self.reranker = reranker
        self._default_enabled = bool(default_enabled)
        self._recent_window_turns = max(1, int(recent_window_turns))
        self._trim_stride = max(1, int(trim_stride))
        self._trim_graduated_messages = bool(trim_graduated_messages)
        self._max_window_tokens = max(0, int(max_window_tokens))
        self._min_keep_turns = max(1, int(min_keep_turns))
        self._autosave_every_turns = max(0, int(autosave_every_turns))
        self._max_auto_snapshots = max(1, int(max_auto_snapshots))
        self._max_total_snapshots = max(self._max_auto_snapshots, int(max_total_snapshots))
        self._pad_num_slots = max(1, int(pad_num_slots))
        self._pad_bank_hidden_dim = max(8, int(pad_bank_hidden_dim))
        self._pad_max_banks = max(4, int(pad_max_banks))
        self._pad_spawn_cos_threshold = float(pad_spawn_cos_threshold)

        self._lock = threading.RLock()
        self._state_mtime: float = -1.0
        self._state: dict[str, Any] = {
            "default_enabled": self._default_enabled,
            "scopes": {},
            "active_cores": {},
            "primary_cores": {},
            "recent_window_turns": None,
            "trim_stride": None,
            "trim_graduated_messages": None,
            "max_window_tokens_by_scope": {},
            "min_keep_turns_by_scope": {},
            "graduated_hashes_by_scope": {},
        }
        self._sessions: dict[str, ContinuousSinterSession] = {}
        self._core_manifest_mtimes: dict[str, float] = {}
        self._load_state_locked(force=True)

    @property
    def _session(self) -> ContinuousSinterSession | None:
        return self._sessions.get("default")

    @classmethod
    def default_pad_dir_for_db(cls, db_path: str | Path) -> Path:
        p = Path(str(db_path or "sinter.db"))
        parent = p.parent if str(p.parent) not in ("", ".") else Path.cwd()
        return parent / f"{p.stem}_continuous_pad"

    def _core_dir(self, core_name: str) -> Path:
        slug = _normalize_core_name(core_name)
        if slug == "default":
            return self.pad_dir
        return self.pad_dir / "cores" / slug

    def _core_meta_path(self, core_name: str) -> Path:
        return self._core_dir(core_name) / "core_meta.json"

    def _read_core_meta_locked(self, core_name: str) -> dict[str, Any]:
        slug = _normalize_core_name(core_name)
        mp = self._core_meta_path(slug)
        if mp.exists():
            try:
                data = json.loads(mp.read_text(encoding="utf-8"))
                if isinstance(data, dict):
                    data.setdefault("name", slug)
                    data.setdefault("persona", "")
                    data.setdefault("description", "")
                    data.setdefault("lineage", [])
                    return data
            except Exception:
                pass
        return {
            "name": slug,
            "persona": "",
            "description": ("Default continuous lived pad" if slug == "default" else ""),
            "created_at": time.time(),
            "lineage": [],
        }

    def _write_core_meta_locked(self, core_name: str, meta: dict[str, Any]) -> None:
        slug = _normalize_core_name(core_name)
        cdir = self._core_dir(slug)
        cdir.mkdir(parents=True, exist_ok=True)
        mp = cdir / "core_meta.json"
        out = dict(meta)
        out["name"] = slug
        tmp = mp.with_suffix(".tmp")
        tmp.write_text(json.dumps(out, indent=2), encoding="utf-8")
        tmp.replace(mp)

    def _available_core_names_locked(self) -> list[str]:
        names = ["default"]
        cores_root = self.pad_dir / "cores"
        if cores_root.is_dir():
            for child in sorted(cores_root.iterdir()):
                if child.is_dir() and _CORE_NAME_RE.match(child.name) and child.name != "default":
                    names.append(child.name)
        return names

    def _active_cores_locked(self, scope: str) -> list[dict[str, Any]]:
        sc = self._norm_scope(scope)
        ac_map = self._state.get("active_cores") or {}
        raw_list = ac_map.get(sc) or ac_map.get("global")
        avail = set(self._available_core_names_locked())
        if isinstance(raw_list, list) and raw_list:
            cleaned: list[dict[str, Any]] = []
            seen: set[str] = set()
            for item in raw_list:
                if not isinstance(item, dict):
                    continue
                nm = str(item.get("name") or "").strip().lower()
                if nm in avail and nm not in seen:
                    w = min(2.0, max(0.05, float(item.get("weight", 1.0))))
                    cleaned.append({"name": nm, "weight": round(w, 3)})
                    seen.add(nm)
            if cleaned:
                return cleaned
        return [{"name": "default", "weight": 1.0}]

    def _primary_core_locked(self, scope: str) -> str:
        sc = self._norm_scope(scope)
        active = self._active_cores_locked(sc)
        active_names = [c["name"] for c in active]
        pm = self._state.get("primary_cores") or {}
        cand = str(pm.get(sc) or pm.get("global") or "").strip().lower()
        if cand in active_names:
            return cand
        return active_names[0]

    def _set_active_cores_locked(
        self,
        scope: str,
        cores: list[dict[str, Any]],
        *,
        primary: str | None = None,
    ) -> None:
        sc = self._norm_scope(scope)
        if not cores:
            cores = [{"name": "default", "weight": 1.0}]
        ac_map = dict(self._state.get("active_cores") or {})
        ac_map[sc] = [{"name": str(c["name"]), "weight": round(float(c.get("weight", 1.0)), 3)} for c in cores]
        self._state["active_cores"] = ac_map
        names = [c["name"] for c in ac_map[sc]]
        pm = dict(self._state.get("primary_cores") or {})
        if primary and primary in names:
            pm[sc] = primary
        elif pm.get(sc) not in names:
            pm[sc] = names[0]
        self._state["primary_cores"] = pm
        self._save_state_locked()

    def _load_state_locked(self, *, force: bool = False) -> None:
        if not self.state_path.exists():
            return
        try:
            mt = self.state_path.stat().st_mtime
        except OSError:
            return
        if not force and mt == self._state_mtime:
            return
        try:
            raw = json.loads(self.state_path.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                self._state["default_enabled"] = bool(raw.get("default_enabled", self._default_enabled))
                self._state["scopes"] = dict(raw.get("scopes") or {})
                self._state["active_cores"] = dict(raw.get("active_cores") or {})
                self._state["primary_cores"] = dict(raw.get("primary_cores") or {})
                rwt = raw.get("recent_window_turns")
                self._state["recent_window_turns"] = (max(1, int(rwt)) if rwt is not None else None)
                tst = raw.get("trim_stride")
                self._state["trim_stride"] = (max(1, int(tst)) if tst is not None else None)
                tgm = raw.get("trim_graduated_messages")
                self._state["trim_graduated_messages"] = (bool(tgm) if tgm is not None else None)
                mwt_raw = raw.get("max_window_tokens_by_scope")
                if isinstance(mwt_raw, dict):
                    self._state["max_window_tokens_by_scope"] = {
                        str(k): max(0, int(v)) for k, v in mwt_raw.items() if v is not None
                    }
                mkt_raw = raw.get("min_keep_turns_by_scope")
                if isinstance(mkt_raw, dict):
                    self._state["min_keep_turns_by_scope"] = {
                        str(k): max(1, int(v)) for k, v in mkt_raw.items() if v is not None
                    }
                gh_map_raw = raw.get("graduated_hashes_by_scope")
                if isinstance(gh_map_raw, dict):
                    self._state["graduated_hashes_by_scope"] = {
                        str(k): list(v)[-512:] for k, v in gh_map_raw.items() if isinstance(v, list)
                    }
                elif isinstance(raw.get("graduated_hashes"), list):
                    # Backward-compatible migration of legacy global graduated_hashes list
                    self._state["graduated_hashes_by_scope"] = {
                        "global": list(raw.get("graduated_hashes") or [])[-512:]
                    }
                self._state_mtime = mt
        except Exception:
            pass

    def _save_state_locked(self) -> None:
        tmp = self.state_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self._state, indent=2), encoding="utf-8")
        tmp.replace(self.state_path)
        try:
            self._state_mtime = self.state_path.stat().st_mtime
        except OSError:
            pass

    def _effective_window_turns(self) -> int:
        v = self._state.get("recent_window_turns")
        return max(1, int(v)) if v is not None else self._recent_window_turns

    def _effective_trim_stride(self) -> int:
        v = self._state.get("trim_stride")
        return max(1, int(v)) if v is not None else self._trim_stride

    def _effective_trim_graduated(self) -> bool:
        v = self._state.get("trim_graduated_messages")
        return bool(v) if v is not None else self._trim_graduated_messages

    def _effective_max_window_tokens(self, scope: str | None = None) -> int:
        sc = self._norm_scope(scope)
        m = self._state.get("max_window_tokens_by_scope") or {}
        if sc in m:
            return max(0, int(m[sc]))
        if "global" in m:
            return max(0, int(m["global"]))
        return self._max_window_tokens

    def _effective_min_keep_turns(self, scope: str | None = None) -> int:
        sc = self._norm_scope(scope)
        m = self._state.get("min_keep_turns_by_scope") or {}
        if sc in m:
            return max(1, int(m[sc]))
        if "global" in m:
            return max(1, int(m["global"]))
        return self._min_keep_turns

    def _compact_pad_config(self) -> PadConfig:
        """Compact ~25 KB/bank PadConfig for Stage 3 gateway/continuous mode (capped <= ~2 MB total)."""
        enc_dim = int(EmbedderPadAdapter(self.encoder).dim)
        return PadConfig(
            num_slots=self._pad_num_slots,
            canonical_dim=enc_dim,
            max_banks=self._pad_max_banks,
            bank_hidden_dim=self._pad_bank_hidden_dim,
            slow_hidden_dim=self._pad_bank_hidden_dim,
            spawn_cos_threshold=self._pad_spawn_cos_threshold,
        )

    def _migrate_pad_dimension_locked(self, old_sess: ContinuousSinterSession, core_dir: Path) -> ContinuousSinterSession:
        """Losslessly re-index active anchors into a compact/new-dim pad & prune bloated legacy snapshots."""
        old_dim = int(old_sess.pad.cfg.canonical_dim)
        old_slots = int(old_sess.pad.cfg.num_slots)
        old_hidden = int(old_sess.pad.cfg.bank_hidden_dim)
        old_turn = int(old_sess.pad.turn_counter.item())
        old_anchors = [old_sess.pad._normalize_anchor_fields(dict(a)) for a in old_sess.pad.exact_anchors]
        old_window = list(old_sess.recent_turns)

        sess_cfg = ContinuousSessionConfig(
            recent_window_turns=self._effective_window_turns(),
            autosave_every_turns=self._autosave_every_turns,
        )
        new_sess = ContinuousSinterSession(
            encoder=self.encoder,
            pad_dir=core_dir,
            pad_config=self._compact_pad_config(),
            session_config=sess_cfg,
            device="cpu",
        )
        new_sess.pad.turn_counter.fill_(old_turn)
        new_sess.recent_turns = old_window

        for anc in old_anchors:
            txt = str(anc.get("text") or "").strip()
            if not txt:
                continue
            slots = new_sess.encoder.encode_slots([txt])[0]
            new_sess.pad.write(
                slots[0],
                slots,
                exact_fact_text=txt,
                exact_fact_meta=dict(anc.get("meta") or {}),
                anchor_id=str(anc["anchor_id"]),
                pinned=bool(anc.get("pinned", False)),
                initial_heat=float(anc.get("heat", 1.0)),
                advance_turn=False,
                consolidate_slow=bool(anc.get("core", False) or anc.get("pinned", False)),
            )
            # Preserve exact historical metadata (recall_count, created_turn, superseded_history, heat)
            for na in new_sess.pad.exact_anchors:
                if na.get("anchor_id") == anc["anchor_id"]:
                    na["turn"] = int(anc.get("turn", old_turn))
                    na["created_turn"] = int(anc.get("created_turn", old_turn))
                    na["recall_count"] = int(anc.get("recall_count", 0))
                    na["core"] = bool(anc.get("core", False))
                    na["heat"] = 1.0 if na["pinned"] else float(anc.get("heat", 1.0))
                    na["superseded_history"] = list(anc.get("superseded_history") or [])
                    break

        tag = (
            f"migrated_dim_{old_dim}_to_{new_sess.encoder.dim}"
            if old_dim != new_sess.encoder.dim
            else f"compacted_s{old_slots}h{old_hidden}_to_s{self._pad_num_slots}h{self._pad_bank_hidden_dim}"
        )
        new_rec = new_sess.save_checkpoint(
            tag=tag,
            metrics={
                "migrated_from_dim": old_dim,
                "migrated_to_dim": new_sess.encoder.dim,
                "old_slots": old_slots,
                "new_slots": self._pad_num_slots,
                "anchors": len(old_anchors),
            },
        )
        if new_sess.store is not None:
            new_sess.store.prune_snapshots(
                keep_auto=self._max_auto_snapshots,
                keep_total=self._max_total_snapshots,
                drop_auto_before_version=new_rec.version,
            )
        return new_sess

    def _ensure_session_locked(self, core_name: str = "default") -> ContinuousSinterSession:
        slug = _normalize_core_name(core_name)
        cdir = self._core_dir(slug)
        cdir.mkdir(parents=True, exist_ok=True)
        manifest = cdir / "manifest.json"
        cur_mt = manifest.stat().st_mtime if manifest.exists() else -1.0
        prev_mt = self._core_manifest_mtimes.get(slug, -1.0)
        if slug not in self._sessions or (cur_mt > 0 and cur_mt != prev_mt):
            sess_cfg = ContinuousSessionConfig(
                recent_window_turns=self._effective_window_turns(),
                autosave_every_turns=self._autosave_every_turns,
            )
            pad_cfg = self._compact_pad_config()
            loaded = ContinuousSinterSession.open(
                cdir,
                encoder=self.encoder,
                pad_config=pad_cfg,
                session_config=sess_cfg,
                device="cpu",
            )
            needs_migration = (
                int(loaded.pad.cfg.canonical_dim) != int(pad_cfg.canonical_dim)
                or int(loaded.pad.cfg.num_slots) > int(pad_cfg.num_slots)
                or int(loaded.pad.cfg.bank_hidden_dim) > int(pad_cfg.bank_hidden_dim)
            )
            if needs_migration:
                loaded = self._migrate_pad_dimension_locked(loaded, cdir)
            self._sessions[slug] = loaded
            self._core_manifest_mtimes[slug] = manifest.stat().st_mtime if manifest.exists() else -1.0
        return self._sessions[slug]

    def _save_pad_locked(self, tag: str = "continuous", *, core_name: str = "default") -> Any:
        slug = _normalize_core_name(core_name)
        sess = self._sessions.get(slug)
        if sess is None:
            sess = self._ensure_session_locked(slug)
        rec = sess.save_checkpoint(tag=tag)
        if sess.store is not None:
            sess.store.prune_snapshots(
                keep_auto=self._max_auto_snapshots,
                keep_total=self._max_total_snapshots,
            )
        manifest = self._core_dir(slug) / "manifest.json"
        if manifest.exists():
            self._core_manifest_mtimes[slug] = manifest.stat().st_mtime
        return rec

    def _norm_scope(self, scope: str | None) -> str:
        s = str(scope or "global").strip()
        return s if s else "global"

    def is_enabled(self, scope: str | None = None) -> bool:
        with self._lock:
            self._load_state_locked()
            sc = self._norm_scope(scope)
            scopes = self._state.get("scopes") or {}
            if sc in scopes:
                return bool(scopes[sc])
            if "global" in scopes:
                return bool(scopes["global"])
            return bool(self._state.get("default_enabled", self._default_enabled))

    def set_enabled(
        self,
        enabled: bool,
        *,
        scope: str | None = None,
        recent_window_turns: int | None = None,
        trim_stride: int | None = None,
        trim_graduated_messages: bool | None = None,
        max_window_tokens: int | None = None,
        min_keep_turns: int | None = None,
    ) -> dict[str, Any]:
        with self._lock:
            self._load_state_locked()
            sc = self._norm_scope(scope)
            scopes = dict(self._state.get("scopes") or {})
            scopes[sc] = bool(enabled)
            self._state["scopes"] = scopes
            if recent_window_turns is not None:
                self._state["recent_window_turns"] = max(1, int(recent_window_turns))
            if trim_stride is not None:
                self._state["trim_stride"] = max(1, int(trim_stride))
            if trim_graduated_messages is not None:
                self._state["trim_graduated_messages"] = bool(trim_graduated_messages)
            if max_window_tokens is not None:
                mwt = dict(self._state.get("max_window_tokens_by_scope") or {})
                mwt[sc] = max(0, int(max_window_tokens))
                self._state["max_window_tokens_by_scope"] = mwt
            if min_keep_turns is not None:
                mkt = dict(self._state.get("min_keep_turns_by_scope") or {})
                mkt[sc] = max(1, int(min_keep_turns))
                self._state["min_keep_turns_by_scope"] = mkt
            self._save_state_locked()
            return self.status_dict(scope=sc)

    def list_cores(self, *, scope: str | None = None) -> list[dict[str, Any]]:
        """List all available Persona Cores with mounted state, weights, memory counts, and persona directives."""
        with self._lock:
            self._load_state_locked()
            sc = self._norm_scope(scope)
            active_map = {c["name"]: float(c["weight"]) for c in self._active_cores_locked(sc)}
            primary = self._primary_core_locked(sc)
            rows: list[dict[str, Any]] = []
            for nm in self._available_core_names_locked():
                sess = self._ensure_session_locked(nm)
                meta = self._read_core_meta_locked(nm)
                st = sess.pad.status_summary()
                snaps = sess.list_snapshots()
                rows.append(
                    {
                        "name": nm,
                        "mounted": nm in active_map,
                        "weight": active_map.get(nm, 0.0),
                        "primary": nm == primary,
                        "persona": str(meta.get("persona") or ""),
                        "description": str(meta.get("description") or ""),
                        "lineage": list(meta.get("lineage") or []),
                        "pad": st,
                        "snapshot_count": len(snaps),
                    }
                )
            return rows

    def status_dict(self, *, scope: str | None = None) -> dict[str, Any]:
        with self._lock:
            self._load_state_locked()
            sc = self._norm_scope(scope)
            active_cores = self._active_cores_locked(sc)
            primary = self._primary_core_locked(sc)
            sess = self._ensure_session_locked(primary)
            pad_st = sess.pad.status_summary()
            snaps = sess.list_snapshots()
            total_anchors = 0
            total_banks = 0
            mounted_details = []
            for c in active_cores:
                cs = self._ensure_session_locked(c["name"])
                cst = cs.pad.status_summary()
                cm = self._read_core_meta_locked(c["name"])
                total_anchors += int(cst["num_anchors"])
                total_banks += int(cst["num_banks"])
                mounted_details.append(
                    {
                        "name": c["name"],
                        "weight": c["weight"],
                        "primary": c["name"] == primary,
                        "persona": str(cm.get("persona") or ""),
                        "num_anchors": int(cst["num_anchors"]),
                        "num_banks": int(cst["num_banks"]),
                        "mean_heat": float(cst["mean_anchor_heat"]),
                    }
                )
            return {
                "enabled": self.is_enabled(sc),
                "scope": sc,
                "scopes": dict(self._state.get("scopes") or {}),
                "active_cores": mounted_details,
                "primary_core": primary,
                "available_cores": self._available_core_names_locked(),
                "recent_window_turns": self._effective_window_turns(),
                "trim_stride": self._effective_trim_stride(),
                "trim_graduated_messages": self._effective_trim_graduated(),
                "max_window_tokens": self._effective_max_window_tokens(sc),
                "min_keep_turns": self._effective_min_keep_turns(sc),
                "reranker": (self.reranker.name if self.reranker is not None and hasattr(self.reranker, "name") else ""),
                "pad_dir": str(self.pad_dir),
                "encoder": self.encoder.name if hasattr(self.encoder, "name") else type(self.encoder).__name__,
                "pad_dim": int(sess.pad.cfg.canonical_dim),
                "pad": pad_st,
                "total_mounted_anchors": total_anchors,
                "total_mounted_banks": total_banks,
                "snapshot_count": len(snaps),
                "latest_snapshot": (snaps[-1].snapshot_id if snaps else None),
                "disk_mb": round((sess.store.total_disk_bytes() if sess.store is not None else 0) / (1024 * 1024), 2),
            }

    def _split_target_core_prefix(self, arg: str, default_core: str) -> tuple[str, str]:
        """Allow optional ``@core_name <rest>`` prefix on remember/pin/supersede/save/rollback."""
        s = arg.strip()
        if s.startswith("@"):
            parts = s.split(None, 1)
            cname = _normalize_core_name(parts[0])
            rest = parts[1].strip() if len(parts) > 1 else ""
            if cname not in self._available_core_names_locked():
                raise ValueError(f"Unknown core `{cname}`. Create it first with `/continuous core new {cname}`.")
            return cname, rest
        return default_core, s

    def _handle_core_command_locked(self, arg: str, *, scope: str) -> dict[str, Any]:
        """Handle ``/continuous core <subcmd> ...`` (list, new, persona, use, load, unload, weight, primary, clone, mix, delete)."""
        parts = arg.strip().split(None, 1) if arg.strip() else ["list"]
        csub = parts[0].strip().lower()
        crest = parts[1].strip() if len(parts) > 1 else ""
        avail = set(self._available_core_names_locked())
        active = self._active_cores_locked(scope)
        primary = self._primary_core_locked(scope)

        if csub in ("list", "ls", ""):
            rows = self.list_cores(scope=scope)
            lines = [f"Persona Cores (scope `{scope}`, {len(rows)} total):"]
            for r in rows:
                marker = "*" if r["mounted"] else " "
                wtag = f" w={r['weight']:.2f}" if r["mounted"] else ""
                ptag = " [WRITE]" if r["primary"] else ""
                pdesc = f" — \"{r['persona']}\"" if r["persona"] else ""
                lines.append(
                    f"  {marker} `{r['name']}`{wtag}{ptag}: {r['pad']['num_anchors']} mems, "
                    f"{r['pad']['num_banks']} banks, heat={r['pad']['mean_anchor_heat']:.2f}{pdesc}"
                )
            return {"ok": True, "action": "core_list", "cores": rows, "message": "\n".join(lines)}

        if csub in ("new", "create"):
            if not crest:
                return {"ok": False, "action": "core_new", "message": "Usage: `/continuous core new <name> [persona directive]`"}
            np = crest.split(None, 1)
            cname = _normalize_core_name(np[0])
            persona = np[1].strip() if len(np) > 1 else ""
            if cname in avail:
                return {"ok": False, "action": "core_new", "message": f"Core `{cname}` already exists."}
            self._write_core_meta_locked(
                cname,
                {"name": cname, "persona": persona, "description": persona, "created_at": time.time(), "lineage": []},
            )
            self._ensure_session_locked(cname)
            self._save_pad_locked(tag="init", core_name=cname)
            ptxt = f" with persona: \"{persona}\"" if persona else ""
            return {
                "ok": True,
                "action": "core_new",
                "core": cname,
                "message": f"Created Persona Core `{cname}`{ptxt}. Mount it with `/continuous core load {cname}` or `/continuous core use {cname}`.",
            }

        if csub == "persona":
            if not crest:
                return {"ok": False, "action": "core_persona", "message": "Usage: `/continuous core persona <name> <directive | clear>`"}
            np = crest.split(None, 1)
            cname = _normalize_core_name(np[0])
            if cname not in avail:
                return {"ok": False, "action": "core_persona", "message": f"Core `{cname}` not found."}
            directive = np[1].strip() if len(np) > 1 else ""
            if directive.lower() == "clear":
                directive = ""
            meta = self._read_core_meta_locked(cname)
            meta["persona"] = directive
            if directive and not meta.get("description"):
                meta["description"] = directive
            self._write_core_meta_locked(cname, meta)
            return {
                "ok": True,
                "action": "core_persona",
                "core": cname,
                "persona": directive,
                "message": (f"Updated persona for `{cname}`: \"{directive}\"" if directive else f"Cleared persona directive for `{cname}`."),
            }

        if csub == "use":
            if not crest:
                return {"ok": False, "action": "core_use", "message": "Usage: `/continuous core use <core>[:w] [+ <core2>[:w2] ...]`"}
            tokens = [t.strip() for t in re.split(r"[+,]+", crest) if t.strip()]
            specs: list[dict[str, Any]] = []
            seen: set[str] = set()
            for tok in tokens:
                cn, cw = _parse_core_spec_token(tok)
                if cn not in avail:
                    return {"ok": False, "action": "core_use", "message": f"Core `{cn}` not found. Create it with `/continuous core new {cn}`."}
                if cn not in seen:
                    specs.append({"name": cn, "weight": cw})
                    seen.add(cn)
            self._set_active_cores_locked(scope, specs, primary=specs[0]["name"])
            desc = ", ".join(f"`{c['name']}` ({c['weight']:.2f})" for c in specs)
            return {
                "ok": True,
                "action": "core_use",
                "active_cores": specs,
                "primary_core": specs[0]["name"],
                "message": f"Mounted Persona Core(s): {desc} (primary write core: `{specs[0]['name']}`).",
            }

        if csub in ("load", "mount", "add"):
            if not crest:
                return {"ok": False, "action": "core_load", "message": "Usage: `/continuous core load <name>[:weight]`"}
            tokens = [t.strip() for t in re.split(r"[+,]+", crest) if t.strip()]
            cur = [dict(c) for c in active]
            cur_by_name = {c["name"]: c for c in cur}
            for tok in tokens:
                cn, cw = _parse_core_spec_token(tok)
                if cn not in avail:
                    return {"ok": False, "action": "core_load", "message": f"Core `{cn}` not found. Create it with `/continuous core new {cn}`."}
                if cn in cur_by_name:
                    cur_by_name[cn]["weight"] = cw
                else:
                    entry = {"name": cn, "weight": cw}
                    cur.append(entry)
                    cur_by_name[cn] = entry
            self._set_active_cores_locked(scope, cur, primary=primary)
            desc = ", ".join(f"`{c['name']}` ({c['weight']:.2f})" for c in cur)
            return {
                "ok": True,
                "action": "core_load",
                "active_cores": cur,
                "primary_core": self._primary_core_locked(scope),
                "message": f"Active Persona Core stack: {desc} (writing to `{self._primary_core_locked(scope)}`).",
            }

        if csub in ("unload", "unmount", "remove"):
            if not crest:
                return {"ok": False, "action": "core_unload", "message": "Usage: `/continuous core unload <name>`"}
            cn = _normalize_core_name(crest.split()[0])
            remaining = [dict(c) for c in active if c["name"] != cn]
            if len(remaining) == len(active):
                return {"ok": False, "action": "core_unload", "message": f"Core `{cn}` is not currently mounted."}
            if not remaining:
                remaining = [{"name": "default", "weight": 1.0}]
            new_prim = primary if any(c["name"] == primary for c in remaining) else remaining[0]["name"]
            self._set_active_cores_locked(scope, remaining, primary=new_prim)
            desc = ", ".join(f"`{c['name']}` ({c['weight']:.2f})" for c in remaining)
            return {
                "ok": True,
                "action": "core_unload",
                "active_cores": remaining,
                "primary_core": new_prim,
                "message": f"Unmounted `{cn}`. Active stack: {desc} (writing to `{new_prim}`).",
            }

        if csub == "weight":
            wp = crest.split()
            if len(wp) != 2:
                return {"ok": False, "action": "core_weight", "message": "Usage: `/continuous core weight <name> <0.05..2.0>`"}
            cn, cw = _parse_core_spec_token(f"{wp[0]}:{wp[1]}")
            updated = False
            cur = [dict(c) for c in active]
            for c in cur:
                if c["name"] == cn:
                    c["weight"] = cw
                    updated = True
            if not updated:
                if cn not in avail:
                    return {"ok": False, "action": "core_weight", "message": f"Core `{cn}` not found."}
                cur.append({"name": cn, "weight": cw})
            self._set_active_cores_locked(scope, cur, primary=primary)
            return {
                "ok": True,
                "action": "core_weight",
                "active_cores": cur,
                "message": f"Set weight of `{cn}` to **{cw:.2f}**.",
            }

        if csub == "primary":
            if not crest:
                return {"ok": False, "action": "core_primary", "message": "Usage: `/continuous core primary <name>`"}
            cn = _normalize_core_name(crest.split()[0])
            if cn not in avail:
                return {"ok": False, "action": "core_primary", "message": f"Core `{cn}` not found."}
            cur = [dict(c) for c in active]
            if not any(c["name"] == cn for c in cur):
                cur.append({"name": cn, "weight": 1.0})
            self._set_active_cores_locked(scope, cur, primary=cn)
            return {
                "ok": True,
                "action": "core_primary",
                "primary_core": cn,
                "active_cores": cur,
                "message": f"Primary write core set to `{cn}` (new memories & graduated turns will write here).",
            }

        if csub in ("clone", "fork"):
            cp = crest.split()
            if len(cp) != 2:
                return {"ok": False, "action": "core_clone", "message": "Usage: `/continuous core clone <source> <new_name>`"}
            src = _normalize_core_name(cp[0])
            dst = _normalize_core_name(cp[1])
            if src not in avail:
                return {"ok": False, "action": "core_clone", "message": f"Source core `{src}` not found."}
            if dst in avail:
                return {"ok": False, "action": "core_clone", "message": f"Target core `{dst}` already exists."}
            src_sess = self._ensure_session_locked(src)
            src_meta = self._read_core_meta_locked(src)
            dst_dir = self._core_dir(dst)
            dst_dir.mkdir(parents=True, exist_ok=True)
            dst_meta = dict(src_meta)
            dst_meta["name"] = dst
            dst_meta["created_at"] = time.time()
            dst_meta["lineage"] = [{"op": "clone", "source": src, "at": time.time()}]
            self._write_core_meta_locked(dst, dst_meta)
            # Reconstruct cleanly via SHA-256 checkpoint copy so weights + anchors + window are identical & isolated!
            dst_sess = self._migrate_pad_dimension_locked(src_sess, dst_dir)
            self._sessions[dst] = dst_sess
            manifest = dst_dir / "manifest.json"
            if manifest.exists():
                self._core_manifest_mtimes[dst] = manifest.stat().st_mtime
            return {
                "ok": True,
                "action": "core_clone",
                "core": dst,
                "anchors": len(dst_sess.pad.exact_anchors),
                "message": f"Cloned `{src}` -> `{dst}` ({len(dst_sess.pad.exact_anchors)} memories, full isolated SHA-256 checkpoint).",
            }

        if csub in ("mix", "merge", "combine"):
            if "->" not in crest:
                return {
                    "ok": False,
                    "action": "core_mix",
                    "message": "Usage: `/continuous core mix <coreA>[:wA] + <coreB>[:wB] -> <new_core>`",
                }
            lhs, rhs = crest.split("->", 1)
            dst = _normalize_core_name(rhs.strip().split()[0])
            if dst in avail:
                return {"ok": False, "action": "core_mix", "message": f"Target core `{dst}` already exists. Pick a fresh name."}
            src_tokens = [t.strip() for t in re.split(r"[+,]+", lhs) if t.strip()]
            if len(src_tokens) < 2:
                return {"ok": False, "action": "core_mix", "message": "Specify at least two source cores separated by `+`."}
            sources: list[tuple[str, float]] = []
            for tok in src_tokens:
                sn, sw = _parse_core_spec_token(tok)
                if sn not in avail:
                    return {"ok": False, "action": "core_mix", "message": f"Source core `{sn}` not found."}
                sources.append((sn, sw))

            max_w = max(w for _, w in sources)
            dst_dir = self._core_dir(dst)
            dst_dir.mkdir(parents=True, exist_ok=True)
            dst_sess = ContinuousSinterSession(
                encoder=self.encoder,
                pad_dir=dst_dir,
                pad_config=self._compact_pad_config(),
                session_config=ContinuousSessionConfig(
                    recent_window_turns=self._effective_window_turns(),
                    autosave_every_turns=self._autosave_every_turns,
                ),
                device="cpu",
            )

            persona_parts: list[str] = []
            merged_count = 0
            for sn, sw in sources:
                ss = self._ensure_session_locked(sn)
                sm = self._read_core_meta_locked(sn)
                sp = str(sm.get("persona") or "").strip()
                if sp:
                    persona_parts.append(f"[{sn} {sw:.2f}] {sp}")
                rel_scale = sw / max(max_w, 1e-6)
                for anc in ss.pad.exact_anchors:
                    ss.pad._normalize_anchor_fields(anc)
                    txt = str(anc.get("text") or "").strip()
                    if not txt:
                        continue
                    scaled_heat = 1.0 if anc.get("pinned") else min(1.0, max(0.05, float(anc.get("heat", 1.0)) * rel_scale))
                    m_copy = dict(anc.get("meta") or {})
                    m_copy["source_core"] = sn
                    m_copy["mix_weight"] = sw
                    dst_sess.remember(
                        txt,
                        pinned=bool(anc.get("pinned", False)),
                        initial_heat=scaled_heat,
                        meta=m_copy,
                        advance_turn=False,
                        consolidate_slow=bool(anc.get("core", False) or anc.get("pinned", False)),
                    )
                    merged_count += 1

            blended_persona = " | ".join(persona_parts)
            self._write_core_meta_locked(
                dst,
                {
                    "name": dst,
                    "persona": blended_persona,
                    "description": f"Mixed from {', '.join(f'{n}:{w:.2f}' for n, w in sources)}",
                    "created_at": time.time(),
                    "lineage": [{"op": "mix", "sources": [{"name": n, "weight": w} for n, w in sources], "at": time.time()}],
                },
            )
            rec = dst_sess.save_checkpoint(
                tag=f"mix_{dst}",
                metrics={"sources": [{"name": n, "weight": w} for n, w in sources], "merged_anchors": merged_count},
            )
            self._sessions[dst] = dst_sess
            manifest = dst_dir / "manifest.json"
            if manifest.exists():
                self._core_manifest_mtimes[dst] = manifest.stat().st_mtime
            src_desc = " + ".join(f"`{n}` ({w:.2f})" for n, w in sources)
            return {
                "ok": True,
                "action": "core_mix",
                "core": dst,
                "merged_anchors": len(dst_sess.pad.exact_anchors),
                "snapshot_id": rec.snapshot_id,
                "message": (
                    f"Mixed {src_desc} -> new Persona Core `{dst}` "
                    f"({len(dst_sess.pad.exact_anchors)} active memories, {dst_sess.pad.num_banks} MoE banks; sources untouched).\n"
                    f"Activate with `/continuous core use {dst}` or `/continuous core load {dst}`."
                ),
            }

        if csub in ("delete", "rm"):
            if not crest:
                return {"ok": False, "action": "core_delete", "message": "Usage: `/continuous core delete <name>`"}
            cn = _normalize_core_name(crest.split()[0])
            if cn == "default":
                return {"ok": False, "action": "core_delete", "message": "Cannot delete the `default` core."}
            if cn not in avail:
                return {"ok": False, "action": "core_delete", "message": f"Core `{cn}` not found."}
            # Unmount from every scope referencing it
            ac_map = dict(self._state.get("active_cores") or {})
            for sk, clist in list(ac_map.items()):
                rem = [c for c in clist if c.get("name") != cn]
                ac_map[sk] = rem or [{"name": "default", "weight": 1.0}]
            self._state["active_cores"] = ac_map
            pm = dict(self._state.get("primary_cores") or {})
            for sk, pnm in list(pm.items()):
                if pnm == cn:
                    pm[sk] = ac_map.get(sk, [{"name": "default"}])[0]["name"]
            self._state["primary_cores"] = pm
            self._save_state_locked()
            self._sessions.pop(cn, None)
            self._core_manifest_mtimes.pop(cn, None)
            shutil.rmtree(self._core_dir(cn), ignore_errors=True)
            return {"ok": True, "action": "core_delete", "core": cn, "message": f"Deleted Persona Core `{cn}`."}

        return {
            "ok": csub == "help",
            "action": "core_help",
            "message": (
                "Persona Core commands (`/continuous core ...` or `!continuous core ...`):\n"
                "- `core list` — list all cores, mount status, weights, and persona directives\n"
                "- `core new <name> [persona]` — create a new Persona Core\n"
                "- `core persona <name> <directive | clear>` — set/clear voice or role directive\n"
                "- `core use <a[:w]> [+ b[:w]]` — switch to one or more cores\n"
                "- `core load <name>[:w]` / `core unload <name>` — add/remove cores live\n"
                "- `core weight <name> <w>` / `core primary <name>` — tune blend weight & write target\n"
                "- `core clone <src> <dst>` — fork a core safely\n"
                "- `core mix <a[:w]> + <b[:w]> -> <dst>` — blend 2+ cores into a new hybrid core\n"
                "- `core delete <name>` — remove a non-default core"
            ),
        }

    def execute_command(self, raw_command: str, *, scope: str | None = None) -> dict[str, Any]:
        """Execute a ``/continuous`` / ``!continuous`` command (or subcommand string) and return structured + human reply."""
        sc = self._norm_scope(scope)
        parsed = parse_continuous_command(raw_command)
        if parsed is None:
            stripped = str(raw_command or "").strip()
            if not stripped:
                sub, arg = ("toggle", "")
            else:
                parts = stripped.split(None, 1)
                sub = parts[0].strip().lower()
                arg = parts[1].strip() if len(parts) > 1 else ""
        else:
            sub, arg = parsed

        with self._lock:
            self._load_state_locked()
            if sub in ("core", "cores", "persona"):
                if sub == "cores" and not arg:
                    arg = "list"
                elif sub == "persona":
                    arg = f"persona {arg}".strip()
                try:
                    return self._handle_core_command_locked(arg, scope=sc)
                except ValueError as exc:
                    return {"ok": False, "action": "core_error", "message": str(exc)}

            primary = self._primary_core_locked(sc)
            sess = self._ensure_session_locked(primary)

            if sub in ("toggle", ""):
                new_val = not self.is_enabled(sc)
                st = self.set_enabled(new_val, scope=sc)
                cores_s = ", ".join(f"`{c['name']}` ({c['weight']:.2f})" for c in st["active_cores"])
                msg = (
                    f"Continuous Sinter is now **{'ON' if new_val else 'OFF'}** (scope: `{sc}`).\n"
                    f"Mounted cores: {cores_s} [write: `{st['primary_core']}`] | "
                    f"Mounted memories: {st['total_mounted_anchors']} | "
                    f"Rolling window: {st['recent_window_turns']} (stride {st['trim_stride']})."
                )
                return {"ok": True, "action": "toggle", "enabled": new_val, "message": msg, "status": st}

            if sub in ("on", "enable", "true", "1"):
                st = self.set_enabled(True, scope=sc)
                cores_s = ", ".join(f"`{c['name']}` ({c['weight']:.2f})" for c in st["active_cores"])
                msg = (
                    f"Continuous Sinter is now **ON** (scope: `{sc}`).\n"
                    f"Mounted cores: {cores_s} [write: `{st['primary_core']}`] | "
                    f"Rolling window: {st['recent_window_turns']} (stride {st['trim_stride']}, "
                    f"active memories: {st['total_mounted_anchors']})."
                )
                return {"ok": True, "action": "on", "enabled": True, "message": msg, "status": st}

            if sub in ("off", "disable", "false", "0"):
                st = self.set_enabled(False, scope=sc)
                msg = (
                    f"Continuous Sinter is now **OFF** (scope: `{sc}`). "
                    f"Your persona cores remain safely saved on disk ({st['total_mounted_anchors']} mounted memories)."
                )
                return {"ok": True, "action": "off", "enabled": False, "message": msg, "status": st}

            if sub == "status":
                st = self.status_dict(scope=sc)
                pad = st["pad"]
                cores_s = ", ".join(
                    f"`{c['name']}`({c['weight']:.2f}{'*' if c['primary'] else ''}: {c['num_anchors']}m)"
                    for c in st["active_cores"]
                )
                msg = (
                    f"Continuous Sinter: **{'ON' if st['enabled'] else 'OFF'}** (scope: `{sc}`)\n"
                    f"- Mounted cores: {cores_s} (available: {', '.join(st['available_cores'])})\n"
                    f"- Turn clock (`{st['primary_core']}`): {pad['turn']} | Window: {st['recent_window_turns']} turns (stride {st['trim_stride']}, trim={'on' if st['trim_graduated_messages'] else 'off'})\n"
                    f"- MoE banks: {st['total_mounted_banks']} | Memories: {st['total_mounted_anchors']} "
                    f"(primary pinned={pad['pinned_anchors']}, core={pad['core_anchors']}, fading={pad['fading_anchors']}, mean heat={pad['mean_anchor_heat']:.2f})\n"
                    f"- Snapshots (`{st['primary_core']}`): {st['snapshot_count']} (latest: {st['latest_snapshot'] or 'none'})"
                )
                return {"ok": True, "action": "status", "enabled": st["enabled"], "message": msg, "status": st}

            if sub in ("memories", "list"):
                target_core = None
                if arg.strip():
                    target_core = _normalize_core_name(arg.strip().split()[0])
                    if target_core not in self._available_core_names_locked():
                        return {"ok": False, "action": "memories", "message": f"Core `{target_core}` not found."}
                query_cores = [target_core] if target_core else [c["name"] for c in self._active_cores_locked(sc)]
                mems: list[dict[str, Any]] = []
                for cn in query_cores:
                    cs = self._ensure_session_locked(cn)
                    for m in cs.list_memories():
                        mc = dict(m)
                        mc["core_name"] = cn
                        mems.append(mc)
                mems.sort(key=lambda r: (1 if r["pinned"] else 0, r["heat"], r["turn"]), reverse=True)
                if not mems:
                    msg = "No continuous memories stored yet. Use `/continuous remember <fact>` or chat with Continuous Mode ON."
                else:
                    lines = [f"Continuous Memories ({len(mems)} across {', '.join(query_cores)}):"]
                    for m in mems[:25]:
                        flags = [m["core_name"]]
                        if m["pinned"]:
                            flags.append("PIN")
                        if m["core"]:
                            flags.append("CORE")
                        if m["superseded_history"]:
                            flags.append(f"rev+{len(m['superseded_history'])}")
                        lines.append(
                            f"- `{m['anchor_id']}` {_heat_bar_text(m['heat'])} [{' '.join(flags)}] (recalls={m['recall_count']}): {m['text']}"
                        )
                    msg = "\n".join(lines)
                return {"ok": True, "action": "memories", "memories": mems, "message": msg}

            if sub in ("remember", "pin"):
                try:
                    tcore, text_body = self._split_target_core_prefix(arg, primary)
                except ValueError as exc:
                    return {"ok": False, "action": sub, "message": str(exc)}
                if not text_body:
                    return {"ok": False, "action": sub, "message": f"Usage: `/continuous {sub} [@core] <fact>`"}
                tsess = self._ensure_session_locked(tcore)
                pinned = sub == "pin"
                info = tsess.remember(text_body, pinned=pinned, consolidate_slow=pinned, advance_turn=False)
                self._save_pad_locked(tag=sub, core_name=tcore)
                verb = "Pinned core memory" if pinned else ("Superseded memory" if info.get("superseded_anchor_id") else "Stored memory")
                msg = f"{verb} in `{tcore}` -> `{info['anchor_id']}` (bank #{info['bank_id']}, banks={info['num_banks']}): {text_body}"
                return {"ok": True, "action": sub, "core": tcore, "result": info, "message": msg}

            if sub == "supersede":
                try:
                    tcore, body = self._split_target_core_prefix(arg, primary)
                except ValueError as exc:
                    return {"ok": False, "action": "supersede", "message": str(exc)}
                if "||" not in body:
                    return {"ok": False, "action": "supersede", "message": "Usage: `/continuous supersede [@core] <old fact> || <new fact>`"}
                old_p, new_p = [s.strip() for s in body.split("||", 1)]
                if not old_p or not new_p:
                    return {"ok": False, "action": "supersede", "message": "Both old and new facts are required around `||`."}
                tsess = self._ensure_session_locked(tcore)
                info = tsess.supersede(old_p, new_p)
                self._save_pad_locked(tag="supersede", core_name=tcore)
                msg = f"Superseded in `{tcore}` -> `{info['anchor_id']}` (prior match cos={info['matched_prior_cos']:.3f}) -> {new_p}"
                return {"ok": True, "action": "supersede", "core": tcore, "result": info, "message": msg}

            if sub == "fade":
                try:
                    tcore, body = self._split_target_core_prefix(arg, primary)
                    n_turns = int(body or "10")
                except ValueError:
                    return {"ok": False, "action": "fade", "message": "Usage: `/continuous fade [@core] <integer_turns>`"}
                tsess = self._ensure_session_locked(tcore)
                pad_st = tsess.simulate_turns_passing(n_turns)
                self._save_pad_locked(tag=f"fade_{n_turns}", core_name=tcore)
                msg = (
                    f"Simulated +{n_turns} turns on `{tcore}` (clock t={pad_st['turn']}). "
                    f"Mean anchor heat={pad_st['mean_anchor_heat']:.3f}, fading={pad_st['fading_anchors']}/{pad_st['num_anchors']}."
                )
                return {"ok": True, "action": "fade", "core": tcore, "pad": pad_st, "message": msg}

            if sub == "save":
                try:
                    tcore, tag_body = self._split_target_core_prefix(arg, primary)
                except ValueError as exc:
                    return {"ok": False, "action": "save", "message": str(exc)}
                tag = tag_body or "manual"
                rec = self._save_pad_locked(tag=tag, core_name=tcore)
                msg = f"Saved SHA-256 snapshot on `{tcore}`: `v{rec.version}` (`{rec.snapshot_id}`, sha256=`{rec.sha256[:12]}...`)."
                return {"ok": True, "action": "save", "core": tcore, "snapshot": rec.to_dict(), "message": msg}

            if sub == "snapshots":
                try:
                    tcore, _ = self._split_target_core_prefix(arg, primary)
                except ValueError as exc:
                    return {"ok": False, "action": "snapshots", "message": str(exc)}
                tsess = self._ensure_session_locked(tcore)
                snaps = tsess.list_snapshots()
                if not snaps:
                    msg = f"No SHA-256 snapshots saved yet on `{tcore}`. Run `/continuous save`."
                else:
                    lines = [f"Saved SHA-256 Snapshots (`{tcore}`):"]
                    for s in snaps[-15:]:
                        lines.append(f"- `v{s.version}` (`{s.snapshot_id}`) sha256=`{s.sha256[:12]}...` @ {s.created_at}")
                    msg = "\n".join(lines)
                return {"ok": True, "action": "snapshots", "core": tcore, "snapshots": [s.to_dict() for s in snaps], "message": msg}

            if sub == "rollback":
                try:
                    tcore, vbody = self._split_target_core_prefix(arg, primary)
                except ValueError as exc:
                    return {"ok": False, "action": "rollback", "message": str(exc)}
                ver = None
                if vbody:
                    try:
                        ver = int(vbody.lstrip("vV"))
                    except ValueError:
                        return {"ok": False, "action": "rollback", "message": "Usage: `/continuous rollback [@core] [version]`"}
                tsess = self._ensure_session_locked(tcore)
                rec = tsess.rollback(version=ver, warmup_host=False)
                manifest = self._core_dir(tcore) / "manifest.json"
                if manifest.exists():
                    self._core_manifest_mtimes[tcore] = manifest.stat().st_mtime
                msg = (
                    f"Rolled back `{tcore}` to `v{rec.version}` (`{rec.snapshot_id}`, "
                    f"active memories={len(tsess.pad.exact_anchors)})."
                )
                return {"ok": True, "action": "rollback", "core": tcore, "snapshot": rec.to_dict(), "message": msg}

            if sub in ("prune", "compact"):
                try:
                    tcore, _ = self._split_target_core_prefix(arg, primary)
                except ValueError as exc:
                    return {"ok": False, "action": "prune", "message": str(exc)}
                tsess = self._ensure_session_locked(tcore)
                pr = (
                    tsess.store.prune_snapshots(
                        keep_auto=self._max_auto_snapshots,
                        keep_total=self._max_total_snapshots,
                    )
                    if tsess.store is not None
                    else {"removed": 0, "freed_bytes": 0, "remaining": 0}
                )
                disk_mb = round((tsess.store.total_disk_bytes() if tsess.store is not None else 0) / (1024 * 1024), 2)
                freed_mb = round(pr["freed_bytes"] / (1024 * 1024), 2)
                msg = (
                    f"Pruned `{tcore}`: removed {pr['removed']} old snapshot(s), freed {freed_mb:.2f} MB "
                    f"({pr['remaining']} kept, total on disk: {disk_mb:.2f} MB)."
                )
                return {"ok": True, "action": "prune", "core": tcore, "pruned": pr, "disk_mb": disk_mb, "message": msg}

            if sub == "window":
                try:
                    w = int(arg)
                    if w < 1:
                        raise ValueError()
                except ValueError:
                    return {"ok": False, "action": "window", "message": "Usage: `/continuous window <turns>=1`"}
                st = self.set_enabled(self.is_enabled(sc), scope=sc, recent_window_turns=w)
                return {"ok": True, "action": "window", "message": f"Rolling verbatim window set to **{w} turns**.", "status": st}

            if sub == "stride":
                try:
                    s = int(arg)
                    if s < 1:
                        raise ValueError()
                except ValueError:
                    return {"ok": False, "action": "stride", "message": "Usage: `/continuous stride <turns>=1`"}
                st = self.set_enabled(self.is_enabled(sc), scope=sc, trim_stride=s)
                return {
                    "ok": True,
                    "action": "stride",
                    "message": f"Cache-friendly trim stride set to **{s} turns** (trims in batches of {s} to preserve KV prefix cache).",
                    "status": st,
                }

            if sub == "trim":
                val_s = arg.strip().lower()
                if val_s not in ("on", "off", "true", "false"):
                    return {"ok": False, "action": "trim", "message": "Usage: `/continuous trim on | off`"}
                trim_v = val_s in ("on", "true")
                st = self.set_enabled(self.is_enabled(sc), scope=sc, trim_graduated_messages=trim_v)
                mode_desc = (
                    f"stride-batched trimming ON (stride={st['trim_stride']})"
                    if trim_v
                    else "shadow-graduated mode (0 prefix-cache disruption)"
                )
                return {"ok": True, "action": "trim", "message": f"Graduated message trimming: **{mode_desc}**.", "status": st}

            if sub == "budget":
                bparts = arg.strip().split()
                if not bparts:
                    cur_b = self._effective_max_window_tokens(sc)
                    cur_k = self._effective_min_keep_turns(sc)
                    desc = f"**{cur_b} tokens** (epoch reset keeping {cur_k} turns)" if cur_b > 0 else "**OFF** (fixed turn window)"
                    return {"ok": True, "action": "budget", "message": f"Token-budget Epoch Reset (`{sc}`): {desc}. Usage: `/continuous budget <tokens|off> [min_keep_turns]`"}
                if bparts[0].lower() in ("off", "0", "none"):
                    st = self.set_enabled(self.is_enabled(sc), scope=sc, max_window_tokens=0)
                    return {"ok": True, "action": "budget", "message": f"Token-budget Epoch Reset turned **OFF** for `{sc}` (using fixed {st['recent_window_turns']}-turn window).", "status": st}
                try:
                    tok_cap = int(bparts[0])
                    min_k = int(bparts[1]) if len(bparts) > 1 else None
                    if tok_cap < 256 or (min_k is not None and min_k < 1):
                        raise ValueError()
                except ValueError:
                    return {"ok": False, "action": "budget", "message": "Usage: `/continuous budget <tokens>=256 | off> [min_keep_turns>=1]`"}
                st = self.set_enabled(self.is_enabled(sc), scope=sc, max_window_tokens=tok_cap, min_keep_turns=min_k)
                return {
                    "ok": True,
                    "action": "budget",
                    "message": (
                        f"Token-budget Epoch Reset set for `{sc}`: grow cleanly up to **{st['max_window_tokens']} tokens**, "
                        f"then graduate epoch & keep **{st['min_keep_turns']} recent turns**."
                    ),
                    "status": st,
                }

            help_msg = (
                "Continuous Sinter commands (`/continuous` or `!continuous`):\n"
                "- `/continuous` — toggle ON/OFF for this scope\n"
                "- `/continuous on | off | status` — control & inspect live fade/heat & mounted cores\n"
                "- `/continuous core list | new | persona | use | load | unload | weight | primary | clone | mix | delete`\n"
                "- `/continuous memories [core]` — list active memories with heat bars\n"
                "- `/continuous remember [@core] <fact>` | `pin [@core] <fact>` — store or pin a lived memory\n"
                "- `/continuous supersede [@core] <old> || <new>` — cleanly overwrite an outdated fact\n"
                "- `/continuous save [@core] [tag]` | `snapshots [@core]` | `rollback [@core] [v]` — SHA-256 checkpoints\n"
                "- `/continuous window <N>` | `stride <N>` | `trim on|off` — cache-friendly rolling fade controls"
            )
            return {"ok": sub == "help", "action": "help", "message": help_msg}

    def augment_proxy_turn(
        self,
        payload: dict[str, Any],
        user_text: str,
        *,
        scope: str | None = None,
        api_format: str = "openai",
        is_tool_continuation: bool = False,
    ) -> dict[str, Any]:
        """Run one continuous proxy turn across all mounted Persona Cores (weighted mix + Adaptive Margin recall).

        When ``is_tool_continuation=True`` (a request ending in OpenAI ``tool`` or
        Anthropic ``tool_result`` messages mid-turn), runs the exact same deterministic
        stride trim on ``payload["messages"]`` WITHOUT advancing decay, graduating,
        recalling, or injecting — keeping the upstream prefix byte-identical across
        every tool-call round of the same turn so KV prefix caching stays hot!
        """
        with self._lock:
            self._load_state_locked()
            sc = self._norm_scope(scope)
            if not self.is_enabled(sc):
                return {
                    "active": False,
                    "block": "",
                    "recalled_ids": [],
                    "active_cores": [],
                    "graduated": 0,
                    "trimmed": 0,
                    "turn": 0,
                }

            mounted = self._active_cores_locked(sc)
            primary = self._primary_core_locked(sc)
            recent_k = self._effective_window_turns()
            stride = self._effective_trim_stride()
            trim_old = self._effective_trim_graduated()
            max_win_toks = self._effective_max_window_tokens(sc)
            min_keep = self._effective_min_keep_turns(sc)

            def _plan_window_trim(messages_list: list[Any]) -> tuple[list[list[int]], int, int]:
                """Return ``(completed_units, grad_units_n, trim_units_n)`` deterministically."""
                turn_units = _group_completed_turn_units(messages_list)
                if not turn_units:
                    return [], 0, 0
                if max_win_toks > 0:
                    # Token-budget Epoch Reset mode: zero trims until budget crossed, then reset to min_keep!
                    unit_toks = [_estimate_span_tokens(messages_list, sp) for sp in turn_units]
                    epoch_trim_n = _compute_epoch_trim_count(unit_toks, max_win_toks, min_keep)
                    return turn_units, epoch_trim_n, (epoch_trim_n if trim_old else 0)
                overflow = len(turn_units) - recent_k
                if overflow <= 0:
                    return turn_units, 0, 0
                trim_n = ((overflow // stride) * stride) if (trim_old and overflow >= stride) else 0
                return turn_units, overflow, trim_n

            if is_tool_continuation:
                trimmed_count = 0
                msgs = payload.get("messages")
                if trim_old and isinstance(msgs, list) and len(msgs) >= 3:
                    turn_units, _, trim_units_n = _plan_window_trim(msgs)
                    if trim_units_n > 0:
                        drop_indices: set[int] = set()
                        for span in turn_units[:trim_units_n]:
                            drop_indices.update(span)
                        if drop_indices:
                            payload["messages"] = [m for j, m in enumerate(msgs) if j not in drop_indices]
                            trimmed_count = len(drop_indices)
                return {
                    "active": True,
                    "block": "",
                    "recalled_ids": [],
                    "active_cores": [f"{c['name']}:{c['weight']:.2f}" for c in mounted],
                    "graduated": 0,
                    "trimmed": trimmed_count,
                    "turn": int(self._ensure_session_locked(primary).pad.turn_counter.item()),
                    "availability": 0.0,
                    "trim_only": True,
                }

            prim_sess = self._ensure_session_locked(primary)

            # Advance smooth decay clock gently on every mounted core
            for c in mounted:
                cs = self._ensure_session_locked(c["name"])
                cs.pad.step_time_decay()
            turn = int(prim_sess.pad.turn_counter.item())

            # 1. Smoothly graduate older COMPLETED TURN UNITS into the PRIMARY write core.
            #    Each unit is atomic: [human user msg, tool calls/results..., final assistant reply],
            #    so tool-heavy agentic turns graduate & trim cleanly with ZERO orphaned tool messages,
            #    in stride batches or token-budget Epoch Resets to preserve upstream KV prefix caching!
            gh_by_scope: dict[str, list[str]] = dict(self._state.get("graduated_hashes_by_scope") or {})
            graduated_hashes: list[str] = list(gh_by_scope.get(sc) or [])
            grad_set = set(graduated_hashes)
            graduated_count = 0
            trimmed_count = 0

            msgs = payload.get("messages")
            if isinstance(msgs, list) and len(msgs) >= 3:
                turn_units, grad_units_n, trim_units_n = _plan_window_trim(msgs)
                if grad_units_n > 0:
                    drop_indices = set()
                    for u_idx, span in enumerate(turn_units[:grad_units_n]):
                        ex_text = _format_graduated_turn_unit(
                            msgs,
                            span,
                            max_chars=prim_sess.cfg.max_graduated_chars,
                        )
                        if not ex_text:
                            continue
                        h = hashlib.sha256(f"{sc}:{primary}:{ex_text}".encode("utf-8")).hexdigest()[:16]
                        if h not in grad_set:
                            prim_sess.remember(
                                ex_text,
                                initial_heat=prim_sess.cfg.graduated_turn_heat,
                                meta={"kind": "graduated_turn", "scope": sc, "core": primary, "turn": turn},
                                advance_turn=False,
                            )
                            grad_set.add(h)
                            graduated_hashes.append(h)
                            graduated_count += 1
                        if u_idx < trim_units_n:
                            drop_indices.update(span)

                    if drop_indices:
                        payload["messages"] = [m for j, m in enumerate(msgs) if j not in drop_indices]
                        trimmed_count = len(drop_indices)
                    if graduated_count > 0:
                        gh_by_scope[sc] = graduated_hashes[-512:]
                        self._state["graduated_hashes_by_scope"] = gh_by_scope
                        self._save_state_locked()

            # 2. Multi-Core Weighted Recall + Zero-LLM 2-Hop Bridge + Chronological Neighbor Stitch + Stage-2 Reranking!
            enc_q = getattr(prim_sess.encoder, "encode_query_slots", None)
            q_key = (enc_q([user_text])[0][0] if callable(enc_q) else prim_sess.encoder.encode_slots([user_text])[0][0])
            candidates: list[tuple[float, float, str, float, dict[str, Any]]] = []
            max_avail = 0.0
            persona_lines: list[str] = []
            use_reranker = self.reranker is not None
            core_rr_caches: dict[str, dict[str, float]] = {}

            for c in mounted:
                cname = c["name"]
                cweight = float(c["weight"])
                cs = self._ensure_session_locked(cname)
                cmeta = self._read_core_meta_locked(cname)
                pdir = str(cmeta.get("persona") or "").strip()
                if pdir:
                    if len(mounted) > 1:
                        persona_lines.append(f"- [{cname} (weight {cweight:.2f})]: {pdir}")
                    else:
                        persona_lines.append(f"- [{cname}]: {pdir}")

                stage1_k = max(15, cs.cfg.recall_top_k * 5) if use_reranker else max(cs.cfg.recall_top_k, 8)
                stage1_min = max(0.0, cs.cfg.recall_min_cos - 0.15) if use_reranker else cs.cfg.recall_min_cos
                rr = cs.pad.read(
                    q_key,
                    query_text=user_text,
                    reheat=False,  # Reheat only the winning cross-core memories below!
                    exact_top_k=stage1_k,
                    exact_min_cos=stage1_min,
                    exact_margin=None,
                    exact_min_secondary_cos=(0.0 if use_reranker else cs.cfg.recall_min_secondary_cos),
                    exact_use_heat_weighting=cs.cfg.use_heat_weighting,
                )
                max_avail = max(max_avail, float(rr.availability) * min(1.0, cweight))
                core_hits = rr.exact_anchors
                if core_hits and (cs.cfg.enable_engram_recall or cs.cfg.enable_two_hop_recall or (use_reranker and cs.cfg.enable_neighbor_expansion)):
                    c_cache: dict[str, float] = {}
                    core_hits = _expand_two_hop_and_neighbors(
                        cs.pad,
                        cs.encoder,
                        q_key,
                        user_text,
                        core_hits,
                        reranker=(self.reranker if use_reranker else None),
                        enable_engram=cs.cfg.enable_engram_recall,
                        enable_two_hop=cs.cfg.enable_two_hop_recall,
                        bridge_terms_k=cs.cfg.two_hop_bridge_terms,
                        hop2_top_k=cs.cfg.two_hop_candidate_k,
                        hop2_min_cos=stage1_min,
                        query_blend=cs.cfg.two_hop_query_blend,
                        use_heat_weighting=cs.cfg.use_heat_weighting,
                        enable_neighbor_expansion=(use_reranker and cs.cfg.enable_neighbor_expansion),
                        rerank_score_cache=(c_cache if use_reranker else None),
                    )
                    if c_cache:
                        core_rr_caches[cname] = c_cache
                for hit in core_hits:
                    weighted_eff = float(hit["eff_score"]) * cweight
                    candidates.append((weighted_eff, float(hit["score"]), cname, cweight, hit))

            # Optional Stage-2 Cross-Encoder reranking across the deduplicated multi-core candidate pool
            max_k = max(int(prim_sess.cfg.recall_top_k), len(mounted))
            winners: list[tuple[float, float, str, float, dict[str, Any]]] = []
            seen_texts: set[str] = set()

            if use_reranker and candidates:
                candidates.sort(key=lambda x: x[0], reverse=True)
                dedup_cands: list[tuple[float, float, str, float, dict[str, Any]]] = []
                for tup in candidates:
                    tk = str(tup[4]["text"]).strip().lower()
                    if tk not in seen_texts:
                        seen_texts.add(tk)
                        dedup_cands.append(tup)
                    if len(dedup_cands) >= 28:
                        break
                rr_logits: list[float] = [0.0] * len(dedup_cands)
                uncached_pos: list[int] = []
                uncached_docs: list[str] = []
                for idx_c, (_, _, cname, _, hit) in enumerate(dedup_cands):
                    aid = str(hit.get("anchor_id") or "")
                    cached_lg = core_rr_caches.get(cname, {}).get(aid)
                    if cached_lg is not None:
                        rr_logits[idx_c] = float(cached_lg)
                    else:
                        uncached_pos.append(idx_c)
                        uncached_docs.append(str(hit["text"]))
                if uncached_docs:
                    new_lgs = self.reranker.score(user_text, uncached_docs)
                    for pos, lg in zip(uncached_pos, new_lgs):
                        lg_f = float(lg)
                        rr_logits[pos] = lg_f
                        cname_p = dedup_cands[pos][2]
                        aid_p = str(dedup_cands[pos][4].get("anchor_id") or "")
                        if aid_p:
                            core_rr_caches.setdefault(cname_p, {})[aid_p] = lg_f
                rescored: list[tuple[float, float, str, float, dict[str, Any]]] = []
                for (weff, rcos, cname, cweight, hit), lg_f in zip(dedup_cands, rr_logits):
                    if lg_f < -0.5:
                        continue
                    prob = 1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, lg_f))))
                    fused = (0.75 * prob + 0.25 * min(1.0, weff)) * min(1.5, cweight)
                    hc = dict(hit)
                    hc["rerank_logit"] = round(lg_f, 4)
                    hc["eff_score"] = round(fused, 4)
                    rescored.append((fused, rcos, cname, cweight, hc))
                rescored.sort(key=lambda x: x[0], reverse=True)
                winners = rescored[:max_k]
            else:
                # Deduplicate identical text across cores & apply cross-core Adaptive Margin Gating
                candidates.sort(key=lambda x: x[0], reverse=True)
                margin = float(prim_sess.cfg.recall_margin)
                min_sec = float(prim_sess.cfg.recall_min_secondary_cos)
                top_weighted = candidates[0][0] if candidates else 0.0

                for weff, rcos, cname, cweight, hit in candidates:
                    txt_key = str(hit["text"]).strip().lower()
                    if txt_key in seen_texts:
                        continue
                    if winners:
                        # Allow up to 1 strong hit from each mounted core if reasonably close, else apply tight margin
                        same_core_count = sum(1 for w in winners if w[2] == cname)
                        eff_margin = margin if same_core_count > 0 else max(margin, 0.14)
                        if weff < top_weighted - eff_margin or rcos < min_sec:
                            continue
                    winners.append((weff, rcos, cname, cweight, hit))
                    seen_texts.add(txt_key)
                    if len(winners) >= max_k:
                        break

            # Post-selection Chronological Neighbor Stitching on top surviving hits (same thread/session only!)
            stitch_limit = max(0, int(prim_sess.cfg.stitch_top_neighbors))
            if winners and stitch_limit > 0:
                winner_by_core: dict[str, list[int]] = {}
                for wi, (_, _, cname, _, _) in enumerate(winners):
                    winner_by_core.setdefault(cname, []).append(wi)
                stitched_by_core: dict[str, set[str]] = {}
                stitched_count = 0
                for wi in range(len(winners)):
                    if stitched_count >= stitch_limit:
                        break
                    weff, rcos, cname, cweight, hit = winners[wi]
                    cs = self._ensure_session_locked(cname)
                    same_core_hits = [winners[j][4] for j in winner_by_core.get(cname, [])]
                    pos_in_core = winner_by_core[cname].index(wi)
                    ordered = [hit] + [h for idx_h, h in enumerate(same_core_hits) if idx_h != pos_in_core]
                    stitched = _stitch_chronological_neighbors(
                        cs.pad,
                        q_key,
                        user_text,
                        ordered,
                        reranker=(self.reranker if use_reranker else None),
                        max_stitch_parents=1,
                        rerank_score_cache=core_rr_caches.get(cname),
                        exclude_anchor_ids=stitched_by_core.get(cname),
                    )
                    if stitched and stitched[0].get("stitched_neighbor"):
                        stitched_by_core.setdefault(cname, set()).add(
                            str(stitched[0]["stitched_neighbor"]["anchor_id"])
                        )
                        winners[wi] = (weff, rcos, cname, cweight, stitched[0])
                        stitched_count += 1

            # Reheat winning memories in their own home cores!
            recalled_ids: list[str] = []
            reheated_cores: set[str] = set()
            mem_lines: list[str] = []
            rendered_texts: set[str] = set()
            for _, _, cname, _, hit in winners:
                cs = self._ensure_session_locked(cname)
                aid = str(hit["anchor_id"])
                updated_h = cs.pad.reheat_anchors([aid])
                if aid in updated_h:
                    hit["heat"] = updated_h[aid]
                    reheated_cores.add(cname)
                recalled_ids.append(f"{cname}:{aid}" if len(mounted) > 1 else aid)
                htag = "pinned" if hit.get("pinned") else f"heat={hit['heat']:.2f}"
                ctag = f"{cname}, {htag}" if (len(mounted) > 1 or cname != "default") else htag
                rendered_texts.add(str(hit["text"]).strip().lower())
                mem_lines.append(f"- ({ctag}) {hit['text']}")
                nb = hit.get("stitched_neighbor")
                if isinstance(nb, dict) and nb.get("text"):
                    nb_key = str(nb["text"]).strip().lower()
                    if nb_key not in rendered_texts:
                        rendered_texts.add(nb_key)
                        rel = "next turn" if int(nb.get("offset", 1)) > 0 else "prev turn"
                        mem_lines.append(f"  ↳ ({rel}) {nb['text']}")

            block_parts: list[str] = []
            if persona_lines:
                block_parts.append("[Active Persona Cores]\n" + "\n".join(persona_lines))
            if mem_lines:
                block_parts.append("[Continuous Lived Memory]\n" + "\n".join(mem_lines))
            block = "\n\n".join(block_parts)

            # 3. Periodic atomic SHA-256 autosave on primary (ring-buffered to max_auto_snapshots!)
            if graduated_count > 0 or (self._autosave_every_turns > 0 and turn % self._autosave_every_turns == 0):
                self._save_pad_locked(tag=f"auto_t{turn}", core_name=primary)
                for rcn in reheated_cores:
                    if rcn != primary:
                        self._save_pad_locked(tag=f"reheat_t{turn}", core_name=rcn)

            return {
                "active": True,
                "block": block,
                "recalled_ids": recalled_ids,
                "active_cores": [f"{c['name']}:{c['weight']:.2f}" for c in mounted],
                "graduated": graduated_count,
                "trimmed": trimmed_count,
                "turn": turn,
                "availability": round(max_avail, 4),
            }
