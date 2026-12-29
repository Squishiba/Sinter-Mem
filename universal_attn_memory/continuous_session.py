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
from pathlib import Path
import re
import threading
import time
from typing import Any, Callable, Sequence

import torch
from torch.nn import functional as F

from .canonical_bridge import CanonicalSpec, VersionedPadCheckpointStore
from .moe_weight_pad import PadConfig, PadReadResult, PersistentMoEWeightPad
from .sinter_codec import EmbedderPadAdapter
from .state_snapshot import (
    SystemDelimiters,
    UnifiedStateSnapshot,
    UnifiedStateSnapshotEngine,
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
    recall_margin: float = 0.06
    recall_min_secondary_cos: float = 0.55
    use_heat_weighting: bool = True
    # Generation defaults for local HF PyTorch hosts
    max_new_tokens: int = 128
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
        self._model = None
        self._tokenizer = None
        self._host_delims = None
        self._custom_generate_fn = generate_fn
        self._host_name = host_name
        self._host_fingerprint = f"callable:{host_name}"

    def detach_host(self) -> None:
        """Detach active model while keeping the portable lived weight-pad intact."""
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
        slots = self.encoder.encode_slots([clean])[0]  # [S, d_z]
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

        info = self.pad.write(
            key,
            z_new,
            exact_fact_text=new_text.strip(),
            exact_fact_meta=meta,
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
    ) -> PadReadResult:
        """Query ``M_theta`` with adaptive margin gating and optional reconsolidation."""
        q_key = self.encoder.encode_slots([query])[0][0]
        return self.pad.read(
            q_key,
            reheat=reheat,
            exact_top_k=self.cfg.recall_top_k if top_k is None else int(top_k),
            exact_min_cos=self.cfg.recall_min_cos if min_cos is None else float(min_cos),
            exact_margin=self.cfg.recall_margin if margin is None else margin,
            exact_min_secondary_cos=self.cfg.recall_min_secondary_cos,
            exact_use_heat_weighting=self.cfg.use_heat_weighting,
        )

    def _graduate_oldest_turn_if_needed(self) -> dict[str, Any] | None:
        """Gradually migrate oldest rolling-window turn into ``M_theta`` (zero compaction cliffs)."""
        if not self.cfg.graduate_old_turns:
            if len(self.recent_turns) > self.cfg.recent_window_turns:
                self.recent_turns = self.recent_turns[-self.cfg.recent_window_turns :]
            return None
        if len(self.recent_turns) <= self.cfg.recent_window_turns:
            return None
        oldest = self.recent_turns.pop(0)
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
            for hit in rr.exact_anchors:
                anc = anc_by_id.get(hit["anchor_id"])
                if anc is not None:
                    snap, _ = self._ensure_anchor_snapshot(anc)
                    if snap is not None:
                        active_snaps.append(snap)
            snaps_stacked = len(active_snaps)
            reply = self._generate_local_hf(
                active_snaps,
                history_msgs,
                max_new_tokens=self.cfg.max_new_tokens if max_new_tokens is None else int(max_new_tokens),
            )
        else:
            assert self._custom_generate_fn is not None
            recalled_texts = [h["text"] for h in rr.exact_anchors]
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


def _is_plain_text_msg(msg: dict[str, Any]) -> bool:
    """True when a chat message is a plain user/assistant turn (not a tool call/result)."""
    role = str(msg.get("role") or "")
    if role not in ("user", "assistant"):
        return False
    if msg.get("tool_calls") or msg.get("function_call") or msg.get("tool_call_id"):
        return False
    content = msg.get("content")
    if isinstance(content, list):
        for blk in content:
            if isinstance(blk, dict) and blk.get("type") in ("tool_use", "tool_result"):
                return False
    return True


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
        autosave_every_turns: int = 5,
    ) -> None:
        self.pad_dir = Path(pad_dir)
        self.pad_dir.mkdir(parents=True, exist_ok=True)
        self.state_path = self.pad_dir / "continuous_state.json"
        self.encoder = encoder
        self._default_enabled = bool(default_enabled)
        self._recent_window_turns = max(1, int(recent_window_turns))
        self._trim_stride = max(1, int(trim_stride))
        self._trim_graduated_messages = bool(trim_graduated_messages)
        self._autosave_every_turns = max(0, int(autosave_every_turns))

        self._lock = threading.RLock()
        self._state_mtime: float = -1.0
        self._pad_manifest_mtime: float = -1.0
        self._state: dict[str, Any] = {
            "default_enabled": self._default_enabled,
            "scopes": {},
            "recent_window_turns": None,
            "trim_stride": None,
            "trim_graduated_messages": None,
            "graduated_hashes": [],
        }
        self._session: ContinuousSinterSession | None = None
        self._load_state_locked(force=True)

    @classmethod
    def default_pad_dir_for_db(cls, db_path: str | Path) -> Path:
        p = Path(str(db_path or "sinter.db"))
        parent = p.parent if str(p.parent) not in ("", ".") else Path.cwd()
        return parent / f"{p.stem}_continuous_pad"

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
                rwt = raw.get("recent_window_turns")
                self._state["recent_window_turns"] = (max(1, int(rwt)) if rwt is not None else None)
                tst = raw.get("trim_stride")
                self._state["trim_stride"] = (max(1, int(tst)) if tst is not None else None)
                tgm = raw.get("trim_graduated_messages")
                self._state["trim_graduated_messages"] = (bool(tgm) if tgm is not None else None)
                self._state["graduated_hashes"] = list(raw.get("graduated_hashes") or [])[-512:]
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

    def _migrate_pad_dimension_locked(self, old_sess: ContinuousSinterSession) -> ContinuousSinterSession:
        """Losslessly re-index active anchors into a fresh pad when embedder dimension changes."""
        old_dim = int(old_sess.pad.cfg.canonical_dim)
        old_turn = int(old_sess.pad.turn_counter.item())
        old_anchors = [old_sess.pad._normalize_anchor_fields(dict(a)) for a in old_sess.pad.exact_anchors]
        old_window = list(old_sess.recent_turns)

        sess_cfg = ContinuousSessionConfig(
            recent_window_turns=self._effective_window_turns(),
            autosave_every_turns=self._autosave_every_turns,
        )
        new_sess = ContinuousSinterSession(
            encoder=self.encoder,
            pad_dir=self.pad_dir,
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

        new_sess.save_checkpoint(
            tag=f"migrated_dim_{old_dim}_to_{new_sess.encoder.dim}",
            metrics={"migrated_from_dim": old_dim, "migrated_to_dim": new_sess.encoder.dim, "anchors": len(old_anchors)},
        )
        return new_sess

    def _ensure_session_locked(self) -> ContinuousSinterSession:
        manifest = self.pad_dir / "manifest.json"
        cur_mt = manifest.stat().st_mtime if manifest.exists() else -1.0
        if self._session is None or (cur_mt > 0 and cur_mt != self._pad_manifest_mtime):
            sess_cfg = ContinuousSessionConfig(
                recent_window_turns=self._effective_window_turns(),
                autosave_every_turns=self._autosave_every_turns,
            )
            loaded = ContinuousSinterSession.open(
                self.pad_dir,
                encoder=self.encoder,
                session_config=sess_cfg,
                device="cpu",
            )
            target_dim = int(EmbedderPadAdapter(self.encoder).dim)
            if int(loaded.pad.cfg.canonical_dim) != target_dim:
                loaded = self._migrate_pad_dimension_locked(loaded)
            self._session = loaded
            self._pad_manifest_mtime = manifest.stat().st_mtime if manifest.exists() else -1.0
        return self._session

    def _save_pad_locked(self, tag: str = "continuous") -> Any:
        sess = self._session if self._session is not None else self._ensure_session_locked()
        rec = sess.save_checkpoint(tag=tag)
        manifest = self.pad_dir / "manifest.json"
        if manifest.exists():
            self._pad_manifest_mtime = manifest.stat().st_mtime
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
            self._save_state_locked()
            return self.status_dict(scope=sc)

    def status_dict(self, *, scope: str | None = None) -> dict[str, Any]:
        with self._lock:
            self._load_state_locked()
            sc = self._norm_scope(scope)
            sess = self._ensure_session_locked()
            pad_st = sess.pad.status_summary()
            snaps = sess.list_snapshots()
            return {
                "enabled": self.is_enabled(sc),
                "scope": sc,
                "scopes": dict(self._state.get("scopes") or {}),
                "recent_window_turns": self._effective_window_turns(),
                "trim_stride": self._effective_trim_stride(),
                "trim_graduated_messages": self._effective_trim_graduated(),
                "pad_dir": str(self.pad_dir),
                "encoder": self.encoder.name if hasattr(self.encoder, "name") else type(self.encoder).__name__,
                "pad_dim": int(sess.pad.cfg.canonical_dim),
                "pad": pad_st,
                "snapshot_count": len(snaps),
                "latest_snapshot": (snaps[-1].snapshot_id if snaps else None),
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
            sess = self._ensure_session_locked()

            if sub in ("toggle", ""):
                new_val = not self.is_enabled(sc)
                st = self.set_enabled(new_val, scope=sc)
                pad = st["pad"]
                msg = (
                    f"Continuous Sinter is now **{'ON' if new_val else 'OFF'}** (scope: `{sc}`).\n"
                    f"Turn: {pad['turn']} | Active memories: {pad['num_anchors']} "
                    f"(fading: {pad['fading_anchors']}, pinned: {pad['pinned_anchors']}) | "
                    f"MoE banks: {pad['num_banks']} | Rolling window: {st['recent_window_turns']} turns."
                )
                return {"ok": True, "action": "toggle", "enabled": new_val, "message": msg, "status": st}

            if sub in ("on", "enable", "true", "1"):
                st = self.set_enabled(True, scope=sc)
                pad = st["pad"]
                msg = (
                    f"Continuous Sinter is now **ON** (scope: `{sc}`).\n"
                    f"Older turns past {st['recent_window_turns']} will graduate smoothly into the weight-pad "
                    f"(active memories: {pad['num_anchors']}, MoE banks: {pad['num_banks']})."
                )
                return {"ok": True, "action": "on", "enabled": True, "message": msg, "status": st}

            if sub in ("off", "disable", "false", "0"):
                st = self.set_enabled(False, scope=sc)
                msg = (
                    f"Continuous Sinter is now **OFF** (scope: `{sc}`). "
                    f"Your lived pad remains safely saved on disk ({st['pad']['num_anchors']} memories)."
                )
                return {"ok": True, "action": "off", "enabled": False, "message": msg, "status": st}

            if sub == "status":
                st = self.status_dict(scope=sc)
                pad = st["pad"]
                msg = (
                    f"Continuous Sinter: **{'ON' if st['enabled'] else 'OFF'}** (scope: `{sc}`)\n"
                    f"- Turn clock: {pad['turn']} | Rolling window: {st['recent_window_turns']} turns\n"
                    f"- MoE banks: {pad['num_banks']} (mean heat {pad['mean_bank_heat']:.2f}) | W_slow writes: {pad['slow_writes']}\n"
                    f"- Memories: {pad['num_anchors']} (pinned={pad['pinned_anchors']}, core={pad['core_anchors']}, "
                    f"fading={pad['fading_anchors']}, superseded={pad['superseded_revisions']}, mean heat={pad['mean_anchor_heat']:.2f})\n"
                    f"- Snapshots: {st['snapshot_count']} (latest: {st['latest_snapshot'] or 'none'})"
                )
                return {"ok": True, "action": "status", "enabled": st["enabled"], "message": msg, "status": st}

            if sub in ("memories", "list"):
                mems = sess.list_memories()
                if not mems:
                    msg = "No continuous memories stored yet. Use `/continuous remember <fact>` or chat with Continuous Mode ON."
                else:
                    lines = [f"Continuous Memories ({len(mems)} total):"]
                    for m in mems[:20]:
                        flags = []
                        if m["pinned"]:
                            flags.append("PIN")
                        if m["core"]:
                            flags.append("CORE")
                        if m["superseded_history"]:
                            flags.append(f"rev+{len(m['superseded_history'])}")
                        ftag = f" [{' '.join(flags)}]" if flags else ""
                        lines.append(
                            f"- `{m['anchor_id']}` {_heat_bar_text(m['heat'])} (recalls={m['recall_count']}){ftag}: {m['text']}"
                        )
                    msg = "\n".join(lines)
                return {"ok": True, "action": "memories", "memories": mems, "message": msg}

            if sub in ("remember", "pin"):
                if not arg:
                    return {"ok": False, "action": sub, "message": f"Usage: `/continuous {sub} <fact>`"}
                pinned = sub == "pin"
                info = sess.remember(arg, pinned=pinned, consolidate_slow=pinned, advance_turn=False)
                self._save_pad_locked(tag=sub)
                verb = "Pinned core memory" if pinned else ("Superseded memory" if info.get("superseded_anchor_id") else "Stored memory")
                msg = f"{verb} `{info['anchor_id']}` (bank #{info['bank_id']}, total banks={info['num_banks']}): {arg}"
                return {"ok": True, "action": sub, "result": info, "message": msg}

            if sub == "supersede":
                if "||" not in arg:
                    return {"ok": False, "action": "supersede", "message": "Usage: `/continuous supersede <old fact> || <new fact>`"}
                old_p, new_p = [s.strip() for s in arg.split("||", 1)]
                if not old_p or not new_p:
                    return {"ok": False, "action": "supersede", "message": "Both old and new facts are required around `||`."}
                info = sess.supersede(old_p, new_p)
                self._save_pad_locked(tag="supersede")
                msg = f"Superseded `{info['anchor_id']}` (prior match cos={info['matched_prior_cos']:.3f}) -> {new_p}"
                return {"ok": True, "action": "supersede", "result": info, "message": msg}

            if sub == "fade":
                try:
                    n_turns = int(arg or "10")
                except ValueError:
                    return {"ok": False, "action": "fade", "message": "Usage: `/continuous fade <integer_turns>`"}
                pad_st = sess.simulate_turns_passing(n_turns)
                self._save_pad_locked(tag=f"fade_{n_turns}")
                msg = (
                    f"Simulated +{n_turns} turns (clock t={pad_st['turn']}). "
                    f"Mean anchor heat={pad_st['mean_anchor_heat']:.3f}, fading={pad_st['fading_anchors']}/{pad_st['num_anchors']}."
                )
                return {"ok": True, "action": "fade", "pad": pad_st, "message": msg}

            if sub == "save":
                tag = arg or "manual"
                rec = self._save_pad_locked(tag=tag)
                msg = f"Saved SHA-256 snapshot `v{rec.version}` (`{rec.snapshot_id}`, sha256=`{rec.sha256[:12]}...`)."
                return {"ok": True, "action": "save", "snapshot": rec.to_dict(), "message": msg}

            if sub == "snapshots":
                snaps = sess.list_snapshots()
                if not snaps:
                    msg = "No SHA-256 snapshots saved yet. Run `/continuous save`."
                else:
                    lines = ["Saved SHA-256 Continuous Pad Snapshots:"]
                    for s in snaps[-15:]:
                        lines.append(f"- `v{s.version}` (`{s.snapshot_id}`) sha256=`{s.sha256[:12]}...` @ {s.created_at}")
                    msg = "\n".join(lines)
                return {"ok": True, "action": "snapshots", "snapshots": [s.to_dict() for s in snaps], "message": msg}

            if sub == "rollback":
                ver = None
                if arg:
                    try:
                        ver = int(arg.lstrip("vV"))
                    except ValueError:
                        return {"ok": False, "action": "rollback", "message": "Usage: `/continuous rollback [version]`"}
                rec = sess.rollback(version=ver, warmup_host=False)
                manifest = self.pad_dir / "manifest.json"
                if manifest.exists():
                    self._pad_manifest_mtime = manifest.stat().st_mtime
                msg = (
                    f"Rolled back continuous pad to `v{rec.version}` (`{rec.snapshot_id}`, "
                    f"active memories={len(sess.pad.exact_anchors)})."
                )
                return {"ok": True, "action": "rollback", "snapshot": rec.to_dict(), "message": msg}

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

            help_msg = (
                "Continuous Sinter commands (`/continuous` or `!continuous`):\n"
                "- `/continuous` — toggle ON/OFF for this scope\n"
                "- `/continuous on | off | status` — control & inspect live fade/heat state\n"
                "- `/continuous memories` — list active memories with heat bars\n"
                "- `/continuous remember <fact>` | `pin <fact>` — store or pin a lived memory\n"
                "- `/continuous supersede <old> || <new>` — cleanly overwrite an outdated fact\n"
                "- `/continuous save [tag]` | `snapshots` | `rollback [v]` — SHA-256 checkpoints\n"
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
    ) -> dict[str, Any]:
        """Run one continuous proxy turn: smooth graduation + stride-batched cache-safe trim + Adaptive Margin recall.

        Returns ``{"active": bool, "block": str, "recalled_ids": list[str], "graduated": int, "trimmed": int, "turn": int}``.
        """
        with self._lock:
            self._load_state_locked()
            sc = self._norm_scope(scope)
            if not self.is_enabled(sc):
                return {"active": False, "block": "", "recalled_ids": [], "graduated": 0, "trimmed": 0, "turn": 0}

            sess = self._ensure_session_locked()
            sess.pad.step_time_decay()
            turn = int(sess.pad.turn_counter.item())

            # 1. Smoothly graduate older user+assistant turn pairs past recent_window_turns.
            #    To protect upstream KV prefix caching (Anthropic/OpenAI/vLLM/llama.cpp),
            #    only trim graduated turns out of payload["messages"] in stride batches of
            #    trim_stride (leaving the prefix 100% byte-identical on all intermediate turns!).
            recent_k = self._effective_window_turns()
            stride = self._effective_trim_stride()
            trim_old = self._effective_trim_graduated()
            graduated_hashes: list[str] = list(self._state.get("graduated_hashes") or [])
            grad_set = set(graduated_hashes)
            graduated_count = 0
            trimmed_count = 0

            msgs = payload.get("messages")
            if isinstance(msgs, list) and len(msgs) > 2 * recent_k + 1:
                # Identify safe plain-text (user, assistant) exchange pairs before the final user message
                pairs: list[tuple[int, int]] = []
                i = 0
                limit = len(msgs) - 1  # never touch the current active user prompt at msgs[-1]
                while i + 1 < limit:
                    m_u = msgs[i]
                    m_a = msgs[i + 1]
                    if (
                        isinstance(m_u, dict)
                        and isinstance(m_a, dict)
                        and m_u.get("role") == "user"
                        and m_a.get("role") == "assistant"
                        and _is_plain_text_msg(m_u)
                        and _is_plain_text_msg(m_a)
                    ):
                        pairs.append((i, i + 1))
                        i += 2
                    else:
                        i += 1

                overflow = len(pairs) - recent_k
                if overflow > 0:
                    # Always graduate overflow pairs into M_theta (shadow-graduated),
                    # but only drop whole stride chunks (floor(overflow / stride) * stride)
                    # so KV prefix cache stays 100% intact between stride boundaries!
                    trim_pairs_n = ((overflow // stride) * stride) if (trim_old and overflow >= stride) else 0
                    drop_indices: set[int] = set()
                    for p_idx, (idx_u, idx_a) in enumerate(pairs[:overflow]):
                        u_txt = _msg_content_text(msgs[idx_u].get("content"))
                        a_txt = _msg_content_text(msgs[idx_a].get("content"))
                        if not u_txt and not a_txt:
                            continue
                        ex_text = _format_graduated_turn(u_txt, a_txt, max_chars=sess.cfg.max_graduated_chars)
                        h = hashlib.sha256(ex_text.encode("utf-8")).hexdigest()[:16]
                        if h not in grad_set:
                            sess.remember(
                                ex_text,
                                initial_heat=sess.cfg.graduated_turn_heat,
                                meta={"kind": "graduated_turn", "scope": sc, "turn": turn},
                                advance_turn=False,
                            )
                            grad_set.add(h)
                            graduated_hashes.append(h)
                            graduated_count += 1
                        if p_idx < trim_pairs_n:
                            drop_indices.add(idx_u)
                            drop_indices.add(idx_a)

                    if drop_indices:
                        payload["messages"] = [m for j, m in enumerate(msgs) if j not in drop_indices]
                        trimmed_count = len(drop_indices)
                    if graduated_count > 0:
                        self._state["graduated_hashes"] = graduated_hashes[-512:]
                        self._save_state_locked()

            # 2. Recall & reheat from M_theta using Adaptive Margin Gating
            rr = sess.recall(user_text, reheat=True)
            recalled_ids = [str(a["anchor_id"]) for a in rr.exact_anchors]
            block = ""
            if rr.exact_anchors:
                lines = ["[Continuous Lived Memory]"]
                for a in rr.exact_anchors:
                    tag = "pinned" if a.get("pinned") else f"heat={a['heat']:.2f}"
                    lines.append(f"- ({tag}) {a['text']}")
                block = "\n".join(lines)

            # 3. Periodic atomic SHA-256 autosave
            if graduated_count > 0 or (self._autosave_every_turns > 0 and turn % self._autosave_every_turns == 0):
                self._save_pad_locked(tag=f"auto_t{turn}")

            return {
                "active": True,
                "block": block,
                "recalled_ids": recalled_ids,
                "graduated": graduated_count,
                "trimmed": trimmed_count,
                "turn": turn,
                "availability": round(rr.availability, 4),
            }
