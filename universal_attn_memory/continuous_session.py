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
import json
from pathlib import Path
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
