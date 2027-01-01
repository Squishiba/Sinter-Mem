# SPDX-License-Identifier: Apache-2.0
"""Persistent Multi-Timescale Sparse MoE Neural Weight-Pad (M_theta).

Lives purely inside the frozen model-agnostic canonical latent space
``Z in R^{S x d_z}`` so its evolving weights never depend on any single host
LLM's private hidden geometry and can be unplugged from Model A and plugged
directly into Model B via Sinter's calibrated ``HostBridge`` ("USB-C port").

Architecture (three neural timescales + Dual-Mode exact anchor sidecar):
1. ``W_fast`` (Working Memory Matrix): smooth exponential decay ``gamma_fast``
   + exact Delta Rule overwrite (``W <- gamma * W + eta * (Z - W k) k^T``),
   providing continuous gradual forgetting and immediate supersession with
   zero compaction cliffs.
2. ``W_med[1..E]`` (Sparse MoE Episodic Neural Banks): spherical centroid
   routing (Sinter IVF-MIPS principle) + novelty-triggered organic bank
   spawning + surprise-gated Titans-style online test-time weight updates
   strictly scoped to the active bank (zero smearing of unrelated domains),
   plus smooth per-bank availability heat decay & reconsolidation on recall.
3. ``W_slow`` (Core Self Bank): ultra-slow consolidated neural bank absorbing
   repeatedly reheated long-horizon patterns.
4. ``ExactAnchorSidecar``: Sinter Dual-Mode verbatim pointer store keyed in Z
   so crisp arbitrary identifiers (names, ports, dates) never suffer latent
   tip-of-the-tongue drift.
5. Built-in SHA-256 versioned checkpointing & rollback via
   ``VersionedPadCheckpointStore``.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import math
import re
from typing import Any

import torch
from torch import nn
from torch.nn import functional as F

from .canonical_bridge import CanonicalSpec, VersionedPadCheckpointStore
from .memory_engram import EngramConfig, MemoryEngramTable

_PAD_TOK_RE = re.compile(r"[a-z0-9]+")
_PAD_PREFIX_RE = re.compile(r"^(\[[^\]]+\]\s*)?([A-Z][A-Za-z0-9_-]{1,24}:\s*)")
_PAD_SENT_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n+")
_PAD_STOPWORDS: frozenset[str] = frozenset({
    "a", "an", "the", "is", "are", "was", "were", "be", "been", "being",
    "to", "of", "in", "on", "for", "with", "and", "or", "not", "no",
    "it", "its", "this", "that", "these", "those", "from", "by", "at",
    "as", "into", "if", "then", "than", "so", "but", "what", "when",
    "where", "who", "why", "how", "which", "do", "does", "did", "can",
    "could", "should", "would", "will", "have", "has", "had", "i", "you",
    "he", "she", "we", "they", "me", "my", "your", "his", "her", "him",
    "our", "their", "them", "am", "im", "ive", "just", "really", "very",
    "also", "too", "like", "about", "out", "up", "all", "some", "any",
    "there", "here", "one", "two",
})


def _pad_stem(tok: str) -> str:
    """Lightweight pure-Python stemmer so 'researching'=='research', 'camped'=='camping'."""
    if len(tok) > 5 and tok.endswith("ing"):
        b = tok[:-3]
        if len(b) >= 3 and b[-1] == b[-2]:
            b = b[:-1]
        return b
    if len(tok) > 4 and tok.endswith("ied"):
        return tok[:-3] + "y"
    if len(tok) > 4 and tok.endswith("ed"):
        b = tok[:-2]
        if len(b) >= 3 and b[-1] == b[-2]:
            b = b[:-1]
        return b
    if len(tok) > 4 and tok.endswith("es") and not tok.endswith("ses"):
        return tok[:-2]
    if len(tok) > 3 and tok.endswith("s") and not tok.endswith("ss"):
        return tok[:-1]
    return tok


def _pad_tokenize(text: str) -> list[str]:
    return [_pad_stem(t) for t in _PAD_TOK_RE.findall(text.lower()) if len(t) >= 2 and t not in _PAD_STOPWORDS]


def split_memory_sentences(text: str, max_sentences: int = 6) -> list[str]:
    """Split multi-sentence episodic text into speaker-bound sub-sentences for undiluted indexing.

    Returns an empty list when the text is already a single concise sentence so short facts
    incur zero extra storage or encoding overhead.
    """
    raw = (text or "").strip()
    if not raw:
        return []
    m = _PAD_PREFIX_RE.match(raw)
    body = raw[m.end() :].strip() if m else raw
    parts = [p.strip() for p in _PAD_SENT_SPLIT_RE.split(body) if p.strip()]
    if len(parts) <= 1:
        return []
    merged: list[str] = []
    for p in parts:
        if merged and (len(p) < 25 or len(merged[-1]) < 25):
            merged[-1] = merged[-1] + " " + p
        else:
            merged.append(p)
    if len(merged) <= 1:
        return []
    spk = m.group(2).strip() if (m and m.group(2)) else ""
    out: list[str] = []
    for s in merged[: max(2, int(max_sentences))]:
        out.append(f"{spk} {s}".strip() if spk else s)
    return out


@dataclass
class PadConfig:
    """Hyperparameters for ``PersistentMoEWeightPad``."""

    num_slots: int = 16
    canonical_dim: int = 1024
    # Fast working delta-rule tier
    fast_decay: float = 0.94
    fast_lr: float = 0.90
    # Sparse MoE episodic banks
    max_banks: int = 128
    bank_hidden_dim: int = 256
    top_k_banks: int = 2
    spawn_cos_threshold: float = 0.62
    bank_weight_decay: float = 0.996
    bank_online_steps: int = 6
    bank_online_lr: float = 0.08
    bank_momentum: float = 0.70
    bank_heat_decay: float = 0.985
    bank_reheat_boost: float = 0.25
    # Slow core tier
    slow_hidden_dim: int = 256
    slow_online_lr: float = 0.015
    slow_weight_decay: float = 0.9995
    # Readout gating (maps confidence -> Sinter row_gain_bias fade dial)
    min_recall_cos: float = 0.30
    gain_active_bias: float = 0.0
    gain_min_bias: float = -6.0
    # Continuous anchor dynamics (smooth fade, reconsolidation, spaced-repetition core promotion)
    anchor_heat_floor: float = 0.02
    anchor_supersede_cos: float = 0.95
    consolidate_recall_threshold: int = 3
    # Tier 5: O(1) Hard-Capped Memory Engram Table (exact n-grams + co-occurrence bridges)
    engram_max_slots: int = 8192

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class NeuralMemoryBank(nn.Module):
    """Single compact nonlinear Titans-style associative neural bank ``k -> Z``.

    Combines a fast low-interference Delta-Rule linear associative component
    with a nonlinear 2-layer SwiGLU-style residual MLP updated online via
    surprise-gated momentum SGD (strictly scoped to this bank).
    """

    def __init__(
        self,
        canonical_dim: int,
        num_slots: int,
        hidden_dim: int = 256,
    ) -> None:
        super().__init__()
        self.canonical_dim = int(canonical_dim)
        self.num_slots = int(num_slots)
        self.hidden_dim = int(hidden_dim)
        out_dim = self.num_slots * self.canonical_dim

        # Online-plastic 2-layer residual associative MLP: d_z -> H -> S*d_z
        self.fc1 = nn.Linear(self.canonical_dim, self.hidden_dim, bias=True)
        self.fc2 = nn.Linear(self.hidden_dim, out_dim, bias=True)
        nn.init.normal_(self.fc1.weight, std=0.04)
        nn.init.zeros_(self.fc1.bias)
        nn.init.zeros_(self.fc2.weight)
        nn.init.zeros_(self.fc2.bias)

        # Spherical routing centroid + lifecycle telemetry
        self.register_buffer("centroid", torch.zeros(self.canonical_dim))
        self.register_buffer("heat", torch.tensor(1.0, dtype=torch.float32))
        self.register_buffer("write_count", torch.tensor(0, dtype=torch.long))
        self.register_buffer("recall_count", torch.tensor(0, dtype=torch.long))
        self.register_buffer("last_turn", torch.tensor(0, dtype=torch.long))

    def forward(self, key: torch.Tensor) -> torch.Tensor:
        """Map ``key [d_z]`` or ``[B, d_z]`` -> canonical slots ``[S, d_z]`` or ``[B, S, d_z]``."""
        squeeze = key.ndim == 1
        x = key.unsqueeze(0) if squeeze else key
        h = F.silu(self.fc1(x.float()))
        out = self.fc2(h).view(x.shape[0], self.num_slots, self.canonical_dim)
        out = F.normalize(out, p=2, dim=-1, eps=1e-6)
        return out.squeeze(0) if squeeze else out

    def online_write(
        self,
        key: torch.Tensor,
        target_slots: torch.Tensor,
        *,
        steps: int = 6,
        lr: float = 0.08,
        momentum: float = 0.70,
        weight_decay: float = 0.996,
        turn_idx: int = 0,
    ) -> dict[str, float]:
        """Surprise-gated Titans-style online momentum SGD update inside this bank."""
        k = F.normalize(key.detach().float().view(1, -1), p=2, dim=-1, eps=1e-6)
        tgt = F.normalize(target_slots.detach().float().view(1, self.num_slots, self.canonical_dim), p=2, dim=-1, eps=1e-6)

        # Update spherical centroid gently (EMA toward active writes)
        with torch.no_grad():
            if int(self.write_count.item()) == 0:
                self.centroid.copy_(k[0])
            else:
                alpha = max(0.08, 1.0 / (float(self.write_count.item()) + 1.0))
                new_c = (1.0 - alpha) * self.centroid + alpha * k[0]
                self.centroid.copy_(F.normalize(new_c, p=2, dim=-1, eps=1e-6))

        # Measure initial surprise before writing
        with torch.no_grad():
            pred0 = self.forward(k)
            init_loss = float(((1.0 - (pred0 * tgt).sum(dim=-1)).mean() + F.mse_loss(pred0, tgt)).item())

        # Smooth forgetting decay on existing weights before writing new trace
        with torch.no_grad():
            if weight_decay < 1.0 and int(self.write_count.item()) > 0:
                self.fc2.weight.mul_(weight_decay)
                self.fc2.bias.mul_(weight_decay)

        # 1. Gentle nonlinear feature adaptation on fc1 (only 1-2 small steps so existing keys stay stable)
        surprise_scale = min(1.5, max(0.25, init_loss))
        eff_lr = float(lr) * 0.25 * surprise_scale
        with torch.enable_grad():
            for _ in range(max(1, min(2, int(steps)))):
                if self.fc1.weight.grad is not None:
                    self.fc1.weight.grad.zero_()
                if self.fc1.bias.grad is not None:
                    self.fc1.bias.grad.zero_()
                h = F.silu(self.fc1(k))
                raw_out = self.fc2(h).view(1, self.num_slots, self.canonical_dim)
                pred = F.normalize(raw_out, p=2, dim=-1, eps=1e-6)
                loss = (1.0 - (pred * tgt).sum(dim=-1)).mean() + 2.0 * F.mse_loss(raw_out, tgt)
                loss.backward()
                with torch.no_grad():
                    if self.fc1.weight.grad is not None:
                        self.fc1.weight.sub_(self.fc1.weight.grad.clamp(-1.0, 1.0), alpha=eff_lr)
                    if self.fc1.bias.grad is not None:
                        self.fc1.bias.sub_(self.fc1.bias.grad.clamp(-1.0, 1.0), alpha=eff_lr)

        # 2. Exact closed-form Delta Rule on fc2 over nonlinear feature h = silu(fc1(k))!
        # Guarantees exact supersession when the same topic key is overwritten while
        # preserving orthogonal nonlinear features for sibling episodes in the bank.
        with torch.no_grad():
            h = F.silu(self.fc1(k))[0]  # [H]
            h_norm2 = float((h @ h).item()) + 1e-6
            tgt_flat = tgt.view(-1)     # [S*d]
            cur_out = self.fc2.weight @ h + self.fc2.bias
            err = tgt_flat - cur_out
            eta = min(1.0, max(0.5, 0.95 * min(1.0, surprise_scale + 0.3)))
            self.fc2.weight.add_(torch.outer(err, h), alpha=eta / h_norm2)
            pred_final = self.forward(k)
            final_loss = float(((1.0 - (pred_final * tgt).sum(dim=-1)).mean() + F.mse_loss(pred_final, tgt)).item())
            self.write_count.add_(1)
            self.last_turn.fill_(int(turn_idx))
            self.heat.fill_(1.0)

        return {"init_surprise": init_loss, "final_loss": final_loss}


@dataclass
class PadReadResult:
    """Result returned by ``PersistentMoEWeightPad.read(query_key)``."""

    z_slots: torch.Tensor          # [S, d_z] canonical readout ready for HostBridge_Out
    availability: float            # [0, 1] smooth availability score
    recommended_gain_bias: float   # Sinter row_gain_bias (-inf when idle/below threshold)
    active_bank_ids: list[int]
    bank_scores: list[float]
    fast_match: float
    exact_anchors: list[dict[str, Any]]


class PersistentMoEWeightPad(nn.Module):
    """Model-agnostic, never-erased multi-timescale Sparse MoE Weight-Pad (M_theta)."""

    def __init__(
        self,
        config: PadConfig | None = None,
        canonical_spec: CanonicalSpec | None = None,
    ) -> None:
        super().__init__()
        self.cfg = config or PadConfig()
        self.spec = canonical_spec or CanonicalSpec(
            num_slots=self.cfg.num_slots,
            canonical_dim=self.cfg.canonical_dim,
            anchor_kind="z1_encoder",
            anchor_id="Qwen/Qwen3-Embedding-0.6B",
        )
        d = self.cfg.canonical_dim
        s = self.cfg.num_slots

        # Tier 1: Fast Working Delta-Rule Matrix W_fast [S*d, d] + key-norm tracker
        self.register_buffer("W_fast", torch.zeros((s * d, d), dtype=torch.float32))
        self.register_buffer("fast_key_energy", torch.zeros((d, d), dtype=torch.float32))
        self.register_buffer("turn_counter", torch.tensor(0, dtype=torch.long))

        # Tier 2: Growing Sparse MoE Episodic Neural Banks
        self.banks = nn.ModuleList()

        # Tier 3: Slow Consolidated Core Self Bank
        self.slow_bank = NeuralMemoryBank(d, s, hidden_dim=self.cfg.slow_hidden_dim)

        # Tier 4: Dual-Mode Exact Anchor Sidecar (crisp verbatim strings keyed in Z)
        self.exact_anchors: list[dict[str, Any]] = []

        # Tier 5: O(1) Hard-Capped Memory Engram Table (exact n-grams + diverse entity slots + co-occurrence bridges)
        self.engram = MemoryEngramTable(
            EngramConfig(
                max_slots=self.cfg.engram_max_slots,
                heat_decay=self.cfg.bank_heat_decay,
                heat_floor=self.cfg.anchor_heat_floor,
                reheat_boost=self.cfg.bank_reheat_boost,
            )
        )

    @property
    def num_banks(self) -> int:
        return len(self.banks)

    def _spawn_bank(self, device: torch.device) -> int:
        bank = NeuralMemoryBank(
            self.cfg.canonical_dim,
            self.cfg.num_slots,
            hidden_dim=self.cfg.bank_hidden_dim,
        ).to(device)
        self.banks.append(bank)
        return len(self.banks) - 1

    def _route_banks(self, key: torch.Tensor) -> tuple[list[int], list[float]]:
        """Exact spherical cosine routing across all spawned banks."""
        if len(self.banks) == 0:
            return [], []
        k = F.normalize(key.detach().float().view(-1), p=2, dim=-1, eps=1e-6)
        centroids = torch.stack([b.centroid for b in self.banks], dim=0).to(k.device)  # [E, d]
        heats = torch.stack([b.heat for b in self.banks], dim=0).to(k.device)          # [E]
        raw_cos = centroids @ k  # [E]
        # Effective availability blends semantic match with bank heat (smooth fade!)
        eff_scores = raw_cos * (0.35 + 0.65 * heats.clamp(0.0, 1.0))
        top_k = min(self.cfg.top_k_banks, len(self.banks))
        vals, idxs = torch.topk(eff_scores, k=top_k)
        return [int(i) for i in idxs.tolist()], [float(v) for v in vals.tolist()]

    def step_time_decay(self) -> None:
        """Advance one conversational turn: smoothly fade W_fast, bank heats, and anchor heats."""
        with torch.no_grad():
            self.turn_counter.add_(1)
            self.W_fast.mul_(self.cfg.fast_decay)
            self.fast_key_energy.mul_(self.cfg.fast_decay)
            floor = float(self.cfg.anchor_heat_floor)
            decay = float(self.cfg.bank_heat_decay)
            core_decay = math.sqrt(max(decay, 1e-6))
            for b in self.banks:
                b.heat.mul_(decay).clamp_(min=floor)
            for anc in self.exact_anchors:
                if anc.get("pinned", False):
                    anc["heat"] = 1.0
                else:
                    h = float(anc.get("heat", 1.0))
                    rate = core_decay if anc.get("core", False) else decay
                    anc["heat"] = max(floor, h * rate)
            self.engram.step_time_decay()

    def _make_anchor_id(self, text: str, turn: int) -> str:
        digest = hashlib.sha256(f"{turn}:{text}".encode("utf-8")).hexdigest()[:12]
        return f"anc_{digest}"

    def _normalize_anchor_fields(self, anc: dict[str, Any]) -> dict[str, Any]:
        """Backfill continuous-lifecycle fields on legacy checkpoints transparently."""
        if "anchor_id" not in anc:
            anc["anchor_id"] = self._make_anchor_id(str(anc.get("text", "")), int(anc.get("turn", 0)))
        if "created_turn" not in anc:
            anc["created_turn"] = int(anc.get("turn", 0))
        if "heat" not in anc:
            anc["heat"] = 1.0
        if "recall_count" not in anc:
            anc["recall_count"] = 0
        if "pinned" not in anc:
            anc["pinned"] = False
        if "core" not in anc:
            anc["core"] = False
        if "bank_id" not in anc:
            anc["bank_id"] = -1
        if "superseded_history" not in anc:
            anc["superseded_history"] = []
        if "meta" not in anc or anc["meta"] is None:
            anc["meta"] = {}
        return anc

    def write(
        self,
        key: torch.Tensor,
        z_slots: torch.Tensor,
        *,
        exact_fact_text: str | None = None,
        exact_fact_meta: dict[str, Any] | None = None,
        sub_key_vecs: torch.Tensor | None = None,
        anchor_id: str | None = None,
        pinned: bool = False,
        initial_heat: float = 1.0,
        supersede_cos: float | None = None,
        advance_turn: bool = True,
        consolidate_slow: bool = False,
    ) -> dict[str, Any]:
        """Write a new lived experience (or supersession) directly into M_theta's weights."""
        device = self.W_fast.device
        if advance_turn:
            self.step_time_decay()
        turn = int(self.turn_counter.item())

        k = F.normalize(key.detach().float().to(device).view(-1), p=2, dim=-1, eps=1e-6)
        z = F.normalize(
            z_slots.detach().float().to(device).view(self.cfg.num_slots, self.cfg.canonical_dim),
            p=2,
            dim=-1,
            eps=1e-6,
        )
        z_flat = z.reshape(-1)  # [S*d]

        # 1. Tier 1 (W_fast): Exact Delta Rule update (overwrites old association for same key!)
        with torch.no_grad():
            pred_fast = self.W_fast @ k
            delta = z_flat - pred_fast
            self.W_fast.add_(torch.outer(delta, k), alpha=self.cfg.fast_lr)
            # Track key familiarity via rank-1 outer product (exact delta energy)
            ek = self.fast_key_energy @ k
            self.fast_key_energy.add_(torch.outer(k - ek, k), alpha=self.cfg.fast_lr)

        # 2. Tier 2 (Sparse MoE Banks): Route -> spawn on high novelty -> update ONLY chosen bank!
        spawned = False
        if len(self.banks) == 0:
            chosen_id = self._spawn_bank(device)
            spawned = True
            best_cos = 0.0
        else:
            centroids = torch.stack([b.centroid for b in self.banks], dim=0).to(device)
            cos_all = centroids @ k
            best_val, best_idx = torch.max(cos_all, dim=0)
            best_cos = float(best_val.item())
            if best_cos < self.cfg.spawn_cos_threshold and len(self.banks) < self.cfg.max_banks:
                chosen_id = self._spawn_bank(device)
                spawned = True
            else:
                chosen_id = int(best_idx.item())

        bank_stats = self.banks[chosen_id].online_write(
            k,
            z,
            steps=self.cfg.bank_online_steps,
            lr=self.cfg.bank_online_lr,
            momentum=self.cfg.bank_momentum,
            weight_decay=self.cfg.bank_weight_decay,
            turn_idx=turn,
        )

        # 3. Tier 3 (Slow Core): Ultra-gentle consolidation when requested (or pinned core facts)
        slow_stats = None
        if consolidate_slow or pinned:
            slow_stats = self.slow_bank.online_write(
                k,
                z,
                steps=2,
                lr=self.cfg.slow_online_lr,
                momentum=0.85,
                weight_decay=self.cfg.slow_weight_decay,
                turn_idx=turn,
            )

        # 4. Tier 4 (Dual-Mode Exact Anchor Sidecar — continuous fade, reheat, supersession audit)
        superseded_anchor_id: str | None = None
        written_anchor_id: str | None = None
        sup_thresh = float(self.cfg.anchor_supersede_cos if supersede_cos is None else supersede_cos)
        eff_heat = 1.0 if pinned else float(min(1.0, max(self.cfg.anchor_heat_floor, initial_heat)))
        if exact_fact_text:
            replaced = False
            best_anc = None
            best_anc_cos = -1.0
            k_cpu = k.cpu()
            sub_k_cpu: torch.Tensor | None = None
            if sub_key_vecs is not None and sub_key_vecs.numel() > 0:
                sk_t = sub_key_vecs.detach().float().cpu()
                if sk_t.ndim == 1:
                    sk_t = sk_t.unsqueeze(0)
                if sk_t.shape[-1] == self.cfg.canonical_dim:
                    sub_k_cpu = F.normalize(sk_t, p=2, dim=-1, eps=1e-6)
            for anc in self.exact_anchors:
                self._normalize_anchor_fields(anc)
                if anchor_id and anc["anchor_id"] == anchor_id:
                    best_anc = anc
                    best_anc_cos = 1.0
                    break
                sc = float(torch.dot(anc["key_vec"], k_cpu).item())
                if sc >= sup_thresh and sc > best_anc_cos:
                    best_anc = anc
                    best_anc_cos = sc

            if best_anc is not None:
                prev_text = str(best_anc.get("text", ""))
                if prev_text and prev_text != exact_fact_text:
                    hist = list(best_anc.get("superseded_history", []))
                    hist.append({"text": prev_text, "turn": int(best_anc.get("turn", 0))})
                    best_anc["superseded_history"] = hist[-16:]
                best_anc["text"] = exact_fact_text
                best_anc["key_vec"] = k_cpu
                best_anc["sub_key_vecs"] = sub_k_cpu
                best_anc["turn"] = turn
                best_anc["bank_id"] = chosen_id
                best_anc["heat"] = max(float(best_anc.get("heat", 0.0)), eff_heat)
                best_anc["pinned"] = bool(best_anc.get("pinned", False) or pinned)
                if best_anc["pinned"]:
                    best_anc["heat"] = 1.0
                    best_anc["core"] = True
                merged_meta = dict(best_anc.get("meta") or {})
                merged_meta.update(exact_fact_meta or {})
                best_anc["meta"] = merged_meta
                superseded_anchor_id = str(best_anc["anchor_id"])
                written_anchor_id = superseded_anchor_id
                replaced = True

            if not replaced:
                aid = anchor_id or self._make_anchor_id(exact_fact_text, turn)
                self.exact_anchors.append(
                    {
                        "anchor_id": aid,
                        "text": exact_fact_text,
                        "key_vec": k_cpu,
                        "sub_key_vecs": sub_k_cpu,
                        "turn": turn,
                        "created_turn": turn,
                        "bank_id": chosen_id,
                        "heat": eff_heat,
                        "recall_count": 0,
                        "pinned": bool(pinned),
                        "core": bool(pinned or consolidate_slow),
                        "superseded_history": [],
                        "meta": dict(exact_fact_meta or {}),
                    }
                )
                written_anchor_id = aid

            # 5. Tier 5 (O(1) Memory Engram Table): index exact n-grams, entity diversity & co-occurrence bridges
            if written_anchor_id:
                self.engram.write(
                    written_anchor_id,
                    exact_fact_text,
                    turn=turn,
                    heat=(1.0 if (pinned or (replaced and best_anc and best_anc.get("pinned"))) else eff_heat),
                    pinned=bool(pinned or (replaced and best_anc and best_anc.get("pinned"))),
                    meta=(merged_meta if replaced else (exact_fact_meta or {})),
                )

        return {
            "turn": turn,
            "bank_id": chosen_id,
            "spawned_new_bank": spawned,
            "num_banks": len(self.banks),
            "route_cos": best_cos,
            "anchor_id": written_anchor_id,
            "superseded_anchor_id": superseded_anchor_id,
            **bank_stats,
            "slow_updated": slow_stats is not None,
        }

    @torch.no_grad()
    def read(
        self,
        query_key: torch.Tensor,
        *,
        query_text: str | None = None,
        reheat: bool = True,
        exact_top_k: int = 2,
        exact_min_cos: float = 0.52,
        exact_margin: float | None = None,
        exact_min_secondary_cos: float = 0.55,
        exact_use_heat_weighting: bool = False,
        exact_lexical_weight: float = 0.30,
        exact_rrf_weight: float = 0.35,
    ) -> PadReadResult:
        """Read continuous lived state from W_fast + Top-k MoE banks + W_slow + Exact anchors."""
        device = self.W_fast.device
        k = F.normalize(query_key.detach().float().to(device).view(-1), p=2, dim=-1, eps=1e-6)
        s, d = self.cfg.num_slots, self.cfg.canonical_dim

        # 1. Fast working readout & familiarity score
        fast_raw = (self.W_fast @ k).view(s, d)
        fast_match = float((k @ (self.fast_key_energy @ k)).clamp(0.0, 1.0).item())
        fast_z = F.normalize(fast_raw, p=2, dim=-1, eps=1e-6) if fast_raw.norm() > 1e-6 else torch.zeros((s, d), device=device)

        # 2. Sparse MoE episodic readout (Top-k active banks)
        bank_ids, bank_scores = self._route_banks(k)
        med_z = torch.zeros((s, d), device=device)
        best_bank_score = bank_scores[0] if bank_scores else 0.0

        if bank_ids:
            weights = torch.softmax(torch.tensor(bank_scores, device=device) * 8.0, dim=0)
            for bi, w in zip(bank_ids, weights.tolist()):
                med_z = med_z + float(w) * self.banks[bi](k)
                if reheat and bank_scores[0] >= self.cfg.min_recall_cos:
                    self.banks[bi].heat.add_(self.cfg.bank_reheat_boost * float(w)).clamp_(max=1.0)
                    self.banks[bi].recall_count.add_(1)
            med_z = F.normalize(med_z, p=2, dim=-1, eps=1e-6)

        # 3. Blend W_fast (recency/supersession) + W_med (long-horizon MoE) + W_slow (gentle core)
        w_f = 0.70 * fast_match
        w_m = max(0.0, best_bank_score)
        w_s = 0.08 if int(self.slow_bank.write_count.item()) > 0 else 0.0

        combined = w_f * fast_z + w_m * med_z
        if w_s > 0.0:
            combined = combined + w_s * self.slow_bank(k)

        if combined.norm() > 1e-6:
            z_out = F.normalize(combined, p=2, dim=-1, eps=1e-6)
        else:
            z_out = torch.zeros((s, d), device=device)

        # Availability score -> smooth Sinter row_gain_bias fade dial!
        avail = float(max(fast_match, best_bank_score))
        if avail < self.cfg.min_recall_cos:
            gain_bias = -float("inf")  # Bit-exact 0.000000 Sinter idle leak!
        else:
            frac = min(1.0, (avail - self.cfg.min_recall_cos) / max(1.0 - self.cfg.min_recall_cos, 1e-6))
            gain_bias = self.cfg.gain_min_bias + frac * (self.cfg.gain_active_bias - self.cfg.gain_min_bias)

        # 4. Dual-Mode Exact Anchor lookup (sentence-level sub-keys + stemmed BM25 + Dense RRF + adaptive margin!)
        exact_hits: list[dict[str, Any]] = []
        if self.exact_anchors and exact_top_k > 0:
            k_cpu = k.cpu()
            n_anc = len(self.exact_anchors)
            dense_scores: list[float] = []
            for anc in self.exact_anchors:
                self._normalize_anchor_fields(anc)
                whole_cos = float(torch.dot(anc["key_vec"], k_cpu).item())
                sk_t = anc.get("sub_key_vecs")
                if isinstance(sk_t, torch.Tensor) and sk_t.numel() > 0:
                    max_sent_cos = float((sk_t @ k_cpu).max().item())
                    dense_cos = max(whole_cos, 0.88 * max_sent_cos + 0.12 * whole_cos)
                else:
                    dense_cos = whole_cos
                dense_scores.append(dense_cos)

            # Query-normalized lexical matching: O(1) Memory Engram Table at scale (>256 anchors),
            # or exact sentence-level stemmed BM25 on compact pads (both bounded in [0, 1] & idle-safe!)
            bm_scores = [0.0] * n_anc
            use_lex = bool(query_text and query_text.strip() and exact_lexical_weight > 0.0)
            if use_lex and n_anc > 256 and self.engram.total_docs > 0:
                eg_res = self.engram.lookup(
                    str(query_text),
                    top_k=max(exact_top_k * 3, 48),
                    use_heat_weighting=exact_use_heat_weighting,
                    include_co_bridges=False,
                )
                direct_eg = eg_res["direct_scores"]
                if direct_eg:
                    for idx_a, anc in enumerate(self.exact_anchors):
                        aid_a = str(anc["anchor_id"])
                        if aid_a in direct_eg:
                            bm_scores[idx_a] = float(direct_eg[aid_a])
                else:
                    use_lex = False
            elif use_lex:
                q_toks = list(dict.fromkeys(_pad_tokenize(str(query_text))))
                if q_toks:
                    doc_toks_list: list[list[str]] = []
                    doc_tfs: list[dict[str, int]] = []
                    df: dict[str, int] = {}
                    for anc in self.exact_anchors:
                        dtoks = _pad_tokenize(str(anc.get("text") or ""))
                        doc_toks_list.append(dtoks)
                        tf: dict[str, int] = {}
                        for t in dtoks:
                            tf[t] = tf.get(t, 0) + 1
                        doc_tfs.append(tf)
                        for t in tf:
                            df[t] = df.get(t, 0) + 1
                    avgdl = sum(len(d) for d in doc_toks_list) / float(max(n_anc, 1))
                    k1, b = 1.5, 0.75
                    q_idfs = [math.log(1.0 + (n_anc - df.get(t, 0) + 0.5) / (df.get(t, 0) + 0.5)) for t in q_toks]
                    max_possible = sum(w * (k1 + 1.0) / (1.0 + k1 * (1.0 - b + b * 0.5)) for w in q_idfs)
                    q_idf_sum = sum(q_idfs)
                    q_tok_set = set(q_toks)
                    for idx_a, tf in enumerate(doc_tfs):
                        if not (q_tok_set & tf.keys()):
                            continue
                        dl = len(doc_toks_list[idx_a])
                        s_bm = 0.0
                        for t, w in zip(q_toks, q_idfs):
                            f = tf.get(t, 0)
                            if f > 0:
                                s_bm += w * (f * (k1 + 1.0)) / (f + k1 * (1.0 - b + b * dl / max(avgdl, 1.0)))
                        val = s_bm / max(max_possible, 1e-6)
                        # Check sentence-level lexical coverage for multi-sentence turns (no filler penalty)
                        sub_sents = split_memory_sentences(str(self.exact_anchors[idx_a].get("text") or ""))
                        if sub_sents and q_idf_sum > 1e-6:
                            best_s = 0.0
                            for ss in sub_sents:
                                st_set = set(_pad_tokenize(ss))
                                hit_w = sum(w for t, w in zip(q_toks, q_idfs) if t in st_set)
                                if hit_w > best_s:
                                    best_s = hit_w
                            val = max(val, best_s / q_idf_sum)
                        bm_scores[idx_a] = min(1.0, val)
                else:
                    use_lex = False

            # Optional Reciprocal Rank Fusion (RRF) between dense sentence-max and stemmed BM25
            rrf_norm = [0.0] * n_anc
            use_rrf = use_lex and exact_rrf_weight > 0.0 and n_anc >= 3
            if use_rrf:
                k_rrf = 15.0
                d_order = sorted(range(n_anc), key=lambda i: dense_scores[i], reverse=True)
                d_rank = [0] * n_anc
                for rk, idx_a in enumerate(d_order, start=1):
                    d_rank[idx_a] = rk
                b_order = sorted(range(n_anc), key=lambda i: bm_scores[i], reverse=True)
                b_rank = [0] * n_anc
                for rk, idx_a in enumerate(b_order, start=1):
                    b_rank[idx_a] = rk
                inv_top = 1.0 / (k_rrf + 1.0)
                for idx_a in range(n_anc):
                    rrf_val = 0.55 * (1.0 / (k_rrf + d_rank[idx_a])) + (
                        0.45 * (1.0 / (k_rrf + b_rank[idx_a])) if bm_scores[idx_a] > 0.05 else 0.0
                    )
                    rrf_norm[idx_a] = min(1.0, rrf_val / inv_top)

            scored: list[tuple[float, float, dict[str, Any]]] = []
            rrf_w = float(min(0.6, max(0.0, exact_rrf_weight))) if use_rrf else 0.0
            for idx_a, anc in enumerate(self.exact_anchors):
                dense_cos = dense_scores[idx_a]
                hybrid_cos = min(1.0, dense_cos + float(exact_lexical_weight) * bm_scores[idx_a])
                if hybrid_cos < exact_min_cos:
                    continue
                rank_base = (1.0 - rrf_w) * hybrid_cos + rrf_w * rrf_norm[idx_a] if use_rrf else hybrid_cos
                heat = 1.0 if anc.get("pinned", False) else float(anc.get("heat", 1.0))
                eff = rank_base * (0.55 + 0.45 * min(1.0, max(0.0, heat))) if exact_use_heat_weighting else rank_base
                scored.append((eff, hybrid_cos, anc))
            scored.sort(key=lambda x: x[0], reverse=True)

            selected: list[tuple[float, float, dict[str, Any]]] = []
            if scored:
                selected.append(scored[0])
                top1_cos = scored[0][1]
                for eff, raw_cos, anc in scored[1:exact_top_k]:
                    if exact_margin is not None:
                        if raw_cos < top1_cos - float(exact_margin):
                            continue
                        if raw_cos < max(float(exact_min_cos), float(exact_min_secondary_cos)):
                            continue
                    selected.append((eff, raw_cos, anc))

            for eff, raw_cos, anc in selected:
                heat_before = float(anc.get("heat", 1.0))
                if reheat:
                    anc["recall_count"] = int(anc.get("recall_count", 0)) + 1
                    if anc.get("pinned", False):
                        anc["heat"] = 1.0
                    else:
                        anc["heat"] = min(1.0, heat_before + float(self.cfg.bank_reheat_boost))
                    self.engram.reheat_anchor(str(anc["anchor_id"]), pinned=bool(anc.get("pinned", False)))
                    if (
                        not anc.get("core", False)
                        and int(anc["recall_count"]) >= int(self.cfg.consolidate_recall_threshold)
                    ):
                        anc["core"] = True
                        # Promote recalled memory trace into W_slow core tier!
                        with torch.enable_grad():
                            self.slow_bank.online_write(
                                anc["key_vec"].to(device),
                                z_out.detach(),
                                steps=1,
                                lr=self.cfg.slow_online_lr,
                                momentum=0.85,
                                weight_decay=self.cfg.slow_weight_decay,
                                turn_idx=int(self.turn_counter.item()),
                            )
                exact_hits.append(
                    {
                        "anchor_id": anc["anchor_id"],
                        "score": round(raw_cos, 4),
                        "eff_score": round(eff, 4),
                        "heat": round(float(anc.get("heat", 1.0)), 4),
                        "heat_before": round(heat_before, 4),
                        "recall_count": int(anc.get("recall_count", 0)),
                        "pinned": bool(anc.get("pinned", False)),
                        "core": bool(anc.get("core", False)),
                        "bank_id": int(anc.get("bank_id", -1)),
                        "text": anc["text"],
                        "turn": anc["turn"],
                        "meta": anc["meta"],
                    }
                )

        return PadReadResult(
            z_slots=z_out,
            availability=avail,
            recommended_gain_bias=gain_bias,
            active_bank_ids=bank_ids,
            bank_scores=bank_scores,
            fast_match=fast_match,
            exact_anchors=exact_hits,
        )

    def reheat_anchors(
        self,
        anchor_ids: list[str] | set[str] | tuple[str, ...],
        *,
        z_slots: torch.Tensor | None = None,
    ) -> dict[str, float]:
        """Reheat recalled anchors in place and promote repeatedly recalled traces into ``W_slow``."""
        id_set = {str(aid) for aid in anchor_ids if aid}
        if not id_set:
            return {}
        device = self.W_fast.device
        z_ref = (
            z_slots.detach().to(device)
            if isinstance(z_slots, torch.Tensor) and z_slots.numel() > 0
            else torch.zeros((self.cfg.num_slots, self.cfg.canonical_dim), device=device)
        )
        updated_heats: dict[str, float] = {}
        for anc in self.exact_anchors:
            self._normalize_anchor_fields(anc)
            aid = str(anc["anchor_id"])
            if aid not in id_set:
                continue
            heat_before = float(anc.get("heat", 1.0))
            anc["recall_count"] = int(anc.get("recall_count", 0)) + 1
            if anc.get("pinned", False):
                anc["heat"] = 1.0
            else:
                anc["heat"] = min(1.0, heat_before + float(self.cfg.bank_reheat_boost))
            self.engram.reheat_anchor(aid, pinned=bool(anc.get("pinned", False)))
            if (
                not anc.get("core", False)
                and int(anc["recall_count"]) >= int(self.cfg.consolidate_recall_threshold)
            ):
                anc["core"] = True
                with torch.enable_grad():
                    self.slow_bank.online_write(
                        anc["key_vec"].to(device),
                        z_ref,
                        steps=1,
                        lr=self.cfg.slow_online_lr,
                        momentum=0.85,
                        weight_decay=self.cfg.slow_weight_decay,
                        turn_idx=int(self.turn_counter.item()),
                    )
            updated_heats[aid] = round(float(anc["heat"]), 4)
        return updated_heats

    def pin_anchor(self, anchor_id: str, pinned: bool = True) -> bool:
        """Pin or unpin an anchor by ID so core truths never fade."""
        for anc in self.exact_anchors:
            self._normalize_anchor_fields(anc)
            if anc["anchor_id"] == anchor_id:
                anc["pinned"] = bool(pinned)
                if pinned:
                    anc["heat"] = 1.0
                    anc["core"] = True
                    self.engram.reheat_anchor(anchor_id, pinned=True)
                return True
        return False

    def forget_anchor(self, anchor_id: str) -> bool:
        """Remove an anchor from the active sidecar and Engram table by ID."""
        before = len(self.exact_anchors)
        self.exact_anchors = [
            a for a in self.exact_anchors if self._normalize_anchor_fields(a)["anchor_id"] != anchor_id
        ]
        if len(self.exact_anchors) < before:
            self.engram.remove_anchor(anchor_id)
            return True
        return False

    def status_summary(self) -> dict[str, Any]:
        """Return live telemetry on pad turn counter, MoE banks, heat distribution, and supersessions."""
        heats = []
        pinned_n = 0
        core_n = 0
        fading_n = 0
        superseded_n = 0
        for anc in self.exact_anchors:
            self._normalize_anchor_fields(anc)
            h = float(anc.get("heat", 1.0))
            heats.append(h)
            if anc.get("pinned"):
                pinned_n += 1
            if anc.get("core"):
                core_n += 1
            if h < 0.50 and not anc.get("pinned"):
                fading_n += 1
            superseded_n += len(anc.get("superseded_history", []))
        bank_heats = [float(b.heat.item()) for b in self.banks]
        return {
            "turn": int(self.turn_counter.item()),
            "num_banks": len(self.banks),
            "mean_bank_heat": round(sum(bank_heats) / len(bank_heats), 4) if bank_heats else 0.0,
            "num_anchors": len(self.exact_anchors),
            "pinned_anchors": pinned_n,
            "core_anchors": core_n,
            "fading_anchors": fading_n,
            "superseded_revisions": superseded_n,
            "mean_anchor_heat": round(sum(heats) / len(heats), 4) if heats else 0.0,
            "slow_writes": int(self.slow_bank.write_count.item()),
            "engram": self.engram.status_summary(),
        }

    def save_checkpoint(
        self,
        store: VersionedPadCheckpointStore,
        *,
        tag: str = "pad",
        metrics: dict[str, Any] | None = None,
    ) -> Any:
        # Store floating-point tensors in compact float16 on disk (2x smaller, <1e-4 cos drift)
        compact_sd: dict[str, torch.Tensor] = {}
        for k, v in self.state_dict().items():
            t = v.detach().cpu()
            compact_sd[k] = t.half() if t.is_floating_point() and t.numel() > 1 else t
        compact_anchors: list[dict[str, Any]] = []
        for anc in self.exact_anchors:
            a_copy = dict(anc)
            kv = a_copy.get("key_vec")
            if isinstance(kv, torch.Tensor) and kv.is_floating_point():
                a_copy["key_vec"] = kv.detach().cpu().half()
            skv = a_copy.get("sub_key_vecs")
            if isinstance(skv, torch.Tensor) and skv.is_floating_point():
                a_copy["sub_key_vecs"] = skv.detach().cpu().half()
            compact_anchors.append(a_copy)
        payload = {
            "config": self.cfg.to_dict(),
            "spec": self.spec.to_dict(),
            "num_banks": len(self.banks),
            "state_dict": compact_sd,
            "exact_anchors": compact_anchors,
            "engram": self.engram.export_state(),
        }
        return store.save_snapshot(payload, tag=tag, metrics=metrics)

    @classmethod
    def load_checkpoint(
        cls,
        store: VersionedPadCheckpointStore,
        *,
        version: int | None = None,
        device: str | torch.device = "cpu",
    ) -> tuple[Any, "PersistentMoEWeightPad"]:
        rec, payload = store.load_snapshot(version=version, map_location="cpu", verify_sha256=True)
        cfg_fields = set(PadConfig.__dataclass_fields__.keys())
        cfg = PadConfig(**{k: v for k, v in payload["config"].items() if k in cfg_fields})
        spec = CanonicalSpec(**payload["spec"])
        pad = cls(config=cfg, canonical_spec=spec)
        for _ in range(int(payload["num_banks"])):
            pad._spawn_bank(torch.device("cpu"))
        restored_sd: dict[str, torch.Tensor] = {}
        for k, v in payload["state_dict"].items():
            # Skip legacy unused momentum buffers if loading pre-compaction checkpoints
            if k.endswith((".m_w1", ".m_b1", ".m_w2", ".m_b2")):
                continue
            restored_sd[k] = v.float() if isinstance(v, torch.Tensor) and v.is_floating_point() else v
        pad.load_state_dict(restored_sd, strict=False)
        restored_anchors: list[dict[str, Any]] = []
        for a in payload.get("exact_anchors", []):
            a_copy = pad._normalize_anchor_fields(dict(a))
            kv = a_copy.get("key_vec")
            if isinstance(kv, torch.Tensor) and kv.is_floating_point():
                a_copy["key_vec"] = kv.float()
            skv = a_copy.get("sub_key_vecs")
            if isinstance(skv, torch.Tensor) and skv.is_floating_point():
                a_copy["sub_key_vecs"] = skv.float()
            restored_anchors.append(a_copy)
        pad.exact_anchors = restored_anchors
        if isinstance(payload.get("engram"), dict):
            pad.engram = MemoryEngramTable.from_state(payload["engram"])
        elif restored_anchors:
            pad.engram.rebuild_from_anchors(restored_anchors)
        pad.to(device)
        return rec, pad
