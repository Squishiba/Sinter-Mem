# SPDX-License-Identifier: Apache-2.0
"""Tri-Mode Skills (SKILL.md, Three-Zone Routing, Schmitt-Trigger Hysteresis & Health Check).

Zero external dependencies beyond PyTorch and Python stdlib (no PyYAML).
Supports:
- Pure-stdlib ``SKILL.md`` YAML-frontmatter parsing, lossless serialization, and
  recursive directory loading.
- Empirically validated Variant B MIL gate training (sibling-free negatives).
- Leave-One-Out domain-aware install health check catching ambiguous skills.
- Three-Zone routing (``full`` / ``maybe`` / ``off``) with Top-K & token budget
  caps, explicit ``/skill-id`` / ``@skill-id`` escape hatches, project scoping,
  and multi-turn Schmitt-trigger hysteresis.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import pathlib
import re
from typing import Any, Sequence

import torch

from .relevance_gate import (
    LayerHiddenRelevanceGate,
    LessonGateEntry,
    extract_prompt_feature,
)

SKILL_SENSITIVITY_PRESETS: dict[str, dict[str, float]] = {
    "strict": {"tau_high": 0.55, "tau_maybe": 0.35},
    "balanced": {"tau_high": 0.42, "tau_maybe": 0.28},
    "lenient": {"tau_high": 0.35, "tau_maybe": 0.22},
}

_TOPIC_RESET_CUES: tuple[str, ...] = (
    "unrelated",
    "switch gears",
    "different topic",
    "change topic",
    "new topic",
    "forget that",
)
_CONTINUATION_CUES: tuple[str, ...] = (
    "continue",
    "keep going",
    "also",
    "next",
    "tweak",
    "update",
    "adjust",
    "fix that",
    "same",
    "more",
    "what about",
    "now ",
    "add ",
    "make it",
)
_WORD_RE = re.compile(r"[a-z0-9_]+")
_EXPLICIT_CMD_RE = re.compile(r"(?:^|\s)[/@]([A-Za-z0-9][A-Za-z0-9_-]*)")
_TEXT_STOPWORDS: frozenset[str] = frozenset({
    "a", "an", "the", "is", "are", "was", "were", "be", "to", "of", "in", "on",
    "for", "with", "and", "or", "not", "no", "my", "your", "me", "you", "we",
    "what", "how", "when", "where", "who", "why", "do", "does", "can", "could",
    "should", "would", "please", "tell", "about", "this", "that", "it", "from",
    "by", "at", "as", "into", "if", "then", "help", "want", "need", "use", "using",
    "write", "make", "give", "show", "always", "never",
})


def _stem(tok: str) -> str:
    if len(tok) > 4 and tok.endswith("s") and not tok.endswith("ss"):
        return tok[:-1]
    return tok


def _tokens(text: str) -> set[str]:
    return {_stem(t) for t in _WORD_RE.findall(text.lower()) if len(t) >= 2 and t not in _TEXT_STOPWORDS}


def _slugify(name: str) -> str:
    slug = re.sub(r"[^a-z0-9_-]+", "-", name.strip().lower()).strip("-_")
    return slug or "skill"


@dataclass
class SkillEntry:
    """Portable Tri-Mode Skill definition (compatible with ``SKILL.md``)."""

    skill_id: str
    name: str
    description: str
    body: str
    triggers: list[str] = field(default_factory=list)
    near_misses: list[str] = field(default_factory=list)
    project_id: str = "global"
    explicit_aliases: list[str] = field(default_factory=list)
    tau_high: float | None = None
    tau_maybe: float | None = None
    pinned: bool = False
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.skill_id:
            raise ValueError("skill_id must be non-empty")
        if not self.name:
            self.name = self.skill_id
        if not self.project_id:
            self.project_id = "global"
        if self.tau_high is not None:
            self.tau_high = float(self.tau_high)
            if not 0.0 <= self.tau_high <= 1.0:
                raise ValueError(f"tau_high must be in [0, 1], got {self.tau_high}")
        if self.tau_maybe is not None:
            self.tau_maybe = float(self.tau_maybe)
            if not 0.0 <= self.tau_maybe <= 1.0:
                raise ValueError(f"tau_maybe must be in [0, 1], got {self.tau_maybe}")
        self.pinned = bool(self.pinned)

    def estimated_tokens(self) -> int:
        return max(1, len(self.body.split()) * 4 // 3)

    def to_dict(self) -> dict[str, Any]:
        return {
            "skill_id": self.skill_id,
            "name": self.name,
            "description": self.description,
            "body": self.body,
            "triggers": list(self.triggers),
            "near_misses": list(self.near_misses),
            "project_id": self.project_id,
            "explicit_aliases": list(self.explicit_aliases),
            "tau_high": self.tau_high,
            "tau_maybe": self.tau_maybe,
            "pinned": self.pinned,
            "metadata": dict(self.metadata),
        }

    @classmethod
    def from_dict(cls, obj: dict[str, Any]) -> "SkillEntry":
        sid = str(obj.get("skill_id") or obj.get("id") or _slugify(str(obj.get("name", "skill"))))
        return cls(
            skill_id=sid,
            name=str(obj.get("name") or sid),
            description=str(obj.get("description") or ""),
            body=str(obj.get("body") or ""),
            triggers=[str(x) for x in (obj.get("triggers") or [])],
            near_misses=[str(x) for x in (obj.get("near_misses") or [])],
            project_id=str(obj.get("project_id") or obj.get("project") or "global"),
            explicit_aliases=[str(x) for x in (obj.get("explicit_aliases") or obj.get("aliases") or [])],
            tau_high=(None if obj.get("tau_high") is None else float(obj["tau_high"])),
            tau_maybe=(None if obj.get("tau_maybe") is None else float(obj["tau_maybe"])),
            pinned=bool(obj.get("pinned", False)),
            metadata=dict(obj.get("metadata") or {}),
        )


def _unquote(val: str) -> str:
    s = val.strip()
    if len(s) >= 2 and s[0] == s[-1] and s[0] in ("'", '"'):
        inner = s[1:-1]
        if s[0] == '"':
            return inner.replace('\\"', '"').replace("\\\\", "\\")
        return inner.replace("''", "'")
    return s


def _parse_inline_list(val: str) -> list[str]:
    inner = val.strip()[1:-1].strip()
    if not inner:
        return []
    items: list[str] = []
    cur: list[str] = []
    quote: str | None = None
    esc = False
    for ch in inner:
        if esc:
            cur.append(ch)
            esc = False
            continue
        if ch == "\\" and quote == '"':
            esc = True
            cur.append(ch)
            continue
        if ch in ("'", '"'):
            if quote is None:
                quote = ch
            elif quote == ch:
                quote = None
            cur.append(ch)
            continue
        if ch == "," and quote is None:
            tok = _unquote("".join(cur))
            if tok:
                items.append(tok)
            cur = []
            continue
        cur.append(ch)
    tok = _unquote("".join(cur))
    if tok:
        items.append(tok)
    return items


def _parse_bool(val: str) -> bool:
    return val.strip().lower() in ("true", "yes", "1", "on")


def _parse_frontmatter(fm_text: str) -> dict[str, Any]:
    out: dict[str, Any] = {}
    current_list_key: str | None = None
    for raw_line in fm_text.splitlines():
        if not raw_line.strip() or raw_line.lstrip().startswith("#"):
            continue
        stripped = raw_line.strip()
        if stripped.startswith("- ") and current_list_key is not None:
            out.setdefault(current_list_key, []).append(_unquote(stripped[2:]))
            continue
        if ":" not in raw_line:
            continue
        key, raw_val = raw_line.split(":", 1)
        k = key.strip().lower()
        v = raw_val.strip()
        if not v:
            out[k] = []
            current_list_key = k
        elif v.startswith("[") and v.endswith("]"):
            out[k] = _parse_inline_list(v)
            current_list_key = None
        else:
            out[k] = _unquote(v)
            current_list_key = None
    return out


def parse_skill_md(text: str, fallback_id: str | None = None) -> SkillEntry:
    """Parse a ``SKILL.md`` document using pure stdlib (zero PyYAML dependency)."""
    norm = text.replace("\r\n", "\n")
    fm: dict[str, Any] = {}
    body = norm
    if norm.startswith("---\n"):
        end_idx = norm.find("\n---\n", 4)
        if end_idx == -1 and norm.endswith("\n---"):
            end_idx = len(norm) - 4
        if end_idx != -1:
            fm = _parse_frontmatter(norm[4:end_idx])
            body = norm[end_idx + 5 :] if end_idx + 5 <= len(norm) else ""
    body = body.strip()

    # Fallback title extraction when no frontmatter is present.
    title_from_body = ""
    if not fm:
        for line in body.splitlines():
            ls = line.strip()
            if ls.startswith("#"):
                title_from_body = ls.lstrip("#").strip()
                break

    name = str(fm.get("name") or title_from_body or fallback_id or "skill")
    sid = str(fm.get("skill_id") or fm.get("id") or fallback_id or _slugify(name))
    desc = str(fm.get("description") or "")
    proj = str(fm.get("project_id") or fm.get("project") or "global")
    pinned = _parse_bool(str(fm["pinned"])) if "pinned" in fm else False
    tau_high = float(fm["tau_high"]) if fm.get("tau_high") not in (None, "", []) else None
    tau_maybe = float(fm["tau_maybe"]) if fm.get("tau_maybe") not in (None, "", []) else None

    def _as_list(val: Any) -> list[str]:
        if val is None:
            return []
        if isinstance(val, list):
            return [str(x) for x in val]
        s = str(val).strip()
        return [s] if s else []

    triggers = _as_list(fm.get("triggers"))
    near_misses = _as_list(fm.get("near_misses"))
    aliases = _as_list(fm.get("explicit_aliases") if "explicit_aliases" in fm else fm.get("aliases"))
    known = {
        "skill_id", "id", "name", "description", "project", "project_id",
        "pinned", "tau_high", "tau_maybe", "triggers", "near_misses",
        "aliases", "explicit_aliases",
    }
    meta = {k: v for k, v in fm.items() if k not in known}
    return SkillEntry(
        skill_id=sid,
        name=name,
        description=desc,
        body=body,
        triggers=triggers,
        near_misses=near_misses,
        project_id=proj,
        explicit_aliases=aliases,
        tau_high=tau_high,
        tau_maybe=tau_maybe,
        pinned=pinned,
        metadata=meta,
    )


def _yaml_quote(s: str) -> str:
    if any(ch in s for ch in (":", "#", '"', "'", "\n", "[", "]", ",")) or s.strip() != s or not s:
        escaped = s.replace("\\", "\\\\").replace('"', '\\"')
        return f'"{escaped}"'
    return s


def dump_skill_md(entry: SkillEntry) -> str:
    """Serialize a ``SkillEntry`` into lossless ``SKILL.md`` YAML-frontmatter format."""
    lines: list[str] = [
        "---",
        f"skill_id: {_yaml_quote(entry.skill_id)}",
        f"name: {_yaml_quote(entry.name)}",
        f"description: {_yaml_quote(entry.description)}",
        f"project_id: {_yaml_quote(entry.project_id)}",
        f"pinned: {'true' if entry.pinned else 'false'}",
    ]
    if entry.tau_high is not None:
        lines.append(f"tau_high: {entry.tau_high}")
    if entry.tau_maybe is not None:
        lines.append(f"tau_maybe: {entry.tau_maybe}")
    if entry.explicit_aliases:
        lines.append("aliases:")
        for a in entry.explicit_aliases:
            lines.append(f"  - {_yaml_quote(a)}")
    if entry.triggers:
        lines.append("triggers:")
        for t in entry.triggers:
            lines.append(f"  - {_yaml_quote(t)}")
    if entry.near_misses:
        lines.append("near_misses:")
        for nm in entry.near_misses:
            lines.append(f"  - {_yaml_quote(nm)}")
    for k, v in entry.metadata.items():
        if isinstance(v, list):
            lines.append(f"{k}:")
            for item in v:
                lines.append(f"  - {_yaml_quote(str(item))}")
        else:
            lines.append(f"{k}: {_yaml_quote(str(v))}")
    lines.append("---")
    lines.append("")
    lines.append(entry.body.strip())
    lines.append("")
    return "\n".join(lines)


def load_skills_dir(directory: str | pathlib.Path) -> list[SkillEntry]:
    """Recursively load ``**/SKILL.md`` and ``**/*.skill.md`` files from ``directory``."""
    root = pathlib.Path(directory)
    if not root.exists():
        return []
    files: list[pathlib.Path] = []
    seen: set[pathlib.Path] = set()
    for pattern in ("**/SKILL.md", "**/*.skill.md"):
        for p in sorted(root.glob(pattern)):
            rp = p.resolve()
            if p.is_file() and rp not in seen:
                seen.add(rp)
                files.append(p)
    entries: list[SkillEntry] = []
    for p in sorted(files):
        fb_id = p.parent.name if p.name == "SKILL.md" else p.name.replace(".skill.md", "")
        entry = parse_skill_md(p.read_text(encoding="utf-8"), fallback_id=_slugify(fb_id))
        entries.append(entry)
    return entries


@dataclass(frozen=True)
class SkillHealthReport:
    """Leave-One-Out gate separability report produced at skill install time."""

    skill_id: str
    min_loo_pos: float
    mean_loo_pos: float
    max_neg: float
    margin: float
    status: str  # "HEALTHY" | "WARN_NARROW_MARGIN" | "UNHEALTHY_AMBIGUOUS"
    advice: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "skill_id": self.skill_id,
            "min_loo_pos": round(float(self.min_loo_pos), 4),
            "mean_loo_pos": round(float(self.mean_loo_pos), 4),
            "max_neg": round(float(self.max_neg), 4),
            "margin": round(float(self.margin), 4),
            "status": self.status,
            "advice": self.advice,
        }


def check_skill_gate_health(
    skill_id: str,
    pos_windows_list: Sequence[torch.Tensor],
    hard_neg_windows_list: Sequence[torch.Tensor],
    domain_neg_windows_list: Sequence[torch.Tensor] | None = None,
    *,
    l2_reg: float = 0.04,
    pos_weight: float = 1.0,
    hard_neg_weight: float = 2.0,
    bg_neg_weight: float = 1.0,
    max_iter: int = 120,
    healthy_margin: float = 0.20,
    min_pos_healthy: float = 0.45,
) -> SkillHealthReport:
    """Leave-One-Out install check scoring against hard AND same-domain negatives."""
    if len(pos_windows_list) < 2:
        raise ValueError("pos_windows_list must contain at least 2 prompts for LOO health check")
    if not hard_neg_windows_list:
        raise ValueError("hard_neg_windows_list must be non-empty")

    first = pos_windows_list[0]
    feat_dim = int(first.shape[-1])
    dom_negs = list(domain_neg_windows_list) if domain_neg_windows_list else []
    eval_negs = list(hard_neg_windows_list) + dom_negs

    loo_pos_scores: list[float] = []
    worst_neg = 0.0
    for hold_idx in range(len(pos_windows_list)):
        train_pos = [pos_windows_list[i] for i in range(len(pos_windows_list)) if i != hold_idx]
        held_pos = pos_windows_list[hold_idx]
        g = LayerHiddenRelevanceGate(feature_dim=feat_dim, pool_mode="window_max")
        entry = g.fit_lesson_row_mil(
            skill_id,
            train_pos,
            hard_neg_windows_list,
            bg_neg_windows_list=(dom_negs if dom_negs else None),
            l2_reg=l2_reg,
            pos_weight=pos_weight,
            hard_neg_weight=hard_neg_weight,
            bg_neg_weight=bg_neg_weight,
            max_iter=max_iter,
        )
        w = entry.weight
        b = entry.bias
        p_win = held_pos.detach().to(device="cpu", dtype=torch.float32)
        if p_win.ndim == 1:
            p_win = p_win.unsqueeze(0)
        p_score = float(torch.sigmoid((p_win @ w + b).max()).item())
        loo_pos_scores.append(p_score)

        for n_win_raw in eval_negs:
            n_win = n_win_raw.detach().to(device="cpu", dtype=torch.float32)
            if n_win.ndim == 1:
                n_win = n_win.unsqueeze(0)
            n_score = float(torch.sigmoid((n_win @ w + b).max()).item())
            if n_score > worst_neg:
                worst_neg = n_score

    min_pos = min(loo_pos_scores)
    mean_pos = sum(loo_pos_scores) / float(len(loo_pos_scores))
    margin = min_pos - worst_neg

    if margin >= float(healthy_margin) and min_pos >= float(min_pos_healthy):
        status = "HEALTHY"
        advice = "Clean separation across hard and same-domain negatives."
    elif margin >= 0.0:
        status = "WARN_NARROW_MARGIN"
        advice = "Margin is narrow; add more distinct trigger phrases or tighten near_misses."
    else:
        status = "UNHEALTHY_AMBIGUOUS"
        advice = "Negative prompt outscored a held-out positive; sharpen triggers and domain near_misses."

    return SkillHealthReport(
        skill_id=skill_id,
        min_loo_pos=min_pos,
        mean_loo_pos=mean_pos,
        max_neg=worst_neg,
        margin=margin,
        status=status,
        advice=advice,
    )


@dataclass(frozen=True)
class SkillRouteResult:
    """Tri-Mode Skill routing decision for one turn."""

    full_skill_ids: list[str]
    maybe_skill_ids: list[str]
    latched_skill_ids: list[str]
    explicit_skill_ids: list[str]
    probs: dict[str, float]
    zones: dict[str, str]
    injected_text: str
    estimated_tokens: int


class SkillRouter:
    """Three-Zone + Schmitt-trigger hysteresis router for ``SkillEntry`` libraries."""

    def __init__(
        self,
        feature_dim: int,
        *,
        pool_mode: str = "window_max",
        window_size: int = 8,
        window_stride: int = 2,
        sensitivity: str = "balanced",
        max_full_skills: int = 2,
        max_skill_tokens: int = 2000,
        grace_turns: int = 1,
        device: str | torch.device = "cpu",
    ) -> None:
        if sensitivity not in SKILL_SENSITIVITY_PRESETS:
            raise ValueError(
                f"Unknown sensitivity={sensitivity!r}; expected one of {tuple(SKILL_SENSITIVITY_PRESETS)}"
            )
        self.feature_dim = int(feature_dim)
        self.sensitivity = str(sensitivity)
        self.max_full_skills = max(0, int(max_full_skills))
        self.max_skill_tokens = max(0, int(max_skill_tokens))
        self.grace_turns = max(0, int(grace_turns))
        self.gate = LayerHiddenRelevanceGate(
            feature_dim=self.feature_dim,
            pool_mode=pool_mode,
            window_size=window_size,
            window_stride=window_stride,
            device=device,
        )
        self.skills: dict[str, SkillEntry] = {}
        self._session_latches: dict[str, dict[str, int]] = {}

    def set_sensitivity(self, preset: str) -> None:
        if preset not in SKILL_SENSITIVITY_PRESETS:
            raise ValueError(
                f"Unknown sensitivity={preset!r}; expected one of {tuple(SKILL_SENSITIVITY_PRESETS)}"
            )
        self.sensitivity = str(preset)

    def _effective_thresholds(self, entry: SkillEntry, sensitivity: str | None = None) -> tuple[float, float]:
        preset = SKILL_SENSITIVITY_PRESETS[sensitivity or self.sensitivity]
        tau_h = float(entry.tau_high if entry.tau_high is not None else preset["tau_high"])
        tau_m = float(entry.tau_maybe if entry.tau_maybe is not None else preset["tau_maybe"])
        if tau_m > tau_h:
            tau_m = tau_h
        return tau_h, tau_m

    def add_skill(self, entry: SkillEntry, *, gate_entry: LessonGateEntry | None = None) -> None:
        self.skills[entry.skill_id] = entry
        if gate_entry is not None:
            if gate_entry.lesson_id != entry.skill_id:
                gate_entry = LessonGateEntry(
                    lesson_id=entry.skill_id,
                    weight=gate_entry.weight,
                    bias=gate_entry.bias,
                    threshold=gate_entry.threshold,
                    gain_active=gate_entry.gain_active,
                    layer_id=gate_entry.layer_id,
                    metadata=gate_entry.metadata,
                )
            self.gate.add_entry(gate_entry)

    def remove_skill(self, skill_id: str) -> bool:
        existed = self.skills.pop(skill_id, None) is not None
        self.gate.remove_lesson(skill_id)
        for latches in self._session_latches.values():
            latches.pop(skill_id, None)
        return existed

    def reset_session(self, session_id: str) -> None:
        self._session_latches.pop(session_id, None)

    def fit_skill_gate_row(
        self,
        skill_id: str,
        pos_windows_list: Sequence[torch.Tensor],
        hard_neg_windows_list: Sequence[torch.Tensor],
        generic_bg_windows_list: Sequence[torch.Tensor] | None = None,
        *,
        l2_reg: float = 0.04,
        pos_weight: float = 1.0,
        hard_neg_weight: float = 2.0,
        bg_neg_weight: float = 1.0,
        max_iter: int = 150,
    ) -> LessonGateEntry:
        """Fit an independent Variant B MIL gate row (never places siblings in bg_neg)."""
        entry = self.skills.get(skill_id)
        tau_h = (
            float(entry.tau_high)
            if (entry is not None and entry.tau_high is not None)
            else SKILL_SENSITIVITY_PRESETS[self.sensitivity]["tau_high"]
        )
        ge = self.gate.fit_lesson_row_mil(
            skill_id,
            pos_windows_list,
            hard_neg_windows_list,
            bg_neg_windows_list=generic_bg_windows_list,
            threshold=tau_h,
            gain_active=0.0,
            l2_reg=l2_reg,
            pos_weight=pos_weight,
            hard_neg_weight=hard_neg_weight,
            bg_neg_weight=bg_neg_weight,
            max_iter=max_iter,
            metadata={"memory_type": "skill", "skill_id": skill_id},
        )
        return ge

    def _find_explicit_skills(self, user_text: str, candidate_ids: set[str]) -> set[str]:
        if not user_text:
            return set()
        alias_map: dict[str, str] = {}
        for sid in candidate_ids:
            entry = self.skills[sid]
            alias_map[sid.lower()] = sid
            for al in entry.explicit_aliases:
                alias_map[al.strip().lstrip("/@").lower()] = sid
        hits: set[str] = set()
        for m in _EXPLICIT_CMD_RE.finditer(user_text):
            tok = m.group(1).lower()
            if tok in alias_map:
                hits.add(alias_map[tok])
        return hits

    def _finalize_route(
        self,
        raw_probs: dict[str, float],
        *,
        user_text: str,
        project_id: str,
        session_id: str,
        allowed_skill_ids: set[str] | None,
        sensitivity: str | None = None,
    ) -> SkillRouteResult:
        in_scope: set[str] = set()
        for sid, entry in self.skills.items():
            if entry.project_id not in ("global", project_id):
                continue
            if allowed_skill_ids is not None and sid not in allowed_skill_ids:
                continue
            in_scope.add(sid)

        explicit_ids = self._find_explicit_skills(user_text, in_scope)
        probs: dict[str, float] = {}
        for sid in sorted(in_scope):
            probs[sid] = 1.0 if sid in explicit_ids else float(raw_probs.get(sid, 0.0))

        low = user_text.lower()
        topic_reset = any(cue in low for cue in _TOPIC_RESET_CUES)
        has_continuation = any(cue in low for cue in _CONTINUATION_CUES)

        prev_latches = dict(self._session_latches.get(session_id, {}))
        thresholds = {sid: self._effective_thresholds(self.skills[sid], sensitivity=sensitivity) for sid in in_scope}

        direct_enters = {
            sid for sid in in_scope
            if sid in explicit_ids or probs[sid] >= thresholds[sid][0]
        }
        new_competing_entered = any(sid not in prev_latches for sid in direct_enters)

        latched_ids: list[str] = []
        full_candidates: list[str] = []
        maybe_candidates: list[str] = []
        new_latches: dict[str, int] = {}

        for sid in sorted(in_scope):
            p = probs[sid]
            tau_h, tau_m = thresholds[sid]
            if sid in direct_enters:
                full_candidates.append(sid)
                new_latches[sid] = self.grace_turns
            elif (
                sid in prev_latches
                and not topic_reset
                and not new_competing_entered
            ):
                rem = prev_latches[sid]
                if p >= tau_m:
                    latched_ids.append(sid)
                    full_candidates.append(sid)
                    new_latches[sid] = self.grace_turns
                elif rem > 0 and has_continuation:
                    latched_ids.append(sid)
                    full_candidates.append(sid)
                    new_latches[sid] = rem - 1
                elif p >= tau_m:
                    maybe_candidates.append(sid)
            elif p >= tau_m:
                maybe_candidates.append(sid)

        self._session_latches[session_id] = new_latches

        # Sort full candidates by (explicit, probability) descending and apply Top-K + token budget.
        full_candidates.sort(key=lambda s: (1 if s in explicit_ids else 0, probs[s], s), reverse=True)
        full_ids: list[str] = []
        overflow_maybe: list[str] = []
        tok_used = 0
        for sid in full_candidates:
            est = self.skills[sid].estimated_tokens()
            if len(full_ids) < self.max_full_skills and tok_used + est <= self.max_skill_tokens:
                full_ids.append(sid)
                tok_used += est
            else:
                overflow_maybe.append(sid)

        maybe_candidates.sort(key=lambda s: (probs[s], s), reverse=True)
        maybe_ids = overflow_maybe + [s for s in maybe_candidates if s not in overflow_maybe]

        zones: dict[str, str] = {}
        full_set = set(full_ids)
        maybe_set = set(maybe_ids)
        for sid in sorted(in_scope):
            if sid in full_set:
                zones[sid] = "full"
            elif sid in maybe_set:
                zones[sid] = "maybe"
            else:
                zones[sid] = "off"

        parts: list[str] = []
        for sid in full_ids:
            entry = self.skills[sid]
            parts.append(f"[Active Skill: {entry.skill_id}]\n{entry.body.strip()}")
        for sid in maybe_ids:
            entry = self.skills[sid]
            desc = entry.description.strip() or entry.name
            parts.append(f"[Available Skill: {entry.skill_id} — {desc}]")
        injected = "\n\n".join(parts)
        est_total = max(0, len(injected.split()) * 4 // 3) if injected else 0

        return SkillRouteResult(
            full_skill_ids=full_ids,
            maybe_skill_ids=maybe_ids,
            latched_skill_ids=[s for s in latched_ids if s in full_set],
            explicit_skill_ids=sorted(explicit_ids),
            probs=probs,
            zones=zones,
            injected_text=injected,
            estimated_tokens=est_total,
        )

    def route_hidden(
        self,
        hidden_states: torch.Tensor,
        *,
        user_text: str = "",
        project_id: str = "global",
        session_id: str = "default",
        allowed_skill_ids: Sequence[str] | None = None,
        sensitivity: str | None = None,
        is_hc: bool = False,
    ) -> SkillRouteResult:
        """Route skills using Layer-L hidden states (``window_max`` or ``vector``)."""
        raw_probs: dict[str, float] = {}
        if self.gate.lesson_order:
            x = hidden_states
            if x.ndim == 3 and is_hc:
                x = x.mean(dim=1)
            if self.gate.pool_mode == "window_max":
                if x.ndim == 1:
                    x = x.unsqueeze(0)
                p_vec = self.gate.score_sequence_tensor(x)[0].detach().float().tolist()
            else:
                if x.ndim == 2:
                    last_h, mean_h = x[-1], x.mean(dim=0)
                    feat = (
                        extract_prompt_feature(last_h, mean_h)
                        if self.gate.feature_dim == 2 * int(last_h.shape[-1])
                        else extract_prompt_feature(last_h)
                    )
                else:
                    feat = extract_prompt_feature(x)
                p_vec = self.gate.score_tensor(feat).detach().float().tolist()
            for sid, p in zip(self.gate.lesson_order, p_vec):
                raw_probs[sid] = float(p)
        allowed_set = set(allowed_skill_ids) if allowed_skill_ids is not None else None
        return self._finalize_route(
            raw_probs,
            user_text=user_text,
            project_id=project_id,
            session_id=session_id,
            allowed_skill_ids=allowed_set,
            sensitivity=sensitivity,
        )

    def route_text(
        self,
        user_text: str,
        *,
        project_id: str = "global",
        session_id: str = "default",
        allowed_skill_ids: Sequence[str] | None = None,
        sensitivity: str | None = None,
    ) -> SkillRouteResult:
        """Zero-GPU keyword/token-overlap fallback router (for ``sinter-proxy``)."""
        q_toks = _tokens(user_text)
        raw_probs: dict[str, float] = {}
        for sid, entry in self.skills.items():
            if not q_toks:
                raw_probs[sid] = 0.0
                continue
            # Veto explicit near-miss matches.
            nm_hit = False
            for nm in entry.near_misses:
                nt = _tokens(nm)
                if len(nt) >= 2 and len(q_toks & nt) == len(nt):
                    nm_hit = True
                    break
            if nm_hit:
                raw_probs[sid] = 0.05
                continue
            probes = list(entry.triggers) + ([entry.description] if entry.description else [])
            if not probes:
                probes = [entry.name]
            best = 0.0
            for probe in probes:
                pt = _tokens(probe)
                if not pt:
                    continue
                shared = q_toks & pt
                if not shared:
                    continue
                frac = len(shared) / float(len(pt))
                if len(shared) >= 2:
                    score = min(0.95, 0.45 + 0.50 * frac)
                else:
                    score = min(0.50, 0.20 + 0.50 * frac)
                best = max(best, score)
            raw_probs[sid] = best
        allowed_set = set(allowed_skill_ids) if allowed_skill_ids is not None else None
        return self._finalize_route(
            raw_probs,
            user_text=user_text,
            project_id=project_id,
            session_id=session_id,
            allowed_skill_ids=allowed_set,
            sensitivity=sensitivity,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "format": "uam-skill-router/v1",
            "feature_dim": self.feature_dim,
            "sensitivity": self.sensitivity,
            "max_full_skills": self.max_full_skills,
            "max_skill_tokens": self.max_skill_tokens,
            "grace_turns": self.grace_turns,
            "skills": {sid: e.to_dict() for sid, e in self.skills.items()},
            "gate_state": self.gate.gate_state_dict(),
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any], *, device: str | torch.device = "cpu") -> "SkillRouter":
        if payload.get("format") != "uam-skill-router/v1":
            raise ValueError(f"Unsupported SkillRouter format: {payload.get('format')!r}")
        gs = payload["gate_state"]
        router = cls(
            feature_dim=int(payload["feature_dim"]),
            pool_mode=str(gs.get("pool_mode", "window_max")),
            window_size=int(gs.get("window_size", 8)),
            window_stride=int(gs.get("window_stride", 2)),
            sensitivity=str(payload.get("sensitivity", "balanced")),
            max_full_skills=int(payload.get("max_full_skills", 2)),
            max_skill_tokens=int(payload.get("max_skill_tokens", 2000)),
            grace_turns=int(payload.get("grace_turns", 1)),
            device=device,
        )
        for sid, raw in (payload.get("skills") or {}).items():
            router.skills[str(sid)] = SkillEntry.from_dict(raw)
        router.gate.load_gate_state_dict(gs)
        return router
