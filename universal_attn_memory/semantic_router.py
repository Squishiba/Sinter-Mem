# SPDX-License-Identifier: Apache-2.0
"""Model-agnostic local CPU semantic sidecar router for Sinter.

Replaces mid-layer LLM hidden states with a lightweight local CPU embedding
encoder (~2-5 ms/turn, e.g. ``sentence-transformers/all-MiniLM-L6-v2``) so
Sinter's per-lesson gating, Variant B sibling-free contrastive margins,
two-way user self-tuning (``custom_threshold``), and Schmitt-trigger skill
hysteresis work identically on hosted black-box APIs (Anthropic, OpenAI,
Gemini, OpenRouter, DeepSeek) as well as local models without weight hooks.

Zero hard extra dependencies:
  - Uses ``transformers`` + ``torch`` on CPU when available (mean-pooled L2
    embeddings, matching Sentence-Transformers exactly).
  - Falls back cleanly to a deterministic zero-ML ``HashNgramEmbedder`` (pure
    NumPy + stdlib) when no embedding weights are installed or in bare-Python
    environments.
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass, field
import hashlib
import math
import re
import threading
import time
from typing import Any, Callable, Protocol, Sequence
import unicodedata

import numpy as np

from .skills import (
    SKILL_SENSITIVITY_PRESETS,
    SkillEntry,
    SkillRouteResult,
    _CONTINUATION_CUES,
    _EXPLICIT_CMD_RE,
    _TOPIC_RESET_CUES,
)
from .store import StoredLesson


def _approx_tokens(text: str) -> int:
    s = (text or "").strip()
    return max(1, len(s.split()) * 4 // 3) if s else 0

_WORD_RE = re.compile(r"[a-z0-9_.\-/]+")
_IDENT_RE = re.compile(r"\b(?:[a-zA-Z]+[-_]?[0-9]+[a-zA-Z0-9_-]*|[0-9]+x[0-9a-fA-F]+|0x[0-9a-fA-F]+)\b")
_RAW_TOKEN_RE = re.compile(r"[A-Za-zÀ-ÖØ-öø-ÿ0-9][A-Za-zÀ-ÖØ-öø-ÿ0-9_.\-/']*")
_ASCII_ALNUM_RE = re.compile(r"[a-z0-9]+")
_ENTITY_GLUE_WORDS: frozenset[str] = frozenset({
    "the", "a", "an", "of", "and", "in", "on", "at", "for", "to", "by",
})

_GENERIC_ENTITY_WORDS: frozenset[str] = frozenset({
    "university", "college", "institute", "school", "academy", "city", "town",
    "state", "county", "province", "republic", "kingdom", "empire", "united",
    "national", "international", "american", "british", "french", "german",
    "italian", "spanish", "russian", "japanese", "chinese", "indian", "canadian",
    "new", "old", "north", "south", "east", "west", "central", "saint", "san",
    "santa", "los", "las", "del", "von", "van", "de", "la", "le", "el", "al",
    "station", "airport", "hospital", "church", "cathedral", "palace", "castle",
    "tower", "bridge", "park", "street", "road", "avenue", "square", "center",
    "centre", "hall", "house", "museum", "library", "theatre", "theater",
    "river", "lake", "mount", "mountain", "island", "sea", "ocean", "bay",
    "league", "club", "team", "band", "company", "corp", "inc", "ltd", "group",
    "party", "army", "navy", "force", "division", "department", "ministry",
    "president", "minister", "king", "queen", "prince", "duke", "lord", "sir",
    "film", "movie", "album", "song", "book", "novel", "series", "show", "game",
    "award", "prize", "cup", "championship", "world", "war", "battle", "treaty",
    "fact", "update", "answer", "remember", "updated", "verified",
})

_STOPWORDS: frozenset[str] = frozenset({
    "a", "an", "the", "is", "are", "was", "were", "be", "been", "being",
    "to", "of", "in", "on", "for", "with", "and", "or", "not", "no",
    "my", "your", "our", "their", "user", "users", "me", "you", "we",
    "what", "how", "when", "where", "who", "why", "which",
    "do", "does", "did", "can", "could", "should", "would", "will", "shall",
    "please", "tell", "about", "explain", "describe", "show", "give", "make",
    "write", "help", "want", "need", "use", "using", "used",
    "always", "never", "must", "this", "that", "these", "those", "it", "its",
    "from", "by", "at", "as", "into", "if", "then", "else", "only", "just",
    "have", "has", "had", "named", "called", "first", "very", "also", "some",
    "any", "all", "new", "old", "get", "set", "add", "put",
})


def _stem(tok: str) -> str:
    if len(tok) > 4 and tok.endswith("s") and not tok.endswith("ss"):
        return tok[:-1]
    return tok


def _content_tokens(text: str) -> set[str]:
    return {
        _stem(t)
        for t in _WORD_RE.findall(text.lower())
        if len(t) >= 2 and t not in _STOPWORDS
    }


def _special_identifiers(text: str) -> set[str]:
    return {m.group(0).lower() for m in _IDENT_RE.finditer(text) if len(m.group(0)) >= 3}


def _norm_entity_tokens(text: str) -> set[str]:
    """Accent-folded, stemmed alphanumeric tokens for entity comparison (sibling-free)."""
    folded = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode("ascii").lower()
    return {
        _stem(tok)
        for tok in _ASCII_ALNUM_RE.findall(folded)
        if tok not in _ENTITY_GLUE_WORDS
    }


def _extract_entity_tokens(subject: str, probes: Sequence[str] = ()) -> tuple[frozenset[str], frozenset[str]]:
    """Extract ``(distinctive_entity_tokens, all_entity_tokens)`` purely from this entry (sibling-free!)."""
    all_toks: set[str] = set()
    if subject and subject.strip():
        all_toks = _norm_entity_tokens(subject.strip())
    elif probes:
        # Extract mid-sentence capitalized proper nouns from explicit triggers (never sentence-initial words)
        for p in probes:
            toks = _RAW_TOKEN_RE.findall(p)
            for idx, raw in enumerate(toks):
                if idx == 0:
                    continue
                if raw[0].isupper() and any(c.islower() for c in raw[1:]):
                    for low in _norm_entity_tokens(raw):
                        if len(low) >= 3 and low not in _STOPWORDS and low not in _GENERIC_ENTITY_WORDS:
                            all_toks.add(low)

    if not all_toks:
        return frozenset(), frozenset()
    distinctive = {t for t in all_toks if t not in _GENERIC_ENTITY_WORDS and len(t) >= 3}
    if not distinctive:
        distinctive = set(all_toks)
    return frozenset(distinctive), frozenset(all_toks)


def _l2_normalize_rows(arr: np.ndarray) -> np.ndarray:
    arr = np.asarray(arr, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr[None, :]
    norms = np.linalg.norm(arr, axis=-1, keepdims=True)
    norms = np.where(norms > 1e-12, norms, 1.0)
    return arr / norms


class TextEmbedder(Protocol):
    """Protocol for any CPU text embedder producing L2-normalized float32 rows."""

    @property
    def name(self) -> str: ...

    @property
    def dim(self) -> int: ...

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        """Return shape ``(len(texts), dim)`` L2-normalized float32 embeddings."""
        ...


class CallableEmbedder:
    """Wrap any user-supplied embedding function (e.g. Ollama, ONNX, mock)."""

    def __init__(
        self,
        fn: Callable[[Sequence[str]], Any],
        *,
        name: str = "custom",
        dim: int = 384,
    ) -> None:
        self._fn = fn
        self._name = name
        self._dim = int(dim)

    @property
    def name(self) -> str:
        return self._name

    @property
    def dim(self) -> int:
        return self._dim

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self._dim), dtype=np.float32)
        out = self._fn(list(texts))
        if hasattr(out, "detach"):
            out = out.detach().cpu().numpy()
        arr = _l2_normalize_rows(np.asarray(out, dtype=np.float32))
        self._dim = int(arr.shape[-1])
        return arr


class HashNgramEmbedder:
    """Zero-ML deterministic word + char-ngram hashing embedder (pure NumPy).

    Requires zero model weights and runs in <0.2 ms per turn. Useful as an
    always-available offline fallback when no neural embedding model is cached.
    """

    def __init__(self, dim: int = 384) -> None:
        self._dim = int(dim)

    @property
    def name(self) -> str:
        return f"hash-ngram-{self._dim}"

    @property
    def dim(self) -> int:
        return self._dim

    def _hash_feature(self, feat: str) -> tuple[int, float]:
        digest = hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest()
        val = int.from_bytes(digest, "little")
        idx = val % self._dim
        sign = 1.0 if ((val >> 63) & 1) == 0 else -1.0
        return idx, sign

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self._dim), dtype=np.float32)
        mat = np.zeros((len(texts), self._dim), dtype=np.float32)
        for row_idx, raw in enumerate(texts):
            low = raw.lower().strip()
            toks = _content_tokens(low)
            for tok in toks:
                idx, sign = self._hash_feature("w:" + tok)
                mat[row_idx, idx] += sign * 2.0
                # Character 3-grams and 4-grams capture morphology & light typos.
                padded = f"<{tok}>"
                for n in (3, 4):
                    if len(padded) >= n:
                        for i in range(len(padded) - n + 1):
                            idx_c, sign_c = self._hash_feature(f"c{n}:" + padded[i : i + n])
                            mat[row_idx, idx_c] += sign_c * 0.45
            # Word bigrams help preserve multi-word phrases.
            ordered = [t for t in _WORD_RE.findall(low) if len(t) >= 2 and t not in _STOPWORDS]
            for a, b in zip(ordered, ordered[1:]):
                idx_b, sign_b = self._hash_feature(f"bi:{_stem(a)}_{_stem(b)}")
                mat[row_idx, idx_b] += sign_b * 1.25
        return _l2_normalize_rows(mat)


_BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


def _detect_embedder_pooling_and_prefix(model_id: str, pooling: str = "auto", query_prefix: str | None = None) -> tuple[str, str]:
    """Auto-select optimal pooling & query prefix for common HF retrieval families."""
    low = (model_id or "").lower()
    if pooling and pooling != "auto":
        eff_pool = pooling
    elif "bge" in low:
        eff_pool = "cls"
    elif "qwen3-embedding" in low or "qwen3_embedding" in low:
        eff_pool = "last"
    else:
        eff_pool = "mean"

    if query_prefix is not None:
        eff_prefix = query_prefix
    elif "bge" in low:
        eff_prefix = _BGE_QUERY_PREFIX
    else:
        eff_prefix = ""
    return eff_pool, eff_prefix


class HuggingFaceCPUEmbedder:
    """Tiny local CPU Transformer embedder using ``transformers`` + ``torch``.

    Automatically matches each model family's native pooling & query instruction
    prefix (``all-MiniLM-L6-v2`` mean pooling, ``BAAI/bge-*`` CLS pooling + BGE
    query prefix, ``Qwen3-Embedding`` last-token pooling) without requiring the
    ``sentence-transformers`` package.
    """

    def __init__(
        self,
        model_name_or_path: str = "sentence-transformers/all-MiniLM-L6-v2",
        *,
        local_files_only: bool = False,
        max_length: int = 256,
        cache_size: int = 512,
        pooling: str = "auto",
        query_prefix: str | None = None,
        device: str = "cpu",
    ) -> None:
        import torch
        from transformers import AutoModel, AutoTokenizer

        self._torch = torch
        self._model_id = str(model_name_or_path)
        self._max_length = int(max_length)
        self._device = str(device)
        self._pooling, self._query_prefix = _detect_embedder_pooling_and_prefix(
            self._model_id, pooling=pooling, query_prefix=query_prefix
        )
        self._tokenizer = AutoTokenizer.from_pretrained(
            self._model_id,
            local_files_only=local_files_only,
        )
        self._model = AutoModel.from_pretrained(
            self._model_id,
            local_files_only=local_files_only,
        )
        self._model.eval()
        self._model.to(self._device)
        self._dim = int(getattr(self._model.config, "hidden_size", 384))
        self._cache_size = max(16, int(cache_size))
        self._cache: OrderedDict[str, np.ndarray] = OrderedDict()
        self._lock = threading.Lock()

    @property
    def name(self) -> str:
        return self._model_id

    @property
    def dim(self) -> int:
        return self._dim

    @property
    def pooling(self) -> str:
        return self._pooling

    @property
    def query_prefix(self) -> str:
        return self._query_prefix

    def encode_queries(self, texts: Sequence[str]) -> np.ndarray:
        """Encode search/recall queries (applying model-native query prefix when configured)."""
        if not texts:
            return np.zeros((0, self._dim), dtype=np.float32)
        if self._query_prefix:
            prefixed = [
                (t if t.startswith(self._query_prefix) else self._query_prefix + t)
                for t in texts
            ]
            return self.encode(prefixed)
        return self.encode(texts)

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self._dim), dtype=np.float32)

        results: list[np.ndarray | None] = [None] * len(texts)
        missing_idx: list[int] = []
        missing_texts: list[str] = []

        with self._lock:
            for i, txt in enumerate(texts):
                cached = self._cache.get(txt)
                if cached is not None:
                    self._cache.move_to_end(txt)
                    results[i] = cached
                else:
                    missing_idx.append(i)
                    missing_texts.append(txt)

        if missing_texts:
            torch = self._torch
            enc = self._tokenizer(
                missing_texts,
                padding=True,
                truncation=True,
                max_length=self._max_length,
                return_tensors="pt",
            )
            if self._device != "cpu":
                enc = {k: v.to(self._device) for k, v in enc.items()}
            with torch.no_grad():
                out = self._model(**enc)
                token_emb = out.last_hidden_state.float()  # [B, T, D]
                if self._pooling == "cls":
                    pooled = token_emb[:, 0]
                elif self._pooling == "last":
                    seq_lens = enc["attention_mask"].sum(dim=1) - 1
                    pooled = token_emb[torch.arange(token_emb.size(0), device=token_emb.device), seq_lens.clamp(min=0)]
                else:
                    mask = enc["attention_mask"].unsqueeze(-1).float()
                    pooled = (token_emb * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)
                arr = _l2_normalize_rows(pooled.cpu().numpy())

            with self._lock:
                for idx, txt, vec in zip(missing_idx, missing_texts, arr):
                    results[idx] = vec
                    self._cache[txt] = vec
                    self._cache.move_to_end(txt)
                    while len(self._cache) > self._cache_size:
                        self._cache.popitem(last=False)

        return np.stack([r for r in results if r is not None], axis=0).astype(np.float32)


class CrossEncoderReranker:
    """Optional Stage-2 Cross-Encoder reranker (e.g. SinterReranker-22M or ms-marco-MiniLM).

    Reads ``(query, candidate_memory)`` jointly with full token-to-token cross-attention
    over Stage-1 Top-K candidates (~50–60 ms on 2 CPU threads for 15 candidates at 22M params).
    """

    def __init__(
        self,
        model_name_or_path: str,
        *,
        local_files_only: bool = False,
        max_length: int = 256,
        device: str = "cpu",
        batch_size: int = 32,
    ) -> None:
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self._torch = torch
        self._model_id = str(model_name_or_path)
        self._max_length = int(max_length)
        self._device = str(device)
        self._batch_size = max(1, int(batch_size))
        self._tokenizer = AutoTokenizer.from_pretrained(
            self._model_id,
            local_files_only=local_files_only,
        )
        self._model = AutoModelForSequenceClassification.from_pretrained(
            self._model_id,
            local_files_only=local_files_only,
        )
        self._model.eval()
        self._model.to(self._device)
        self._lock = threading.Lock()

    @property
    def name(self) -> str:
        return self._model_id

    def score(self, query: str, docs: Sequence[str]) -> list[float]:
        """Return raw cross-encoder relevance logits for each document."""
        doc_list = list(docs)
        if not doc_list:
            return []
        torch = self._torch
        out_scores: list[float] = []
        with self._lock, torch.no_grad():
            for i in range(0, len(doc_list), self._batch_size):
                batch_docs = doc_list[i : i + self._batch_size]
                enc = self._tokenizer(
                    [query] * len(batch_docs),
                    batch_docs,
                    padding=True,
                    truncation=True,
                    max_length=self._max_length,
                    return_tensors="pt",
                )
                if self._device != "cpu":
                    enc = {k: v.to(self._device) for k, v in enc.items()}
                logits = self._model(**enc).logits.float()
                if logits.ndim == 2 and logits.shape[-1] == 1:
                    vals = logits.squeeze(-1)
                elif logits.ndim == 2:
                    vals = logits[:, -1]
                else:
                    vals = logits.reshape(-1)
                out_scores.extend(float(x) for x in vals.cpu().tolist())
        return out_scores


def build_optional_reranker(
    model_name_or_path: str = "",
    *,
    local_files_only: bool = False,
    device: str = "cpu",
) -> CrossEncoderReranker | None:
    """Instantiate a Stage-2 ``CrossEncoderReranker`` when configured, else return ``None``."""
    raw = str(model_name_or_path or "").strip()
    if not raw or raw.lower() in ("none", "off", "false", "disabled"):
        return None
    try:
        return CrossEncoderReranker(raw, local_files_only=local_files_only, device=device)
    except Exception:
        if not local_files_only:
            try:
                return CrossEncoderReranker(raw, local_files_only=True, device=device)
            except Exception:
                return None
        return None


def build_default_embedder(
    model_name_or_path: str = "",
    *,
    local_files_only: bool = False,
    allow_fallback: bool = True,
) -> TextEmbedder:
    """Build a local CPU embedder, preferring cached MiniLM/HF model with safe fallback."""
    candidates: list[tuple[str, bool]] = []
    if model_name_or_path and model_name_or_path.lower() not in ("auto", "hash", "fallback"):
        candidates.append((model_name_or_path, local_files_only))
    elif model_name_or_path.lower() in ("hash", "fallback"):
        return HashNgramEmbedder()
    else:
        # Auto mode: try locally cached MiniLM first (zero network delay).
        candidates.append(("sentence-transformers/all-MiniLM-L6-v2", True))
        if not local_files_only:
            candidates.append(("sentence-transformers/all-MiniLM-L6-v2", False))

    last_err: Exception | None = None
    for mid, local_only in candidates:
        try:
            return HuggingFaceCPUEmbedder(mid, local_files_only=local_only)
        except Exception as exc:
            last_err = exc
            continue

    if allow_fallback:
        return HashNgramEmbedder()
    raise RuntimeError(f"Failed to load semantic embedder ({model_name_or_path!r}): {last_err}") from last_err


@dataclass
class SemanticGateEntry:
    """Per-lesson compiled semantic gate (Variant B sibling-free)."""

    lesson_id: str
    content_hash: str
    memory_type: str
    pos_vectors: np.ndarray  # [P, D] L2-normalized
    neg_vectors: np.ndarray  # [N, D] L2-normalized
    pos_probes: tuple[str, ...]
    neg_probes: tuple[str, ...]
    exact_identifiers: frozenset[str]
    entity_tokens: frozenset[str] = frozenset()
    all_entity_tokens: frozenset[str] = frozenset()
    explicit_entity: bool = False
    pinned: bool = False


@dataclass
class SemanticRouteScore:
    """Per-candidate diagnostic score breakdown."""

    lesson_id: str
    score: float
    semantic_pos: float
    semantic_neg: float
    lexical_boost: float
    threshold: float
    fired: bool
    vetoed: bool = False


@dataclass
class SemanticRouteResult:
    """Output of ``SemanticSidecarRouter.route_lessons``."""

    matched: list[StoredLesson] = field(default_factory=list)
    scores: dict[str, SemanticRouteScore] = field(default_factory=dict)
    embedder_name: str = ""
    latency_ms: float = 0.0


def _lesson_content_hash(ls: StoredLesson) -> str:
    h = hashlib.sha256()
    h.update(ls.lesson_id.encode("utf-8"))
    h.update(b"\x00")
    h.update(ls.memory_type.encode("utf-8"))
    h.update(b"\x00")
    h.update(ls.rule.encode("utf-8"))
    h.update(b"\x00")
    h.update("\n".join(ls.applicable).encode("utf-8"))
    h.update(b"\x00")
    h.update("\n".join(ls.near_miss).encode("utf-8"))
    meta = ls.metadata or {}
    h.update(b"\x00")
    h.update(str(meta.get("description", "")).encode("utf-8"))
    h.update(b"\x00")
    h.update(str(meta.get("name", "")).encode("utf-8"))
    h.update(b"\x00")
    h.update(str(meta.get("entity_subject", "")).encode("utf-8"))
    return h.hexdigest()[:16]


class SemanticSidecarRouter:
    """Model-agnostic CPU semantic + hybrid-lexical router for Sinter.

    Satisfies the ``router_fn(user_text, candidates) -> list[StoredLesson]``
    interface expected by ``SinterOpenAIProxy`` while also providing full
    score telemetry and Schmitt-trigger skill routing.

    Key design guarantees:
      - **Variant B sibling-free:** every memory/skill gate is compiled purely
        from its own probes (``applicable``/``triggers``, ``rule``/``description``,
        ``near_miss``). Adding, editing, deleting, or tuning one memory causes
        **0.000000 drift** on every other memory's gate vectors and scores.
      - **Hybrid semantic + exact-token:** paraphrases trigger via cosine
        similarity; exact IDs, filenames, error codes, and ``/slash`` aliases
        get a bounded lexical boost.
      - **Contrastive near-miss veto:** queries closer to a memory's explicit
        ``near_miss`` examples than its positive triggers are suppressed.
      - **Two-way self-tuning:** respects ``StoredLesson.custom_threshold``
        directly (updated by ``Fire Less`` / ``Fire More`` / ``Reset``).
    """

    def __init__(
        self,
        embedder: TextEmbedder | None = None,
        *,
        behavior_threshold: float = 0.42,
        fact_threshold: float = 0.40,
        skill_sensitivity: str = "balanced",
        near_miss_penalty: float = 0.70,
        near_miss_margin: float = 0.03,
        max_lexical_boost: float = 0.30,
        max_active_lessons: int = 8,
        max_active_skills: int = 2,
        skill_token_budget: int = 3000,
        grace_turns: int = 3,
    ) -> None:
        self.embedder: TextEmbedder = embedder if embedder is not None else build_default_embedder()
        self.behavior_threshold = float(behavior_threshold)
        self.fact_threshold = float(fact_threshold)
        self.skill_sensitivity = skill_sensitivity if skill_sensitivity in SKILL_SENSITIVITY_PRESETS else "balanced"
        self.near_miss_penalty = float(near_miss_penalty)
        self.near_miss_margin = float(near_miss_margin)
        self.max_lexical_boost = float(max_lexical_boost)
        self.max_active_lessons = max(1, int(max_active_lessons))
        self.max_active_skills = max(1, int(max_active_skills))
        self.skill_token_budget = max(128, int(skill_token_budget))
        self.grace_turns = max(1, int(grace_turns))

        self._entries: dict[str, SemanticGateEntry] = {}
        self._session_active_skills: dict[str, dict[str, int]] = {}
        self._lock = threading.RLock()

    def _compile_entry(self, ls: StoredLesson) -> SemanticGateEntry:
        chash = _lesson_content_hash(ls)
        existing = self._entries.get(ls.lesson_id)
        if existing is not None and existing.content_hash == chash:
            existing.pinned = bool(ls.pinned)
            return existing

        pos_probes: list[str] = [p.strip() for p in ls.applicable if p and p.strip()]
        meta = ls.metadata or {}
        if ls.memory_type == "skill":
            desc = str(meta.get("description") or "").strip()
            name = str(meta.get("name") or "").strip()
            if desc:
                pos_probes.append(desc)
            if name and name != ls.lesson_id:
                pos_probes.append(name)
            if not pos_probes and ls.rule.strip():
                pos_probes.append(ls.rule.strip()[:240])
        else:
            if ls.rule.strip():
                pos_probes.append(ls.rule.strip())

        neg_probes: list[str] = [n.strip() for n in ls.near_miss if n and n.strip()]

        pos_vecs = self.embedder.encode(pos_probes) if pos_probes else np.zeros((0, self.embedder.dim), dtype=np.float32)
        neg_vecs = self.embedder.encode(neg_probes) if neg_probes else np.zeros((0, self.embedder.dim), dtype=np.float32)

        idents: set[str] = set()
        for txt in pos_probes:
            idents.update(_special_identifiers(txt))
        if ls.rule:
            idents.update(_special_identifiers(ls.rule))

        subj_str = str(meta.get("entity_subject") or "").strip()
        ent_distinct, ent_all = (
            _extract_entity_tokens(subj_str, ls.applicable if ls.memory_type == "exact_fact" else ())
            if (subj_str or ls.memory_type == "exact_fact")
            else (frozenset(), frozenset())
        )

        entry = SemanticGateEntry(
            lesson_id=ls.lesson_id,
            content_hash=chash,
            memory_type=ls.memory_type,
            pos_vectors=pos_vecs,
            neg_vectors=neg_vecs,
            pos_probes=tuple(pos_probes),
            neg_probes=tuple(neg_probes),
            exact_identifiers=frozenset(idents),
            entity_tokens=ent_distinct,
            all_entity_tokens=ent_all,
            explicit_entity=bool(subj_str),
            pinned=bool(ls.pinned),
        )
        self._entries[ls.lesson_id] = entry
        return entry

    def get_entry(self, lesson_id: str) -> SemanticGateEntry | None:
        with self._lock:
            return self._entries.get(lesson_id)

    def _lexical_boost(
        self,
        q_low: str,
        q_toks: set[str],
        q_idents: set[str],
        entry: SemanticGateEntry,
    ) -> tuple[float, bool]:
        """Compute bounded hybrid exact-token boost + exact near-miss veto."""
        # Hard exact near-miss match veto
        for nm in entry.neg_probes:
            nm_toks = _content_tokens(nm)
            if len(nm_toks) >= 2 and nm_toks.issubset(q_toks):
                return 0.0, True

        # Direct lesson_id mention
        if len(entry.lesson_id) >= 4 and entry.lesson_id.lower() in q_low:
            return self.max_lexical_boost, False

        # High-specificity exact identifier hit (e.g. STM32H743, QUARTZ-7749, 0x4A)
        if q_idents and entry.exact_identifiers and (q_idents & entry.exact_identifiers):
            return self.max_lexical_boost, False

        # Entity-anchored lexical matching (100% sibling-free): distinctive proper-noun tokens
        # carry full weight while generic relation words alone cannot trigger wrong-entity hits.
        if entry.entity_tokens:
            q_ent_toks = _norm_entity_tokens(q_low) | q_toks
            ent_hits = entry.entity_tokens & q_ent_toks
            all_hits = entry.all_entity_tokens & q_ent_toks
            all_cov = len(all_hits) / float(max(len(entry.all_entity_tokens), 1))
            cov = len(ent_hits) / float(len(entry.entity_tokens))
            if entry.explicit_entity:
                # Explicit subject anchor: require full subject token coverage for lexical boost
                # so partial name collisions ("BBC One" vs "BBC Radio", "John Queen" vs "John Lennon")
                # cannot receive spurious lexical boosts.
                if all_cov >= 0.99:
                    return self.max_lexical_boost, False
                return 0.0, False
            if ent_hits:
                if cov >= 0.99 and all_cov >= 0.75:
                    return self.max_lexical_boost, False
                if cov >= 0.50:
                    return min(self.max_lexical_boost, (0.60 + 0.40 * cov) * self.max_lexical_boost), False

        best_overlap = 0.0
        for probe in entry.pos_probes:
            p_toks = _content_tokens(probe)
            if not p_toks:
                continue
            shared = q_toks & p_toks
            if not shared:
                continue
            ratio = len(shared) / float(len(p_toks))
            if len(shared) >= 2:
                best_overlap = max(best_overlap, min(1.0, 0.55 + 0.45 * ratio))
            elif len(p_toks) == 1:
                best_overlap = max(best_overlap, 0.90)
            elif ratio >= 0.45 and any(len(t) >= 4 for t in shared):
                best_overlap = max(best_overlap, 0.45 * ratio)

        return min(self.max_lexical_boost, best_overlap * self.max_lexical_boost), False

    def _score_entry(
        self,
        q_vec: np.ndarray,
        q_low: str,
        q_toks: set[str],
        q_idents: set[str],
        entry: SemanticGateEntry,
        threshold: float,
    ) -> SemanticRouteScore:
        if entry.pos_vectors.shape[0] > 0:
            sem_pos = float(np.max(entry.pos_vectors @ q_vec))
        else:
            sem_pos = 0.0

        if entry.neg_vectors.shape[0] > 0:
            sem_neg = float(np.max(entry.neg_vectors @ q_vec))
        else:
            sem_neg = 0.0

        lex_boost, exact_nm_veto = self._lexical_boost(q_low, q_toks, q_idents, entry)

        if exact_nm_veto:
            return SemanticRouteScore(
                lesson_id=entry.lesson_id,
                score=0.0,
                semantic_pos=sem_pos,
                semantic_neg=sem_neg,
                lexical_boost=0.0,
                threshold=threshold,
                fired=False,
                vetoed=True,
            )

        # Contrastive near-miss suppression: if query is meaningfully closer to
        # an explicit near-miss than to any positive trigger, penalize sharply.
        vetoed = False
        penalty = 0.0
        if entry.neg_vectors.shape[0] > 0 and sem_neg > (sem_pos - self.near_miss_margin) and sem_neg > 0.35:
            margin_deficit = max(0.0, sem_neg - sem_pos + self.near_miss_margin)
            penalty = self.near_miss_penalty * (margin_deficit + 0.20)
            if sem_neg > sem_pos + self.near_miss_margin:
                vetoed = True

        # Sibling-free entity-mismatch dampening for explicitly subject-anchored exact_facts:
        # prevents same-relation / different-subject bleed (e.g. "University of Paris" vs "University of Tokyo",
        # "BBC One" vs "BBC Radio Cymru", "John Queen" vs "John Lennon") without ever penalizing
        # answer-seeking queries like "What is my cat's name?" -> "Mochi".
        has_exact_ident = bool(q_idents and entry.exact_identifiers and (q_idents & entry.exact_identifiers))
        if (
            not vetoed
            and not has_exact_ident
            and entry.memory_type == "exact_fact"
            and entry.explicit_entity
            and entry.all_entity_tokens
        ):
            q_ent_toks = _norm_entity_tokens(q_low) | q_toks
            dist_hits = entry.entity_tokens & q_ent_toks
            all_hits = entry.all_entity_tokens & q_ent_toks
            all_cov = len(all_hits) / float(len(entry.all_entity_tokens))
            if not dist_hits and sem_pos < 0.92:
                penalty += 0.55
                lex_boost = 0.0
            elif all_cov < 0.99 and sem_pos < 0.90:
                miss_frac = 1.0 - all_cov
                penalty += 0.30 + 0.35 * miss_frac
                lex_boost = 0.0

        # For pure semantic matches, boost slightly with exact lexical cues,
        # unless contrastively vetoed.
        raw_score = sem_pos + (0.0 if vetoed else lex_boost) - penalty
        score = max(0.0, min(1.0, raw_score))
        fired = (not vetoed) and (score >= threshold)
        return SemanticRouteScore(
            lesson_id=entry.lesson_id,
            score=score,
            semantic_pos=sem_pos,
            semantic_neg=sem_neg,
            lexical_boost=(0.0 if vetoed else lex_boost),
            threshold=threshold,
            fired=fired,
            vetoed=vetoed,
        )

    def _effective_lesson_threshold(self, ls: StoredLesson) -> float:
        if ls.custom_threshold is not None:
            return float(ls.custom_threshold)
        if ls.memory_type == "exact_fact":
            return self.fact_threshold
        return self.behavior_threshold

    def route_lessons(
        self,
        user_text: str,
        candidates: Sequence[StoredLesson],
        *,
        include_pinned: bool = True,
        max_active: int | None = None,
    ) -> SemanticRouteResult:
        """Route non-skill memories (behaviors + exact_facts) for a turn."""
        t0 = time.perf_counter()
        if not candidates:
            return SemanticRouteResult(embedder_name=self.embedder.name, latency_ms=0.0)

        q_text = (user_text or "").strip()
        q_low = q_text.lower()
        q_toks = _content_tokens(q_text)
        q_idents = _special_identifiers(q_text)

        with self._lock:
            entries = [self._compile_entry(ls) for ls in candidates]

        if q_text:
            enc_q_fn = getattr(self.embedder, "encode_queries", None)
            q_vec = enc_q_fn([q_text])[0] if callable(enc_q_fn) else self.embedder.encode([q_text])[0]
        else:
            q_vec = np.zeros((self.embedder.dim,), dtype=np.float32)

        scores: dict[str, SemanticRouteScore] = {}
        pinned_hits: list[StoredLesson] = []
        dynamic_hits: list[tuple[float, float, float, StoredLesson]] = []

        for ls, entry in zip(candidates, entries):
            is_always_on = bool((ls.metadata or {}).get("always_on", False))
            if include_pinned and is_always_on:
                scores[ls.lesson_id] = SemanticRouteScore(
                    lesson_id=ls.lesson_id,
                    score=1.0,
                    semantic_pos=1.0,
                    semantic_neg=0.0,
                    lexical_boost=0.0,
                    threshold=0.0,
                    fired=True,
                    vetoed=False,
                )
                pinned_hits.append(ls)
                continue

            if not q_text:
                continue

            tau = self._effective_lesson_threshold(ls)
            sc = self._score_entry(q_vec, q_low, q_toks, q_idents, entry, tau)
            scores[ls.lesson_id] = sc
            if sc.fired:
                # Rank by unclamped (semantic_pos + lexical_boost) so high-scoring hits never tie at clamp 1.0!
                unclamped_rank = float(sc.semantic_pos) + float(sc.lexical_boost)
                dynamic_hits.append((sc.score, unclamped_rank, sc.semantic_pos, ls))

        dynamic_hits.sort(key=lambda item: (-item[1], -item[0], -item[2], item[3].lesson_id))
        cap = self.max_active_lessons if max_active is None else max(1, int(max_active))
        pinned_hits.sort(key=lambda ls: ls.lesson_id)
        matched = pinned_hits + [item[3] for item in dynamic_hits[:cap]]
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return SemanticRouteResult(
            matched=matched,
            scores=scores,
            embedder_name=self.embedder.name,
            latency_ms=elapsed_ms,
        )

    def __call__(
        self,
        user_text: str,
        candidates: Sequence[StoredLesson],
    ) -> list[StoredLesson]:
        """Drop-in ``router_fn`` callable for ``SinterOpenAIProxy``."""
        return self.route_lessons(user_text, candidates).matched

    def route_skills(
        self,
        user_text: str,
        skill_lessons: Sequence[StoredLesson],
        *,
        project_id: str = "global",
        session_id: str = "default",
        sensitivity: str | None = None,
    ) -> SkillRouteResult:
        """Semantic + explicit-alias + Schmitt-trigger hysteresis skill routing."""
        if not skill_lessons:
            return SkillRouteResult(
                full_skill_ids=[],
                maybe_skill_ids=[],
                latched_skill_ids=[],
                explicit_skill_ids=[],
                probs={},
                zones={},
                injected_text="",
                estimated_tokens=0,
            )

        sens = sensitivity if (sensitivity in SKILL_SENSITIVITY_PRESETS) else self.skill_sensitivity
        preset = SKILL_SENSITIVITY_PRESETS[sens]
        default_tau_high = float(preset["tau_high"])
        default_tau_maybe = float(preset["tau_maybe"])

        q_text = (user_text or "").strip()
        q_low = q_text.lower()
        q_toks = _content_tokens(q_text)
        q_idents = _special_identifiers(q_text)

        # Build SkillEntry map and compile semantic entries
        skill_map: dict[str, SkillEntry] = {}
        entry_map: dict[str, SemanticGateEntry] = {}
        with self._lock:
            for ls in skill_lessons:
                if ls.project_id not in ("global", project_id):
                    continue
                meta = ls.metadata or {}
                se = SkillEntry(
                    skill_id=ls.lesson_id,
                    name=str(meta.get("name") or ls.lesson_id),
                    description=str(meta.get("description") or ""),
                    body=ls.rule,
                    triggers=list(ls.applicable),
                    near_misses=list(ls.near_miss),
                    project_id=ls.project_id,
                    explicit_aliases=[str(x) for x in (meta.get("explicit_aliases") or meta.get("aliases") or [])],
                    tau_high=(
                        ls.custom_threshold
                        if ls.custom_threshold is not None
                        else (None if meta.get("tau_high") is None else float(meta["tau_high"]))
                    ),
                    tau_maybe=(None if meta.get("tau_maybe") is None else float(meta["tau_maybe"])),
                    pinned=bool(ls.pinned),
                )
                skill_map[se.skill_id] = se
                entry_map[se.skill_id] = self._compile_entry(ls)

        if not skill_map:
            return SkillRouteResult(
                full_skill_ids=[],
                maybe_skill_ids=[],
                latched_skill_ids=[],
                explicit_skill_ids=[],
                probs={},
                zones={},
                injected_text="",
                estimated_tokens=0,
            )

        if q_text:
            enc_q_fn = getattr(self.embedder, "encode_queries", None)
            q_vec = enc_q_fn([q_text])[0] if callable(enc_q_fn) else self.embedder.encode([q_text])[0]
        else:
            q_vec = np.zeros((self.embedder.dim,), dtype=np.float32)

        # Explicit /skill-id or @skill-id escape hatch
        explicit_tokens = {m.group(1).lower() for m in _EXPLICIT_CMD_RE.finditer(q_text)}
        explicit_hits: list[str] = []
        for sid, se in skill_map.items():
            alias_set = {sid.lower(), *(a.lower().lstrip("/@") for a in se.explicit_aliases)}
            if explicit_tokens & alias_set:
                explicit_hits.append(sid)

        probs: dict[str, float] = {}
        full_candidates: list[tuple[float, str]] = []
        maybe_candidates: list[tuple[float, str]] = []

        for sid, se in skill_map.items():
            tau_h = se.tau_high if se.tau_high is not None else default_tau_high
            tau_m = se.tau_maybe if se.tau_maybe is not None else min(default_tau_maybe, max(0.10, tau_h - 0.14))
            is_always_on = bool((se.metadata or {}).get("always_on", False))

            if sid in explicit_hits or is_always_on:
                probs[sid] = 1.0
                full_candidates.append((1.0, sid))
                continue

            if not q_text:
                probs[sid] = 0.0
                continue

            sc = self._score_entry(q_vec, q_low, q_toks, q_idents, entry_map[sid], tau_h)
            probs[sid] = sc.score
            if not sc.vetoed:
                if sc.score >= tau_h:
                    full_candidates.append((sc.score, sid))
                elif sc.score >= tau_m:
                    maybe_candidates.append((sc.score, sid))

        # Schmitt-trigger multi-turn hysteresis
        is_topic_reset = any(cue in q_low for cue in _TOPIC_RESET_CUES)
        is_continuation = any(cue in q_low for cue in _CONTINUATION_CUES)
        has_new_fresh_winner = any(sid not in self._session_active_skills.get(session_id, {}) for _, sid in full_candidates)

        latched_ids: list[str] = []
        with self._lock:
            sess_state = self._session_active_skills.setdefault(session_id, {})
            if is_topic_reset or (has_new_fresh_winner and not is_continuation):
                sess_state.clear()
            else:
                next_state: dict[str, int] = {}
                full_id_set = {sid for _, sid in full_candidates}
                for prev_sid, rem in sess_state.items():
                    if prev_sid not in skill_map or prev_sid in full_id_set:
                        continue
                    se = skill_map[prev_sid]
                    tau_h = se.tau_high if se.tau_high is not None else default_tau_high
                    tau_keep = max(0.12, tau_h - 0.16)
                    if rem > 0 and (is_continuation or probs.get(prev_sid, 0.0) >= tau_keep):
                        latched_ids.append(prev_sid)
                        full_candidates.append((max(probs.get(prev_sid, 0.0), tau_keep), prev_sid))
                        next_state[prev_sid] = rem - 1
                sess_state.clear()
                sess_state.update(next_state)

        # Deduplicate + Top-K + token budget
        full_candidates.sort(key=lambda pair: (-pair[0], pair[1]))
        maybe_candidates.sort(key=lambda pair: (-pair[0], pair[1]))

        selected_full: list[str] = []
        used_tokens = 0
        for _, sid in full_candidates:
            if sid in selected_full:
                continue
            se = skill_map[sid]
            cost = _approx_tokens(se.body) + 16
            if selected_full and (len(selected_full) >= self.max_active_skills or used_tokens + cost > self.skill_token_budget):
                continue
            selected_full.append(sid)
            used_tokens += cost

        selected_maybe: list[str] = []
        for _, sid in maybe_candidates:
            if sid in selected_full or sid in selected_maybe:
                continue
            if len(selected_maybe) >= self.max_active_skills:
                break
            selected_maybe.append(sid)

        # Update session latches for freshly triggered full skills
        with self._lock:
            sess_state = self._session_active_skills.setdefault(session_id, {})
            for sid in selected_full:
                if sid not in latched_ids:
                    sess_state[sid] = self.grace_turns

        # Format injected text block
        sections: list[str] = []
        for sid in selected_full:
            se = skill_map[sid]
            header = f"[Active Skill: {se.name} ({se.skill_id})]"
            sections.append(f"{header}\n{se.body.strip()}")
        if selected_maybe:
            lines = ["[Available Skills — invoke with /<skill-id> if needed]"]
            for sid in selected_maybe:
                se = skill_map[sid]
                desc = se.description or se.name
                lines.append(f"- /{se.skill_id}: {desc}")
            sections.append("\n".join(lines))

        zones: dict[str, str] = {}
        full_set = set(selected_full)
        maybe_set = set(selected_maybe)
        for sid in skill_map:
            if sid in full_set:
                zones[sid] = "full"
            elif sid in maybe_set:
                zones[sid] = "maybe"
            else:
                zones[sid] = "off"

        injected_text = "\n\n".join(sections)
        return SkillRouteResult(
            full_skill_ids=selected_full,
            maybe_skill_ids=selected_maybe,
            latched_skill_ids=latched_ids,
            explicit_skill_ids=explicit_hits,
            probs=probs,
            zones=zones,
            injected_text=injected_text,
            estimated_tokens=_approx_tokens(injected_text) if injected_text else 0,
        )
