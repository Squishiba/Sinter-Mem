# SPDX-License-Identifier: Apache-2.0
"""O(1) Hard-Capped Memory Engram Table for Sinter Continuous Memory.

Inspired by hash-indexed N-gram Engram tables, adapted for zero-training,
model-agnostic external memory on CPU:

1. **Multi-Order Deterministic N-Gram Hashing (1-gram, 2-gram, entity 3-gram):**
   Hashes exact stemmed unigrams, adjacent bigrams, and entity/identifier trigrams
   (proper nouns, dates, ports, IPs, codenames) into a hard-capped slot table
   (`max_slots`, default 8,192 -> ~2 MB ceiling) backed by a compact Bloom filter
   for sub-millisecond O(1) lookup and instant idle-turn short-circuiting.
2. **Diversity-Aware Entity Memory (Zero-LLM Profile Alternative):**
   Each Engram slot stores up to ``max_anchors_per_slot`` anchor pointers spread
   across distinct conversation threads/sessions so recurring entities (people,
   projects, hosts) naturally maintain a compact, self-updating cross-session
   footprint with zero LLM calls and zero prompt bloat.
3. **O(1) Co-Occurrence Bridge Edges (Zero-Embedder Multi-Hop):**
   Each slot maintains a capped top-K map of its highest-salience co-occurring
   n-grams (``co_ngrams``), enabling instant O(1) 2-hop associative bridging
   (Entity A -> Co-occurring Bridge B -> Target Anchor C) without scanning the
   full memory corpus or running an extra embedding pass.
4. **Smooth Continuous Heat Dynamics:**
   Slots decay smoothly on ``step_time_decay()``, reheat on recall, stay pinned
   when backed by pinned anchors, and evict only the coldest non-pinned slots
   if ``max_slots`` is ever exceeded.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import math
import re
from typing import Any, Iterable

_ENGRAM_TOK_RE = re.compile(r"[a-z0-9]+")
_ENGRAM_STOPWORDS: frozenset[str] = frozenset({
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


def _engram_stem(tok: str) -> str:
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

_RAW_WORD_RE = re.compile(r"[A-Za-z0-9]+(?:[-_.][A-Za-z0-9]+)*")
_NON_ENTITY_LEADERS: frozenset[str] = frozenset({
    "i", "we", "you", "he", "she", "they", "it", "the", "a", "an", "this",
    "that", "these", "those", "here", "there", "what", "when", "where", "who",
    "why", "how", "which", "yes", "no", "ok", "okay", "hey", "hi", "hello",
    "thanks", "thank", "sure", "well", "just", "also", "then", "now", "so",
    "but", "and", "or", "if", "my", "our", "your", "his", "her", "their",
    "user", "assistant", "earlier", "exchange", "tools", "remember", "noted",
})


def _hash64(key: str) -> int:
    """Deterministic 64-bit BLAKE2b digest (stable across processes & PYTHONHASHSEED)."""
    return int.from_bytes(hashlib.blake2b(key.encode("utf-8"), digest_size=8).digest(), "little")


def _bloom_hashes(key: str, num_bits: int) -> tuple[int, int]:
    """Two independent deterministic Bloom bit indices from a single BLAKE2b call."""
    dig = hashlib.blake2b(key.encode("utf-8"), digest_size=8).digest()
    h1 = int.from_bytes(dig[:4], "little") % num_bits
    h2 = int.from_bytes(dig[4:], "little") % num_bits
    return h1, h2


def extract_engram_ngrams(
    text: str,
    *,
    include_trigrams: bool = True,
    max_ngrams: int = 96,
) -> list[tuple[str, int, bool]]:
    """Extract canonical ``(ngram_key, order, is_entity)`` tuples from text.

    - Order 1: stemmed content unigrams (preserving identifiers, numbers, and proper nouns).
    - Order 2: adjacent content-token bigrams (huge precision boost for phrases & dates).
    - Order 3: adjacent content-token trigrams when at least one token is entity/numeric.
    """
    raw = (text or "").strip()
    if not raw:
        return []

    # Parse surface words with sentence-start awareness so mid-sentence capitalized
    # proper nouns and alphanumeric identifiers (e.g. V620, 8742, m-live-3) get entity flags.
    tokens: list[tuple[str, bool]] = []
    # Split roughly on sentence punctuation so we know if a capitalized word starts a sentence
    parts = re.split(r"([.!?\n|]+)", raw)
    for seg in parts:
        if not seg or re.fullmatch(r"[.!?\n|]+", seg):
            continue
        words = _RAW_WORD_RE.findall(seg)
        for pos, w in enumerate(words):
            wl = w.lower()
            has_digit = any(c.isdigit() for c in w)
            has_sep = ("-" in w) or ("_" in w) or ("." in w)
            is_camel_or_upper = (
                (len(w) >= 2 and w.isupper() and w.isalpha())
                or any(c.isupper() for c in w[1:])
            )
            is_mid_cap = (pos > 0 and w[0].isupper() and wl not in _NON_ENTITY_LEADERS)
            is_lead_proper = (
                pos == 0
                and len(w) >= 3
                and w[0].isupper()
                and wl not in _NON_ENTITY_LEADERS
                and wl not in _ENGRAM_STOPWORDS
            )
            is_ent = bool(has_digit or has_sep or is_camel_or_upper or is_mid_cap or is_lead_proper)

            # Emit exact composite identifier token (e.g. "m-live-3", "16.4") AND sub-tokens
            sub_parts = _ENGRAM_TOK_RE.findall(wl)
            if has_sep and len(wl) >= 3:
                tokens.append((wl, True))
                continue
            for sp in sub_parts:
                if len(sp) < 2 and not sp.isdigit():
                    continue
                if sp in _ENGRAM_STOPWORDS and not has_digit:
                    continue
                st = sp if sp.isdigit() else _engram_stem(sp)
                if len(st) < 2 and not st.isdigit():
                    continue
                tokens.append((st, is_ent))

    if not tokens:
        return []

    seen: dict[str, tuple[int, bool]] = {}
    ordered_keys: list[str] = []

    def _add(k: str, order: int, ent: bool) -> None:
        if k in seen:
            old_o, old_e = seen[k]
            seen[k] = (old_o, old_e or ent)
        else:
            seen[k] = (order, ent)
            ordered_keys.append(k)

    # Order 1: unigrams
    for tok, ent in tokens:
        _add(tok, 1, ent)

    # Order 2: adjacent bigrams
    for i in range(len(tokens) - 1):
        t1, e1 = tokens[i]
        t2, e2 = tokens[i + 1]
        if t1 == t2:
            continue
        _add(f"{t1} {t2}", 2, e1 or e2)

    # Order 3: entity/identifier trigrams only (keeps slot budget razor-sharp)
    if include_trigrams and len(tokens) >= 3:
        for i in range(len(tokens) - 2):
            t1, e1 = tokens[i]
            t2, e2 = tokens[i + 1]
            t3, e3 = tokens[i + 2]
            if not (e1 or e2 or e3):
                continue
            if t1 == t2 or t2 == t3:
                continue
            _add(f"{t1} {t2} {t3}", 3, True)

    out = [(k, seen[k][0], seen[k][1]) for k in ordered_keys]
    if len(out) > max_ngrams:
        # Prioritize entities & higher-order phrases when truncating very long turns
        out.sort(key=lambda x: (1 if x[2] else 0, x[1]), reverse=True)
        out = out[:max_ngrams]
    return out


@dataclass
class EngramConfig:
    """Hard-capped hyperparameters for ``MemoryEngramTable``."""

    max_slots: int = 8192
    bloom_bits: int = 65536  # 8 KiB bitset for O(1) negative check
    max_anchors_per_slot: int = 16
    max_co_edges: int = 16
    heat_decay: float = 0.985
    heat_floor: float = 0.02
    reheat_boost: float = 0.25
    include_trigrams: bool = True

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class MemoryEngramTable:
    """Fixed-budget O(1) N-Gram Engram Table with diversity-aware entity slots & co-occurrence bridges."""

    def __init__(self, cfg: EngramConfig | None = None) -> None:
        self.cfg = cfg or EngramConfig()
        self.total_docs: int = 0
        # slot_key -> dict(order, is_entity, heat, pinned, doc_freq, anchors, co_ngrams)
        self.slots: dict[str, dict[str, Any]] = {}
        # anchor_id -> set of slot keys currently referencing this anchor (for clean supersede/forget)
        self._anchor_keys: dict[str, list[str]] = {}
        # Compact Bloom filter bitarray for O(1) negative checks
        self._bloom = bytearray((max(1024, int(self.cfg.bloom_bits)) + 7) // 8)
        self._bloom_bits = len(self._bloom) * 8

    def _bloom_add(self, key: str) -> None:
        b1, b2 = _bloom_hashes(key, self._bloom_bits)
        self._bloom[b1 >> 3] |= 1 << (b1 & 7)
        self._bloom[b2 >> 3] |= 1 << (b2 & 7)

    def _bloom_maybe_contains(self, key: str) -> bool:
        b1, b2 = _bloom_hashes(key, self._bloom_bits)
        return bool(
            (self._bloom[b1 >> 3] & (1 << (b1 & 7)))
            and (self._bloom[b2 >> 3] & (1 << (b2 & 7)))
        )

    def _rebuild_bloom(self) -> None:
        self._bloom = bytearray(len(self._bloom))
        for k in self.slots:
            self._bloom_add(k)

    @staticmethod
    def _thread_key(turn: int, meta: dict[str, Any] | None) -> str:
        m = meta if isinstance(meta, dict) else {}
        s = m.get("session_id") or m.get("sess")
        if s:
            return f"s:{s}"
        sc = m.get("scope")
        if sc:
            return f"{sc}:{int(turn) // 4}"
        return f"t:{int(turn) // 4}"

    def _idf(self, key: str, slot: dict[str, Any] | None = None) -> float:
        s = slot if slot is not None else self.slots.get(key)
        df = int(s["doc_freq"]) if s is not None else 0
        n = max(1, int(self.total_docs))
        return math.log(1.0 + (n - df + 0.5) / (df + 0.5))

    def _order_weight(self, order: int, is_entity: bool) -> float:
        base = 1.0 if order == 1 else (1.55 if order == 2 else 1.85)
        return base * (1.28 if is_entity else 1.0)

    def write(
        self,
        anchor_id: str,
        text: str,
        *,
        turn: int = 0,
        heat: float = 1.0,
        pinned: bool = False,
        meta: dict[str, Any] | None = None,
    ) -> int:
        """Index (or re-index on supersession) one memory anchor into the Engram table in O(|ngrams|)."""
        aid = str(anchor_id)
        if aid in self._anchor_keys:
            self.remove_anchor(aid)

        ngrams = extract_engram_ngrams(text, include_trigrams=self.cfg.include_trigrams)
        if not ngrams:
            return 0

        self.total_docs += 1
        tkey = self._thread_key(turn, meta)
        eff_heat = 1.0 if pinned else float(min(1.0, max(self.cfg.heat_floor, heat)))
        stored_keys: list[str] = []

        # 1. Insert/update slots & diversity-aware anchor lists
        for key, order, is_ent in ngrams:
            slot = self.slots.get(key)
            if slot is None:
                slot = {
                    "order": int(order),
                    "is_entity": bool(is_ent),
                    "heat": eff_heat,
                    "pinned": bool(pinned),
                    "doc_freq": 0,
                    "anchors": [],  # list of [anchor_id, strength, thread_key, turn]
                    "co_ngrams": {},  # other_key -> co-occurrence weight
                }
                self.slots[key] = slot
                self._bloom_add(key)
            else:
                if is_ent:
                    slot["is_entity"] = True
                if pinned:
                    slot["pinned"] = True
                    slot["heat"] = 1.0
                else:
                    slot["heat"] = max(float(slot["heat"]), eff_heat)

            slot["doc_freq"] = int(slot["doc_freq"]) + 1
            strength = round(eff_heat * self._order_weight(order, is_ent), 4)
            anc_list: list[list[Any]] = slot["anchors"]
            anc_list.append([aid, strength, tkey, int(turn)])
            if len(anc_list) > int(self.cfg.max_anchors_per_slot):
                self._trim_slot_anchors_diverse(anc_list, int(self.cfg.max_anchors_per_slot))
            stored_keys.append(key)

        # 2. Update O(1) co-occurrence bridge edges between the top salient n-grams of this turn
        #    Prefer entities + rare unigrams/bigrams so bridge edges connect meaningful concepts!
        salient = sorted(
            ngrams,
            key=lambda x: (
                (1.35 if x[2] else 1.0) * (1.2 if x[1] == 2 else 1.0) * self._idf(x[0]),
                len(x[0]),
            ),
            reverse=True,
        )[:12]
        salient_keys = [x[0] for x in salient]
        max_edges = int(self.cfg.max_co_edges)
        for i, k_a in enumerate(salient_keys):
            slot_a = self.slots.get(k_a)
            if slot_a is None:
                continue
            co_map: dict[str, float] = slot_a["co_ngrams"]
            for j, k_b in enumerate(salient_keys):
                if i == j:
                    continue
                # Skip trivial substring overlap (e.g. "zephyr" <-> "zephyr kestrel")
                if k_a in k_b or k_b in k_a:
                    continue
                slot_b = self.slots.get(k_b)
                if slot_b is None:
                    continue
                edge_boost = (1.3 if slot_b["is_entity"] else 1.0) * (1.2 if slot_b["order"] >= 2 else 1.0)
                co_map[k_b] = round(min(20.0, float(co_map.get(k_b, 0.0)) + edge_boost), 4)
            if len(co_map) > max_edges:
                top_edges = sorted(
                    co_map.items(),
                    key=lambda kv: kv[1] * self._idf(kv[0]),
                    reverse=True,
                )[:max_edges]
                slot_a["co_ngrams"] = dict(top_edges)

        self._anchor_keys[aid] = stored_keys
        self._evict_if_over_cap()
        return len(stored_keys)

    @staticmethod
    def _trim_slot_anchors_diverse(anc_list: list[list[Any]], cap: int) -> None:
        """Keep up to ``cap`` anchors per slot while maximizing cross-session / cross-thread diversity."""
        if len(anc_list) <= cap:
            return
        # First pass: keep the single strongest/newest anchor per distinct thread_key
        by_thread: dict[str, list[list[Any]]] = {}
        for row in anc_list:
            by_thread.setdefault(str(row[2]), []).append(row)
        for rows in by_thread.values():
            rows.sort(key=lambda r: (float(r[1]), int(r[3])), reverse=True)

        kept: list[list[Any]] = []
        leftovers: list[list[Any]] = []
        # Sort threads by their best anchor score/recency
        ordered_threads = sorted(
            by_thread.values(),
            key=lambda rows: (float(rows[0][1]), int(rows[0][3])),
            reverse=True,
        )
        for rows in ordered_threads:
            kept.append(rows[0])
            if len(rows) > 1:
                leftovers.extend(rows[1:])
        if len(kept) > cap:
            kept = kept[:cap]
        elif len(kept) < cap and leftovers:
            leftovers.sort(key=lambda r: (float(r[1]), int(r[3])), reverse=True)
            kept.extend(leftovers[: cap - len(kept)])
        anc_list[:] = kept

    def _evict_if_over_cap(self, *, force: bool = False) -> None:
        cap = int(self.cfg.max_slots)
        # Hysteresis batch eviction: trigger at 1.15x cap and trim to 0.90x cap so
        # Bloom rebuilds stay amortized O(1) even at 10,000+ writes!
        trigger = cap if force else int(cap * 1.15)
        if len(self.slots) <= trigger:
            return
        target = cap if force else max(1, int(cap * 0.90))
        overflow = len(self.slots) - target
        victims = [
            (float(s["heat"]) * math.log(1.5 + int(s["doc_freq"])), k)
            for k, s in self.slots.items()
            if not s.get("pinned", False)
        ]
        victims.sort(key=lambda x: x[0])
        removed = 0
        for _, k in victims[:overflow]:
            self.slots.pop(k, None)
            removed += 1
        if removed > 0:
            self._rebuild_bloom()

    def remove_anchor(self, anchor_id: str) -> bool:
        """Remove an anchor cleanly from all its Engram slots."""
        aid = str(anchor_id)
        keys = self._anchor_keys.pop(aid, None)
        if keys is None:
            return False
        self.total_docs = max(0, self.total_docs - 1)
        removed_slots = False
        for k in keys:
            slot = self.slots.get(k)
            if slot is None:
                continue
            slot["anchors"] = [r for r in slot["anchors"] if str(r[0]) != aid]
            slot["doc_freq"] = max(0, int(slot["doc_freq"]) - 1)
            if not slot["anchors"]:
                self.slots.pop(k, None)
                removed_slots = True
        if removed_slots:
            self._rebuild_bloom()
        return True

    def step_time_decay(self) -> None:
        """Smoothly decay heat on all non-pinned Engram slots."""
        dec = float(self.cfg.heat_decay)
        fl = float(self.cfg.heat_floor)
        for slot in self.slots.values():
            if slot.get("pinned", False):
                slot["heat"] = 1.0
            else:
                slot["heat"] = max(fl, float(slot["heat"]) * dec)

    def reheat_anchor(self, anchor_id: str, *, pinned: bool = False) -> None:
        """Reheat Engram slots associated with a recalled anchor."""
        aid = str(anchor_id)
        boost = float(self.cfg.reheat_boost)
        for k in self._anchor_keys.get(aid, ()):
            slot = self.slots.get(k)
            if slot is None:
                continue
            if pinned or slot.get("pinned", False):
                slot["pinned"] = True
                slot["heat"] = 1.0
            else:
                slot["heat"] = min(1.0, float(slot["heat"]) + boost)

    def has_any_hit(self, query: str) -> bool:
        """Sub-millisecond O(|query_ngrams|) Bloom + slot check for fast idle-turn gating."""
        if not self.slots or not query:
            return False
        for key, _, _ in extract_engram_ngrams(query, include_trigrams=self.cfg.include_trigrams):
            if self._bloom_maybe_contains(key) and key in self.slots:
                return True
        return False

    def lookup(
        self,
        query: str,
        *,
        top_k: int = 20,
        use_heat_weighting: bool = True,
        include_co_bridges: bool = True,
        max_bridge_hops: int = 8,
        bridge_decay: float = 0.52,
    ) -> dict[str, Any]:
        """O(1)-per-ngram lookup returning direct anchor scores + O(1) co-occurrence bridge candidates.

        Returns:
            ``{
                "direct_scores": {anchor_id: normalized_score_in_0_1},
                "bridge_scores": {anchor_id: score},
                "matched_slots": [key, ...],
                "bridge_terms": [key, ...],
                "entity_profile_anchors": [anchor_id, ...],
            }``
        """
        if not self.slots or not query or top_k <= 0:
            return {
                "direct_scores": {},
                "bridge_scores": {},
                "matched_slots": [],
                "bridge_terms": [],
                "entity_profile_anchors": [],
            }

        q_ngrams = extract_engram_ngrams(query, include_trigrams=self.cfg.include_trigrams)
        if not q_ngrams:
            return {
                "direct_scores": {},
                "bridge_scores": {},
                "matched_slots": [],
                "bridge_terms": [],
                "entity_profile_anchors": [],
            }

        matched_slots: list[tuple[str, int, bool, float, dict[str, Any]]] = []
        max_possible_w = 0.0
        q_key_set = {k for k, _, _ in q_ngrams}

        for key, order, q_ent in q_ngrams:
            if not self._bloom_maybe_contains(key):
                continue
            slot = self.slots.get(key)
            if slot is None:
                continue
            idf = self._idf(key, slot)
            w = idf * self._order_weight(order, bool(q_ent or slot["is_entity"]))
            if use_heat_weighting:
                h = 1.0 if slot.get("pinned", False) else float(slot.get("heat", 1.0))
                w *= 0.65 + 0.35 * min(1.0, max(0.0, h))
            max_possible_w += w
            matched_slots.append((key, order, bool(q_ent or slot["is_entity"]), w, slot))

        if not matched_slots or max_possible_w <= 1e-9:
            return {
                "direct_scores": {},
                "bridge_scores": {},
                "matched_slots": [],
                "bridge_terms": [],
                "entity_profile_anchors": [],
            }

        # 1. Direct Engram accumulation: O(sum |slot.anchors|), strictly capped at max_anchors_per_slot!
        raw_direct: dict[str, float] = {}
        for _, _, _, w, slot in matched_slots:
            for row in slot["anchors"]:
                aid = str(row[0])
                raw_direct[aid] = raw_direct.get(aid, 0.0) + w

        direct_scores = {
            aid: round(min(1.0, sc / max_possible_w), 4)
            for aid, sc in sorted(raw_direct.items(), key=lambda kv: kv[1], reverse=True)[: max(top_k * 2, 24)]
        }

        # 2. Diversity-aware Entity Profile recall: for the top matched entity slots,
        #    collect anchors spread across distinct threads/sessions (fixes vibe & list queries!).
        entity_profile_anchors: list[str] = []
        seen_ent_aids: set[str] = set()
        ent_slots = sorted(
            [m for m in matched_slots if m[2]],
            key=lambda m: m[3],
            reverse=True,
        )[:3]
        for _, _, _, _, slot in ent_slots:
            seen_threads: set[str] = set()
            for row in slot["anchors"]:
                aid = str(row[0])
                tkey = str(row[2])
                if tkey not in seen_threads and aid not in seen_ent_aids:
                    seen_threads.add(tkey)
                    seen_ent_aids.add(aid)
                    entity_profile_anchors.append(aid)
                if len(entity_profile_anchors) >= 8:
                    break
            if len(entity_profile_anchors) >= 8:
                break

        # 3. O(1) Co-Occurrence Bridge Expansion (zero extra embedding calls!):
        #    Follow top weighted co_ngrams from matched high-IDF slots to pull 2-hop target anchors!
        bridge_scores: dict[str, float] = {}
        bridge_terms: list[str] = []
        if include_co_bridges and max_bridge_hops > 0:
            bridge_acc: dict[str, float] = {}
            top_seed_slots = sorted(matched_slots, key=lambda m: m[3], reverse=True)[:6]
            for _, _, _, sw, slot in top_seed_slots:
                co_map: dict[str, float] = slot.get("co_ngrams") or {}
                for co_key, co_w in co_map.items():
                    if co_key in q_key_set:
                        continue
                    co_slot = self.slots.get(co_key)
                    if co_slot is None:
                        continue
                    score_b = sw * math.log(1.0 + float(co_w)) * self._idf(co_key, co_slot)
                    if co_slot.get("is_entity"):
                        score_b *= 1.25
                    bridge_acc[co_key] = bridge_acc.get(co_key, 0.0) + score_b

            top_bridges = sorted(bridge_acc.items(), key=lambda kv: kv[1], reverse=True)[: int(max_bridge_hops)]
            bridge_terms = [bk for bk, _ in top_bridges]
            if top_bridges:
                max_bw = max(bw for _, bw in top_bridges)
                raw_bridge: dict[str, float] = {}
                for bk, bw in top_bridges:
                    bslot = self.slots.get(bk)
                    if bslot is None:
                        continue
                    norm_bw = (bw / max(max_bw, 1e-6)) * float(bridge_decay)
                    for row in bslot["anchors"]:
                        aid = str(row[0])
                        if aid not in direct_scores:
                            raw_bridge[aid] = raw_bridge.get(aid, 0.0) + norm_bw
                bridge_scores = {
                    aid: round(min(0.95, sc), 4)
                    for aid, sc in sorted(raw_bridge.items(), key=lambda kv: kv[1], reverse=True)[:top_k]
                }

        return {
            "direct_scores": direct_scores,
            "bridge_scores": bridge_scores,
            "matched_slots": [m[0] for m in matched_slots],
            "bridge_terms": bridge_terms,
            "entity_profile_anchors": entity_profile_anchors,
        }

    def bridge_terms_for_anchors(
        self,
        anchor_ids: Iterable[str],
        query: str,
        *,
        top_k: int = 8,
    ) -> list[tuple[str, float]]:
        """O(1) lookup of top co-occurring bridge n-grams from given seed anchors (no corpus scan!)."""
        q_keys = {k for k, _, _ in extract_engram_ngrams(query, include_trigrams=False)}
        acc: dict[str, float] = {}
        for aid in anchor_ids:
            for k in self._anchor_keys.get(str(aid), ()):
                if k in q_keys:
                    continue
                slot = self.slots.get(k)
                if slot is None:
                    continue
                w = self._idf(k, slot) * self._order_weight(int(slot["order"]), bool(slot["is_entity"]))
                acc[k] = max(acc.get(k, 0.0), w)
        return sorted(acc.items(), key=lambda kv: kv[1], reverse=True)[: max(1, int(top_k))]

    def status_summary(self) -> dict[str, Any]:
        ent_n = sum(1 for s in self.slots.values() if s.get("is_entity"))
        bigram_n = sum(1 for s in self.slots.values() if int(s.get("order", 1)) >= 2)
        return {
            "num_slots": len(self.slots),
            "max_slots": int(self.cfg.max_slots),
            "entity_slots": ent_n,
            "phrase_slots": bigram_n,
            "indexed_docs": int(self.total_docs),
        }

    def export_state(self) -> dict[str, Any]:
        """Serialize into compact JSON/torch-checkpoint-safe dict (enforcing hard slot cap)."""
        self._evict_if_over_cap(force=True)
        return {
            "cfg": self.cfg.to_dict(),
            "total_docs": int(self.total_docs),
            "slots": self.slots,
            "anchor_keys": self._anchor_keys,
        }

    @classmethod
    def from_state(cls, state: dict[str, Any]) -> "MemoryEngramTable":
        cfg_d = state.get("cfg") or {}
        valid = {k: v for k, v in cfg_d.items() if k in EngramConfig.__dataclass_fields__}
        tbl = cls(EngramConfig(**valid))
        tbl.total_docs = int(state.get("total_docs", 0))
        tbl.slots = dict(state.get("slots") or {})
        tbl._anchor_keys = {str(k): list(v) for k, v in (state.get("anchor_keys") or {}).items()}
        tbl._rebuild_bloom()
        return tbl

    def rebuild_from_anchors(self, anchors: Iterable[dict[str, Any]]) -> None:
        """Losslessly rebuild the Engram table from existing ``pad.exact_anchors`` (auto-migration!)."""
        self.slots.clear()
        self._anchor_keys.clear()
        self.total_docs = 0
        self._bloom = bytearray(len(self._bloom))
        for anc in anchors:
            aid = str(anc.get("anchor_id") or "")
            txt = str(anc.get("text") or "")
            if not aid or not txt:
                continue
            self.write(
                aid,
                txt,
                turn=int(anc.get("turn", 0)),
                heat=float(anc.get("heat", 1.0)),
                pinned=bool(anc.get("pinned", False)),
                meta=anc.get("meta") if isinstance(anc.get("meta"), dict) else None,
            )
