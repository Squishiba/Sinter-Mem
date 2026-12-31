# SPDX-License-Identifier: Apache-2.0
"""Drop-in OpenAI-compatible HTTP proxy backed by Sinter ``SQLiteLessonStore``.

Zero external dependencies (Python stdlib ``http.server`` + ``urllib.request``).
Runs in WAL mode alongside ``sinter-ui --db sinter.db``.

Usage:
  sinter-proxy --upstream http://127.0.0.1:8000 --db sinter.db --port 8770
"""

from __future__ import annotations

import argparse
from collections import OrderedDict
from dataclasses import dataclass
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
import os
import pathlib
import re
import shutil
import tempfile
import threading
import time
from typing import Any, Callable, Sequence
import urllib.error
import urllib.request

from .auto_mint import build_distill_prompt, make_openai_distill_fn, parse_distill_response
from .continuous_session import (
    ContinuousModeController,
    format_continuous_wire_response,
    parse_continuous_command,
)
from .lifecycle import MemoryLifecycleManager
from .semantic_router import (
    HashNgramEmbedder,
    SemanticSidecarRouter,
    build_default_embedder,
    build_optional_reranker,
)
from .skills import SKILL_SENSITIVITY_PRESETS, SkillEntry, SkillRouter
from .state_snapshot import fingerprint_from_model_name
from .store import SQLiteLessonStore, StoredLesson

_WORD_RE = re.compile(r"[a-z0-9_]+")
_MATCH_STOPWORDS: frozenset[str] = frozenset({
    "a", "an", "the", "is", "are", "was", "were", "be", "been", "being",
    "to", "of", "in", "on", "for", "with", "and", "or", "not", "no",
    "my", "your", "our", "their", "user", "users", "s", "me", "you", "we",
    "what", "how", "when", "where", "who", "why", "which",
    "do", "does", "did", "can", "could", "should", "would", "will", "shall",
    "please", "tell", "about", "explain", "describe", "show", "give", "make",
    "write", "help", "want", "need", "use", "using", "used",
    "always", "never", "must", "this", "that", "these", "those", "it", "its",
    "from", "by", "at", "as", "into", "if", "then", "else", "only", "just",
    "have", "has", "had", "named", "called", "first", "very", "also", "some",
    "any", "all", "new", "old", "get", "set", "add", "put",
})


def _stem_token(tok: str) -> str:
    if len(tok) > 4 and tok.endswith("s") and not tok.endswith("ss"):
        return tok[:-1]
    return tok


def _content_tokens(text: str) -> set[str]:
    return {
        _stem_token(t)
        for t in _WORD_RE.findall(text.lower())
        if len(t) >= 2 and t not in _MATCH_STOPWORDS
    }


def default_keyword_router(
    user_text: str,
    candidates: Sequence[StoredLesson],
) -> list[StoredLesson]:
    """Lightweight deterministic keyword/phrase matcher for proxy-level routing.

    Callers with mid-layer hidden-state access can supply a custom ``router_fn``
    backed by ``LayerHiddenRelevanceGate`` (~30 us) instead.
    """
    q_toks = _content_tokens(user_text)
    if not q_toks or not candidates:
        return []
    q_low = user_text.lower()
    hits: list[tuple[float, StoredLesson]] = []
    for ls in candidates:
        if ls.lesson_id.lower() in q_low and len(ls.lesson_id) >= 4:
            hits.append((10.0, ls))
            continue
        best_score = 0.0
        probes: list[str] = list(ls.applicable) if ls.applicable else []
        if ls.rule:
            probes.append(ls.rule)
        # Skip if user query strongly overlaps an explicit near-miss string.
        near_miss_veto = False
        for nm in ls.near_miss:
            nm_toks = _content_tokens(nm)
            if len(nm_toks) >= 2 and len(q_toks & nm_toks) == len(nm_toks):
                near_miss_veto = True
                break
        if near_miss_veto:
            continue
        for probe in probes:
            p_toks = _content_tokens(probe)
            if not p_toks:
                continue
            shared = q_toks & p_toks
            if not shared:
                continue
            ratio = len(shared) / float(len(p_toks))
            if len(shared) >= 2:
                best_score = max(best_score, float(len(shared)) + ratio)
            elif len(p_toks) == 1:
                best_score = max(best_score, 1.5)
            elif ratio >= 0.45 and any(len(t) >= 3 for t in shared):
                best_score = max(best_score, ratio)
            elif any(len(t) >= 5 and any(c.isdigit() for c in t) for t in shared):
                best_score = max(best_score, 1.2)
            elif len(ls.applicable) == 0 and any(len(t) >= 4 for t in shared) and ls.memory_type == "behavior":
                best_score = max(best_score, 0.5 + ratio)
        if best_score > 0.0:
            hits.append((best_score, ls))
    hits.sort(key=lambda pair: (-pair[0], pair[1].lesson_id))
    return [ls for _, ls in hits]


_SINTER_FOOTER_RE = re.compile(r"\n{1,2}---\n\*\[Sinter\][^\n]*\*\s*$")


def strip_sinter_notices(payload: dict[str, Any]) -> None:
    """Strip Sinter's own previous inline footers from assistant history before forwarding upstream."""
    for container_key in ("messages", "input"):
        items = payload.get(container_key)
        if not isinstance(items, list):
            continue
        changed = False
        new_items = list(items)
        for idx, item in enumerate(new_items):
            if not isinstance(item, dict) or str(item.get("role", "")).lower() != "assistant":
                continue
            content = item.get("content")
            if isinstance(content, str):
                cleaned = _SINTER_FOOTER_RE.sub("", content)
                if cleaned != content:
                    new_items[idx] = {**item, "content": cleaned}
                    changed = True
            elif isinstance(content, list):
                new_blocks = list(content)
                b_changed = False
                for bi, blk in enumerate(new_blocks):
                    if isinstance(blk, dict) and isinstance(blk.get("text"), str):
                        cleaned = _SINTER_FOOTER_RE.sub("", blk["text"])
                        if cleaned != blk["text"]:
                            new_blocks[bi] = {**blk, "text": cleaned}
                            b_changed = True
                if b_changed:
                    new_items[idx] = {**item, "content": new_blocks}
                    changed = True
        if changed:
            payload[container_key] = new_items


def _extract_latest_user_text(payload: dict[str, Any]) -> str:
    messages = payload.get("messages")
    if isinstance(messages, list):
        for msg in reversed(messages):
            if isinstance(msg, dict) and str(msg.get("role", "")).lower() == "user":
                content = msg.get("content", "")
                if isinstance(content, str):
                    return content
                if isinstance(content, list):
                    parts = [
                        str(item.get("text", ""))
                        for item in content
                        if isinstance(item, dict) and item.get("type") in ("text", "input_text")
                    ]
                    return " ".join(parts)
    # OpenAI Responses API (/v1/responses)
    inp = payload.get("input")
    if isinstance(inp, str):
        return inp
    if isinstance(inp, list):
        for item in reversed(inp):
            if isinstance(item, dict) and str(item.get("role", "")).lower() == "user":
                content = item.get("content", "")
                if isinstance(content, str):
                    return content
                if isinstance(content, list):
                    parts = [
                        str(p.get("text", ""))
                        for p in content
                        if isinstance(p, dict) and p.get("type") in ("input_text", "text")
                    ]
                    return " ".join(parts)
    prompt = payload.get("prompt")
    if isinstance(prompt, str):
        return prompt
    return ""


def _is_tool_continuation_turn(payload: dict[str, Any]) -> bool:
    """Return True when the latest turn is a tool-result continuation rather than a fresh user prompt."""
    messages = payload.get("messages")
    if isinstance(messages, list) and messages:
        last = messages[-1]
        if isinstance(last, dict):
            role = str(last.get("role", "")).lower()
            if role == "tool":
                return True
            if role == "user":
                content = last.get("content")
                if isinstance(content, list) and content:
                    has_tool_res = any(isinstance(b, dict) and b.get("type") == "tool_result" for b in content)
                    has_user_text = any(
                        isinstance(b, dict) and b.get("type") in ("text", "input_text") and str(b.get("text", "")).strip()
                        for b in content
                    )
                    if has_tool_res and not has_user_text:
                        return True
    inp = payload.get("input")
    if isinstance(inp, list) and inp:
        last = inp[-1]
        if isinstance(last, dict) and str(last.get("type", "")).lower() in ("function_call_output", "tool_result"):
            return True
    return False


def _is_internal_utility_request(payload: dict[str, Any]) -> bool:
    """Skip memory injection/accounting on harness background utility calls (e.g. title generation)."""
    sys_texts: list[str] = []
    if isinstance(payload.get("system"), str):
        sys_texts.append(payload["system"])
    elif isinstance(payload.get("system"), list):
        for b in payload["system"]:
            if isinstance(b, dict) and isinstance(b.get("text"), str):
                sys_texts.append(b["text"])
    if isinstance(payload.get("instructions"), str):
        sys_texts.append(payload["instructions"])
    for container_key in ("messages", "input"):
        items = payload.get(container_key)
        if isinstance(items, list):
            for it in items[:2]:
                if isinstance(it, dict) and str(it.get("role", "")).lower() in ("system", "developer"):
                    c = it.get("content", "")
                    if isinstance(c, str):
                        sys_texts.append(c)
                    elif isinstance(c, list):
                        for p in c:
                            if isinstance(p, dict) and isinstance(p.get("text"), str):
                                sys_texts.append(p["text"])
    joined = " ".join(sys_texts).lstrip().lower()
    return joined.startswith("you are a title generator")


def _inject_context_block(
    payload: dict[str, Any],
    block: str,
    *,
    is_anthropic: bool = False,
    is_responses: bool = False,
) -> None:
    """Inject a text block into the system prompt (OpenAI Chat, Responses, or Anthropic)."""
    if not block:
        return
    if is_anthropic:
        sys_val = payload.get("system")
        if not sys_val:
            payload["system"] = block
        elif isinstance(sys_val, str):
            payload["system"] = f"{block}\n\n{sys_val}"
        elif isinstance(sys_val, list):
            new_sys = [{"type": "text", "text": block}] + list(sys_val)
            payload["system"] = new_sys
        else:
            payload["system"] = f"{block}\n\n{sys_val}"
        return

    if is_responses:
        instr = payload.get("instructions")
        if isinstance(instr, str) and instr:
            payload["instructions"] = f"{block}\n\n{instr}"
            return
        inp = payload.get("input")
        if isinstance(inp, list):
            new_inp = list(inp)
            if new_inp and isinstance(new_inp[0], dict) and str(new_inp[0].get("role", "")).lower() in ("developer", "system"):
                orig = new_inp[0].get("content", "")
                if isinstance(orig, list):
                    new_inp[0] = {**new_inp[0], "content": [{"type": "input_text", "text": block}] + list(orig)}
                else:
                    orig_s = str(orig)
                    new_inp[0] = {**new_inp[0], "content": f"{block}\n\n{orig_s}" if orig_s else block}
            else:
                new_inp.insert(0, {"role": "developer", "content": block})
            payload["input"] = new_inp
            return
        payload["instructions"] = block
        return

    messages = payload.get("messages")
    if isinstance(messages, list):
        new_msgs = list(messages)
        if new_msgs and isinstance(new_msgs[0], dict) and str(new_msgs[0].get("role", "")).lower() == "system":
            orig = new_msgs[0].get("content", "")
            if isinstance(orig, list):
                new_msgs[0] = {**new_msgs[0], "content": [{"type": "text", "text": block}] + list(orig)}
            else:
                orig_s = str(orig)
                merged = f"{block}\n\n{orig_s}" if orig_s else block
                new_msgs[0] = {**new_msgs[0], "content": merged}
        else:
            new_msgs.insert(0, {"role": "system", "content": block})
        payload["messages"] = new_msgs
        return
    if isinstance(payload.get("prompt"), str):
        payload["prompt"] = f"{block}\n\n{payload['prompt']}"


def _is_anthropic_tool_result_user_msg(msg: dict[str, Any]) -> bool:
    """True when a ``role=user`` message carries only Anthropic ``tool_result`` blocks."""
    if not isinstance(msg, dict) or str(msg.get("role", "")).lower() != "user":
        return False
    content = msg.get("content")
    if not isinstance(content, list) or not content:
        return False
    has_tool_res = any(isinstance(b, dict) and b.get("type") == "tool_result" for b in content)
    has_user_text = any(
        isinstance(b, dict) and b.get("type") in ("text", "input_text") and str(b.get("text", "")).strip()
        for b in content
    )
    return has_tool_res and not has_user_text


def _latest_human_turn_fingerprint(
    payload: dict[str, Any],
    *,
    scope: str,
    is_responses: bool = False,
) -> str:
    """Deterministic fingerprint of the latest human user turn (shared across tool rounds 1..N)."""
    txt = ""
    if is_responses:
        inp = payload.get("input")
        if isinstance(inp, str):
            txt = inp.strip()
        elif isinstance(inp, list):
            for item in reversed(inp):
                if isinstance(item, dict) and str(item.get("role", "")).lower() == "user":
                    c = item.get("content", "")
                    if isinstance(c, str):
                        txt = c.strip()
                    elif isinstance(c, list):
                        txt = "\n".join(
                            str(b.get("text") or "")
                            for b in c
                            if isinstance(b, dict) and b.get("type") in ("text", "input_text")
                        ).strip()
                    if txt:
                        break
    else:
        messages = payload.get("messages")
        if isinstance(messages, list):
            for msg in reversed(messages):
                if not isinstance(msg, dict) or str(msg.get("role", "")).lower() != "user":
                    continue
                if _is_anthropic_tool_result_user_msg(msg):
                    continue
                c = msg.get("content", "")
                if isinstance(c, str):
                    txt = c.strip()
                elif isinstance(c, list):
                    txt = "\n".join(
                        str(b.get("text") or "")
                        for b in c
                        if isinstance(b, dict) and b.get("type") in ("text", "input_text")
                    ).strip()
                if txt:
                    break
    if not txt:
        return ""
    txt = re.sub(r"<sinter_memory>.*?</sinter_memory>", "", txt, flags=re.DOTALL).strip()
    if not txt:
        return ""
    return hashlib.sha256(f"{scope}:{txt}".encode("utf-8")).hexdigest()[:24]


def _inject_tail_user_block(payload: dict[str, Any], block: str, *, is_responses: bool = False) -> None:
    """Append dynamic turn-scoped memories to the latest human user turn (prompt-cache safe).

    Leaves the system prompt and all earlier conversation turns byte-for-byte
    identical so Anthropic/OpenAI/Gemini/vLLM prefix prompt caching stays 100% hot,
    including across multi-round tool continuations when replaying the same turn block.
    """
    if not block:
        return
    wrapped = f"<sinter_memory>\n{block}\n</sinter_memory>"
    if is_responses:
        inp = payload.get("input")
        if isinstance(inp, str):
            payload["input"] = f"{inp}\n\n{wrapped}" if inp else wrapped
            return
        if isinstance(inp, list):
            new_inp = list(inp)
            for idx in range(len(new_inp) - 1, -1, -1):
                item = new_inp[idx]
                if isinstance(item, dict) and str(item.get("role", "")).lower() == "user":
                    orig = item.get("content", "")
                    if isinstance(orig, list):
                        new_inp[idx] = {**item, "content": list(orig) + [{"type": "input_text", "text": f"\n\n{wrapped}"}]}
                    else:
                        orig_s = str(orig)
                        new_inp[idx] = {**item, "content": f"{orig_s}\n\n{wrapped}" if orig_s else wrapped}
                    payload["input"] = new_inp
                    return
            new_inp.append({"role": "user", "content": wrapped})
            payload["input"] = new_inp
            return

    messages = payload.get("messages")
    if isinstance(messages, list):
        new_msgs = list(messages)
        for idx in range(len(new_msgs) - 1, -1, -1):
            msg = new_msgs[idx]
            if isinstance(msg, dict) and str(msg.get("role", "")).lower() == "user":
                if _is_anthropic_tool_result_user_msg(msg):
                    continue
                orig = msg.get("content", "")
                if isinstance(orig, list):
                    new_msgs[idx] = {**msg, "content": list(orig) + [{"type": "text", "text": f"\n\n{wrapped}"}]}
                else:
                    orig_s = str(orig)
                    merged = f"{orig_s}\n\n{wrapped}" if orig_s else wrapped
                    new_msgs[idx] = {**msg, "content": merged}
                payload["messages"] = new_msgs
                return
        # Fallback if no user message exists yet
        new_msgs.append({"role": "user", "content": wrapped})
        payload["messages"] = new_msgs
        return
    if isinstance(payload.get("prompt"), str):
        payload["prompt"] = f"{payload['prompt']}\n\n{wrapped}"


@dataclass
class SinterProxyConfig:
    """Configuration for ``SinterOpenAIProxy``."""

    upstream_url: str
    db_path: str = "sinter.db"
    default_project: str = "global"
    layer_id: int = 19
    model_id: str = ""
    enable_vllm_attn_memory: bool = True
    fallback_prompt_inject: bool = False
    enable_auto_mint: bool = False
    default_behavior_gain: float = 0.0
    timeout_s: float = 120.0
    api_key: str | None = None
    auto_mint_model: str = ""
    vault_dir: str = ""
    require_auth: bool = False
    idle_timeout_s: float = 1800.0
    # Hosted-model & semantic sidecar options (backwards-compatible defaults)
    injection_mode: str = "system"  # "system" | "cache_safe"
    router_mode: str = "keyword"  # "keyword" | "semantic"
    embed_model: str = ""
    embed_local_only: bool = False
    reranker_model: str = ""
    hosted_mode: bool = False
    upstream_api_key_env: str = ""
    # Continuous Mode (Stage 3: opt-in per-scope gradual fade + MoE weight-pad)
    continuous_pad_dir: str = ""
    continuous_default_enabled: bool = False
    continuous_recent_window: int = 12
    continuous_trim_stride: int = 6
    continuous_max_window_tokens: int = 0
    continuous_min_keep_turns: int = 2


class SinterOpenAIProxy:
    """Thread-safe coordinator backing the drop-in OpenAI & Anthropic HTTP proxy."""

    def __init__(
        self,
        config: SinterProxyConfig,
        *,
        router_fn: Callable[[str, Sequence[StoredLesson]], list[StoredLesson]] | None = None,
        semantic_router: SemanticSidecarRouter | None = None,
    ) -> None:
        self.config = config
        if config.hosted_mode:
            # Hosted preset: cache-safe tail injection + local CPU semantic router + text behaviors.
            if config.injection_mode == "system":
                config.injection_mode = "cache_safe"
            if config.router_mode == "keyword":
                config.router_mode = "semantic"
            config.enable_vllm_attn_memory = False
            config.fallback_prompt_inject = True
        if not config.api_key and config.upstream_api_key_env:
            env_val = os.environ.get(config.upstream_api_key_env, "").strip()
            if env_val:
                config.api_key = env_val
        self.injection_mode = config.injection_mode if config.injection_mode in ("system", "cache_safe") else "system"
        self.router_mode = config.router_mode if config.router_mode in ("keyword", "semantic") else "keyword"
        self.upstream_base = config.upstream_url.rstrip("/")
        self.multi_user = bool(config.vault_dir)
        self.vault_manager = None
        if self.multi_user:
            from .vault import MultiUserVaultManager
            self.vault_manager = MultiUserVaultManager(
                config.vault_dir,
                idle_timeout_s=config.idle_timeout_s,
            )
            self.store = None
            self.lifecycle = None
            self.skill_router = None
        else:
            self.store = SQLiteLessonStore(config.db_path)
            self.lifecycle = MemoryLifecycleManager(store=self.store)
            self.skill_router = SkillRouter(feature_dim=1, sensitivity="balanced")

        self.semantic_router: SemanticSidecarRouter | None = semantic_router
        if self.semantic_router is None and router_fn is None and self.router_mode == "semantic":
            embedder = build_default_embedder(
                config.embed_model,
                local_files_only=config.embed_local_only,
                allow_fallback=True,
            )
            self.semantic_router = SemanticSidecarRouter(embedder=embedder)

        if router_fn is not None:
            self.router_fn = router_fn
        elif self.semantic_router is not None:
            self.router_fn = self.semantic_router
            self.router_mode = "semantic"
        else:
            self.router_fn = default_keyword_router

        self.current_model_id: str = str(config.model_id or "")
        self.current_model_fingerprint: str = (
            fingerprint_from_model_name(self.current_model_id) if self.current_model_id else ""
        )
        self._lock = threading.RLock()
        self._auto_mint_threads: list[threading.Thread] = []
        self._ephemeral_continuous_dir: str | None = None
        if config.continuous_pad_dir:
            cont_dir = pathlib.Path(config.continuous_pad_dir)
        elif config.vault_dir:
            cont_dir = pathlib.Path(config.vault_dir) / "continuous_pad"
        elif str(config.db_path or "") in ("", ":memory:"):
            self._ephemeral_continuous_dir = tempfile.mkdtemp(prefix="sinter_cont_")
            cont_dir = pathlib.Path(self._ephemeral_continuous_dir)
        else:
            cont_dir = ContinuousModeController.default_pad_dir_for_db(config.db_path)
        cont_embedder = (
            self.semantic_router.embedder
            if self.semantic_router is not None
            else HashNgramEmbedder(dim=384)
        )
        reranker_spec = str(config.reranker_model or os.environ.get("SINTER_RERANKER_MODEL", "")).strip()
        self.reranker = build_optional_reranker(
            reranker_spec,
            local_files_only=config.embed_local_only,
        )
        self.continuous = ContinuousModeController(
            cont_dir,
            encoder=cont_embedder,
            default_enabled=config.continuous_default_enabled,
            recent_window_turns=config.continuous_recent_window,
            trim_stride=config.continuous_trim_stride,
            max_window_tokens=config.continuous_max_window_tokens,
            min_keep_turns=config.continuous_min_keep_turns,
            reranker=self.reranker,
        )
        # Bounded LRU cache for byte-exact tool-round <sinter_memory> replay (Rounds 1..N cache hit!)
        self._turn_replay_cache: OrderedDict[str, tuple[str, list[str]]] = OrderedDict()

    def close(self) -> None:
        for th in list(self._auto_mint_threads):
            if th.is_alive():
                th.join(timeout=1.0)
        if self._ephemeral_continuous_dir:
            shutil.rmtree(self._ephemeral_continuous_dir, ignore_errors=True)
            self._ephemeral_continuous_dir = None
        if self.vault_manager is not None:
            self.vault_manager.shutdown()
        elif self.store is not None:
            self.store.close()

    def _resolve_project_id(self, headers: Any, payload: dict[str, Any]) -> str:
        hdr = headers.get("X-Sinter-Project") if headers is not None else None
        if hdr and str(hdr).strip():
            return str(hdr).strip()
        extra = payload.get("extra_body")
        if isinstance(extra, dict) and extra.get("sinter_project"):
            return str(extra["sinter_project"]).strip()
        if payload.get("sinter_project"):
            return str(payload["sinter_project"]).strip()
        return self.config.default_project

    def _extract_bearer_token(self, headers: Any) -> str:
        if headers is None:
            return ""
        # Check X-Sinter-Token first so clients talking to hosted APIs can
        # keep Authorization / x-api-key dedicated to their upstream API key.
        x_tok = headers.get("X-Sinter-Token")
        if x_tok and str(x_tok).strip():
            return str(x_tok).strip()
        auth = headers.get("Authorization")
        if auth and str(auth).lower().startswith("bearer "):
            return str(auth)[7:].strip()
        return ""

    def _lookup_artifact_ref(self, lesson_id: str, model_id: str, *, store: Any = None):
        target_store = store if store is not None else self.store
        if target_store is None:
            return None
        refs = target_store.get_artifact_refs(
            lesson_id=lesson_id,
            model_id=(model_id or None),
            layer_id=self.config.layer_id,
        )
        if refs:
            return refs[0]
        if model_id:
            refs_any = target_store.get_artifact_refs(lesson_id=lesson_id, layer_id=self.config.layer_id)
            if refs_any:
                return refs_any[0]
        return None

    def _schedule_auto_mint(self, user_text: str, project_id: str, req_model: str) -> None:
        if not self.config.enable_auto_mint or not user_text.strip():
            return
        model_name = self.config.auto_mint_model or req_model or self.config.model_id
        if not model_name:
            return

        def _bg() -> None:
            try:
                distill_fn = make_openai_distill_fn(
                    self.upstream_base,
                    model_name,
                    api_key=self.config.api_key,
                    timeout_s=min(self.config.timeout_s, 30.0),
                )
                raw = distill_fn(build_distill_prompt(user_text))
                cand = parse_distill_response(raw)
                if cand is None or not cand.keep or cand.scope != "durable_lesson":
                    return
                if cand.action == "forget" and cand.target_id:
                    self.lifecycle.forget(cand.target_id, reason=cand.reason or "proxy_auto_forget")
                    return
                lid = f"auto_{abs(hash((cand.rule, project_id))) % 10**8:08d}"
                ls = StoredLesson(
                    lesson_id=lid,
                    rule=cand.rule,
                    memory_type=cand.memory_type,
                    status="active",
                    project_id=project_id,
                    applicable=([cand.applies_when] if cand.applies_when else []),
                    near_miss=([cand.not_when] if cand.not_when else []),
                    metadata={"reason": cand.reason, "source": "sinter-proxy"},
                )
                self.store.put(ls)
                self.lifecycle.register(lid, memory_type=cand.memory_type, project_id=project_id, reason="auto_mint")
            except Exception:
                pass

        th = threading.Thread(target=_bg, daemon=True)
        self._auto_mint_threads = [t for t in self._auto_mint_threads if t.is_alive()]
        self._auto_mint_threads.append(th)
        th.start()

    def maybe_handle_continuous_command(
        self,
        payload: dict[str, Any],
        headers: Any,
        *,
        api_format: str = "openai",
        project_override: str | None = None,
    ) -> tuple[str, bytes, dict[str, str]] | None:
        """Intercept ``/continuous`` or ``!continuous`` locally with 0 upstream LLM tokens."""
        user_text = _extract_latest_user_text(payload)
        if not user_text or parse_continuous_command(user_text) is None:
            return None
        scope = project_override or self._resolve_project_id(headers, payload)
        res = self.continuous.execute_command(user_text, scope=scope)
        content_type, raw_bytes = format_continuous_wire_response(
            str(res.get("message") or ""),
            api_format=api_format,
            stream=bool(payload.get("stream", False)),
            model=str(payload.get("model") or "sinter-continuous"),
        )
        diag = {
            "X-Sinter-Project": scope,
            "X-Sinter-Continuous": "on" if self.continuous.is_enabled(scope) else "off",
            "X-Sinter-Continuous-Command": str(res.get("action") or "command"),
            "X-Sinter-Skipped": "continuous_command",
        }
        return content_type, raw_bytes, diag

    def prepare_request(
        self,
        payload: dict[str, Any],
        headers: Any,
        *,
        user_session: Any = None,
        api_format: str = "openai",
    ) -> tuple[dict[str, Any], dict[str, str]]:
        """Augment an OpenAI or Anthropic request payload & return diagnostic headers."""
        out_payload = dict(payload)
        strip_sinter_notices(out_payload)
        is_anthropic = (api_format == "anthropic")
        is_responses = (api_format == "responses")
        project_id = self._resolve_project_id(headers, out_payload)
        # Strip proxy-only fields before forwarding to strict upstreams.
        out_payload.pop("sinter_project", None)
        if isinstance(out_payload.get("extra_body"), dict) and "sinter_project" in out_payload["extra_body"]:
            eb = dict(out_payload["extra_body"])
            eb.pop("sinter_project", None)
            if eb:
                out_payload["extra_body"] = eb
            else:
                out_payload.pop("extra_body", None)

        if _is_internal_utility_request(out_payload):
            diag_skip = {
                "X-Sinter-Project": project_id,
                "X-Sinter-Model": str(out_payload.get("model") or ""),
                "X-Sinter-Skipped": "utility",
                "X-Sinter-Always-On": "",
                "X-Sinter-Active-Behaviors": "",
                "X-Sinter-Active-Facts": "",
                "X-Sinter-Active-Skills": "",
                "X-Sinter-Maybe-Skills": "",
            }
            if user_session is not None:
                diag_skip["X-Sinter-User"] = user_session.user_id
            return out_payload, diag_skip

        is_tool_cont = _is_tool_continuation_turn(out_payload)

        eff_store = user_session.store if user_session is not None else self.store
        eff_lifecycle = user_session.lifecycle if user_session is not None else self.lifecycle
        eff_sr = user_session.skill_router if user_session is not None else self.skill_router
        eff_lock = user_session.lock if user_session is not None else self._lock

        user_text = _extract_latest_user_text(out_payload)
        hdr_model = headers.get("X-Sinter-Model") if headers is not None else None
        req_model = str((hdr_model or out_payload.get("model") or self.current_model_id or self.config.model_id or "")).strip()
        if req_model:
            with self._lock:
                self.current_model_id = req_model
                self.current_model_fingerprint = fingerprint_from_model_name(req_model)
        cur_model_fp = self.current_model_fingerprint
        raw_sess = (
            headers.get("X-Sinter-Session")
            or headers.get("x-opencode-session")
            if headers is not None
            else None
        )
        session_id = str(raw_sess or "default").strip() or "default"
        raw_sens = headers.get("X-Sinter-Skill-Sensitivity") if headers is not None else None
        sens_override = (
            str(raw_sens).strip().lower()
            if (raw_sens and str(raw_sens).strip().lower() in SKILL_SENSITIVITY_PRESETS)
            else None
        )
        raw_inj = headers.get("X-Sinter-Injection-Mode") if headers is not None else None
        eff_inj_mode = (
            str(raw_inj).strip().lower()
            if (raw_inj and str(raw_inj).strip().lower() in ("system", "cache_safe"))
            else self.injection_mode
        )

        with eff_lock:
            eff_lifecycle.record_turn(project_id)
            if user_session is not None and self.vault_manager is not None:
                scoped_lessons = self.vault_manager.merged_active_lessons(
                    user_session,
                    project_id=project_id,
                    include_global=True,
                    model_id=req_model,
                    model_fingerprint=cur_model_fp,
                )
            else:
                raw_scoped = eff_store.list_lessons(
                    status="active",
                    project_id=project_id,
                    include_global=True,
                )
                if req_model:
                    scoped_lessons = [
                        ls for ls in raw_scoped
                        if ls.model_scope in ("all", req_model, cur_model_fp)
                    ]
                else:
                    scoped_lessons = raw_scoped
            skill_lessons = [ls for ls in scoped_lessons if ls.memory_type == "skill"]
            non_skill_lessons = [ls for ls in scoped_lessons if ls.memory_type != "skill"]
            matched = [] if is_tool_cont else (self.router_fn(user_text, non_skill_lessons) if user_text else [])

            if is_tool_cont:
                skill_res = None
            elif self.semantic_router is not None and skill_lessons and user_text:
                skill_session_key = f"{user_session.user_id}:{session_id}" if user_session is not None else session_id
                skill_res = self.semantic_router.route_skills(
                    user_text,
                    skill_lessons,
                    project_id=project_id,
                    session_id=skill_session_key,
                    sensitivity=sens_override,
                )
            else:
                # Hydrate active skill entries into SkillRouter (preserving hysteresis latches).
                live_skill_ids = {ls.lesson_id for ls in skill_lessons}
                for stale_sid in list(eff_sr.skills.keys()):
                    if stale_sid not in live_skill_ids:
                        eff_sr.skills.pop(stale_sid, None)
                for ls in skill_lessons:
                    meta = ls.metadata or {}
                    entry = SkillEntry(
                        skill_id=ls.lesson_id,
                        name=str(meta.get("name") or ls.lesson_id),
                        description=str(meta.get("description") or ""),
                        body=ls.rule,
                        triggers=list(ls.applicable),
                        near_misses=list(ls.near_miss),
                        project_id=ls.project_id,
                        explicit_aliases=[str(x) for x in (meta.get("explicit_aliases") or meta.get("aliases") or [])],
                        tau_high=(ls.custom_threshold if ls.custom_threshold is not None else (None if meta.get("tau_high") is None else float(meta["tau_high"]))),
                        tau_maybe=(None if meta.get("tau_maybe") is None else float(meta["tau_maybe"])),
                        pinned=ls.pinned,
                    )
                    eff_sr.skills[entry.skill_id] = entry
                skill_res = (
                    eff_sr.route_text(
                        user_text,
                        project_id=project_id,
                        session_id=session_id,
                        allowed_skill_ids=list(live_skill_ids),
                        sensitivity=sens_override,
                    )
                    if (user_text and skill_lessons)
                    else None
                )

        # In cache_safe mode, ONLY explicitly always_on memories live in the stable
        # system prefix. Plain pinned=True protects a memory from fading/pruning
        # while keeping it strictly gated (0 extra tokens on unrelated turns!).
        def _is_always_on(ls: StoredLesson) -> bool:
            return bool((ls.metadata or {}).get("always_on", False))

        always_on_ids: list[str] = []
        if eff_inj_mode == "cache_safe":
            matched_ids = {ls.lesson_id for ls in matched}
            always_on_extras = [ls for ls in non_skill_lessons if _is_always_on(ls) and ls.lesson_id not in matched_ids]
            if always_on_extras:
                always_on_extras.sort(key=lambda ls: ls.lesson_id)
                matched = always_on_extras + list(matched)

        active_behaviors: list[StoredLesson] = []
        active_facts: list[StoredLesson] = []
        for ls in matched:
            if _is_always_on(ls):
                always_on_ids.append(ls.lesson_id)
            if ls.memory_type == "exact_fact":
                active_facts.append(ls)
            else:
                active_behaviors.append(ls)

        pinned_blocks: list[str] = []
        dynamic_blocks: list[str] = []
        fired_ids: list[str] = []

        # Partition skills into always_on (stable prefix) vs dynamic (tail) when cache_safe
        skill_by_id = {ls.lesson_id: ls for ls in skill_lessons}
        if skill_res is not None and skill_res.injected_text:
            fired_ids.extend(skill_res.full_skill_ids)
            all_skills_always = (
                bool(skill_res.full_skill_ids)
                and not skill_res.maybe_skill_ids
                and all(skill_by_id.get(sid) and _is_always_on(skill_by_id[sid]) for sid in skill_res.full_skill_ids)
            )
            if eff_inj_mode == "cache_safe" and all_skills_always:
                pinned_blocks.append(skill_res.injected_text)
            else:
                dynamic_blocks.append(skill_res.injected_text)

        if active_facts:
            ao_facts = [ls for ls in active_facts if _is_always_on(ls)]
            dyn_facts = [ls for ls in active_facts if not _is_always_on(ls)]
            for ls in dyn_facts:
                fired_ids.append(ls.lesson_id)
            if eff_inj_mode == "cache_safe":
                if ao_facts:
                    ao_facts.sort(key=lambda ls: ls.lesson_id)
                    pinned_blocks.append("[Verified Memory]\n" + "\n".join(f"- {ls.rule}" for ls in ao_facts))
                if dyn_facts:
                    dynamic_blocks.append("[Verified Memory]\n" + "\n".join(f"- {ls.rule}" for ls in dyn_facts))
            else:
                lines = ["[Verified Memory]"]
                for ls in active_facts:
                    lines.append(f"- {ls.rule}")
                dynamic_blocks.append("\n".join(lines))

        behavior_header_ids: list[str] = []
        allow_vllm_xargs = self.config.enable_vllm_attn_memory and (not is_anthropic) and (not is_responses)
        allow_text_behaviors = self.config.fallback_prompt_inject or is_anthropic or is_responses
        if active_behaviors:
            artifact_ids: list[str] = []
            gains: list[float] = []
            fallback_rules: list[StoredLesson] = []
            for ls in active_behaviors:
                ref = (
                    self._lookup_artifact_ref(ls.lesson_id, req_model or self.config.model_id, store=eff_store)
                    if allow_vllm_xargs
                    else None
                )
                if ref is not None:
                    artifact_ids.append(ref.sha256 or ls.lesson_id)
                    gains.append(float(ls.metadata.get("gain_active", self.config.default_behavior_gain)))
                    if not _is_always_on(ls):
                        behavior_header_ids.append(ls.lesson_id)
                        fired_ids.append(ls.lesson_id)
                elif allow_text_behaviors:
                    fallback_rules.append(ls)
                    if not _is_always_on(ls):
                        behavior_header_ids.append(ls.lesson_id)
                        fired_ids.append(ls.lesson_id)

            if artifact_ids:
                # Enforce vLLM qc_contract wire schema: 1-4 distinct lowercase SHA256 IDs
                # serialized as a compact JSON string inside vllm_xargs["attn_memory"].
                dedup_ids = list(dict.fromkeys(str(i).strip().lower() for i in artifact_ids if str(i).strip()))[:4]
                agc_shift = -0.5 * math.log(len(dedup_ids)) if len(dedup_ids) >= 2 else 0.0
                base_gain = sum(gains[:len(dedup_ids)]) / float(len(dedup_ids))
                xargs = dict(out_payload.get("vllm_xargs") or {})
                xargs["attn_memory"] = json.dumps(
                    {
                        "layer": int(self.config.layer_id),
                        "ids": dedup_ids,
                        "gain": round(base_gain + agc_shift, 6),
                        "rope": "nope",
                        "scope": "gen",
                    },
                    separators=(",", ":"),
                )
                out_payload["vllm_xargs"] = xargs

            if fallback_rules:
                if eff_inj_mode == "cache_safe":
                    ao_rules = [ls for ls in fallback_rules if _is_always_on(ls)]
                    dyn_rules = [ls for ls in fallback_rules if not _is_always_on(ls)]
                    if ao_rules:
                        ao_rules.sort(key=lambda ls: ls.lesson_id)
                        pinned_blocks.append("[Standing Rules]\n" + "\n".join(f"- {ls.rule}" for ls in ao_rules))
                    if dyn_rules:
                        dynamic_blocks.append("[Standing Rules]\n" + "\n".join(f"- {ls.rule}" for ls in dyn_rules))
                else:
                    lines = ["[Standing Rules]"]
                    for ls in fallback_rules:
                        lines.append(f"- {ls.rule}")
                    dynamic_blocks.append("\n".join(lines))

        cont_meta: dict[str, Any] = {"active": False, "block": "", "recalled_ids": [], "active_cores": [], "graduated": 0, "trimmed": 0, "turn": 0}
        if is_tool_cont or user_text:
            cont_meta = self.continuous.augment_proxy_turn(
                out_payload,
                user_text,
                scope=project_id,
                api_format=api_format,
                is_tool_continuation=is_tool_cont,
            )
            if (not is_tool_cont) and cont_meta.get("block"):
                dynamic_blocks.append(str(cont_meta["block"]))

        # Tool-round <sinter_memory> replay: cache Round-1's exact dynamic tail block per
        # (scope, human_user_turn) and re-attach it identically on tool-continuation rounds
        # (Rounds 2..N) so upstream KV prefix caches stay 100% byte-for-byte hot AND the
        # model retains its recalled memories throughout the entire tool-calling loop!
        tool_replayed = False
        turn_fp = (
            _latest_human_turn_fingerprint(out_payload, scope=project_id, is_responses=is_responses)
            if eff_inj_mode == "cache_safe"
            else ""
        )
        if eff_inj_mode == "cache_safe" and turn_fp:
            with self._lock:
                if is_tool_cont:
                    cached_replay = self._turn_replay_cache.get(turn_fp)
                    if cached_replay is not None:
                        self._turn_replay_cache.move_to_end(turn_fp)
                        cached_block, cached_rec_ids = cached_replay
                        if cached_block:
                            dynamic_blocks.append(cached_block)
                            tool_replayed = True
                        if cached_rec_ids and not cont_meta.get("recalled_ids"):
                            cont_meta["recalled_ids"] = list(cached_rec_ids)
                else:
                    if dynamic_blocks:
                        self._turn_replay_cache[turn_fp] = (
                            "\n\n".join(dynamic_blocks),
                            list(cont_meta.get("recalled_ids") or []),
                        )
                        self._turn_replay_cache.move_to_end(turn_fp)
                        while len(self._turn_replay_cache) > 256:
                            self._turn_replay_cache.popitem(last=False)
                    else:
                        self._turn_replay_cache.pop(turn_fp, None)

        if eff_inj_mode == "cache_safe":
            if pinned_blocks:
                _inject_context_block(out_payload, "\n\n".join(pinned_blocks), is_anthropic=is_anthropic, is_responses=is_responses)
            if dynamic_blocks:
                _inject_tail_user_block(out_payload, "\n\n".join(dynamic_blocks), is_responses=is_responses)
        else:
            all_blocks = pinned_blocks + dynamic_blocks
            if all_blocks:
                _inject_context_block(out_payload, "\n\n".join(all_blocks), is_anthropic=is_anthropic, is_responses=is_responses)

        if fired_ids:
            with eff_lock:
                eff_lifecycle.record_fire(fired_ids, project_id=project_id)

        if self.config.enable_auto_mint and user_session is None and not is_anthropic and not is_tool_cont:
            self._schedule_auto_mint(user_text, project_id, req_model)

        router_label = (
            f"semantic:{self.semantic_router.embedder.name}"
            if self.semantic_router is not None
            else self.router_mode
        )
        dyn_fact_ids = [ls.lesson_id for ls in active_facts if not _is_always_on(ls)]
        diag_headers = {
            "X-Sinter-Project": project_id,
            "X-Sinter-Model": req_model,
            "X-Sinter-Router": router_label,
            "X-Sinter-Injection-Mode": eff_inj_mode,
            "X-Sinter-Always-On": ",".join(dict.fromkeys(always_on_ids)),
            "X-Sinter-Active-Behaviors": ",".join(behavior_header_ids),
            "X-Sinter-Active-Facts": ",".join(dyn_fact_ids),
            "X-Sinter-Active-Skills": ("" if skill_res is None else ",".join(skill_res.full_skill_ids)),
            "X-Sinter-Maybe-Skills": ("" if skill_res is None else ",".join(skill_res.maybe_skill_ids)),
            "X-Sinter-Continuous": ("on" if cont_meta.get("active") else "off"),
            "X-Sinter-Continuous-Recalled": ",".join(cont_meta.get("recalled_ids") or []),
            "X-Sinter-Continuous-Cores": ",".join(cont_meta.get("active_cores") or []),
        }
        if cont_meta.get("graduated"):
            diag_headers["X-Sinter-Continuous-Graduated"] = str(cont_meta["graduated"])
        if cont_meta.get("trimmed"):
            diag_headers["X-Sinter-Continuous-Trimmed"] = str(cont_meta["trimmed"])
        if is_tool_cont:
            diag_headers["X-Sinter-Skipped"] = "tool_continuation"
            if tool_replayed:
                diag_headers["X-Sinter-Tool-Replay"] = "1"
        if user_session is not None:
            diag_headers["X-Sinter-User"] = user_session.user_id
        return out_payload, diag_headers

    def health_dict(self) -> dict[str, Any]:
        common = {
            "router_mode": self.router_mode,
            "injection_mode": self.injection_mode,
            "hosted_mode": bool(self.config.hosted_mode),
            "embedder": (self.semantic_router.embedder.name if self.semantic_router is not None else ""),
        }
        if self.multi_user and self.vault_manager is not None:
            return {
                "ok": True,
                "status": "ok",
                "multi_user": True,
                "upstream": self.upstream_base,
                "vault_dir": str(self.vault_manager.vault_dir),
                "default_project": self.config.default_project,
                "users": len(self.vault_manager.list_users()),
                **common,
            }
        with self._lock:
            active_n = len(self.store.list_lessons(status="active")) if self.store is not None else 0
        return {
            "ok": True,
            "status": "ok",
            "multi_user": False,
            "upstream": self.upstream_base,
            "db": self.config.db_path,
            "default_project": self.config.default_project,
            "active_lessons": active_n,
            **common,
        }


def _make_handler(proxy: SinterOpenAIProxy) -> type[BaseHTTPRequestHandler]:
    class _Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt: str, *args: Any) -> None:  # pragma: no cover
            pass

        def _send_json(self, code: int, obj: dict[str, Any], extra_headers: dict[str, str] | None = None) -> None:
            body = json.dumps(obj).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            if extra_headers:
                for k, v in extra_headers.items():
                    self.send_header(k, v)
            self.end_headers()
            self.wfile.write(body)

        def _forward_headers(self, *, is_anthropic: bool = False) -> dict[str, str]:
            _DROP = frozenset({
                "host", "content-length", "connection", "keep-alive", "proxy-connection",
                "transfer-encoding", "accept-encoding", "te", "trailer", "upgrade",
                "authorization", "x-api-key", "content-type",
            })
            hdrs: dict[str, str] = {}
            for k, v in self.headers.items():
                lk = k.lower()
                if lk in _DROP or lk.startswith("x-sinter-"):
                    continue
                hdrs[k] = v
            hdrs["Content-Type"] = "application/json"
            if not any(k.lower() == "user-agent" for k in hdrs):
                hdrs["User-Agent"] = "sinter-proxy/0.4.0"

            used_x_sinter_tok = bool(self.headers.get("X-Sinter-Token"))
            if is_anthropic:
                x_api_key = self.headers.get("x-api-key")
                if proxy.config.api_key:
                    hdrs["x-api-key"] = proxy.config.api_key
                elif x_api_key:
                    hdrs["x-api-key"] = x_api_key
                if not any(k.lower() == "anthropic-version" for k in hdrs):
                    hdrs["anthropic-version"] = "2023-06-01"
                auth = self.headers.get("Authorization")
                if auth and (not proxy.config.api_key) and (not proxy.multi_user or used_x_sinter_tok):
                    hdrs["Authorization"] = auth
                return hdrs

            auth = self.headers.get("Authorization")
            if proxy.config.api_key:
                hdrs["Authorization"] = f"Bearer {proxy.config.api_key}"
            elif proxy.multi_user and not used_x_sinter_tok:
                pass
            elif auth:
                hdrs["Authorization"] = auth
            return hdrs

        def do_GET(self) -> None:
            if self.path.split("?", 1)[0] == "/health":
                self._send_json(200, proxy.health_dict())
                return
            if self.path.split("?", 1)[0] == "/v1/models":
                url = proxy.upstream_base + self.path
                req = urllib.request.Request(url, headers=self._forward_headers(), method="GET")
                try:
                    with urllib.request.urlopen(req, timeout=proxy.config.timeout_s) as resp:
                        raw = resp.read()
                        try:
                            parsed = json.loads(raw.decode("utf-8"))
                            data_list = parsed.get("data") if isinstance(parsed, dict) else None
                            if isinstance(data_list, list) and data_list and isinstance(data_list[0], dict) and data_list[0].get("id"):
                                with proxy._lock:
                                    mid = str(data_list[0]["id"]).strip()
                                    if mid and not proxy.current_model_id:
                                        proxy.current_model_id = mid
                                        proxy.current_model_fingerprint = fingerprint_from_model_name(mid)
                        except Exception:
                            pass
                        self.send_response(resp.status)
                        self.send_header("Content-Type", resp.headers.get("Content-Type", "application/json"))
                        self.send_header("Content-Length", str(len(raw)))
                        self.end_headers()
                        self.wfile.write(raw)
                except urllib.error.HTTPError as err:
                    raw = err.read()
                    self.send_response(err.code)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(raw)))
                    self.end_headers()
                    self.wfile.write(raw)
                except Exception as exc:
                    self._send_json(502, {"error": f"upstream_error: {exc}"})
                return
            self._send_json(404, {"error": "not_found"})

        def do_POST(self) -> None:
            route = self.path.split("?", 1)[0]
            if route not in ("/v1/chat/completions", "/v1/completions", "/v1/messages", "/v1/responses"):
                self._send_json(404, {"error": "not_found"})
                return
            is_anthropic = (route == "/v1/messages")
            api_fmt = "anthropic" if is_anthropic else ("responses" if route == "/v1/responses" else "openai")
            try:
                length = int(self.headers.get("Content-Length", "0"))
                raw_in = self.rfile.read(length) if length > 0 else b"{}"
                payload = json.loads(raw_in.decode("utf-8"))
                if not isinstance(payload, dict):
                    raise ValueError("JSON body must be an object")
            except Exception as exc:
                self._send_json(400, {"error": f"invalid_json: {exc}"})
                return

            user_session = None
            if proxy.multi_user and proxy.vault_manager is not None:
                tok = proxy._extract_bearer_token(self.headers)
                try:
                    user_session = proxy.vault_manager.authenticate_and_unlock(tok)
                except PermissionError:
                    self._send_json(401, {"error": "unauthorized"})
                    return

            cont_cmd = proxy.maybe_handle_continuous_command(payload, self.headers, api_format=api_fmt)
            if cont_cmd is not None:
                ct, raw_reply, cmd_diag = cont_cmd
                self.send_response(200)
                self.send_header("Content-Type", ct)
                self.send_header("Content-Length", str(len(raw_reply)))
                for k, v in cmd_diag.items():
                    self.send_header(k, v)
                self.end_headers()
                self.wfile.write(raw_reply)
                return

            out_payload, diag_headers = proxy.prepare_request(
                payload,
                self.headers,
                user_session=user_session,
                api_format=api_fmt,
            )
            is_stream = bool(out_payload.get("stream", False))
            url = proxy.upstream_base + self.path
            req = urllib.request.Request(
                url,
                data=json.dumps(out_payload).encode("utf-8"),
                headers=self._forward_headers(is_anthropic=is_anthropic),
                method="POST",
            )
            try:
                resp = urllib.request.urlopen(req, timeout=proxy.config.timeout_s)
            except urllib.error.HTTPError as err:
                raw = err.read()
                self.send_response(err.code)
                self.send_header("Content-Type", err.headers.get("Content-Type", "application/json"))
                self.send_header("Content-Length", str(len(raw)))
                for k, v in diag_headers.items():
                    self.send_header(k, v)
                self.end_headers()
                self.wfile.write(raw)
                return
            except Exception as exc:
                self._send_json(502, {"error": f"upstream_error: {exc}"}, extra_headers=diag_headers)
                return

            with resp:
                if is_stream:
                    self.send_response(resp.status)
                    self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                    self.send_header("Cache-Control", "no-cache")
                    self.send_header("Connection", "close")
                    for k, v in diag_headers.items():
                        self.send_header(k, v)
                    self.end_headers()
                    self.close_connection = True
                    while True:
                        chunk = resp.readline()
                        if not chunk:
                            break
                        try:
                            self.wfile.write(chunk)
                            self.wfile.flush()
                        except BrokenPipeError:
                            break
                else:
                    raw = resp.read()
                    self.send_response(resp.status)
                    self.send_header("Content-Type", resp.headers.get("Content-Type", "application/json"))
                    self.send_header("Content-Length", str(len(raw)))
                    for k, v in diag_headers.items():
                        self.send_header(k, v)
                    self.end_headers()
                    self.wfile.write(raw)

    return _Handler


def create_proxy_server(
    config: SinterProxyConfig,
    *,
    host: str = "127.0.0.1",
    port: int = 8770,
    router_fn: Callable[[str, Sequence[StoredLesson]], list[StoredLesson]] | None = None,
    semantic_router: SemanticSidecarRouter | None = None,
) -> tuple[ThreadingHTTPServer, SinterOpenAIProxy]:
    """Create a ``ThreadingHTTPServer`` + ``SinterOpenAIProxy`` pair."""
    proxy = SinterOpenAIProxy(config, router_fn=router_fn, semantic_router=semantic_router)
    server = ThreadingHTTPServer((host, int(port)), _make_handler(proxy))
    return server, proxy


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="sinter-proxy",
        description="Drop-in OpenAI & Anthropic proxy backed by Sinter SQLiteLessonStore.",
    )
    p.add_argument("--upstream", required=True, help="Upstream OpenAI or Anthropic base URL (e.g. http://127.0.0.1:8000 or https://api.anthropic.com)")
    p.add_argument("--db", default="sinter.db", help="Path to SQLiteLessonStore database (WAL mode)")
    p.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    p.add_argument("--port", type=int, default=8770, help="Bind port (default: 8770)")
    p.add_argument("--default-project", default="global", help="Default project scope when X-Sinter-Project is absent")
    p.add_argument("--layer-id", type=int, default=19, help="Target attention layer ID for vllm_xargs.attn_memory")
    p.add_argument("--model-id", default="", help="Default model_id for CompiledArtifactRef lookup")
    p.add_argument("--hosted", action="store_true", help="Hosted API preset: cache-safe tail injection, local CPU semantic router, text behaviors, no vllm_xargs")
    p.add_argument("--router", choices=("keyword", "semantic"), default="keyword", help="Routing engine: keyword (default) or semantic (local CPU embedder)")
    p.add_argument("--embed-model", default="", help="Local path or HuggingFace ID for semantic router (default: cached all-MiniLM-L6-v2 with hash fallback)")
    p.add_argument("--embed-local-only", action="store_true", help="Never contact HuggingFace Hub when loading the semantic embedder")
    p.add_argument("--reranker-model", default="", help="Optional Stage-2 Cross-Encoder reranker path or HF ID for Continuous Mode recall")
    p.add_argument("--continuous-max-window-tokens", type=int, default=0, help="Enable token-budget Epoch Reset when > 0 (e.g. 20000 caps heavy tool-turn spikes while preserving KV prefix cache)")
    p.add_argument("--continuous-min-keep-turns", type=int, default=2, help="Recent completed turns kept across a token-budget Epoch Reset (default: 2)")
    p.add_argument("--injection-mode", choices=("system", "cache_safe"), default="system", help="system (legacy) or cache_safe (pinned->system prefix, dynamic->latest user turn)")
    p.add_argument("--upstream-api-key-env", default="", help="Environment variable holding upstream API key (e.g. ANTHROPIC_API_KEY or OPENAI_API_KEY)")
    p.add_argument("--no-vllm-xargs", action="store_true", help="Disable vllm_xargs.attn_memory injection")
    p.add_argument("--fallback-prompt-inject", action="store_true", help="Inject [Standing Rules] when no compiled artifact ref exists")
    p.add_argument("--enable-auto-mint", action="store_true", help="Enable background Stage-2 self-distill auto-mint")
    p.add_argument("--auto-mint-model", default="", help="Model name for Stage-2 auto-mint calls")
    p.add_argument("--default-behavior-gain", type=float, default=0.0, help="Default log-gain for vllm_xargs.attn_memory")
    p.add_argument("--timeout-s", type=float, default=120.0, help="Upstream HTTP timeout in seconds")
    p.add_argument("--vault-dir", default="", help="Enable multi-user encrypted vaults rooted at this directory")
    p.add_argument("--require-auth", action="store_true", help="Require Bearer token auth (automatic when --vault-dir is set)")
    p.add_argument("--idle-timeout-s", type=float, default=1800.0, help="Idle session zeroize timeout in seconds")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    cfg = SinterProxyConfig(
        upstream_url=args.upstream,
        db_path=str(pathlib.Path(args.db)),
        default_project=args.default_project,
        layer_id=int(args.layer_id),
        model_id=args.model_id,
        enable_vllm_attn_memory=not args.no_vllm_xargs,
        fallback_prompt_inject=bool(args.fallback_prompt_inject),
        enable_auto_mint=bool(args.enable_auto_mint),
        default_behavior_gain=float(args.default_behavior_gain),
        timeout_s=float(args.timeout_s),
        auto_mint_model=args.auto_mint_model,
        vault_dir=args.vault_dir,
        require_auth=bool(args.require_auth),
        idle_timeout_s=float(args.idle_timeout_s),
        injection_mode=args.injection_mode,
        router_mode=args.router,
        embed_model=args.embed_model,
        embed_local_only=bool(args.embed_local_only),
        reranker_model=args.reranker_model,
        hosted_mode=bool(args.hosted),
        upstream_api_key_env=args.upstream_api_key_env,
        continuous_max_window_tokens=int(args.continuous_max_window_tokens),
        continuous_min_keep_turns=int(args.continuous_min_keep_turns),
    )
    server, proxy = create_proxy_server(cfg, host=args.host, port=args.port)
    print(
        f"sinter-proxy listening on http://{args.host}:{server.server_port} "
        f"-> upstream={cfg.upstream_url} db={cfg.db_path} project={cfg.default_project} "
        f"router={proxy.router_mode} injection={proxy.injection_mode}",
        flush=True,
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        proxy.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
