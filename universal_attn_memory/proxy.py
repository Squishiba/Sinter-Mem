# SPDX-License-Identifier: Apache-2.0
"""Drop-in OpenAI-compatible HTTP proxy backed by Sinter ``SQLiteLessonStore``.

Zero external dependencies (Python stdlib ``http.server`` + ``urllib.request``).
Runs in WAL mode alongside ``sinter-ui --db sinter.db``.

Usage:
  sinter-proxy --upstream http://127.0.0.1:8000 --db sinter.db --port 8770
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
import pathlib
import re
import threading
import time
from typing import Any, Callable, Sequence
import urllib.error
import urllib.request

from .auto_mint import build_distill_prompt, make_openai_distill_fn, parse_distill_response
from .lifecycle import MemoryLifecycleManager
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
                        if isinstance(item, dict) and item.get("type") == "text"
                    ]
                    return " ".join(parts)
    prompt = payload.get("prompt")
    if isinstance(prompt, str):
        return prompt
    return ""


def _inject_context_block(payload: dict[str, Any], block: str) -> None:
    if not block:
        return
    messages = payload.get("messages")
    if isinstance(messages, list):
        new_msgs = list(messages)
        if new_msgs and isinstance(new_msgs[0], dict) and str(new_msgs[0].get("role", "")).lower() == "system":
            orig = str(new_msgs[0].get("content", ""))
            merged = f"{block}\n\n{orig}" if orig else block
            new_msgs[0] = {**new_msgs[0], "content": merged}
        else:
            new_msgs.insert(0, {"role": "system", "content": block})
        payload["messages"] = new_msgs
        return
    if isinstance(payload.get("prompt"), str):
        payload["prompt"] = f"{block}\n\n{payload['prompt']}"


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


class SinterOpenAIProxy:
    """Thread-safe coordinator backing the drop-in OpenAI-compatible HTTP proxy."""

    def __init__(
        self,
        config: SinterProxyConfig,
        *,
        router_fn: Callable[[str, Sequence[StoredLesson]], list[StoredLesson]] | None = None,
    ) -> None:
        self.config = config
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
        self.router_fn = router_fn if router_fn is not None else default_keyword_router
        self.current_model_id: str = str(config.model_id or "")
        self.current_model_fingerprint: str = (
            fingerprint_from_model_name(self.current_model_id) if self.current_model_id else ""
        )
        self._lock = threading.RLock()
        self._auto_mint_threads: list[threading.Thread] = []

    def close(self) -> None:
        for th in list(self._auto_mint_threads):
            if th.is_alive():
                th.join(timeout=1.0)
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
        auth = headers.get("Authorization")
        if auth and str(auth).lower().startswith("bearer "):
            return str(auth)[7:].strip()
        x_tok = headers.get("X-Sinter-Token")
        return str(x_tok).strip() if x_tok else ""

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

    def prepare_request(
        self,
        payload: dict[str, Any],
        headers: Any,
        *,
        user_session: Any = None,
    ) -> tuple[dict[str, Any], dict[str, str]]:
        """Augment an OpenAI request payload in-place copy & return diagnostic headers."""
        out_payload = dict(payload)
        project_id = self._resolve_project_id(headers, out_payload)
        # Strip proxy-only fields before forwarding to strict OpenAI upstreams.
        out_payload.pop("sinter_project", None)
        if isinstance(out_payload.get("extra_body"), dict) and "sinter_project" in out_payload["extra_body"]:
            eb = dict(out_payload["extra_body"])
            eb.pop("sinter_project", None)
            if eb:
                out_payload["extra_body"] = eb
            else:
                out_payload.pop("extra_body", None)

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
        raw_sess = headers.get("X-Sinter-Session") if headers is not None else None
        session_id = str(raw_sess or "default").strip() or "default"
        raw_sens = headers.get("X-Sinter-Skill-Sensitivity") if headers is not None else None
        sens_override = (
            str(raw_sens).strip().lower()
            if (raw_sens and str(raw_sens).strip().lower() in SKILL_SENSITIVITY_PRESETS)
            else None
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
            matched = self.router_fn(user_text, non_skill_lessons) if user_text else []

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

        active_behaviors: list[StoredLesson] = []
        active_facts: list[StoredLesson] = []
        for ls in matched:
            if ls.memory_type == "exact_fact":
                active_facts.append(ls)
            else:
                active_behaviors.append(ls)

        blocks: list[str] = []
        fired_ids: list[str] = []

        if skill_res is not None and skill_res.injected_text:
            blocks.append(skill_res.injected_text)
            fired_ids.extend(skill_res.full_skill_ids)

        if active_facts:
            lines = ["[Verified Memory]"]
            for ls in active_facts:
                lines.append(f"- {ls.rule}")
                fired_ids.append(ls.lesson_id)
            blocks.append("\n".join(lines))

        behavior_header_ids: list[str] = []
        if active_behaviors:
            artifact_ids: list[str] = []
            gains: list[float] = []
            fallback_rules: list[StoredLesson] = []
            for ls in active_behaviors:
                ref = (
                    self._lookup_artifact_ref(ls.lesson_id, req_model or self.config.model_id, store=eff_store)
                    if self.config.enable_vllm_attn_memory
                    else None
                )
                if ref is not None:
                    artifact_ids.append(ref.sha256 or ls.lesson_id)
                    gains.append(float(ls.metadata.get("gain_active", self.config.default_behavior_gain)))
                    behavior_header_ids.append(ls.lesson_id)
                    fired_ids.append(ls.lesson_id)
                elif self.config.fallback_prompt_inject:
                    fallback_rules.append(ls)
                    behavior_header_ids.append(ls.lesson_id)
                    fired_ids.append(ls.lesson_id)

            if artifact_ids:
                agc_shift = -0.5 * math.log(len(artifact_ids)) if len(artifact_ids) >= 2 else 0.0
                base_gain = sum(gains) / float(len(gains))
                xargs = dict(out_payload.get("vllm_xargs") or {})
                xargs["attn_memory"] = {
                    "layer": int(self.config.layer_id),
                    "ids": artifact_ids,
                    "gain": round(base_gain + agc_shift, 6),
                    "rope": "nope",
                    "scope": "gen",
                }
                out_payload["vllm_xargs"] = xargs

            if fallback_rules:
                lines = ["[Standing Rules]"]
                for ls in fallback_rules:
                    lines.append(f"- {ls.rule}")
                blocks.append("\n".join(lines))

        if blocks:
            _inject_context_block(out_payload, "\n\n".join(blocks))

        if fired_ids:
            with eff_lock:
                eff_lifecycle.record_fire(fired_ids, project_id=project_id)

        if self.config.enable_auto_mint and user_session is None:
            self._schedule_auto_mint(user_text, project_id, req_model)

        diag_headers = {
            "X-Sinter-Project": project_id,
            "X-Sinter-Model": req_model,
            "X-Sinter-Active-Behaviors": ",".join(behavior_header_ids),
            "X-Sinter-Active-Facts": ",".join(ls.lesson_id for ls in active_facts),
            "X-Sinter-Active-Skills": ("" if skill_res is None else ",".join(skill_res.full_skill_ids)),
            "X-Sinter-Maybe-Skills": ("" if skill_res is None else ",".join(skill_res.maybe_skill_ids)),
        }
        if user_session is not None:
            diag_headers["X-Sinter-User"] = user_session.user_id
        return out_payload, diag_headers

    def health_dict(self) -> dict[str, Any]:
        if self.multi_user and self.vault_manager is not None:
            return {
                "ok": True,
                "status": "ok",
                "multi_user": True,
                "upstream": self.upstream_base,
                "vault_dir": str(self.vault_manager.vault_dir),
                "default_project": self.config.default_project,
                "users": len(self.vault_manager.list_users()),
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

        def _forward_headers(self) -> dict[str, str]:
            hdrs = {"Content-Type": "application/json"}
            auth = self.headers.get("Authorization")
            if auth:
                hdrs["Authorization"] = auth
            elif proxy.config.api_key:
                hdrs["Authorization"] = f"Bearer {proxy.config.api_key}"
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
            if route not in ("/v1/chat/completions", "/v1/completions"):
                self._send_json(404, {"error": "not_found"})
                return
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

            out_payload, diag_headers = proxy.prepare_request(payload, self.headers, user_session=user_session)
            is_stream = bool(out_payload.get("stream", False))
            url = proxy.upstream_base + self.path
            req = urllib.request.Request(
                url,
                data=json.dumps(out_payload).encode("utf-8"),
                headers=self._forward_headers(),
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
) -> tuple[ThreadingHTTPServer, SinterOpenAIProxy]:
    """Create a ``ThreadingHTTPServer`` + ``SinterOpenAIProxy`` pair."""
    proxy = SinterOpenAIProxy(config, router_fn=router_fn)
    server = ThreadingHTTPServer((host, int(port)), _make_handler(proxy))
    return server, proxy


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="sinter-proxy",
        description="Drop-in OpenAI-compatible proxy backed by Sinter SQLiteLessonStore.",
    )
    p.add_argument("--upstream", required=True, help="Upstream OpenAI-compatible base URL (e.g. http://127.0.0.1:8000)")
    p.add_argument("--db", default="sinter.db", help="Path to SQLiteLessonStore database (WAL mode)")
    p.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    p.add_argument("--port", type=int, default=8770, help="Bind port (default: 8770)")
    p.add_argument("--default-project", default="global", help="Default project scope when X-Sinter-Project is absent")
    p.add_argument("--layer-id", type=int, default=19, help="Target attention layer ID for vllm_xargs.attn_memory")
    p.add_argument("--model-id", default="", help="Default model_id for CompiledArtifactRef lookup")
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
    )
    server, proxy = create_proxy_server(cfg, host=args.host, port=args.port)
    print(
        f"sinter-proxy listening on http://{args.host}:{server.server_port} "
        f"-> upstream={cfg.upstream_url} db={cfg.db_path} project={cfg.default_project}",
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
