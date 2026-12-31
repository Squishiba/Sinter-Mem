# SPDX-License-Identifier: Apache-2.0
"""Unified Sinter Gateway — ONE process, ONE port, ONE vault/UI for every model.

Eliminates the split between local inference servers (vLLM / llama.cpp / Ollama),
hosted APIs (Anthropic / OpenAI / OpenRouter / Gemini), and the Windows 98 UI:

  - Serves the Win98 Classic UI at ``/`` (and ``/api/*``)
  - Serves unified ``/v1/models`` aggregating all configured backends
  - Routes ``/v1/chat/completions``, ``/v1/completions``, and Anthropic
    ``/v1/messages`` (JSON & SSE streaming) across local & hosted backends
  - Supports header-free URL path scoping: ``/p/<project>/v1/...`` and
    ``/b/<backend>/v1/...`` (combinable in either order)
  - Automatically negotiates capability per backend: uses 0-token
    ``vllm_xargs.attn_memory`` when a local backend has compiled artifacts,
    and seamlessly falls back to local CPU semantic gating + cache-safe tail
    injection (``<sinter_memory>``) everywhere else.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import fnmatch
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import ipaddress
import json
import os
import pathlib
import queue
import re
import threading
import time
from typing import Any, Sequence
import urllib.error
from urllib.parse import parse_qs, urlparse
import urllib.request

try:
    import tomllib  # Python 3.11+
except ImportError:  # pragma: no cover
    tomllib = None  # type: ignore[assignment]

from .proxy import SinterOpenAIProxy, SinterProxyConfig
from .semantic_router import SemanticSidecarRouter, TextEmbedder, build_default_embedder
from .state_snapshot import fingerprint_from_model_name

_LOCAL_HOSTS = frozenset({"localhost", "127.0.0.1", "::1", "0.0.0.0"})


def _is_local_upstream(url: str) -> bool:
    try:
        host = (urlparse(url).hostname or "").strip().lower()
    except Exception:
        return False
    if not host:
        return False
    if host in _LOCAL_HOSTS or host.endswith(".local") or host.endswith(".internal"):
        return True
    try:
        ip = ipaddress.ip_address(host)
        return bool(ip.is_loopback or ip.is_private)
    except ValueError:
        return False


def _detect_protocol(name: str, upstream: str, explicit: str = "auto") -> str:
    val = (explicit or "auto").strip().lower()
    if val in ("openai", "anthropic", "google"):
        return val
    low_u = (upstream or "").lower()
    low_n = (name or "").lower()
    if "anthropic.com" in low_u or "/anthropic" in low_u or low_n == "anthropic" or low_n.startswith("claude"):
        return "anthropic"
    if "generativelanguage.googleapis.com" in low_u or "/google" in low_u or low_n.endswith("-google"):
        return "google"
    return "openai"


@dataclass
class BackendSpec:
    """One upstream model backend inside ``SinterGateway``."""

    name: str
    upstream: str
    protocol: str = "auto"  # "auto" | "openai" | "anthropic"
    models: list[str] = field(default_factory=list)
    default: bool = False
    api_key: str = ""
    api_key_env: str = ""
    kv_memory: str = "auto"  # "auto" | "on" | "off"
    injection_mode: str = "cache_safe"  # "cache_safe" | "system"
    layer_id: int = 19
    strip_prefix: bool = True
    default_headers: dict[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.name = str(self.name).strip()
        if not self.name:
            raise ValueError("BackendSpec.name must be non-empty")
        self.upstream = str(self.upstream).strip().rstrip("/")
        if not self.upstream:
            raise ValueError(f"BackendSpec({self.name!r}).upstream must be non-empty")
        self.protocol = _detect_protocol(self.name, self.upstream, self.protocol)
        self.models = [str(m).strip() for m in (self.models or []) if str(m).strip()]
        self.kv_memory = (self.kv_memory or "auto").strip().lower()
        if self.kv_memory not in ("auto", "on", "off"):
            self.kv_memory = "auto"
        self.injection_mode = (self.injection_mode or "cache_safe").strip().lower()
        if self.injection_mode not in ("cache_safe", "system"):
            self.injection_mode = "cache_safe"

    def resolved_api_key(self) -> str | None:
        if self.api_key:
            return self.api_key
        if self.api_key_env:
            val = os.environ.get(self.api_key_env, "").strip()
            if val:
                return val
        return None

    def allows_kv_memory(self, *, is_anthropic: bool = False) -> bool:
        if is_anthropic or self.protocol == "anthropic":
            return False
        if self.kv_memory == "off":
            return False
        if self.kv_memory == "on":
            return True
        return _is_local_upstream(self.upstream)

    def matches_model(self, model_name: str) -> tuple[bool, str]:
        """Return ``(matched, forwarded_model_name)``."""
        m = (model_name or "").strip()
        if not m:
            return False, m
        prefix = f"{self.name}/"
        if m.startswith(prefix):
            rest = m[len(prefix) :]
            return True, (rest if self.strip_prefix and rest else m)
        for pat in self.models:
            if pat == m or fnmatch.fnmatch(m, pat):
                return True, m
        return False, m


@dataclass
class GatewayConfig:
    """Unified configuration for ``SinterGateway`` (loaded from ``sinter.toml`` or CLI)."""

    host: str = "127.0.0.1"
    port: int = 8770
    db_path: str = "sinter.db"
    vault_dir: str = ""
    idle_timeout_s: float = 1800.0
    default_project: str = "global"
    router_mode: str = "semantic"  # "semantic" | "keyword"
    embed_model: str = ""
    embed_local_only: bool = False
    reranker_model: str = ""
    injection_mode: str = "cache_safe"  # "cache_safe" | "system"
    enable_ui: bool = True
    ui_default_tab: str = "db"
    timeout_s: float = 120.0
    response_notice: str = "thinking"  # "thinking" | "thinking_always" | "footer" | "off"
    continuous_pad_dir: str = ""
    continuous_enabled: bool = False
    continuous_recent_window: int = 12
    continuous_trim_stride: int = 6
    continuous_max_window_tokens: int = 0
    continuous_min_keep_turns: int = 2
    backends: list[BackendSpec] = field(default_factory=list)


def _minimal_parse_toml(raw: str) -> dict[str, Any]:
    """Minimal pure-stdlib TOML parser fallback for Python 3.10."""
    root: dict[str, Any] = {}
    cur: dict[str, Any] = root
    for raw_line in raw.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        # Strip trailing comments outside quotes
        in_q = False
        q_ch = ""
        cleaned = []
        for ch in line:
            if ch in ('"', "'") and not in_q:
                in_q = True
                q_ch = ch
            elif in_q and ch == q_ch:
                in_q = False
            elif ch == "#" and not in_q:
                break
            cleaned.append(ch)
        line = "".join(cleaned).strip()
        if not line:
            continue
        if line.startswith("[[") and line.endswith("]]"):
            key = line[2:-2].strip()
            lst = root.setdefault(key, [])
            item: dict[str, Any] = {}
            lst.append(item)
            cur = item
            continue
        if line.startswith("[") and line.endswith("]"):
            key = line[1:-1].strip()
            cur = root.setdefault(key, {})
            continue
        if "=" in line:
            k, v = line.split("=", 1)
            k = k.strip()
            v = v.strip()
            if v.lower() == "true":
                cur[k] = True
            elif v.lower() == "false":
                cur[k] = False
            elif v.startswith("[") and v.endswith("]"):
                inner = v[1:-1].strip()
                if not inner:
                    cur[k] = []
                else:
                    cur[k] = [x.strip().strip('"').strip("'") for x in inner.split(",") if x.strip()]
            elif (v.startswith('"') and v.endswith('"')) or (v.startswith("'") and v.endswith("'")):
                cur[k] = v[1:-1]
            else:
                try:
                    cur[k] = int(v) if "." not in v else float(v)
                except ValueError:
                    cur[k] = v
    return root


def load_gateway_config(path: str | pathlib.Path) -> GatewayConfig:
    """Load a ``sinter.toml`` file into a ``GatewayConfig``."""
    raw = pathlib.Path(path).read_text(encoding="utf-8")
    data = tomllib.loads(raw) if tomllib is not None else _minimal_parse_toml(raw)

    gw = data.get("gateway") if isinstance(data.get("gateway"), dict) else data
    backends_raw = data.get("backends") or gw.get("backends") or []
    backends: list[BackendSpec] = []
    for item in backends_raw:
        if not isinstance(item, dict):
            continue
        backends.append(
            BackendSpec(
                name=str(item.get("name", "")),
                upstream=str(item.get("upstream", "")),
                protocol=str(item.get("protocol", "auto")),
                models=[str(m) for m in (item.get("models") or [])],
                default=bool(item.get("default", False)),
                api_key=str(item.get("api_key", "")),
                api_key_env=str(item.get("api_key_env", "")),
                kv_memory=str(item.get("kv_memory", "auto")),
                injection_mode=str(item.get("injection_mode", gw.get("injection_mode", "cache_safe"))),
                layer_id=int(item.get("layer_id", 19)),
                strip_prefix=bool(item.get("strip_prefix", True)),
                default_headers={str(k): str(v) for k, v in (item.get("default_headers") or {}).items()},
            )
        )

    return GatewayConfig(
        host=str(gw.get("host", "127.0.0.1")),
        port=int(gw.get("port", 8770)),
        db_path=str(gw.get("db", gw.get("db_path", "sinter.db"))),
        vault_dir=str(gw.get("vault_dir", "")),
        idle_timeout_s=float(gw.get("idle_timeout_s", 1800.0)),
        default_project=str(gw.get("default_project", "global")),
        router_mode=str(gw.get("router", gw.get("router_mode", "semantic"))),
        embed_model=str(gw.get("embed_model", "")),
        embed_local_only=bool(gw.get("embed_local_only", False)),
        reranker_model=str(gw.get("reranker_model", "")),
        injection_mode=str(gw.get("injection_mode", "cache_safe")),
        enable_ui=bool(gw.get("enable_ui", True)),
        ui_default_tab=str(gw.get("ui_default_tab", "db")),
        timeout_s=float(gw.get("timeout_s", 120.0)),
        response_notice=str(gw.get("response_notice", "thinking")),
        continuous_pad_dir=str(gw.get("continuous_pad_dir", "")),
        continuous_enabled=bool(gw.get("continuous_enabled", False)),
        continuous_recent_window=int(gw.get("continuous_recent_window", 12)),
        continuous_trim_stride=int(gw.get("continuous_trim_stride", 6)),
        continuous_max_window_tokens=int(gw.get("continuous_max_window_tokens", 0)),
        continuous_min_keep_turns=int(gw.get("continuous_min_keep_turns", 2)),
        backends=backends,
    )


def dump_example_toml(
    *,
    db_path: str = "sinter.db",
    port: int = 8770,
    local_url: str = "http://127.0.0.1:8000",
    local_model: str = "local-llm",
) -> str:
    """Return a clean, commented starter ``sinter.toml`` config."""
    return f'''# Sinter Unified Gateway Configuration
# Start with: sinter serve --config sinter.toml
# Win98 UI:   http://127.0.0.1:{port}/
# OpenAI API: http://127.0.0.1:{port}/v1
# Claude API: http://127.0.0.1:{port}

[gateway]
host = "127.0.0.1"
port = {port}
db = "{db_path}"
# vault_dir = "./vaults"          # Uncomment for multi-user AES-256-GCM encrypted vaults
default_project = "global"
router = "semantic"               # "semantic" (local CPU MiniLM, ~5-12ms) or "keyword"
embed_model = ""                  # "" = auto-detect cached all-MiniLM-L6-v2 with hash fallback
injection_mode = "cache_safe"     # Keeps pinned rules in system prefix & dynamic memories on user tail
response_notice = "thinking"      # "thinking" (collapsible Reasoning block), "thinking_always", "footer", or "off"
enable_ui = true

# Local inference server (vLLM, llama-server, Ollama) — auto-uses 0-token KV/SSM when compiled!
[[backends]]
name = "local"
upstream = "{local_url}"
protocol = "openai"
models = ["{local_model}", "local/*"]
kv_memory = "auto"
default = true

# Hosted Anthropic (Claude) — auto-uses local CPU semantic gate + cache-safe tail injection
[[backends]]
name = "anthropic"
upstream = "https://api.anthropic.com"
protocol = "anthropic"
models = ["claude-*"]
api_key_env = "ANTHROPIC_API_KEY"
kv_memory = "off"

# Hosted OpenAI — shares the exact same memory vault & Win98 UI
[[backends]]
name = "openai"
upstream = "https://api.openai.com"
protocol = "openai"
models = ["gpt-*", "o1*", "o3*", "o4*"]
api_key_env = "OPENAI_API_KEY"
kv_memory = "off"
'''


def parse_backend_cli_spec(spec: str) -> BackendSpec:
    """Parse CLI ``name=url`` or ``name=url|model1,model2`` into a ``BackendSpec``."""
    raw = (spec or "").strip()
    if "=" not in raw:
        raise ValueError(f"Invalid --backend {spec!r}; expected name=http://host:port[|model_glob,...]")
    name, rest = raw.split("=", 1)
    models: list[str] = []
    if "|" in rest:
        url, mods = rest.split("|", 1)
        models = [m.strip() for m in mods.split(",") if m.strip()]
    else:
        url = rest
    return BackendSpec(name=name.strip(), upstream=url.strip(), models=models)


def parse_gateway_route(raw_path: str) -> tuple[str | None, str | None, str, str]:
    """Parse optional ``/p/<project>`` and ``/b/<backend>`` prefixes before ``/v1/...``.

    Returns ``(project_id, backend_name, api_path, query_string)``.
    """
    path_only, _, qs = raw_path.partition("?")
    project_id: str | None = None
    backend_name: str | None = None
    rest = path_only

    for _ in range(2):
        m_p = re.match(r"^/p/([^/]+)(/.*)$", rest)
        if m_p and project_id is None:
            project_id = m_p.group(1)
            rest = m_p.group(2)
            continue
        m_b = re.match(r"^/b/([^/]+)(/.*)$", rest)
        if m_b and backend_name is None:
            backend_name = m_b.group(1)
            rest = m_b.group(2)
            continue
        break
    return project_id, backend_name, rest, qs


class _HeaderOverlay:
    """Case-insensitive dict-like overlay over HTTP headers without mutating original."""

    def __init__(self, base: Any, overrides: dict[str, str]) -> None:
        self._base = base
        self._overrides = {k.lower(): v for k, v in overrides.items() if v is not None}

    def get(self, key: str, default: Any = None) -> Any:
        lk = key.lower()
        if lk in self._overrides:
            return self._overrides[lk]
        if self._base is not None:
            return self._base.get(key, default)
        return default


RESPONSE_NOTICE_MODES: tuple[str, ...] = ("thinking", "thinking_always", "footer", "off")


class ActivityFeed:
    """Thread-safe ring buffer + SSE pub/sub stream of live Sinter gateway events."""

    def __init__(self, maxlen: int = 200) -> None:
        self._events: deque[dict[str, Any]] = deque(maxlen=max(10, int(maxlen)))
        self._subs: set[queue.Queue[dict[str, Any]]] = set()
        self._seq = 0
        self._lock = threading.Lock()

    def record(self, event: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            self._seq += 1
            item = {
                "seq": self._seq,
                "ts": round(time.time(), 3),
                **event,
            }
            self._events.append(item)
            subs = list(self._subs)
        for q in subs:
            try:
                q.put_nowait(item)
            except queue.Full:
                pass
        return item

    def recent(self, *, limit: int = 50, user_id: str | None = None) -> list[dict[str, Any]]:
        with self._lock:
            rows = list(self._events)
        if user_id is not None:
            rows = [r for r in rows if r.get("user_id") == user_id]
        return rows[-max(1, int(limit)) :]

    def subscribe(self) -> queue.Queue[dict[str, Any]]:
        q: queue.Queue[dict[str, Any]] = queue.Queue(maxsize=128)
        with self._lock:
            self._subs.add(q)
        return q

    def unsubscribe(self, q: queue.Queue[dict[str, Any]]) -> None:
        with self._lock:
            self._subs.discard(q)


def _split_csv(val: str | None) -> list[str]:
    if not val:
        return []
    return [x.strip() for x in str(val).split(",") if x.strip()]


def format_sinter_notice(
    diag_headers: dict[str, str],
    *,
    latency_ms: float = 0.0,
    mode: str = "thinking",
    minted_ids: Sequence[str] = (),
) -> str:
    """Build a concise 1-line Sinter activity notice (empty string when silent)."""
    m = (mode or "off").strip().lower()
    if m == "off" or diag_headers.get("X-Sinter-Skipped"):
        return ""
    behaviors = _split_csv(diag_headers.get("X-Sinter-Active-Behaviors"))
    facts = _split_csv(diag_headers.get("X-Sinter-Active-Facts"))
    skills = _split_csv(diag_headers.get("X-Sinter-Active-Skills"))
    used = list(dict.fromkeys(behaviors + facts + skills))
    minted = [str(x) for x in minted_ids if str(x).strip()]
    project = diag_headers.get("X-Sinter-Project") or "global"
    ms_str = f"{latency_ms:.0f}ms" if latency_ms >= 1.0 else f"{latency_ms:.1f}ms"

    parts: list[str] = []
    if used:
        parts.append("used " + ", ".join(used))
    if minted:
        parts.append("minted " + ", ".join(minted))
    if not parts:
        if m == "thinking_always":
            parts.append("idle · 0 extra tokens")
        else:
            return ""
    return f"[Sinter] {' · '.join(parts)} ({project} · {ms_str})"


def _inject_notice_json(raw: bytes, *, notice: str, mode: str, api_fmt: str) -> bytes:
    """Inject a Sinter notice into a non-streaming JSON LLM response."""
    if not notice:
        return raw
    try:
        obj = json.loads(raw.decode("utf-8"))
        if not isinstance(obj, dict):
            return raw
    except Exception:
        return raw

    footer = f"\n\n---\n*{notice}*"
    use_thinking = mode in ("thinking", "thinking_always") and api_fmt == "openai"

    if api_fmt == "openai":
        choices = obj.get("choices")
        if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
            return raw
        msg = choices[0].get("message")
        if not isinstance(msg, dict):
            return raw
        if use_thinking:
            prev_r = msg.get("reasoning_content")
            msg["reasoning_content"] = f"{notice}\n\n{prev_r}" if prev_r else notice
        else:
            if msg.get("tool_calls"):
                return raw
            content = msg.get("content")
            if isinstance(content, str) and content.strip():
                msg["content"] = content + footer
            else:
                return raw
        return json.dumps(obj).encode("utf-8")

    if api_fmt == "anthropic":
        if obj.get("stop_reason") == "tool_use":
            return raw
        blocks = obj.get("content")
        if not isinstance(blocks, list):
            return raw
        if any(isinstance(b, dict) and b.get("type") == "tool_use" for b in blocks):
            return raw
        for blk in reversed(blocks):
            if isinstance(blk, dict) and blk.get("type") == "text" and isinstance(blk.get("text"), str):
                blk["text"] = blk["text"] + footer
                return json.dumps(obj).encode("utf-8")
        return raw

    if api_fmt == "responses":
        out = obj.get("output")
        if not isinstance(out, list):
            return raw
        if any(isinstance(it, dict) and it.get("type") == "function_call" for it in out):
            return raw
        for it in reversed(out):
            if isinstance(it, dict) and it.get("type") == "message" and isinstance(it.get("content"), list):
                for part in reversed(it["content"]):
                    if isinstance(part, dict) and part.get("type") == "output_text" and isinstance(part.get("text"), str):
                        part["text"] = part["text"] + footer
                        return json.dumps(obj).encode("utf-8")
        return raw

    return raw


def _stream_response_with_notice(
    resp: Any,
    wfile: Any,
    *,
    notice: str,
    mode: str,
    api_fmt: str,
) -> None:
    """Stream SSE chunks from upstream, injecting Sinter's thinking or footer notice safely."""
    if not notice:
        while True:
            chunk = resp.readline()
            if not chunk:
                break
            try:
                wfile.write(chunk)
                wfile.flush()
            except BrokenPipeError:
                break
        return

    footer = f"\n\n---\n*{notice}*"
    use_thinking = mode in ("thinking", "thinking_always") and api_fmt == "openai"

    if api_fmt == "openai":
        emitted_thinking = False
        emitted_footer = False
        saw_tool_call = False
        saw_text = False
        last_meta: dict[str, Any] = {"id": "sinter-notice", "created": int(time.time()), "model": ""}

        while True:
            chunk = resp.readline()
            if not chunk:
                break
            try:
                line_s = chunk.decode("utf-8", "ignore")
            except Exception:
                line_s = ""

            if line_s.startswith("data:"):
                data_str = line_s[5:].strip()
                if data_str == "[DONE]":
                    if (not use_thinking) and (not emitted_footer) and saw_text and (not saw_tool_call):
                        f_chunk = {
                            "id": last_meta["id"],
                            "object": "chat.completion.chunk",
                            "created": last_meta["created"],
                            "model": last_meta["model"],
                            "choices": [{"index": 0, "delta": {"content": footer}, "finish_reason": None}],
                        }
                        try:
                            wfile.write(f"data: {json.dumps(f_chunk)}\n\n".encode("utf-8"))
                            emitted_footer = True
                        except BrokenPipeError:
                            break
                    try:
                        wfile.write(chunk)
                        wfile.flush()
                    except BrokenPipeError:
                        break
                    continue

                if data_str.startswith("{"):
                    try:
                        parsed = json.loads(data_str)
                        if isinstance(parsed, dict):
                            if parsed.get("id"):
                                last_meta["id"] = parsed["id"]
                            if parsed.get("created"):
                                last_meta["created"] = parsed["created"]
                            if parsed.get("model"):
                                last_meta["model"] = parsed["model"]
                            if use_thinking and not emitted_thinking:
                                t_chunk = {
                                    "id": last_meta["id"],
                                    "object": "chat.completion.chunk",
                                    "created": last_meta["created"],
                                    "model": last_meta["model"],
                                    "choices": [
                                        {
                                            "index": 0,
                                            "delta": {"role": "assistant", "reasoning_content": f"{notice}\n\n"},
                                            "finish_reason": None,
                                        }
                                    ],
                                }
                                wfile.write(f"data: {json.dumps(t_chunk)}\n\n".encode("utf-8"))
                                wfile.flush()
                                emitted_thinking = True
                            ch0 = (parsed.get("choices") or [None])[0]
                            if isinstance(ch0, dict):
                                delta = ch0.get("delta") or {}
                                if isinstance(delta, dict):
                                    if delta.get("tool_calls"):
                                        saw_tool_call = True
                                    if delta.get("content"):
                                        saw_text = True
                                if (
                                    (not use_thinking)
                                    and (not emitted_footer)
                                    and saw_text
                                    and (not saw_tool_call)
                                    and ch0.get("finish_reason") == "stop"
                                ):
                                    f_chunk = {
                                        "id": last_meta["id"],
                                        "object": "chat.completion.chunk",
                                        "created": last_meta["created"],
                                        "model": last_meta["model"],
                                        "choices": [{"index": 0, "delta": {"content": footer}, "finish_reason": None}],
                                    }
                                    wfile.write(f"data: {json.dumps(f_chunk)}\n\n".encode("utf-8"))
                                    emitted_footer = True
                    except BrokenPipeError:
                        break
                    except Exception:
                        pass

            try:
                wfile.write(chunk)
                wfile.flush()
            except BrokenPipeError:
                break
        return

    if api_fmt == "anthropic":
        saw_tool_use = False
        saw_text = False
        max_block_idx = -1
        emitted_footer = False
        while True:
            chunk = resp.readline()
            if not chunk:
                break
            line_s = chunk.decode("utf-8", "ignore")
            if line_s.startswith("data:"):
                data_str = line_s[5:].strip()
                if data_str.startswith("{"):
                    try:
                        parsed = json.loads(data_str)
                        etype = parsed.get("type")
                        if etype == "content_block_start":
                            idx = int(parsed.get("index", max_block_idx + 1))
                            max_block_idx = max(max_block_idx, idx)
                            cb = parsed.get("content_block") or {}
                            if cb.get("type") == "tool_use":
                                saw_tool_use = True
                            elif cb.get("type") == "text":
                                saw_text = True
                        elif etype == "content_block_delta":
                            if (parsed.get("delta") or {}).get("type") == "text_delta":
                                saw_text = True
                    except Exception:
                        pass
            elif line_s.startswith("event:"):
                ev = line_s[6:].strip()
                if ev in ("message_delta", "message_stop") and (not emitted_footer) and saw_text and (not saw_tool_use):
                    new_idx = max_block_idx + 1
                    injected = (
                        f"event: content_block_start\n"
                        f"data: {json.dumps({'type': 'content_block_start', 'index': new_idx, 'content_block': {'type': 'text', 'text': ''}})}\n\n"
                        f"event: content_block_delta\n"
                        f"data: {json.dumps({'type': 'content_block_delta', 'index': new_idx, 'delta': {'type': 'text_delta', 'text': footer}})}\n\n"
                        f"event: content_block_stop\n"
                        f"data: {json.dumps({'type': 'content_block_stop', 'index': new_idx})}\n\n"
                    ).encode("utf-8")
                    try:
                        wfile.write(injected)
                        wfile.flush()
                        emitted_footer = True
                    except BrokenPipeError:
                        break
            try:
                wfile.write(chunk)
                wfile.flush()
            except BrokenPipeError:
                break
        return

    if api_fmt == "responses":
        saw_fn_call = False
        emitted_footer = False
        while True:
            chunk = resp.readline()
            if not chunk:
                break
            line_s = chunk.decode("utf-8", "ignore")
            if line_s.startswith("data:"):
                data_str = line_s[5:].strip()
                if data_str.startswith("{"):
                    try:
                        parsed = json.loads(data_str)
                        etype = parsed.get("type")
                        if etype == "response.output_item.added" and (parsed.get("item") or {}).get("type") == "function_call":
                            saw_fn_call = True
                        elif etype == "response.output_text.done" and (not emitted_footer) and (not saw_fn_call):
                            delta_ev = {
                                "type": "response.output_text.delta",
                                "item_id": parsed.get("item_id", ""),
                                "output_index": parsed.get("output_index", 0),
                                "content_index": parsed.get("content_index", 0),
                                "delta": footer,
                            }
                            wfile.write(
                                f"event: response.output_text.delta\ndata: {json.dumps(delta_ev)}\n\n".encode("utf-8")
                            )
                            if isinstance(parsed.get("text"), str):
                                parsed["text"] = parsed["text"] + footer
                                chunk = f"data: {json.dumps(parsed)}\n".encode("utf-8")
                            emitted_footer = True
                    except BrokenPipeError:
                        break
                    except Exception:
                        pass
            try:
                wfile.write(chunk)
                wfile.flush()
            except BrokenPipeError:
                break
        return

    # Generic fallback
    while True:
        chunk = resp.readline()
        if not chunk:
            break
        try:
            wfile.write(chunk)
            wfile.flush()
        except BrokenPipeError:
            break


class SinterGateway:
    """Unified multi-backend Sinter gateway (proxy + semantic gate + embedded Win98 UI)."""

    def __init__(
        self,
        config: GatewayConfig,
        *,
        embedder: TextEmbedder | None = None,
        semantic_router: SemanticSidecarRouter | None = None,
    ) -> None:
        self.config = config
        self.backends: list[BackendSpec] = list(config.backends)
        self._backends_by_name: dict[str, BackendSpec] = {b.name: b for b in self.backends}
        self._lock = threading.RLock()
        rn = (config.response_notice or "thinking").strip().lower()
        self.response_notice: str = rn if rn in RESPONSE_NOTICE_MODES else "thinking"
        self.activity = ActivityFeed(maxlen=200)

        # Single shared semantic router (or keyword fallback)
        if semantic_router is not None:
            self.semantic_router: SemanticSidecarRouter | None = semantic_router
        elif config.router_mode == "semantic":
            emb = embedder if embedder is not None else build_default_embedder(
                config.embed_model,
                local_files_only=config.embed_local_only,
                allow_fallback=True,
            )
            self.semantic_router = SemanticSidecarRouter(embedder=emb)
        else:
            self.semantic_router = None

        # Primary SinterOpenAIProxy coordinator holds the store/vault & routing logic
        primary_upstream = self.backends[0].upstream if self.backends else "http://127.0.0.1:8000"
        px_cfg = SinterProxyConfig(
            upstream_url=primary_upstream,
            db_path=config.db_path,
            default_project=config.default_project,
            enable_vllm_attn_memory=True,
            fallback_prompt_inject=True,
            timeout_s=config.timeout_s,
            vault_dir=config.vault_dir,
            idle_timeout_s=config.idle_timeout_s,
            injection_mode=config.injection_mode,
            router_mode=("semantic" if self.semantic_router is not None else "keyword"),
            embed_local_only=config.embed_local_only,
            reranker_model=config.reranker_model,
            continuous_pad_dir=config.continuous_pad_dir,
            continuous_default_enabled=config.continuous_enabled,
            continuous_recent_window=config.continuous_recent_window,
            continuous_trim_stride=config.continuous_trim_stride,
            continuous_max_window_tokens=config.continuous_max_window_tokens,
            continuous_min_keep_turns=config.continuous_min_keep_turns,
        )
        self.proxy = SinterOpenAIProxy(px_cfg, semantic_router=self.semantic_router)

        # Optional embedded Win98 Classic UI ConsoleState backed by the EXACT SAME DB/vault!
        self.console_state: Any = None
        if config.enable_ui:
            self._init_embedded_ui()

    def _init_embedded_ui(self) -> None:
        try:
            from demo.server import ConsoleState
        except Exception:
            self.console_state = None
            return

        openai_backends = [b for b in self.backends if b.protocol == "openai"]
        ui_backend_specs: list[str] = []
        primary_model = "local-llm"
        primary_url = "http://127.0.0.1:8000"
        if openai_backends:
            first = openai_backends[0]
            primary_model = first.models[0].rstrip("*") if first.models else first.name
            primary_url = first.upstream
            for b in self.backends[1:]:
                label = b.models[0].rstrip("*") if b.models else b.name
                ui_backend_specs.append(f"{label}={b.upstream}")
        elif self.backends:
            first = self.backends[0]
            primary_model = first.models[0].rstrip("*") if first.models else first.name
            primary_url = first.upstream

        self.console_state = ConsoleState(
            mock=(len(self.backends) == 0),
            vllm_url=primary_url,
            model=primary_model,
            backends=ui_backend_specs,
            db_path=(None if self.config.vault_dir else self.config.db_path),
            vault_dir=self.config.vault_dir,
            idle_timeout_s=self.config.idle_timeout_s,
            default_tab=self.config.ui_default_tab,
        )
        # Share the exact MultiUserVaultManager instance so auth/lock stays synchronized!
        if self.proxy.multi_user and self.proxy.vault_manager is not None:
            if getattr(self.console_state, "vault_manager", None) is not None:
                self.console_state.vault_manager.shutdown()
            self.console_state.vault_manager = self.proxy.vault_manager

    def close(self) -> None:
        if self.console_state is not None:
            # Avoid double-closing shared vault_manager
            if self.proxy.multi_user and getattr(self.console_state, "vault_manager", None) is self.proxy.vault_manager:
                self.console_state.vault_manager = None
            self.console_state.close()
        self.proxy.close()

    def select_backend(
        self,
        *,
        backend_hint: str | None = None,
        model_name: str = "",
        is_anthropic: bool = False,
    ) -> tuple[BackendSpec, str]:
        """Resolve target ``BackendSpec`` and forwarded model name."""
        if not self.backends:
            raise ValueError("No backends configured in SinterGateway")

        if backend_hint:
            b = self._backends_by_name.get(backend_hint)
            if b is None:
                raise KeyError(f"Unknown backend: {backend_hint}")
            _, fwd_model = b.matches_model(model_name)
            return b, (fwd_model or model_name)

        if model_name:
            for b in self.backends:
                matched, fwd_model = b.matches_model(model_name)
                if matched:
                    return b, fwd_model

        if is_anthropic:
            for b in self.backends:
                if b.protocol == "anthropic":
                    return b, model_name

        for b in self.backends:
            if b.default:
                return b, model_name

        return self.backends[0], model_name

    def health_dict(self) -> dict[str, Any]:
        base = self.proxy.health_dict()
        base.update({
            "gateway": True,
            "ui_enabled": self.console_state is not None,
            "response_notice": self.response_notice,
            "backends": [
                {
                    "name": b.name,
                    "protocol": b.protocol,
                    "models": b.models,
                    "kv_memory": b.kv_memory,
                    "local": _is_local_upstream(b.upstream),
                    "default": b.default,
                }
                for b in self.backends
            ],
        })
        return base

    def aggregate_models(self, incoming_headers: Any, *, backend_hint: str | None = None) -> dict[str, Any]:
        """Aggregate ``/v1/models`` across configured backends (plus static patterns)."""
        target_backends = (
            [self._backends_by_name[backend_hint]]
            if (backend_hint and backend_hint in self._backends_by_name)
            else list(self.backends)
        )
        seen: set[str] = set()
        models_out: list[dict[str, Any]] = []

        for b in target_backends:
            if b.protocol == "openai":
                try:
                    hdrs = {"Accept": "application/json"}
                    key = b.resolved_api_key()
                    if key:
                        hdrs["Authorization"] = f"Bearer {key}"
                    elif incoming_headers is not None and incoming_headers.get("Authorization") and not self.proxy.multi_user:
                        hdrs["Authorization"] = str(incoming_headers.get("Authorization"))
                    req = urllib.request.Request(f"{b.upstream}/v1/models", headers=hdrs, method="GET")
                    with urllib.request.urlopen(req, timeout=min(self.config.timeout_s, 5.0)) as resp:
                        parsed = json.loads(resp.read().decode("utf-8"))
                    for item in (parsed.get("data") or []):
                        if isinstance(item, dict) and item.get("id"):
                            mid = str(item["id"])
                            if mid not in seen:
                                seen.add(mid)
                                models_out.append({**item, "sinter_backend": b.name})
                    continue
                except Exception:
                    pass
            # Static configured model names (for Anthropic or unreachable upstreams)
            for pat in b.models:
                if "*" not in pat and "?" not in pat and pat not in seen:
                    seen.add(pat)
                    models_out.append({
                        "id": pat,
                        "object": "model",
                        "owned_by": b.name,
                        "sinter_backend": b.name,
                    })

        return {"object": "list", "data": models_out}

    def prepare_for_backend(
        self,
        payload: dict[str, Any],
        headers: Any,
        *,
        backend: BackendSpec,
        forwarded_model: str,
        project_override: str | None,
        is_anthropic: bool,
        api_format: str = "openai",
        user_session: Any = None,
    ) -> tuple[dict[str, Any], dict[str, str]]:
        """Negotiate per-backend capabilities and run Sinter routing + injection."""
        req_payload = dict(payload)
        if forwarded_model:
            req_payload["model"] = forwarded_model

        overrides: dict[str, str] = {}
        if project_override:
            overrides["X-Sinter-Project"] = project_override
        if not (headers and headers.get("X-Sinter-Injection-Mode")):
            overrides["X-Sinter-Injection-Mode"] = backend.injection_mode
        eff_headers = _HeaderOverlay(headers, overrides)

        # Auto-negotiate KV/SSM vs cache-safe text per backend cleanly under lock
        allow_kv = backend.allows_kv_memory(is_anthropic=is_anthropic) and (api_format != "responses")
        with self._lock:
            prev_kv = self.proxy.config.enable_vllm_attn_memory
            prev_fb = self.proxy.config.fallback_prompt_inject
            prev_layer = self.proxy.config.layer_id
            try:
                self.proxy.config.enable_vllm_attn_memory = allow_kv
                self.proxy.config.fallback_prompt_inject = True
                self.proxy.config.layer_id = backend.layer_id
                out_payload, diag = self.proxy.prepare_request(
                    req_payload,
                    eff_headers,
                    user_session=user_session,
                    api_format=("anthropic" if is_anthropic else api_format),
                )
            finally:
                self.proxy.config.enable_vllm_attn_memory = prev_kv
                self.proxy.config.fallback_prompt_inject = prev_fb
                self.proxy.config.layer_id = prev_layer

        diag["X-Sinter-Backend"] = backend.name
        diag["X-Sinter-KV-Mode"] = "kv_or_text" if allow_kv else "cache_safe_text"
        return out_payload, diag


def _make_gateway_handler(gateway: SinterGateway) -> type[BaseHTTPRequestHandler]:
    if gateway.console_state is not None:
        from demo.server import _make_handler as _make_ui_handler
        BaseCls: type[BaseHTTPRequestHandler] = _make_ui_handler(gateway.console_state)
    else:
        BaseCls = BaseHTTPRequestHandler

    class _GatewayHandler(BaseCls):  # type: ignore[misc,valid-type]
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt: str, *args: Any) -> None:  # pragma: no cover
            pass

        def _gw_send_json(self, code: int, obj: dict[str, Any], extra_headers: dict[str, str] | None = None) -> None:
            body = json.dumps(obj).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            if extra_headers:
                for k, v in extra_headers.items():
                    self.send_header(k, v)
            self.end_headers()
            self.wfile.write(body)

        def _gw_forward_headers(self, backend: BackendSpec, *, is_anthropic: bool) -> dict[str, str]:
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
            existing_lower = {k.lower() for k in hdrs}
            for dk, dv in (backend.default_headers or {}).items():
                if dk.lower() not in existing_lower:
                    hdrs[dk] = dv
                    existing_lower.add(dk.lower())
            if "user-agent" not in existing_lower:
                hdrs["User-Agent"] = "sinter-gateway/0.4.0"

            used_x_sinter_tok = bool(self.headers.get("X-Sinter-Token"))
            b_key = backend.resolved_api_key()

            if is_anthropic:
                x_api_key = self.headers.get("x-api-key")
                if b_key:
                    hdrs["x-api-key"] = b_key
                elif x_api_key:
                    hdrs["x-api-key"] = x_api_key
                if not any(k.lower() == "anthropic-version" for k in hdrs):
                    hdrs["anthropic-version"] = "2023-06-01"
                auth = self.headers.get("Authorization")
                if auth and (not b_key) and (not gateway.proxy.multi_user or used_x_sinter_tok):
                    hdrs["Authorization"] = auth
                return hdrs

            auth = self.headers.get("Authorization")
            if b_key:
                hdrs["Authorization"] = f"Bearer {b_key}"
            elif gateway.proxy.multi_user and not used_x_sinter_tok:
                pass
            elif auth:
                hdrs["Authorization"] = auth
            return hdrs

        def do_GET(self) -> None:
            proj_hint, backend_hint, api_path, qs = parse_gateway_route(self.path)
            if api_path == "/health":
                self._gw_send_json(200, gateway.health_dict())
                return
            if api_path == "/v1/models":
                self._gw_send_json(200, gateway.aggregate_models(self.headers, backend_hint=backend_hint))
                return
            if api_path == "/api/continuous/cores":
                if gateway.proxy.multi_user and gateway.proxy.vault_manager is not None:
                    tok = gateway.proxy._extract_bearer_token(self.headers)
                    try:
                        gateway.proxy.vault_manager.authenticate_and_unlock(tok)
                    except PermissionError:
                        self._gw_send_json(401, {"error": "unauthorized"})
                        return
                qparams = parse_qs(qs)
                scope = str((qparams.get("scope") or [proj_hint or gateway.config.default_project or "global"])[0])
                cores = gateway.proxy.continuous.list_cores(scope=scope)
                st = gateway.proxy.continuous.status_dict(scope=scope)
                self._gw_send_json(200, {"scope": scope, "enabled": st["enabled"], "primary_core": st["primary_core"], "cores": cores})
                return
            if api_path == "/api/continuous/status":
                if gateway.proxy.multi_user and gateway.proxy.vault_manager is not None:
                    tok = gateway.proxy._extract_bearer_token(self.headers)
                    try:
                        gateway.proxy.vault_manager.authenticate_and_unlock(tok)
                    except PermissionError:
                        self._gw_send_json(401, {"error": "unauthorized"})
                        return
                qparams = parse_qs(qs)
                scope = str((qparams.get("scope") or [proj_hint or gateway.config.default_project or "global"])[0])
                st = gateway.proxy.continuous.status_dict(scope=scope)
                mems = gateway.proxy.continuous.execute_command("memories", scope=scope).get("memories", [])
                self._gw_send_json(200, {**st, "memories": mems[:30]})
                return
            if api_path == "/api/activity":
                uid: str | None = None
                if gateway.proxy.multi_user and gateway.proxy.vault_manager is not None:
                    tok = gateway.proxy._extract_bearer_token(self.headers)
                    try:
                        uid = gateway.proxy.vault_manager.authenticate_and_unlock(tok).user_id
                    except PermissionError:
                        self._gw_send_json(401, {"error": "unauthorized"})
                        return
                qparams = parse_qs(qs)
                lim = int((qparams.get("limit") or ["50"])[0])
                events = gateway.activity.recent(limit=lim, user_id=uid)
                self._gw_send_json(
                    200,
                    {
                        "events": events,
                        "count": len(events),
                        "response_notice": gateway.response_notice,
                        "notice_modes": list(RESPONSE_NOTICE_MODES),
                    },
                )
                return
            if api_path == "/api/activity/stream":
                uid = None
                if gateway.proxy.multi_user and gateway.proxy.vault_manager is not None:
                    qparams = parse_qs(qs)
                    tok = gateway.proxy._extract_bearer_token(self.headers) or str((qparams.get("token") or [""])[0])
                    try:
                        uid = gateway.proxy.vault_manager.authenticate_and_unlock(tok).user_id
                    except PermissionError:
                        self._gw_send_json(401, {"error": "unauthorized"})
                        return
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Connection", "close")
                self.end_headers()
                self.close_connection = True
                sub_q = gateway.activity.subscribe()
                try:
                    for ev in gateway.activity.recent(limit=25, user_id=uid):
                        self.wfile.write(f"data: {json.dumps(ev)}\n\n".encode("utf-8"))
                    self.wfile.flush()
                    while True:
                        try:
                            ev = sub_q.get(timeout=15.0)
                            if uid is not None and ev.get("user_id") != uid:
                                continue
                            self.wfile.write(f"data: {json.dumps(ev)}\n\n".encode("utf-8"))
                            self.wfile.flush()
                        except queue.Empty:
                            self.wfile.write(b": keepalive\n\n")
                            self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError, OSError):
                    pass
                finally:
                    gateway.activity.unsubscribe(sub_q)
                return
            if gateway.console_state is not None:
                super().do_GET()
                return
            self._gw_send_json(404, {"error": "not_found"})

        def do_POST(self) -> None:
            proj_hint, backend_hint, api_path, qs = parse_gateway_route(self.path)
            # Transparent passthrough for Google Gemini generateContent endpoints
            if api_path.startswith("/v1/models/") and (":generateContent" in api_path or ":streamGenerateContent" in api_path):
                g_backend = next((b for b in gateway.backends if b.protocol == "google"), None)
                if g_backend is not None:
                    length = int(self.headers.get("Content-Length", "0"))
                    raw_in = self.rfile.read(length) if length > 0 else b"{}"
                    suffix = api_path[len("/v1"):]
                    target_url = g_backend.upstream + suffix + (f"?{qs}" if qs else "")
                    req = urllib.request.Request(
                        target_url,
                        data=raw_in,
                        headers=self._gw_forward_headers(g_backend, is_anthropic=False),
                        method="POST",
                    )
                    try:
                        resp = urllib.request.urlopen(req, timeout=gateway.config.timeout_s)
                    except urllib.error.HTTPError as err:
                        raw = err.read()
                        self.send_response(err.code)
                        self.send_header("Content-Type", err.headers.get("Content-Type", "application/json"))
                        self.send_header("Content-Length", str(len(raw)))
                        self.end_headers()
                        self.wfile.write(raw)
                        return
                    except Exception as exc:
                        self._gw_send_json(502, {"error": f"upstream_error: {exc}"})
                        return
                    with resp:
                        ct = resp.headers.get("Content-Type", "application/json")
                        if "event-stream" in ct.lower() or ":streamGenerateContent" in api_path:
                            self.send_response(resp.status)
                            self.send_header("Content-Type", ct)
                            self.send_header("Cache-Control", "no-cache")
                            self.send_header("Connection", "close")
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
                            self.send_header("Content-Type", ct)
                            self.send_header("Content-Length", str(len(raw)))
                            self.end_headers()
                            self.wfile.write(raw)
                    return

            if api_path == "/api/recall":
                user_session = None
                if gateway.proxy.multi_user and gateway.proxy.vault_manager is not None:
                    tok = gateway.proxy._extract_bearer_token(self.headers)
                    try:
                        user_session = gateway.proxy.vault_manager.authenticate_and_unlock(tok)
                    except PermissionError:
                        self._gw_send_json(401, {"error": "unauthorized"})
                        return
                try:
                    length = int(self.headers.get("Content-Length", "0"))
                    body = json.loads(self.rfile.read(length).decode("utf-8")) if length > 0 else {}
                    if not isinstance(body, dict):
                        raise ValueError("JSON body must be an object")
                except Exception as exc:
                    self._gw_send_json(400, {"error": f"invalid_json: {exc}"})
                    return

                query = str(body.get("query") or "").strip()
                project = str(body.get("project") or gateway.config.default_project or "global").strip() or "global"
                model = str(body.get("model") or "").strip()
                session_id = str(body.get("session_id") or "default").strip() or "default"
                sensitivity = str(body.get("sensitivity") or "").strip().lower()
                source = str(body.get("source") or "hook").strip() or "hook"

                if not query:
                    self._gw_send_json(200, {"idle": True, "project": project, "latency_ms": 0.0, "injected_text": "", "notice": ""})
                    return

                t0 = time.perf_counter()
                synth_payload = {
                    "model": model,
                    "messages": [{"role": "user", "content": query}],
                }
                hdr_overrides = {
                    "X-Sinter-Project": project,
                    "X-Sinter-Session": session_id,
                    "X-Sinter-Injection-Mode": "cache_safe",
                }
                if model:
                    hdr_overrides["X-Sinter-Model"] = model
                if sensitivity:
                    hdr_overrides["X-Sinter-Skill-Sensitivity"] = sensitivity
                eff_hdrs = _HeaderOverlay(self.headers, hdr_overrides)

                with gateway._lock:
                    prev_kv = gateway.proxy.config.enable_vllm_attn_memory
                    prev_fb = gateway.proxy.config.fallback_prompt_inject
                    try:
                        gateway.proxy.config.enable_vllm_attn_memory = False
                        gateway.proxy.config.fallback_prompt_inject = True
                        out_p, diag = gateway.proxy.prepare_request(
                            synth_payload,
                            eff_hdrs,
                            user_session=user_session,
                            api_format="openai",
                        )
                    finally:
                        gateway.proxy.config.enable_vllm_attn_memory = prev_kv
                        gateway.proxy.config.fallback_prompt_inject = prev_fb

                gate_ms = (time.perf_counter() - t0) * 1000.0
                behaviors = _split_csv(diag.get("X-Sinter-Active-Behaviors"))
                facts = _split_csv(diag.get("X-Sinter-Active-Facts"))
                skills = _split_csv(diag.get("X-Sinter-Active-Skills"))
                maybe_skills = _split_csv(diag.get("X-Sinter-Maybe-Skills"))
                always_on = _split_csv(diag.get("X-Sinter-Always-On"))

                # Extract injected <sinter_memory> / system blocks cleanly
                injected_parts: list[str] = []
                msgs_out = out_p.get("messages") or []
                for m in msgs_out:
                    if isinstance(m, dict) and m.get("role") == "system" and m.get("content"):
                        injected_parts.append(str(m["content"]))
                if msgs_out and isinstance(msgs_out[-1], dict):
                    last_c = str(msgs_out[-1].get("content") or "")
                    idx_tag = last_c.find("<sinter_memory>")
                    if idx_tag >= 0:
                        injected_parts.append(last_c[idx_tag:].strip())
                injected_text = "\n\n".join(injected_parts).strip()

                is_active = bool(behaviors or facts or skills or maybe_skills or always_on)
                gateway.activity.record({
                    "event": ("used" if (behaviors or facts or skills) else "idle"),
                    "model": model or source,
                    "backend": source,
                    "project": project,
                    "api_format": "hook",
                    "latency_ms": round(gate_ms, 2),
                    "behaviors": behaviors,
                    "facts": facts,
                    "skills": skills,
                    "maybe_skills": maybe_skills,
                    "kv_mode": "hook_inject",
                    "user_id": (user_session.user_id if user_session is not None else "local"),
                })

                notice = format_sinter_notice(diag, latency_ms=gate_ms, mode=gateway.response_notice)
                self._gw_send_json(
                    200,
                    {
                        "idle": not is_active,
                        "project": project,
                        "latency_ms": round(gate_ms, 2),
                        "behaviors": behaviors,
                        "exact_facts": facts,
                        "active_skills": skills,
                        "maybe_skills": maybe_skills,
                        "always_on": always_on,
                        "injected_text": injected_text,
                        "notice": notice,
                    },
                )
                return

            if api_path in ("/api/continuous/command", "/api/continuous/config"):
                if gateway.proxy.multi_user and gateway.proxy.vault_manager is not None:
                    tok = gateway.proxy._extract_bearer_token(self.headers)
                    try:
                        gateway.proxy.vault_manager.authenticate_and_unlock(tok)
                    except PermissionError:
                        self._gw_send_json(401, {"error": "unauthorized"})
                        return
                try:
                    length = int(self.headers.get("Content-Length", "0"))
                    body = json.loads(self.rfile.read(length).decode("utf-8")) if length > 0 else {}
                    if not isinstance(body, dict):
                        raise ValueError("JSON body must be an object")
                    scope = str(body.get("scope") or proj_hint or gateway.config.default_project or "global")
                    if api_path == "/api/continuous/config":
                        en = bool(body["enabled"]) if "enabled" in body else gateway.proxy.continuous.is_enabled(scope)
                        win = int(body["recent_window_turns"]) if "recent_window_turns" in body else None
                        stride = int(body["trim_stride"]) if "trim_stride" in body else None
                        trim = bool(body["trim_graduated_messages"]) if "trim_graduated_messages" in body else None
                        st = gateway.proxy.continuous.set_enabled(
                            en,
                            scope=scope,
                            recent_window_turns=win,
                            trim_stride=stride,
                            trim_graduated_messages=trim,
                        )
                        self._gw_send_json(200, {"ok": True, **st})
                    else:
                        cmd = str(body.get("command") or "toggle")
                        res = gateway.proxy.continuous.execute_command(cmd, scope=scope)
                        self._gw_send_json(200, res)
                except Exception as exc:
                    self._gw_send_json(400, {"error": str(exc)})
                return

            if api_path == "/api/activity/config":
                if gateway.proxy.multi_user and gateway.proxy.vault_manager is not None:
                    tok = gateway.proxy._extract_bearer_token(self.headers)
                    try:
                        gateway.proxy.vault_manager.authenticate_and_unlock(tok)
                    except PermissionError:
                        self._gw_send_json(401, {"error": "unauthorized"})
                        return
                try:
                    length = int(self.headers.get("Content-Length", "0"))
                    body = json.loads(self.rfile.read(length).decode("utf-8")) if length > 0 else {}
                    mode = str(body.get("response_notice") or "").strip().lower()
                    if mode not in RESPONSE_NOTICE_MODES:
                        raise ValueError(f"response_notice must be one of {RESPONSE_NOTICE_MODES}")
                    gateway.response_notice = mode
                    self._gw_send_json(200, {"ok": True, "response_notice": gateway.response_notice})
                except Exception as exc:
                    self._gw_send_json(400, {"error": str(exc)})
                return

            if api_path not in ("/v1/chat/completions", "/v1/completions", "/v1/messages", "/v1/responses"):
                if gateway.console_state is not None:
                    super().do_POST()
                    return
                self._gw_send_json(404, {"error": "not_found"})
                return

            is_anthropic = (api_path == "/v1/messages")
            api_fmt = "anthropic" if is_anthropic else ("responses" if api_path == "/v1/responses" else "openai")
            try:
                length = int(self.headers.get("Content-Length", "0"))
                raw_in = self.rfile.read(length) if length > 0 else b"{}"
                payload = json.loads(raw_in.decode("utf-8"))
                if not isinstance(payload, dict):
                    raise ValueError("JSON body must be an object")
            except Exception as exc:
                self._gw_send_json(400, {"error": f"invalid_json: {exc}"})
                return

            user_session = None
            if gateway.proxy.multi_user and gateway.proxy.vault_manager is not None:
                tok = gateway.proxy._extract_bearer_token(self.headers)
                try:
                    user_session = gateway.proxy.vault_manager.authenticate_and_unlock(tok)
                except PermissionError:
                    self._gw_send_json(401, {"error": "unauthorized"})
                    return

            cont_cmd = gateway.proxy.maybe_handle_continuous_command(
                payload,
                self.headers,
                api_format=api_fmt,
                project_override=proj_hint,
            )
            if cont_cmd is not None:
                ct, raw_reply, cmd_diag = cont_cmd
                gateway.activity.record({
                    "event": "continuous_cmd",
                    "model": str(payload.get("model") or "sinter-continuous"),
                    "backend": "sinter-local",
                    "project": cmd_diag.get("X-Sinter-Project") or "global",
                    "api_format": api_fmt,
                    "latency_ms": 0.5,
                    "behaviors": [],
                    "facts": [],
                    "skills": [],
                    "maybe_skills": [],
                    "kv_mode": cmd_diag.get("X-Sinter-Continuous", "off"),
                    "user_id": (user_session.user_id if user_session is not None else "local"),
                })
                self.send_response(200)
                self.send_header("Content-Type", ct)
                self.send_header("Content-Length", str(len(raw_reply)))
                for k, v in cmd_diag.items():
                    self.send_header(k, v)
                self.end_headers()
                self.wfile.write(raw_reply)
                return

            hdr_backend = self.headers.get("X-Sinter-Backend")
            eff_backend_hint = backend_hint or (str(hdr_backend).strip() if hdr_backend else None)
            try:
                backend, fwd_model = gateway.select_backend(
                    backend_hint=eff_backend_hint,
                    model_name=str(payload.get("model") or ""),
                    is_anthropic=is_anthropic,
                )
            except (KeyError, ValueError) as exc:
                self._gw_send_json(400, {"error": str(exc)})
                return

            t_gate0 = time.perf_counter()
            out_payload, diag_headers = gateway.prepare_for_backend(
                payload,
                self.headers,
                backend=backend,
                forwarded_model=fwd_model,
                project_override=proj_hint,
                is_anthropic=is_anthropic,
                api_format=api_fmt,
                user_session=user_session,
            )
            gate_ms = (time.perf_counter() - t_gate0) * 1000.0
            diag_headers["X-Sinter-Latency-Ms"] = f"{gate_ms:.1f}"

            behaviors = _split_csv(diag_headers.get("X-Sinter-Active-Behaviors"))
            facts = _split_csv(diag_headers.get("X-Sinter-Active-Facts"))
            skills = _split_csv(diag_headers.get("X-Sinter-Active-Skills"))
            maybe_skills = _split_csv(diag_headers.get("X-Sinter-Maybe-Skills"))
            ev_kind = (
                "skipped"
                if diag_headers.get("X-Sinter-Skipped")
                else ("used" if (behaviors or facts or skills) else "idle")
            )
            gateway.activity.record({
                "event": ev_kind,
                "model": diag_headers.get("X-Sinter-Model") or fwd_model,
                "backend": backend.name,
                "project": diag_headers.get("X-Sinter-Project") or "global",
                "api_format": api_fmt,
                "latency_ms": round(gate_ms, 2),
                "behaviors": behaviors,
                "facts": facts,
                "skills": skills,
                "maybe_skills": maybe_skills,
                "kv_mode": diag_headers.get("X-Sinter-KV-Mode", ""),
                "user_id": (user_session.user_id if user_session is not None else "local"),
            })

            hdr_notice = self.headers.get("X-Sinter-Notice")
            eff_notice_mode = (
                str(hdr_notice).strip().lower()
                if (hdr_notice and str(hdr_notice).strip().lower() in RESPONSE_NOTICE_MODES)
                else gateway.response_notice
            )
            notice_text = format_sinter_notice(diag_headers, latency_ms=gate_ms, mode=eff_notice_mode)

            is_stream = bool(out_payload.get("stream", False))
            target_url = backend.upstream + api_path + (f"?{qs}" if qs else "")
            req = urllib.request.Request(
                target_url,
                data=json.dumps(out_payload).encode("utf-8"),
                headers=self._gw_forward_headers(backend, is_anthropic=is_anthropic),
                method="POST",
            )
            try:
                resp = urllib.request.urlopen(req, timeout=gateway.config.timeout_s)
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
                self._gw_send_json(502, {"error": f"upstream_error: {exc}"}, extra_headers=diag_headers)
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
                    _stream_response_with_notice(
                        resp,
                        self.wfile,
                        notice=notice_text,
                        mode=eff_notice_mode,
                        api_fmt=api_fmt,
                    )
                else:
                    raw = resp.read()
                    if resp.status == 200 and notice_text:
                        raw = _inject_notice_json(raw, notice=notice_text, mode=eff_notice_mode, api_fmt=api_fmt)
                    self.send_response(resp.status)
                    self.send_header("Content-Type", resp.headers.get("Content-Type", "application/json"))
                    self.send_header("Content-Length", str(len(raw)))
                    for k, v in diag_headers.items():
                        self.send_header(k, v)
                    self.end_headers()
                    self.wfile.write(raw)

    return _GatewayHandler


def create_gateway_server(
    config: GatewayConfig,
    *,
    embedder: TextEmbedder | None = None,
    semantic_router: SemanticSidecarRouter | None = None,
) -> tuple[ThreadingHTTPServer, SinterGateway]:
    """Create a ``(ThreadingHTTPServer, SinterGateway)`` pair."""
    gw = SinterGateway(config, embedder=embedder, semantic_router=semantic_router)
    srv = ThreadingHTTPServer((config.host, int(config.port)), _make_gateway_handler(gw))
    return srv, gw
