# SPDX-License-Identifier: Apache-2.0
"""CPU end-to-end tests for Unified SinterGateway (sinter.toml, multi-backend
auto-negotiation, /p/<project> & /b/<backend> URL scoping, embedded Win98 UI),
thin stdio SinterMCPServer (sinter-mcp), and unified `sinter` CLI.
"""

from __future__ import annotations

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
import pathlib
import subprocess
import sys
import tempfile
import threading
import urllib.error
import urllib.request

ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import sinter
from universal_attn_memory import (
    BackendSpec,
    CompiledArtifactRef,
    GatewayConfig,
    HashNgramEmbedder,
    MultiUserVaultManager,
    ProjectConfig,
    SinterGateway,
    SinterMCPServer,
    SQLiteLessonStore,
    StoredLesson,
    SUPPORTED_HARNESSES,
    build_wrap_env,
    create_gateway_server,
    discover_backends,
    dump_example_toml,
    format_connect_snippet,
    format_shell_env,
    load_gateway_config,
    parse_backend_cli_spec,
    parse_gateway_route,
    run_interactive_setup,
)
from universal_attn_memory.hook_cli import handle_antigravity_hook, handle_claude_code_hook


def _start_mock_backend(model_id: str, *, mode: str = "openai") -> tuple[ThreadingHTTPServer, list[dict]]:
    captured: list[dict] = []

    class _Mock(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt, *args):
            pass

        def do_GET(self):
            if self.path == "/v1/models":
                body = json.dumps({"object": "list", "data": [{"id": model_id, "object": "model"}]}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            self.send_response(404)
            self.end_headers()

        def do_POST(self):
            ln = int(self.headers.get("Content-Length", "0"))
            payload = json.loads(self.rfile.read(ln).decode("utf-8"))
            captured.append({
                "path": self.path,
                "headers": {k.lower(): v for k, v in self.headers.items()},
                "payload": payload,
            })
            if payload.get("stream"):
                chunks = (
                    [
                        b'event: content_block_start\ndata: {"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}}\n\n',
                        b'event: content_block_delta\ndata: {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"anth-stream"}}\n\n',
                        b'event: content_block_stop\ndata: {"type":"content_block_stop","index":0}\n\n',
                        b'event: message_delta\ndata: {"type":"message_delta","delta":{"stop_reason":"end_turn"}}\n\n',
                        b'event: message_stop\ndata: {"type":"message_stop"}\n\n',
                    ]
                    if mode == "anthropic"
                    else [
                        b'data: {"id":"cmpl-1","object":"chat.completion.chunk","created":1,"model":"m","choices":[{"index":0,"delta":{"content":"oai-stream"},"finish_reason":null}]}\n\n',
                        b'data: {"id":"cmpl-1","object":"chat.completion.chunk","created":1,"model":"m","choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}\n\n',
                        b"data: [DONE]\n\n",
                    ]
                )
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Connection", "close")
                self.end_headers()
                self.close_connection = True
                for c in chunks:
                    self.wfile.write(c)
                    self.wfile.flush()
                return

            if mode == "anthropic":
                body = json.dumps({
                    "id": "msg_1",
                    "type": "message",
                    "role": "assistant",
                    "content": [{"type": "text", "text": f"reply-from-{model_id}"}],
                }).encode("utf-8")
            else:
                body = json.dumps({
                    "id": "chatcmpl_1",
                    "object": "chat.completion",
                    "choices": [{"index": 0, "message": {"role": "assistant", "content": f"reply-from-{model_id}"}}],
                }).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    srv = ThreadingHTTPServer(("127.0.0.1", 0), _Mock)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, captured


def _http_get(url: str, headers: dict[str, str] | None = None) -> tuple[int, str]:
    req = urllib.request.Request(url, headers=(headers or {}), method="GET")
    with urllib.request.urlopen(req, timeout=10.0) as r:
        return r.status, r.read().decode("utf-8")


def _http_post(url: str, payload: dict, headers: dict[str, str] | None = None) -> tuple[int, dict[str, str], str]:
    hdrs = {"Content-Type": "application/json"}
    if headers:
        hdrs.update(headers)
    req = urllib.request.Request(url, data=json.dumps(payload).encode("utf-8"), headers=hdrs, method="POST")
    with urllib.request.urlopen(req, timeout=10.0) as r:
        return r.status, dict(r.headers.items()), r.read().decode("utf-8")


def test_toml_route_parser_and_cli_connect() -> None:
    for sym in (
        "BackendSpec",
        "GatewayConfig",
        "SinterGateway",
        "SinterMCPServer",
        "create_gateway_server",
        "dump_example_toml",
        "load_gateway_config",
        "format_connect_snippet",
    ):
        assert hasattr(sinter, sym), f"sinter missing {sym}"

    assert parse_gateway_route("/v1/chat/completions") == (None, None, "/v1/chat/completions", "")
    assert parse_gateway_route("/p/my-repo/v1/chat/completions") == ("my-repo", None, "/v1/chat/completions", "")
    assert parse_gateway_route("/b/anthropic/v1/messages") == (None, "anthropic", "/v1/messages", "")
    assert parse_gateway_route("/p/stm32/b/local/v1/models?x=1") == ("stm32", "local", "/v1/models", "x=1")
    assert parse_gateway_route("/b/local/p/stm32/v1/chat/completions") == ("stm32", "local", "/v1/chat/completions", "")

    b = parse_backend_cli_spec("local=http://127.0.0.1:8080|nemochonk,local/*")
    assert b.name == "local" and b.upstream == "http://127.0.0.1:8080" and b.models == ["nemochonk", "local/*"]

    with tempfile.TemporaryDirectory() as td:
        toml_path = pathlib.Path(td) / "sinter.toml"
        p = subprocess.run(
            [sys.executable, "-m", "universal_attn_memory.cli", "init", "--out", str(toml_path), "--port", "8799"],
            cwd=str(ROOT), capture_output=True, text=True, check=True,
        )
        assert toml_path.exists()
        cfg = load_gateway_config(toml_path)
        assert cfg.port == 8799 and len(cfg.backends) == 3
        assert cfg.backends[0].name == "local" and cfg.backends[1].protocol == "anthropic"

    for h in SUPPORTED_HARNESSES:
        snip = format_connect_snippet(h, url="http://127.0.0.1:8770", project="my-repo", model="nemochonk")
        assert snip.strip(), f"empty snippet for {h}"
        if h == "mcp":
            assert "sinter-mcp" in snip
        elif h == "antigravity":
            assert "sinter-hook antigravity" in snip and "my-repo" in snip
        else:
            assert "/p/my-repo" in snip

    p_help = subprocess.run(
        [sys.executable, "-m", "universal_attn_memory.cli", "--help"],
        cwd=str(ROOT), capture_output=True, text=True, check=True,
    )
    for sub in ("setup", "init", "serve", "env", "wrap", "mcp", "connect"):
        assert sub in p_help.stdout
    assert 'export ANTHROPIC_BASE_URL="http://127.0.0.1:8770/p/proj"' in format_shell_env(project="proj", shell="sh")
    assert 'set -gx OPENAI_BASE_URL "http://127.0.0.1:8770/p/proj/v1"' in format_shell_env(project="proj", shell="fish")
    assert '$env:OPENAI_BASE_URL = "http://127.0.0.1:8770/p/proj/v1"' in format_shell_env(project="proj", shell="powershell")
    print("[PASS] test_toml_route_parser_and_cli_connect")


def test_unified_gateway_end_to_end() -> None:
    """One gateway port serves Win98 UI + local vLLM (KV auto) + hosted OpenAI +
    hosted Anthropic (/v1/messages) + /p/<project> & /b/<backend> URL scoping."""
    srv_local, cap_local = _start_mock_backend("nemochonk-95b", mode="openai")
    srv_oai, cap_oai = _start_mock_backend("gpt-5", mode="openai")
    srv_anth, cap_anth = _start_mock_backend("claude-sonnet-4-5", mode="anthropic")

    with tempfile.TemporaryDirectory() as td:
        db_path = pathlib.Path(td) / "sinter.db"
        with SQLiteLessonStore(db_path) as db:
            db.put_project(ProjectConfig(project_id="sinter", name="Sinter"))
            db.put_project(ProjectConfig(project_id="stm32", name="STM32"))
            db.put(StoredLesson(
                lesson_id="PIN-GLOBAL",
                rule="Never include emojis in responses.",
                memory_type="behavior",
                project_id="global",
                pinned=True,
                applicable=["formatting"],
                metadata={"always_on": True},
            ))
            db.put(StoredLesson(
                lesson_id="BASH-RULE",
                rule="Always start Bash scripts with set -euo pipefail.",
                memory_type="behavior",
                project_id="sinter",
                applicable=["Write a bash script"],
                metadata={"gain_active": 2.5},
            ))
            db.put(StoredLesson(
                lesson_id="MCU-FACT",
                rule="Target microcontroller is STM32H743 at 480MHz.",
                memory_type="exact_fact",
                project_id="stm32",
                applicable=["Which microcontroller STM32H743"],
            ))
            # Compiled KV artifact exists ONLY for local nemochonk-95b!
            db.put_artifact_ref(CompiledArtifactRef(
                "BASH-RULE", "nemochonk-95b", 19, "art/bash.sinter.bin", "aa" * 32,
            ))

        cfg = GatewayConfig(
            host="127.0.0.1",
            port=0,
            db_path=str(db_path),
            default_project="global",
            router_mode="semantic",
            embed_model="hash",
            injection_mode="cache_safe",
            enable_ui=True,
            backends=[
                BackendSpec(
                    name="local",
                    upstream=f"http://127.0.0.1:{srv_local.server_port}",
                    protocol="openai",
                    models=["nemochonk-95b"],
                    kv_memory="auto",
                    default=True,
                ),
                BackendSpec(
                    name="openai",
                    upstream=f"http://127.0.0.1:{srv_oai.server_port}",
                    protocol="openai",
                    models=["gpt-*"],
                    api_key="sk-oai-test",
                    kv_memory="off",
                ),
                BackendSpec(
                    name="anthropic",
                    upstream=f"http://127.0.0.1:{srv_anth.server_port}",
                    protocol="anthropic",
                    models=["claude-sonnet-4-5", "claude-*"],
                    api_key="mock-anth-test",
                    kv_memory="off",
                ),
            ],
        )
        httpd, gw = create_gateway_server(cfg, embedder=HashNgramEmbedder())
        threading.Thread(target=httpd.serve_forever, daemon=True).start()
        gw_url = f"http://127.0.0.1:{httpd.server_port}"

        try:
            # 1. Embedded Win98 UI at / and /api/state on the EXACT SAME PORT!
            st, html = _http_get(gw_url + "/")
            assert st == 200 and "<html" in html.lower() and "sinter" in html.lower()
            st, st_json = _http_get(gw_url + "/api/state")
            assert st == 200 and "active_model_id" in json.loads(st_json)

            # 2. Unified /health and aggregated /v1/models across ALL 3 backends
            st, h_raw = _http_get(gw_url + "/health")
            h = json.loads(h_raw)
            assert st == 200 and h["gateway"] is True and h["ui_enabled"] is True and len(h["backends"]) == 3
            st, m_raw = _http_get(gw_url + "/v1/models")
            m_ids = {m["id"] for m in json.loads(m_raw)["data"]}
            assert {"nemochonk-95b", "gpt-5", "claude-sonnet-4-5"}.issubset(m_ids)

            # 3. Local backend with compiled artifact + header-free /p/sinter URL scoping -> AUTO KV!
            st, hdrs, body = _http_post(
                gw_url + "/p/sinter/v1/chat/completions",
                {"model": "nemochonk-95b", "messages": [{"role": "user", "content": "Write a bash script to clean logs"}]},
            )
            assert st == 200 and "reply-from-nemochonk-95b" in body
            assert hdrs["X-Sinter-Backend"] == "local"
            assert hdrs["X-Sinter-Project"] == "sinter"
            assert "BASH-RULE" in hdrs["X-Sinter-Active-Behaviors"]
            # BASH-RULE went to vllm_xargs.attn_memory (0 extra prompt tokens on user tail!)
            p_loc = cap_local[-1]["payload"]
            am_raw = p_loc["vllm_xargs"]["attn_memory"]
            assert isinstance(am_raw, str) and len(am_raw) <= 4096
            assert json.loads(am_raw)["ids"] == ["aa" * 32]
            assert "set -euo pipefail" not in json.dumps(p_loc["messages"])

            # 4. Same prompt sent to hosted OpenAI (gpt-5) via /p/sinter -> AUTO cache-safe text!
            st, hdrs, body = _http_post(
                gw_url + "/p/sinter/v1/chat/completions",
                {"model": "gpt-5", "messages": [{"role": "user", "content": "Write a bash script to clean logs"}]},
            )
            assert st == 200 and "reply-from-gpt-5" in body
            assert hdrs["X-Sinter-Backend"] == "openai"
            assert cap_oai[-1]["headers"].get("authorization") == "Bearer sk-oai-test"
            p_oai = cap_oai[-1]["payload"]
            assert "vllm_xargs" not in p_oai
            # Pinned rule in system prefix, dynamic bash rule in user tail <sinter_memory>!
            assert "Never include emojis" in p_oai["messages"][0]["content"]
            assert "<sinter_memory>" in p_oai["messages"][1]["content"]
            assert "set -euo pipefail" in p_oai["messages"][1]["content"]

            # 5. Header-free /p/stm32 + Anthropic /v1/messages -> zero bleed from sinter, STM32 fact fires!
            st, hdrs, body = _http_post(
                gw_url + "/p/stm32/v1/messages",
                {
                    "model": "claude-sonnet-4-5",
                    "max_tokens": 128,
                    "messages": [{"role": "user", "content": "Which microcontroller STM32H743 is used?"}],
                },
            )
            assert st == 200 and "reply-from-claude-sonnet-4-5" in body
            assert hdrs["X-Sinter-Backend"] == "anthropic"
            assert hdrs["X-Sinter-Project"] == "stm32"
            assert hdrs["X-Sinter-Active-Facts"] == "MCU-FACT"
            assert cap_anth[-1]["headers"].get("x-api-key") == "mock-anth-test"
            p_anth = cap_anth[-1]["payload"]
            assert "vllm_xargs" not in p_anth
            assert "Never include emojis" in p_anth["system"]
            assert "STM32H743 at 480MHz" in p_anth["messages"][0]["content"]
            assert "set -euo pipefail" not in json.dumps(p_anth)

            # 6. Explicit /b/anthropic + streaming SSE passthrough
            st, hdrs, body = _http_post(
                gw_url + "/b/anthropic/v1/messages",
                {"model": "claude-sonnet-4-5", "max_tokens": 64, "stream": True, "messages": [{"role": "user", "content": "Hi"}]},
            )
            assert st == 200 and "anth-stream" in body
        finally:
            httpd.shutdown()
            httpd.server_close()
            gw.close()
            for s in (srv_local, srv_oai, srv_anth):
                s.shutdown()
                s.server_close()

    print("[PASS] test_unified_gateway_end_to_end (UI + local KV auto + OpenAI + Anthropic + /p/<proj> + /b/<backend>)")


def test_gateway_multi_user_encrypted_vault() -> None:
    srv_anth, cap_anth = _start_mock_backend("claude-sonnet-4-5", mode="anthropic")

    with tempfile.TemporaryDirectory() as td:
        vault_dir = pathlib.Path(td) / "vaults"
        mgr = MultiUserVaultManager(vault_dir)
        _, alice_tok = mgr.create_user("alice")
        sess = mgr.authenticate_and_unlock(alice_tok)
        sess.store.put(StoredLesson(
            lesson_id="ALICE-SEC",
            rule="Alice's cluster codename is AURORA-42.",
            memory_type="exact_fact",
            applicable=["Alice cluster codename AURORA-42"],
        ))
        mgr.shutdown()

        cfg = GatewayConfig(
            host="127.0.0.1",
            port=0,
            vault_dir=str(vault_dir),
            enable_ui=True,
            backends=[
                BackendSpec(
                    name="anthropic",
                    upstream=f"http://127.0.0.1:{srv_anth.server_port}",
                    protocol="anthropic",
                    models=["claude-*"],
                    api_key="mock-anth-gw",
                    kv_memory="off",
                )
            ],
        )
        httpd, gw = create_gateway_server(cfg, embedder=HashNgramEmbedder())
        threading.Thread(target=httpd.serve_forever, daemon=True).start()
        gw_url = f"http://127.0.0.1:{httpd.server_port}"

        try:
            # Unauthenticated /v1/messages -> 401
            try:
                _http_post(
                    gw_url + "/v1/messages",
                    {"model": "claude-sonnet-4-5", "max_tokens": 32, "messages": [{"role": "user", "content": "Hi"}]},
                )
                raise AssertionError("Expected 401")
            except urllib.error.HTTPError as e:
                assert e.code == 401

            # Authenticated with X-Sinter-Token -> unlocks Alice, does NOT leak token upstream!
            st, hdrs, _ = _http_post(
                gw_url + "/v1/messages",
                {"model": "claude-sonnet-4-5", "max_tokens": 32, "messages": [{"role": "user", "content": "What is Alice cluster codename?"}]},
                headers={"X-Sinter-Token": alice_tok},
            )
            assert st == 200 and hdrs["X-Sinter-User"] == "alice" and hdrs["X-Sinter-Active-Facts"] == "ALICE-SEC"
            assert alice_tok not in json.dumps(cap_anth[-1]["headers"])
            assert "AURORA-42" in cap_anth[-1]["payload"]["messages"][0]["content"]

            # Embedded UI shares the exact same vault!
            st, raw = _http_get(gw_url + "/api/db/lessons", headers={"Authorization": f"Bearer {alice_tok}"})
            assert st == 200 and "ALICE-SEC" in raw
        finally:
            httpd.shutdown()
            httpd.server_close()
            gw.close()
            srv_anth.shutdown()
            srv_anth.server_close()

    print("[PASS] test_gateway_multi_user_encrypted_vault")


def test_mcp_stdio_and_encrypted_vault() -> None:
    with tempfile.TemporaryDirectory() as td:
        db_path = pathlib.Path(td) / "mcp.db"
        mcp = SinterMCPServer(db_path=str(db_path), embedder=HashNgramEmbedder())
        try:
            requests = [
                {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}},
                {"jsonrpc": "2.0", "method": "notifications/initialized"},
                {"jsonrpc": "2.0", "id": 2, "method": "ping"},
                {"jsonrpc": "2.0", "id": 3, "method": "tools/list"},
                {
                    "jsonrpc": "2.0",
                    "id": 4,
                    "method": "tools/call",
                    "params": {
                        "name": "sinter_remember",
                        "arguments": {
                            "lesson_id": "FACT-KEY",
                            "rule": "Staging port is 5439 on db-oak-04.",
                            "memory_type": "exact_fact",
                            "project": "ops",
                            "triggers": ["staging database port db-oak-04"],
                        },
                    },
                },
                {
                    "jsonrpc": "2.0",
                    "id": 5,
                    "method": "tools/call",
                    "params": {
                        "name": "sinter_recall",
                        "arguments": {"query": "What is the staging database port?", "project": "ops"},
                    },
                },
                {
                    "jsonrpc": "2.0",
                    "id": 6,
                    "method": "tools/call",
                    "params": {
                        "name": "sinter_recall",
                        "arguments": {"query": "Explain quantum tunneling briefly.", "project": "ops"},
                    },
                },
                {
                    "jsonrpc": "2.0",
                    "id": 7,
                    "method": "tools/call",
                    "params": {"name": "sinter_tune", "arguments": {"lesson_id": "FACT-KEY", "feedback": "fire_less"}},
                },
                {
                    "jsonrpc": "2.0",
                    "id": 8,
                    "method": "tools/call",
                    "params": {"name": "sinter_tune", "arguments": {"lesson_id": "FACT-KEY", "feedback": "fire_more"}},
                },
                {
                    "jsonrpc": "2.0",
                    "id": 9,
                    "method": "tools/call",
                    "params": {"name": "sinter_list", "arguments": {"project": "ops"}},
                },
                {
                    "jsonrpc": "2.0",
                    "id": 10,
                    "method": "tools/call",
                    "params": {"name": "sinter_forget", "arguments": {"lesson_id": "FACT-KEY", "mode": "archive"}},
                },
            ]
            inp = io.StringIO("\n".join(json.dumps(r) for r in requests) + "\n")
            out = io.StringIO()
            mcp.serve_stdio(inp, out)
            resps = {r["id"]: r for r in (json.loads(line) for line in out.getvalue().splitlines() if line.strip())}

            assert resps[1]["result"]["serverInfo"]["name"] == "sinter-mcp"
            assert resps[2]["result"] == {}
            tool_names = {t["name"] for t in resps[3]["result"]["tools"]}
            assert tool_names == {"sinter_recall", "sinter_remember", "sinter_tune", "sinter_forget", "sinter_list", "sinter_continuous"}

            r_rem = json.loads(resps[4]["result"]["content"][0]["text"])
            assert r_rem["ok"] is True and r_rem["lesson_id"] == "FACT-KEY"

            r_hit = json.loads(resps[5]["result"]["content"][0]["text"])
            assert r_hit["idle"] is False and r_hit["exact_facts"][0]["id"] == "FACT-KEY"

            r_idle = json.loads(resps[6]["result"]["content"][0]["text"])
            assert r_idle["idle"] is True and r_idle["exact_facts"] == [] and r_idle["behaviors"] == []

            r_less = json.loads(resps[7]["result"]["content"][0]["text"])
            r_more = json.loads(resps[8]["result"]["content"][0]["text"])
            assert r_less["custom_threshold"] > r_more["custom_threshold"]

            r_list = json.loads(resps[9]["result"]["content"][0]["text"])
            assert r_list["count"] == 1 and r_list["memories"][0]["id"] == "FACT-KEY"

            r_fgt = json.loads(resps[10]["result"]["content"][0]["text"])
            assert r_fgt["status"] == "archived"
        finally:
            mcp.close()

        # Encrypted multi-user vault MCP smoke check
        vdir = pathlib.Path(td) / "vaults"
        mgr = MultiUserVaultManager(vdir)
        _, bob_tok = mgr.create_user("bob")
        mgr.shutdown()

        mcp_v = SinterMCPServer(vault_dir=str(vdir), vault_token=bob_tok, embedder=HashNgramEmbedder())
        try:
            mcp_v.call_tool("sinter_remember", {"lesson_id": "BOB-1", "rule": "Bob prefers tabs.", "triggers": ["tabs"]})
            res = mcp_v.call_tool("sinter_list", {})
            assert res["count"] == 1 and res["memories"][0]["id"] == "BOB-1"
        finally:
            mcp_v.close()

    print("[PASS] test_mcp_stdio_and_encrypted_vault (JSON-RPC stdio + 5 tools + encrypted vault)")


def test_responses_api_title_skip_write_only_mcp_and_setup_consent() -> None:
    """Verify /v1/responses injection, title-generator auto-skip, default_headers,
    sinter-mcp --write-only, sinter wrap env, and explicit-consent sinter setup."""
    srv_oai, cap_oai = _start_mock_backend("gpt-5.6", mode="openai")

    with tempfile.TemporaryDirectory() as td:
        db_path = pathlib.Path(td) / "sinter.db"
        with SQLiteLessonStore(db_path) as db:
            db.put(StoredLesson(
                lesson_id="PIN-CAT",
                rule="The user's cats are named Tracer and Susie.",
                memory_type="exact_fact",
                project_id="global",
                pinned=True,
                applicable=["cats named Tracer Susie"],
            ))

        cfg = GatewayConfig(
            host="127.0.0.1",
            port=0,
            db_path=str(db_path),
            enable_ui=False,
            backends=[
                BackendSpec(
                    name="openai",
                    upstream=f"http://127.0.0.1:{srv_oai.server_port}",
                    protocol="openai",
                    models=["gpt-*"],
                    api_key="mock-oai-key",
                    kv_memory="off",
                    default_headers={"x-opencode-session": "ses_default"},
                )
            ],
        )
        httpd, gw = create_gateway_server(cfg, embedder=HashNgramEmbedder())
        threading.Thread(target=httpd.serve_forever, daemon=True).start()
        gw_url = f"http://127.0.0.1:{httpd.server_port}"

        try:
            # 1. OpenAI /v1/responses injects pinned memory & fills default_headers
            st, hdrs, _ = _http_post(
                gw_url + "/v1/responses",
                {
                    "model": "gpt-5.6",
                    "input": [
                        {"role": "developer", "content": "You are a coding assistant."},
                        {"role": "user", "content": "What are my cats named?"},
                    ],
                },
            )
            assert st == 200 and hdrs["X-Sinter-Active-Facts"] == "PIN-CAT"
            assert cap_oai[-1]["path"] == "/v1/responses"
            assert cap_oai[-1]["headers"].get("x-opencode-session") == "ses_default"
            assert "Tracer and Susie" in cap_oai[-1]["payload"]["input"][1]["content"]
            fires_after_real = gw.proxy.store.get("PIN-CAT").fire_count
            assert fires_after_real == 1

            # 1b. Unrelated prompt -> pinned=True fact does NOT fire (0 extra tokens!)
            st, hdrs_unrel, _ = _http_post(
                gw_url + "/v1/responses",
                {
                    "model": "gpt-5.6",
                    "input": [
                        {"role": "developer", "content": "You are a coding assistant."},
                        {"role": "user", "content": "Explain photosynthesis briefly."},
                    ],
                },
            )
            assert st == 200 and hdrs_unrel["X-Sinter-Active-Facts"] == ""
            assert "Tracer and Susie" not in json.dumps(cap_oai[-1]["payload"])
            assert gw.proxy.store.get("PIN-CAT").fire_count == fires_after_real

            # 1c. Mid-loop tool continuation -> skipped cleanly (zero re-gating / Thinking spam!)
            st, hdrs_tool, _ = _http_post(
                gw_url + "/v1/responses",
                {
                    "model": "gpt-5.6",
                    "input": [
                        {"role": "user", "content": "What are my cats named?"},
                        {"type": "function_call_output", "call_id": "c1", "output": "ok"},
                    ],
                },
            )
            assert st == 200 and hdrs_tool.get("X-Sinter-Skipped") == "tool_continuation"
            assert gw.proxy.store.get("PIN-CAT").fire_count == fires_after_real

            # 2. Internal title-generator call is skipped cleanly (0 injection, fire_count unchanged!)
            st, hdrs_skip, _ = _http_post(
                gw_url + "/v1/responses",
                {
                    "model": "gpt-5.6",
                    "input": [
                        {"role": "developer", "content": "You are a title generator. Output 3 words."},
                        {"role": "user", "content": "What are my cats named?"},
                    ],
                },
                headers={"x-opencode-session": "ses_custom"},
            )
            assert st == 200 and hdrs_skip.get("X-Sinter-Skipped") == "utility"
            assert cap_oai[-1]["headers"].get("x-opencode-session") == "ses_custom"
            assert "Tracer and Susie" not in json.dumps(cap_oai[-1]["payload"])
            assert gw.proxy.store.get("PIN-CAT").fire_count == fires_after_real
        finally:
            httpd.shutdown()
            httpd.server_close()
            gw.close()

        # 3. sinter-mcp --write-only hides sinter_recall while keeping write/tune tools
        mcp_wo = SinterMCPServer(db_path=str(db_path), embedder=HashNgramEmbedder(), write_only=True)
        try:
            tools = mcp_wo.handle_jsonrpc({"jsonrpc": "2.0", "id": 1, "method": "tools/list"})["result"]["tools"]
            names = {t["name"] for t in tools}
            assert "sinter_recall" not in names
            assert names == {"sinter_remember", "sinter_tune", "sinter_forget", "sinter_list", "sinter_continuous"}
        finally:
            mcp_wo.close()

        # 4. sinter wrap env builds header-free /p/<project> URLs
        wenv = build_wrap_env(gateway_url="http://127.0.0.1:8770", project="my-repo", base_env={})
        assert wenv["OPENAI_BASE_URL"] == "http://127.0.0.1:8770/p/my-repo/v1"
        assert wenv["ANTHROPIC_BASE_URL"] == "http://127.0.0.1:8770/p/my-repo"

        # 5. Explicit-consent sinter setup across OpenCode + Antigravity + Claude Code + Codex + Continue:
        oc_path = pathlib.Path(td) / "opencode.jsonc"
        agy_dir = pathlib.Path(td) / "gemini_config"
        agy_dir.mkdir()
        cc_path = pathlib.Path(td) / "claude_settings.json"
        cx_path = pathlib.Path(td) / "codex_config.toml"
        ct_path = pathlib.Path(td) / "continue_config.json"

        orig_oc = json.dumps({
            "provider": {
                "opencode-go": {"options": {}},
                "local": {"npm": "@ai-sdk/openai-compatible", "options": {"baseURL": f"http://127.0.0.1:{srv_oai.server_port}/v1"}},
            }
        })
        orig_cc = json.dumps({"permissions": {"allow": ["Read"]}})
        orig_cx = 'model = "gpt-5"\n'
        orig_ct = json.dumps({"models": [{"title": "GPT", "provider": "openai", "model": "gpt-5"}]})
        oc_path.write_text(orig_oc, encoding="utf-8")
        cc_path.write_text(orig_cc, encoding="utf-8")
        cx_path.write_text(orig_cx, encoding="utf-8")
        ct_path.write_text(orig_ct, encoding="utf-8")
        toml_out = pathlib.Path(td) / "sinter.toml"

        #    (a) Declining all prompts modifies ZERO files
        ans_no = iter(["n", "n", "3", "n", "n", "n", "n", "n"])
        res_no = run_interactive_setup(
            config_out=toml_out,
            db_path=str(db_path),
            port=8770,
            opencode_config_path=oc_path,
            antigravity_config_dir=agy_dir,
            claude_settings_path=cc_path,
            codex_config_path=cx_path,
            continue_config_path=ct_path,
            input_fn=lambda _p: next(ans_no),
            print_fn=lambda _s: None,
            scan_ports=[(srv_oai.server_port, "mock-local")],
            env={},
        )
        assert res_no["wrote_toml"] is False and not toml_out.exists()
        assert not (agy_dir / "hooks.json").exists() and not (agy_dir / "mcp_config.json").exists()
        assert oc_path.read_text(encoding="utf-8") == orig_oc
        assert cc_path.read_text(encoding="utf-8") == orig_cc
        assert cx_path.read_text(encoding="utf-8") == orig_cx
        assert ct_path.read_text(encoding="utf-8") == orig_ct

        #    (b) Accepting scan + write + transparent OpenCode + write-only MCP + Antigravity + Claude Code + Codex + Continue
        ans_yes = iter(["y", "y", "1", "y", "y", "y", "y", "y", "y", "y"])
        res_yes = run_interactive_setup(
            config_out=toml_out,
            db_path=str(db_path),
            port=8770,
            opencode_config_path=oc_path,
            antigravity_config_dir=agy_dir,
            claude_settings_path=cc_path,
            codex_config_path=cx_path,
            continue_config_path=ct_path,
            input_fn=lambda _p: next(ans_yes),
            print_fn=lambda _s: None,
            scan_ports=[(srv_oai.server_port, "mock-local")],
            env={"ANTHROPIC_API_KEY": "present"},
        )
        assert res_yes["antigravity_hook_updated"] is True and res_yes["antigravity_mcp_updated"] is True
        agy_h = json.loads((agy_dir / "hooks.json").read_text(encoding="utf-8"))
        assert "sinter-hook antigravity" in agy_h["sinter"]["PreInvocation"][0]["command"]
        agy_m = json.loads((agy_dir / "mcp_config.json").read_text(encoding="utf-8"))
        assert "--write-only" in agy_m["mcpServers"]["sinter"]["args"]
        assert res_yes["wrote_toml"] is True and toml_out.exists()
        assert len(res_yes["backends_found"]) == 2
        assert res_yes["opencode_mode"] == "transparent"
        assert res_yes["opencode_backup"] is not None and pathlib.Path(res_yes["opencode_backup"]).exists()
        patched = json.loads(oc_path.read_text(encoding="utf-8"))
        # Zero duplicate sinter provider added!
        assert set(patched["provider"].keys()) == {"opencode-go", "local"}
        assert patched["provider"]["opencode-go"]["options"]["baseURL"] == "http://127.0.0.1:8770/v1"
        assert patched["provider"]["local"]["options"]["baseURL"] == "http://127.0.0.1:8770/b/local/v1"
        assert "--write-only" in patched["mcp"]["sinter"]["command"]

        # Claude Code, Codex, and Continue patched cleanly with backups!
        assert res_yes["claude_code_updated"] is True and pathlib.Path(res_yes["claude_code_backup"]).exists()
        cc_patched = json.loads(cc_path.read_text(encoding="utf-8"))
        assert cc_patched["env"]["ANTHROPIC_BASE_URL"] == "http://127.0.0.1:8770"
        assert cc_patched["permissions"] == {"allow": ["Read"]}

        assert res_yes["codex_updated"] is True and pathlib.Path(res_yes["codex_backup"]).exists()
        cx_patched = cx_path.read_text(encoding="utf-8")
        assert 'base_url = "http://127.0.0.1:8770/v1"' in cx_patched and 'model = "gpt-5"' in cx_patched

        assert res_yes["continue_updated"] is True and pathlib.Path(res_yes["continue_backup"]).exists()
        ct_patched = json.loads(ct_path.read_text(encoding="utf-8"))
        assert ct_patched["models"][0]["apiBase"] == "http://127.0.0.1:8770/v1"

    srv_oai.shutdown()
    srv_oai.server_close()
    print("[PASS] test_responses_api_title_skip_write_only_mcp_and_setup_consent")


def test_thinking_and_footer_notices_history_strip_and_activity_feed() -> None:
    """Verify OpenAI reasoning_content (collapsible Thinking), Anthropic auto-stripped
    footer, history stripping, and /api/activity + /api/activity/config."""
    srv_oai, cap_oai = _start_mock_backend("mimo-v2.6-flash", mode="openai")
    srv_anth, cap_anth = _start_mock_backend("claude-haiku-5-5", mode="anthropic")

    with tempfile.TemporaryDirectory() as td:
        db_path = pathlib.Path(td) / "sinter.db"
        with SQLiteLessonStore(db_path) as db:
            db.put(StoredLesson(
                lesson_id="CAT-FACT",
                rule="The user's cats are named Tracer and Susie.",
                memory_type="exact_fact",
                project_id="global",
                pinned=False,
                applicable=["cats named Tracer Susie"],
            ))

        cfg = GatewayConfig(
            host="127.0.0.1",
            port=0,
            db_path=str(db_path),
            response_notice="thinking",
            enable_ui=False,
            backends=[
                BackendSpec(name="oai", upstream=f"http://127.0.0.1:{srv_oai.server_port}", protocol="openai", models=["mimo-*"], kv_memory="off"),
                BackendSpec(name="anth", upstream=f"http://127.0.0.1:{srv_anth.server_port}", protocol="anthropic", models=["claude-*"], kv_memory="off"),
            ],
        )
        httpd, gw = create_gateway_server(cfg, embedder=HashNgramEmbedder())
        threading.Thread(target=httpd.serve_forever, daemon=True).start()
        gw_url = f"http://127.0.0.1:{httpd.server_port}"

        try:
            # 1. OpenAI non-streaming JSON -> injects into reasoning_content, content stays clean!
            st, _, raw = _http_post(
                gw_url + "/v1/chat/completions",
                {"model": "mimo-v2.6-flash", "messages": [{"role": "user", "content": "What are my cats named?"}]},
            )
            j = json.loads(raw)
            msg = j["choices"][0]["message"]
            assert st == 200
            assert "[Sinter] used CAT-FACT" in (msg.get("reasoning_content") or "")
            assert "[Sinter]" not in msg["content"]

            # 2. OpenAI SSE streaming -> emits reasoning_content chunk FIRST, text stays clean!
            st, _, sse = _http_post(
                gw_url + "/v1/chat/completions",
                {"model": "mimo-v2.6-flash", "stream": True, "messages": [{"role": "user", "content": "What are my cats named?"}]},
            )
            assert st == 200
            assert "reasoning_content" in sse and "[Sinter] used CAT-FACT" in sse and "oai-stream" in sse

            # 3. Idle turn in "thinking" mode -> ZERO notice injected (even for pinned memories)!
            st, _, raw_idle = _http_post(
                gw_url + "/v1/chat/completions",
                {"model": "mimo-v2.6-flash", "messages": [{"role": "user", "content": "Explain photosynthesis briefly."}]},
            )
            j_idle = json.loads(raw_idle)
            assert st == 200 and not j_idle["choices"][0]["message"].get("reasoning_content")

            # 3b. OpenAI mid-loop tool-result message -> skipped cleanly, ZERO Thinking notice!
            st, hdrs_tc, raw_tc = _http_post(
                gw_url + "/v1/chat/completions",
                {
                    "model": "mimo-v2.6-flash",
                    "messages": [
                        {"role": "user", "content": "What are my cats named?"},
                        {"role": "assistant", "content": None, "tool_calls": [{"id": "t1", "type": "function", "function": {"name": "ls", "arguments": "{}"}}]},
                        {"role": "tool", "tool_call_id": "t1", "content": "README.md"},
                    ],
                },
            )
            assert st == 200 and hdrs_tc.get("X-Sinter-Skipped") == "tool_continuation"
            assert not json.loads(raw_tc)["choices"][0]["message"].get("reasoning_content")

            # 4. Anthropic JSON + SSE -> safe inline footer (never unsigned thinking block!)
            st, _, raw_a = _http_post(
                gw_url + "/v1/messages",
                {"model": "claude-haiku-5-5", "max_tokens": 64, "messages": [{"role": "user", "content": "What are my cats named?"}]},
            )
            ja = json.loads(raw_a)
            assert st == 200 and "---\n*[Sinter] used CAT-FACT" in ja["content"][0]["text"]

            st, _, sse_a = _http_post(
                gw_url + "/v1/messages",
                {"model": "claude-haiku-5-5", "max_tokens": 64, "stream": True, "messages": [{"role": "user", "content": "What are my cats named?"}]},
            )
            assert st == 200 and "anth-stream" in sse_a and "[Sinter] used CAT-FACT" in sse_a

            # 5. History stripping: previous Sinter footer in assistant turn is stripped before upstream!
            st, _, _ = _http_post(
                gw_url + "/v1/messages",
                {
                    "model": "claude-haiku-5-5",
                    "max_tokens": 64,
                    "messages": [
                        {"role": "user", "content": "What are my cats named?"},
                        {"role": "assistant", "content": "Tracer and Susie.\n\n---\n*[Sinter] used CAT-FACT (global · 5ms)*"},
                        {"role": "user", "content": "Explain photosynthesis."},
                    ],
                },
            )
            assert st == 200
            sent_assistant = cap_anth[-1]["payload"]["messages"][1]["content"]
            assert sent_assistant == "Tracer and Susie."

            # 6. /api/activity ring buffer & /api/activity/config live mode toggle!
            st, act_raw = _http_get(gw_url + "/api/activity?limit=10")
            act = json.loads(act_raw)
            assert st == 200 and act["count"] >= 5 and act["response_notice"] == "thinking"
            assert any(e["event"] == "used" and "CAT-FACT" in e["facts"] for e in act["events"])
            assert any(e["event"] == "idle" for e in act["events"])

            st, _, cfg_raw = _http_post(gw_url + "/api/activity/config", {"response_notice": "off"})
            assert st == 200 and json.loads(cfg_raw)["response_notice"] == "off"
            st, _, raw_off = _http_post(
                gw_url + "/v1/chat/completions",
                {"model": "mimo-v2.6-flash", "messages": [{"role": "user", "content": "What are my cats named?"}]},
            )
            assert not json.loads(raw_off)["choices"][0]["message"].get("reasoning_content")

            # 7. Native lifecycle hooks via /api/recall (Antigravity PreInvocation & Claude Code UserPromptSubmit)
            _http_post(gw_url + "/api/activity/config", {"response_notice": "thinking"})
            # Antigravity fresh user turn (invocationNum=0) matching CAT-FACT -> strict protojson injectSteps + user_markdown
            agy_hit = handle_antigravity_hook(
                {"invocationNum": 0, "lastUserInput": "What are my cats named?", "conversationId": "c1", "modelName": "gemini"},
                gateway_url=gw_url,
            )
            sys_obj = agy_hit["injectSteps"][0]["systemMessage"]
            assert "Tracer and Susie" in sys_obj["systemMessage"]
            assert "[Sinter] used CAT-FACT" in sys_obj["metadata"]["user_markdown"]
            # Antigravity tool continuation (invocationNum=1) -> {} (zero spam!)
            assert handle_antigravity_hook({"invocationNum": 1, "lastUserInput": "What are my cats named?"}, gateway_url=gw_url) == {}
            # Antigravity idle turn -> {} (0 extra tokens!)
            assert handle_antigravity_hook({"invocationNum": 0, "lastUserInput": "Explain photosynthesis"}, gateway_url=gw_url) == {}
            # Claude Code UserPromptSubmit hook -> hookSpecificOutput.additionalContext
            cc_hit = handle_claude_code_hook({"prompt": "What are my cats named?", "session_id": "s1"}, gateway_url=gw_url)
            assert cc_hit["hookSpecificOutput"]["hookEventName"] == "UserPromptSubmit"
            assert "Tracer and Susie" in cc_hit["hookSpecificOutput"]["additionalContext"]
            # Offline gateway fails open cleanly to {}
            assert handle_antigravity_hook({"invocationNum": 0, "lastUserInput": "cats"}, gateway_url="http://127.0.0.1:1", timeout_s=0.2) == {}
        finally:
            httpd.shutdown()
            httpd.server_close()
            gw.close()
            srv_oai.shutdown()
            srv_oai.server_close()
            srv_anth.shutdown()
            srv_anth.server_close()

    print("[PASS] test_thinking_and_footer_notices_history_strip_and_activity_feed")


def main() -> None:
    test_toml_route_parser_and_cli_connect()
    test_unified_gateway_end_to_end()
    test_gateway_multi_user_encrypted_vault()
    test_mcp_stdio_and_encrypted_vault()
    test_responses_api_title_skip_write_only_mcp_and_setup_consent()
    test_thinking_and_footer_notices_history_strip_and_activity_feed()
    print("ALL test_gateway_and_mcp.py CHECKS PASSED")


if __name__ == "__main__":
    main()
