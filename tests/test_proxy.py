# SPDX-License-Identifier: Apache-2.0
"""CPU end-to-end tests for drop-in OpenAI-compatible SinterOpenAIProxy."""

from __future__ import annotations

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
import pathlib
import subprocess
import sys
import tempfile
import threading
import urllib.request

ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import sinter
from universal_attn_memory import (
    CompiledArtifactRef,
    ProjectConfig,
    SinterOpenAIProxy,
    SinterProxyConfig,
    SQLiteLessonStore,
    StoredLesson,
    create_proxy_server,
)


def _start_mock_upstream() -> tuple[ThreadingHTTPServer, list[dict]]:
    captured: list[dict] = []

    class _Upstream(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt, *args):
            pass

        def do_GET(self):
            if self.path == "/v1/models":
                body = json.dumps({"object": "list", "data": [{"id": "mock-llm"}]}).encode("utf-8")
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
            captured.append(payload)
            if payload.get("stream"):
                chunks = [
                    b'data: {"id":"1","choices":[{"delta":{"content":"Hello"}}]}\n\n',
                    b'data: {"id":"1","choices":[{"delta":{"content":" world"}}]}\n\n',
                    b"data: [DONE]\n\n",
                ]
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Connection", "close")
                self.end_headers()
                self.close_connection = True
                for c in chunks:
                    self.wfile.write(c)
                    self.wfile.flush()
                return
            body = json.dumps({
                "id": "chatcmpl-mock",
                "object": "chat.completion",
                "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
            }).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    srv = ThreadingHTTPServer(("127.0.0.1", 0), _Upstream)
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    return srv, captured


def _post_chat(base_url: str, payload: dict, extra_headers: dict[str, str] | None = None):
    hdrs = {"Content-Type": "application/json"}
    if extra_headers:
        hdrs.update(extra_headers)
    req = urllib.request.Request(
        base_url + "/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers=hdrs,
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=10.0) as resp:
        return resp.status, dict(resp.headers.items()), resp.read().decode("utf-8")


def test_proxy_end_to_end() -> None:
    up_srv, captured = _start_mock_upstream()
    up_url = f"http://127.0.0.1:{up_srv.server_port}"

    with tempfile.TemporaryDirectory() as td:
        db_path = pathlib.Path(td) / "sinter.db"
        with SQLiteLessonStore(db_path) as seed_db:
            seed_db.put_project(ProjectConfig(project_id="stm32", name="STM32"))
            seed_db.put_project(ProjectConfig(project_id="sinter", name="Sinter"))
            seed_db.put(StoredLesson(
                lesson_id="FACT-CAT",
                rule="The user's cat is named Mochi.",
                memory_type="exact_fact",
                project_id="global",
                applicable=["What is my cat's name?"],
            ))
            seed_db.put(StoredLesson(
                lesson_id="SC2-31",
                rule="Always start Bash scripts with set -euo pipefail.",
                memory_type="behavior",
                project_id="sinter",
                applicable=["Write a bash script"],
                metadata={"gain_active": 2.0},
            ))
            seed_db.put(StoredLesson(
                lesson_id="SC2-51",
                rule="Always validate bash numeric inputs before arithmetic.",
                memory_type="behavior",
                project_id="sinter",
                applicable=["Write a bash script"],
                metadata={"gain_active": 2.0},
            ))
            seed_db.put(StoredLesson(
                lesson_id="MCU-CLK",
                rule="Always verify STM32 PLL clock tree before enabling peripherals.",
                memory_type="behavior",
                project_id="stm32",
                applicable=["Configure STM32 clock"],
            ))
            seed_db.put_artifact_ref(CompiledArtifactRef(
                "SC2-31", "mock-llm", 19, "art/sc2_31.sinter.bin", "11" * 32,
            ))
            seed_db.put_artifact_ref(CompiledArtifactRef(
                "SC2-51", "mock-llm", 19, "art/sc2_51.sinter.bin", "22" * 32,
            ))

        cfg = SinterProxyConfig(
            upstream_url=up_url,
            db_path=str(db_path),
            default_project="global",
            layer_id=19,
            model_id="mock-llm",
            enable_vllm_attn_memory=True,
            fallback_prompt_inject=False,
        )
        px_srv, proxy = create_proxy_server(cfg, host="127.0.0.1", port=0)
        px_th = threading.Thread(target=px_srv.serve_forever, daemon=True)
        px_th.start()
        px_url = f"http://127.0.0.1:{px_srv.server_port}"

        try:
            # 1. /health and /v1/models passthrough
            with urllib.request.urlopen(px_url + "/health", timeout=5.0) as r:
                health = json.loads(r.read().decode("utf-8"))
            assert health["ok"] is True and health["active_lessons"] == 4
            with urllib.request.urlopen(px_url + "/v1/models", timeout=5.0) as r:
                models = json.loads(r.read().decode("utf-8"))
            assert models["data"][0]["id"] == "mock-llm"

            # 2. Ordinary unrelated prompt -> 0 extra tokens, untouched payload!
            orig_msg = [{"role": "user", "content": "Explain photosynthesis briefly."}]
            st, hdrs, _ = _post_chat(px_url, {"model": "mock-llm", "messages": orig_msg})
            assert st == 200
            assert hdrs["X-Sinter-Active-Behaviors"] == ""
            assert hdrs["X-Sinter-Active-Facts"] == ""
            assert captured[-1]["messages"] == orig_msg
            assert "vllm_xargs" not in captured[-1]

            # 3. Exact-fact prompt -> [Verified Memory] injected verbatim, fire_count++!
            st, hdrs, _ = _post_chat(px_url, {"model": "mock-llm", "messages": [{"role": "user", "content": "What is my cat's name?"}]})
            assert st == 200
            assert hdrs["X-Sinter-Active-Facts"] == "FACT-CAT"
            sys_msg = captured[-1]["messages"][0]
            assert sys_msg["role"] == "system"
            assert "[Verified Memory]" in sys_msg["content"]
            assert "Mochi" in sys_msg["content"]
            assert proxy.store.get("FACT-CAT").fire_count == 1

            # 4. Project scoping: sinter bash prompt triggers BOTH artifacts + Bus AGC (-0.5 * ln(2))!
            st, hdrs, _ = _post_chat(
                px_url,
                {"model": "mock-llm", "messages": [{"role": "user", "content": "Write a bash script to rotate logs."}]},
                extra_headers={"X-Sinter-Project": "sinter"},
            )
            assert st == 200
            assert hdrs["X-Sinter-Project"] == "sinter"
            assert set(hdrs["X-Sinter-Active-Behaviors"].split(",")) == {"SC2-31", "SC2-51"}
            am_raw = captured[-1]["vllm_xargs"]["attn_memory"]
            assert isinstance(am_raw, str) and len(am_raw) <= 4096
            am = json.loads(am_raw)
            assert am["layer"] == 19
            assert set(am["ids"]) == {"11" * 32, "22" * 32}
            expected_gain = round(2.0 - 0.5 * math.log(2.0), 6)
            assert abs(am["gain"] - expected_gain) < 1e-6

            # 5. Same bash prompt under X-Sinter-Project: stm32 -> ZERO cross-project bleed!
            st, hdrs, _ = _post_chat(
                px_url,
                {"model": "mock-llm", "messages": [{"role": "user", "content": "Write a bash script to rotate logs."}]},
                extra_headers={"X-Sinter-Project": "stm32"},
            )
            assert st == 200
            assert hdrs["X-Sinter-Project"] == "stm32"
            assert hdrs["X-Sinter-Active-Behaviors"] == ""
            assert "vllm_xargs" not in captured[-1]
            assert proxy.store.get_project("stm32").active_turns == 1

            # 6. Streaming SSE ("stream": true) passthrough end-to-end!
            st, hdrs, body = _post_chat(
                px_url,
                {"model": "mock-llm", "stream": True, "messages": [{"role": "user", "content": "Say hi."}]},
            )
            assert st == 200
            assert "text/event-stream" in hdrs["Content-Type"].lower()
            assert "Hello" in body and "world" in body and "data: [DONE]" in body

        finally:
            px_srv.shutdown()
            px_srv.server_close()
            proxy.close()
            up_srv.shutdown()
            up_srv.server_close()

    print("[PASS] test_proxy_end_to_end (health, models, 0-tok idle, fact recall, vllm_xargs+AGC, scoping, SSE)")


def test_cli_help_and_exports() -> None:
    for name in ("SinterProxyConfig", "SinterOpenAIProxy", "create_proxy_server"):
        assert hasattr(sinter, name), f"sinter missing {name}"
    p = subprocess.run(
        [sys.executable, "-m", "universal_attn_memory.proxy", "--help"],
        cwd=str(ROOT), capture_output=True, text=True, check=True,
    )
    assert "sinter-proxy" in p.stdout
    print("[PASS] test_cli_help_and_exports")


def main() -> None:
    test_cli_help_and_exports()
    test_proxy_end_to_end()
    print("ALL test_proxy.py CHECKS PASSED")


if __name__ == "__main__":
    main()
