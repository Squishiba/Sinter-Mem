# SPDX-License-Identifier: Apache-2.0
"""CPU end-to-end tests for Sinter SemanticSidecarRouter, Cache-Safe Tail
Injection, and Hosted-Model (OpenAI + Anthropic /v1/messages) Proxy support.
"""

from __future__ import annotations

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
import pathlib
import subprocess
import sys
import tempfile
import threading
import urllib.error
import urllib.request

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import sinter
from universal_attn_memory import (
    CallableEmbedder,
    HashNgramEmbedder,
    HuggingFaceCPUEmbedder,
    MultiUserVaultManager,
    ProjectConfig,
    SemanticSidecarRouter,
    SinterProxyConfig,
    SQLiteLessonStore,
    StoredLesson,
    build_default_embedder,
    create_proxy_server,
)


def _start_hosted_mock_upstream() -> tuple[ThreadingHTTPServer, list[dict]]:
    captured: list[dict] = []

    class _Upstream(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt, *args):
            pass

        def do_POST(self):
            ln = int(self.headers.get("Content-Length", "0"))
            payload = json.loads(self.rfile.read(ln).decode("utf-8"))
            captured.append({
                "path": self.path,
                "headers": {k.lower(): v for k, v in self.headers.items()},
                "payload": payload,
            })
            if payload.get("stream"):
                if self.path == "/v1/messages":
                    chunks = [
                        b"event: message_start\ndata: {\"type\":\"message_start\"}\n\n",
                        b"event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"delta\":{\"text\":\"Hi from Claude\"}}\n\n",
                        b"event: message_stop\ndata: {\"type\":\"message_stop\"}\n\n",
                    ]
                else:
                    chunks = [
                        b'data: {"id":"1","choices":[{"delta":{"content":"Hi from GPT"}}]}\n\n',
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

            if self.path == "/v1/messages":
                body = json.dumps({
                    "id": "msg_mock_1",
                    "type": "message",
                    "role": "assistant",
                    "content": [{"type": "text", "text": "ok-anthropic"}],
                }).encode("utf-8")
            else:
                body = json.dumps({
                    "id": "chatcmpl-mock",
                    "object": "chat.completion",
                    "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok-openai"}}],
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


def _post_json(url: str, payload: dict, extra_headers: dict[str, str] | None = None):
    hdrs = {"Content-Type": "application/json"}
    if extra_headers:
        hdrs.update(extra_headers)
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers=hdrs,
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=10.0) as resp:
        return resp.status, dict(resp.headers.items()), resp.read().decode("utf-8")


def test_exports_and_cli_flags() -> None:
    for sym in (
        "CallableEmbedder",
        "HashNgramEmbedder",
        "HuggingFaceCPUEmbedder",
        "SemanticGateEntry",
        "SemanticRouteResult",
        "SemanticRouteScore",
        "SemanticSidecarRouter",
        "TextEmbedder",
        "build_default_embedder",
    ):
        assert hasattr(sinter, sym), f"sinter missing {sym}"

    p = subprocess.run(
        [sys.executable, "-m", "universal_attn_memory.proxy", "--help"],
        cwd=str(ROOT), capture_output=True, text=True, check=True,
    )
    for flag in ("--hosted", "--router", "--embed-model", "--injection-mode", "--upstream-api-key-env"):
        assert flag in p.stdout, f"CLI missing {flag}"
    print("[PASS] test_exports_and_cli_flags")


def test_sibling_free_and_self_tuning() -> None:
    """Variant B sibling-free guarantee (0.0 drift), contrastive near-miss veto,
    hybrid identifier boost, and two-way custom_threshold self-tuning."""
    # Deterministic synthetic semantic space:
    # dim 0 = bash/shell scripting, dim 1 = python formatting, dim 2 = docker/k8s, dim 3 = cat/pets
    def fake_embed(texts: list[str]) -> np.ndarray:
        rows = []
        for t in texts:
            low = t.lower()
            v = np.zeros((6,), dtype=np.float32)
            if any(w in low for w in ("bash", "shell", "pipefail", "script", "terminal")):
                v[0] += 1.0
            if any(w in low for w in ("python", "pep8", "typing", "pyproject")):
                v[1] += 1.0
            if any(w in low for w in ("docker", "container", "kubernetes", "helm")):
                v[2] += 1.0
            if any(w in low for w in ("cat", "kitten", "feline", "pet", "mochi")):
                v[3] += 1.0
            if "powershell" in low:
                # Near-miss to bash: shares some scripting direction, distinct axis
                v = np.array([0.55, 0.0, 0.0, 0.0, 0.95, 0.0], dtype=np.float32)
            if float(np.linalg.norm(v)) == 0.0:
                v[5] = 1.0  # neutral orthogonal axis
            rows.append(v)
        return np.stack(rows, axis=0)

    emb = CallableEmbedder(fake_embed, name="mock-semantic-6d", dim=6)
    router = SemanticSidecarRouter(emb, behavior_threshold=0.50, fact_threshold=0.50)

    ls_bash = StoredLesson(
        lesson_id="RULE-BASH",
        rule="Always start shell scripts with set -euo pipefail.",
        memory_type="behavior",
        applicable=["Write a bash script", "Automate terminal tasks"],
        near_miss=["Write a PowerShell script"],
    )
    ls_cat = StoredLesson(
        lesson_id="FACT-CAT",
        rule="The user's feline companion is named Mochi.",
        memory_type="exact_fact",
        applicable=["What is my pet's name?"],
    )
    ls_mcu = StoredLesson(
        lesson_id="FACT-MCU",
        rule="Board revision uses STM32H743 at 480MHz.",
        memory_type="exact_fact",
        applicable=["Which microcontroller is on the board?"],
    )

    # 1. Baseline paraphrase hit (zero keyword overlap: "kitten" -> "cat/pet")
    res1 = router.route_lessons("Tell me the name of my little kitten", [ls_bash, ls_cat])
    assert [m.lesson_id for m in res1.matched] == ["FACT-CAT"]
    bash_vec_before = router.get_entry("RULE-BASH").pos_vectors.copy()
    bash_score_before = router.route_lessons("Write a bash script", [ls_bash, ls_cat]).scores["RULE-BASH"].score

    # 2. Add a brand new sibling memory -> 0.000000 drift on RULE-BASH!
    res2 = router.route_lessons("Write a bash script", [ls_bash, ls_cat, ls_mcu])
    bash_vec_after = router.get_entry("RULE-BASH").pos_vectors.copy()
    assert float(np.max(np.abs(bash_vec_before - bash_vec_after))) == 0.0
    assert abs(res2.scores["RULE-BASH"].score - bash_score_before) == 0.0

    # 3. Contrastive near-miss suppression: PowerShell should NOT fire RULE-BASH
    res_nm = router.route_lessons("Write a PowerShell script for Windows", [ls_bash, ls_cat])
    assert "RULE-BASH" not in [m.lesson_id for m in res_nm.matched]
    assert res_nm.scores["RULE-BASH"].vetoed is True

    # 4. Hybrid exact identifier boost: "STM32H743" fires FACT-MCU even on unrelated phrasing
    res_id = router.route_lessons("Pinout issue on STM32H743?", [ls_bash, ls_mcu])
    assert "FACT-MCU" in [m.lesson_id for m in res_id.matched]
    assert res_id.scores["FACT-MCU"].lexical_boost > 0.20

    # 5. Two-way self-tuning via custom_threshold ("Fire Less" / "Fire More")
    # Mixed query ("terminal" + "python") has partial semantic similarity (~0.71) to bash
    ls_bash_strict = StoredLesson(
        lesson_id="RULE-BASH",
        rule=ls_bash.rule,
        memory_type="behavior",
        applicable=ls_bash.applicable,
        near_miss=ls_bash.near_miss,
        custom_threshold=0.95,  # user pressed Fire Less repeatedly
    )
    res_strict = router.route_lessons("Run a python script in terminal", [ls_bash_strict])
    assert res_strict.scores["RULE-BASH"].threshold == 0.95
    assert res_strict.scores["RULE-BASH"].fired is False

    ls_bash_lenient = StoredLesson(
        lesson_id="RULE-BASH",
        rule=ls_bash.rule,
        memory_type="behavior",
        applicable=ls_bash.applicable,
        near_miss=ls_bash.near_miss,
        custom_threshold=0.50,  # user pressed Fire More
    )
    res_lenient = router.route_lessons("Run a python script in terminal", [ls_bash_lenient])
    assert res_lenient.scores["RULE-BASH"].fired is True

    # 6. Skill routing: Three-Zone + explicit /alias + Schmitt-trigger hysteresis
    sk_docker = StoredLesson(
        lesson_id="docker-ops",
        rule="Always use multi-stage Dockerfiles and non-root USER.",
        memory_type="skill",
        applicable=["Build a Docker container image"],
        metadata={"name": "Docker Ops", "description": "Safe Docker builds", "explicit_aliases": ["dkr"]},
    )
    r_s1 = router.route_skills("Help me package this in a Kubernetes container", [sk_docker], session_id="s1")
    assert "docker-ops" in r_s1.full_skill_ids
    # Continuation cue keeps skill latched even with generic follow-up text!
    r_s2 = router.route_skills("also tweak that step", [sk_docker], session_id="s1")
    assert "docker-ops" in r_s2.full_skill_ids and "docker-ops" in r_s2.latched_skill_ids
    # Topic reset drops latch cleanly!
    r_s3 = router.route_skills("switch gears completely, explain photosynthesis", [sk_docker], session_id="s1")
    assert r_s3.full_skill_ids == []
    # Explicit /alias escape hatch
    r_s4 = router.route_skills("/dkr please check this", [sk_docker], session_id="s2")
    assert "docker-ops" in r_s4.full_skill_ids and "docker-ops" in r_s4.explicit_skill_ids
    print("[PASS] test_sibling_free_and_self_tuning (0.0 drift, near-miss veto, hybrid ID, self-tune, hysteresis)")


def test_hosted_proxy_cache_safe_openai_and_anthropic() -> None:
    """End-to-end test of --hosted preset:
    - Pinned rules stay in stable system prefix
    - Dynamic rules/facts/skills append to latest user turn (<sinter_memory>)
    - System prompt & prior turns remain BYTE-FOR-BYTE identical across turns
    - Idle turns add ZERO tokens
    - Works identically for OpenAI /v1/chat/completions AND Anthropic /v1/messages (incl. SSE + multimodal)
    """
    up_srv, captured = _start_hosted_mock_upstream()
    up_url = f"http://127.0.0.1:{up_srv.server_port}"

    with tempfile.TemporaryDirectory() as td:
        db_path = pathlib.Path(td) / "sinter.db"
        with SQLiteLessonStore(db_path) as db:
            db.put_project(ProjectConfig(project_id="hosted", name="Hosted"))
            db.put(StoredLesson(
                lesson_id="PIN-STYLE",
                rule="Never use emojis in replies.",
                memory_type="behavior",
                project_id="global",
                pinned=True,
                applicable=["formatting style"],
                metadata={"always_on": True},
            ))
            db.put(StoredLesson(
                lesson_id="PIN-FACT-GATED",
                rule="The user's cat is named Tracer.",
                memory_type="exact_fact",
                project_id="global",
                pinned=True,  # pinned = never fades, STILL GATED on unrelated turns!
                applicable=["cat named Tracer"],
            ))
            db.put(StoredLesson(
                lesson_id="DYN-FACT",
                rule="Project Kestrel launch code is QUARTZ-7749-LYNX.",
                memory_type="exact_fact",
                project_id="hosted",
                pinned=False,
                applicable=["Project Kestrel launch code"],
            ))
            db.put(StoredLesson(
                lesson_id="DYN-SKILL",
                rule="Run pytest -q before pushing any PR.",
                memory_type="skill",
                project_id="hosted",
                pinned=False,
                applicable=["open a pull request", "push PR"],
                metadata={"name": "PR Checklist", "description": "Pre-PR verification", "explicit_aliases": ["pr"]},
            ))

        cfg = SinterProxyConfig(
            upstream_url=up_url,
            db_path=str(db_path),
            default_project="hosted",
            hosted_mode=True,
            embed_model="hash",  # deterministic fast offline embedder
            api_key="sk-upstream-secret",
        )
        px_srv, proxy = create_proxy_server(cfg, host="127.0.0.1", port=0)
        px_th = threading.Thread(target=px_srv.serve_forever, daemon=True)
        px_th.start()
        px_url = f"http://127.0.0.1:{px_srv.server_port}"

        try:
            # 1. Health reports hosted + semantic + cache_safe
            with urllib.request.urlopen(px_url + "/health", timeout=5.0) as r:
                health = json.loads(r.read().decode("utf-8"))
            assert health["hosted_mode"] is True
            assert health["router_mode"] == "semantic"
            assert health["injection_mode"] == "cache_safe"

            # 2. OpenAI multi-turn prompt-cache stability test
            base_sys = {"role": "system", "content": "You are a helpful coding assistant."}
            turn1_msgs = [base_sys, {"role": "user", "content": "What is the capital of France?"}]
            st, hdrs1, _ = _post_json(px_url + "/v1/chat/completions", {"model": "gpt-5", "messages": turn1_msgs})
            assert st == 200
            assert hdrs1["X-Sinter-Injection-Mode"] == "cache_safe"
            assert hdrs1["X-Sinter-Always-On"] == "PIN-STYLE"
            assert hdrs1["X-Sinter-Active-Behaviors"] == ""
            assert hdrs1["X-Sinter-Active-Facts"] == ""
            p1 = captured[-1]["payload"]
            assert "vllm_xargs" not in p1
            assert "Never use emojis" in p1["messages"][0]["content"]
            # Plain pinned fact (PIN-FACT-GATED) must NOT bleed into unrelated France prompt!
            assert "Tracer" not in json.dumps(p1["messages"])
            # Idle user turn untouched (no <sinter_memory> appended!)
            assert p1["messages"][1]["content"] == "What is the capital of France?"
            sys_prefix_turn1 = p1["messages"][0]["content"]

            # Turn 2: dynamic exact fact fires -> system prompt IDENTICAL, history IDENTICAL, tail gets <sinter_memory>
            turn2_msgs = [
                base_sys,
                {"role": "user", "content": "What is the capital of France?"},
                {"role": "assistant", "content": "Paris."},
                {"role": "user", "content": "What is the Project Kestrel launch code?"},
            ]
            st, hdrs2, _ = _post_json(px_url + "/v1/chat/completions", {"model": "gpt-5", "messages": turn2_msgs})
            assert st == 200
            assert hdrs2["X-Sinter-Active-Facts"] == "DYN-FACT"
            p2 = captured[-1]["payload"]
            assert p2["messages"][0]["content"] == sys_prefix_turn1  # BYTE-FOR-BYTE CACHE HIT!
            assert p2["messages"][1] == turn2_msgs[1]
            assert p2["messages"][2] == turn2_msgs[2]
            assert "<sinter_memory>" in p2["messages"][3]["content"]
            assert "QUARTZ-7749-LYNX" in p2["messages"][3]["content"]
            assert "QUARTZ-7749-LYNX" not in p2["messages"][0]["content"]

            # 3. Anthropic /v1/messages with cache_control system blocks + multimodal user turn + /pr skill
            anth_sys = [{"type": "text", "text": "You are Claude.", "cache_control": {"type": "ephemeral"}}]
            anth_payload = {
                "model": "claude-sonnet-4-5",
                "max_tokens": 256,
                "system": anth_sys,
                "messages": [
                    {"role": "user", "content": "Hello"},
                    {"role": "assistant", "content": "Hi!"},
                    {
                        "role": "user",
                        "content": [
                            {"type": "image", "source": {"type": "base64", "data": "AAAA"}},
                            {"type": "text", "text": "/pr Ready to push this branch"},
                        ],
                    },
                ],
            }
            st, hdrs_a, body_a = _post_json(
                px_url + "/v1/messages",
                anth_payload,
                extra_headers={"anthropic-beta": "prompt-caching-2024-07-31"},
            )
            assert st == 200 and "ok-anthropic" in body_a
            assert hdrs_a["X-Sinter-Active-Skills"] == "DYN-SKILL"
            cap_a = captured[-1]
            assert cap_a["path"] == "/v1/messages"
            # Upstream API key & Anthropic headers forwarded cleanly!
            assert cap_a["headers"]["x-api-key"] == "sk-upstream-secret"
            assert cap_a["headers"]["anthropic-version"] == "2023-06-01"
            assert cap_a["headers"]["anthropic-beta"] == "prompt-caching-2024-07-31"
            pa = cap_a["payload"]
            assert "vllm_xargs" not in pa
            # Pinned rule prepended to system blocks WITHOUT removing cache_control block!
            assert isinstance(pa["system"], list) and len(pa["system"]) == 2
            assert "Never use emojis" in pa["system"][0]["text"]
            assert pa["system"][1] == anth_sys[0]
            # Earlier turns untouched; multimodal latest user turn preserves image block + appends <sinter_memory>
            assert pa["messages"][0] == anth_payload["messages"][0]
            assert pa["messages"][1] == anth_payload["messages"][1]
            last_blocks = pa["messages"][2]["content"]
            assert last_blocks[0]["type"] == "image"
            assert any("<sinter_memory>" in b.get("text", "") and "pytest -q" in b.get("text", "") for b in last_blocks)

            # 4. Anthropic /v1/messages SSE streaming passthrough!
            st, hdrs_s, body_s = _post_json(
                px_url + "/v1/messages",
                {"model": "claude-sonnet-4-5", "max_tokens": 64, "stream": True, "messages": [{"role": "user", "content": "Hi"}]},
            )
            assert st == 200
            assert "text/event-stream" in hdrs_s["Content-Type"].lower()
            assert "Hi from Claude" in body_s and "message_stop" in body_s
        finally:
            px_srv.shutdown()
            px_srv.server_close()
            proxy.close()
            up_srv.shutdown()
            up_srv.server_close()

    print("[PASS] test_hosted_proxy_cache_safe_openai_and_anthropic (cache-safe prefix, tail <sinter_memory>, multimodal, Anthropic JSON+SSE)")


def test_hosted_anthropic_multi_user_vault_no_key_leak() -> None:
    """Multi-user encrypted vault with X-Sinter-Token + Anthropic x-api-key:
    vault token unlocks encrypted user session and NEVER leaks upstream."""
    up_srv, captured = _start_hosted_mock_upstream()
    up_url = f"http://127.0.0.1:{up_srv.server_port}"

    with tempfile.TemporaryDirectory() as td:
        vault_dir = pathlib.Path(td) / "vaults"
        mgr = MultiUserVaultManager(vault_dir)
        _, alice_tok = mgr.create_user("alice")
        alice_sess = mgr.authenticate_and_unlock(alice_tok)
        alice_sess.store.put(StoredLesson(
            lesson_id="ALICE-FACT",
            rule="Alice's deployment server is north-star-9.",
            memory_type="exact_fact",
            applicable=["Alice deployment server"],
        ))
        mgr.shutdown()

        cfg = SinterProxyConfig(
            upstream_url=up_url,
            vault_dir=str(vault_dir),
            hosted_mode=True,
            embed_model="hash",
        )
        px_srv, proxy = create_proxy_server(cfg, host="127.0.0.1", port=0)
        px_th = threading.Thread(target=px_srv.serve_forever, daemon=True)
        px_th.start()
        px_url = f"http://127.0.0.1:{px_srv.server_port}"

        try:
            # Missing X-Sinter-Token -> 401
            try:
                _post_json(
                    px_url + "/v1/messages",
                    {"model": "claude-sonnet-4-5", "max_tokens": 32, "messages": [{"role": "user", "content": "Hi"}]},
                    extra_headers={"x-api-key": "mock-anth-client-key"},
                )
                raise AssertionError("Expected 401 without X-Sinter-Token")
            except urllib.error.HTTPError as e:
                assert e.code == 401

            # Valid X-Sinter-Token + client x-api-key -> unlocks Alice, forwards ONLY x-api-key upstream!
            st, hdrs, _ = _post_json(
                px_url + "/v1/messages",
                {"model": "claude-sonnet-4-5", "max_tokens": 32, "messages": [{"role": "user", "content": "What is Alice deployment server?"}]},
                extra_headers={"X-Sinter-Token": alice_tok, "x-api-key": "mock-anth-client-key"},
            )
            assert st == 200
            assert hdrs["X-Sinter-User"] == "alice"
            assert hdrs["X-Sinter-Active-Facts"] == "ALICE-FACT"
            cap = captured[-1]
            assert cap["headers"].get("x-api-key") == "mock-anth-client-key"
            assert "x-sinter-token" not in cap["headers"]
            assert alice_tok not in json.dumps(cap["headers"])
            assert "north-star-9" in cap["payload"]["messages"][0]["content"]
        finally:
            px_srv.shutdown()
            px_srv.server_close()
            proxy.close()
            up_srv.shutdown()
            up_srv.server_close()

    print("[PASS] test_hosted_anthropic_multi_user_vault_no_key_leak")


def test_real_minilm_cpu_paraphrase_if_cached() -> None:
    """If sentence-transformers/all-MiniLM-L6-v2 is cached locally, verify real
    zero-keyword-overlap paraphrase recall, near-miss rejection, and CPU latency."""
    try:
        emb = HuggingFaceCPUEmbedder("sentence-transformers/all-MiniLM-L6-v2", local_files_only=True)
    except Exception as exc:
        print(f"[SKIP] test_real_minilm_cpu_paraphrase_if_cached (model not cached in this env: {type(exc).__name__})")
        return

    router = SemanticSidecarRouter(emb, behavior_threshold=0.42, fact_threshold=0.40)
    lessons = [
        StoredLesson(
            lesson_id="NO-EMOJI",
            rule="Never include emojis or smiley icons in responses.",
            memory_type="behavior",
            applicable=["formatting rules for replies", "do not use emojis"],
        ),
        StoredLesson(
            lesson_id="BASH-STRICT",
            rule="Always start Bash scripts with set -euo pipefail.",
            memory_type="behavior",
            applicable=["Write a Linux shell script in Bash"],
            near_miss=["Write a Windows PowerShell script"],
        ),
        StoredLesson(
            lesson_id="CAT-NAME",
            rule="The user's cat is named Mochi.",
            memory_type="exact_fact",
            applicable=["What is the name of my cat?"],
        ),
    ]

    # Warmup compilation of entries
    _ = router.route_lessons("warmup query", lessons)

    # 1. Zero-keyword-overlap paraphrase: "feline pet" -> CAT-NAME
    r_cat = router.route_lessons("Remind me what my feline pet is called", lessons)
    assert "CAT-NAME" in [m.lesson_id for m in r_cat.matched], f"CAT-NAME missed: {r_cat.scores}"

    # 2. Paraphrase for shell scripting
    r_sh = router.route_lessons("Create an automated Ubuntu sh script to rotate log files", lessons)
    assert "BASH-STRICT" in [m.lesson_id for m in r_sh.matched], f"BASH-STRICT missed: {r_sh.scores}"

    # 3. Near-miss rejection: PowerShell should NOT trigger BASH-STRICT
    r_ps = router.route_lessons("Write a Windows PowerShell script to check services", lessons)
    assert "BASH-STRICT" not in [m.lesson_id for m in r_ps.matched], f"BASH-STRICT false fire: {r_ps.scores}"

    # 4. Completely unrelated idle query -> 0 memories fired!
    r_idle = router.route_lessons("Explain how photosynthesis converts sunlight into glucose.", lessons)
    assert r_idle.matched == [], f"Idle query false fired: {[m.lesson_id for m in r_idle.matched]} {r_idle.scores}"

    print(
        f"[PASS] test_real_minilm_cpu_paraphrase_if_cached "
        f"(MiniLM-L6-v2 CPU: cat={r_cat.scores['CAT-NAME'].score:.2f} {r_cat.latency_ms:.1f}ms, "
        f"bash={r_sh.scores['BASH-STRICT'].score:.2f}, ps_veto={r_ps.scores['BASH-STRICT'].score:.2f}, "
        f"idle_hits=0)"
    )


def test_explicit_entity_scoping_and_zero_sibling_drift() -> None:
    """Explicit entity_subject exact_facts reject partial-name / neighbor bleed while
    keeping exact-subject recall and 0.000000 sibling drift."""
    router = SemanticSidecarRouter(HashNgramEmbedder(dim=384), fact_threshold=0.40)
    l_bbc = StoredLesson(
        lesson_id="ENT-BBC",
        rule="BBC One is owned by DemoCorp.",
        memory_type="exact_fact",
        applicable=["BBC One, by", "BBC One"],
        metadata={"entity_subject": "BBC One"},
    )
    l_john = StoredLesson(
        lesson_id="ENT-JOHN",
        rule="John Queen is a citizen of Mars.",
        memory_type="exact_fact",
        applicable=["John Queen, who is a citizen of", "John Queen"],
        metadata={"entity_subject": "John Queen"},
    )
    l_cat = StoredLesson(
        lesson_id="IMPLICIT-CAT",
        rule="My cats are named Tracer and Susie.",
        memory_type="exact_fact",
        applicable=["What are my cats named?"],
    )
    pool_small = [l_bbc, l_cat]
    pool_large = [l_bbc, l_john, l_cat]

    # Exact subject fires
    r_exact = router.route_lessons("Who owns BBC One?", pool_large, max_active=1)
    assert [m.lesson_id for m in r_exact.matched] == ["ENT-BBC"], f"Expected ENT-BBC, got {r_exact.scores}"

    # Partial-name neighbor ("BBC Radio Cymru" vs "BBC One", "John Lennon" vs "John Queen") must NOT fire
    r_nbr1 = router.route_lessons("BBC Radio Cymru, by", pool_large, max_active=1)
    assert r_nbr1.matched == [], f"Neighbor false fire on BBC Radio Cymru: {r_nbr1.scores}"
    r_nbr2 = router.route_lessons("John Lennon, who is a citizen of", pool_large, max_active=1)
    assert r_nbr2.matched == [], f"Neighbor false fire on John Lennon: {r_nbr2.scores}"

    # Implicit answer-seeking fact is NOT dampened
    r_cat = router.route_lessons("What are my cats named?", pool_large, max_active=1)
    assert [m.lesson_id for m in r_cat.matched] == ["IMPLICIT-CAT"], f"Implicit cat missed: {r_cat.scores}"

    # 0.000000 sibling drift when adding/removing ENT-JOHN
    s_small = router.route_lessons("Who owns BBC One?", pool_small).scores["ENT-BBC"].score
    s_large = router.route_lessons("Who owns BBC One?", pool_large).scores["ENT-BBC"].score
    assert abs(s_small - s_large) == 0.0, f"Sibling drift detected: {s_small} vs {s_large}"

    # Verify auto pooling & query prefix detection for MiniLM / BGE / Qwen3-Embedding
    from universal_attn_memory.semantic_router import _detect_embedder_pooling_and_prefix, build_optional_reranker
    assert _detect_embedder_pooling_and_prefix("sentence-transformers/all-MiniLM-L6-v2") == ("mean", "")
    pool_bge, pref_bge = _detect_embedder_pooling_and_prefix("BAAI/bge-large-en-v1.5")
    assert pool_bge == "cls" and "searching relevant passages" in pref_bge
    assert _detect_embedder_pooling_and_prefix("Qwen/Qwen3-Embedding-0.6B") == ("last", "")
    assert build_optional_reranker("") is None and build_optional_reranker("off") is None
    print("[PASS] test_explicit_entity_scoping_and_zero_sibling_drift")


def main() -> None:
    test_exports_and_cli_flags()
    test_sibling_free_and_self_tuning()
    test_hosted_proxy_cache_safe_openai_and_anthropic()
    test_hosted_anthropic_multi_user_vault_no_key_leak()
    test_real_minilm_cpu_paraphrase_if_cached()
    test_explicit_entity_scoping_and_zero_sibling_drift()
    print("ALL test_semantic_router.py CHECKS PASSED")


if __name__ == "__main__":
    main()
