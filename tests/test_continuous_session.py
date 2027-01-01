# SPDX-License-Identifier: Apache-2.0
"""CPU unit tests for Stage 3 ContinuousSinterSession, gradual fade, rollback & hot-swap."""

from __future__ import annotations

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import pathlib
import sys
import tempfile
import threading
import types
import urllib.request

import numpy as np
import torch
from torch import nn

ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from universal_attn_memory import (
    BackendSpec,
    ContinuousModeController,
    ContinuousSessionConfig,
    ContinuousSinterSession,
    EmbedderPadAdapter,
    GatewayConfig,
    HashNgramEmbedder,
    MCP_PROMPTS,
    PadConfig,
    PersistentMoEWeightPad,
    SemanticSidecarRouter,
    SinterCodecConfig,
    SinterDualCodec,
    SinterDualCodecEmbedder,
    SinterMCPServer,
    SinterOpenAIProxy,
    SinterProxyConfig,
    StoredLesson,
    create_gateway_server,
    parse_continuous_command,
)
from universal_attn_memory.continuous_session import _encode_messages_for_branch
from universal_attn_memory.state_snapshot import SystemDelimiters


class _TinyEncoderBackbone(nn.Module):
    def __init__(self, vocab_size: int = 256, dim: int = 32) -> None:
        super().__init__()
        self.emb = nn.Embedding(vocab_size, dim)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor | None = None):
        return types.SimpleNamespace(last_hidden_state=self.emb(input_ids))


class _TinyTokenizer:
    def __call__(self, texts, padding=True, truncation=True, max_length=128, return_tensors="pt"):
        rows = []
        for t in texts:
            ids = [1 + (ord(c) % 250) for c in t[:max_length]] or [1]
            rows.append(ids)
        ml = max(len(r) for r in rows)
        inp = torch.zeros((len(rows), ml), dtype=torch.long)
        msk = torch.zeros((len(rows), ml), dtype=torch.long)
        for i, r in enumerate(rows):
            inp[i, : len(r)] = torch.tensor(r, dtype=torch.long)
            msk[i, : len(r)] = 1
        return {"input_ids": inp, "attention_mask": msk}


class _TinyCacheLayer:
    def __init__(self) -> None:
        self.keys = torch.zeros((1, 2, 0, 8))
        self.values = torch.zeros((1, 2, 0, 8))

    def update(self, k: torch.Tensor, v: torch.Tensor) -> None:
        if self.keys.numel() == 0:
            self.keys = k.clone()
            self.values = v.clone()
        else:
            self.keys = torch.cat((self.keys, k), dim=2)
            self.values = torch.cat((self.values, v), dim=2)


class _TinyCache:
    def __init__(self, num_layers: int = 2) -> None:
        self.layers = [_TinyCacheLayer() for _ in range(num_layers)]


class _FakeLM(nn.Module):
    """Minimal autoregressive toy model compatible with UnifiedStateSnapshotEngine."""

    def __init__(self, model_id: str, vocab_size: int = 128, num_layers: int = 2) -> None:
        super().__init__()
        try:
            from transformers import PretrainedConfig

            self.config = PretrainedConfig(
                _name_or_path=model_id,
                architectures=["TinyTestForCausalLM"],
                num_hidden_layers=num_layers,
                hidden_size=16,
                num_attention_heads=2,
                num_key_value_heads=2,
                head_dim=8,
                layer_types=["full_attention"] * num_layers,
            )
        except Exception:
            self.config = types.SimpleNamespace(
                _name_or_path=model_id,
                architectures=["TinyTestForCausalLM"],
                num_hidden_layers=num_layers,
                hidden_size=16,
                num_attention_heads=2,
                num_key_value_heads=2,
                head_dim=8,
                layer_types=["full_attention"] * num_layers,
                per_layer_config=None,
            )
            self.config.get_text_config = lambda decoder=True: self.config
        self.emb = nn.Embedding(vocab_size, 16)
        self.k_proj = nn.Linear(16, 16, bias=False)
        self.v_proj = nn.Linear(16, 16, bias=False)
        self.lm_head = nn.Linear(16, vocab_size, bias=False)
        self.num_layers = num_layers
        self.last_past_len = 0

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        past_key_values=None,
        cache_position=None,
        use_cache: bool = True,
    ):
        b, t = input_ids.shape
        h = self.emb(input_ids)
        pkv = past_key_values if past_key_values is not None else _TinyCache(self.num_layers)
        if past_key_values is not None and hasattr(past_key_values, "layers") and past_key_values.layers:
            k0 = getattr(past_key_values.layers[0], "keys", None)
            self.last_past_len = int(k0.shape[2]) if isinstance(k0, torch.Tensor) and k0.numel() > 0 else 0
        else:
            self.last_past_len = 0
        for lid in range(self.num_layers):
            k = self.k_proj(h).view(b, t, 2, 8).transpose(1, 2)
            v = self.v_proj(h).view(b, t, 2, 8).transpose(1, 2)
            if lid < len(pkv.layers):
                pkv.layers[lid].update(k, v)
        logits = self.lm_head(h)
        # Emit EOS (token 2) quickly after 2 generated tokens
        logits[:, :, 2] += 10.0 if self.last_past_len > 25 else 0.0
        return types.SimpleNamespace(logits=logits, past_key_values=pkv)


class _FakeChatTok:
    def __init__(self, implicit_sys: bool = False) -> None:
        self.bos_token_id = 1
        self.eos_token_id = 2
        self.pad_token_id = 0
        self.implicit_sys = implicit_sys

    def encode(self, text: str, add_special_tokens: bool = True) -> list[int]:
        body = [10 + (ord(c) % 100) for c in text[:24]] or [11]
        return ([1] + body) if add_special_tokens else body

    def decode(self, ids, skip_special_tokens: bool = True) -> str:
        return f"reply_{len(ids)}toks"

    def apply_chat_template(self, messages, tokenize: bool = True, add_generation_prompt: bool = True):
        out = [1]
        has_sys = any(m["role"] == "system" for m in messages)
        if self.implicit_sys and not has_sys:
            out.extend([3, 4, 55, 56, 5])  # implicit default system block!
        for m in messages:
            if m["role"] == "system":
                out.extend([3, 4])
                out.extend(self.encode(m["content"], add_special_tokens=False))
                out.append(5)
            elif m["role"] == "user":
                out.extend([6])
                out.extend(self.encode(m["content"], add_special_tokens=False))
                out.append(7)
            else:
                out.extend([8])
                out.extend(self.encode(m["content"], add_special_tokens=False))
                out.append(9)
        if add_generation_prompt:
            out.append(8)
        return out


def test_continuous_fade_reheat_core_and_supersession() -> None:
    torch.manual_seed(0)
    with tempfile.TemporaryDirectory() as tmp:
        emb = HashNgramEmbedder(dim=128)
        sess = ContinuousSinterSession.open(
            tmp,
            encoder=emb,
            pad_config=PadConfig(num_slots=8, canonical_dim=128, max_banks=16, bank_heat_decay=0.90),
            session_config=ContinuousSessionConfig(
                recent_window_turns=2,
                recall_min_cos=0.20,
                recall_margin=0.06,
                recall_min_secondary_cos=0.45,
            ),
        )
        sess.attach_callable_host(lambda mems, hist, q: f"MEM={len(mems)}|HIST={len(hist)}|Q={q}")

        # 1. Remember normal fact + pinned core identity fact
        r1 = sess.remember("Kira Novak is allergic to peanuts.")
        r2 = sess.remember("User prefers dark mode and concise answers.", pinned=True)
        assert r1["anchor_id"] != r2["anchor_id"]

        # 2. Simulate 20 turns passing -> normal fact fades smoothly, pinned stays 1.0!
        st = sess.simulate_turns_passing(20)
        mems = {m["anchor_id"]: m for m in sess.list_memories()}
        assert mems[r2["anchor_id"]]["heat"] == 1.0, "Pinned memory must never fade"
        assert mems[r1["anchor_id"]]["heat"] < 0.25, f"Expected smooth fade, got {mems[r1['anchor_id']]['heat']}"
        assert st["fading_anchors"] >= 1

        # 3. Direct recall reheats the faded memory & after 3 recalls promotes it to CORE (W_slow)!
        h_prev = mems[r1["anchor_id"]]["heat"]
        for _ in range(3):
            rr = sess.recall("Is Kira Novak allergic to peanuts?", reheat=True)
            assert rr.exact_anchors and rr.exact_anchors[0]["anchor_id"] == r1["anchor_id"]
        mems_after = {m["anchor_id"]: m for m in sess.list_memories()}
        assert mems_after[r1["anchor_id"]]["heat"] > h_prev + 0.30, "Recall must reheat memory"
        assert mems_after[r1["anchor_id"]]["core"] is True, "3 recalls must promote to core / W_slow"
        assert sess.pad.slow_bank.write_count.item() >= 1

        # 4. Explicit supersession overwrites in place & logs history
        sup = sess.supersede(
            "Kira Novak is allergic to peanuts.",
            "Kira Novak is allergic to shellfish, not peanuts.",
        )
        assert sup["anchor_id"] == r1["anchor_id"]
        mems_sup = {m["anchor_id"]: m for m in sess.list_memories()}
        assert "shellfish" in mems_sup[r1["anchor_id"]]["text"]
        assert len(mems_sup[r1["anchor_id"]]["superseded_history"]) == 1
        assert "peanuts" in mems_sup[r1["anchor_id"]]["superseded_history"][0]["text"]

        # 5. Rolling window gradual graduation (no compaction cliff!)
        res1 = sess.chat("We chose PostgreSQL 16 for the billing cluster.")
        assert res1.graduated_turn is None
        res2 = sess.chat("The CI runner uses port 9091 for Prometheus.")
        assert res2.graduated_turn is None
        res3 = sess.chat("Let's deploy on Friday morning.")
        assert res3.graduated_turn is not None, "Oldest turn must graduate smoothly into M_theta!"
        assert "PostgreSQL 16" in res3.graduated_turn["text"]
        assert len(sess.recent_turns) == 2

        # Even after rolling out of the recent window, Turn 1 is still recallable via M_theta!
        rr_grad = sess.recall("Which database did we choose for the billing cluster?")
        assert any("PostgreSQL 16" in a["text"] for a in rr_grad.exact_anchors)

        # 6. SHA-256 atomic save -> reopen -> rollback!
        snap_v1 = sess.save_checkpoint(tag="clean_v1")
        sess.remember("Corrupted hallucinated nonsense fact XYZ999.")
        snap_v2 = sess.save_checkpoint(tag="after_bad_write")
        assert snap_v2.version == snap_v1.version + 1

        reopened = ContinuousSinterSession.open(tmp, encoder=emb)
        assert len(reopened.recent_turns) == 2
        assert any("XYZ999" in m["text"] for m in reopened.list_memories())

        reopened.rollback(version=snap_v1.version)
        assert not any("XYZ999" in m["text"] for m in reopened.list_memories())
        assert any("shellfish" in m["text"] for m in reopened.list_memories())
    print("[PASS] test_continuous_fade_reheat_core_and_supersession")


def test_adaptive_margin_prevents_entity_bleed() -> None:
    d = 32
    pad = PersistentMoEWeightPad(PadConfig(num_slots=4, canonical_dim=d, max_banks=8))
    # Create 3 controlled keys: q matches A tightly (0.95), B tightly (0.92), C loosely (0.60)
    k_q = torch.zeros(d); k_q[0] = 1.0
    k_a = torch.zeros(d); k_a[0] = 0.95; k_a[1] = (1 - 0.95**2) ** 0.5
    k_b = torch.zeros(d); k_b[0] = 0.92; k_b[2] = (1 - 0.92**2) ** 0.5
    k_c = torch.zeros(d); k_c[0] = 0.60; k_c[3] = (1 - 0.60**2) ** 0.5

    pad.write(k_a, k_a.unsqueeze(0).expand(4, -1), exact_fact_text="Finn Hale dog is Biscuit.")
    pad.write(k_c, k_c.unsqueeze(0).expand(4, -1), exact_fact_text="Ines Vukovic dog is Pippin.")

    # Narrow single-fact query: C is 0.35 below A -> Adaptive Margin Gating keeps ONLY A!
    rr_narrow = pad.read(k_q, reheat=False, exact_top_k=3, exact_min_cos=0.35, exact_margin=0.06, exact_min_secondary_cos=0.55)
    assert len(rr_narrow.exact_anchors) == 1
    assert "Biscuit" in rr_narrow.exact_anchors[0]["text"]

    # Add sibling B within 0.03 of A -> Adaptive Margin Gating keeps A + B, still excludes C!
    pad.write(k_b, k_b.unsqueeze(0).expand(4, -1), exact_fact_text="Finn Hale drinks green tea.", supersede_cos=0.99)
    rr_broad = pad.read(k_q, reheat=False, exact_top_k=3, exact_min_cos=0.35, exact_margin=0.06, exact_min_secondary_cos=0.55)
    assert len(rr_broad.exact_anchors) == 2
    texts = {a["text"] for a in rr_broad.exact_anchors}
    assert "Finn Hale dog is Biscuit." in texts and "Finn Hale drinks green tea." in texts
    print("[PASS] test_adaptive_margin_prevents_entity_bleed")


def test_local_hf_host_snapshot_stacking_and_hotswap() -> None:
    torch.manual_seed(7)
    emb = HashNgramEmbedder(dim=64)
    sess = ContinuousSinterSession(
        encoder=emb,
        pad_config=PadConfig(num_slots=4, canonical_dim=64, max_banks=8),
        session_config=ContinuousSessionConfig(recall_min_cos=0.20, max_new_tokens=4),
    )
    sess.remember("Orion Vance owns a dog named Nova.")

    # Attach Host A (Ministral-style: no implicit system block)
    model_a = _FakeLM("HostModelA-3B")
    tok_a = _FakeChatTok(implicit_sys=False)
    rep_a = sess.attach_host(model_a, tok_a, host_name="HostModelA-3B", device="cpu")
    assert rep_a.snapshots_captured == 1
    res_a = sess.chat("What is Orion Vance dog named?")
    assert res_a.snapshots_stacked == 1
    assert model_a.last_past_len > 0

    # Hot-swap to Host B (Llama-style: implicit default system block stripped cleanly!)
    model_b = _FakeLM("HostModelB-3B")
    tok_b = _FakeChatTok(implicit_sys=True)
    delims_b = SystemDelimiters(sys_open_ids=[1, 3, 4], sys_close_ids=[5], bos_len=1, family="llama")
    stripped = _encode_messages_for_branch(
        tok_b, [{"role": "user", "content": "hi"}], delims_b, has_stacked_snapshots=True
    )
    assert stripped[0] == 6, f"Expected user turn header 6 after stripping implicit sys block, got {stripped}"

    rep_b = sess.attach_host(model_b, tok_b, host_name="HostModelB-3B", device="cpu")
    assert rep_b.model_fingerprint != rep_a.model_fingerprint
    assert rep_b.snapshots_captured == 1
    res_b = sess.chat("What is Orion Vance dog named?")
    assert res_b.snapshots_stacked == 1
    assert model_b.last_past_len > 0

    # Zero-invalidation persistent live cache + sliding-window snip/shift on local HF host!
    sess_live = ContinuousSinterSession(
        encoder=emb,
        pad_config=PadConfig(num_slots=4, canonical_dim=64, max_banks=8),
        session_config=ContinuousSessionConfig(
            recent_window_turns=2,
            recall_min_cos=0.20,
            max_new_tokens=3,
            zero_invalidation_live_cache=True,
        ),
    )
    sess_live.remember("Orion Vance owns a dog named Nova.")
    model_c = _FakeLM("HostModelC-3B")
    tok_c = _FakeChatTok(implicit_sys=False)
    sess_live.attach_host(model_c, tok_c, host_name="HostModelC-3B", device="cpu")
    sess_live.chat("Turn 1: Orion Vance dog?")
    sess_live.chat("Turn 2: weather check")
    sess_live.chat("Turn 3: overflow triggers zero-invalidation snip and shift")
    assert sess_live.live_cache_hits == 3, f"Expected 3 zero-invalidation live hits, got {sess_live.live_cache_hits}"
    assert sess_live.live_cache_snips == 1, f"Expected 1 zero-invalidation sliding-window snip, got {sess_live.live_cache_snips}"
    assert len(sess_live._live_turn_spans) == 2
    print("[PASS] test_local_hf_host_snapshot_stacking_and_hotswap")


def test_sinter_dual_codec_embedder_protocol() -> None:
    torch.manual_seed(3)
    cfg = SinterCodecConfig(backbone_name="tiny", canonical_dim=32, num_slots=6, unfreeze_top_layers=0)
    codec = SinterDualCodec(_TinyEncoderBackbone(dim=32), cfg)
    emb = SinterDualCodecEmbedder(codec, _TinyTokenizer(), device="cpu")
    vecs = emb.encode(["Finn Hale owns Biscuit.", "What is Finn Hale's dog?"])
    assert isinstance(vecs, np.ndarray) and vecs.shape == (2, 32)
    norms = np.linalg.norm(vecs, axis=-1)
    assert np.allclose(norms, 1.0, atol=1e-4)

    # Plug directly into Sinter's native SemanticSidecarRouter!
    router = SemanticSidecarRouter(embedder=emb)
    lessons = [
        StoredLesson(
            lesson_id="L1",
            rule="Finn Hale owns a golden retriever named Biscuit.",
            applicable=["Finn Hale owns a golden retriever named Biscuit."],
        )
    ]
    res = router.route_lessons("Finn Hale owns a golden retriever named Biscuit.", lessons)
    assert res is not None and "L1" in res.scores
    assert res.scores["L1"].score > 0.5
    print("[PASS] test_sinter_dual_codec_embedder_protocol")


def test_universal_slash_command_gateway_proxy_and_mcp() -> None:
    assert parse_continuous_command("/continuous") == ("toggle", "")
    assert parse_continuous_command("!continuous on") == ("on", "")
    assert parse_continuous_command("  /CONTINUOUS remember Port 8742  ") == ("remember", "Port 8742")
    assert parse_continuous_command("hello world") is None

    with tempfile.TemporaryDirectory() as tmp:
        db_path = str(pathlib.Path(tmp) / "sinter.db")
        upstream_hits: list[dict] = []

        class _FakeUpstream(BaseHTTPRequestHandler):
            def log_message(self, fmt, *args):
                pass

            def do_POST(self):
                n = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(n).decode("utf-8"))
                upstream_hits.append(body)
                resp = json.dumps({
                    "id": "up-1",
                    "object": "chat.completion",
                    "choices": [{"index": 0, "message": {"role": "assistant", "content": "upstream-ok"}, "finish_reason": "stop"}],
                }).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(resp)))
                self.end_headers()
                self.wfile.write(resp)

        up_srv = ThreadingHTTPServer(("127.0.0.1", 0), _FakeUpstream)
        up_port = up_srv.server_address[1]
        threading.Thread(target=up_srv.serve_forever, daemon=True).start()

        emb = HashNgramEmbedder(dim=128)
        gw_cfg = GatewayConfig(
            host="127.0.0.1",
            port=0,
            db_path=db_path,
            enable_ui=False,
            continuous_recent_window=2,
            continuous_trim_stride=1,
            backends=[
                BackendSpec(
                    name="local",
                    upstream=f"http://127.0.0.1:{up_port}",
                    protocol="openai",
                    models=["local-3b"],
                    default=True,
                    kv_memory="off",
                )
            ],
        )
        gw_srv, gw = create_gateway_server(gw_cfg, embedder=emb)
        gw_port = gw_srv.server_address[1]
        threading.Thread(target=gw_srv.serve_forever, daemon=True).start()
        mcp = SinterMCPServer(db_path=db_path, embedder=emb)

        try:
            def _post(path: str, payload: dict) -> tuple[int, dict, bytes]:
                req = urllib.request.Request(
                    f"http://127.0.0.1:{gw_port}{path}",
                    data=json.dumps(payload).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=5) as r:
                    return r.status, dict(r.headers.items()), r.read()

            # 1. MCP advertises prompts + exposes /sinter:continuous prompt & sinter_continuous tool
            init_res = mcp.handle_jsonrpc({"jsonrpc": "2.0", "id": 1, "method": "initialize"})["result"]
            assert "prompts" in init_res["capabilities"]
            prompts = mcp.handle_jsonrpc({"jsonrpc": "2.0", "id": 2, "method": "prompts/list"})["result"]["prompts"]
            assert any(p["name"] == "continuous" for p in prompts) and len(MCP_PROMPTS) >= 1

            # 2. Toggle ON via MCP prompt -> Gateway immediately sees ON (cross-process sync!)
            pget = mcp.handle_jsonrpc({
                "jsonrpc": "2.0",
                "id": 3,
                "method": "prompts/get",
                "params": {"name": "continuous", "arguments": {"args": "on"}},
            })["result"]
            assert "ON" in pget["messages"][0]["content"]["text"]
            assert gw.proxy.continuous.is_enabled("global") is True

            # 3. Store memory via MCP tool -> visible to Gateway immediately
            mcp.call_tool("sinter_continuous", {"action": "remember", "text": "Project Helios runs on port 7741."})

            # 4. Wire commands (/continuous & !continuous) intercept with 0 upstream LLM calls (JSON + SSE + Anthropic)
            before_hits = len(upstream_hits)
            st1, h1, raw1 = _post("/v1/chat/completions", {
                "model": "local-3b",
                "messages": [{"role": "user", "content": "!continuous status"}],
            })
            assert st1 == 200 and h1.get("X-Sinter-Skipped") == "continuous_command"
            assert "Continuous Sinter: **ON**" in json.loads(raw1)["choices"][0]["message"]["content"]

            st2, _, raw2 = _post("/v1/chat/completions", {
                "model": "local-3b",
                "stream": True,
                "messages": [{"role": "user", "content": "/continuous memories"}],
            })
            assert st2 == 200 and b"Project Helios runs on port 7741." in raw2 and b"[DONE]" in raw2

            st3, _, raw3 = _post("/v1/messages", {
                "model": "local-3b",
                "stream": True,
                "messages": [{"role": "user", "content": "!continuous status"}],
            })
            assert st3 == 200 and b"event: message_stop" in raw3
            assert len(upstream_hits) == before_hits, "Wire commands must use 0 upstream tokens!"

            # 5. Real chat turn with Continuous ON: graduates old turns beyond window=2 & recalls memory cache-safely!
            st4, h4, _ = _post("/v1/chat/completions", {
                "model": "local-3b",
                "messages": [
                    {"role": "user", "content": "Our canary cluster codename is OBSIDIAN-FOX."},
                    {"role": "assistant", "content": "Got it, canary cluster is OBSIDIAN-FOX."},
                    {"role": "user", "content": "Staging runs on Tuesday."},
                    {"role": "assistant", "content": "Noted."},
                    {"role": "user", "content": "Check billing logs."},
                    {"role": "assistant", "content": "Logs look clean."},
                    {"role": "user", "content": "Which port does Project Helios run on?"},
                ],
            })
            assert st4 == 200 and len(upstream_hits) == 1
            assert h4.get("X-Sinter-Continuous") == "on"
            assert int(h4.get("X-Sinter-Continuous-Graduated", "0")) >= 1
            forwarded_msgs = upstream_hits[-1]["messages"]
            # Oldest turn trimmed out of raw messages & graduated into M_theta, while Helios memory injected in tail!
            assert len(forwarded_msgs) < 7
            assert "7741" in forwarded_msgs[-1]["content"]

            # 6. HTTP control API (/api/continuous/status & /api/continuous/command)
            with urllib.request.urlopen(f"http://127.0.0.1:{gw_port}/api/continuous/status", timeout=5) as r:
                st_api = json.loads(r.read().decode("utf-8"))
            assert st_api["enabled"] is True and st_api["pad"]["num_anchors"] >= 2

            st5, _, raw5 = _post("/api/continuous/command", {"command": "off"})
            assert st5 == 200 and json.loads(raw5)["enabled"] is False
            assert mcp.continuous.is_enabled("global") is False
        finally:
            mcp.close()
            gw_srv.shutdown()
            gw.close()
            up_srv.shutdown()
    print("[PASS] test_universal_slash_command_gateway_proxy_and_mcp")


def test_stride_cache_friendly_trim_tool_safety_and_dim_migration() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        pad_dir = pathlib.Path(tmp) / "pad"
        emb_128 = HashNgramEmbedder(dim=128)
        ctrl = ContinuousModeController(
            pad_dir,
            encoder=emb_128,
            default_enabled=True,
            recent_window_turns=2,
            trim_stride=2,
            trim_graduated_messages=True,
        )

        # 1. Overflow=1 (< stride=2): graduates into M_theta, trims 0 messages (100% prefix cache preserved!)
        p3 = {
            "messages": [
                {"role": "system", "content": "You are helpful."},
                {"role": "user", "content": "Turn 1 alpha port 4100."},
                {"role": "assistant", "content": "Noted 4100."},
                {"role": "user", "content": "Turn 2 beta."},
                {"role": "assistant", "content": "Noted beta."},
                {"role": "user", "content": "Turn 3 gamma."},
                {"role": "assistant", "content": "Noted gamma."},
                {"role": "user", "content": "Current question?"},
            ]
        }
        m3 = ctrl.augment_proxy_turn(p3, "Current question?", scope="global")
        assert m3["graduated"] == 1 and m3["trimmed"] == 0, f"Expected shadow graduate before stride, got {m3}"
        assert len(p3["messages"]) == 8

        # 2. Overflow=2 (== stride=2) where Turn 2 is an OpenAI tool-heavy turn and Turn 3 is also tool-heavy:
        #    - Turn 1 (2 msgs) + Turn 2 (user + asst(tool_calls) + tool + final asst = 4 msgs) drop ATOMICALLY (6 msgs)!
        #    - System msg + Turn 3 (including its tool_calls + tool result!) + Turn 4 + active prompt stay 100% intact!
        p4 = {
            "messages": [
                {"role": "system", "content": "You are helpful."},
                {"role": "user", "content": "Turn 1 alpha port 4100."},
                {"role": "assistant", "content": "Noted 4100."},
                {"role": "user", "content": "Turn 2 inspect beta logs on host-9."},
                {"role": "assistant", "content": "", "tool_calls": [{"id": "tc_old", "type": "function", "function": {"name": "read_logs", "arguments": "{}"}}]},
                {"role": "tool", "tool_call_id": "tc_old", "content": "huge raw log output " * 20},
                {"role": "assistant", "content": "Found host-9 beta logs healthy."},
                {"role": "user", "content": "Turn 3 check disk usage."},
                {"role": "assistant", "content": "", "tool_calls": [{"id": "tc_keep", "type": "function", "function": {"name": "df_check", "arguments": "{}"}}]},
                {"role": "tool", "tool_call_id": "tc_keep", "content": "ok 42%"},
                {"role": "assistant", "content": "Disk is at 42%."},
                {"role": "user", "content": "Turn 4 delta."},
                {"role": "assistant", "content": "Noted delta."},
                {"role": "user", "content": "Recall Turn 1 alpha port 4100 details?"},
            ]
        }
        m4 = ctrl.augment_proxy_turn(p4, "Recall Turn 1 alpha port 4100 details?", scope="global")
        assert m4["trimmed"] == 6, f"Expected Turn 1 (2 msgs) + tool-heavy Turn 2 (4 msgs) = 6 trimmed, got {m4}"
        assert p4["messages"][0]["role"] == "system"
        # Old tool_call/tool result dropped together (zero orphans), recent tc_keep pair preserved intact!
        assert not any(m.get("tool_call_id") == "tc_old" for m in p4["messages"])
        assert any(m.get("tool_call_id") == "tc_keep" for m in p4["messages"])
        assert "4100" in m4["block"]
        # Verify tool-heavy Turn 2 graduated cleanly with tool name + conclusion (not raw log dump!)
        mems_after_t2 = ctrl.execute_command("memories", scope="global")["memories"]
        t2_mem = [m for m in mems_after_t2 if "host-9" in m["text"]]
        assert t2_mem and "read_logs" in t2_mem[0]["text"] and "huge raw log output" not in t2_mem[0]["text"]

        # 2b. Anthropic tool_use + role="user" tool_result atomic grouping + per-scope graduated_hashes isolation!
        p_anth = {
            "messages": [
                {"role": "user", "content": "Mind status: inspect cluster-7 firewall."},
                {"role": "assistant", "content": [{"type": "tool_use", "id": "tu_1", "name": "check_fw", "input": {}}]},
                {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "tu_1", "content": "open 443"}]},
                {"role": "assistant", "content": [{"type": "text", "text": "Cluster-7 firewall allows 443."}]},
                {"role": "user", "content": "Mind status: inspect cluster-8."},
                {"role": "assistant", "content": [{"type": "tool_use", "id": "tu_2", "name": "check_fw", "input": {}}]},
                {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "tu_2", "content": "open 8080"}]},
                {"role": "assistant", "content": [{"type": "text", "text": "Cluster-8 firewall allows 8080."}]},
                {"role": "user", "content": "Recent turn A."},
                {"role": "assistant", "content": [{"type": "text", "text": "Ack A."}]},
                {"role": "user", "content": "Recent turn B."},
                {"role": "assistant", "content": [{"type": "text", "text": "Ack B."}]},
                {"role": "user", "content": "Current prompt"},
            ]
        }
        m_anth = ctrl.augment_proxy_turn(p_anth, "Current prompt", scope="proj_anth", api_format="anthropic")
        assert m_anth["graduated"] == 2 and m_anth["trimmed"] == 8, f"Expected 2 atomic 4-msg Anthropic turns trimmed, got {m_anth}"
        assert len(p_anth["messages"]) == 5  # Recent A (2) + Recent B (2) + Current prompt (1)
        assert not any(
            isinstance(m.get("content"), list) and any(b.get("type") in ("tool_use", "tool_result") for b in m["content"])
            for m in p_anth["messages"]
        )
        # Per-scope graduated_hashes_by_scope isolated between global and proj_anth!
        gh_map = ctrl._state["graduated_hashes_by_scope"]
        assert "global" in gh_map and "proj_anth" in gh_map
        assert set(gh_map["global"]).isdisjoint(set(gh_map["proj_anth"]))

        # 3. Shadow-graduated mode (/continuous trim off): never trims messages
        ctrl.execute_command("trim off", scope="global")
        p_shadow = {
            "messages": [
                {"role": "user", "content": "S1"}, {"role": "assistant", "content": "A1"},
                {"role": "user", "content": "S2"}, {"role": "assistant", "content": "A2"},
                {"role": "user", "content": "S3"}, {"role": "assistant", "content": "A3"},
                {"role": "user", "content": "S4"}, {"role": "assistant", "content": "A4"},
                {"role": "user", "content": "S5"},
            ]
        }
        ms = ctrl.augment_proxy_turn(p_shadow, "S5", scope="global")
        assert ms["trimmed"] == 0 and len(p_shadow["messages"]) == 9

        # 4. Embedder dimension upgrade (128D -> 256D) auto-migrates losslessly with zero crash!
        ctrl.execute_command("pin Core preference: dark mode only.", scope="global")
        ctrl.execute_command("remember Service Z runs on port 5000.", scope="global")
        ctrl.execute_command("supersede Service Z runs on port 5000. || Service Z runs on port 5050.", scope="global")

        emb_256 = HashNgramEmbedder(dim=256)
        ctrl_256 = ContinuousModeController(pad_dir, encoder=emb_256)
        st_256 = ctrl_256.status_dict(scope="global")
        assert st_256["pad_dim"] == 256
        mems_256 = ctrl_256.execute_command("memories", scope="global")["memories"]
        assert any(m["pinned"] and "dark mode" in m["text"] for m in mems_256)
        sup_m = [m for m in mems_256 if "5050" in m["text"]]
        assert sup_m and len(sup_m[0]["superseded_history"]) == 1
        assert "5000" in sup_m[0]["superseded_history"][0]["text"]
    print("[PASS] test_stride_cache_friendly_trim_tool_safety_and_dim_migration")


def test_persona_cores_stacking_mixing_cloning_and_isolation() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        pad_dir = pathlib.Path(tmp) / "pad"
        emb = HashNgramEmbedder(dim=128)
        ctrl = ContinuousModeController(
            pad_dir,
            encoder=emb,
            default_enabled=True,
            recent_window_turns=1,
            trim_stride=1,
        )

        # 1. Create two distinct Persona Cores with voice/role directives
        r_c = ctrl.execute_command("core new coding Concise systems engineer who tests before committing.")
        r_h = ctrl.execute_command("core new homelab ROCm and Linux lab specialist watching GPU boundaries.")
        assert r_c["ok"] and r_h["ok"]

        # 2. Targeted @core writes keep domain memories isolated
        ctrl.execute_command("pin @coding Always run CPU unit tests before committing diffs.")
        ctrl.execute_command("remember @coding Sinter uses cache_safe tail injection for hosted APIs.")
        ctrl.execute_command("remember @homelab NemoChonk runs on GPU 0 through 3 on port 8080; never touch them.")

        # 3. Mount BOTH cores simultaneously with weights (coding primary, homelab secondary)
        r_use = ctrl.execute_command("core use coding:1.0 + homelab:0.85")
        assert r_use["ok"] and r_use["primary_core"] == "coding"
        assert len(r_use["active_cores"]) == 2

        # 4. Multi-core turn recalls across BOTH cores + emits [Active Persona Cores], while graduating ONLY into primary (`coding`)!
        payload = {
            "messages": [
                {"role": "user", "content": "We refactored the parser module to use dataclasses."},
                {"role": "assistant", "content": "Clean refactor."},
                {"role": "user", "content": "Next we will check the CLI parser."},
                {"role": "assistant", "content": "Sounds good."},
                {"role": "user", "content": "Which GPUs does NemoChonk run on port 8080?"},
            ]
        }
        aug = ctrl.augment_proxy_turn(payload, "Which GPUs does NemoChonk run on port 8080?", scope="global")
        assert aug["active"] is True
        assert aug["active_cores"] == ["coding:1.00", "homelab:0.85"]
        assert "[Active Persona Cores]" in aug["block"]
        assert "Concise systems engineer" in aug["block"]
        assert "ROCm and Linux lab specialist" in aug["block"]
        assert "NemoChonk runs on GPU 0 through 3" in aug["block"]
        # Graduated coding turn landed in `coding` (primary), NOT in `homelab`!
        homelab_mems = ctrl.execute_command("memories homelab")["memories"]
        coding_mems = ctrl.execute_command("memories coding")["memories"]
        assert all("dataclasses" not in m["text"] for m in homelab_mems)
        assert any("dataclasses" in m["text"] for m in coding_mems)

        # 5. Live weight dial + unload + clone
        assert ctrl.execute_command("core weight homelab 0.5")["ok"]
        r_clone = ctrl.execute_command("core clone coding coding-exp")
        assert r_clone["ok"] and r_clone["anchors"] == len(coding_mems)
        ctrl.execute_command("remember @coding-exp Experimental throwaway memory ZZZ.")
        assert all("ZZZ" not in m["text"] for m in ctrl.execute_command("memories coding")["memories"])

        # 6. Permanent Mix: coding:1.0 + homelab:0.6 -> lab-partner (leaves sources untouched!)
        r_mix = ctrl.execute_command("core mix coding:1.0 + homelab:0.6 -> lab-partner")
        assert r_mix["ok"] and r_mix["core"] == "lab-partner"
        mix_mems = ctrl.execute_command("memories lab-partner")["memories"]
        assert any("NemoChonk" in m["text"] for m in mix_mems)
        assert any("cache_safe" in m["text"] for m in mix_mems)
        assert any(m["pinned"] and "CPU unit tests" in m["text"] for m in mix_mems)
        # Verify scaled heat from weight 0.6 on non-pinned homelab memory
        hl_in_mix = [m for m in mix_mems if "NemoChonk" in m["text"]][0]
        assert hl_in_mix["heat"] <= 0.65
        assert hl_in_mix["meta"]["source_core"] == "homelab"

        # Switch to the new hybrid core & verify blended persona + persistence across reload!
        assert ctrl.execute_command("core use lab-partner")["ok"]
        ctrl2 = ContinuousModeController(pad_dir, encoder=emb)
        st2 = ctrl2.status_dict(scope="global")
        assert st2["primary_core"] == "lab-partner"
        assert "lab-partner" in st2["available_cores"]
        assert "coding" in st2["active_cores"][0]["persona"] and "homelab" in st2["active_cores"][0]["persona"]

        # 7. Safe delete (non-default succeeds; default blocked)
        assert ctrl2.execute_command("core delete coding-exp")["ok"] is True
        assert ctrl2.execute_command("core delete default")["ok"] is False
    print("[PASS] test_persona_cores_stacking_mixing_cloning_and_isolation")


def test_tool_continuation_rounds_keep_identical_trimmed_prefix() -> None:
    """Verify Round 1 (user) -> Round 2 (tool result) -> Round 3 (tool result) trim identically on OpenAI & Anthropic."""
    with tempfile.TemporaryDirectory() as tmp:
        db_path = str(pathlib.Path(tmp) / "sinter.db")
        proxy = SinterOpenAIProxy(
            SinterProxyConfig(
                upstream_url="http://127.0.0.1:9",
                db_path=db_path,
                hosted_mode=True,
                router_mode="keyword",
                continuous_default_enabled=True,
                continuous_recent_window=2,
                continuous_trim_stride=2,
            )
        )
        try:
            # --- OpenAI multi-round mind turn ---
            base_history = [
                {"role": "system", "content": "You are a Worldbox mind."},
                {"role": "user", "content": "Status: tick 10 wood=5"},
                {"role": "assistant", "content": "", "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "chop", "arguments": "{}"}}]},
                {"role": "tool", "tool_call_id": "c1", "content": "wood=6"},
                {"role": "assistant", "content": "Chopped wood."},
                {"role": "user", "content": "Status: tick 20 stone=2"},
                {"role": "assistant", "content": "Idle."},
                {"role": "user", "content": "Status: tick 30 food=9"},
                {"role": "assistant", "content": "Exploring."},
                {"role": "user", "content": "Status: tick 40"},
                {"role": "assistant", "content": "Resting."},
                {"role": "user", "content": "Status: tick 50 build shelter"},
            ]
            out_r1, h_r1 = proxy.prepare_request({"model": "m", "messages": list(base_history)}, {}, api_format="openai")
            assert h_r1["X-Sinter-Continuous"] == "on"
            assert int(h_r1["X-Sinter-Continuous-Trimmed"]) == 6  # Turn 1 (4 msgs) + Turn 2 (2 msgs)
            turn_after_r1 = proxy.continuous.status_dict()["pad"]["turn"]
            anc_after_r1 = proxy.continuous.status_dict()["pad"]["num_anchors"]

            r2_in = list(base_history) + [
                {"role": "assistant", "content": "", "tool_calls": [{"id": "c2", "type": "function", "function": {"name": "scan", "arguments": "{}"}}]},
                {"role": "tool", "tool_call_id": "c2", "content": "clearing north"},
            ]
            out_r2, h_r2 = proxy.prepare_request({"model": "m", "messages": r2_in}, {}, api_format="openai")
            assert h_r2["X-Sinter-Skipped"] == "tool_continuation"
            assert int(h_r2["X-Sinter-Continuous-Trimmed"]) == 6
            assert proxy.continuous.status_dict()["pad"]["turn"] == turn_after_r1, "Tool continuation must NOT advance decay clock"
            assert proxy.continuous.status_dict()["pad"]["num_anchors"] == anc_after_r1, "Tool continuation must NOT graduate again"
            # Prefix up to current user msg is identical to Round 1's trimmed history!
            assert out_r2["messages"][: len(out_r1["messages"]) - 1] == out_r1["messages"][:-1]

            r3_in = list(r2_in) + [
                {"role": "assistant", "content": "", "tool_calls": [{"id": "c3", "type": "function", "function": {"name": "build", "arguments": "{}"}}]},
                {"role": "tool", "tool_call_id": "c3", "content": "built"},
            ]
            out_r3, h_r3 = proxy.prepare_request({"model": "m", "messages": r3_in}, {}, api_format="openai")
            assert int(h_r3["X-Sinter-Continuous-Trimmed"]) == 6
            # Entire Round 2 message array is a byte-exact prefix of Round 3!
            assert out_r3["messages"][: len(out_r2["messages"])] == out_r2["messages"]

            # --- Anthropic multi-round mind turn (role="user" tool_result) ---
            anth_r1 = [
                {"role": "user", "content": "Status: tick 100"},
                {"role": "assistant", "content": [{"type": "tool_use", "id": "a1", "name": "look", "input": {}}]},
                {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "a1", "content": "river"}]},
                {"role": "assistant", "content": [{"type": "text", "text": "Saw river."}]},
                {"role": "user", "content": "Status: tick 110"},
                {"role": "assistant", "content": [{"type": "text", "text": "Walking."}]},
                {"role": "user", "content": "Status: tick 120"},
                {"role": "assistant", "content": [{"type": "text", "text": "Fishing."}]},
                {"role": "user", "content": "Status: tick 130"},
                {"role": "assistant", "content": [{"type": "text", "text": "Cooking."}]},
                {"role": "user", "content": "Status: tick 140 plan camp"},
            ]
            a_out1, ah1 = proxy.prepare_request({"model": "claude-x", "messages": list(anth_r1)}, {}, api_format="anthropic")
            assert int(ah1["X-Sinter-Continuous-Trimmed"]) == 6
            anth_r2 = list(anth_r1) + [
                {"role": "assistant", "content": [{"type": "tool_use", "id": "a2", "name": "place_camp", "input": {}}]},
                {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "a2", "content": "camp ok"}]},
            ]
            a_out2, ah2 = proxy.prepare_request({"model": "claude-x", "messages": anth_r2}, {}, api_format="anthropic")
            assert ah2["X-Sinter-Skipped"] == "tool_continuation"
            assert int(ah2["X-Sinter-Continuous-Trimmed"]) == 6
            assert a_out2["messages"][: len(a_out1["messages"]) - 1] == a_out1["messages"][:-1]
        finally:
            proxy.close()
    print("[PASS] test_tool_continuation_rounds_keep_identical_trimmed_prefix")


def test_compact_disk_footprint_pruning_and_legacy_migration() -> None:
    """Verify 50 memories at 384D stay tiny (~1-4 MB total, ring-buffered) & legacy 16-slot pads auto-compact."""
    with tempfile.TemporaryDirectory() as tmp:
        emb = HashNgramEmbedder(dim=384)

        # 1. Fresh compact ContinuousModeController with 50 distinct memories & 50 autosaves
        pad_dir = pathlib.Path(tmp) / "compact_pad"
        ctrl = ContinuousModeController(pad_dir, encoder=emb, default_enabled=True)
        for i in range(50):
            ctrl.execute_command(f"remember Episode {i}: village_{i} harvested {100 + i} timber near river_{i}.")

        st = ctrl.status_dict()
        snaps = ctrl.execute_command("snapshots")["snapshots"]
        assert len(snaps) <= 4, f"Ring buffer must cap auto snapshots to <=4, got {len(snaps)}"
        latest_pt = pad_dir / snaps[-1]["filename"]
        single_mb = latest_pt.stat().st_size / (1024 * 1024)
        total_mb = st["disk_mb"]
        assert single_mb < 2.0, f"Single 384D 50-mem snapshot should be <2 MB (was 279 MB!), got {single_mb:.2f} MB"
        assert total_mb < 8.0, f"Total pad dir after 50 writes should be <8 MB (was 4 GB!), got {total_mb:.2f} MB"

        # 2. Legacy bloated 16-slot / H=256 pad with 5 old autosaves auto-compacts losslessly on open!
        legacy_dir = pathlib.Path(tmp) / "legacy_bloated"
        leg_sess = ContinuousSinterSession(
            encoder=emb,
            pad_dir=legacy_dir,
            pad_config=PadConfig(num_slots=16, canonical_dim=384, bank_hidden_dim=256, max_banks=64, spawn_cos_threshold=0.68),
        )
        for i in range(5):
            leg_sess.remember(f"Legacy world fact {i}: citadel_{i} holds {50 + i} ore.")
            leg_sess.save_checkpoint(tag=f"auto_t{i + 1}")
        before_bytes = leg_sess.store.total_disk_bytes()
        assert before_bytes > 40 * 1024 * 1024, f"Expected bloated legacy pad >40 MB, got {before_bytes / 1e6:.1f} MB"

        # Opening via ContinuousModeController triggers automatic lossless compaction + legacy auto-snapshot pruning!
        ctrl_mig = ContinuousModeController(legacy_dir, encoder=emb)
        st_mig = ctrl_mig.status_dict()
        after_bytes = ctrl_mig._ensure_session_locked("default").store.total_disk_bytes()
        mems_mig = ctrl_mig.execute_command("memories")["memories"]
        assert len(mems_mig) == 5 and all("citadel_" in m["text"] for m in mems_mig)
        assert after_bytes < before_bytes / 20.0, (
            f"Expected >20x disk reduction on compaction, before={before_bytes / 1e6:.1f} MB after={after_bytes / 1e6:.2f} MB"
        )
        print(
            f"[PASS] test_compact_disk_footprint_pruning_and_legacy_migration "
            f"(50-mem snap={single_mb:.2f}MB, dir={total_mb:.2f}MB; legacy {before_bytes/1e6:.1f}MB -> {after_bytes/1e6:.2f}MB)"
        )


def test_tool_round_sinter_memory_replay_and_epoch_reset_budget() -> None:
    """Verify:
    1. Tool-round <sinter_memory> replay keeps Round 1 and Round 2..N 100% byte-for-byte
       identical up through the latest human user turn (OpenAI & Anthropic).
    2. Token-budget Epoch Reset (max_window_tokens + min_keep_turns) grows with 0 trims
       until budget is crossed, resets cleanly to min_keep_turns, and stays prefix-locked
       across every subsequent turn in the new epoch AND across tool continuations.
    3. Optional Stage-2 Cross-Encoder reranker reranks Stage-1 hits and filters idle negatives.
    """
    from universal_attn_memory.proxy import SinterOpenAIProxy, SinterProxyConfig

    with tempfile.TemporaryDirectory() as tmp:
        emb = HashNgramEmbedder(dim=384)
        db_p = str(pathlib.Path(tmp) / "sinter.db")
        pad_p = str(pathlib.Path(tmp) / "pad")

        class _MockReranker:
            name = "mock-reranker"

            def score(self, query: str, docs: list[str]) -> list[float]:
                out = []
                for d in docs:
                    if "silver-pine" in d.lower() and "redis" in query.lower():
                        out.append(4.5)
                    elif "quantum" in query.lower():
                        out.append(-3.5)
                    else:
                        out.append(-1.2)
                return out

        cfg = SinterProxyConfig(
            upstream_url="http://127.0.0.1:9",
            db_path=db_p,
            injection_mode="cache_safe",
            router_mode="keyword",
            continuous_pad_dir=pad_p,
            continuous_default_enabled=True,
            continuous_max_window_tokens=600,
            continuous_min_keep_turns=2,
        )
        proxy = SinterOpenAIProxy(cfg)
        proxy.continuous.encoder = emb
        proxy.continuous.reranker = _MockReranker()
        try:
            # Seed a lived memory so Round 1 injects <sinter_memory>
            proxy.continuous.execute_command("remember Staging Redis cluster codename is SILVER-PINE on port 6380.")

            # --- 1. Tool-round <sinter_memory> replay (OpenAI & Anthropic) ---
            r1_msgs = [
                {"role": "system", "content": "You are a helpful ops agent."},
                {"role": "user", "content": "Check the staging Redis cluster codename and ping it."},
            ]
            out1, h1 = proxy.prepare_request({"model": "m", "messages": list(r1_msgs)}, {}, api_format="openai")
            assert "<sinter_memory>" in out1["messages"][-1]["content"]
            assert "SILVER-PINE" in out1["messages"][-1]["content"]

            r2_msgs = list(r1_msgs) + [
                {"role": "assistant", "content": "", "tool_calls": [{"id": "t1", "type": "function", "function": {"name": "ping", "arguments": "{}"}}]},
                {"role": "tool", "tool_call_id": "t1", "content": "PONG"},
            ]
            out2, h2 = proxy.prepare_request({"model": "m", "messages": r2_msgs}, {}, api_format="openai")
            assert h2.get("X-Sinter-Tool-Replay") == "1"
            # ENTIRE Round 1 message list (including User_N + <sinter_memory>) is a byte-exact prefix of Round 2!
            assert out2["messages"][: len(out1["messages"])] == out1["messages"], (
                f"OpenAI Round 2 prefix diverged from Round 1!\nR1={out1['messages']}\nR2={out2['messages'][:len(out1['messages'])]}"
            )

            # Anthropic tool_result user message must NOT receive <sinter_memory>; human user turn gets exact replay!
            anth1 = [{"role": "user", "content": [{"type": "text", "text": "Check the staging Redis cluster codename."}]}]
            ao1, ah1 = proxy.prepare_request({"model": "claude-x", "messages": list(anth1)}, {}, api_format="anthropic")
            assert any("SILVER-PINE" in str(b.get("text", "")) for b in ao1["messages"][0]["content"])
            anth2 = list(anth1) + [
                {"role": "assistant", "content": [{"type": "tool_use", "id": "u1", "name": "ping", "input": {}}]},
                {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "u1", "content": "PONG"}]},
            ]
            ao2, ah2 = proxy.prepare_request({"model": "claude-x", "messages": anth2}, {}, api_format="anthropic")
            assert ah2.get("X-Sinter-Tool-Replay") == "1"
            assert ao2["messages"][: len(ao1["messages"])] == ao1["messages"], "Anthropic Round 2 prefix diverged!"

            # Idle query (negative reranker logit) -> 0 memories recalled, no replay!
            idle_out, _ = proxy.prepare_request(
                {"model": "m", "messages": [{"role": "user", "content": "Explain quantum chromodynamics."}]},
                {},
                api_format="openai",
            )
            assert "<sinter_memory>" not in idle_out["messages"][-1]["content"]

            # --- 2. Token-budget Epoch Reset stability ---
            # Each completed turn is ~180 tokens (~720 chars); budget=600 allows 3 turns, resets on 4th keeping 2!
            filler = "x" * 340
            hist: list[dict[str, Any]] = [{"role": "system", "content": "World Laws."}]
            trimmed_seq: list[int] = []
            first_kept_contents: list[str] = []
            for t_idx in range(1, 9):
                req_msgs = list(hist) + [{"role": "user", "content": f"Turn {t_idx} status: {filler}"}]
                out_t, ht = proxy.prepare_request({"model": "m", "messages": req_msgs}, {}, api_format="openai")
                trimmed_seq.append(int(ht.get("X-Sinter-Continuous-Trimmed", "0")))
                # First non-system user message after trim
                first_u = next(m["content"] for m in out_t["messages"] if m["role"] == "user")
                first_kept_contents.append(first_u[:12])
                # Verify tool continuation on the same turn trims IDENTICALLY
                tc_msgs = list(req_msgs) + [
                    {"role": "assistant", "content": "", "tool_calls": [{"id": f"c{t_idx}", "type": "function", "function": {"name": "act", "arguments": "{}"}}]},
                    {"role": "tool", "tool_call_id": f"c{t_idx}", "content": "ok"},
                ]
                out_tc, htc = proxy.prepare_request({"model": "m", "messages": tc_msgs}, {}, api_format="openai")
                assert int(htc.get("X-Sinter-Continuous-Trimmed", "0")) == trimmed_seq[-1]
                assert out_tc["messages"][: len(out_t["messages"])] == out_t["messages"]
                # Append completed turn to history
                hist.append({"role": "user", "content": f"Turn {t_idx} status: {filler}"})
                hist.append({"role": "assistant", "content": f"Turn {t_idx} reply: {filler}"})

            # Must have 0 trims early, then trigger an epoch reset, then HOLD the same epoch start on the next turn!
            assert trimmed_seq[0] == 0 and trimmed_seq[1] == 0, f"Should not trim before budget: {trimmed_seq}"
            first_reset_i = next(i for i, v in enumerate(trimmed_seq) if v > 0)
            assert trimmed_seq[first_reset_i + 1] == trimmed_seq[first_reset_i], (
                f"Epoch start MUST stay prefix-locked on the turn after reset! seq={trimmed_seq}"
            )
            assert first_kept_contents[first_reset_i + 1] == first_kept_contents[first_reset_i]

            # --- 3. /continuous budget command ---
            bres = proxy.continuous.execute_command("budget 24000 3", scope="mind_1")
            assert bres["ok"] and bres["status"]["max_window_tokens"] == 24000 and bres["status"]["min_keep_turns"] == 3
            assert proxy.continuous.status_dict(scope="mind_2")["max_window_tokens"] == 600  # scope isolated!
            boff = proxy.continuous.execute_command("budget off", scope="mind_1")
            assert boff["ok"] and boff["status"]["max_window_tokens"] == 0
        finally:
            proxy.close()
    print("[PASS] test_tool_round_sinter_memory_replay_and_epoch_reset_budget")


def test_zero_llm_two_hop_bridge_and_chronological_neighbor_stitch() -> None:
    """Verify Zero-LLM 2-Hop Bridge Expansion + Chronological Neighbor Stitching & Idle 0-FPR."""
    torch.manual_seed(11)
    emb = HashNgramEmbedder(dim=256)

    # 1. Multi-hop 2-hop bridge discovery (query mentions Topic 1 -> Bridge Entity -> Answer in Turn B!)
    sess_1hop = ContinuousSinterSession(
        encoder=emb,
        pad_config=PadConfig(num_slots=4, canonical_dim=256, max_banks=8),
        session_config=ContinuousSessionConfig(
            recall_top_k=3,
            recall_min_cos=0.28,
            recall_margin=0.35,
            recall_min_secondary_cos=0.28,
            enable_two_hop_recall=False,
            enable_neighbor_expansion=False,
            stitch_top_neighbors=0,
        ),
    )
    sess_2hop = ContinuousSinterSession(
        encoder=emb,
        pad_config=PadConfig(num_slots=4, canonical_dim=256, max_banks=8),
        session_config=ContinuousSessionConfig(
            recall_top_k=3,
            recall_min_cos=0.28,
            recall_margin=0.35,
            recall_min_secondary_cos=0.28,
            enable_two_hop_recall=True,
            enable_neighbor_expansion=True,
            stitch_top_neighbors=2,
        ),
    )
    facts = [
        ("Alice consulted Dr. Zephyr Kestrel at Harbor Observatory.", {"session_id": "s1"}),
        ("We ordered extra espresso beans for the break room.", {"session_id": "s2"}),
        ("Dr. Zephyr Kestrel moved the calibration vaults to Bunker 4B.", {"session_id": "s3"}),
        ("Quarterly payroll audit finishes next Monday.", {"session_id": "s4"}),
    ]
    for txt, meta in facts:
        sess_1hop.remember(txt, meta=meta)
        sess_2hop.remember(txt, meta=meta)

    q_bridge = "Where did Alice's Harbor Observatory contact move the vaults?"
    r_1 = sess_1hop.recall(q_bridge, reheat=False)
    r_2 = sess_2hop.recall(q_bridge, reheat=False)
    assert any("Harbor Observatory" in h["text"] for h in r_1.exact_anchors)
    assert not any("Bunker 4B" in h["text"] for h in r_1.exact_anchors), "1-hop alone must miss bridge target"
    assert any("Bunker 4B" in h["text"] for h in r_2.exact_anchors), (
        f"2-hop bridge ('zephyr'/'kestrel') must surface Bunker 4B, got {[h['text'] for h in r_2.exact_anchors]}"
    )

    # 2. Chronological neighbor stitching (same-session follow-up without repeated keywords!)
    sess_nb = ContinuousSinterSession(
        encoder=emb,
        pad_config=PadConfig(num_slots=4, canonical_dim=256, max_banks=8),
        session_config=ContinuousSessionConfig(
            recall_top_k=2,
            recall_min_cos=0.22,
            recall_margin=0.20,
            recall_min_secondary_cos=0.35,
            enable_two_hop_recall=True,
            enable_neighbor_expansion=True,
            stitch_top_neighbors=1,
        ),
    )
    sess_nb.remember("We decided to migrate the billing cluster off Postgres 15.", meta={"session_id": "ops_1"})
    sess_nb.remember("Confirmed: deploy version 16.4 on port 5433 by Friday.", meta={"session_id": "ops_1"})
    sess_nb.remember("Unrelated next session: cat food delivery arrives Thursday.", meta={"session_id": "ops_2"})

    r_nb = sess_nb.recall("What did we decide about migrating the billing cluster?", reheat=False)
    assert r_nb.exact_anchors and "Postgres 15" in r_nb.exact_anchors[0]["text"]
    stitched = r_nb.exact_anchors[0].get("stitched_neighbor")
    assert isinstance(stitched, dict) and "16.4 on port 5433" in stitched["text"], (
        f"Expected chronological follow-up stitched onto top hit, got {r_nb.exact_anchors[0]}"
    )
    assert stitched["offset"] == 1
    assert all("cat food" not in h["text"] for h in r_nb.exact_anchors)
    assert "cat food" not in stitched["text"]

    # Standalone facts (no session_id and not graduated_turn) must NEVER be force-stitched together!
    sess_facts = ContinuousSinterSession(
        encoder=emb,
        pad_config=PadConfig(num_slots=4, canonical_dim=256, max_banks=8),
        session_config=ContinuousSessionConfig(recall_min_cos=0.22, stitch_top_neighbors=2),
    )
    sess_facts.remember("Kira Novak is allergic to peanuts.")
    sess_facts.remember("User prefers dark mode and concise answers.")
    r_sf = sess_facts.recall("Is Kira Novak allergic to peanuts?", reheat=False)
    assert len(r_sf.exact_anchors) == 1
    assert "stitched_neighbor" not in r_sf.exact_anchors[0]

    # 3. Idle-turn zero-FPR guard (unrelated query returns [] even with 2-hop + stitch ON!)
    r_idle = sess_2hop.recall("quantum chromodynamics gluon confinement lattice gauge", reheat=False)
    assert r_idle.exact_anchors == [], f"Idle query must return 0 anchors, got {r_idle.exact_anchors}"

    # 4. Proxy ContinuousModeController end-to-end: graduated turns stitch inline with '↳ (next turn)' & reranker idle guard!
    with tempfile.TemporaryDirectory() as tmp:
        class _TwoHopReranker:
            name = "mock-two-hop-reranker"

            def score(self, query: str, docs: list[str]) -> list[float]:
                out = []
                ql = query.lower()
                for d in docs:
                    dl = d.lower()
                    if "quantum" in ql:
                        out.append(-3.2)
                    elif "apollo" in ql and ("apollo" in dl or "solaris" in dl):
                        out.append(3.8 if "apollo" in dl else 2.6)
                    elif "billing" in ql and "billing" in dl:
                        out.append(3.5)
                    elif "billing" in ql and "5433" in dl:
                        out.append(1.1)
                    else:
                        out.append(-1.8)
                return out

        ctrl = ContinuousModeController(
            pathlib.Path(tmp) / "pad",
            encoder=emb,
            reranker=_TwoHopReranker(),
            default_enabled=True,
            recent_window_turns=1,
            trim_stride=1,
        )
        # Graduate 2 consecutive dialogue turns via proxy window so both have kind='graduated_turn'
        p_grad = {
            "messages": [
                {"role": "user", "content": "We are migrating the billing database off old hardware."},
                {"role": "assistant", "content": "Got it, what target version and port?"},
                {"role": "user", "content": "Use version 16.4 on port 5433."},
                {"role": "assistant", "content": "Locked in 16.4 on port 5433."},
                {"role": "user", "content": "Recent unrelated check."},
                {"role": "assistant", "content": "All green."},
                {"role": "user", "content": "Remind me about the billing database migration."},
            ]
        }
        aug = ctrl.augment_proxy_turn(p_grad, "Remind me about the billing database migration.", scope="global")
        assert aug["active"] is True
        assert "billing database" in aug["block"]
        assert "5433" in aug["block"], f"Expected neighbor turn with port 5433 in recall block:\n{aug['block']}"

        # Idle turn through reranker returns empty recall block (0 FPR)
        p_idle = {"messages": [{"role": "user", "content": "Explain quantum chromodynamics."}]}
        aug_idle = ctrl.augment_proxy_turn(p_idle, "Explain quantum chromodynamics.", scope="global")
        assert aug_idle["recalled_ids"] == [] and aug_idle["block"] == ""
    print("[PASS] test_zero_llm_two_hop_bridge_and_chronological_neighbor_stitch")


if __name__ == "__main__":
    test_continuous_fade_reheat_core_and_supersession()
    test_adaptive_margin_prevents_entity_bleed()
    test_local_hf_host_snapshot_stacking_and_hotswap()
    test_sinter_dual_codec_embedder_protocol()
    test_universal_slash_command_gateway_proxy_and_mcp()
    test_stride_cache_friendly_trim_tool_safety_and_dim_migration()
    test_persona_cores_stacking_mixing_cloning_and_isolation()
    test_tool_continuation_rounds_keep_identical_trimmed_prefix()
    test_compact_disk_footprint_pruning_and_legacy_migration()
    test_tool_round_sinter_memory_replay_and_epoch_reset_budget()
    test_zero_llm_two_hop_bridge_and_chronological_neighbor_stitch()
    print("\nALL_CONTINUOUS_SESSION_CPU_TESTS_PASSED")
