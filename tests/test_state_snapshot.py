# SPDX-License-Identifier: Apache-2.0
"""CPU unit tests for Unified State-Snapshot, Invisible Warmup, model_scope & sinter-verify."""

from __future__ import annotations

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import pathlib
import sqlite3
import subprocess
import sys
import tempfile
import threading
import time
import types
import urllib.request

import torch
import torch.nn as nn

ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import sinter
from universal_attn_memory import (
    ExactFactEntry,
    GenericGQAMemoryAdapter,
    InvisibleWarmupManager,
    JsonlLessonStore,
    LessonGateEntry,
    LessonSpec,
    MemoryLifecycleManager,
    ModelFingerprint,
    SinterEngine,
    SinterProxyConfig,
    SkillEntry,
    SQLiteLessonStore,
    StoredLesson,
    UnifiedStateSnapshot,
    UnifiedStateSnapshotEngine,
    clone_dynamic_cache,
    compute_model_fingerprint,
    content_sha256,
    create_proxy_server,
    detect_system_delimiters,
    fingerprint_from_model_name,
    format_verification_table,
    rotate_half,
    shift_key_forward,
)


class _FakeConfig:
    def __init__(self, **kw):
        for k, v in kw.items():
            setattr(self, k, v)


class _FakeChatTokenizer:
    """Minimal byte-level tokenizer simulating 5 distinct HF chat template families."""

    def __init__(self, family: str) -> None:
        self.family = family
        self.bos_token_id = 1 if family in ("llama", "gemma", "mistral") else None
        self.chat_template = f"fake-{family}"
        self._special = {
            "<bos>": 1, "<s>": 1, "<|begin_of_text|>": 1,
            "<|start_header_id|>": 2, "<|end_header_id|>": 3, "<|eot_id|>": 4,
            "<|turn>": 5, "<turn|>": 6,
            "[SYSTEM_PROMPT]": 7, "[/SYSTEM_PROMPT]": 8, "[INST]": 9, "[/INST]": 10,
            "<|im_start|>": 11, "<|im_end|>": 12,
            "<SPECIAL_10>": 13, "<SPECIAL_11>": 14,
        }
        self._rev = {v: k for k, v in self._special.items()}

    def _enc_text(self, s: str) -> list[int]:
        out: list[int] = []
        i = 0
        while i < len(s):
            matched = False
            for tok, tid in self._special.items():
                if s.startswith(tok, i):
                    out.append(tid)
                    i += len(tok)
                    matched = True
                    break
            if not matched:
                out.append(100 + ord(s[i]))
                i += 1
        return out

    def encode(self, text: str, add_special_tokens: bool = True) -> list[int]:
        ids = self._enc_text(text)
        if add_special_tokens and self.bos_token_id is not None and (not ids or ids[0] != self.bos_token_id):
            ids = [self.bos_token_id] + ids
        return ids

    def decode(self, ids: list[int], skip_special_tokens: bool = False) -> str:
        parts = []
        for i in ids:
            if i in self._rev:
                if not skip_special_tokens:
                    parts.append(self._rev[i])
            elif i >= 100:
                parts.append(chr(i - 100))
        return "".join(parts)

    def apply_chat_template(self, messages, tokenize=True, add_generation_prompt=False):
        sys_txt = next((m["content"] for m in messages if m["role"] == "system"), None)
        usr_txt = next((m["content"] for m in messages if m["role"] == "user"), "")
        if self.family == "llama":
            s = "<|begin_of_text|>"
            if sys_txt is not None:
                s += f"<|start_header_id|>system<|end_header_id|>\n\nDATE:2026\n{sys_txt}<|eot_id|>"
            s += f"<|start_header_id|>user<|end_header_id|>\n\n{usr_txt}<|eot_id|>"
        elif self.family == "gemma":
            s = "<bos>"
            if sys_txt is not None:
                s += f"<|turn>system\n{sys_txt}<turn|>\n"
            s += f"<|turn>user\n{usr_txt}<turn|>\n"
        elif self.family == "mistral":
            s = "<s>"
            if sys_txt is not None:
                s += f"[SYSTEM_PROMPT]{sys_txt}[/SYSTEM_PROMPT]"
            s += f"[INST]{usr_txt}[/INST]"
        elif self.family == "qwen":
            s = ""
            if sys_txt is not None:
                s += f"<|im_start|>system\n{sys_txt}<|im_end|>\n"
            s += f"<|im_start|>user\n{usr_txt}<|im_end|>\n"
        elif self.family == "nemotron":
            s = ""
            if sys_txt is not None:
                s += f"<SPECIAL_10>System\n{sys_txt}\n"
            s += f"<SPECIAL_10>User\n{usr_txt}\n"
        else:
            raise RuntimeError("no template")
        return self._enc_text(s) if tokenize else s


class _PlainTokenizer:
    bos_token_id = None
    chat_template = None

    def encode(self, text: str, add_special_tokens: bool = True) -> list[int]:
        return [100 + (ord(c) % 100) for c in text]

    def decode(self, ids: list[int], skip_special_tokens: bool = False) -> str:
        return "".join(chr(max(32, i - 100)) for i in ids)


class _SimpleRotary(nn.Module):
    def __init__(self, dim: int, base: float = 10000.0) -> None:
        super().__init__()
        inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2).float() / dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def forward(self, x: torch.Tensor, position_ids: torch.Tensor, layer_type: str | None = None):
        freqs = torch.einsum("bt,d->btd", position_ids.float(), self.inv_freq)
        emb = torch.cat((freqs, freqs), dim=-1)
        scale = 0.5 if layer_type == "sliding_attention" else 1.0
        return torch.cos(emb) * 1.0, torch.sin(emb) * scale


class _SyntheticAttnLayer:
    def __init__(self, sliding_window: int | None = None):
        self.keys: torch.Tensor | None = None
        self.values: torch.Tensor | None = None
        self.cumulative_length = 0
        if sliding_window is not None:
            self.sliding_window = sliding_window
            self._sliding_window_tensor = torch.tensor(sliding_window, dtype=torch.long)

    def update(self, k: torch.Tensor, v: torch.Tensor):
        if self.keys is None:
            self.keys = k.clone()
            self.values = v.clone()
        else:
            self.keys = torch.cat((self.keys, k), dim=2)
            self.values = torch.cat((self.values, v), dim=2)
        self.cumulative_length += int(k.shape[2])
        if hasattr(self, "sliding_window") and self.keys.shape[2] > self.sliding_window:
            self.keys = self.keys[:, :, -self.sliding_window :, :]
            self.values = self.values[:, :, -self.sliding_window :, :]


class _SyntheticSSMLayer:
    def __init__(self):
        self.recurrent_states: torch.Tensor | None = None
        self.conv_states: torch.Tensor | None = None
        self.has_previous_state = False


class _SyntheticCache:
    def __init__(self, layers=None):
        self.layers = list(layers or [])


class _FakeMambaMixer(nn.Module):
    def __init__(self, hidden: int, n_heads: int, state_dim: int):
        super().__init__()
        self.A_log = nn.Parameter(torch.full((n_heads,), -1.2))
        self.dt_bias = nn.Parameter(torch.full((n_heads,), -0.5))
        self.in_proj = nn.Linear(hidden, n_heads, bias=False)
        self.state_dim = state_dim


class _SyntheticHybridModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.config = _FakeConfig(
            model_type="nemotron_h",
            architectures=["NemotronHForCausalLM"],
            num_hidden_layers=3,
            hidden_size=16,
            num_attention_heads=2,
            num_key_value_heads=1,
            head_dim=8,
            hybrid_override_pattern="*-",
        )
        self.model = types.SimpleNamespace(
            rotary_emb=_SimpleRotary(8),
            layers=[
                types.SimpleNamespace(attn=True),
                types.SimpleNamespace(attn=True),
                types.SimpleNamespace(mixer=_FakeMambaMixer(16, 2, 16)),
            ],
        )
        self.dummy = nn.Parameter(torch.zeros(1))


def test_model_fingerprint_determinism_and_sensitivity() -> None:
    c1 = _FakeConfig(model_type="llama", architectures=["LlamaForCausalLM"], num_hidden_layers=28, hidden_size=3072, num_attention_heads=24, num_key_value_heads=8, head_dim=128)
    c2 = _FakeConfig(model_type="llama", architectures=["LlamaForCausalLM"], num_hidden_layers=32, hidden_size=4096, num_attention_heads=32, num_key_value_heads=8, head_dim=128)
    f1a = compute_model_fingerprint(c1, model_id="llama-3b")
    f1b = compute_model_fingerprint(c1, model_id="llama-3b")
    f2 = compute_model_fingerprint(c2, model_id="llama-8b")
    assert f1a.fingerprint == f1b.fingerprint
    assert f1a.fingerprint.startswith("fp_") and len(f1a.fingerprint) == 19
    assert f1a.fingerprint != f2.fingerprint
    assert ModelFingerprint.from_dict(f1a.to_dict()) == f1a
    assert fingerprint_from_model_name("Model-X") == fingerprint_from_model_name("model-x")
    assert fingerprint_from_model_name("Model-X") != fingerprint_from_model_name("Model-Y")
    print(f"[PASS] test_model_fingerprint ({f1a.fingerprint} != {f2.fingerprint})")


def test_detect_system_delimiters_all_families() -> None:
    for fam in ("llama", "gemma", "mistral", "qwen", "nemotron"):
        tok = _FakeChatTokenizer(fam)
        d = detect_system_delimiters(tok, _FakeConfig(model_type=fam))
        assert d.family == fam, f"expected {fam}, got {d.family}"
        assert len(d.sys_open_ids) > 0, f"{fam} empty sys_open_ids"
        assert len(d.sys_close_ids) > 0, f"{fam} empty sys_close_ids"
        if fam in ("llama", "gemma", "mistral"):
            assert d.bos_len == 1, f"{fam} bos_len={d.bos_len}"
        else:
            assert d.bos_len == 0, f"{fam} bos_len={d.bos_len}"
    fb = detect_system_delimiters(_PlainTokenizer())
    assert fb.family == "fallback" and len(fb.sys_open_ids) > 0
    print("[PASS] test_detect_system_delimiters_all_families (5 chat families + fallback)")


def test_rope_shift_group_identity_and_negative_delta() -> None:
    rot = _SimpleRotary(16)
    torch.manual_seed(0)
    k = torch.randn(1, 2, 6, 16)
    # Exact identity: shift(+7) then shift(+5) == shift(+12)
    k_12_seq = shift_key_forward(shift_key_forward(k, 7, rot, start_pos=0), 5, rot, start_pos=7)
    k_12_dir = shift_key_forward(k, 12, rot, start_pos=0)
    diff = float((k_12_seq - k_12_dir).abs().max().item())
    assert diff < 1e-5, f"RoPE group identity diff={diff}"
    # Zero shift / NoPE returns identical tensor
    assert torch.equal(shift_key_forward(k, 0, rot), k)
    assert torch.equal(shift_key_forward(k, 9, None), k)
    assert rotate_half(k).shape == k.shape
    print(f"[PASS] test_rope_shift_group_identity (max_diff={diff:.2e})")


def test_stack_clean_branch_delim_mamba_monoid_and_svd() -> None:
    torch.manual_seed(1)
    model = _SyntheticHybridModel()
    rot = model.model.rotary_emb
    eng = UnifiedStateSnapshotEngine()

    # Build base cache: layer 0 full attn, layer 1 sliding window (6), layer 2 Mamba-2 SSM
    base_k0 = torch.randn(1, 1, 4, 8)
    base_v0 = torch.randn(1, 1, 4, 8)
    base_s2 = torch.randn(1, 2, 16, 16)
    l0 = _SyntheticAttnLayer()
    l0.update(base_k0, base_v0)
    l1 = _SyntheticAttnLayer(sliding_window=6)
    l1.update(torch.randn(1, 1, 4, 8), torch.randn(1, 1, 4, 8))
    l2 = _SyntheticSSMLayer()
    l2.recurrent_states = base_s2.clone()
    l2.conv_states = torch.randn(1, 8, 4)
    base_cache = _SyntheticCache([l0, l1, l2])

    # Two snapshots with bos_len=1, n_open=3, n_close=2, n_total=9 (4 rule tokens each)
    s1_k0, s1_v0 = torch.randn(1, 1, 9, 8), torch.randn(1, 1, 9, 8)
    s2_k0, s2_v0 = torch.randn(1, 1, 9, 8), torch.randn(1, 1, 9, 8)
    s1_state, s2_state = torch.randn(1, 2, 16, 16), torch.randn(1, 2, 16, 16)
    a1 = torch.full((1, 2, 1, 1), 0.72)
    a2 = torch.full((1, 2, 1, 1), 0.55)
    snap1 = UnifiedStateSnapshot(
        kv_layers={0: (s1_k0, s1_v0), 1: (torch.randn(1, 1, 9, 8), torch.randn(1, 1, 9, 8))},
        ssm_layers={2: {"recurrent_state": s1_state, "conv_state": torch.randn(1, 8, 4), "a_bar": a1}},
        layer_types={0: "full_attention", 1: "sliding_attention", 2: "mamba2"},
        n_open=3, n_close=2, n_total=9, bos_len=1,
        model_fingerprint="fp_test", lesson_id="L1", content_hash=content_sha256("rule1"),
    )
    snap2 = UnifiedStateSnapshot(
        kv_layers={0: (s2_k0, s2_v0), 1: (torch.randn(1, 1, 9, 8), torch.randn(1, 1, 9, 8))},
        ssm_layers={2: {"recurrent_state": s2_state, "conv_state": torch.randn(1, 8, 4), "a_bar": a2}},
        layer_types={0: "full_attention", 1: "sliding_attention", 2: "mamba2"},
        n_open=3, n_close=2, n_total=9, bos_len=1,
        model_fingerprint="fp_test", lesson_id="L2", content_hash=content_sha256("rule2"),
    )

    out = eng.stack_onto_cache(base_cache, [snap1, snap2], model)

    # 1. Clean-branch immutability (base_cache bit-exact untouched!)
    assert torch.equal(base_cache.layers[0].keys, base_k0)
    assert torch.equal(base_cache.layers[0].values, base_v0)
    assert torch.equal(base_cache.layers[2].recurrent_states, base_s2)
    assert base_cache.layers[0].cumulative_length == 4

    # 2. Single-system-block delimiter stripping:
    # base=4 + snap1[1:7]=6 + snap2[3:9]=6 => total 16 tokens on full attn; sliding window keeps last 6!
    assert out.layers[0].keys.shape[2] == 16
    assert out.layers[0].cumulative_length == 16
    assert out.layers[1].keys.shape[2] == 6
    assert out.layers[1].cumulative_length == 16
    # Verify exact RoPE shift on snap1[1:7] with delta = 4 - 1 = 3
    exp_s1_k = shift_key_forward(s1_k0[:, :, 1:7, :], 3, rot, start_pos=1)
    assert float((out.layers[0].keys[:, :, 4:10, :] - exp_s1_k).abs().max().item()) < 1e-6

    # 3. Mamba-2 Associative State Monoid exact equivalence vs sequential recurrence
    seq_state = a2 * (a1 * base_s2 + s1_state) + s2_state
    ssm_diff = float((out.layers[2].recurrent_states - seq_state).abs().max().item())
    assert ssm_diff < 1e-5, f"SSM monoid diff={ssm_diff}"

    # 4. SVD rank-16 compression + save/load round-trip (weights_only=True)
    comp = snap1.compress_ssm_svd(rank=16)
    assert comp.compressed_rank == 16 and "u_r" in comp.ssm_layers[2] and "vh_r" in comp.ssm_layers[2]
    recon_diff = float((comp.reconstruct_ssm_state(2, torch.float32) - s1_state).abs().max().item())
    assert recon_diff < 1e-2, f"SVD recon diff={recon_diff}"
    with tempfile.TemporaryDirectory() as td:
        p = pathlib.Path(td) / "snap.pt"
        comp.save(p)
        loaded = UnifiedStateSnapshot.load(p)
        assert loaded.lesson_id == "L1" and loaded.compressed_rank == 16
        assert torch.equal(loaded.ssm_layers[2]["u_r"], comp.ssm_layers[2]["u_r"])
    print(f"[PASS] test_stack_clean_branch_delim_mamba_monoid_and_svd (ssm_diff={ssm_diff:.2e}, svd_diff={recon_diff:.2e})")


def test_invisible_warmup_manager() -> None:
    model = _SyntheticHybridModel()
    tok = _FakeChatTokenizer("nemotron")
    fp = compute_model_fingerprint(model, model_id="nemo-test").fingerprint

    with tempfile.TemporaryDirectory() as td:
        db_p = pathlib.Path(td) / "sinter.db"
        cdir = pathlib.Path(td) / "snaps"
        capture_order: list[str] = []

        def _fake_snap(m, t, ls, model_fp):
            capture_order.append(ls.lesson_id)
            time.sleep(0.01)
            return UnifiedStateSnapshot(
                kv_layers={0: (torch.ones(1, 1, 4, 8), torch.ones(1, 1, 4, 8))},
                n_open=1, n_close=1, n_total=4, bos_len=0,
                model_fingerprint=model_fp, lesson_id=ls.lesson_id,
                content_hash=content_sha256(ls.rule),
            )

        with SQLiteLessonStore(db_p) as sdb:
            sdb.put(StoredLesson(lesson_id="LOW", rule="low fire rule", fire_count=1))
            sdb.put(StoredLesson(lesson_id="HOT", rule="hot fire rule", fire_count=50))
            sdb.put(StoredLesson(lesson_id="PIN", rule="pinned rule", pinned=True, fire_count=0))
            sdb.put(StoredLesson(lesson_id="OTHER_MODEL", rule="other model only", model_scope="fp_0000000000000000"))

            wm = InvisibleWarmupManager(sdb, cdir, max_ram_snapshots=8, snapshot_fn=_fake_snap)
            st0 = wm.attach_model(model, tok, model_id="nemo-test", block=False)
            assert st0.total == 3 and st0.warm_hits == 0 and st0.pending >= 1
            assert wm.wait(timeout=5.0)
            st1 = wm.status()
            assert st1.captured == 3 and st1.pending == 0 and st1.errors == 0
            # Pinned first, then highest fire_count, then low fire_count!
            assert capture_order == ["PIN", "HOT", "LOW"], capture_order
            assert wm.get_snapshot("PIN") is not None
            assert wm.get_snapshot("OTHER_MODEL") is None

            # 2nd attach: ALL 3 warm hits from disk -> 0 new captures!
            capture_order.clear()
            st2 = wm.attach_model(model, tok, model_id="nemo-test", block=True)
            assert st2.warm_hits == 3 and st2.captured == 0 and capture_order == []

            # Edit 1 rule -> ONLY that 1 memory re-captures!
            sdb.put(StoredLesson(lesson_id="HOT", rule="hot fire rule EDITED", fire_count=50))
            st3 = wm.attach_model(model, tok, model_id="nemo-test", block=True)
            assert st3.warm_hits == 2 and st3.captured == 1 and capture_order == ["HOT"]
            wm.shutdown()
    print("[PASS] test_invisible_warmup_manager (priority, async, warm-cache=0 recaptures, targeted edit)")


def test_model_scope_migration_stores_engine_and_proxy() -> None:
    fp_a = fingerprint_from_model_name("model-alpha")
    fp_b = fingerprint_from_model_name("model-beta")

    with tempfile.TemporaryDirectory() as td:
        # 1. Legacy SQLite migration missing model_scope
        db_p = pathlib.Path(td) / "legacy.db"
        conn = sqlite3.connect(str(db_p))
        conn.executescript(
            """
            CREATE TABLE lessons (
                lesson_id TEXT PRIMARY KEY, rule TEXT NOT NULL, memory_type TEXT NOT NULL DEFAULT 'behavior',
                status TEXT NOT NULL DEFAULT 'active', pinned INTEGER NOT NULL DEFAULT 0,
                created_at REAL NOT NULL, last_fired_at REAL, fire_count INTEGER NOT NULL DEFAULT 0,
                pushback_count INTEGER NOT NULL DEFAULT 0, superseded_by TEXT, reason TEXT NOT NULL DEFAULT '',
                project_id TEXT NOT NULL DEFAULT 'global', stability_turns REAL NOT NULL DEFAULT 30.0,
                last_fired_turn INTEGER NOT NULL DEFAULT 0, miss_count INTEGER NOT NULL DEFAULT 0,
                custom_threshold REAL, applicable_json TEXT NOT NULL DEFAULT '[]',
                near_miss_json TEXT NOT NULL DEFAULT '[]', metadata_json TEXT NOT NULL DEFAULT '{}'
            );
            INSERT INTO lessons (lesson_id, rule, created_at) VALUES ('SHARED', 'Shared cat name is Mochi.', 1700000000.0);
            """
        )
        conn.commit()
        conn.close()

        with SQLiteLessonStore(db_p) as sdb:
            assert sdb.get("SHARED").model_scope == "all"
            sdb.put(StoredLesson(lesson_id="ONLY_A", rule="Alpha secret token is A-99.", memory_type="exact_fact", model_scope=fp_a, applicable=["alpha secret token"]))
            sdb.put(StoredLesson(lesson_id="ONLY_B", rule="Beta secret token is B-77.", memory_type="exact_fact", model_scope=fp_b, applicable=["beta secret token"]))
            assert {x.lesson_id for x in sdb.list_lessons(model_fingerprint=fp_a)} == {"SHARED", "ONLY_A"}
            assert [x.lesson_id for x in sdb.search("secret", model_fingerprint=fp_b)] == ["ONLY_B"]

            # JsonlLessonStore mirror
            jl_p = pathlib.Path(td) / "lessons.jsonl"
            assert sdb.export_jsonl(jl_p) == 3
            jstore = JsonlLessonStore(jl_p)
            assert {x.lesson_id for x in jstore.list_lessons(model_fingerprint=fp_a)} == {"SHARED", "ONLY_A"}
            assert [x.lesson_id for x in jstore.search("secret", model_fingerprint=fp_b)] == ["ONLY_B"]

            # Lifecycle set_model_scope audit event
            mgr = MemoryLifecycleManager(store=sdb)
            mgr.set_model_scope("SHARED", "all")
            assert any(e["event_type"] == "set_model_scope" for e in sdb.list_events("SHARED"))

        # 2. SinterEngine model_scope isolation
        d = 32
        va = torch.zeros(d); va[0] = 1.0
        vb = torch.zeros(d); vb[1] = 1.0
        adapter = GenericGQAMemoryAdapter(layer_id=19, num_q_heads=2, num_kv_heads=1, head_dim=d, v_head_dim=d, kv_dtype="float32", rope_mode="none")
        mgr_e = MemoryLifecycleManager()
        eng = SinterEngine(adapter, rows_per_lesson=4, pool_mode="window_max", window_size=4, window_stride=2, lifecycle=mgr_e, model_fingerprint=fp_a)
        eng.add_behavior_lesson(LessonSpec("BA", torch.randn(4, 1, d), torch.randn(4, 1, d), layer_id=19), LessonGateEntry("BA", va * 4.0, -1.5, 0.55, 2.0, 19), model_scope=fp_a)
        eng.add_exact_fact(ExactFactEntry("FB", "Beta only fact."), LessonGateEntry("FB", vb * 4.0, -1.5, 0.55, 0.0, 19), model_scope=fp_b)
        eng.add_skill(SkillEntry("SB", "Beta Skill", "Beta", "Beta body"), gate_entry=LessonGateEntry("SB", vb * 4.0, -1.5, 0.42, 0.0, 19), model_scope=fp_b)
        h_both = ((va + vb) / (2.0 ** 0.5)).unsqueeze(0).repeat(4, 1)
        ra = eng.prepare_turn(h_both)
        assert ra.active_behavior_ids == ["BA"] and ra.active_fact_ids == [] and ra.active_skill_ids == []
        eng.set_model_fingerprint(fp_b)
        rb = eng.prepare_turn(h_both)
        assert rb.active_behavior_ids == [] and rb.active_fact_ids == ["FB"] and rb.active_skill_ids == ["SB"]

        # 3. SinterOpenAIProxy X-Sinter-Model isolation
        captured: list[dict] = []
        class _Up(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"
            def log_message(self, fmt, *args): pass
            def do_POST(self):
                ln = int(self.headers.get("Content-Length", "0"))
                captured.append(json.loads(self.rfile.read(ln).decode("utf-8")))
                b = json.dumps({"id": "1", "choices": [{"message": {"role": "assistant", "content": "ok"}}]}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(b)))
                self.end_headers()
                self.wfile.write(b)

        up = ThreadingHTTPServer(("127.0.0.1", 0), _Up)
        threading.Thread(target=up.serve_forever, daemon=True).start()
        px_srv, px = create_proxy_server(SinterProxyConfig(upstream_url=f"http://127.0.0.1:{up.server_port}", db_path=str(db_p)), port=0)
        threading.Thread(target=px_srv.serve_forever, daemon=True).start()
        px_url = f"http://127.0.0.1:{px_srv.server_port}"
        try:
            def _ask(model_hdr: str, msg: str):
                req = urllib.request.Request(
                    px_url + "/v1/chat/completions",
                    data=json.dumps({"model": model_hdr, "messages": [{"role": "user", "content": msg}]}).encode("utf-8"),
                    headers={"Content-Type": "application/json", "X-Sinter-Model": model_hdr},
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=5.0) as r:
                    return dict(r.headers.items())
            ha = _ask("model-alpha", "Tell me the alpha secret token and beta secret token")
            assert ha["X-Sinter-Model"] == "model-alpha"
            assert ha["X-Sinter-Active-Facts"] == "ONLY_A"
            hb = _ask("model-beta", "Tell me the alpha secret token and beta secret token")
            assert hb["X-Sinter-Model"] == "model-beta"
            assert hb["X-Sinter-Active-Facts"] == "ONLY_B"
        finally:
            px_srv.shutdown()
            px_srv.server_close()
            px.close()
            up.shutdown()
            up.server_close()
    print("[PASS] test_model_scope_migration_stores_engine_and_proxy")


def test_verify_cli_format_and_help() -> None:
    sample = {
        "model_fingerprint": {"model_id": "toy-llm", "fingerprint": "fp_0123456789abcdef"},
        "delimiter_family": "llama",
        "quick": True,
        "passed": 3,
        "total": 4,
        "elapsed_s": 1.2,
        "tests": {
            "T0": {"passed": True, "latency_ms": 12.3, "reply_preview": "Hello [SINTER_OK]"},
            "T1": {"passed": False, "latency_ms": 23.4, "reply_preview": "missing"},
        },
    }
    tbl = format_verification_table(sample)
    assert "3/4 PASS" in tbl and "T0" in tbl and "FAIL" in tbl
    p = subprocess.run(
        [sys.executable, "-m", "universal_attn_memory.verify_cli", "--help"],
        cwd=str(ROOT), capture_output=True, text=True, check=True,
    )
    assert "sinter-verify" in p.stdout
    for name in (
        "ModelFingerprint", "SystemDelimiters", "UnifiedStateSnapshot",
        "UnifiedStateSnapshotEngine", "WarmupStatus", "InvisibleWarmupManager",
        "compute_model_fingerprint", "fingerprint_from_model_name", "content_sha256",
        "detect_system_delimiters", "rotate_half", "apply_rope_key",
        "shift_key_forward", "clone_dynamic_cache", "run_model_verification",
        "format_verification_table",
    ):
        assert hasattr(sinter, name), f"sinter missing {name}"
    print("[PASS] test_verify_cli_format_and_help")


def test_zero_invalidation_front_splice_snip_shift_and_deltanet_m_mask() -> None:
    """Verify:
    1. front_splice_onto_cache pins [0:pin_len], RoPE-shifts snapshot + tail keys exactly,
       never mutates base_cache, and applies M * S_mem + S_chat (Mamba-2) & S_mem @ M + S_chat (DeltaNet).
    2. snip_and_shift_cache pins [0:pin_len], drops [pin_len:drop_end], RoPE-shifts [drop_end:] left,
       and leaves SSM states untouched.
    3. update_deltanet_transition_mask + compose_deltanet_front_splice match sequential Gated DeltaNet
       to FP32 precision (<1e-5) and cleanly mask superseded keys.
    """
    torch.manual_seed(13)
    from universal_attn_memory import (
        AssociativeTransitionTracker,
        UnifiedStateSnapshot,
        UnifiedStateSnapshotEngine,
        apply_rope_key,
        compose_deltanet_front_splice,
        update_deltanet_transition_mask,
    )

    class _ToyRoPE:
        def __init__(self, dim: int = 8) -> None:
            inv = 1.0 / (10000.0 ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim))
            self.inv = inv

        def __call__(self, x: torch.Tensor, pos: torch.Tensor):
            freqs = pos.float().unsqueeze(-1) * self.inv.view(1, 1, -1)
            emb = torch.cat([freqs, freqs], dim=-1)
            return emb.cos(), emb.sin()

    class _LayerSlot:
        def __init__(self, k=None, v=None, rec=None, conv=None):
            self.keys = k
            self.values = v
            self.recurrent_states = {0: rec} if rec is not None else None
            self.conv_states = {0: conv} if conv is not None else None
            self.cumulative_length = int(k.shape[2]) if isinstance(k, torch.Tensor) else 0

    class _ToyCache:
        def __init__(self, layers):
            self.layers = layers
            self._seen_tokens = layers[0].cumulative_length

    class _ToyModel:
        def __init__(self, rope):
            self.model = types.SimpleNamespace(rotary_emb=rope)
            self.config = None

    rope = _ToyRoPE(dim=8)
    model = _ToyModel(rope)
    eng = UnifiedStateSnapshotEngine()

    # Build base chat cache of length 10 at positions 0..9 with exact RoPE applied
    raw_k_chat = torch.randn(1, 2, 10, 8)
    v_chat = torch.randn(1, 2, 10, 8)
    pos_chat = torch.arange(0, 10).unsqueeze(0)
    k_chat_rot = apply_rope_key(raw_k_chat, *rope(raw_k_chat, pos_chat))
    s_chat_mamba = torch.randn(1, 4, 6, 6)
    conv_chat = torch.randn(1, 8, 3)
    s_chat_delta = torch.randn(1, 2, 6, 6)

    base_cache = _ToyCache([
        _LayerSlot(k=k_chat_rot.clone(), v=v_chat.clone()),
        _LayerSlot(rec=s_chat_mamba.clone(), conv=conv_chat.clone()),
        _LayerSlot(rec=s_chat_delta.clone()),
    ])

    # Build independent memory snapshot of length 5 (bos_len=1, body=[1:5] -> 4 tokens)
    raw_k_mem = torch.randn(1, 2, 5, 8)
    v_mem = torch.randn(1, 2, 5, 8)
    k_mem_rot = apply_rope_key(raw_k_mem, *rope(raw_k_mem, torch.arange(0, 5).unsqueeze(0)))
    s_mem_mamba = torch.randn(1, 4, 6, 6)
    s_mem_delta = torch.randn(1, 2, 6, 6)

    snap = UnifiedStateSnapshot(
        kv_layers={0: (k_mem_rot, v_mem)},
        ssm_layers={
            1: {"recurrent_state": s_mem_mamba, "a_bar": torch.full((1, 4, 1, 1), 0.7)},
            2: {"recurrent_state": s_mem_delta},
        },
        layer_types={0: "full_attention", 1: "mamba2", 2: "deltanet"},
        n_open=1,
        n_close=0,
        n_total=5,
        bos_len=1,
        lesson_id="M1",
    )

    # Track diagonal Mamba-2 mask & full square DeltaNet mask
    tracker = AssociativeTransitionTracker()
    m_mamba = torch.tensor([[[[0.25]], [[0.50]], [[0.75]], [[0.90]]]])  # [1, 4, 1, 1]
    tracker.record_mamba2_decay(1, m_mamba)
    k_step = torch.nn.functional.normalize(torch.randn(1, 2, 4, 6), dim=-1)
    alpha_step = torch.full((1, 2, 4), 0.92)
    beta_step = torch.full((1, 2, 4), 0.40)
    tracker.record_deltanet_step(2, k_step, alpha_step, beta_step)

    # 1. Front-splice after pin_len=3 (e.g. <BOS> + system prompt)!
    spliced = eng.front_splice_onto_cache(
        base_cache, [snap], model, pin_len=3, transition_masks=tracker.masks, device="cpu"
    )
    # base_cache must NOT be mutated!
    assert base_cache.layers[0].keys.shape[2] == 10
    assert spliced.layers[0].keys.shape[2] == 14  # 3 pinned + 4 mem + 7 tail

    # Verify EXACT RoPE positions: [0:3] unchanged, [3:7] == mem[1:5] rotated to 3..6, [7:14] == chat[3:10] rotated to 7..13!
    expected_mem_k = apply_rope_key(raw_k_mem[:, :, 1:5, :], *rope(raw_k_mem[:, :, 1:5, :], torch.arange(3, 7).unsqueeze(0)))
    expected_tail_k = apply_rope_key(raw_k_chat[:, :, 3:10, :], *rope(raw_k_chat[:, :, 3:10, :], torch.arange(7, 14).unsqueeze(0)))
    assert torch.allclose(spliced.layers[0].keys[:, :, :3, :], k_chat_rot[:, :, :3, :], atol=1e-5)
    assert torch.allclose(spliced.layers[0].keys[:, :, 3:7, :], expected_mem_k, atol=1e-5)
    assert torch.allclose(spliced.layers[0].keys[:, :, 7:14, :], expected_tail_k, atol=1e-5)

    # Verify Mamba-2 diagonal splice (M * S_mem + S_chat) & live conv_state preserved!
    expected_mamba = m_mamba * s_mem_mamba + s_chat_mamba
    assert torch.allclose(spliced.layers[1].recurrent_states[0], expected_mamba, atol=1e-5)
    assert torch.allclose(spliced.layers[1].conv_states[0], conv_chat, atol=1e-6)

    # Verify DeltaNet matrix splice (S_mem @ M + S_chat)!
    expected_delta = torch.matmul(s_mem_delta, tracker.masks[2]) + s_chat_delta
    assert torch.allclose(spliced.layers[2].recurrent_states[0], expected_delta, atol=1e-5)

    # 2. Snip & leftward RoPE shift: pin [0:3], drop [3:7] (4 toks), keep [7:10] shifted left to [3:6]!
    snipped = eng.snip_and_shift_cache(base_cache, model, pin_len=3, drop_end=7, device="cpu")
    assert base_cache.layers[0].keys.shape[2] == 10
    assert snipped.layers[0].keys.shape[2] == 6
    expected_left_k = apply_rope_key(raw_k_chat[:, :, 7:10, :], *rope(raw_k_chat[:, :, 7:10, :], torch.arange(3, 6).unsqueeze(0)))
    assert torch.allclose(snipped.layers[0].keys[:, :, :3, :], k_chat_rot[:, :, :3, :], atol=1e-5)
    assert torch.allclose(snipped.layers[0].keys[:, :, 3:6, :], expected_left_k, atol=1e-5)
    # SSM layer untouched by Attention snip!
    assert torch.allclose(snipped.layers[1].recurrent_states[0], s_chat_mamba, atol=1e-6)

    # 3. Exact Gated DeltaNet sequential equivalence + supersession masking
    H, D = 2, 8
    k_a = torch.nn.functional.normalize(torch.randn(H, 1, D), dim=-1)
    k_b = torch.nn.functional.normalize(torch.randn(H, 1, D), dim=-1)
    k_b = torch.nn.functional.normalize(k_b - (k_b * k_a).sum(-1, keepdim=True) * k_a, dim=-1)
    v_old = torch.nn.functional.normalize(torch.randn(H, 1, D), dim=-1)
    v_new = torch.nn.functional.normalize(torch.randn(H, 1, D), dim=-1)
    v_keep = torch.nn.functional.normalize(torch.randn(H, 1, D), dim=-1)
    # Memory writes (k_a -> v_old) and (k_b -> v_keep)
    s_mem = torch.bmm(v_old.transpose(1, 2), k_a) + torch.bmm(v_keep.transpose(1, 2), k_b)
    # Chat overwrites k_a -> v_new (alpha=1, beta=1)
    s_chat = torch.bmm(v_new.transpose(1, 2), k_a)
    m_ov = update_deltanet_transition_mask(None, k_a, torch.ones(H, 1), torch.ones(H, 1))
    s_composed = compose_deltanet_front_splice(s_mem, m_ov, s_chat)
    read_a = torch.bmm(s_composed, k_a.transpose(1, 2)).squeeze(-1)
    read_b = torch.bmm(s_composed, k_b.transpose(1, 2)).squeeze(-1)
    assert torch.allclose(read_a, v_new.squeeze(1), atol=1e-5)
    assert torch.allclose(read_b, v_keep.squeeze(1), atol=1e-5)
    print("[PASS] test_zero_invalidation_front_splice_snip_shift_and_deltanet_m_mask")


def main() -> None:
    test_model_fingerprint_determinism_and_sensitivity()
    test_detect_system_delimiters_all_families()
    test_rope_shift_group_identity_and_negative_delta()
    test_stack_clean_branch_delim_mamba_monoid_and_svd()
    test_invisible_warmup_manager()
    test_model_scope_migration_stores_engine_and_proxy()
    test_verify_cli_format_and_help()
    test_zero_invalidation_front_splice_snip_shift_and_deltanet_m_mask()
    print("ALL test_state_snapshot.py CHECKS PASSED")


if __name__ == "__main__":
    main()
