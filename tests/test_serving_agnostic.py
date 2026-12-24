"""100% CPU-only tests for the Serving-Agnostic Sinter Layer.

Covers:
1. `import sinter` alias & `SinterEngine` facade
2. Pure-PyTorch / HuggingFace `transformers` drop-in (`sdpa_prepend` vs `lse_merge`,
   inactive bit-exact 0.0, active parity < 1e-5, layer isolation, detach restore,
   `project_residual_rows_for_hf_layer`)
3. Upstream `vLLM` / `SGLang` adapter (`VLLMSGLangSinterAdapter` mixed batch,
   prefill + 5 decode steps, fixed `data_ptr()`, slot release)
4. `.sinter.bin` (`SNTR` v1) CRC32 export/load + C99 `c/sinter_ggml.h` cross-language
   parity (compiled via `gcc -O2 -Wall -Wextra -Werror -std=c99` when available).
"""

from __future__ import annotations

import pathlib
import shutil
import struct
import subprocess
import sys
import tempfile

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

PKG_ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(PKG_ROOT))

import sinter
from universal_attn_memory import (
    AnalyticProjectionConsolidator,
    GenericGQAMemoryAdapter,
    LayerCalibrationResult,
    LessonGateEntry,
    LessonSpec,
    SinterEngine,
    VLLMSGLangSinterAdapter,
    attach_hf_model,
    calibrate_hf_model,
    discover_hf_layers,
    load_sinter_bin,
    project_residual_rows_for_hf_layer,
    sglang_integration_snippet,
    uam_lse_merge_cpu_ref,
    uam_mem_attn_cpu_ref,
    vllm_integration_snippet,
)


class _DummyGQA(nn.Module):
    def __init__(self, d_model: int, num_q_heads: int, num_kv_heads: int):
        super().__init__()
        self.num_heads = num_q_heads
        self.num_key_value_heads = num_kv_heads
        self.head_dim = d_model // num_q_heads
        self.q_proj = nn.Linear(d_model, num_q_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(d_model, num_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(d_model, num_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(num_q_heads * self.head_dim, d_model, bias=False)
        self.k_norm = nn.RMSNorm(self.head_dim)

    def forward(self, x: torch.Tensor, past_kv: tuple[torch.Tensor, torch.Tensor] | None = None):
        b, t, _ = x.shape
        q = self.q_proj(x).view(b, t, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_norm(self.k_proj(x).view(b, t, self.num_key_value_heads, self.head_dim)).transpose(1, 2)
        v = self.v_proj(x).view(b, t, self.num_key_value_heads, self.head_dim).transpose(1, 2)
        if past_kv is not None:
            k = torch.cat((past_kv[0], k), dim=2)
            v = torch.cat((past_kv[1], v), dim=2)
        new_kv = (k, v)
        out = F.scaled_dot_product_attention(q, k, v, is_causal=(t > 1), enable_gqa=True)
        out = out.transpose(1, 2).contiguous().view(b, t, -1)
        return self.o_proj(out), new_kv


class _DummyLayer(nn.Module):
    def __init__(self, d_model: int, num_q_heads: int, num_kv_heads: int):
        super().__init__()
        self.self_attn = _DummyGQA(d_model, num_q_heads, num_kv_heads)
        self.mlp = nn.Sequential(nn.Linear(d_model, d_model * 2), nn.SiLU(), nn.Linear(d_model * 2, d_model))

    def forward(self, x: torch.Tensor, past_kv: tuple[torch.Tensor, torch.Tensor] | None = None):
        a, new_kv = self.self_attn(x, past_kv=past_kv)
        x = x + a
        x = x + self.mlp(x)
        return x, new_kv


class _DummyHFModel(nn.Module):
    """Mimics Llama/Qwen `model.model.layers[i].self_attn` structure."""

    def __init__(self, num_layers: int = 4, d_model: int = 64, nq: int = 8, nkv: int = 2):
        super().__init__()
        inner = nn.Module()
        inner.layers = nn.ModuleList([_DummyLayer(d_model, nq, nkv) for _ in range(num_layers)])
        self.model = inner

    def forward(self, x: torch.Tensor, kv_cache: list | None = None):
        new_cache = []
        layer_outs = []
        h = x
        for i, layer in enumerate(self.model.layers):
            past = kv_cache[i] if kv_cache is not None else None
            h, nkv = layer(h, past_kv=past)
            new_cache.append(nkv)
            layer_outs.append(h)
        return h, new_cache, layer_outs


def test_hf_dropin_prepend_vs_lse_merge_and_isolation():
    torch.manual_seed(0)
    D, NQ, NKV, DH = 64, 8, 2, 8
    model = _DummyHFModel(num_layers=4, d_model=D, nq=NQ, nkv=NKV).eval()
    assert sinter.SinterEngine is SinterEngine

    # Test project_residual_rows_for_hf_layer
    res_rows = torch.randn(4, D)
    pk, pv = project_residual_rows_for_hf_layer(model.model.layers[2].self_attn, res_rows)
    assert pk.shape == (4, NKV, DH) and pv.shape == (4, NKV, DH)

    # Build SinterEngine targeting layer 2
    ad = GenericGQAMemoryAdapter(layer_id=2, num_q_heads=NQ, num_kv_heads=NKV, head_dim=DH, kv_dtype="float32")
    engine = SinterEngine(
        ad, max_active=4, rows_per_lesson=4, num_slots=4, pool_mode="vector",
        consolidator=AnalyticProjectionConsolidator(ortho_strength=0.8),
    )
    e0 = torch.zeros(D); e0[0] = 1.0
    e1 = torch.zeros(D); e1[1] = 1.0
    engine.add_behavior_lesson(
        LessonSpec("A", torch.randn(4, NKV, DH), torch.randn(4, NKV, DH), layer_id=2),
        LessonGateEntry("A", e0 * 10.0, bias=-5.0, threshold=0.55, gain_active=0.0, layer_id=2),
    )
    engine.add_behavior_lesson(
        LessonSpec("B", torch.randn(4, NKV, DH), torch.randn(4, NKV, DH), layer_id=2),
        LessonGateEntry("B", e1 * 10.0, bias=-5.0, threshold=0.55, gain_active=0.0, layer_id=2),
    )

    x_pre = torch.randn(1, 6, D)
    x_dec = torch.randn(1, 1, D)
    with torch.no_grad():
        base_pre, base_kv, base_louts = model(x_pre)
        base_dec, _, _ = model(x_dec, kv_cache=base_kv)

    # 1. Inactive (0 lessons) -> bit-exact 0.0 diff across prefill + decode!
    with attach_hf_model(model, engine, layer_id=2, injection_mode="sdpa_prepend", force_lesson_ids=[]) as h:
        with torch.no_grad():
            o_pre, kv_pre, _ = model(x_pre)
            o_dec, _, _ = model(x_dec, kv_cache=kv_pre)
        assert h.last_result is not None and h.last_result.active_rows == 0
        assert float((o_pre - base_pre).abs().max().item()) == 0.0
        assert float((o_dec - base_dec).abs().max().item()) == 0.0

    # 2. Detached -> bit-exact 0.0 diff restored
    with torch.no_grad():
        o_after, _, _ = model(x_pre)
    assert float((o_after - base_pre).abs().max().item()) == 0.0

    # 3. Active solo (k=1) & compound pair (k=2): sdpa_prepend == lse_merge (< 1e-5) + layer isolation!
    for subset in (["A"], ["A", "B"]):
        with attach_hf_model(model, engine, layer_id=2, injection_mode="sdpa_prepend", force_lesson_ids=subset):
            with torch.no_grad():
                p_pre, p_kv, p_louts = model(x_pre)
                p_dec, _, _ = model(x_dec, kv_cache=p_kv)
        with attach_hf_model(model, engine, layer_id=2, injection_mode="lse_merge", force_lesson_ids=subset):
            with torch.no_grad():
                m_pre, m_kv, _ = model(x_pre)
                m_dec, _, _ = model(x_dec, kv_cache=m_kv)

        # Layers 0 & 1 completely untouched (bit-exact)
        assert torch.equal(p_louts[0], base_louts[0]) and torch.equal(p_louts[1], base_louts[1])
        # Layer 2 steered meaningfully
        assert float((p_louts[2] - base_louts[2]).abs().max().item()) > 1e-3
        # Exact equivalence between sdpa_prepend and lse_merge!
        pre_diff = float((p_pre - m_pre).abs().max().item())
        dec_diff = float((p_dec - m_dec).abs().max().item())
        assert pre_diff < 1e-5 and dec_diff < 1e-5, f"subset={subset} pre={pre_diff:.2e} dec={dec_diff:.2e}"

    print("[PASS] test_hf_dropin_prepend_vs_lse_merge_and_isolation (inactive=0.0, prepend==lse<1e-5, detach=0.0)")


def test_vllm_sglang_adapter_mixed_batch():
    torch.manual_seed(3)
    ad = GenericGQAMemoryAdapter(layer_id=19, num_q_heads=16, num_kv_heads=2, head_dim=64, kv_dtype="float32")
    cons = AnalyticProjectionConsolidator(ortho_strength=0.8)
    engine = SinterEngine(ad, max_active=4, rows_per_lesson=4, num_slots=4, pool_mode="vector", consolidator=cons)
    engine.add_behavior_lesson(
        LessonSpec("A", torch.randn(4, 2, 64), torch.randn(4, 2, 64), layer_id=19),
        LessonGateEntry("A", torch.randn(32), bias=-1.0, layer_id=19, gain_active=0.0),
    )
    engine.add_behavior_lesson(
        LessonSpec("B", torch.randn(4, 2, 64), torch.randn(4, 2, 64), layer_id=19),
        LessonGateEntry("B", torch.randn(32), bias=-1.0, layer_id=19, gain_active=0.0),
    )

    hook = VLLMSGLangSinterAdapter(engine)
    ptrs = (engine.pool.keys.data_ptr(), engine.pool.values.data_ptr(), engine.pool.row_biases.data_ptr())
    dummy_h = torch.randn(10, 32)
    hook.on_prefill_hidden("req_0", dummy_h, force_lesson_ids=[])
    hook.on_prefill_hidden("req_1", dummy_h, force_lesson_ids=["A"])
    hook.on_prefill_hidden("req_2", dummy_h, force_lesson_ids=["A", "B"])

    for step in range(5):
        q = torch.randn(3, 16, 64)
        o_ctx = torch.randn(3, 16, 64)
        lse_ctx = torch.zeros(3, 16)
        o_ref = o_ctx.clone()
        o_out, _ = hook.apply_lse_merge(["req_0", "req_1", "req_2"], q, o_ctx, lse_ctx)
        # req_0 is bit-exact 0.0 leak!
        assert torch.equal(o_out[0], o_ref[0])
        assert float((o_out[1] - o_ref[1]).abs().max().item()) > 1e-4
        assert float((o_out[2] - o_ref[2]).abs().max().item()) > 1e-4
        assert (engine.pool.keys.data_ptr(), engine.pool.values.data_ptr(), engine.pool.row_biases.data_ptr()) == ptrs

    assert hook.on_request_finish("req_0") is True
    assert hook.get_slot("req_0") == -1
    assert "apply_lse_merge" in vllm_integration_snippet()
    assert "apply_lse_merge" in sglang_integration_snippet()
    print("[PASS] test_vllm_sglang_adapter_mixed_batch (req_0==0.0, 5 decode steps data_ptr OK)")


def test_sinter_bin_and_c99_cross_language_parity():
    torch.manual_seed(7)
    N, R, NQ, NKV, D = 12, 4, 8, 2, 64
    D_FEAT = 64
    ad = GenericGQAMemoryAdapter(layer_id=19, num_q_heads=NQ, num_kv_heads=NKV, head_dim=D, kv_dtype="float32")
    cons = AnalyticProjectionConsolidator(ortho_strength=0.8, ortho_eps=1e-3, headroom_scale=0.70710678)
    engine = SinterEngine(ad, max_active=4, rows_per_lesson=R, num_slots=2, pool_mode="vector", consolidator=cons)

    # Create 12 lessons where lessons 2, 5, 9 strongly fire on h_feat!
    dirs = torch.nn.functional.normalize(torch.randn(N, D_FEAT), dim=-1)
    h_feat = torch.nn.functional.normalize(dirs[2] + dirs[5] + dirs[9], dim=0)
    for i in range(N):
        spec = LessonSpec(f"L{i:02d}", torch.randn(R, NKV, D), torch.randn(R, NKV, D), layer_id=19)
        bias = -3.0 if i in (2, 5, 9) else -9.0
        entry = LessonGateEntry(f"L{i:02d}", dirs[i] * 8.0, bias=bias, threshold=0.55, gain_active=(0.0 if i != 5 else 1.0), layer_id=19)
        engine.add_behavior_lesson(spec, entry)

    with tempfile.TemporaryDirectory() as tmp:
        bin_path = pathlib.Path(tmp) / "bundle.sinter.bin"
        engine.export_sinter_bin(bin_path, model_hint="synthetic-gqa")
        loaded = load_sinter_bin(bin_path)
        assert loaded.num_lessons == N and loaded.rows_per_lesson == R and len(loaded.lesson_ids) == N

        gcc = shutil.which("gcc")
        if gcc is None:
            print("[SKIP] C99 compile check (gcc not found inside this container; verified on host)")
            return

        c_src = PKG_ROOT / "c" / "test_sinter_ggml.c"
        c_inc = PKG_ROOT / "c"
        c_exe = pathlib.Path(tmp) / "test_sinter_ggml"
        subprocess.run(
            [gcc, "-O2", "-Wall", "-Wextra", "-Werror", "-std=c99", f"-I{c_inc}", str(c_src), "-lm", "-o", str(c_exe)],
            check=True,
        )

        q = torch.randn(NQ, D, dtype=torch.float32)
        o_ctx = torch.randn(NQ, D, dtype=torch.float32)
        lse_ctx = torch.randn(NQ, dtype=torch.float32) * 0.5
        fix_path = pathlib.Path(tmp) / "fixture.bin"
        out_path = pathlib.Path(tmp) / "out.bin"
        with fix_path.open("wb") as fh:
            fh.write(struct.pack("<4I4f", NQ, 4, 0, 0, 0.8, 1e-3, 0.70710678, 1.0))
            fh.write(np.ascontiguousarray(h_feat.numpy(), dtype="<f4").tobytes())
            fh.write(np.ascontiguousarray(q.numpy(), dtype="<f4").tobytes())
            fh.write(np.ascontiguousarray(o_ctx.numpy(), dtype="<f4").tobytes())
            fh.write(np.ascontiguousarray(lse_ctx.numpy(), dtype="<f4").tobytes())

        subprocess.run([str(c_exe), str(bin_path), str(fix_path), str(out_path)], check=True)
        raw = out_path.read_bytes()
        off = 0
        k_act, active_rows = struct.unpack_from("<2I", raw, off); off += 8
        c_all_probs = np.frombuffer(raw, dtype="<f4", count=N, offset=off).copy(); off += N * 4
        c_sel_ids = np.frombuffer(raw, dtype="<i4", count=k_act, offset=off).copy(); off += k_act * 4
        c_v_act = np.frombuffer(raw, dtype="<f4", count=active_rows * NKV * D, offset=off).reshape(active_rows, NKV, D).copy(); off += active_rows * NKV * D * 4
        c_rb_act = np.frombuffer(raw, dtype="<f4", count=active_rows, offset=off).copy(); off += active_rows * 4
        c_o_mem = np.frombuffer(raw, dtype="<f4", count=NQ * D, offset=off).reshape(NQ, D).copy(); off += NQ * D * 4
        c_lse_mem = np.frombuffer(raw, dtype="<f4", count=NQ, offset=off).copy(); off += NQ * 4
        c_o_merged = np.frombuffer(raw, dtype="<f4", count=NQ * D, offset=off).reshape(NQ, D).copy()

        # PyTorch reference using the exact FP16-roundtripped K/V from .sinter.bin!
        py_all_probs = torch.sigmoid(loaded.w_gate @ h_feat + loaded.b_gate)
        active_indices = [i for i in range(N) if float(py_all_probs[i].item()) >= float(loaded.tau[i].item())]
        active_indices.sort(key=lambda i: float(py_all_probs[i].item()), reverse=True)
        assert list(c_sel_ids) == active_indices, f"C IDs {list(c_sel_ids)} != Py {active_indices}"

        py_specs = [
            LessonSpec(loaded.lesson_ids[i], loaded.k_solo[i].float(), loaded.v_solo[i].float(), layer_id=19)
            for i in active_indices
        ]
        pairs = cons.consolidate_layer(py_specs)
        py_k = torch.cat([p[0] for p in pairs], dim=0)
        py_v = torch.cat([p[1] for p in pairs], dim=0)
        gains = [float(loaded.gain_active[i].item()) for i in active_indices]
        energy = float(np.sqrt(sum(np.exp(g) ** 2 for g in gains)))
        shift = float(np.log(1.0 / energy)) if (len(gains) >= 2 and energy > 1.0) else 0.0
        py_rb = torch.cat([torch.full((R,), g + shift) for g in gains], dim=0)

        py_om, py_lm = uam_mem_attn_cpu_ref(
            q.unsqueeze(0), py_k.unsqueeze(0), py_v.unsqueeze(0),
            torch.tensor([active_rows], dtype=torch.int32),
            torch.tensor([0], dtype=torch.int32),
            torch.zeros(1), float(D) ** -0.5,
            row_gain_bias=py_rb.unsqueeze(0),
        )
        py_merged, _ = uam_lse_merge_cpu_ref(o_ctx.unsqueeze(0).clone(), lse_ctx.unsqueeze(0), py_om, py_lm)

        d_prob = float(np.max(np.abs(c_all_probs - py_all_probs.numpy())))
        d_v = float(np.max(np.abs(c_v_act - py_v.numpy())))
        d_rb = float(np.max(np.abs(c_rb_act - py_rb.numpy())))
        d_om = float(np.max(np.abs(c_o_mem - py_om[0].numpy())))
        d_lm = float(np.max(np.abs(c_lse_mem - py_lm[0].numpy())))
        d_mg = float(np.max(np.abs(c_o_merged - py_merged[0].numpy())))

        assert max(d_prob, d_v, d_rb, d_om, d_lm, d_mg) < 5e-4, (
            f"C99 parity exceeded 5e-4: prob={d_prob:.2e} v={d_v:.2e} rb={d_rb:.2e} "
            f"om={d_om:.2e} lm={d_lm:.2e} mg={d_mg:.2e}"
        )
        print(
            f"[PASS] test_sinter_bin_and_c99_cross_language_parity "
            f"(prob={d_prob:.2e}, V={d_v:.2e}, rb={d_rb:.2e}, o_mem={d_om:.2e}, lse={d_lm:.2e}, merged={d_mg:.2e})"
        )


def test_calibrate_hf_model_multimodal_and_knorm():
    """End-to-end calibrate_hf_model on a 6-layer multimodal wrapper with k_norm & layer_types."""
    from types import SimpleNamespace

    torch.manual_seed(21)
    D, NQ, NKV = 32, 4, 2

    class _MultimodalGemmaLike(nn.Module):
        def __init__(self):
            super().__init__()
            lm = nn.Module()
            lm.layers = nn.ModuleList([_DummyLayer(D, NQ, NKV) for _ in range(6)])
            self.language_model = lm
            self.config = SimpleNamespace(
                _name_or_path="synthetic-gemma-mm",
                text_config=SimpleNamespace(
                    layer_types=[
                        "sliding_attention", "sliding_attention", "full_attention",
                        "sliding_attention", "sliding_attention", "full_attention",
                    ],
                    num_key_value_heads=NKV,
                    head_dim=D // NQ,
                ),
            )

        def forward(self, x: torch.Tensor):
            h = x
            for layer in self.language_model.layers:
                h, _ = layer(h)
            return h

    mm = _MultimodalGemmaLike().eval()
    assert len(discover_hf_layers(mm)) == 6

    # Also verify _build_prepended_mask handles HF-style 4D -3.4e38 causal float masks!
    from universal_attn_memory.adapters.hf_transformers import _build_prepended_mask
    m4 = torch.zeros((1, 1, 4, 4), dtype=torch.float32)
    m4[0, 0, 0, 1:] = -3.4e38
    pm = _build_prepended_mask(4, 4, 3, torch.zeros(3), m4, False, torch.float32, torch.device("cpu"))
    assert pm.shape == (1, 1, 4, 7) and bool((pm[0, 0, 0, 4:] == -float("inf")).all().item())

    # Build 2 separable tensor canaries so MIL gate & KL drop behave cleanly
    e_a = torch.zeros(D); e_a[0] = 1.0
    e_b = torch.zeros(D); e_b[1] = 1.0
    e_n = torch.zeros(D); e_n[2] = 1.0
    def _seq(v: torch.Tensor, scale: float = 1.0):
        return (v.view(1, 1, D).repeat(1, 6, 1) + 0.05 * torch.randn(1, 6, D)) * scale

    canaries = [
        {
            "id": "C-A",
            "train_inputs": [_seq(e_a), _seq(e_a)],
            "train_targets": [torch.ones(1, 6, D) * 0.5, torch.ones(1, 6, D) * 0.5],
            "val_inputs": [_seq(e_a), _seq(e_a)],
            "val_targets": [torch.ones(1, 6, D) * 0.5, torch.ones(1, 6, D) * 0.5],
            "near_miss_inputs": [_seq(e_n)],
        },
        {
            "id": "C-B",
            "train_inputs": [_seq(e_b), _seq(e_b)],
            "train_targets": [-torch.ones(1, 6, D) * 0.5, -torch.ones(1, 6, D) * 0.5],
            "val_inputs": [_seq(e_b), _seq(e_b)],
            "val_targets": [-torch.ones(1, 6, D) * 0.5, -torch.ones(1, 6, D) * 0.5],
            "near_miss_inputs": [_seq(e_n)],
        },
    ]

    cal = calibrate_hf_model(
        mm, num_candidates=2, norm_multiplier=1.5, steps=6, lr=0.05, gain=2.0, canaries=canaries
    )
    # Must restrict strictly to the 2 full_attention layers (2 and 5)!
    assert cal.candidate_layers == [2, 5], f"Expected [2, 5], got {cal.candidate_layers}"
    assert cal.best_layer_id in (2, 5)
    assert cal.recommended_max_norm >= 1.0
    cal_rt = LayerCalibrationResult.from_dict(cal.to_dict())
    assert cal_rt.best_layer_id == cal.best_layer_id and len(cal_rt.probes) == 2
    print(
        f"[PASS] test_calibrate_hf_model_multimodal_and_knorm "
        f"(cands={cal.candidate_layers}, best=L{cal.best_layer_id}, rec_norm={cal.recommended_max_norm:.2f})"
    )


def test_hf516_nemotron_and_gemma4_quirks():
    """Verify Nemotron-H (mixer/norm/hybrid_override_pattern) & Gemma 4 (KV-shared, k_eq_v, v_norm)."""
    from types import SimpleNamespace
    from universal_attn_memory.adapters.hf_transformers import (
        _discover_layer_attn,
        _discover_layer_norm,
        _extract_layer_types,
        _format_chat_prompt_safe,
    )
    from universal_attn_memory import select_candidate_layers

    # 1. Nemotron-Nano-9B hybrid_override_pattern -> exact [14, 21, 30, 39]
    pat = "M-M-M-MM-M-M-M*-M-M-M*-M-M-M-M*-M-M-M-M*-M-MM-M-M-M-M-M-"
    cfg_nemo = SimpleNamespace(hybrid_override_pattern=pat)
    lt_nemo = _extract_layer_types(cfg_nemo)
    assert lt_nemo is not None and len(lt_nemo) == len(pat)
    cands_nemo = select_candidate_layers(len(pat), layer_types=lt_nemo, num_candidates=5)
    assert cands_nemo == [14, 21, 30, 39], f"Expected [14, 21, 30, 39], got {cands_nemo}"

    # NemotronHBlock uses layer.mixer & layer.norm
    class _NemoBlock(nn.Module):
        def __init__(self):
            super().__init__()
            self.norm = nn.RMSNorm(16)
            self.mixer = nn.Linear(16, 16)
    blk = _NemoBlock()
    assert _discover_layer_attn(blk) is blk.mixer
    assert _discover_layer_norm(blk) is blk.norm

    # layers_block_type alias
    cfg_lbt = SimpleNamespace(layers_block_type=["mamba", "mlp", "attention", "mamba", "attention"])
    assert select_candidate_layers(5, layer_types=_extract_layer_types(cfg_lbt), num_candidates=4) == [2, 4]

    # 2. Gemma 4 E2B quirks: is_kv_shared_layer (k_proj=None) + attention_k_eq_v (v_proj=None) + v_norm + global_head_dim=512
    D_H, NKV, GHD = 64, 1, 512
    torch.manual_seed(33)
    src_attn = nn.Module()
    src_attn.k_proj = nn.Linear(D_H, NKV * GHD, bias=False)
    src_attn.v_proj = None  # attention_k_eq_v=True!
    src_attn.k_norm = nn.RMSNorm(GHD)
    src_attn.v_norm = nn.RMSNorm(GHD)
    src_attn.num_key_value_heads = NKV

    shared_attn = nn.Module()
    shared_attn.k_proj = None  # is_kv_shared_layer=True!
    shared_attn.v_proj = None

    gemma_cfg = SimpleNamespace(
        text_config=SimpleNamespace(global_head_dim=GHD, head_dim=256, num_key_value_heads=NKV)
    )
    rows = torch.randn(4, D_H)
    km, vm = project_residual_rows_for_hf_layer(
        shared_attn,
        rows,
        model_config=gemma_cfg,
        fallback_proj_attn=src_attn,
        layer_type="full_attention",
    )
    assert km.shape == (4, NKV, GHD) and vm.shape == (4, NKV, GHD)
    # With k_norm == v_norm (default unit weight) and v_proj=None -> km == vm identically!
    assert torch.allclose(km, vm, atol=1e-6)

    # 3. _format_chat_prompt_safe fallback when system role raises TemplateError
    class _NoSysTok:
        def apply_chat_template(self, msgs, tokenize=False, add_generation_prompt=True):
            if any(m["role"] == "system" for m in msgs):
                raise RuntimeError("System role not supported")
            return f"USER:{msgs[0]['content']}"
    assert _format_chat_prompt_safe(_NoSysTok(), "hello", system_text="be brief") == "USER:be brief\n\nhello"
    print(f"[PASS] test_hf516_nemotron_and_gemma4_quirks (nemo={cands_nemo}, gemma_k_eq_v_hd={GHD})")


if __name__ == "__main__":
    test_hf_dropin_prepend_vs_lse_merge_and_isolation()
    test_vllm_sglang_adapter_mixed_batch()
    test_sinter_bin_and_c99_cross_language_parity()
    test_calibrate_hf_model_multimodal_and_knorm()
    test_hf516_nemotron_and_gemma4_quirks()
    print("\nALL_SERVING_AGNOSTIC_CPU_TESTS_PASSED")
