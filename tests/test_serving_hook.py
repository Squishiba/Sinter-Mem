"""100% CPU-only unit tests for Universal Attention Memory serving_hook.py.

Run inside non-root Docker (--user 1000:1000 --network none, 0 GPU):
  CUDA_VISIBLE_DEVICES="" HIP_VISIBLE_DEVICES="" ROCR_VISIBLE_DEVICES=""
  docker run --rm --network none --user "$(id -u):$(id -g)" \
    -v $(pwd):/uam:ro \
    -e HOME=/tmp -e TRITON_CACHE_DIR=/tmp/triton_cache -e PYTHONDONTWRITEBYTECODE=1 \
    --entrypoint python3 vllm-mi100:pp4-layered-gfx908-20261029 \
    /uam/tests/test_serving_hook.py
"""

from __future__ import annotations

import pathlib
import sys
import tempfile
import torch

PKG_ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(PKG_ROOT))

from universal_attn_memory import (
    AnalyticProjectionConsolidator,
    LayerHiddenRelevanceGate,
    LessonGateEntry,
    LessonSpec,
    MemoryBall,
    MemoryBallBundle,
    NemoChonkDSAMemoryAdapter,
    Qwen4QSAMemoryAdapter,
    RequestBiasTable,
    UniversalMemoryServingRuntime,
    extract_prompt_feature,
    extract_window_features,
    load_qwen4_r4_checkpoint,
    uam_lse_merge_cpu_ref,
    uam_mem_attn_cpu_ref,
)


def _make_orthogonal_fixture(layer_id: int = 15, hidden_dim: int = 32, kv_dtype: str = "float32"):
    """Build deterministic 2-lesson (A, B) ball + gate with orthogonal feature axes."""
    ad = Qwen4QSAMemoryAdapter.for_mi100_qwen4_35b(layer_id=layer_id, kv_dtype=kv_dtype)
    ball = MemoryBall(layer_ids=(layer_id,))
    spec_a = LessonSpec("A", torch.randn(6, 2, 256, dtype=torch.float32), torch.randn(6, 2, 256, dtype=torch.float32))
    spec_b = LessonSpec("B", torch.randn(8, 2, 256, dtype=torch.float32), torch.randn(8, 2, 256, dtype=torch.float32))
    ball.add_lesson(spec_a)
    ball.add_lesson(spec_b)
    ball.consolidate(AnalyticProjectionConsolidator(ortho_strength=0.8))

    # Feature dim = 2 * hidden_dim ([L2(last_hidden), L2(mean_hidden)]).
    D_feat = 2 * hidden_dim
    gate = LayerHiddenRelevanceGate(feature_dim=D_feat)
    ea = torch.zeros(hidden_dim); ea[0] = 1.0
    eb = torch.zeros(hidden_dim); eb[1] = 1.0
    neg_h = torch.zeros(12, hidden_dim); neg_h[:, 2:14] = torch.eye(12)

    gate.fit_lesson_row(
        "A",
        extract_prompt_feature(ea + 0.03 * torch.randn(10, hidden_dim), ea + 0.03 * torch.randn(10, hidden_dim)),
        extract_prompt_feature(neg_h, neg_h),
        threshold=0.55,
        gain_active=0.0,   # Class-C neutral
        layer_id=layer_id,
        l2_reg=0.1,
    )
    gate.fit_lesson_row(
        "B",
        extract_prompt_feature(eb + 0.03 * torch.randn(10, hidden_dim), eb + 0.03 * torch.randn(10, hidden_dim)),
        extract_prompt_feature(neg_h, neg_h),
        threshold=0.55,
        gain_active=2.0,   # boosted heterogeneous gain
        layer_id=layer_id,
        l2_reg=0.1,
    )
    return ad, ball, gate, ea, eb, neg_h[0]


def test_bundle_save_load_and_validation():
    torch.manual_seed(10)
    ad, ball, gate, _, _, _ = _make_orthogonal_fixture(layer_id=15, kv_dtype="float32")
    bundle = MemoryBallBundle.from_components(
        ball, ad, gate, include_raw_lessons=True, metadata={"tag": "unit-test"}
    )

    with tempfile.TemporaryDirectory() as tmp:
        path = pathlib.Path(tmp) / "test_ball.ball.pt"
        bundle.save(path)
        loaded = MemoryBallBundle.load(path, expected_adapter=ad)

    assert loaded.layer_ids == (15,)
    assert loaded.metadata == {"tag": "unit-test"}
    assert set(loaded.spans.keys()) == {"A", "B"}
    assert set(loaded.raw_lessons.keys()) == {"A", "B"}
    k_orig, v_orig = bundle.consolidated_by_layer[15]
    k_load, v_load = loaded.consolidated_by_layer[15]
    assert torch.equal(k_orig, k_load) and torch.equal(v_orig, v_load)

    b2, g2 = loaded.materialize()
    assert g2 is not None and g2.lesson_order == gate.lesson_order
    assert torch.equal(b2.consolidated_by_layer[15][0], k_orig)
    assert torch.equal(g2._weights, gate._weights)

    # Validation catches bad geometry and non-finite tensors.
    wrong_ad = NemoChonkDSAMemoryAdapter.for_nemochonk_nano(layer_id=15)
    try:
        loaded.validate(expected_adapter=wrong_ad)
        raise AssertionError("Expected geometry mismatch ValueError")
    except ValueError:
        pass

    bad_k = k_load.clone()
    bad_k[0, 0, 0] = float("nan")
    loaded.consolidated_by_layer[15] = (bad_k, v_load)
    try:
        loaded.validate()
        raise AssertionError("Expected non-finite ValueError")
    except ValueError:
        pass

    print("[PASS] test_bundle_save_load_and_validation")


def _check_mixed_prefill_and_decode(kv_dtype: str, tol: float):
    torch.manual_seed(11 if kv_dtype == "float32" else 12)
    layer_id, H_dim = 15, 32
    ad, ball, gate, ea, eb, e_none = _make_orthogonal_fixture(layer_id=layer_id, hidden_dim=H_dim, kv_dtype=kv_dtype)
    q_dtype = torch.float32 if kv_dtype == "float32" else torch.float16

    bundle = MemoryBallBundle.from_components(ball, ad, gate, include_raw_lessons=True)
    rt = UniversalMemoryServingRuntime(
        ad, capacity=4, max_rows=32, max_batch_tokens=16, max_request_slots=8, device="cpu", agc_knee=1.0, soft_knee=False
    )
    rt.load_bundle(bundle)
    st = rt.layers[layer_id]
    pool = st.pool

    # 4 concurrent requests with variable prefill lengths: [A, B, A+B, none]
    prefill_segs = [
        ea.unsqueeze(0).repeat(3, 1),
        eb.unsqueeze(0).repeat(2, 1),
        (ea + eb).unsqueeze(0).repeat(4, 1),
        e_none.unsqueeze(0).repeat(2, 1),
    ]
    hidden_prefill = torch.cat(prefill_segs, dim=0)
    cu_seqlens = [0, 3, 5, 9, 11]
    req_ids = ["req_a", "req_b", "req_ab", "req_none"]

    # Prefill step runs gate ONCE for all 4 requests.
    slot_map_prefill = torch.full((11,), st.ball_slot, dtype=torch.int32)
    q_pre = torch.randn(11, ad.num_q_heads, ad.head_dim, dtype=q_dtype)
    ctx_pre = torch.randn(11, ad.num_q_heads, ad.v_head_dim, dtype=q_dtype)
    lse_pre = torch.zeros(11, ad.num_q_heads, dtype=torch.float32)
    ctx_pre_ref = ctx_pre.clone()
    out_pre, _ = rt.step_layer(
        layer_id, q_pre, ctx_pre, lse_pre, slot_map_prefill,
        hidden_for_prefill=hidden_prefill,
        prefill_req_ids=req_ids,
        prefill_cu_seqlens=cu_seqlens,
        use_aux_overlap=True,
    )
    assert rt.gate_call_count == 1
    # Prompt 'none' tokens [9:11] must be bit-exact untouched!
    assert torch.equal(out_pre[9:11], ctx_pre_ref[9:11])

    bias_slots = [st.bias_table.get_slot(rid) for rid in req_ids]
    assert all(s >= 0 for s in bias_slots)
    assert torch.all(st.bias_table.table[bias_slots[3]] == -float("inf"))

    # Multi-step decode: ZERO gate recomputes, exact parity vs reference!
    k_c, v_c = ball.consolidated_by_layer[layer_id]
    sp_a, sp_b = ball.spans["A"], ball.spans["B"]
    rb_ref = ball.build_batch_gated_row_biases(
        layer_id,
        [{"A": 0.0}, {"B": 2.0}, {"A": 0.0, "B": 2.0}, {}],
        bus_agc=True, agc_knee=1.0, soft_knee=False, max_rows=32,
    )

    for step in range(3):
        q_dec = torch.randn(4, ad.num_q_heads, ad.head_dim, dtype=q_dtype)
        ctx_dec = torch.randn(4, ad.num_q_heads, ad.v_head_dim, dtype=q_dtype)
        lse_dec = torch.randn(4, ad.num_q_heads, dtype=torch.float32) * 0.5
        ctx_dec_copy = ctx_dec.clone()
        slot_map_dec = torch.full((4,), st.ball_slot, dtype=torch.int32)

        out_dec, _ = rt.step_layer(
            layer_id, q_dec, ctx_dec, lse_dec, slot_map_dec,
            req_bias_slots=bias_slots,
            use_aux_overlap=(step % 2 == 0),
        )
        # Gate call count MUST stay 1 across every decode step!
        assert rt.gate_call_count == 1, f"Gate recomputed during decode step {step}!"

        # Reference attention over separate consolidated bank copy
        om_ref, lm_ref = uam_mem_attn_cpu_ref(
            q_dec,
            k_c.to(q_dtype).unsqueeze(0),
            v_c.to(q_dtype).unsqueeze(0),
            torch.tensor([k_c.shape[0]], dtype=torch.int32),
            torch.zeros(4, dtype=torch.int32),
            torch.zeros(4, dtype=torch.float32),
            ad.scaling,
            row_gain_bias=rb_ref[:, : k_c.shape[0]],
        )
        out_ref, _ = uam_lse_merge_cpu_ref(ctx_dec_copy.clone(), lse_dec, om_ref, lm_ref)

        # Request 3 ('none') must be bit-exact 0.0 delta!
        assert torch.equal(out_dec[3], ctx_dec_copy[3])
        assert float((out_dec[3] - ctx_dec_copy[3]).abs().max().item()) == 0.0

        # Active requests match reference cleanly
        for r_idx in (0, 1, 2):
            diff = (out_dec[r_idx].float() - out_ref[r_idx].float()).norm()
            denom = out_ref[r_idx].float().norm().clamp_min(1e-6)
            rel = float((diff / denom).item())
            assert rel < tol, f"kv_dtype={kv_dtype} req={r_idx} step={step} rel={rel:.2e} >= {tol}"

    # Verify co-active AGC preserved exact +2.0 relative balance
    rb_ab = st.bias_table.table[bias_slots[2]]
    assert abs(float((rb_ab[sp_b.start] - rb_ab[sp_a.start]).item()) - 2.0) < 1e-5
    # Verify exact -inf masking on inactive spans
    assert torch.all(st.bias_table.table[bias_slots[0], sp_b.start : sp_b.end] == -float("inf"))
    assert torch.all(st.bias_table.table[bias_slots[1], sp_a.start : sp_a.end] == -float("inf"))


def test_mixed_prefill_decode_lifecycle():
    _check_mixed_prefill_and_decode("float32", tol=1e-5)
    _check_mixed_prefill_and_decode("float16", tol=5e-3)
    print("[PASS] test_mixed_prefill_decode_lifecycle (FP32<1e-5, FP16<5e-3, none==0.0, 0 decode gate calls)")


def test_hot_swap_zero_realloc_and_slot_recycling():
    torch.manual_seed(13)
    layer_id, H_dim = 15, 32
    ad, ball, gate, ea, eb, e_none = _make_orthogonal_fixture(layer_id=layer_id, hidden_dim=H_dim, kv_dtype="float32")
    rt = UniversalMemoryServingRuntime(ad, capacity=4, max_rows=32, max_batch_tokens=8, max_request_slots=4, device="cpu")
    rt.load_bundle(MemoryBallBundle.from_components(ball, ad, gate, include_raw_lessons=True))
    st = rt.layers[layer_id]
    pool = st.pool

    ptrs_before = (
        pool.keys.data_ptr(),
        pool.values.data_ptr(),
        pool.lengths.data_ptr(),
        pool.row_biases.data_ptr(),
        st.bias_table.table.data_ptr(),
    )

    # Prefill request matching C direction (initially inactive!)
    ec = torch.zeros(H_dim); ec[2] = 1.0
    st.bias_table.on_prefill_hidden(
        ["req_c"], ec.unsqueeze(0).repeat(2, 1), [0, 2],
        gate=rt.gate, ball=rt.ball, layer_id=layer_id,
    )
    s_c = st.bias_table.get_slot("req_c")
    assert torch.all(st.bias_table.table[s_c] == -float("inf"))

    # Hot-add lesson C targeting ec (zero VRAM realloc, refreshes active slot!)
    spec_c = LessonSpec("C", torch.randn(4, 2, 256), torch.randn(4, 2, 256), layer_id=layer_id)
    wc = torch.zeros(2 * H_dim); wc[2] = 6.0; wc[H_dim + 2] = 6.0
    entry_c = LessonGateEntry("C", wc, bias=-3.0, threshold=0.55, gain_active=0.5, layer_id=layer_id)
    rt.hot_add_lesson(spec_c, entry_c, refresh_active_slots=True)

    ptrs_after_add = (
        pool.keys.data_ptr(),
        pool.values.data_ptr(),
        pool.lengths.data_ptr(),
        pool.row_biases.data_ptr(),
        st.bias_table.table.data_ptr(),
    )
    assert ptrs_after_add == ptrs_before, "hot_add_lesson reallocated fixed-address buffers!"
    assert int(pool.lengths[st.ball_slot].item()) == 6 + 8 + 4
    sp_c = rt.ball.spans["C"]
    assert torch.all(st.bias_table.table[s_c, sp_c.start : sp_c.end] > -float("inf"))

    # Hot-remove lesson B (zero VRAM realloc, refreshes spans!)
    assert rt.hot_remove_lesson("B", refresh_active_slots=True) is True
    assert rt.hot_remove_lesson("MISSING") is False
    ptrs_after_rm = (
        pool.keys.data_ptr(),
        pool.values.data_ptr(),
        pool.lengths.data_ptr(),
        pool.row_biases.data_ptr(),
        st.bias_table.table.data_ptr(),
    )
    assert ptrs_after_rm == ptrs_before, "hot_remove_lesson reallocated fixed-address buffers!"
    assert int(pool.lengths[st.ball_slot].item()) == 6 + 4
    assert "B" not in rt.ball.spans and "B" not in rt.gate.entries

    # Release slot -> scrubbed to -inf & recycled!
    rt.release_request("req_c")
    assert st.bias_table.get_slot("req_c") == -1
    assert torch.all(st.bias_table.table[s_c] == -float("inf"))
    s_new = st.bias_table.alloc_slot("req_new")
    assert s_new == s_c
    print("[PASS] test_hot_swap_zero_realloc_and_slot_recycling (data_ptr unchanged)")


def test_decode_gather_compile_and_r4_loader():
    from torch._subclasses.fake_tensor import FakeTensorMode

    torch.manual_seed(14)
    tbl = RequestBiasTable(max_slots=8, max_rows=32, device="cpu")
    tbl.table[0].fill_(0.0)
    tbl.table[2].fill_(1.5)
    tbl.table[5].fill_(-float("inf"))

    # FakeTensorMode + torch.compile(fullgraph=True)
    with FakeTensorMode(allow_non_fake_inputs=True):
        f_idx = torch.empty((4,), dtype=torch.int64)
        f_out = tbl.gather_graph_safe(f_idx)
        assert f_out.shape == (4, 32)

    compiled = torch.compile(lambda idx: tbl.gather_graph_safe(idx), backend="eager", dynamic=True, fullgraph=True)
    for idx in (
        torch.tensor([0], dtype=torch.int64),
        torch.tensor([0, -1, 2, 5], dtype=torch.int64),
    ):
        got = compiled(idx)
        ref = tbl.gather_graph_safe(idx)
        assert torch.equal(got == -float("inf"), ref == -float("inf"))
        fin = ref > -float("inf")
        assert torch.equal(got[fin], ref[fin])

    # Residual memory row loader via adapter.project_memory_rows
    ad = Qwen4QSAMemoryAdapter.for_mi100_qwen4_35b(layer_id=15, kv_dtype="float16")
    d_hidden = 64
    w_k = torch.randn(ad.num_kv_heads * ad.head_dim, d_hidden) * 0.05
    w_v = torch.randn(ad.num_kv_heads * ad.v_head_dim, d_hidden) * 0.05
    k_norm = torch.ones(ad.head_dim)
    with tempfile.TemporaryDirectory() as tmp:
        ckpt = pathlib.Path(tmp) / "r4_crown_ball4.pt"
        torch.save(
            {
                "lessons": {
                    "L1": torch.randn(4, d_hidden),
                    "L2": {"rows": torch.randn(6, d_hidden), "note": "synth"},
                }
            },
            str(ckpt),
        )
        specs = load_qwen4_r4_checkpoint(ckpt, ad, w_k, w_v, k_norm_weight=k_norm)
    assert len(specs) == 2
    assert specs[0].lesson_id == "L1" and specs[0].keys.shape == (4, 2, 256)
    assert specs[1].lesson_id == "L2" and specs[1].values.shape == (6, 2, 256)
    assert specs[1].metadata == {"note": "synth"}
    # Verify per-head RMSNorm applied on K
    k_rms = specs[0].keys.float().pow(2).mean(dim=-1).sqrt()
    assert torch.allclose(k_rms, torch.ones_like(k_rms), atol=1e-2)
    print("[PASS] test_decode_gather_compile_and_r4_loader")


def test_window_max_serving_runtime_and_hotswap():
    """End-to-end window_max MIL gating inside UniversalMemoryServingRuntime + bundle + hot-swap."""
    torch.manual_seed(99)
    layer_id, D, W, S = 15, 48, 8, 2
    ad = Qwen4QSAMemoryAdapter.for_mi100_qwen4_35b(layer_id=layer_id, kv_dtype="float32")
    ball = MemoryBall(layer_ids=(layer_id,))
    ball.add_lesson(LessonSpec("A", torch.randn(4, 2, 256), torch.randn(4, 2, 256)))
    ball.add_lesson(LessonSpec("B", torch.randn(6, 2, 256), torch.randn(6, 2, 256)))
    ball.consolidate(AnalyticProjectionConsolidator(ortho_strength=0.8))

    e_a = torch.zeros(D); e_a[0] = 1.0
    e_b = torch.zeros(D); e_b[1] = 1.0
    e_near_a = torch.nn.functional.normalize(0.5 * e_a + 0.866 * torch.eye(D)[2], dim=0)
    filler_basis = torch.eye(D)[4:16]

    def _fill(t: int) -> torch.Tensor:
        return filler_basis[torch.randint(0, filler_basis.shape[0], (t,))] + 0.04 * torch.randn(t, D)

    def _clause(v: torch.Tensor, t: int) -> torch.Tensor:
        return v.unsqueeze(0).repeat(t, 1) + 0.04 * torch.randn(t, D)

    gate = LayerHiddenRelevanceGate(feature_dim=D, pool_mode="window_max", window_size=W, window_stride=S)
    bg = [extract_window_features(_fill(14), window_size=W, window_stride=S) for _ in range(6)]
    gate.fit_lesson_row_mil(
        "A",
        [extract_window_features(torch.cat([_fill(4), _clause(e_a, 8), _fill(6)]), window_size=W, window_stride=S) for _ in range(6)],
        [extract_window_features(torch.cat([_fill(4), _clause(e_near_a, 8), _fill(4)]), window_size=W, window_stride=S) for _ in range(6)],
        bg,
        threshold=0.55, gain_active=0.0, layer_id=layer_id, l2_reg=0.05,
    )
    gate.fit_lesson_row_mil(
        "B",
        [extract_window_features(torch.cat([_fill(6), _clause(e_b, 8), _fill(4)]), window_size=W, window_stride=S) for _ in range(6)],
        [extract_window_features(_fill(14), window_size=W, window_stride=S) for _ in range(6)],
        bg,
        threshold=0.55, gain_active=1.5, layer_id=layer_id, l2_reg=0.05,
    )

    # Save & reload bundle verifying pool_mode/window_size/window_stride persistence
    with tempfile.TemporaryDirectory() as tmp:
        p = pathlib.Path(tmp) / "mil_ball.ball.pt"
        MemoryBallBundle.from_components(ball, ad, gate, include_raw_lessons=True).save(p)
        rt = UniversalMemoryServingRuntime(
            ad, capacity=4, max_rows=32, max_batch_tokens=64, max_request_slots=8, device="cpu", agc_knee=1.0, soft_knee=False
        )
        rt.load_bundle(p)

    assert rt.gate is not None and rt.gate.pool_mode == "window_max"
    assert rt.gate.window_size == W and rt.gate.window_stride == S
    st = rt.layers[layer_id]
    pool = st.pool
    ptrs_before = (pool.keys.data_ptr(), pool.values.data_ptr(), st.bias_table.table.data_ptr())

    # Mixed ragged prefill: [compound A+B (32), near_A (16), filler (16), short_B (4 < W)]
    seg_comp = torch.cat([_clause(e_a, 8), _fill(16), _clause(e_b, 8)], dim=0)
    seg_na = torch.cat([_fill(4), _clause(e_near_a, 8), _fill(4)], dim=0)
    seg_fill = _fill(16)
    seg_short_b = _clause(e_b, 4)
    hidden_pre = torch.cat([seg_comp, seg_na, seg_fill, seg_short_b], dim=0)
    cu = [0, 32, 48, 64, 68]
    # Keep total_tokens=68 within max_batch_tokens by checking prefill with req_bias_slots after caching,
    # OR allocate max_batch_tokens>=68; here use on_prefill_hidden directly then decode step_layer!
    slots = st.bias_table.on_prefill_hidden(
        ["comp", "near_a", "fill", "short_b"], hidden_pre, cu,
        gate=rt.gate, ball=rt.ball, layer_id=layer_id, bus_agc=True, agc_knee=1.0, soft_knee=False,
    )
    assert rt.gate_call_count == 1
    sp_a, sp_b = rt.ball.spans["A"], rt.ball.spans["B"]
    # Compound fires BOTH A and B with exact +1.5 relative balance preserved
    assert float(st.bias_table.table[slots[0], sp_a.start].item()) > -float("inf")
    assert float(st.bias_table.table[slots[0], sp_b.start].item()) > -float("inf")
    assert abs(float((st.bias_table.table[slots[0], sp_b.start] - st.bias_table.table[slots[0], sp_a.start]).item()) - 1.5) < 1e-5
    # near_A and filler are gated OFF completely (-inf)
    assert torch.all(st.bias_table.table[slots[1]] == -float("inf"))
    assert torch.all(st.bias_table.table[slots[2]] == -float("inf"))
    # short_B (< window_size) fires B only
    assert torch.all(st.bias_table.table[slots[3], sp_a.start : sp_a.end] == -float("inf"))
    assert torch.all(st.bias_table.table[slots[3], sp_b.start : sp_b.end] > -float("inf"))

    # Decode step: ZERO gate calls, literal 0.0 leak on near_a & filler
    q = torch.randn(4, ad.num_q_heads, ad.head_dim)
    ctx = torch.randn(4, ad.num_q_heads, ad.v_head_dim)
    ctx_ref = ctx.clone()
    lse = torch.zeros(4, ad.num_q_heads)
    out, _ = rt.step_layer(
        layer_id, q, ctx, lse, torch.full((4,), st.ball_slot, dtype=torch.int32),
        req_bias_slots=slots,
    )
    assert rt.gate_call_count == 1
    assert torch.equal(out[1], ctx_ref[1]) and torch.equal(out[2], ctx_ref[2])

    # Hot-add lesson C matching e_near_a -> refreshes active cached window features with zero realloc!
    wc = torch.zeros(D); wc[2] = 8.0
    rt.hot_add_lesson(
        LessonSpec("C", torch.randn(4, 2, 256), torch.randn(4, 2, 256), layer_id=layer_id),
        LessonGateEntry("C", wc, bias=-3.0, threshold=0.55, gain_active=0.0, layer_id=layer_id),
        refresh_active_slots=True,
    )
    assert (pool.keys.data_ptr(), pool.values.data_ptr(), st.bias_table.table.data_ptr()) == ptrs_before
    sp_c = rt.ball.spans["C"]
    assert torch.all(st.bias_table.table[slots[1], sp_c.start : sp_c.end] > -float("inf"))
    assert torch.all(st.bias_table.table[slots[2]] == -float("inf"))
    assert rt.hot_remove_lesson("B", refresh_active_slots=True) is True
    assert (pool.keys.data_ptr(), pool.values.data_ptr(), st.bias_table.table.data_ptr()) == ptrs_before
    assert "B" not in rt.ball.spans
    print("[PASS] test_window_max_serving_runtime_and_hotswap (compound A+B, near_A/fill==0.0, data_ptr unchanged)")


if __name__ == "__main__":
    test_bundle_save_load_and_validation()
    test_mixed_prefill_decode_lifecycle()
    test_hot_swap_zero_realloc_and_slot_recycling()
    test_decode_gather_compile_and_r4_loader()
    test_window_max_serving_runtime_and_hotswap()
    print("\nALL_SERVING_HOOK_CPU_TESTS_PASSED")
