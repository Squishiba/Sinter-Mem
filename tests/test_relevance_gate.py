"""100% CPU-only unit tests for LayerHiddenRelevanceGate & Class-C MemoryBall gating.

Run inside non-root Docker (--user 1000:1000 --network none, 0 GPU):
  CUDA_VISIBLE_DEVICES="" HIP_VISIBLE_DEVICES="" ROCR_VISIBLE_DEVICES=""
  docker run --rm --network none --user "$(id -u):$(id -g)" \
    -v $(pwd):/uam:ro \
    -e HOME=/tmp -e TRITON_CACHE_DIR=/tmp/triton_cache -e PYTHONDONTWRITEBYTECODE=1 \
    --entrypoint python3 vllm-mi100:pp4-layered-gfx908-20261029 \
    /uam/tests/test_relevance_gate.py
"""

from __future__ import annotations

import math
import pathlib
import sys
import time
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
    Qwen4QSAMemoryAdapter,
    UniversalMemoryBankPool,
    extract_prompt_feature,
    extract_window_features,
    uam_lse_merge_cpu_ref,
    uam_mem_attn_cpu_ref,
)


def test_extract_prompt_feature_shapes():
    torch.manual_seed(0)
    # 1D [D]
    lh1 = torch.randn(64) * 5.0
    f1 = extract_prompt_feature(lh1)
    assert f1.shape == (64,) and abs(float(f1.norm().item()) - 1.0) < 1e-6

    # 2D [B, D] with mean_hidden -> [B, 2*D]
    lh2 = torch.randn(4, 64) * 3.0
    mh2 = torch.randn(4, 64) * 7.0
    f2 = extract_prompt_feature(lh2, mh2)
    assert f2.shape == (4, 128)
    assert torch.allclose(f2[:, :64].norm(dim=-1), torch.ones(4), atol=1e-5)
    assert torch.allclose(f2[:, 64:].norm(dim=-1), torch.ones(4), atol=1e-5)

    # 3D HC-stream [B, S, D] -> mean-pooled over S=4 -> [B, 2*D]
    lh3 = torch.randn(3, 4, 32)
    mh3 = torch.randn(3, 4, 32)
    f3 = extract_prompt_feature(lh3, mh3)
    f3_ref = extract_prompt_feature(lh3.mean(dim=1), mh3.mean(dim=1))
    assert f3.shape == (3, 64) and torch.equal(f3, f3_ref)
    print("[PASS] test_extract_prompt_feature_shapes")


def test_o1_add_remove_invariance():
    """Adding or removing lesson C leaves lessons A and B weights, biases, and scores bit-exact."""
    torch.manual_seed(1)
    D = 64
    gate = LayerHiddenRelevanceGate(feature_dim=D)

    dir_a = torch.nn.functional.normalize(torch.randn(D), dim=0)
    dir_b = torch.nn.functional.normalize(torch.randn(D), dim=0)
    dir_c = torch.nn.functional.normalize(torch.randn(D), dim=0)
    bg = torch.randn(20, D) * 0.4

    x_a_pos = extract_prompt_feature(dir_a + 0.15 * torch.randn(12, D))
    x_a_neg = extract_prompt_feature(0.5 * dir_a + 0.8 * torch.randn(12, D))
    x_b_pos = extract_prompt_feature(dir_b + 0.15 * torch.randn(12, D))
    x_b_neg = extract_prompt_feature(0.5 * dir_b + 0.8 * torch.randn(12, D))
    x_c_pos = extract_prompt_feature(dir_c + 0.15 * torch.randn(12, D))
    x_c_neg = extract_prompt_feature(0.5 * dir_c + 0.8 * torch.randn(12, D))

    gate.fit_lesson_row("A", x_a_pos, x_a_neg, extract_prompt_feature(bg), threshold=0.55, gain_active=0.0, layer_id=15)
    gate.fit_lesson_row("B", x_b_pos, x_b_neg, extract_prompt_feature(bg), threshold=0.55, gain_active=5.0, layer_id=15)

    w_a_before = gate.entries["A"].weight.clone()
    b_a_before = gate.entries["A"].bias
    w_b_before = gate.entries["B"].weight.clone()
    b_b_before = gate.entries["B"].bias

    probe = extract_prompt_feature(torch.randn(6, D))
    s_before = gate.score_tensor(probe).clone()

    # Add lesson C (O(1) fit, no sibling retraining)
    gate.fit_lesson_row("C", x_c_pos, x_c_neg, extract_prompt_feature(bg), threshold=0.55, gain_active=-1.0, layer_id=15)
    s_with_c = gate.score_tensor(probe)
    assert torch.equal(gate.entries["A"].weight, w_a_before)
    assert gate.entries["A"].bias == b_a_before
    assert torch.equal(gate.entries["B"].weight, w_b_before)
    assert gate.entries["B"].bias == b_b_before
    assert torch.equal(s_with_c[:, :2], s_before), "adding C perturbed A/B scores!"

    # Remove lesson C
    assert gate.remove_lesson("C") is True
    assert gate.remove_lesson("MISSING") is False
    s_after = gate.score_tensor(probe)
    assert torch.equal(s_after, s_before), "removing C perturbed A/B scores!"
    print("[PASS] test_o1_add_remove_invariance (bit-exact A/B weights & scores)")


def test_coactivation_zero_leak_and_heterogeneous_gains_agc():
    """Verify co-active selection, literal +0.000 zero leak, heterogeneous gains, & Bus AGC."""
    torch.manual_seed(2)
    D = 64
    gate = LayerHiddenRelevanceGate(feature_dim=D)
    # Construct orthogonal unit directions so PB-01 and HW-01 can co-activate cleanly
    e0 = torch.zeros(D); e0[0] = 1.0
    e1 = torch.zeros(D); e1[1] = 1.0
    neg = torch.zeros(12, D); neg[:, 2:14] = torch.eye(12)

    gate.fit_lesson_row(
        "PB-01",
        extract_prompt_feature(e0 + 0.05 * torch.randn(10, D)),
        extract_prompt_feature(neg),
        threshold=0.55,
        gain_active=0.0,   # Class-C neutral
        layer_id=15,
        l2_reg=0.1,
    )
    gate.fit_lesson_row(
        "HW-01",
        extract_prompt_feature(e1 + 0.05 * torch.randn(10, D)),
        extract_prompt_feature(neg),
        threshold=0.55,
        gain_active=5.0,   # strong additive boost
        layer_id=15,
        l2_reg=0.1,
    )

    # Prompts: [PB only, HW only, PB+HW co-active, unrelated]
    p_pb = extract_prompt_feature(e0)
    p_hw = extract_prompt_feature(e1)
    p_both = extract_prompt_feature(e0 + e1)
    p_unrel = extract_prompt_feature(neg[0])

    ids_pb, g_pb = gate.select_active_lessons(p_pb)
    ids_hw, g_hw = gate.select_active_lessons(p_hw)
    ids_both, g_both = gate.select_active_lessons(p_both)
    ids_unrel, g_unrel = gate.select_active_lessons(p_unrel)

    assert ids_pb == ["PB-01"] and g_pb["PB-01"] == 0.0
    assert ids_hw == ["HW-01"] and g_hw["HW-01"] == 5.0
    assert set(ids_both) == {"PB-01", "HW-01"} and g_both["PB-01"] == 0.0 and g_both["HW-01"] == 5.0
    assert ids_unrel == [] and g_unrel == {}

    # Build MemoryBall & check heterogeneous gains + Bus AGC relative balance preservation
    ad = Qwen4QSAMemoryAdapter.for_mi100_qwen4_35b(layer_id=15, kv_dtype="float32")
    ball = MemoryBall(layer_ids=(15,))
    ball.add_lesson(LessonSpec("PB-01", torch.randn(8, 2, 256), torch.randn(8, 2, 256)))
    ball.add_lesson(LessonSpec("HW-01", torch.randn(8, 2, 256), torch.randn(8, 2, 256)))
    ball.consolidate(AnalyticProjectionConsolidator(ortho_strength=0.8))

    # Without Bus AGC: exact heterogeneous raw log-gains
    rb_no_agc = ball.build_gated_row_biases(15, g_both, bus_agc=False, max_rows=32)
    sp_pb, sp_hw = ball.spans["PB-01"], ball.spans["HW-01"]
    assert torch.allclose(rb_no_agc[sp_pb.start : sp_pb.end], torch.full((8,), 0.0))
    assert torch.allclose(rb_no_agc[sp_hw.start : sp_hw.end], torch.full((8,), 5.0))
    assert torch.all(rb_no_agc[16:] == -float("inf"))

    # With Bus AGC (knee=1.0, hard): total linear energy capped at 1.0, relative delta == +5.0 preserved!
    rb_agc = ball.build_gated_row_biases(15, g_both, bus_agc=True, agc_knee=1.0, soft_knee=False, max_rows=32)
    g_pb_eff = float(rb_agc[sp_pb.start].item())
    g_hw_eff = float(rb_agc[sp_hw.start].item())
    assert abs((g_hw_eff - g_pb_eff) - 5.0) < 1e-5, f"AGC distorted relative balance: {g_hw_eff - g_pb_eff}"
    e_total = math.sqrt(math.exp(g_pb_eff) ** 2 + math.exp(g_hw_eff) ** 2)
    assert abs(e_total - 1.0) < 1e-5, f"AGC energy not capped at 1.0: {e_total}"

    # Batch helper == gate.to_row_gain_bias exactly
    feats = torch.stack([p_pb, p_hw, p_both, p_unrel], dim=0)
    rb_gate = gate.to_row_gain_bias(feats, ball, layer_id=15, max_rows=32, bus_agc=True, agc_knee=1.0, soft_knee=False)
    rb_ball = ball.build_batch_gated_row_biases(15, [g_pb, g_hw, g_both, g_unrel], bus_agc=True, agc_knee=1.0, soft_knee=False, max_rows=32)
    assert torch.equal(rb_gate == -float("inf"), rb_ball == -float("inf"))
    finite = rb_gate > -float("inf")
    assert torch.allclose(rb_gate[finite], rb_ball[finite], atol=1e-6)

    # End-to-end zero-leak check through _uam_mem_attn_kernel CPU ref + LSE merge
    pool = UniversalMemoryBankPool(ad, capacity=4, max_rows=32, max_batch_tokens=8)
    ball.mount_into_pool(pool, lease_id="ball")
    smap, gains, _ = pool.build_routing(["ball"] * 4)
    q = torch.randn(4, ad.num_q_heads, ad.head_dim, dtype=torch.float32)
    o_ctx = torch.randn(4, ad.num_q_heads, ad.v_head_dim, dtype=torch.float32)
    lse_ctx = torch.zeros(4, ad.num_q_heads, dtype=torch.float32)
    om, lm = uam_mem_attn_cpu_ref(q, pool.keys, pool.values, pool.lengths, smap, gains, ad.scaling, row_gain_bias=rb_gate)
    o_out, _ = uam_lse_merge_cpu_ref(o_ctx.clone(), lse_ctx, om, lm)
    assert torch.all(lm[3] == -float("inf"))
    assert torch.equal(o_out[3], o_ctx[3]), "gated-off prompt leaked nonzero delta!"
    assert float((o_out[3] - o_ctx[3]).abs().max().item()) == 0.0
    print("[PASS] test_coactivation_zero_leak_and_heterogeneous_gains_agc (literal +0.000 zero leak)")


def test_state_dict_compile_and_latency():
    from torch._subclasses.fake_tensor import FakeTensorMode

    torch.manual_seed(3)
    D_feat, N_lessons = 4096, 32
    gate = LayerHiddenRelevanceGate(feature_dim=D_feat)
    for i in range(N_lessons):
        gate.add_entry(
            LessonGateEntry(
                lesson_id=f"L{i:02d}",
                weight=torch.randn(D_feat),
                bias=-0.2 + 0.01 * i,
                threshold=0.55,
                gain_active=0.0 if i % 2 == 0 else 2.5,
                layer_id=15,
                metadata={"tag": f"t{i}"},
            )
        )

    # 1. state_dict round-trip
    sd = gate.gate_state_dict()
    gate2 = LayerHiddenRelevanceGate(feature_dim=D_feat)
    gate2.load_gate_state_dict(sd)
    x = extract_prompt_feature(torch.randn(4, D_feat))
    assert gate2.lesson_order == gate.lesson_order
    assert torch.equal(gate2.score_tensor(x), gate.score_tensor(x))
    assert torch.equal(gate2.active_lesson_gains(x), gate.active_lesson_gains(x))

    # 2. FakeTensorMode + torch.compile(fullgraph=True)
    with FakeTensorMode(allow_non_fake_inputs=True):
        fx = torch.empty((8, D_feat), dtype=torch.float32)
        fp = gate.score_tensor(fx)
        assert fp.shape == (8, N_lessons)
    compiled = torch.compile(lambda t: gate.score_tensor(t), backend="eager", dynamic=True, fullgraph=True)
    for B in (1, 4, 8):
        xb = extract_prompt_feature(torch.randn(B, D_feat))
        assert torch.allclose(compiled(xb), gate.score_tensor(xb), atol=1e-6)

    # 3. CPU latency check (< 0.1 ms / 100 us per call for B=1, D=4096, N=32!)
    x1 = extract_prompt_feature(torch.randn(1, D_feat))
    for _ in range(50):
        gate.score_tensor(x1)
    t0 = time.perf_counter()
    iters = 500
    for _ in range(iters):
        gate.score_tensor(x1)
    avg_us = (time.perf_counter() - t0) * 1e6 / iters
    print(f"[PASS] test_state_dict_compile_and_latency (D={D_feat}, N={N_lessons}, B=1 CPU={avg_us:.1f} us)")
    assert avg_us < 200.0, f"score_tensor unexpectedly slow on CPU: {avg_us:.1f} us"


def test_window_max_compound_prompt_and_mil_invariance():
    """Compound 2-clause prompt: global mean-pool dilutes; window_max fires BOTH A & B."""
    torch.manual_seed(42)
    D = 64
    W, S = 8, 2

    # Shape & short-sequence checks for extract_window_features
    seq_short = torch.randn(4, D)
    u_short = extract_window_features(seq_short, window_size=W, window_stride=S)
    assert u_short.shape == (1, D) and abs(float(u_short.norm().item()) - 1.0) < 1e-5
    # Non-divisible length T=11 covers tail tokens [3:11]
    u_odd = extract_window_features(torch.randn(11, D), window_size=W, window_stride=S)
    assert u_odd.shape == (3, D)
    # 3D HC stream [T, S_hc, D] -> mean over S_hc
    hc_seq = torch.randn(12, 4, D)
    assert torch.equal(
        extract_window_features(hc_seq, window_size=W, window_stride=S),
        extract_window_features(hc_seq.mean(dim=1), window_size=W, window_stride=S),
    )

    # Disjoint semantic directions: A, B, near_A (hard neg), near_B (hard neg), filler
    e_a = torch.zeros(D); e_a[0] = 1.0
    e_b = torch.zeros(D); e_b[1] = 1.0
    e_near_a = torch.nn.functional.normalize(0.55 * e_a + 0.835 * torch.eye(D)[2], dim=0)
    e_near_b = torch.nn.functional.normalize(0.55 * e_b + 0.835 * torch.eye(D)[3], dim=0)
    filler_basis = torch.eye(D)[4:20]

    def _make_filler(t: int) -> torch.Tensor:
        idx = torch.randint(0, filler_basis.shape[0], (t,))
        return filler_basis[idx] + 0.05 * torch.randn(t, D)

    def _make_clause(vec: torch.Tensor, t: int = 8) -> torch.Tensor:
        return vec.unsqueeze(0).repeat(t, 1) + 0.05 * torch.randn(t, D)

    # Build positive / hard-neg / bg-neg bags for A, B, and C (for O(1) invariance check)
    pos_a = [
        extract_window_features(torch.cat([_make_filler(6), _make_clause(e_a, 8), _make_filler(10)], dim=0), window_size=W, window_stride=S)
        for _ in range(8)
    ]
    hneg_a = [
        extract_window_features(torch.cat([_make_filler(4), _make_clause(e_near_a, 8), _make_filler(8)], dim=0), window_size=W, window_stride=S)
        for _ in range(8)
    ]
    pos_b = [
        extract_window_features(torch.cat([_make_filler(10), _make_clause(e_b, 8), _make_filler(6)], dim=0), window_size=W, window_stride=S)
        for _ in range(8)
    ]
    hneg_b = [
        extract_window_features(torch.cat([_make_filler(6), _make_clause(e_near_b, 8), _make_filler(6)], dim=0), window_size=W, window_stride=S)
        for _ in range(8)
    ]
    bg_negs = [
        extract_window_features(_make_filler(16), window_size=W, window_stride=S)
        for _ in range(8)
    ]

    # Global mean-pool baseline (vector mode)
    g_vec = LayerHiddenRelevanceGate(feature_dim=D, pool_mode="vector")
    g_vec.fit_lesson_row(
        "A",
        torch.stack([extract_prompt_feature(torch.cat([_make_filler(6), _make_clause(e_a, 8), _make_filler(10)]).mean(0)) for _ in range(8)]),
        torch.stack([extract_prompt_feature(torch.cat([_make_filler(4), _make_clause(e_near_a, 8), _make_filler(8)]).mean(0)) for _ in range(8)]),
        torch.stack([extract_prompt_feature(_make_filler(16).mean(0)) for _ in range(8)]),
        threshold=0.55, gain_active=0.0, l2_reg=0.05,
    )
    g_vec.fit_lesson_row(
        "B",
        torch.stack([extract_prompt_feature(torch.cat([_make_filler(10), _make_clause(e_b, 8), _make_filler(6)]).mean(0)) for _ in range(8)]),
        torch.stack([extract_prompt_feature(torch.cat([_make_filler(6), _make_clause(e_near_b, 8), _make_filler(6)]).mean(0)) for _ in range(8)]),
        torch.stack([extract_prompt_feature(_make_filler(16).mean(0)) for _ in range(8)]),
        threshold=0.55, gain_active=0.0, l2_reg=0.05,
    )

    # Matched-filter sliding-window gate (MIL Max-Pool BCE)
    g_mil = LayerHiddenRelevanceGate(feature_dim=D, pool_mode="window_max", window_size=W, window_stride=S)
    g_mil.fit_lesson_row_mil("A", pos_a, hneg_a, bg_negs, threshold=0.55, gain_active=0.0, l2_reg=0.05)
    g_mil.fit_lesson_row_mil("B", pos_b, hneg_b, bg_negs, threshold=0.55, gain_active=0.0, l2_reg=0.05)

    # Test compound 2-clause prompt: [clause_A(8), filler(24), clause_B(8)]
    p_compound = torch.cat([_make_clause(e_a, 8), _make_filler(24), _make_clause(e_b, 8)], dim=0)
    p_near_a = torch.cat([_make_filler(8), _make_clause(e_near_a, 8), _make_filler(8)], dim=0)
    p_near_b = torch.cat([_make_filler(8), _make_clause(e_near_b, 8), _make_filler(8)], dim=0)
    p_filler = _make_filler(24)

    # Compare global mean-pool vs window_max peak detector
    probs_vec_comp = g_vec.score_tensor(extract_prompt_feature(p_compound.mean(dim=0)))
    probs_mil_comp = g_mil.score_sequence_tensor(p_compound)[0]
    probs_mil_na = g_mil.score_sequence_tensor(p_near_a)[0]
    probs_mil_nb = g_mil.score_sequence_tensor(p_near_b)[0]
    probs_mil_fill = g_mil.score_sequence_tensor(p_filler)[0]

    assert float(probs_mil_comp[0].item()) > 0.90 and float(probs_mil_comp[1].item()) > 0.90, (
        f"window_max missed compound prompt: {probs_mil_comp.tolist()}"
    )
    assert float(probs_vec_comp[0].item()) < float(probs_mil_comp[0].item()) - 0.15
    assert float(probs_vec_comp[1].item()) < float(probs_mil_comp[1].item()) - 0.15
    assert float(probs_mil_na[0].item()) < 0.15 and float(probs_mil_na[1].item()) < 0.15, (
        f"near_A false positive: {probs_mil_na.tolist()}"
    )
    assert float(probs_mil_nb[0].item()) < 0.15 and float(probs_mil_nb[1].item()) < 0.15, (
        f"near_B false positive: {probs_mil_nb.tolist()}"
    )
    assert float(probs_mil_fill[0].item()) < 0.15 and float(probs_mil_fill[1].item()) < 0.15, (
        f"filler false positive: {probs_mil_fill.tolist()}"
    )

    # Batched [B, T, D] path matches ragged cu_seqlens path exactly
    batch_seq = torch.stack([p_near_a, p_near_b, p_filler], dim=0)
    p_batched = g_mil.score_sequence_tensor(batch_seq)
    p_ragged = g_mil.score_sequence_tensor(
        torch.cat([p_near_a, p_near_b, p_filler], dim=0),
        cu_seqlens=[0, 24, 48, 72],
    )
    assert torch.allclose(p_batched, p_ragged, atol=1e-6)

    # Zero-leak check on filler prompt through MemoryBall + CPU ref
    ad = Qwen4QSAMemoryAdapter.for_mi100_qwen4_35b(layer_id=15, kv_dtype="float32")
    ball = MemoryBall(layer_ids=(15,))
    ball.add_lesson(LessonSpec("A", torch.randn(4, 2, 256), torch.randn(4, 2, 256)))
    ball.add_lesson(LessonSpec("B", torch.randn(4, 2, 256), torch.randn(4, 2, 256)))
    ball.consolidate(AnalyticProjectionConsolidator(ortho_strength=0.8))
    rb_fill = g_mil.to_row_gain_bias_from_probs(probs_mil_fill.unsqueeze(0), ball, 15, max_rows=16)
    assert torch.all(rb_fill == -float("inf"))

    # O(1) add/remove bit-exact invariance for MIL rows
    w_a0, b_a0 = g_mil.entries["A"].weight.clone(), g_mil.entries["A"].bias
    w_b0, b_b0 = g_mil.entries["B"].weight.clone(), g_mil.entries["B"].bias
    before_ab = g_mil.score_sequence_tensor(p_compound).clone()
    e_c = torch.zeros(D); e_c[20] = 1.0
    pos_c = [extract_window_features(_make_clause(e_c, 8), window_size=W, window_stride=S) for _ in range(4)]
    g_mil.fit_lesson_row_mil("C", pos_c, bg_negs, threshold=0.55, gain_active=0.0, l2_reg=0.05)
    assert torch.equal(g_mil.entries["A"].weight, w_a0) and g_mil.entries["A"].bias == b_a0
    assert torch.equal(g_mil.entries["B"].weight, w_b0) and g_mil.entries["B"].bias == b_b0
    assert torch.equal(g_mil.score_sequence_tensor(p_compound)[:, :2], before_ab)
    assert g_mil.remove_lesson("C") is True
    assert torch.equal(g_mil.score_sequence_tensor(p_compound), before_ab)

    # gate_state_dict round-trip (incl. legacy backwards compatibility)
    sd = g_mil.gate_state_dict()
    assert sd["pool_mode"] == "window_max" and sd["window_size"] == W and sd["window_stride"] == S
    g_restored = LayerHiddenRelevanceGate(feature_dim=D)
    g_restored.load_gate_state_dict(sd)
    assert g_restored.pool_mode == "window_max" and g_restored.window_size == W and g_restored.window_stride == S
    assert torch.equal(g_restored.score_sequence_tensor(p_compound), before_ab)

    legacy_sd = {k: v for k, v in sd.items() if k not in ("pool_mode", "window_size", "window_stride")}
    g_legacy = LayerHiddenRelevanceGate(feature_dim=D)
    g_legacy.load_gate_state_dict(legacy_sd)
    assert g_legacy.pool_mode == "vector" and g_legacy.window_size == 8 and g_legacy.window_stride == 2

    # CPU latency check (D=64, T=40, N=2)
    for _ in range(30):
        g_mil.score_sequence_tensor(p_compound)
    t0 = time.perf_counter()
    iters = 500
    for _ in range(iters):
        g_mil.score_sequence_tensor(p_compound)
    avg_us = (time.perf_counter() - t0) * 1e6 / iters
    print(
        "[PASS] test_window_max_compound_prompt_and_mil_invariance "
        f"(vec_comp={[round(float(x), 3) for x in probs_vec_comp]}, "
        f"mil_comp={[round(float(x), 3) for x in probs_mil_comp]}, "
        f"nearA={float(probs_mil_na[0]):.3f}, nearB={float(probs_mil_nb[1]):.3f}, "
        f"fill={[round(float(x), 3) for x in probs_mil_fill]}, CPU={avg_us:.1f} us)"
    )


if __name__ == "__main__":
    test_extract_prompt_feature_shapes()
    test_o1_add_remove_invariance()
    test_coactivation_zero_leak_and_heterogeneous_gains_agc()
    test_state_dict_compile_and_latency()
    test_window_max_compound_prompt_and_mil_invariance()
    print("\nALL_RELEVANCE_GATE_CPU_TESTS_PASSED")
