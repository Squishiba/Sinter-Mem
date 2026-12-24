"""100% CPU-only unit tests for Universal MemoryBall, Consolidators & Selective Mask.

Run inside non-root Docker (--user 1000:1000 --network none, 0 GPU):
  CUDA_VISIBLE_DEVICES="" HIP_VISIBLE_DEVICES="" ROCR_VISIBLE_DEVICES=""
  docker run --rm --network none --user "$(id -u):$(id -g)" \
    -v $(pwd):/uam:ro \
    -e HOME=/tmp -e TRITON_CACHE_DIR=/tmp/triton_cache -e PYTHONDONTWRITEBYTECODE=1 \
    --entrypoint python3 vllm-mi100:pp4-layered-gfx908-20261029 \
    /uam/tests/test_memory_ball.py
"""

from __future__ import annotations

import math
import pathlib
import sys
import time
import torch
from torch import nn

PKG_ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(PKG_ROOT))

from universal_attn_memory import (
    AnalyticProjectionConsolidator,
    LessonSpec,
    MemoryBall,
    Qwen4QSAMemoryAdapter,
    SetTransformerConsolidator,
    SubsetMaskDropoutLoss,
    UniversalMemoryBankPool,
    uam_lse_merge,
    uam_mem_attn,
)


def _rel_l2(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((a.float() - b.float()).norm() / b.float().norm().clamp_min(1e-12))


def _max_abs_cos(v_list: list[torch.Tensor]) -> float:
    means = [v.float().mean(dim=0).reshape(-1) for v in v_list]
    worst = 0.0
    for i in range(len(means)):
        for j in range(i + 1, len(means)):
            c = torch.dot(means[i], means[j]) / (
                means[i].norm().clamp_min(1e-12) * means[j].norm().clamp_min(1e-12)
            )
            worst = max(worst, abs(float(c.item())))
    return worst


def test_memory_ball_lifecycle_multilayer_and_agc():
    torch.manual_seed(10)
    ball = MemoryBall(layer_ids=(15, 19, 23), placement="least_loaded")
    ball.add_lesson(LessonSpec("A", torch.randn(16, 2, 64), torch.randn(16, 2, 64)))
    ball.add_lesson(LessonSpec("B", torch.randn(8, 2, 64), torch.randn(8, 2, 64)))
    ball.add_lesson(LessonSpec("C", torch.randn(8, 2, 64), torch.randn(8, 2, 64)))
    ball.add_lesson(LessonSpec("D", torch.randn(12, 2, 64), torch.randn(12, 2, 64), layer_id=15))
    assert ball.lesson_layers["D"] == 15
    ball.consolidate(AnalyticProjectionConsolidator(ortho_strength=0.5))

    # Remove preserves solo copies of remaining lessons
    assert ball.remove_lesson("C") is True
    assert ball.remove_lesson("nonexistent") is False
    ball.consolidate(AnalyticProjectionConsolidator(ortho_strength=0.5))
    assert "C" not in ball.spans
    assert {"A", "B", "D"} == set(ball.spans.keys())

    # Bus AGC caps total L2 gain energy smoothly
    raw = {"A": 2.0, "B": 2.0, "C": 2.0}
    hard = MemoryBall.apply_bus_agc(raw, max_total_energy=1.0, soft_knee=False)
    soft = MemoryBall.apply_bus_agc(raw, max_total_energy=1.0, soft_knee=True)
    e_hard = math.sqrt(sum(v * v for v in hard.values()))
    e_soft = math.sqrt(sum(v * v for v in soft.values()))
    assert abs(e_hard - 1.0) < 1e-6
    assert 0.9 < e_soft <= 1.0

    # Selective O(1) row mask
    l_a = ball.spans["A"].layer_id
    mask_a = ball.build_row_mask_and_gains(["A"], layer_id=l_a, max_total_energy=1.0, soft_knee=False)
    sp_a = ball.spans["A"]
    assert torch.allclose(mask_a[sp_a.start : sp_a.end], torch.zeros(sp_a.end - sp_a.start))
    if sp_a.end < len(mask_a):
        assert torch.all(mask_a[sp_a.end :] == -float("inf"))
    mask_empty = ball.build_row_mask_and_gains([], layer_id=l_a)
    assert torch.all(mask_empty == -float("inf"))
    print("[PASS] test_memory_ball_lifecycle_multilayer_and_agc")


def test_analytic_consolidator_ortho_router_repulsion_latency():
    torch.manual_seed(42)
    h_kv, d_k, d_v = 2, 64, 64
    # 1. Exact identity at N=1 (no router)
    solo = [LessonSpec("S", torch.randn(16, h_kv, d_k), torch.randn(16, h_kv, d_v))]
    cons_id = AnalyticProjectionConsolidator(ortho_strength=1.0, key_repulsion=1.0)
    k1, v1 = cons_id.consolidate_layer(solo)[0]
    assert torch.equal(k1, solo[0].keys) and torch.equal(v1, solo[0].values)

    # 2. Overlapping N=4 lessons -> Löwdin ortho drops max pairwise |cos| drastically
    shared_v = torch.randn(1, h_kv, d_v)
    shared_k = torch.randn(1, h_kv, d_k)
    lessons = [
        LessonSpec(
            f"L{i}",
            shared_k + 0.25 * torch.randn(12, h_kv, d_k),
            shared_v + 0.25 * torch.randn(12, h_kv, d_v),
        )
        for i in range(4)
    ]
    raw_v_cos = _max_abs_cos([l.values for l in lessons])
    raw_k_cos = _max_abs_cos([l.keys for l in lessons])

    # Router weight [64, 128] (flattened H_kv * D_v)
    w_router = torch.randn(64, h_kv * d_v)
    cons = AnalyticProjectionConsolidator(
        ortho_strength=1.0,
        ortho_eps=1e-4,
        headroom_scale=0.7071,
        router_nullspace_rank=16,
        router_proj_strength=1.0,
        key_repulsion=0.9,
        key_repulsion_threshold=0.1,
    )
    # Warm SVD cache once, then time forward pass
    cons.consolidate_layer(lessons, router_weight=w_router)
    t0 = time.perf_counter()
    for _ in range(10):
        out = cons.consolidate_layer(lessons, router_weight=w_router)
    avg_ms = (time.perf_counter() - t0) * 1000.0 / 10.0
    assert avg_ms < 3.0, f"AnalyticProjectionConsolidator too slow: {avg_ms:.2f} ms"

    # Measure pairwise |cos| drop (without router projection for clean ortho check)
    cons_o = AnalyticProjectionConsolidator(ortho_strength=1.0, ortho_eps=1e-4, key_repulsion=0.9, key_repulsion_threshold=0.1)
    out_o = cons_o.consolidate_layer(lessons)
    new_v_cos = _max_abs_cos([p[1] for p in out_o])
    new_k_cos = _max_abs_cos([p[0] for p in out_o])
    assert new_v_cos < 0.05 < raw_v_cos, f"V cos did not drop: {raw_v_cos:.3f} -> {new_v_cos:.3f}"
    assert new_k_cos < raw_k_cos - 0.15, f"K cos did not drop: {raw_k_cos:.3f} -> {new_k_cos:.3f}"

    # Verify router-nullspace projection reduces ||W_router @ V'|| / ||W_router @ V||
    raw_r = torch.cat([l.values.reshape(-1, h_kv * d_v) for l in lessons], dim=0) @ w_router.T
    new_r = torch.cat([p[1].reshape(-1, h_kv * d_v) for p in out], dim=0) @ w_router.T
    ratio = float(new_r.norm() / raw_r.norm())
    assert ratio < 0.55, f"router projection ratio too high: {ratio:.3f}"
    print(
        f"[PASS] test_analytic_consolidator (V |cos| {raw_v_cos:.3f}->{new_v_cos:.3f}, "
        f"K |cos| {raw_k_cos:.3f}->{new_k_cos:.3f}, router_ratio={ratio:.3f}, {avg_ms:.2f} ms)"
    )


def test_set_transformer_init_equivariance_and_synthetic_imd():
    torch.manual_seed(7)
    h_kv, d_k, d_v = 2, 32, 32
    d_flat_k, d_flat_v = h_kv * d_k, h_kv * d_v
    mixer = SetTransformerConsolidator(d_flat_k, d_flat_v, d_model=64, num_heads=4, num_layers=2)

    lessons = [
        LessonSpec(f"L{i}", torch.randn(8, h_kv, d_k), torch.randn(8, h_kv, d_v))
        for i in range(4)
    ]
    # 1. Exact identity at init
    k0, v0 = mixer.forward_tensors([l.keys for l in lessons], [l.values for l in lessons])
    for i, l in enumerate(lessons):
        assert torch.equal(k0[i], l.keys) and torch.equal(v0[i], l.values)

    # 2. Strict permutation equivariance (perturb gates/weights first so outputs != inputs)
    with torch.no_grad():
        mixer.k_gate.fill_(0.5)
        mixer.v_gate.fill_(0.5)
        nn.init.normal_(mixer.k_delta_proj.weight, std=0.05)
        nn.init.normal_(mixer.v_delta_proj.weight, std=0.05)
    perm = [2, 0, 3, 1]
    kp, vp = mixer.forward_tensors([lessons[i].keys for i in perm], [lessons[i].values for i in perm])
    k_orig, v_orig = mixer.forward_tensors([l.keys for l in lessons], [l.values for l in lessons])
    for out_idx, orig_idx in enumerate(perm):
        assert torch.allclose(kp[out_idx], k_orig[orig_idx], atol=1e-5)
        assert torch.allclose(vp[out_idx], v_orig[orig_idx], atol=1e-5)

    # 3. 10-step synthetic nonlinear IMD + MoE router-cliff convergence test
    mixer_t = SetTransformerConsolidator(d_flat_k, d_flat_v, d_model=64, num_heads=4, num_layers=2)
    loss_fn = SubsetMaskDropoutLoss(solo_weight=1.0, pair_weight=1.0, all_weight=1.0, router_weight=0.2, silence_weight=0.1)
    opt = torch.optim.Adam(mixer_t.parameters(), lr=1e-3)

    # Toy nonlinear readout with router-cliff subspace
    w_router = torch.randn(16, d_flat_v)
    shared = torch.randn(1, h_kv, d_v) * 0.8
    raw_k = [torch.randn(6, h_kv, d_k) for _ in range(3)]
    raw_v = [shared + 0.5 * torch.randn(6, h_kv, d_v) for _ in range(3)]
    solo_targets = [torch.tanh(v.mean(dim=0).reshape(-1) * 0.6) for v in raw_v]
    pair_target = torch.tanh(0.5 * (raw_v[0].mean(dim=0) + raw_v[1].mean(dim=0)).reshape(-1) * 0.5)
    all_target = torch.tanh(torch.stack([v.mean(dim=0) for v in raw_v]).mean(dim=0).reshape(-1) * 0.5)

    def _eval_step():
        ko, vo = mixer_t.forward_tensors(raw_k, raw_v)
        v_means = [v.mean(dim=0).reshape(-1) for v in vo]
        # Nonlinear IMD readout (saturating tanh + interference penalty on overlapping pairs)
        solo_p = torch.stack([torch.tanh(vm) for vm in v_means])
        solo_t = torch.stack(solo_targets)
        pair_p = torch.tanh(0.5 * (v_means[0] + v_means[1]))
        all_p = torch.tanh(torch.stack(v_means).mean(dim=0))
        deltas = torch.stack([(vo[i] - raw_v[i]).mean(dim=0).reshape(-1) for i in range(3)])
        return loss_fn(
            solo_pred=solo_p,
            solo_target=solo_t,
            pair_pred=pair_p,
            pair_target=pair_target,
            all_pred=all_p,
            all_target=all_target,
            delta_values=deltas,
            w_router=w_router,
            silence_pred=0.05 * torch.stack(v_means).mean(dim=0),
        )

    res0 = _eval_step()
    for _ in range(10):
        opt.zero_grad()
        res = _eval_step()
        assert torch.isfinite(res.total)
        res.total.backward()
        opt.step()
    res10 = _eval_step()
    assert res10.solo < res0.solo, f"solo loss did not drop: {res0.solo:.4f} -> {res10.solo:.4f}"
    assert res10.pair < res0.pair, f"pair loss did not drop: {res0.pair:.4f} -> {res10.pair:.4f}"
    assert res10.total < res0.total, f"total loss did not drop: {res0.total:.4f} -> {res10.total:.4f}"
    print(
        f"[PASS] test_set_transformer (init exact id, perm-equiv OK, "
        f"10-step IMD total {res0.total:.4f}->{res10.total:.4f}, "
        f"solo {res0.solo:.4f}->{res10.solo:.4f}, pair {res0.pair:.4f}->{res10.pair:.4f}, "
        f"all {res0.all_n:.4f}->{res10.all_n:.4f}, rpen={res10.router_penalty:.4f})"
    )


def test_one_ball_selective_mask_attention_parity():
    """ONE mounted MemoryBall with per-request row_gain_bias matches separate solo/pair banks."""
    torch.manual_seed(99)
    for dtype, tol in ((torch.float32, 1e-5), (torch.float16, 5e-3)):
        ad = Qwen4QSAMemoryAdapter.for_mi100_qwen4_35b(
            layer_id=15, kv_dtype=("float32" if dtype == torch.float32 else "float16")
        )
        ball = MemoryBall(layer_ids=(15,))
        kA = torch.randn(16, ad.num_kv_heads, ad.head_dim, dtype=dtype)
        vA = torch.randn(16, ad.num_kv_heads, ad.v_head_dim, dtype=dtype)
        kB = torch.randn(12, ad.num_kv_heads, ad.head_dim, dtype=dtype)
        vB = torch.randn(12, ad.num_kv_heads, ad.v_head_dim, dtype=dtype)
        ball.add_lesson(LessonSpec("A", kA, vA))
        ball.add_lesson(LessonSpec("B", kB, vB))
        ball.consolidate(AnalyticProjectionConsolidator(ortho_strength=0.8))

        # Mount ONE consolidated ball in a pool
        pool_ball = UniversalMemoryBankPool(ad, capacity=4, max_rows=64, max_batch_tokens=8)
        ball.mount_into_pool(pool_ball, lease_id="ball")

        # Separate reference pools for [A], [B], [A+B]
        pool_sep = UniversalMemoryBankPool(ad, capacity=4, max_rows=64, max_batch_tokens=8)
        ball.mount_into_pool(pool_sep, lease_id="onlyA", active_lessons=["A"])
        ball.mount_into_pool(pool_sep, lease_id="onlyB", active_lessons=["B"])
        ball.mount_into_pool(pool_sep, lease_id="AB", active_lessons=["A", "B"])

        q = torch.randn(4, ad.num_q_heads, ad.head_dim, dtype=dtype)
        o_ctx = torch.randn(4, ad.num_q_heads, ad.v_head_dim, dtype=dtype)
        lse_ctx = torch.zeros(4, ad.num_q_heads, dtype=torch.float32)

        # Single-ball masked run: req0={A}, req1={B}, req2={A,B}, req3={}
        smap_b, gains_b, _ = pool_ball.build_routing(["ball", "ball", "ball", "ball"])
        rb = ball.build_batch_row_biases(
            [["A"], ["B"], ["A", "B"], []],
            layer_id=15,
            max_total_energy=10.0,
            soft_knee=False,
            pad_to=pool_ball.max_rows,
        )
        om_b, lm_b = uam_mem_attn(
            q, pool_ball.keys, pool_ball.values, pool_ball.lengths, smap_b, gains_b, ad.scaling,
            row_gain_bias=rb,
        )
        o_b, _ = uam_lse_merge(o_ctx.clone(), lse_ctx, om_b, lm_b)

        # Separate-bank reference run: req0=onlyA, req1=onlyB, req2=AB, req3=None
        smap_s, gains_s, _ = pool_sep.build_routing(["onlyA", "onlyB", "AB", None])
        om_s, lm_s = uam_mem_attn(
            q, pool_sep.keys, pool_sep.values, pool_sep.lengths, smap_s, gains_s, ad.scaling,
        )
        o_s, _ = uam_lse_merge(o_ctx.clone(), lse_ctx, om_s, lm_s)

        assert torch.equal(o_b[3], o_ctx[3]), "empty mask altered o_ctx!"
        for idx in (0, 1, 2):
            err = _rel_l2(o_b[idx], o_s[idx])
            assert err < tol, f"{dtype} req {idx} masked parity fail: rel_l2={err:.3e} >= {tol}"
    print("[PASS] test_one_ball_selective_mask_attention_parity (fp32<1e-5, fp16<5e-3, empty bit-exact)")


if __name__ == "__main__":
    test_memory_ball_lifecycle_multilayer_and_agc()
    test_analytic_consolidator_ortho_router_repulsion_latency()
    test_set_transformer_init_equivariance_and_synthetic_imd()
    test_one_ball_selective_mask_attention_parity()
    print("\nALL_MEMORY_BALL_CPU_TESTS_PASSED")
