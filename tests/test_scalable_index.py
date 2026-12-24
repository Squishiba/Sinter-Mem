"""100% CPU-only tests & scaling benchmarks for IVFMIPSLessonIndex & ActiveSlotSinterRuntime.

Run inside non-root Docker (--user 1000:1000 --network none, 0 GPU):
  CUDA_VISIBLE_DEVICES="" HIP_VISIBLE_DEVICES="" ROCR_VISIBLE_DEVICES=""
  docker run --rm --network none --user "$(id -u):$(id -g)" \
    -v $(pwd):/uam:ro \
    -e HOME=/tmp -e TRITON_CACHE_DIR=/tmp/triton_cache -e PYTHONDONTWRITEBYTECODE=1 \
    --entrypoint python3 vllm-mi100:pp4-layered-gfx908-20261029 \
    /uam/tests/test_scalable_index.py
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
    ActiveSlotSinterRuntime,
    AnalyticProjectionConsolidator,
    IVFMIPSLessonIndex,
    LayerHiddenRelevanceGate,
    LessonGateEntry,
    LessonSpec,
    MemoryBall,
    Qwen4QSAMemoryAdapter,
    extract_latest_turn_windows,
    extract_window_features,
    uam_lse_merge_cpu_ref,
    uam_mem_attn_cpu_ref,
)


def _make_clustered_gate(
    n_lessons: int,
    dim: int,
    *,
    num_topics: int = 32,
    spread: float = 0.08,
    cone_bias: float = 0.0,
    seed: int = 0,
    gain_active: float = 0.0,
    scale: float = 10.0,
    bias: float = -7.0,
    threshold: float = 0.55,
) -> tuple[LayerHiddenRelevanceGate, torch.Tensor, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    topics = torch.randn((num_topics, dim), generator=g)
    topics = topics / topics.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    if cone_bias > 0.0:
        cone = torch.zeros(dim); cone[0] = 1.0
        topics = torch.nn.functional.normalize(topics + cone_bias * cone.unsqueeze(0), dim=-1)

    assign = torch.arange(n_lessons) % num_topics
    # Normalize noise so `spread` controls true spherical radius ||noise|| == spread regardless of D!
    raw_noise = torch.randn((n_lessons, dim), generator=g)
    raw_noise = raw_noise / raw_noise.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    noise = raw_noise * spread
    uw = torch.nn.functional.normalize(topics[assign] + noise, dim=-1)
    # Mix norms slightly for non-trivial norm bound coverage
    norms = scale * (0.9 + 0.2 * torch.rand((n_lessons,), generator=g))
    w = uw * norms.unsqueeze(-1)

    gate = LayerHiddenRelevanceGate(feature_dim=dim, pool_mode="window_max", window_size=8, window_stride=2)
    gate.add_entries([
        LessonGateEntry(
            lesson_id=f"L{i:05d}",
            weight=w[i],
            bias=bias,
            threshold=threshold,
            gain_active=gain_active,
            layer_id=19,
        )
        for i in range(n_lessons)
    ])
    return gate, topics, uw


def test_small_n_auto_bypass_bit_exact():
    torch.manual_seed(0)
    D = 128
    for n in (7, 64):
        gate, _, _ = _make_clustered_gate(n, D, num_topics=min(n, 8), seed=n)
        idx = IVFMIPSLessonIndex(gate, ivf_min_lessons=128)
        x = torch.nn.functional.normalize(torch.randn(D), dim=0)
        qres = idx.query(x, mode="exact_prune", return_all_scores=True)
        assert qres.mode_used == "brute_force" and qres.clusters_scanned == 0
        ref = gate.score_tensor(x)
        assert qres.scores_all is not None
        assert float((qres.scores_all - ref).abs().max().item()) == 0.0
    print("[PASS] test_small_n_auto_bypass_bit_exact (N=7, N=64, max_abs_diff=0.0)")


def test_exact_prune_100pct_recall_and_nprobe():
    D = 256
    for label, n, cone_bias, bias in (
        ("N500_unit", 500, 0.0, -8.0),
        ("N2000_unit", 2000, 0.0, -8.0),
        ("N2000_cone", 2000, 1.5, -10.5),
    ):
        n_topics = max(16, int(math.sqrt(n)))
        gate, topics, uw = _make_clustered_gate(
            n, D, num_topics=n_topics, spread=0.20, cone_bias=cone_bias, seed=42, scale=12.0, bias=bias
        )
        idx = IVFMIPSLessonIndex(gate, ivf_min_lessons=128, nprobe=8, force_ivf=True)
        bf = IVFMIPSLessonIndex(gate, ivf_min_lessons=10**9)

        # 50 queries: 20 solo, 15 co-active pairs, 15 near-miss zero-hit
        gen = torch.Generator().manual_seed(123)
        queries = []
        for i in range(20):
            queries.append(uw[i * 7 % n].unsqueeze(0))
        for i in range(15):
            a, b = uw[(i * 11) % n], uw[(i * 13 + 3) % n]
            queries.append(torch.stack([a, b], dim=0))
        for _ in range(15):
            nm = torch.randn((1, D), generator=gen)
            queries.append(torch.nn.functional.normalize(nm, dim=-1))

        total_scanned = 0
        total_clusters = idx.num_clusters * len(queries)
        tp_np = fn_np = 0
        for q in queries:
            r_bf = bf.query(q, mode="exact_prune")
            r_ep = idx.query(q, mode="exact_prune")
            r_np = idx.query(q, mode="nprobe", nprobe=8)
            s_bf = set(r_bf.active_lesson_ids)
            s_ep = set(r_ep.active_lesson_ids)
            s_np = set(r_np.active_lesson_ids)
            assert s_ep == s_bf, f"{label} exact_prune mismatch: missed={s_bf - s_ep}, extra={s_ep - s_bf}"
            total_scanned += r_ep.clusters_scanned
            tp_np += len(s_bf & s_np)
            fn_np += len(s_bf - s_np)

        pruned_pct = 100.0 * (1.0 - total_scanned / max(total_clusters, 1))
        np_rec = 100.0 * tp_np / max(tp_np + fn_np, 1)
        print(f"  [{label}] exact_prune: 100.0% recall/prec, pruned={pruned_pct:.1f}% clusters | nprobe=8 recall={np_rec:.2f}%")
        assert np_rec >= 95.0, f"{label} nprobe recall too low: {np_rec:.2f}%"
    print("[PASS] test_exact_prune_100pct_recall_and_nprobe")


def test_incremental_add_remove_and_latest_turn_window():
    D = 256
    gate, _, _ = _make_clustered_gate(300, D, num_topics=18, spread=0.07, seed=7, scale=12.0, bias=-8.5)
    idx = IVFMIPSLessonIndex(gate, ivf_min_lessons=128, nprobe=8, force_ivf=True)

    # Incremental add of a brand-new orthogonal lesson
    e_new = torch.zeros(D); e_new[0] = 1.0
    new_entry = LessonGateEntry("NEW-999", e_new * 12.0, bias=-6.0, threshold=0.55, gain_active=0.0, layer_id=19)
    idx.add_lesson(new_entry)
    assert "NEW-999" in idx.query(e_new, mode="exact_prune").active_lesson_ids
    assert "NEW-999" in idx.query(e_new, mode="nprobe", nprobe=8).active_lesson_ids

    # Incremental remove immediately stops firing (0 leaks)
    assert idx.remove_lesson("NEW-999") is True
    assert idx.remove_lesson("NEW-999") is False
    assert "NEW-999" not in idx.query(e_new, mode="exact_prune").active_lesson_ids
    assert "NEW-999" not in idx.query(e_new, mode="nprobe", nprobe=8).active_lesson_ids

    # Latest-turn windowing on T=4096 long chat (correction in final 32 tokens)
    torch.manual_seed(9)
    T = 4096
    long_seq = torch.randn(T, D) * 0.2
    long_seq[-32:] = e_new.unsqueeze(0).repeat(32, 1)
    idx.add_lesson(new_entry)

    w_full = extract_window_features(long_seq, window_size=8, window_stride=2)
    r_full = idx.query(w_full, mode="exact_prune")
    t0 = time.perf_counter()
    for _ in range(20):
        extract_window_features(long_seq, window_size=8, window_stride=2)
    t_full_ms = (time.perf_counter() - t0) * 1e3 / 20

    t0 = time.perf_counter()
    for _ in range(20):
        w_turn = extract_latest_turn_windows(long_seq, turn_start_idx=T - 32, window_size=8, window_stride=2)
    t_turn_ms = (time.perf_counter() - t0) * 1e3 / 20
    r_turn = idx.query(w_turn, mode="exact_prune")

    assert r_full.active_lesson_ids == r_turn.active_lesson_ids == ["NEW-999"]
    assert abs(r_full.probs[0] - r_turn.probs[0]) < 1e-6
    speedup = t_full_ms / max(t_turn_ms, 1e-6)
    print(f"[PASS] test_incremental_add_remove_and_latest_turn_window (T=4096 full={t_full_ms:.3f} ms vs turn={t_turn_ms:.3f} ms, {speedup:.1f}x faster)")
    assert speedup >= 5.0


def test_active_slot_parity_and_graph_safety():
    torch.manual_seed(15)
    layer_id, D_gate = 19, 64
    ad = Qwen4QSAMemoryAdapter.for_mi100_qwen4_35b(layer_id=layer_id, kv_dtype="float32")
    cons = AnalyticProjectionConsolidator(ortho_strength=0.8)

    rt = ActiveSlotSinterRuntime(
        ad, max_active=4, rows_per_lesson=8, num_slots=4, max_batch_tokens=8, consolidator=cons, pool_mode="vector"
    )
    ids = ["A", "B", "C", "D"]
    specs = {}
    for i, lid in enumerate(ids):
        specs[lid] = LessonSpec(lid, torch.randn(8, 2, 256), torch.randn(8, 2, 256), layer_id=layer_id)
        w = torch.zeros(D_gate); w[i] = 10.0
        rt.add_lesson(specs[lid], LessonGateEntry(lid, w, bias=-5.0, threshold=0.55, gain_active=0.0, layer_id=layer_id))

    ptrs0 = (rt.pool.keys.data_ptr(), rt.pool.values.data_ptr(), rt.pool.row_biases.data_ptr(), rt.pool.lengths.data_ptr())
    q = torch.randn(1, ad.num_q_heads, ad.head_dim)
    ctx = torch.randn(1, ad.num_q_heads, ad.v_head_dim)
    lse = torch.zeros(1, ad.num_q_heads)

    # Compare [empty], [A], [A+B], [A+B+C+D] against standalone consolidated MemoryBall
    for subset in ([], ["A"], ["A", "B"], ["A", "B", "C", "D"]):
        sel = rt.prepare_request(slot_idx=0, force_lesson_ids=subset)
        assert sel.active_lesson_ids == subset
        assert sel.active_rows == len(subset) * 8
        om_s, lm_s = uam_mem_attn_cpu_ref(
            q, rt.pool.keys, rt.pool.values, rt.pool.lengths,
            torch.tensor([0], dtype=torch.int32),
            torch.zeros(1), ad.scaling,
            row_gain_bias=rt.pool.row_biases[0:1],
        )
        o_s, _ = uam_lse_merge_cpu_ref(ctx.clone(), lse, om_s, lm_s)

        if not subset:
            assert torch.equal(o_s, ctx) and float((o_s - ctx).abs().max().item()) == 0.0
        else:
            mb = MemoryBall(layer_ids=(layer_id,))
            for lid in subset:
                mb.add_lesson(specs[lid])
            mb.consolidate(cons)
            kc, vc = mb.consolidated_by_layer[layer_id]
            rb_ref = mb.build_gated_row_biases(
                layer_id, {lid: 0.0 for lid in subset}, bus_agc=True, agc_knee=1.0, soft_knee=False, max_rows=32
            )
            expected_shift = -0.5 * math.log(len(subset)) if len(subset) >= 2 else 0.0
            assert abs(sel.agc_shift - expected_shift) < 1e-6
            om_r, lm_r = uam_mem_attn_cpu_ref(
                q, kc.unsqueeze(0), vc.unsqueeze(0),
                torch.tensor([kc.shape[0]], dtype=torch.int32),
                torch.tensor([0], dtype=torch.int32),
                torch.zeros(1), ad.scaling,
                row_gain_bias=rb_ref[: kc.shape[0]].unsqueeze(0),
            )
            o_r, _ = uam_lse_merge_cpu_ref(ctx.clone(), lse, om_r, lm_r)
            rel = float(((o_s - o_r).norm() / o_r.norm().clamp_min(1e-6)).item())
            assert rel < 1e-5, f"subset={subset} rel_l2={rel:.2e}"

    # Verify data_ptr() invariant across 50 consecutive mixed calls (incl. int8 pool!)
    for step in range(50):
        k = step % 5
        rt.prepare_request(slot_idx=0, force_lesson_ids=ids[:k])
        assert (rt.pool.keys.data_ptr(), rt.pool.values.data_ptr(), rt.pool.row_biases.data_ptr(), rt.pool.lengths.data_ptr()) == ptrs0

    ad_i8 = Qwen4QSAMemoryAdapter.for_mi100_qwen4_35b(layer_id=layer_id, kv_dtype="int8_per_token_head")
    rt_i8 = ActiveSlotSinterRuntime(ad_i8, max_active=4, rows_per_lesson=8, num_slots=2)
    for lid in ids:
        rt_i8.add_lesson(specs[lid], LessonGateEntry(lid, torch.randn(D_gate), bias=-1.0, layer_id=layer_id))
    p_i8 = (rt_i8.pool.keys.data_ptr(), rt_i8.pool.values.data_ptr(), rt_i8.pool.row_biases.data_ptr())
    for step in range(10):
        rt_i8.prepare_request(slot_idx=0, force_lesson_ids=ids[: (step % 5)])
        assert (rt_i8.pool.keys.data_ptr(), rt_i8.pool.values.data_ptr(), rt_i8.pool.row_biases.data_ptr()) == p_i8
    print("[PASS] test_active_slot_parity_and_graph_safety (empty=0.0, solo/pair/quad<1e-5, 50 calls data_ptr OK, int8 OK)")


def run_scaling_benchmark():
    print("\n=== Scaling Benchmark (D=2048, rows/lesson=8, CPU single-thread) ===")
    prev_t = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        D = 2048
        print(f"{'N':>6} | {'BF (ms)':>8} | {'ExactP (ms)':>11} | {'Pruned%':>7} | {'nprobe (ms)':>11} | {'Rec%':>6} | {'BallAdd (ms)':>12} | {'SlotAdd (ms)':>12} | {'Rows Mono->Slot':>15}")
        print("-" * 112)
        for n in (10, 100, 1000, 10000):
            n_topics = max(8, int(math.sqrt(n)))
            gate, _, uw = _make_clustered_gate(n, D, num_topics=n_topics, spread=0.20, seed=100 + n, scale=12.0, bias=-8.0)
            bf = IVFMIPSLessonIndex(gate, ivf_min_lessons=10**9)
            ivf = IVFMIPSLessonIndex(gate, ivf_min_lessons=128, nprobe=8, force_ivf=(n > 128))
            qs = [uw[(i * 37) % n].unsqueeze(0) for i in range(10)]

            # Warmup + measure BF
            bf.query(qs[0], mode="exact_prune")
            t0 = time.perf_counter()
            bf_sets = [set(bf.query(q, mode="exact_prune").active_lesson_ids) for q in qs]
            bf_ms = (time.perf_counter() - t0) * 1e3 / len(qs)

            # Exact prune
            t0 = time.perf_counter()
            ep_res = [ivf.query(q, mode="exact_prune") for q in qs]
            ep_ms = (time.perf_counter() - t0) * 1e3 / len(qs)
            pruned_pct = 0.0 if ep_res[0].total_clusters == 0 else 100.0 * (
                1.0 - sum(r.clusters_scanned for r in ep_res) / (len(qs) * ep_res[0].total_clusters)
            )
            for b_s, r in zip(bf_sets, ep_res):
                assert set(r.active_lesson_ids) == b_s

            # nprobe
            t0 = time.perf_counter()
            np_res = [ivf.query(q, mode="nprobe", nprobe=8) for q in qs]
            np_ms = (time.perf_counter() - t0) * 1e3 / len(qs)
            tp = sum(len(b_s & set(r.active_lesson_ids)) for b_s, r in zip(bf_sets, np_res))
            tot = sum(len(b_s) for b_s in bf_sets)
            rec_pct = 100.0 * tp / max(tot, 1)

            # Mint/Add lesson latency: Global MemoryBall reconsolidate vs ActiveSlotSinterRuntime O(1)
            cons = AnalyticProjectionConsolidator(ortho_strength=0.8)
            if n <= 1000:
                mb = MemoryBall(layer_ids=(19,))
                for i in range(n):
                    mb.add_lesson(LessonSpec(f"L{i}", torch.randn(8, 1, 64), torch.randn(8, 1, 64), layer_id=19))
                t0 = time.perf_counter()
                mb.consolidate(cons)
                ball_add_str = f"{(time.perf_counter() - t0) * 1e3:9.2f} ms"
            else:
                ball_add_str = "  O(N^3) skip"

            ivf.add_lesson(LessonGateEntry("EXTRA_0", uw[0] * 12.0, bias=-8.0, threshold=0.55, layer_id=19))
            t0 = time.perf_counter()
            for ai in range(1, 6):
                ivf.add_lesson(LessonGateEntry(f"EXTRA_{ai}", uw[ai % n] * 12.0, bias=-8.0, threshold=0.55, layer_id=19))
            slot_add_ms = (time.perf_counter() - t0) * 1e3 / 5.0
            print(f"{n:>6} | {bf_ms:>8.3f} | {ep_ms:>11.3f} | {pruned_pct:>6.1f}% | {np_ms:>11.3f} | {rec_pct:>5.1f}% | {ball_add_str:>12} | {slot_add_ms:>9.3f} ms | {f'{n*8} -> <=32':>15}")

        # Simulated CPU ref attention scan ratio at N=1000 (8000 rows vs 32 rows)
        ad = Qwen4QSAMemoryAdapter.for_mi100_qwen4_35b(layer_id=19, kv_dtype="float32")
        q = torch.randn(1, ad.num_q_heads, ad.head_dim)
        k_mono = torch.randn(1, 2000, 2, 256)
        v_mono = torch.randn(1, 2000, 2, 256)
        k_slot = k_mono[:, :32].contiguous()
        v_slot = v_mono[:, :32].contiguous()
        t0 = time.perf_counter()
        uam_mem_attn_cpu_ref(q, k_mono, v_mono, torch.tensor([2000], dtype=torch.int32), torch.tensor([0], dtype=torch.int32), torch.zeros(1), ad.scaling)
        t_mono = (time.perf_counter() - t0) * 1e3
        t0 = time.perf_counter()
        uam_mem_attn_cpu_ref(q, k_slot, v_slot, torch.tensor([32], dtype=torch.int32), torch.tensor([0], dtype=torch.int32), torch.zeros(1), ad.scaling)
        t_slot = (time.perf_counter() - t0) * 1e3
        print(f"\nDecode attention scan (CPU ref, 2000 rows vs 32-row active slot): {t_mono:.2f} ms -> {t_slot:.2f} ms ({t_mono/max(t_slot,1e-6):.1f}x faster)")
    finally:
        torch.set_num_threads(prev_t)


if __name__ == "__main__":
    test_small_n_auto_bypass_bit_exact()
    test_exact_prune_100pct_recall_and_nprobe()
    test_incremental_add_remove_and_latest_turn_window()
    test_active_slot_parity_and_graph_safety()
    run_scaling_benchmark()
    print("\nALL_SCALABLE_INDEX_CPU_TESTS_PASSED")
