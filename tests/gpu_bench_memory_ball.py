"""Ready-to-run GPU parity & latency check for MemoryBall + USE_ROW_BIAS + Consolidators.

Run inside a dedicated non-live MI100 (gfx908) or V620 (gfx1030) container:
  python3 /path/to/gpu_bench_memory_ball.py
"""

from __future__ import annotations

import pathlib
import sys
import time
import torch

PKG_ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(PKG_ROOT))

from universal_attn_memory import (
    AnalyticProjectionConsolidator,
    LessonSpec,
    MemoryBall,
    Qwen4QSAMemoryAdapter,
    SetTransformerConsolidator,
    UniversalMemoryBankPool,
    uam_lse_merge,
    uam_mem_attn,
)


def _bench_ms(fn, warmup: int = 10, iters: int = 50) -> float:
    for _ in range(warmup):
        fn()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    return (time.perf_counter() - t0) * 1000.0 / iters


def main() -> None:
    device = torch.device("cuda")
    print(f"arch={torch.cuda.get_device_properties(0).gcnArchName} torch={torch.__version__}")
    ad = Qwen4QSAMemoryAdapter.for_mi100_qwen4_35b(layer_id=15, kv_dtype="float16")

    # 1. Consolidator forward-pass latency
    lessons = [
        LessonSpec(f"L{i}", torch.randn(16, 2, 256, device=device, dtype=torch.float16), torch.randn(16, 2, 256, device=device, dtype=torch.float16))
        for i in range(4)
    ]
    w_router = torch.randn(256, 512, device=device, dtype=torch.float16)
    analytic = AnalyticProjectionConsolidator(ortho_strength=1.0, router_nullspace_rank=16, router_proj_strength=1.0, key_repulsion=0.5)
    analytic.consolidate_layer(lessons, router_weight=w_router)
    ms_analytic = _bench_ms(lambda: analytic.consolidate_layer(lessons, router_weight=w_router))

    mixer = SetTransformerConsolidator(512, 512, d_model=128, num_heads=4, num_layers=2).to(device=device, dtype=torch.float16)
    ms_mixer = _bench_ms(lambda: mixer.consolidate_layer(lessons))
    print(f"AnalyticProjectionConsolidator: {ms_analytic:.3f} ms | SetTransformerConsolidator: {ms_mixer:.3f} ms")

    # 2. ONE mounted MemoryBall + per-request USE_ROW_BIAS=True latency & parity
    ball = MemoryBall(layer_ids=(15,))
    for l in lessons:
        ball.add_lesson(l)
    ball.consolidate(analytic, router_weights_by_layer={15: w_router})

    pool = UniversalMemoryBankPool(ad, capacity=4, max_rows=128, max_batch_tokens=8, device=device)
    ball.mount_into_pool(pool, lease_id="ball")
    smap, gains, _ = pool.build_routing(["ball", "ball", "ball", "ball"])
    rb = ball.build_batch_row_biases(
        [["L0", "L1"], ["L2"], ["L0", "L1", "L2", "L3"], []],
        layer_id=15,
        max_total_energy=10.0,
        soft_knee=False,
        pad_to=pool.max_rows,
        device=device,
    )
    q = torch.randn(4, ad.num_q_heads, ad.head_dim, dtype=torch.float16, device=device)
    o_ctx = torch.randn(4, ad.num_q_heads, ad.v_head_dim, dtype=torch.float16, device=device)
    lse_ctx = torch.zeros(4, ad.num_q_heads, dtype=torch.float32, device=device)

    def _run_masked():
        om, lm = uam_mem_attn(q, pool.keys, pool.values, pool.lengths, smap, gains, ad.scaling, row_gain_bias=rb)
        uam_lse_merge(o_ctx.clone(), lse_ctx, om, lm)

    ms_masked = _bench_ms(_run_masked, warmup=20, iters=200)
    om, lm = uam_mem_attn(q, pool.keys, pool.values, pool.lengths, smap, gains, ad.scaling, row_gain_bias=rb)
    o_out, _ = uam_lse_merge(o_ctx.clone(), lse_ctx, om, lm)
    assert torch.equal(o_out[3], o_ctx[3]), "empty mask altered o_ctx!"
    print(f"[PASS] USE_ROW_BIAS=True masked 4-req mixed batch: {ms_masked*1000:.1f} us (empty bit-exact)")


if __name__ == "__main__":
    main()
