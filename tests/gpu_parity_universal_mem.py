"""Ready-to-run GPU parity & overlap microbenchmark for Universal Attention Memory.

Run inside a dedicated non-live MI100 (gfx908) or V620 (gfx1030) container:
  python3 /path/to/gpu_parity_universal_mem.py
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
    AsyncLeasePrewarmer,
    AuxStreamOverlapEngine,
    Qwen4QSAMemoryAdapter,
    UniversalMemoryBankPool,
    uam_lse_merge,
    uam_mem_attn,
)


def _rel_l2(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((a.float() - b.float()).norm() / b.float().norm().clamp_min(1e-12))


def _bench(fn, warmup: int = 20, iters: int = 200) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) * 1e6 / iters  # us


def main() -> None:
    device = torch.device("cuda")
    print(f"arch={torch.cuda.get_device_properties(0).gcnArchName} torch={torch.__version__}")

    ad = Qwen4QSAMemoryAdapter.for_mi100_qwen4_35b(layer_id=15, kv_dtype="float16")
    pool = UniversalMemoryBankPool(ad, capacity=16, max_rows=128, max_batch_tokens=16, device=device)
    prewarmer = AsyncLeasePrewarmer(pool)
    engine = AuxStreamOverlapEngine(pool, device=device)

    k_mem = torch.randn(64, ad.num_kv_heads, ad.head_dim, dtype=torch.float16)
    v_mem = torch.randn(64, ad.num_kv_heads, ad.v_head_dim, dtype=torch.float16)
    prewarmer.prewarm("lesson0", k_mem, v_mem, gain=0.5)
    prewarmer.wait_ready("lesson0", compute_stream=torch.cuda.current_stream(device))

    M = 1
    q = torch.randn(M, ad.num_q_heads, ad.head_dim, dtype=torch.float16, device=device)
    o_ctx = torch.randn(M, ad.num_q_heads, ad.v_head_dim, dtype=torch.float16, device=device)
    lse_ctx = torch.zeros(M, ad.num_q_heads, dtype=torch.float32, device=device)
    smap, gains, has_act = pool.build_routing(["lesson0"])

    # Synthetic context attention workload to overlap against
    k_ctx = torch.randn(M, 2048, ad.num_kv_heads, ad.head_dim, dtype=torch.float16, device=device)
    v_ctx = torch.randn(M, 2048, ad.num_kv_heads, ad.v_head_dim, dtype=torch.float16, device=device)

    def _ctx_only():
        sc = torch.einsum("mhd,mkd->mhk", q[:, : ad.num_kv_heads], k_ctx[:, :, 0])
        return sc

    # Parity check: serial vs overlapped
    o_ser = o_ctx.clone()
    o_ov = o_ctx.clone()
    om, lm = uam_mem_attn(q, pool.keys, pool.values, pool.lengths, smap, gains, ad.scaling)
    uam_lse_merge(o_ser, lse_ctx, om, lm)
    h = engine.launch_async(q, smap, ad.layer_id, gains=gains, has_active_memory=has_act)
    engine.join_and_merge(o_ov, lse_ctx, h)
    assert _rel_l2(o_ov, o_ser) < 1e-5, "overlap != serial!"
    print(f"[PASS] overlap vs serial rel_l2={_rel_l2(o_ov, o_ser):.3e}")

    # Latency comparison
    def _serial():
        _ctx_only()
        om_, lm_ = uam_mem_attn(q, pool.keys, pool.values, pool.lengths, smap, gains, ad.scaling)
        uam_lse_merge(o_ser, lse_ctx, om_, lm_)

    def _overlapped():
        h_ = engine.launch_async(q, smap, ad.layer_id, gains=gains, has_active_memory=has_act)
        _ctx_only()
        engine.join_and_merge(o_ov, lse_ctx, h_)

    us_ctx = _bench(_ctx_only)
    us_ser = _bench(_serial)
    us_ov = _bench(_overlapped)
    print(f"ctx_only={us_ctx:.1f} us | serial={us_ser:.1f} us | overlapped={us_ov:.1f} us | hidden={max(0.0, us_ser - us_ov):.1f} us")

    # HIP/CUDA graph fork/join capture & replay check
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        h_g = engine.launch_async(q, smap, ad.layer_id, gains=gains, has_active_memory=has_act)
        _ctx_only()
        engine.join_and_merge(o_ov, lse_ctx, h_g)
    g.replay()
    torch.cuda.synchronize()
    assert _rel_l2(o_ov, o_ser) < 1e-5
    print("[PASS] HIP/CUDA graph fork/join capture & replay OK")
    prewarmer.close()


if __name__ == "__main__":
    main()
