"""100% CPU-only verification suite for Universal Attention-Memory Serving.

Run inside non-root Docker (--user 1000:1000 --network none, 0 GPU):
  CUDA_VISIBLE_DEVICES="" HIP_VISIBLE_DEVICES="" ROCR_VISIBLE_DEVICES=""
  docker run --rm --network none --user 1000:1000 \
    -v $(pwd):/uam:ro \
    -e HOME=/tmp -e TRITON_CACHE_DIR=/tmp/triton_cache -e PYTHONDONTWRITEBYTECODE=1 \
    --entrypoint python3 vllm-mi100:pp4-layered-gfx908-20261029 \
    /uam/tests/test_universal_attn_memory.py
"""

from __future__ import annotations

import pathlib
import sys
import torch

PKG_ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(PKG_ROOT))

from universal_attn_memory import (
    AsyncLeasePrewarmer,
    AuxStreamOverlapEngine,
    GenericGQAMemoryAdapter,
    NemoChonkDSAMemoryAdapter,
    Qwen4QSAMemoryAdapter,
    SinglePassVirtualTileHelper,
    UniversalMemoryBankPool,
    compile_uam_kernels_offline,
)


def _naive_concat_attention(
    q: torch.Tensor,
    k_ctx: torch.Tensor,
    v_ctx: torch.Tensor,
    k_mem: torch.Tensor | None,
    v_mem: torch.Tensor | None,
    scale: float,
    gain: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return ``(o_concat, o_ctx, lse_ctx)`` computed strictly in FP32."""
    M, H_q, D_k = q.shape
    H_kv = k_ctx.shape[2]
    D_v = v_ctx.shape[3]
    group = H_q // H_kv
    qf = q.float().view(M, H_kv, group, D_k)

    sc_ctx = torch.einsum("mkgd,mrkd->mkgr", qf, k_ctx.float()) * scale
    lse_ctx = torch.logsumexp(sc_ctx, dim=-1)
    o_ctx = torch.einsum("mkgr,mrkd->mkgd", sc_ctx.softmax(dim=-1), v_ctx.float())

    if k_mem is None or v_mem is None or k_mem.shape[0] == 0:
        return o_ctx.reshape(M, H_q, D_v), o_ctx.reshape(M, H_q, D_v), lse_ctx.reshape(M, H_q)

    sc_mem = torch.einsum("mkgd,rkd->mkgr", qf, k_mem.float()) * scale + gain
    sc_all = torch.cat([sc_ctx, sc_mem], dim=-1)
    v_all = torch.cat([v_ctx.float(), v_mem.float().unsqueeze(0).expand(M, -1, -1, -1)], dim=1)
    o_all = torch.einsum("mkgr,mrkd->mkgd", sc_all.softmax(dim=-1), v_all)
    return (
        o_all.reshape(M, H_q, D_v),
        o_ctx.reshape(M, H_q, D_v),
        lse_ctx.reshape(M, H_q),
    )


def _rel_l2(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((a.float() - b.float()).norm() / b.float().norm().clamp_min(1e-12))


def _quantize_int8_per_token_head(t: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    f = t.float()
    sc = (f.abs().amax(dim=-1, keepdim=True) / 127.0).clamp_min(1e-6)
    q = (f / sc).round().clamp(-128, 127).to(torch.int8)
    return q, sc.squeeze(-1)


def test_adapter_equivalence():
    torch.manual_seed(0)
    adapters = [
        ("GenericGQA-32Q/8KVx128", GenericGQAMemoryAdapter(layer_id=0, num_q_heads=32, num_kv_heads=8, head_dim=128)),
        ("Qwen4QSA-16Q/2KVx256-fp16", Qwen4QSAMemoryAdapter.for_mi100_qwen4_35b(layer_id=15, kv_dtype="float16")),
        ("Qwen4QSA-16Q/2KVx256-int8", Qwen4QSAMemoryAdapter.for_mi100_qwen4_35b(layer_id=19, kv_dtype="int8_per_token_head")),
        ("NemoChonkDSA-16Q/1KVx256", NemoChonkDSAMemoryAdapter.for_nemochonk_nano(layer_id=3, kv_dtype="float16")),
    ]
    for name, ad in adapters:
        for dtype, tol in ((torch.float32, 1e-5), (torch.float16, 1e-3)):
            if ad.is_quantized_kv and dtype == torch.float32:
                continue  # quantized bank stores int8 + fp32 scales
            M, ctx_len, mem_len = 2, 48, 32
            q = torch.randn(M, ad.num_q_heads, ad.head_dim, dtype=dtype)
            k_ctx = torch.randn(M, ctx_len, ad.num_kv_heads, ad.head_dim, dtype=dtype)
            v_ctx = torch.randn(M, ctx_len, ad.num_kv_heads, ad.v_head_dim, dtype=dtype)
            k_mem_f = torch.randn(mem_len, ad.num_kv_heads, ad.head_dim, dtype=dtype)
            v_mem_f = torch.randn(mem_len, ad.num_kv_heads, ad.v_head_dim, dtype=dtype)

            kv_dt = "int8_per_token_head" if ad.is_quantized_kv else ("float32" if dtype == torch.float32 else "float16")
            ad_dt = type(ad)(
                layer_id=ad.layer_id,
                num_q_heads=ad.num_q_heads,
                num_kv_heads=ad.num_kv_heads,
                head_dim=ad.head_dim,
                v_head_dim=ad.v_head_dim,
                scaling=ad.scaling,
                kv_dtype=kv_dt,
                rope_mode=ad.rope_mode,
            )
            pool = UniversalMemoryBankPool(ad_dt, capacity=8, max_rows=64, max_batch_tokens=16)
            if ad.is_quantized_kv:
                ki, ks = _quantize_int8_per_token_head(k_mem_f)
                vi, vs = _quantize_int8_per_token_head(v_mem_f)
                pool.mount("lesson_a", ki, vi, k_scales=ks, v_scales=vs, gain=1.25)
                k_ref = ki.float() * ks.unsqueeze(-1)
                v_ref = vi.float() * vs.unsqueeze(-1)
            else:
                pool.mount("lesson_a", k_mem_f, v_mem_f, gain=1.25)
                k_ref, v_ref = k_mem_f, v_mem_f

            o_concat, o_ctx, lse_ctx = _naive_concat_attention(
                q, k_ctx, v_ctx, k_ref, v_ref, ad.scaling, gain=1.25
            )
            o_ctx_buf = o_ctx.to(dtype).clone()
            engine = AuxStreamOverlapEngine(pool)
            smap, gains, has_act = pool.build_routing(["lesson_a", "lesson_a"])
            assert has_act is True
            h = engine.launch_async(q, smap, ad.layer_id, gains=gains, has_active_memory=has_act)
            o_out, _ = engine.join_and_merge(o_ctx_buf, lse_ctx, h)

            err = _rel_l2(o_out, o_concat)
            assert err < tol, f"{name} {dtype}: rel_l2={err:.3e} >= {tol:.1e}"
    print("[PASS] test_adapter_equivalence (GQA, QSA fp16/int8, NemoChonk DSA, fp32<1e-5 & fp16<1e-3)")


def test_mixed_batch_and_identity():
    torch.manual_seed(1)
    ad = Qwen4QSAMemoryAdapter.for_mi100_qwen4_35b(layer_id=15, kv_dtype="float32")
    pool = UniversalMemoryBankPool(ad, capacity=8, max_rows=128, max_batch_tokens=16)
    kA = torch.randn(128, ad.num_kv_heads, ad.head_dim, dtype=torch.float32)
    vA = torch.randn(128, ad.num_kv_heads, ad.v_head_dim, dtype=torch.float32)
    kB = torch.randn(64, ad.num_kv_heads, ad.head_dim, dtype=torch.float32)
    vB = torch.randn(64, ad.num_kv_heads, ad.v_head_dim, dtype=torch.float32)
    pool.mount("A", kA, vA, gain=0.75)
    pool.mount("B", kB, vB, gain=-0.5)

    q = torch.randn(4, ad.num_q_heads, ad.head_dim, dtype=torch.float32)
    k_ctx = torch.randn(4, 32, ad.num_kv_heads, ad.head_dim, dtype=torch.float32)
    v_ctx = torch.randn(4, 32, ad.num_kv_heads, ad.v_head_dim, dtype=torch.float32)

    refs = [
        _naive_concat_attention(q[0:1], k_ctx[0:1], v_ctx[0:1], kA, vA, ad.scaling, 0.75),
        _naive_concat_attention(q[1:2], k_ctx[1:2], v_ctx[1:2], None, None, ad.scaling, 0.0),
        _naive_concat_attention(q[2:3], k_ctx[2:3], v_ctx[2:3], kB, vB, ad.scaling, -0.5),
        _naive_concat_attention(q[3:4], k_ctx[3:4], v_ctx[3:4], kA, vA, ad.scaling, 0.75),
    ]
    o_ctx = torch.cat([r[1] for r in refs], dim=0)
    lse_ctx = torch.cat([r[2] for r in refs], dim=0)
    o_ctx_orig = o_ctx.clone()

    engine = AuxStreamOverlapEngine(pool)
    smap, gains, has_act = pool.build_routing(["A", None, "B", "A"])
    assert has_act is True and int(smap[1].item()) == -1
    h = engine.launch_async(q, smap, ad.layer_id, gains=gains, has_active_memory=has_act)
    o_out, _ = engine.join_and_merge(o_ctx, lse_ctx, h)

    # Bit-exact identity for req 1 (no lease)
    assert torch.equal(o_out[1], o_ctx_orig[1]), "inactive request was modified!"
    for idx in (0, 2, 3):
        err = _rel_l2(o_out[idx : idx + 1], refs[idx][0])
        assert err < 1e-5, f"mixed req {idx} rel_l2={err:.3e}"
    # All-inactive fast skip
    smap0, gains0, has_act0 = pool.build_routing([None, None])
    assert has_act0 is False
    h0 = engine.launch_async(q[:2], smap0, ad.layer_id, gains=gains0, has_active_memory=False)
    o_same, _ = engine.join_and_merge(o_ctx_orig[:2].clone(), lse_ctx[:2], h0)
    assert torch.equal(o_same, o_ctx_orig[:2])
    print("[PASS] test_mixed_batch_and_identity")


def test_async_lease_prewarmer_lifecycle():
    ad = GenericGQAMemoryAdapter(layer_id=0, num_q_heads=16, num_kv_heads=4, head_dim=64)
    pool = UniversalMemoryBankPool(ad, capacity=2, max_rows=32, max_batch_tokens=8)
    prewarmer = AsyncLeasePrewarmer(pool)
    try:
        k1 = torch.randn(16, 4, 64, dtype=torch.float16)
        v1 = torch.randn(16, 4, 64, dtype=torch.float16)
        # Mount inside inference_mode(True) to prove inference_mode(False) safety!
        with torch.inference_mode(True):
            e1 = prewarmer.prewarm("L1", k1, v1, gain=0.5)
            prewarmer.wait_ready("L1")
            assert e1.ready is True
            assert int(pool.lengths[e1.slot_id].item()) == 16
            assert torch.equal(pool.keys[e1.slot_id, :16], k1)
            # Zero-copy reuse
            e1_again = prewarmer.prewarm("L1", k1, v1)
            assert e1_again.slot_id == e1.slot_id
            # Pin protects against eviction
            pool.pin("L1")
            try:
                pool.evict("L1")
                raise AssertionError("pinned lease should not evict")
            except RuntimeError:
                pass
            pool.unpin("L1")
            assert pool.evict("L1") is True
            assert int(pool.lengths[e1.slot_id].item()) == 0
            # Remount reuses freed fixed-address slot
            k2 = torch.randn(20, 4, 64, dtype=torch.float16)
            v2 = torch.randn(20, 4, 64, dtype=torch.float16)
            e2 = prewarmer.prewarm("L2", k2, v2)
            prewarmer.wait_ready("L2")
            assert e2.slot_id == e1.slot_id and int(pool.lengths[e2.slot_id].item()) == 20
            assert prewarmer.staged_count == 2
    finally:
        prewarmer.close()
    print("[PASS] test_async_lease_prewarmer_lifecycle (incl. inference_mode(True) safety)")


def test_single_pass_virtual_tile_helper():
    torch.manual_seed(3)
    H, D, R_ctx, R_mem = 4, 64, 16, 12
    scale = D ** -0.5
    q = torch.randn(H, D)
    kc, vc = torch.randn(R_ctx, D), torch.randn(R_ctx, D)
    km, vm = torch.randn(R_mem, D), torch.randn(R_mem, D)

    sc_c = (q @ kc.T) * scale
    m_c = sc_c.max(dim=-1).values
    p_c = torch.exp(sc_c - m_c.unsqueeze(-1))
    l_c = p_c.sum(dim=-1)
    acc_c = p_c @ vc

    acc_f, m_f, l_f = SinglePassVirtualTileHelper.online_softmax_append_virtual_tile(
        acc_c, m_c, l_c, q, km, vm, scale, gain=0.8
    )
    out_f = acc_f / l_f.unsqueeze(-1)
    sc_all = torch.cat([sc_c, (q @ km.T) * scale + 0.8], dim=-1)
    out_ref = sc_all.softmax(dim=-1) @ torch.cat([vc, vm], dim=0)
    assert _rel_l2(out_f, out_ref) < 1e-6

    desc = SinglePassVirtualTileHelper.build_descriptors([2, -1, 0], [10, 0, 5], [0.5, 0.0, -1.0])
    assert [d.is_active for d in desc] == [True, False, True]
    print("[PASS] test_single_pass_virtual_tile_helper")


def test_torch_compile_and_faketensor():
    from torch._subclasses.fake_tensor import FakeTensorMode

    ad = GenericGQAMemoryAdapter(layer_id=0, num_q_heads=16, num_kv_heads=2, head_dim=128)
    pool = UniversalMemoryBankPool(ad, capacity=4, max_rows=32, max_batch_tokens=512)
    engine = AuxStreamOverlapEngine(pool)

    # 1. FakeTensorMode shape/dtype propagation across M=512, 1, 2, 4, 8
    with FakeTensorMode():
        fk = torch.empty((4, 32, ad.num_kv_heads, ad.head_dim), dtype=torch.float16)
        fv = torch.empty((4, 32, ad.num_kv_heads, ad.v_head_dim), dtype=torch.float16)
        fl = torch.empty((4,), dtype=torch.int32)
        for M in (512, 1, 2, 4, 8):
            q = torch.empty((M, ad.num_q_heads, ad.head_dim), dtype=torch.float16)
            o_ctx = torch.empty((M, ad.num_q_heads, ad.v_head_dim), dtype=torch.float16)
            lse_ctx = torch.empty((M, ad.num_q_heads), dtype=torch.float32)
            smap = torch.empty((M,), dtype=torch.int32)
            gains = torch.empty((M,), dtype=torch.float32)
            o_mem, lse_mem = torch.ops.uam.mem_attn(
                q, fk, fv, fl, smap, gains, ad.scaling
            )
            assert o_mem.shape == (M, ad.num_q_heads, ad.v_head_dim)
            assert lse_mem.shape == (M, ad.num_q_heads) and lse_mem.dtype == torch.float32
            out = torch.ops.uam.lse_merge(o_ctx, lse_ctx, o_mem, lse_mem)
            assert out.shape == o_ctx.shape and out.dtype == o_ctx.dtype

    # 2. torch.compile(backend="eager", dynamic=True, fullgraph=True) across M=512 -> 1, 2, 4, 8
    fn = torch.compile(
        lambda q, oc, lc, sm, gn: engine.forward_traced(q, oc, lc, sm, gn, 0),
        backend="eager",
        dynamic=True,
        fullgraph=True,
    )
    for M in (512, 1, 2, 4, 8):
        q = torch.randn((M, ad.num_q_heads, ad.head_dim), dtype=torch.float16)
        oc = torch.randn((M, ad.num_q_heads, ad.v_head_dim), dtype=torch.float16)
        lc = torch.zeros((M, ad.num_q_heads), dtype=torch.float32)
        sm = torch.full((M,), -1, dtype=torch.int32)
        gn = torch.zeros((M,), dtype=torch.float32)
        out = fn(q, oc, lc, sm, gn)
        assert torch.equal(out, oc), f"dynamic fullgraph inactive identity failed at M={M}"
    print("[PASS] test_torch_compile_and_faketensor (M=512 -> 1, 2, 4, 8, fullgraph=True)")


def test_dual_arch_offline_triton_compile():
    reports = compile_uam_kernels_offline()
    print("\n=== Dual-Arch Offline Triton Resource Report ===")
    for r in reports:
        print(
            f"  {r['arch']:7s} W{r['warp_size']} | {r['kernel']:22s} | {r['config']:22s} | "
            f"vgpr={r['vgpr']:3d} sgpr={r['sgpr']:3d} spills={r['vgpr_spill']}/{r['sgpr_spill']} "
            f"scr={r['scratch_bytes']}B lds={r['lds_bytes']}B"
        )
        assert r["vgpr_spill"] == 0, f"VGPR spill on {r}"
        assert r["sgpr_spill"] == 0, f"SGPR spill on {r}"
        assert r["scratch_bytes"] == 0, f"scratch spill on {r}"
    print("[PASS] test_dual_arch_offline_triton_compile (gfx908 Wave64 + gfx1030 Wave32, 0 spills)")


if __name__ == "__main__":
    test_adapter_equivalence()
    test_mixed_batch_and_identity()
    test_async_lease_prewarmer_lifecycle()
    test_single_pass_virtual_tile_helper()
    test_torch_compile_and_faketensor()
    test_dual_arch_offline_triton_compile()
    print("\nALL_UAM_CPU_TESTS_PASSED")
