"""100% CPU-only unit tests for LessonWriterHead & mint_cli.py.

Run inside non-root Docker (--user 1000:1000 --network none, 0 GPU):
  CUDA_VISIBLE_DEVICES="" HIP_VISIBLE_DEVICES="" ROCR_VISIBLE_DEVICES=""
  docker run --rm --network none --user "$(id -u):$(id -g)" \
    -v $(pwd):/uam:ro \
    -e HOME=/tmp -e TRITON_CACHE_DIR=/tmp/triton_cache -e PYTHONDONTWRITEBYTECODE=1 \
    --entrypoint python3 vllm-mi100:pp4-layered-gfx908-20261029 \
    /uam/tests/test_lesson_writer.py
"""

from __future__ import annotations

import json
import pathlib
import subprocess
import sys
import tempfile
import time
import torch
from torch.nn import functional as F

PKG_ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(PKG_ROOT))

from universal_attn_memory import (
    AnalyticProjectionConsolidator,
    LayerHiddenRelevanceGate,
    LessonSpec,
    LessonWriterHead,
    MemoryBall,
    MemoryBallBundle,
    Qwen4QSAMemoryAdapter,
    UniversalMemoryServingRuntime,
    extract_window_features,
)


def test_shapes_hc_and_zeroshot_gate_init():
    torch.manual_seed(0)
    D, R = 128, 4
    writer = LessonWriterHead(hidden_dim=D, num_rows=R, latent_dim=64, num_heads=4, max_row_norm=1.2)

    # 1. Variable-length 2D [T_L, D]
    h1 = torch.randn(10, D)
    o1 = writer(h1)
    assert o1.memory_rows.shape == (R, D)
    assert o1.gate_weight.shape == (D,)
    assert o1.gate_bias.shape == (1,)
    # Norm cap honored strictly
    assert bool((o1.memory_rows.norm(dim=-1) <= 1.2 + 1e-5).all().item())
    # Exact zero-shot gate init: gate_weight == L2_norm(mean(L2_norm(h1)))
    h1_n = h1 / h1.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    expected_gw = h1_n.mean(dim=0)
    expected_gw = expected_gw / expected_gw.norm().clamp_min(1e-6)
    assert torch.allclose(o1.gate_weight, expected_gw, atol=1e-5)

    # 2. Batched 3D [B, T_L, D] with attention_mask (padding tokens ignored!)
    hb = torch.randn(2, 12, D)
    hb[0, 7:] = 100.0  # garbage pad tokens
    mask = torch.ones(2, 12, dtype=torch.bool)
    mask[0, 7:] = False
    ob = writer(hb, attention_mask=mask)
    assert ob.memory_rows.shape == (2, R, D)
    assert ob.gate_weight.shape == (2, D)
    assert ob.gate_bias.shape == (2, 1)
    o_unpad = writer(hb[0, :7])
    assert torch.allclose(ob.memory_rows[0], o_unpad.memory_rows, atol=1e-5)
    assert torch.allclose(ob.gate_weight[0], o_unpad.gate_weight, atol=1e-5)

    # 3. HC 3D [T_L, S, D] with is_hc=True matches mean over S
    hhc = torch.randn(9, 4, D)
    ohc = writer(hhc, is_hc=True)
    ohc_ref = writer(hhc.mean(dim=1))
    assert torch.allclose(ohc.memory_rows, ohc_ref.memory_rows, atol=1e-5)
    assert torch.allclose(ohc.gate_weight, ohc_ref.gate_weight, atol=1e-5)

    # 4. Batched HC 4D [B, T_L, S, D]
    hhc4 = torch.randn(2, 7, 4, D)
    ohc4 = writer(hhc4)
    assert ohc4.memory_rows.shape == (2, R, D)
    print("[PASS] test_shapes_hc_and_zeroshot_gate_init")


def test_memory_branch_external_gradient_flow():
    torch.manual_seed(1)
    D = 64
    writer = LessonWriterHead(hidden_dim=D, num_rows=4, latent_dim=64, num_heads=4)
    h = torch.randn(8, D, requires_grad=True)
    out = writer(h)
    ext_grad = torch.randn_like(out.memory_rows)
    out.memory_rows.backward(ext_grad)

    assert h.grad is not None and torch.isfinite(h.grad).all() and h.grad.abs().max() > 0
    for name in (
        "kv_in_proj.weight",
        "mem_queries",
        "cross_attn.in_proj_weight",
        "cross_attn.out_proj.weight",
        "mem_ffn.0.weight",
        "mem_ffn.3.weight",
        "mem_out_proj.weight",
    ):
        param = dict(writer.named_parameters())[name]
        assert param.grad is not None, f"Missing grad for {name}"
        assert bool(torch.isfinite(param.grad).all().item()), f"Non-finite grad for {name}"
        assert float(param.grad.abs().max().item()) > 0.0, f"Zero grad for {name}"
    print("[PASS] test_memory_branch_external_gradient_flow")


def test_zeroshot_gate_mil_metatraining_generalizes_to_unseen_lesson():
    """Meta-train gate head on lessons A/B/C via MIL Max-Pool BCE; test zero-shot on unseen D."""
    torch.manual_seed(7)
    D, W, S = 64, 8, 2
    writer = LessonWriterHead(hidden_dim=D, num_rows=4, latent_dim=64, num_heads=4)
    opt = torch.optim.AdamW(
        [
            {"params": [writer.gate_scale, writer.gate_base_bias], "lr": 0.3, "weight_decay": 0.0},
            {"params": [*writer.gate_out_proj.parameters(), *writer.gate_bias_head.parameters()], "lr": 5e-4, "weight_decay": 1e-1},
        ]
    )

    # 4 orthogonal semantic directions: train on 0, 1, 2; hold out UNSEEN 3!
    dirs = torch.eye(D)[:4]
    filler_basis = torch.eye(D)[8:24]

    def _fill(t: int) -> torch.Tensor:
        return filler_basis[torch.randint(0, filler_basis.shape[0], (t,))] + 0.04 * torch.randn(t, D)

    def _clause(v: torch.Tensor, t: int = 8) -> torch.Tensor:
        return v.unsqueeze(0).repeat(t, 1) + 0.04 * torch.randn(t, D)

    train_data = []
    for idx in range(3):
        v = dirs[idx]
        lesson_h = _clause(v, 10)
        pos_win = [extract_window_features(torch.cat([_fill(4), _clause(v, 8), _fill(6)]), window_size=W, window_stride=S) for _ in range(4)]
        neg_win = [extract_window_features(_fill(16), window_size=W, window_stride=S) for _ in range(4)]
        train_data.append((lesson_h, pos_win, neg_win))

    for _ in range(80):
        opt.zero_grad()
        loss = torch.zeros(())
        for lesson_h, pos_wins, neg_wins in train_data:
            out = writer(lesson_h)
            gw, gb = out.gate_weight, out.gate_bias
            for u in pos_wins:
                peak = (u @ gw + gb).max()
                loss = loss + F.binary_cross_entropy_with_logits(peak, torch.ones(()))
            for u in neg_wins:
                peak = (u @ gw + gb).max()
                loss = loss + F.binary_cross_entropy_with_logits(peak, torch.zeros(()))
        loss = loss / (3 * 8)
        loss.backward()
        opt.step()

    # Evaluate ZERO-SHOT on UNSEEN lesson D (direction 3)!
    with torch.no_grad():
        vd = dirs[3]
        out_d = writer(_clause(vd, 10))
        gw_d, gb_d = out_d.gate_weight, out_d.gate_bias
        p_pos = torch.sigmoid(
            (extract_window_features(torch.cat([_fill(6), _clause(vd, 8), _fill(6)]), window_size=W, window_stride=S) @ gw_d + gb_d).max()
        ).item()
        p_unrel = torch.sigmoid(
            (extract_window_features(_fill(20), window_size=W, window_stride=S) @ gw_d + gb_d).max()
        ).item()
        p_other = torch.sigmoid(
            (extract_window_features(torch.cat([_fill(4), _clause(dirs[0], 8), _fill(6)]), window_size=W, window_stride=S) @ gw_d + gb_d).max()
        ).item()

    assert p_pos > 0.75, f"Unseen lesson D pos prob too low: {p_pos:.3f}"
    assert p_unrel < 0.25 and p_other < 0.25, f"Unseen lesson D false positive: unrel={p_unrel:.3f}, other={p_other:.3f}"
    print(
        f"[PASS] test_zeroshot_gate_mil_metatraining "
        f"(UNSEEN D: pos={p_pos:.3f}, unrel={p_unrel:.3f}, otherA={p_other:.3f}, "
        f"scale={float(writer.gate_scale.detach()):.2f}, bias={float(writer.gate_base_bias.detach()):.2f})"
    )


def test_mint_lesson_hot_add_and_router_nullspace():
    torch.manual_seed(3)
    D, layer_id = 64, 15
    ad = Qwen4QSAMemoryAdapter.for_mi100_qwen4_35b(layer_id=layer_id, kv_dtype="float32")
    writer = LessonWriterHead(hidden_dim=D, num_rows=4, latent_dim=64, num_heads=4, max_row_norm=1.0)

    w_k = torch.randn(ad.num_kv_heads * ad.head_dim, D) * 0.05
    w_v = torch.randn(ad.num_kv_heads * ad.v_head_dim, D) * 0.05
    router_w = torch.randn(8, D)

    # Verify router-nullspace projection reduces router energy cleanly
    lh = torch.randn(10, D)
    spec_raw, _ = writer.mint_lesson("R", lh, layer_id=layer_id)
    spec_proj, _ = writer.mint_lesson("R", lh, layer_id=layer_id, router_weight=router_w, router_nullspace_rank=4, router_proj_strength=1.0)
    e_raw = (spec_raw.keys.squeeze(1) @ router_w.T).norm().item()
    e_proj = (spec_proj.keys.squeeze(1) @ router_w.T).norm().item()
    assert e_proj < e_raw * 0.75, f"Router nullspace projection failed: {e_raw:.3f} -> {e_proj:.3f}"

    # End-to-end mint -> UniversalMemoryServingRuntime.hot_add_lesson with data_ptr() unchanged
    ball = MemoryBall(layer_ids=(layer_id,))
    ball.add_lesson(LessonSpec("A", torch.randn(4, 2, 256), torch.randn(4, 2, 256), layer_id=layer_id))
    ball.consolidate(AnalyticProjectionConsolidator())
    gate = LayerHiddenRelevanceGate(feature_dim=D, pool_mode="window_max", window_size=8, window_stride=2)

    rt = UniversalMemoryServingRuntime(ad, capacity=4, max_rows=32, max_batch_tokens=8, max_request_slots=4)
    rt.load_bundle(MemoryBallBundle.from_components(ball, ad, gate, include_raw_lessons=True))
    st = rt.layers[layer_id]
    ptrs = (st.pool.keys.data_ptr(), st.pool.values.data_ptr(), st.bias_table.table.data_ptr())

    spec_b, entry_b = writer.mint_lesson(
        "B", lh, layer_id=layer_id, gain_active=5.0, adapter=ad, w_k=w_k, w_v=w_v, router_weight=router_w
    )
    rt.hot_add_lesson(spec_b, entry_b)
    assert (st.pool.keys.data_ptr(), st.pool.values.data_ptr(), st.bias_table.table.data_ptr()) == ptrs
    assert "B" in rt.ball.spans and "B" in rt.gate.entries
    assert int(st.pool.lengths[st.ball_slot].item()) == 8
    print(f"[PASS] test_mint_lesson_hot_add_and_router_nullspace (router_e {e_raw:.3f}->{e_proj:.3f}, data_ptr unchanged)")


def test_mint_cli_state_dict_and_latency():
    torch.manual_seed(5)
    D, T_L, R = 2048, 32, 4
    writer = LessonWriterHead(hidden_dim=D, num_rows=R, latent_dim=256, num_heads=8)

    # 1. writer_state_dict round-trip
    sd = writer.writer_state_dict()
    w2 = LessonWriterHead.from_state_dict(sd)
    h = torch.randn(T_L, D)
    o1, o2 = writer(h), w2(h)
    assert torch.equal(o1.memory_rows, o2.memory_rows)
    assert torch.equal(o1.gate_weight, o2.gate_weight)
    assert torch.equal(o1.gate_bias, o2.gate_bias)

    # 2. CPU latency check (< 5 ms at D=2048, T_L=32, num_rows=4; single-thread avoids OpenMP spin inside container)
    writer.eval()
    prev_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        with torch.no_grad():
            for _ in range(10):
                writer(h)
            iters = 50
            t0 = time.perf_counter()
            for _ in range(iters):
                writer(h)
            avg_ms = (time.perf_counter() - t0) * 1e3 / iters
    finally:
        torch.set_num_threads(prev_threads)
    assert avg_ms < 5.0, f"LessonWriterHead CPU latency {avg_ms:.2f} ms >= 5.0 ms"

    # 3. mint_cli.py round-trip: instant -> info -> remove
    small_writer = LessonWriterHead(hidden_dim=64, num_rows=4, latent_dim=64, num_heads=4)
    with tempfile.TemporaryDirectory() as tmp:
        tmp_p = pathlib.Path(tmp)
        w_path = tmp_p / "writer.pt"
        h_path = tmp_p / "rule.pt"
        b_path = tmp_p / "ball.ball.pt"
        torch.save(small_writer.writer_state_dict(), str(w_path))
        torch.save(torch.randn(10, 64), str(h_path))

        def _run_cli(*cli_args: str) -> dict:
            proc = subprocess.run(
                [sys.executable, "-m", "universal_attn_memory.mint_cli", *cli_args],
                cwd=str(PKG_ROOT),
                capture_output=True,
                text=True,
                check=True,
            )
            return json.loads(proc.stdout)

        r_add = _run_cli(
            "--mode", "instant",
            "--writer", str(w_path),
            "--lesson-id", "PB-02",
            "--lesson-hidden", str(h_path),
            "--bundle", str(b_path),
            "--out", str(b_path),
            "--layer-id", "15",
            "--gain-active", "5.0",
        )
        assert r_add["num_lessons"] == 1 and r_add["lessons"][0]["lesson_id"] == "PB-02"

        r_info = _run_cli("--mode", "info", "--bundle", str(b_path))
        assert r_info["num_lessons"] == 1 and r_info["gate_pool_mode"] == "window_max"
        assert r_info["lessons"][0]["gain_active"] == 5.0

        r_rm = _run_cli(
            "--mode", "remove",
            "--bundle", str(b_path),
            "--lesson-id", "PB-02",
            "--out", str(b_path),
        )
        assert r_rm["removed"] is True and r_rm["num_lessons"] == 0

    print(f"[PASS] test_mint_cli_state_dict_and_latency (D={D}, T={T_L}, R={R}, CPU={avg_ms:.2f} ms)")


if __name__ == "__main__":
    test_shapes_hc_and_zeroshot_gate_init()
    test_memory_branch_external_gradient_flow()
    test_zeroshot_gate_mil_metatraining_generalizes_to_unseen_lesson()
    test_mint_lesson_hot_add_and_router_nullspace()
    test_mint_cli_state_dict_and_latency()
    print("\nALL_LESSON_WRITER_CPU_TESTS_PASSED")
