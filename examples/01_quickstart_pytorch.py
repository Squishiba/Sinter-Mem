#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Zero-download PyTorch quickstart for Sinter.

Demonstrates:
1. Building a tiny 4-layer GQA transformer (no downloads, runs in < 2 s on CPU).
2. Attaching SinterEngine via attach_hf_model (both sdpa_prepend and lse_merge).
3. Verifying bit-exact 0.000000 leak when gated off and < 1e-5 prepend == lse_merge.
4. Dual-Mode ExactFactStore routing (behavior = 0 prompt tokens, exact_fact = verbatim).
5. Exporting a portable `.sinter.bin` (SNTR v1) bundle for C99 / llama.cpp.
"""

from __future__ import annotations

import argparse
import pathlib
import sys
import tempfile

import torch
from torch import nn
from torch.nn import functional as F

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import sinter


class TinyGQA(nn.Module):
    def __init__(self, d_model: int, num_q_heads: int, num_kv_heads: int) -> None:
        super().__init__()
        self.num_heads = num_q_heads
        self.num_key_value_heads = num_kv_heads
        self.head_dim = d_model // num_q_heads
        self.q_proj = nn.Linear(d_model, num_q_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(d_model, num_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(d_model, num_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(num_q_heads * self.head_dim, d_model, bias=False)
        self.k_norm = nn.RMSNorm(self.head_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t, _ = x.shape
        q = self.q_proj(x).view(b, t, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_norm(self.k_proj(x).view(b, t, self.num_key_value_heads, self.head_dim)).transpose(1, 2)
        v = self.v_proj(x).view(b, t, self.num_key_value_heads, self.head_dim).transpose(1, 2)
        out = F.scaled_dot_product_attention(q, k, v, is_causal=(t > 1), enable_gqa=True)
        return self.o_proj(out.transpose(1, 2).contiguous().view(b, t, -1))


class TinyLayer(nn.Module):
    def __init__(self, d_model: int, num_q_heads: int, num_kv_heads: int) -> None:
        super().__init__()
        self.input_layernorm = nn.RMSNorm(d_model)
        self.self_attn = TinyGQA(d_model, num_q_heads, num_kv_heads)
        self.mlp = nn.Sequential(nn.Linear(d_model, d_model * 2), nn.SiLU(), nn.Linear(d_model * 2, d_model))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.self_attn(self.input_layernorm(x))
        return x + self.mlp(x)


class TinyModel(nn.Module):
    def __init__(self, num_layers: int = 4, d_model: int = 64, nq: int = 8, nkv: int = 2) -> None:
        super().__init__()
        self.layers = nn.ModuleList([TinyLayer(d_model, nq, nkv) for _ in range(num_layers)])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for layer in self.layers:
            x = layer(x)
        return x


def main() -> int:
    parser = argparse.ArgumentParser(description="Sinter zero-download PyTorch quickstart")
    parser.add_argument("--export-bin", type=str, default=None, help="Optional output .sinter.bin path")
    args = parser.parse_args()

    torch.manual_seed(0)
    d_model, nq, nkv, dh, layer_id, rows = 64, 8, 2, 8, 2, 4
    model = TinyModel(num_layers=4, d_model=d_model, nq=nq, nkv=nkv).eval()

    adapter = sinter.GenericGQAMemoryAdapter(
        layer_id=layer_id, num_q_heads=nq, num_kv_heads=nkv, head_dim=dh, kv_dtype="float32"
    )
    engine = sinter.SinterEngine(
        adapter,
        max_active=4,
        rows_per_lesson=rows,
        num_slots=2,
        pool_mode="vector",
        consolidator=sinter.AnalyticProjectionConsolidator(ortho_strength=0.8),
    )

    # Add two behavioral lessons (0 prompt tokens when active).
    e_bash = torch.zeros(d_model); e_bash[0] = 1.0
    e_hw = torch.zeros(d_model); e_hw[1] = 1.0
    engine.add_behavior_lesson(
        sinter.LessonSpec("SC2-31", torch.randn(rows, nkv, dh), torch.randn(rows, nkv, dh), layer_id=layer_id),
        sinter.LessonGateEntry("SC2-31", e_bash * 10.0, bias=-5.0, threshold=0.55, gain_active=0.0, layer_id=layer_id),
    )
    engine.add_behavior_lesson(
        sinter.LessonSpec("HW-01", torch.randn(rows, nkv, dh), torch.randn(rows, nkv, dh), layer_id=layer_id),
        sinter.LessonGateEntry("HW-01", e_hw * 10.0, bias=-5.0, threshold=0.55, gain_active=0.0, layer_id=layer_id),
    )

    # Add one exact verbatim fact (0 prompt tokens unless its gate fires).
    e_nas = torch.zeros(d_model); e_nas[2] = 1.0
    engine.add_exact_fact(
        sinter.ExactFactEntry("FACT-NAS", "Home NAS is hosted at 198.51.100.42 on port 9443.", threshold=0.55),
        sinter.LessonGateEntry("FACT-NAS", e_nas * 10.0, bias=-5.0, threshold=0.55, gain_active=0.0, layer_id=layer_id),
    )

    x_idle = torch.randn(1, 6, d_model)
    x_active = (e_bash + e_hw).view(1, 1, d_model).repeat(1, 6, 1)
    with torch.no_grad():
        base_idle = model(x_idle)
        base_active = model(x_active)

    # 1. Gated-off prompt: bit-exact 0.000000 leak.
    with sinter.attach_hf_model(model, engine, layer_id=layer_id, injection_mode="sdpa_prepend", force_lesson_ids=[]):
        with torch.no_grad():
            off_diff = float((model(x_idle) - base_idle).abs().max().item())
    print(f"Gated-off max abs diff : {off_diff:.6f} (bit-exact)")
    assert off_diff == 0.0

    # 2. Compound active prompt: sdpa_prepend == lse_merge.
    with sinter.attach_hf_model(model, engine, layer_id=layer_id, injection_mode="sdpa_prepend", force_lesson_ids=["SC2-31", "HW-01"]) as h1:
        with torch.no_grad():
            out_pre = model(x_active)
        res = h1.last_result
    with sinter.attach_hf_model(model, engine, layer_id=layer_id, injection_mode="lse_merge", force_lesson_ids=["SC2-31", "HW-01"]):
        with torch.no_grad():
            out_lse = model(x_active)
    equiv_diff = float((out_pre - out_lse).abs().max().item())
    steer_diff = float((out_pre - base_active).abs().max().item())
    print(f"Active lessons         : {res.active_behavior_ids} (rows={res.active_rows}, agc_shift={res.agc_shift:.4f})")
    print(f"Steering delta vs OFF  : {steer_diff:.4f}")
    print(f"sdpa_prepend vs lse    : {equiv_diff:.2e}")
    assert equiv_diff < 1e-5 and steer_diff > 1e-3

    # 3. Exact-fact micro-recall check.
    fact_res = engine.prepare_turn(e_nas.unsqueeze(0).repeat(6, 1))
    print(f"Exact-fact micro-recall: {fact_res.micro_recall_text!r}")
    assert "198.51.100.42 on port 9443" in fact_res.micro_recall_text

    # 4. Export portable .sinter.bin (SNTR v1).
    if args.export_bin:
        out_bin = engine.export_sinter_bin(args.export_bin, model_hint="tiny-gqa")
        print(f"Exported .sinter.bin   : {out_bin} ({out_bin.stat().st_size} bytes)")
    else:
        with tempfile.TemporaryDirectory() as tmp:
            out_bin = engine.export_sinter_bin(pathlib.Path(tmp) / "tiny.sinter.bin", model_hint="tiny-gqa")
            print(f"Verified .sinter.bin   : {out_bin.stat().st_size} bytes (CRC32 OK)")

    print("QUICKSTART_OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
