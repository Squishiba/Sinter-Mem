"""100% CPU-only unit tests for LessonCompiler & mint_cli.py --mode compile.

Run inside non-root Docker (--user 1000:1000 --network none, 0 GPU):
  CUDA_VISIBLE_DEVICES="" HIP_VISIBLE_DEVICES="" ROCR_VISIBLE_DEVICES=""
  docker run --rm --network none --user "$(id -u):$(id -g)" \
    -v $(pwd):/uam:ro \
    -e HOME=/tmp -e TRITON_CACHE_DIR=/tmp/triton_cache -e PYTHONDONTWRITEBYTECODE=1 \
    --entrypoint python3 vllm-mi100:pp4-layered-gfx908-20261029 \
    /uam/tests/test_compiler.py
"""

from __future__ import annotations

import json
import pathlib
import subprocess
import sys
import tempfile
import torch

PKG_ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(PKG_ROOT))

from universal_attn_memory import (
    LayerCalibrationResult,
    LayerProbeMetrics,
    LessonCompiler,
    LessonGateEntry,
    LessonSourceRecord,
    LessonSpec,
    LessonWriterHead,
    MemoryBallBundle,
    compute_relative_max_norm,
    load_lesson_sources_jsonl,
    save_lesson_sources_jsonl,
    score_layer_probe,
    select_candidate_layers,
)


def test_jsonl_schema_roundtrip_and_aliases():
    records = [
        LessonSourceRecord(
            lesson_id="PB-01",
            lesson_text="Use exact metric units when reporting bandwidth.",
            applicable_prompts=["Report MI100 bandwidth."],
            near_miss_prompts=["What is bandwidth?"],
            family="formatting",
            gain_active=5.0,
            threshold=0.55,
            metadata={"source": "POOL_v2"},
        )
    ]
    with tempfile.TemporaryDirectory() as tmp:
        p = pathlib.Path(tmp) / "custom_lessons.jsonl"
        save_lesson_sources_jsonl(p, records)
        loaded = load_lesson_sources_jsonl(p)
        assert len(loaded) == 1
        assert loaded[0].lesson_id == "PB-01"
        assert loaded[0].family == "formatting"
        assert loaded[0].metadata == {"source": "POOL_v2"}

        # POOL_v2 alias keys (id, rule, applicable, near_miss, extra meta)
        p2 = pathlib.Path(tmp) / "alias.jsonl"
        p2.write_text(
            json.dumps({
                "id": "HW-01",
                "rule": "Cite HBM2 959 GB/s.",
                "applicable": ["MI100 HBM2?"],
                "near_miss": ["MI300X HBM3?"],
                "tier": "gold",
            }) + "\n",
            encoding="utf-8",
        )
        loaded2 = load_lesson_sources_jsonl(p2)
        assert loaded2[0].lesson_id == "HW-01"
        assert loaded2[0].lesson_text == "Cite HBM2 959 GB/s."
        assert loaded2[0].applicable_prompts == ["MI100 HBM2?"]
        assert loaded2[0].near_miss_prompts == ["MI300X HBM3?"]
        assert loaded2[0].metadata == {"tier": "gold"}
    print("[PASS] test_jsonl_schema_roundtrip_and_aliases")


def test_compile_autoskip_and_duplicate_merge():
    torch.manual_seed(0)
    D, layer_id = 64, 15
    writer = LessonWriterHead(hidden_dim=D, num_rows=4, latent_dim=64, num_heads=4)

    e0 = torch.zeros(D); e0[0] = 1.0
    e1 = torch.zeros(D); e1[1] = 1.0
    hidden_map = {
        "NATIVE_EASY": e1.unsqueeze(0).repeat(8, 1),
        "NEED_A": e0.unsqueeze(0).repeat(8, 1),
        "DUP_A": (e0 + 0.02 * e1).unsqueeze(0).repeat(8, 1),
        "NEED_B": e1.unsqueeze(0).repeat(8, 1),
    }
    off_kl_map = {
        "NATIVE_EASY": 0.4,   # < 2.5 -> skipped_native!
        "NEED_A": 20.9,       # >= 2.5 -> compiled_writer!
        "DUP_A": 18.2,        # near-duplicate of NEED_A (cos >= 0.92) -> merged_duplicate!
        "NEED_B": 14.0,       # orthogonal -> compiled_writer!
    }
    sources = [
        LessonSourceRecord(lid, f"Rule for {lid}", gain_active=5.0)
        for lid in ("NATIVE_EASY", "NEED_A", "DUP_A", "NEED_B")
    ]
    compiler = LessonCompiler(
        layer_id=layer_id, writer=writer, off_kl_threshold=2.5, duplicate_cos_threshold=0.92
    )
    bundle, report = compiler.compile_sources(
        sources,
        get_lesson_hidden=lambda rec: hidden_map[rec.lesson_id],
        measure_off_kl=lambda rec: off_kl_map[rec.lesson_id],
    )

    assert report.compiled_count == 2
    assert report.skipped_native_count == 1
    assert report.merged_duplicate_count == 1
    actions = {d.lesson_id: d.action for d in report.decisions}
    assert actions == {
        "NATIVE_EASY": "skipped_native",
        "NEED_A": "compiled_writer",
        "DUP_A": "merged_duplicate",
        "NEED_B": "compiled_writer",
    }
    dup_dec = next(d for d in report.decisions if d.lesson_id == "DUP_A")
    assert dup_dec.duplicate_of == "NEED_A" and dup_dec.duplicate_cos >= 0.92
    # Row count must be 8 (NEED_A=4 + NEED_B=4), NOT 12!
    assert bundle.consolidated_by_layer[layer_id][0].shape[0] == 8
    assert set(bundle.spans.keys()) == {"NEED_A", "NEED_B"}
    assert bundle.raw_lessons is not None and bundle.raw_lessons["NEED_A"].metadata["merged_from"] == "DUP_A"
    print(f"[PASS] test_compile_autoskip_and_duplicate_merge (dup_cos={dup_dec.duplicate_cos:.4f}, rows=8)")


def test_fallback_mint_and_incremental_admit():
    torch.manual_seed(1)
    D, layer_id = 32, 7
    dirs = torch.eye(D)

    def _fallback(rec: LessonSourceRecord):
        idx = int(rec.metadata["dir_idx"])
        k = torch.randn(3, 1, D)
        v = torch.randn(3, 1, D)
        spec = LessonSpec(rec.lesson_id, k, v, layer_id=layer_id, metadata=dict(rec.metadata))
        entry = LessonGateEntry(rec.lesson_id, dirs[idx].clone(), bias=-1.0, threshold=0.55, gain_active=rec.gain_active, layer_id=layer_id)
        return spec, entry

    compiler = LessonCompiler(layer_id=layer_id, writer=None, off_kl_threshold=2.5, duplicate_cos_threshold=0.92)
    bundle, report = compiler.compile_sources(
        [LessonSourceRecord("F0", "Fallback rule 0", metadata={"dir_idx": 0})],
        fallback_mint=_fallback,
    )
    assert report.compiled_count == 1 and report.decisions[0].action == "compiled_fallback"

    # Incremental admit_candidate: skip native
    bundle, dec_skip = compiler.admit_candidate(
        LessonSourceRecord("F_EASY", "Already known", metadata={"dir_idx": 1}),
        bundle,
        measure_off_kl=lambda _: 0.8,
        fallback_mint=_fallback,
    )
    assert dec_skip.action == "skipped_native" and set(bundle.spans.keys()) == {"F0"}

    # Incremental admit_candidate: add orthogonal F1
    bundle, dec_add = compiler.admit_candidate(
        LessonSourceRecord("F1", "New rule 1", metadata={"dir_idx": 1}),
        bundle,
        measure_off_kl=lambda _: 12.5,
        fallback_mint=_fallback,
    )
    assert dec_add.action == "compiled_fallback" and set(bundle.spans.keys()) == {"F0", "F1"}

    # Save/load round-trip
    with tempfile.TemporaryDirectory() as tmp:
        p = pathlib.Path(tmp) / "fallback.ball.pt"
        bundle.save(p)
        reloaded = MemoryBallBundle.load(p)
        assert set(reloaded.spans.keys()) == {"F0", "F1"}
        assert reloaded.consolidated_by_layer[layer_id][0].shape[0] == 6
    print("[PASS] test_fallback_mint_and_incremental_admit")


def test_mint_cli_compile_mode():
    torch.manual_seed(2)
    D = 64
    writer = LessonWriterHead(hidden_dim=D, num_rows=4, latent_dim=64, num_heads=4)
    e0 = torch.zeros(D); e0[0] = 1.0
    e1 = torch.zeros(D); e1[1] = 1.0

    with tempfile.TemporaryDirectory() as tmp:
        tmp_p = pathlib.Path(tmp)
        w_path = tmp_p / "writer.pt"
        src_path = tmp_p / "lessons.jsonl"
        h_dir = tmp_p / "hidden"
        h_dir.mkdir()
        kl_path = tmp_p / "off_kl.json"
        out_path = tmp_p / "model.ball.pt"

        torch.save(writer.writer_state_dict(), str(w_path))
        torch.save(e0.unsqueeze(0).repeat(8, 1), str(h_dir / "L_A.pt"))
        torch.save((e0 + 0.01 * e1).unsqueeze(0).repeat(8, 1), str(h_dir / "L_DUP.pt"))
        torch.save(e1.unsqueeze(0).repeat(8, 1), str(h_dir / "L_EASY.pt"))
        torch.save(e1.unsqueeze(0).repeat(8, 1), str(h_dir / "L_B.pt"))
        kl_path.write_text(json.dumps({"L_A": 15.0, "L_DUP": 12.0, "L_EASY": 0.5, "L_B": 9.0}), encoding="utf-8")
        save_lesson_sources_jsonl(
            src_path,
            [
                LessonSourceRecord("L_EASY", "Easy native rule"),
                LessonSourceRecord("L_A", "Rule A"),
                LessonSourceRecord("L_DUP", "Rule A duplicate"),
                LessonSourceRecord("L_B", "Rule B"),
            ],
        )

        proc = subprocess.run(
            [
                sys.executable, "-m", "universal_attn_memory.mint_cli",
                "--mode", "compile",
                "--sources", str(src_path),
                "--hidden-dir", str(h_dir),
                "--writer", str(w_path),
                "--off-kl-json", str(kl_path),
                "--out", str(out_path),
                "--layer-id", "15",
            ],
            cwd=str(PKG_ROOT),
            capture_output=True,
            text=True,
            check=True,
        )
        res = json.loads(proc.stdout)
        assert res["mode"] == "compile"
        assert res["report"]["compiled_count"] == 2
        assert res["report"]["skipped_native_count"] == 1
        assert res["report"]["merged_duplicate_count"] == 1
        assert res["num_lessons"] == 2 and out_path.exists()
    print("[PASS] test_mint_cli_compile_mode")


def test_relative_norm_candidate_layers_and_calibration():
    # 1. Relative max norm scaling & clamp
    h_small = torch.ones(8, 16)  # norm = 4.0
    h_big = torch.ones(8, 16) * 5.0  # norm = 20.0
    rec_s, med_s = compute_relative_max_norm(h_small, norm_multiplier=1.5)
    rec_b, med_b = compute_relative_max_norm(h_big, norm_multiplier=1.5)
    assert abs(med_s - 4.0) < 1e-5 and abs(rec_s - 6.0) < 1e-5
    assert abs(med_b - 20.0) < 1e-5 and abs(rec_b - 30.0) < 1e-5
    # Clamping bounds
    assert compute_relative_max_norm(torch.zeros(4, 8), min_norm=1.5)[0] == 1.5
    assert compute_relative_max_norm(torch.ones(4, 8) * 100.0, max_cap=64.0)[0] == 64.0

    # 2. Candidate layer selection: dense, Qwen4 hybrid (3:1), Gemma interleaved (5:1)
    dense = select_candidate_layers(28, num_candidates=5)
    assert len(dense) == 5 and dense == sorted(set(dense))

    qwen_types = ["linear_attention", "linear_attention", "linear_attention", "full_attention"] * 10
    qwen_cands = select_candidate_layers(40, layer_types=qwen_types, num_candidates=5)
    assert all(qwen_types[i] == "full_attention" for i in qwen_cands)

    gemma_types = ["sliding_attention"] * 5 + ["full_attention"]
    gemma_full = gemma_types * 6  # 36 layers, global every 6th (5,11,17,23,29,35)
    gemma_cands = select_candidate_layers(36, layer_types=gemma_full, num_candidates=4)
    assert len(gemma_cands) == 4 and all(gemma_full[i] == "full_attention" for i in gemma_cands)

    # 3. Blowup penalty rejects over-dosed early layer in favor of clean KL-dropping layer
    compiler = LessonCompiler(layer_id=0)
    def _mock_probe(lid: int) -> LayerProbeMetrics:
        if lid == 2:
            off_kl, opt_kl, tpr, fpr = 25.0, 89.0, 0.9, 0.1  # over-dosed blowup!
        elif lid == 14:
            off_kl, opt_kl, tpr, fpr = 25.0, 4.0, 0.95, 0.05  # clean drop winner!
        else:
            off_kl, opt_kl, tpr, fpr = 25.0, 18.0, 0.7, 0.2
        drop, pen, sc = score_layer_probe(off_kl, opt_kl, tpr, fpr)
        return LayerProbeMetrics(
            layer_id=lid, depth_pct=lid / 27.0, median_hidden_norm=10.0,
            recommended_max_norm=15.0, off_kl=off_kl, opt_kl=opt_kl,
            kl_drop=drop, kl_blowup_penalty=pen, gate_tpr=tpr, gate_fpr=fpr,
            composite_score=sc,
        )

    res = compiler.calibrate_layer([2, 14, 24], _mock_probe, num_layers=28, model_hint="llama-3.2-3b")
    assert res.best_layer_id == 14
    assert res.probes[0].kl_blowup_penalty > 0.0
    # Round-trip serialization
    res2 = LayerCalibrationResult.from_dict(res.to_dict())
    assert res2.best_layer_id == 14 and len(res2.probes) == 3
    print(f"[PASS] test_relative_norm_candidate_layers_and_calibration (qwen={qwen_cands}, gemma={gemma_cands}, best=L{res.best_layer_id})")


if __name__ == "__main__":
    test_jsonl_schema_roundtrip_and_aliases()
    test_compile_autoskip_and_duplicate_merge()
    test_fallback_mint_and_incremental_admit()
    test_mint_cli_compile_mode()
    test_relative_norm_candidate_layers_and_calibration()
    print("\nALL_COMPILER_CPU_TESTS_PASSED")
