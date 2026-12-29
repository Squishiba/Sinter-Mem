#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Stage 3.5 — End-to-End GPU Validation of ContinuousSinterSession.

Validates the production ``ContinuousSinterSession`` module on the MI100 using
frozen ``SinterDualCodec v1`` + ``Llama-3.2-3B-Instruct`` + ``Ministral-3-3B-Instruct``:
  1. 100-QA Adaptive Margin Gating benchmark on BOTH architectures (verifying
     clean implicit-system-block stripping on Llama-3.2 + zero cross-entity bleed).
  2. Multi-turn Gradual-Fade & Rolling-Window Graduation test: chat past
     ``recent_window_turns=2`` so Turn 1 graduates smoothly into ``M_theta``,
     simulate 30 turns passing (watching heat smoothly fade), then ask about
     Turn 1 and verify exact recall + instant reconsolidation/reheating!
  3. Live Supersession -> Atomic SHA-256 Save -> Reopen -> Hot-Swap
     (``Llama-3.2`` -> ``Ministral-3``) -> Rollback test!
"""

from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
import shutil
import time
from typing import Any

import torch

from experiments.stage0_5_harden_z1 import (
    SYS_CONCISE,
    _answer_match,
    _load_model_and_tok,
    load_clean_corpus,
)
from universal_attn_memory import (
    ContinuousSessionConfig,
    ContinuousSinterSession,
    PadConfig,
    SinterDualCodecEmbedder,
)


def run_benchmark_on_host(
    tag: str,
    model_path: str,
    pad_dir: Path,
    encoder: SinterDualCodecEmbedder,
    test_facts: list[dict[str, Any]],
    device: str,
) -> dict[str, Any]:
    print(f"\n=== Stage 3.5 ContinuousSinterSession Benchmark: {tag} ===", flush=True)
    sess = ContinuousSinterSession.open(
        pad_dir,
        encoder=encoder,
        session_config=ContinuousSessionConfig(
            system_prompt=SYS_CONCISE,
            memory_prefix="Remember this fact:",
            recent_window_turns=0,
            graduate_old_turns=False,
            recall_top_k=3,
            recall_min_cos=0.35,
            recall_margin=0.06,
            recall_min_secondary_cos=0.55,
            use_heat_weighting=False,  # Pure semantic parity eval across all 100 QAs
            max_new_tokens=28,
        ),
        device="cpu",
    )
    model, tok = _load_model_and_tok(model_path, device=device)
    rep = sess.attach_host(model, tok, host_name=tag, device=device, warmup=True)
    print(
        f"  [{tag}] Cold mount warmup: {rep.snapshots_captured}/{rep.anchors_total} snaps in {rep.warmup_s:.2f}s "
        f"({rep.ms_per_snapshot:.1f} ms/mem, family={rep.delimiters_family})",
        flush=True,
    )

    yn_h = yn_t = op_h = op_t = route_hit = 0
    multi_snap_count = 0
    samples = []
    for fobj in test_facts:
        fid = fobj["fact_id"]
        for qa in fobj["qas"]:
            res = sess.chat(qa["q"], advance_clock=False, record_turn=False, reheat=True)
            if res.snapshots_stacked > 1:
                multi_snap_count += 1
            if any(a["meta"].get("fact_id") == fid for a in res.recalled_anchors):
                route_hit += 1
            hit = _answer_match(qa["a"], res.reply, qa["is_yn"])
            if qa["is_yn"]:
                yn_t += 1
                yn_h += int(hit)
            else:
                op_t += 1
                op_h += int(hit)
            if len(samples) < 6:
                samples.append(
                    {
                        "q": qa["q"],
                        "gold": qa["a"],
                        "reply": res.reply[:100],
                        "snaps": res.snapshots_stacked,
                        "hit": hit,
                    }
                )

    tot = yn_t + op_t
    print(
        f"  [{tag} Adaptive-Margin] Route={route_hit}/{tot} | MultiSnap={multi_snap_count}/{tot} | "
        f"YN={yn_h}/{yn_t} | Open={op_h}/{op_t} | TOTAL={yn_h + op_h}/{tot}",
        flush=True,
    )
    sess.detach_host()
    del model, tok
    gc.collect()
    torch.cuda.empty_cache()
    return {
        "tag": tag,
        "warmup": rep.to_dict(),
        "route_recall": f"{route_hit}/{tot}",
        "multi_snap_queries": multi_snap_count,
        "yn": f"{yn_h}/{yn_t}",
        "open": f"{op_h}/{op_t}",
        "total": f"{yn_h + op_h}/{tot}",
        "samples": samples,
    }


def run_continuous_lifecycle_e2e(
    model_a_path: str,
    model_b_path: str,
    encoder: SinterDualCodecEmbedder,
    work_dir: Path,
    device: str,
) -> dict[str, Any]:
    print("\n=== Stage 3.5 Live Multi-Turn Graduation + Fade/Reheat + Supersession + Hot-Swap + Rollback ===", flush=True)
    if work_dir.exists():
        shutil.rmtree(work_dir)

    sess = ContinuousSinterSession.open(
        work_dir,
        encoder=encoder,
        pad_config=PadConfig(num_slots=encoder.num_slots, canonical_dim=encoder.dim, max_banks=32, bank_heat_decay=0.96),
        session_config=ContinuousSessionConfig(
            system_prompt=SYS_CONCISE,
            recent_window_turns=2,
            graduate_old_turns=True,
            recall_top_k=2,
            recall_min_cos=0.35,
            recall_margin=0.06,
            recall_min_secondary_cos=0.55,
            use_heat_weighting=True,
            max_new_tokens=36,
        ),
        device="cpu",
    )

    # Start lived session on Llama-3.2-3B
    model_a, tok_a = _load_model_and_tok(model_a_path, device=device)
    rep_a = sess.attach_host(model_a, tok_a, host_name="Llama-3.2-3B", device=device)
    sess.remember("Project Aurora runs its telemetry gateway on port 8742.", pinned=False)
    sess.remember("Kira Novak is allergic to peanuts.")
    sess.remember("User prefers terse bullet-free answers.", pinned=True)

    # Have 3 turns so Turn 1 smoothly graduates out of the 2-turn rolling window into M_theta!
    t1 = sess.chat("Note that our staging Redis cluster password codename is SILVER-PINE.")
    t2 = sess.chat("We scheduled the maintenance window for Sunday at 04:00 UTC.")
    t3 = sess.chat("Confirm that we are ready for next week.")
    grad_id = t3.graduated_turn["anchor_id"] if t3.graduated_turn else None
    print(f"  [Llama-3.2] Turn 3 graduated Turn 1 -> {grad_id}: {t3.graduated_turn}", flush=True)

    # Supersede Kira's allergy + save clean SHA-256 checkpoint v1
    sess.supersede("Kira Novak is allergic to peanuts.", "Kira Novak is allergic to shellfish, not peanuts.")
    snap_v1 = sess.save_checkpoint(tag="lived_on_llama")

    # Simulate 30 turns passing -> watch heat fade smoothly (except pinned!)
    st_faded = sess.simulate_turns_passing(30)
    mems_faded = {m["anchor_id"]: m for m in sess.list_memories()}
    grad_heat_faded = mems_faded[grad_id]["heat"] if grad_id in mems_faded else -1.0
    print(f"  [Fade +30 turns] mean_heat={st_faded['mean_anchor_heat']:.3f}, grad_turn_heat={grad_heat_faded:.3f}", flush=True)

    # Save faded state as v2, close Llama completely, reopen on Ministral-3-3B (hot-swap across architectures!)
    snap_v2 = sess.save_checkpoint(tag="after_30_turn_fade")
    sess.detach_host()
    del model_a, tok_a
    gc.collect()
    torch.cuda.empty_cache()

    reopened = ContinuousSinterSession.open(
        work_dir,
        encoder=encoder,
        session_config=sess.cfg,
        device="cpu",
    )
    model_b, tok_b = _load_model_and_tok(model_b_path, device=device)
    rep_b = reopened.attach_host(model_b, tok_b, host_name="Ministral-3-3B", device=device)
    print(
        f"  [Hot-Swap -> Ministral-3-3B] Warmed {rep_b.snapshots_captured} snapshots in {rep_b.warmup_s:.2f}s!",
        flush=True,
    )

    # Ask Ministral about the faded graduated Turn 1 (SILVER-PINE), superseded Kira allergy, and Aurora port!
    q_grad = reopened.chat("What is our staging Redis cluster password codename?")
    q_sup = reopened.chat("Is Kira Novak allergic to shellfish?")
    q_port = reopened.chat("Which port does Project Aurora run its telemetry gateway on?")
    mems_reheated = {m["anchor_id"]: m for m in reopened.list_memories()}
    grad_heat_reheated = mems_reheated[grad_id]["heat"] if grad_id in mems_reheated else -1.0

    # Poison memory -> verify SHA-256 rollback restores clean v2!
    reopened.remember("Project Aurora telemetry gateway moved to port 9999.", supersede_cos=0.70)
    rb_rec = reopened.rollback(version=snap_v2.version, warmup_host=True)
    q_after_rb = reopened.chat("Which port does Project Aurora run its telemetry gateway on?")

    reopened.detach_host()
    del model_b, tok_b
    gc.collect()
    torch.cuda.empty_cache()

    out = {
        "llama_attach": rep_a.to_dict(),
        "ministral_hotswap": rep_b.to_dict(),
        "graduated_turn_1": t3.graduated_turn,
        "grad_heat_after_30_turns": round(grad_heat_faded, 4),
        "grad_heat_after_recall_reheat": round(grad_heat_reheated, 4),
        "q_graduated_turn": {
            "reply": q_grad.reply,
            "hit_silver_pine": "silver-pine" in q_grad.reply.lower(),
            "snaps": q_grad.snapshots_stacked,
        },
        "q_superseded_allergy": {
            "reply": q_sup.reply,
            "hit_yes_shellfish": _answer_match("yes", q_sup.reply, True) and "shellfish" in q_sup.reply.lower(),
            "snaps": q_sup.snapshots_stacked,
        },
        "q_aurora_port": {
            "reply": q_port.reply,
            "hit_8742": "8742" in q_port.reply,
            "snaps": q_port.snapshots_stacked,
        },
        "rollback_version": rb_rec.version,
        "q_after_rollback": {
            "reply": q_after_rb.reply,
            "hit_8742_restored": "8742" in q_after_rb.reply and "9999" not in q_after_rb.reply,
        },
    }
    print(f"  [Lifecycle Results] {json.dumps(out, indent=2)}", flush=True)
    return out


def main() -> None:
    p = argparse.ArgumentParser(description="Stage 3.5: End-to-End GPU Validation of ContinuousSinterSession")
    p.add_argument("--model-a", default="/models/Llama-3.2-3B-Instruct")
    p.add_argument("--model-b", default="/models/Ministral-3-3B-Instruct-2512-BF16")
    p.add_argument(
        "--backbone",
        default="/root/.cache/huggingface/hub/models--BAAI--bge-large-en-v1.5/snapshots/d4aa6901d3a41ba39fb536a557fa166f842b0e09",
    )
    p.add_argument("--corpus-root", default="/llm_experimence")
    p.add_argument("--out-dir", default="/out")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    t0 = time.time()
    out_dir = Path(args.out_dir)
    _, test_facts, _ = load_clean_corpus(args.corpus_root, num_test_people=10, seed=args.seed)

    encoder = SinterDualCodecEmbedder.from_checkpoint(
        args.backbone,
        out_dir / "snapshots_sinter_codec",
        device=args.device,
    )

    # 1. Build a fresh ContinuousSinterSession pad with the 50 unseen facts & save atomically
    bench_pad_dir = out_dir / "stage35_bench_pad"
    if bench_pad_dir.exists():
        shutil.rmtree(bench_pad_dir)
    seed_sess = ContinuousSinterSession.open(bench_pad_dir, encoder=encoder, device="cpu")
    for fobj in test_facts:
        seed_sess.remember(fobj["fact"], meta={"fact_id": fobj["fact_id"]}, advance_turn=True)
    seed_sess.save_checkpoint(tag="unseen_50facts")

    # 2. Benchmark BOTH Llama-3.2-3B AND Ministral-3-3B using the production ContinuousSinterSession
    res_llama = run_benchmark_on_host("Llama-3.2-3B", args.model_a, bench_pad_dir, encoder, test_facts, args.device)
    res_ministral = run_benchmark_on_host("Ministral-3-3B", args.model_b, bench_pad_dir, encoder, test_facts, args.device)

    # 3. Full live continuous lifecycle test (graduation, 30-turn fade, reheat, supersession, hot-swap, rollback)
    lifecycle = run_continuous_lifecycle_e2e(
        args.model_a,
        args.model_b,
        encoder,
        out_dir / "stage35_lifecycle_pad",
        args.device,
    )

    payload = {
        "benchmark": {"llama32": res_llama, "ministral3": res_ministral},
        "lifecycle": lifecycle,
        "elapsed_s": round(time.time() - t0, 1),
    }
    out_path = out_dir / "stage35_continuous_session_e2e_results.json"
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\n=== Stage 3.5 E2E COMPLETE in {payload['elapsed_s']}s -> {out_path} ===", flush=True)


if __name__ == "__main__":
    main()
