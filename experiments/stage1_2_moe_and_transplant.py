#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Stage 1 & Stage 2 — Persistent Sparse MoE Weight-Pad (M_theta) & Live Mind Transplant.

Stage 1 (Physics of M_theta inside canonical space Z1):
  1. Monolithic Dense (1 bank) vs. Sparse MoE Banks (organic spawning, up to 64 banks)
     across N = 10 -> 50 -> 100 -> 200 real lived facts (recall cos, latency, idle gate).
  2. Smooth gradual decay over 60 idle turns + reconsolidation/reheating on recall.
  3. Supersession ("switched from X to Y") inside M_theta weights.
  4. SHA-256 versioned snapshot + poison + atomic rollback verification.

Stage 2 (The Live Mind Transplant: Llama-3.2-3B -> M_theta -> Ministral-3-3B):
  1. Loads pre-calibrated Stage 0.5 USB-C bridges for Llama-3.2 and Ministral-3.
  2. Model A (Llama-3.2) lives through 10 strictly UNSEEN people (50 facts), writing
     ONLY via Model A's internal Peak-1 -> Bridge_In_A -> M_theta weights.
  3. Freezes M_theta, saves an immutable SHA-256 snapshot, unplugs from Model A,
     and plugs the EXACT same weights into Model B (Ministral-3, which never saw
     any of those 10 people!).
  4. Model B queries M_theta using Model B's own internal Bridge_In_B(question) and
     decodes M_theta's recalled latent slots via Model B's 3-layer Sinter bridge!
  5. Evaluates:
       - MINISTRAL_OFF (amnesia baseline)
       - TRANSPLANT_SHUFFLE_CTRL (wrong-query control)
       - TRANSPLANT_PURE_WEIGHTS (100% neural weights, ZERO text passed!)
       - TRANSPLANT_DUAL_MODE (M_theta weights + Sinter ExactAnchorSidecar)
       - CROSS-MODEL SUPERSESSION (Model A learns X -> supersedes with Y -> Model B queried!)
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import time
from typing import Any

import torch
from torch.nn import functional as F

from experiments.stage0_5_harden_z1 import (
    SYS_CONCISE,
    _answer_match,
    _extract_logits,
    _load_model_and_tok,
    compute_z1_slots,
    encode_chat_ids,
    load_clean_corpus,
)
from universal_attn_memory.canonical_bridge import (
    CanonicalSpec,
    HostBridgeIn,
    MultiLayerDifferentiableSinterInjector,
    MultiLayerHostBridgeOut,
    VersionedPadCheckpointStore,
    capture_layer_hidden,
)
from universal_attn_memory.moe_weight_pad import PadConfig, PersistentMoEWeightPad


def _load_stage05_bridge(
    snap_dir: Path,
    tag_substr: str,
    host_dim: int,
    device: str,
) -> tuple[dict[str, Any], HostBridgeIn, MultiLayerHostBridgeOut]:
    store = VersionedPadCheckpointStore(snap_dir)
    snaps = store.list_snapshots()
    match = [s for s in snaps if tag_substr in s.tag]
    if not match:
        raise FileNotFoundError(f"No snapshot matching {tag_substr!r} in {snap_dir}: {[s.tag for s in snaps]}")
    _, payload = store.load_snapshot(match[-1].version, map_location="cpu", verify_sha256=True)
    spec = CanonicalSpec(**payload["spec"])
    lat = int(payload.get("latent_dim", 512))
    rows_per_layer = int(payload.get("rows_per_layer", 8))

    b_in = HostBridgeIn(
        host_dim=host_dim,
        canonical_dim=spec.canonical_dim,
        num_slots=spec.num_slots,
        latent_dim=lat,
        num_heads=8,
        num_layers=2,
        dropout=0.0,
    )
    b_in.load_state_dict(payload["bridge_in"])
    b_in.to(device).eval()

    b_out = MultiLayerHostBridgeOut(
        canonical_dim=spec.canonical_dim,
        host_dim=host_dim,
        layer_ids=payload["layer_inj_ids"],
        max_row_norms=payload["max_row_norms"],
        rows_per_layer=rows_per_layer,
        latent_dim=lat,
        num_heads=8,
        num_layers=2,
        dropout=0.0,
    )
    b_out.load_state_dict(payload["bridge_out"])
    b_out.to(device).eval()
    return payload, b_in, b_out


def run_stage1_physics(
    z1_facts: dict[str, torch.Tensor],
    fact_ids: list[str],
    out_dir: Path,
    run_tag: str,
    device: str,
) -> dict[str, Any]:
    """Run Stage 1 quantitative physics benchmarks on PersistentMoEWeightPad."""
    print("\n================ STAGE 1: MoE WEIGHT-PAD PHYSICS ================", flush=True)
    sample_z = z1_facts[fact_ids[0]]
    s_slots, d_z = int(sample_z.shape[0]), int(sample_z.shape[1])

    # 1. Scaling curve: Monolithic Dense (max_banks=1) vs Sparse MoE (max_banks=64)
    scaling_results: dict[str, list[dict[str, Any]]] = {"dense_1bank": [], "sparse_moe": []}
    for n_ep in (10, 50, 100, 200):
        sub_ids = fact_ids[: min(n_ep, len(fact_ids))]
        for mode_name, max_b, hidden_d in (
            ("dense_1bank", 1, 256),
            ("sparse_moe", 64, 256),
        ):
            cfg = PadConfig(
                num_slots=s_slots,
                canonical_dim=d_z,
                max_banks=max_b,
                bank_hidden_dim=hidden_d,
                top_k_banks=2,
                spawn_cos_threshold=0.68,
                fast_decay=0.95,
                bank_weight_decay=0.999,
            )
            pad = PersistentMoEWeightPad(cfg).to(device)
            t_w0 = time.perf_counter()
            for fid in sub_ids:
                z = z1_facts[fid].to(device)
                pad.write(z[0], z, advance_turn=True)
            write_ms = 1000.0 * (time.perf_counter() - t_w0) / max(len(sub_ids), 1)

            t_r0 = time.perf_counter()
            cos_list = []
            for fid in sub_ids:
                z = z1_facts[fid].to(device)
                res = pad.read(z[0], reheat=False)
                cos = float((res.z_slots * z).sum(dim=-1).mean().item())
                cos_list.append(cos)
            read_ms = 1000.0 * (time.perf_counter() - t_r0) / max(len(sub_ids), 1)

            # Check average availability on unrelated orthogonal key
            g = torch.Generator(device="cpu").manual_seed(99)
            rand_k = F.normalize(torch.randn(d_z, generator=g), p=2, dim=-1).to(device)
            idle_res = pad.read(rand_k, reheat=False)

            rec = {
                "N": len(sub_ids),
                "num_banks": pad.num_banks,
                "mean_recall_cos": round(sum(cos_list) / max(len(cos_list), 1), 4),
                "min_recall_cos": round(min(cos_list), 4),
                "write_ms": round(write_ms, 2),
                "read_ms": round(read_ms, 2),
                "idle_is_neg_inf": bool(math.isinf(idle_res.recommended_gain_bias) and idle_res.recommended_gain_bias < 0),
            }
            scaling_results[mode_name].append(rec)
            print(
                f"  [Scale N={len(sub_ids):3d} | {mode_name:<11}] banks={rec['num_banks']:2d} | "
                f"recall_cos={rec['mean_recall_cos']:.4f} (min={rec['min_recall_cos']:.4f}) | "
                f"read={rec['read_ms']:.2f}ms write={rec['write_ms']:.2f}ms | idle_-inf={rec['idle_is_neg_inf']}",
                flush=True,
            )

    # 2. Smooth gradual fade + reconsolidation curve over 60 idle turns
    cfg_fade = PadConfig(num_slots=s_slots, canonical_dim=d_z, fast_decay=0.92, bank_heat_decay=0.96, bank_reheat_boost=0.35)
    pad_f = PersistentMoEWeightPad(cfg_fade).to(device)
    z0 = z1_facts[fact_ids[0]].to(device)
    pad_f.write(z0[0], z0)
    fade_curve = []
    for step in (0, 5, 15, 30, 60):
        while int(pad_f.turn_counter.item()) - 1 < step:
            pad_f.step_time_decay()
        r = pad_f.read(z0[0], reheat=False)
        fade_curve.append(
            {
                "idle_turns": step,
                "availability": round(r.availability, 4),
                "fast_match": round(r.fast_match, 4),
                "gain_bias": round(r.recommended_gain_bias, 3) if math.isfinite(r.recommended_gain_bias) else -999.0,
            }
        )
    # Trigger reconsolidation on recall after 60 idle turns!
    _ = pad_f.read(z0[0], reheat=True)
    r_reheat = pad_f.read(z0[0], reheat=False)
    fade_curve.append(
        {
            "idle_turns": "after_reheat",
            "availability": round(r_reheat.availability, 4),
            "fast_match": round(r_reheat.fast_match, 4),
            "gain_bias": round(r_reheat.recommended_gain_bias, 3),
        }
    )
    print(f"  [Gradual Fade + Reheat] {fade_curve}", flush=True)

    # 3. Supersession test + SHA-256 snapshot rollback test
    pad_s = PersistentMoEWeightPad(PadConfig(num_slots=s_slots, canonical_dim=d_z)).to(device)
    sup_old, sup_new = [], []
    for i in range(10):
        z_old = z1_facts[fact_ids[i]].to(device)
        z_new = z1_facts[fact_ids[i + 50]].to(device)
        key = z_old[0]
        pad_s.write(key, z_old, exact_fact_text=f"old_{i}")
        pad_s.write(key, z_new, exact_fact_text=f"new_{i}")
        r = pad_s.read(key, reheat=False)
        sup_new.append(float((r.z_slots * z_new).sum(dim=-1).mean().item()))
        sup_old.append(float((r.z_slots * z_old).sum(dim=-1).mean().item()))
    sup_stats = {
        "mean_new_cos": round(sum(sup_new) / len(sup_new), 4),
        "mean_old_cos": round(sum(sup_old) / len(sup_old), 4),
        "margin": round((sum(sup_new) - sum(sup_old)) / len(sup_new), 4),
    }
    print(f"  [Supersession (10 pairs)] new_cos={sup_stats['mean_new_cos']} vs old_cos={sup_stats['mean_old_cos']} (margin={sup_stats['margin']:+.4f})", flush=True)

    # Snapshot + poison + rollback verification
    snap_store = VersionedPadCheckpointStore(out_dir / f"stage1_pad_snaps_{run_tag}")
    r_clean = pad_s.save_checkpoint(snap_store, tag="clean_v1")
    z_poison = z1_facts[fact_ids[-1]].to(device)
    pad_s.write(z1_facts[fact_ids[0]][0].to(device), z_poison, exact_fact_text="POISON")
    pad_s.save_checkpoint(snap_store, tag="poison_v2")
    snap_store.rollback(r_clean.version)
    _, restored = PersistentMoEWeightPad.load_checkpoint(snap_store, device=device)
    r_rest = restored.read(z1_facts[fact_ids[0]][0].to(device), reheat=False)
    rollback_ok = (r_rest.exact_anchors[0]["text"] == "new_0")
    print(f"  [SHA-256 Rollback Check] rollback_exact_ok={rollback_ok}", flush=True)

    return {
        "scaling": scaling_results,
        "fade_and_reheat": fade_curve,
        "supersession": sup_stats,
        "rollback_ok": rollback_ok,
    }


@torch.no_grad()
def run_stage2_mind_transplant(
    model_a: torch.nn.Module,
    tok_a: Any,
    meta_a: dict[str, Any],
    in_a: HostBridgeIn,
    model_b: torch.nn.Module,
    tok_b: Any,
    meta_b: dict[str, Any],
    in_b: HostBridgeIn,
    out_b: MultiLayerHostBridgeOut,
    test_facts: list[dict[str, Any]],
    out_dir: Path,
    device: str,
) -> dict[str, Any]:
    """Run Stage 2: Model A lives through 10 unseen people -> M_theta -> unplug -> Model B!"""
    print("\n================ STAGE 2: LIVE MIND TRANSPLANT (Llama-3.2 -> M_theta -> Ministral-3) ================", flush=True)
    spec = CanonicalSpec(**meta_a["spec"])
    pad_cfg = PadConfig(
        num_slots=spec.num_slots,
        canonical_dim=spec.canonical_dim,
        max_banks=64,
        bank_hidden_dim=256,
        top_k_banks=2,
        spawn_cos_threshold=0.72,
        fast_decay=0.985,
        bank_weight_decay=0.999,
        min_recall_cos=0.25,
    )
    pad = PersistentMoEWeightPad(pad_cfg, canonical_spec=spec).to(device)

    # 1. MODEL A (Llama-3.2-3B) LIVES THROUGH 10 UNSEEN PEOPLE (50 facts)!
    # Only Model A ever sees the text; writes go strictly through H_{L_read, A} -> Bridge_In_A -> M_theta!
    t0 = time.perf_counter()
    layer_read_a = int(meta_a["layer_read"])
    for fobj in test_facts:
        enc = tok_a(fobj["fact"], return_tensors="pt", truncation=True, max_length=96).to(device)
        h_a = capture_layer_hidden(model_a, layer_read_a, enc.input_ids)[0].float()
        z_a = in_a(h_a)  # [S, d_z] purely from Llama-3.2's internal hidden state!
        pad.write(
            key=z_a[0],
            z_slots=z_a,
            exact_fact_text=fobj["fact"],
            exact_fact_meta={"fact_id": fobj["fact_id"]},
        )
    live_write_s = time.perf_counter() - t0
    print(
        f"  [Model A Lived Arc] Wrote {len(test_facts)} unseen facts into M_theta in {live_write_s:.2f}s | "
        f"organic banks spawned = {pad.num_banks}",
        flush=True,
    )

    # 2. FREEZE & CHECKPOINT M_theta, UNPLUG FROM MODEL A, RELOAD FOR MODEL B!
    transplant_store = VersionedPadCheckpointStore(out_dir / f"stage2_transplant_snaps_{spec.anchor_id}")
    snap_rec = pad.save_checkpoint(
        transplant_store,
        tag="llama32_lived_mind_50facts",
        metrics={"num_facts": len(test_facts), "num_banks": pad.num_banks},
    )
    print(f"  [Unplug & Checkpoint] Saved {snap_rec.snapshot_id} (sha256={snap_rec.sha256[:12]}...)", flush=True)

    _, transplanted_pad = PersistentMoEWeightPad.load_checkpoint(transplant_store, version=snap_rec.version, device=device)

    # 3. PLUG M_theta INTO MODEL B (Ministral-3-3B) — Model B queries M_theta using its OWN Bridge_In_B(question)!
    layer_read_b = int(meta_b["layer_read"])
    layer_inj_b = list(meta_b["layer_inj_ids"])

    # Pre-encode all unseen test questions through Model B's Peak-1 -> Bridge_In_B!
    all_q_items: list[dict[str, Any]] = []
    for fobj in test_facts:
        for qa in fobj["qas"]:
            q_enc = tok_b(qa["q"], return_tensors="pt", truncation=True, max_length=96).to(device)
            h_q = capture_layer_hidden(model_b, layer_read_b, q_enc.input_ids)[0].float()
            q_z = in_b(h_q)  # [S, d_z]
            q_key = q_z[0]   # [d_z] query vector purely from Ministral-3's internal hidden state!
            p_ids = encode_chat_ids(tok_b, qa["q"], SYS_CONCISE)
            all_q_items.append(
                {
                    "fact_id": fobj["fact_id"],
                    "fact": fobj["fact"],
                    "q": qa["q"],
                    "a": qa["a"],
                    "is_yn": qa["is_yn"],
                    "q_key": q_key.cpu(),
                    "prompt_ids": p_ids,
                }
            )

    def _eval_transplant_mode(mode_name: str, mode: str) -> dict[str, Any]:
        yn_hits = yn_tot = op_hits = op_tot = 0
        route_hit = 0
        avail_list: list[float] = []
        samples: list[dict[str, Any]] = []

        with MultiLayerDifferentiableSinterInjector(model_b, layer_inj_b) as inj:
            for idx, item in enumerate(all_q_items):
                if mode == "off":
                    inj.clear_memories()
                    p_ids = item["prompt_ids"]
                else:
                    if mode == "shuffle":
                        q_k = all_q_items[(idx + 23) % len(all_q_items)]["q_key"].to(device)
                    else:
                        q_k = item["q_key"].to(device)

                    read_res = transplanted_pad.read(q_k, reheat=False, exact_top_k=1, exact_min_cos=0.45)
                    avail_list.append(read_res.availability)
                    if read_res.exact_anchors and read_res.exact_anchors[0]["meta"].get("fact_id") == item["fact_id"]:
                        route_hit += 1

                    # Pure neural weights: inject recalled latent slots via Sinter 3-layer bridge!
                    if math.isfinite(read_res.recommended_gain_bias):
                        lmap = out_b(read_res.z_slots)
                        inj.set_memories(lmap, gain_offset=0.0)
                    else:
                        inj.clear_memories()

                    # Dual-Mode hybrid: also reveal Sinter exact anchor when confident!
                    if mode == "dual_mode" and read_res.exact_anchors:
                        anchor_txt = read_res.exact_anchors[0]["text"]
                        p_ids = encode_chat_ids(tok_b, item["q"], f"{SYS_CONCISE}\nKnown fact: {anchor_txt}")
                    else:
                        p_ids = item["prompt_ids"]

                p_t = torch.tensor([p_ids], dtype=torch.long, device=device)
                gen = model_b.generate(
                    input_ids=p_t,
                    attention_mask=torch.ones_like(p_t),
                    max_new_tokens=28,
                    do_sample=False,
                    pad_token_id=tok_b.pad_token_id,
                    use_cache=True,
                )
                rep = tok_b.decode(gen[0, p_t.shape[1] :], skip_special_tokens=True).strip()
                inj.clear_memories()

                hit = _answer_match(item["a"], rep, item["is_yn"])
                if item["is_yn"]:
                    yn_tot += 1
                    yn_hits += int(hit)
                else:
                    op_tot += 1
                    op_hits += int(hit)
                if len(samples) < 8:
                    samples.append(
                        {
                            "fact": item["fact"],
                            "q": item["q"],
                            "gold": item["a"],
                            "is_yn": item["is_yn"],
                            "reply": rep[:100],
                            "hit": hit,
                        }
                    )

        tot = yn_tot + op_tot
        tot_h = yn_hits + op_hits
        mean_av = sum(avail_list) / max(len(avail_list), 1)
        res = {
            "mode": mode_name,
            "yn": f"{yn_hits}/{yn_tot}",
            "open": f"{op_hits}/{op_tot}",
            "total": f"{tot_h}/{tot}",
            "mean_availability": round(mean_av, 4),
            "exact_anchor_top1_route_acc": f"{route_hit}/{tot}" if mode != "off" else "n/a",
            "samples": samples,
        }
        print(
            f"  [{mode_name:<26}] YN={res['yn']:<6} | Open={res['open']:<6} | Total={res['total']:<7} | "
            f"avail={mean_av:.3f} | anchor_top1={res['exact_anchor_top1_route_acc']}",
            flush=True,
        )
        return res

    transplant_arms = {
        "MINISTRAL_OFF": _eval_transplant_mode("MINISTRAL_OFF", "off"),
        "TRANSPLANT_SHUFFLE_CTRL": _eval_transplant_mode("TRANSPLANT_SHUFFLE_CTRL", "shuffle"),
        "TRANSPLANT_PURE_WEIGHTS": _eval_transplant_mode("TRANSPLANT_PURE_WEIGHTS", "pure_weights"),
        "TRANSPLANT_DUAL_MODE": _eval_transplant_mode("TRANSPLANT_DUAL_MODE", "dual_mode"),
    }

    # 4. CROSS-MODEL SUPERSESSION TEST!
    # Model A learns an initial fact, later supersedes it inside M_theta -> unplug -> Model B answers!
    sup_cases = [
        (
            "Kira Novak is allergic to peanuts.",
            "Kira Novak is allergic to shellfish, not peanuts.",
            "Is Kira Novak allergic to shellfish?",
            "yes",
            True,
        ),
        (
            "Kira Novak works remotely on Mondays.",
            "Kira Novak works in the office on Mondays, not remotely.",
            "Does Kira Novak work remotely on Mondays?",
            "no",
            True,
        ),
        (
            "Orion Vance drinks black coffee every morning.",
            "Orion Vance switched to green tea every morning instead of coffee.",
            "Does Orion Vance drink green tea in the morning?",
            "yes",
            True,
        ),
        (
            "Orion Vance owns a cat named Pixel.",
            "Orion Vance owns a dog named Nova.",
            "What is Orion Vance's pet's name?",
            "Nova",
            False,
        ),
    ]
    sup_pad = PersistentMoEWeightPad(pad_cfg, canonical_spec=spec).to(device)
    sup_results = []
    with MultiLayerDifferentiableSinterInjector(model_b, layer_inj_b) as inj:
        for old_f, new_f, q_txt, gold, is_yn in sup_cases:
            # Model A experiences old fact -> then supersedes with new fact on the same topic key!
            h_old = capture_layer_hidden(model_a, layer_read_a, tok_a(old_f, return_tensors="pt").input_ids.to(device))[0].float()
            z_old = in_a(h_old)
            h_new = capture_layer_hidden(model_a, layer_read_a, tok_a(new_f, return_tensors="pt").input_ids.to(device))[0].float()
            z_new = in_a(h_new)
            # Same entity/topic key anchors the update
            topic_key = F.normalize(0.5 * z_old[0] + 0.5 * z_new[0], p=2, dim=-1)
            sup_pad.write(topic_key, z_old, exact_fact_text=old_f)
            sup_pad.write(topic_key, z_new, exact_fact_text=new_f)

            # Model B queries using Model B's Bridge_In_B(question)
            h_q = capture_layer_hidden(model_b, layer_read_b, tok_b(q_txt, return_tensors="pt").input_ids.to(device))[0].float()
            q_k = in_b(h_q)[0]
            rr = sup_pad.read(q_k, reheat=False, exact_top_k=1, exact_min_cos=0.35)

            # Pure weights reply
            inj.set_memories(out_b(rr.z_slots))
            p_ids = encode_chat_ids(tok_b, q_txt, SYS_CONCISE)
            p_t = torch.tensor([p_ids], dtype=torch.long, device=device)
            rep_pw = tok_b.decode(
                model_b.generate(input_ids=p_t, attention_mask=torch.ones_like(p_t), max_new_tokens=28, do_sample=False, pad_token_id=tok_b.pad_token_id)[0, p_t.shape[1] :],
                skip_special_tokens=True,
            ).strip()

            # Dual mode reply
            anc = rr.exact_anchors[0]["text"] if rr.exact_anchors else ""
            p_dm = encode_chat_ids(tok_b, q_txt, f"{SYS_CONCISE}\nKnown fact: {anc}" if anc else SYS_CONCISE)
            p_dmt = torch.tensor([p_dm], dtype=torch.long, device=device)
            rep_dm = tok_b.decode(
                model_b.generate(input_ids=p_dmt, attention_mask=torch.ones_like(p_dmt), max_new_tokens=28, do_sample=False, pad_token_id=tok_b.pad_token_id)[0, p_dmt.shape[1] :],
                skip_special_tokens=True,
            ).strip()
            inj.clear_memories()

            rec = {
                "old_fact": old_f,
                "new_fact": new_f,
                "q": q_txt,
                "gold": gold,
                "pure_weights_reply": rep_pw,
                "pure_weights_hit": _answer_match(gold, rep_pw, is_yn),
                "dual_mode_reply": rep_dm,
                "dual_mode_hit": _answer_match(gold, rep_dm, is_yn),
                "recalled_anchor": anc,
            }
            sup_results.append(rec)
            print(
                f"  [Cross-Model Supersession] Q={q_txt} | PW={rec['pure_weights_hit']} ({rep_pw[:60]}) | "
                f"DM={rec['dual_mode_hit']} ({rep_dm[:60]})",
                flush=True,
            )

    return {
        "num_lived_facts": len(test_facts),
        "organic_banks_spawned": pad.num_banks,
        "snapshot_id": snap_rec.snapshot_id,
        "arms": transplant_arms,
        "cross_model_supersession": sup_results,
    }


def main() -> None:
    p = argparse.ArgumentParser(description="Stage 1 (MoE Physics) & Stage 2 (Live Mind Transplant)")
    p.add_argument("--model-a", default="/models/Llama-3.2-3B-Instruct")
    p.add_argument("--model-b", default="/models/Ministral-3-3B-Instruct-2512-BF16")
    p.add_argument("--z1-encoder", required=True)
    p.add_argument("--snap-dir", required=True)
    p.add_argument("--run-tag", default="qwen3_06b")
    p.add_argument("--corpus-root", default="/llm_experimence")
    p.add_argument("--out-dir", default="/out")
    p.add_argument("--num-test-people", type=int, default=10)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    t_start = time.time()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    snap_dir = Path(args.snap_dir)

    train_facts, test_facts, _ = load_clean_corpus(
        args.corpus_root, num_test_people=args.num_test_people, seed=args.seed
    )
    all_facts = train_facts + test_facts

    # Load both host models resident on 32 GB MI100 + Stage 0.5 calibrated USB-C bridges
    model_a, tok_a = _load_model_and_tok(args.model_a, device=args.device)
    model_b, tok_b = _load_model_and_tok(args.model_b, device=args.device)
    d_a = int(getattr(getattr(model_a.config, "text_config", model_a.config), "hidden_size"))
    d_b = int(getattr(getattr(model_b.config, "text_config", model_b.config), "hidden_size"))

    meta_a, in_a, _ = _load_stage05_bridge(snap_dir, "llama32", d_a, args.device)
    meta_b, in_b, out_b = _load_stage05_bridge(snap_dir, "ministral3", d_b, args.device)
    spec = CanonicalSpec(**meta_a["spec"])
    print(f"Loaded Stage 0.5 bridges ({args.run_tag}): S={spec.num_slots}, d_z={spec.canonical_dim}", flush=True)

    # Compute Z1 slots for 200 real facts for Stage 1 scaling curve
    s1_map = {f["fact_id"]: f["fact"] for f in all_facts[:200]}
    z1_s1, _ = compute_z1_slots(args.z1_encoder, s1_map, num_slots=spec.num_slots, device=args.device)

    stage1_res = run_stage1_physics(z1_s1, list(s1_map.keys()), out_dir, args.run_tag, args.device)
    stage2_res = run_stage2_mind_transplant(
        model_a, tok_a, meta_a, in_a,
        model_b, tok_b, meta_b, in_b, out_b,
        test_facts, out_dir, args.device,
    )

    out_payload = {
        "run_tag": args.run_tag,
        "spec": spec.to_dict(),
        "stage1": stage1_res,
        "stage2": stage2_res,
        "elapsed_s": round(time.time() - t_start, 1),
    }
    res_path = out_dir / f"stage1_2_{args.run_tag}_results.json"
    with res_path.open("w", encoding="utf-8") as f:
        json.dump(out_payload, f, indent=2)
    print(f"\n=== Stage 1 & 2 COMPLETE in {out_payload['elapsed_s']}s -> {res_path} ===", flush=True)


if __name__ == "__main__":
    main()
