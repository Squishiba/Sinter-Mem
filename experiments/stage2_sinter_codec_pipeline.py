#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Phase 2 & 3 — Calibrate Llama-3.2 & Ministral-3 Bridges on Frozen SinterDualCodec v1
(Self-Supervised Verbatim Recall + Fluent QA) and Run Stage 1 MoE + Stage 2 Mind Transplant.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
from pathlib import Path
import random
import time
from typing import Any

import torch
from torch import nn
from torch.nn import functional as F

from experiments.stage0_5_harden_z1 import (
    SYS_CONCISE,
    _extract_logits,
    _load_model_and_tok,
    _topk_kl_loss,
    encode_chat_ids,
    evaluate_hardened_arm,
    load_clean_corpus,
    train_scaled_bridge_in,
)
from experiments.stage1_2_moe_and_transplant import run_stage1_physics, run_stage2_mind_transplant
from experiments.train_sinter_codec import load_squad_v2_pairs
from universal_attn_memory.canonical_bridge import (
    CanonicalSpec,
    HostBridgeIn,
    MultiLayerDifferentiableSinterInjector,
    MultiLayerHostBridgeOut,
    VersionedPadCheckpointStore,
    capture_layer_hidden,
)
from universal_attn_memory.sinter_codec import SinterCodecConfig, SinterDualCodec


SYS_VERBATIM = "Repeat the remembered fact accurately in one short sentence."
USER_VERBATIM = "What fact do you remember?"


def load_frozen_sinter_codec(
    backbone_path: str,
    codec_snap_dir: Path,
    device: str,
) -> tuple[SinterDualCodec, Any, SinterCodecConfig]:
    from transformers import AutoModel, AutoTokenizer

    store = VersionedPadCheckpointStore(codec_snap_dir)
    _, payload = store.load_snapshot(map_location="cpu", verify_sha256=True)
    cfg = SinterCodecConfig(**payload["config"])
    tok = AutoTokenizer.from_pretrained(backbone_path, local_files_only=True)
    bb = AutoModel.from_pretrained(backbone_path, local_files_only=True)
    codec = SinterDualCodec(bb, cfg)
    codec.load_state_dict_trainable(payload["trainable_state"])
    codec.to(device).eval()
    for p in codec.parameters():
        p.requires_grad_(False)
    return codec, tok, cfg


@torch.no_grad()
def encode_with_codec(
    codec: SinterDualCodec,
    tok: Any,
    text_map: dict[str, str],
    *,
    batch_size: int = 64,
    device: str = "cuda:0",
) -> dict[str, torch.Tensor]:
    keys = list(text_map.keys())
    texts = [text_map[k] for k in keys]
    out: dict[str, torch.Tensor] = {}
    for i in range(0, len(keys), batch_size):
        inp = tok(texts[i : i + batch_size], return_tensors="pt", padding=True, truncation=True, max_length=64).to(device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            z = codec(inp.input_ids, attention_mask=inp.attention_mask)
        z = z.float().cpu()
        for bi, k in enumerate(keys[i : i + batch_size]):
            out[k] = z[bi]
    return out


def build_verbatim_items(
    tok: Any,
    squad_sents: list[tuple[str, str]],
) -> list[dict[str, Any]]:
    """Build self-supervised verbatim recall items: prompt -> exact encoded sentence!"""
    p_ids = encode_chat_ids(tok, USER_VERBATIM, SYS_VERBATIM)
    items: list[dict[str, Any]] = []
    for fid, sent in squad_sents:
        s_ids = tok(sent, add_special_tokens=False, truncation=True, max_length=48).input_ids
        if len(s_ids) < 4:
            continue
        full_ids = torch.tensor([p_ids + s_ids], dtype=torch.long)
        items.append(
            {
                "kind": "verbatim",
                "fact_id": fid,
                "full_ids": full_ids,
                "prompt_len": len(p_ids),
            }
        )
    return items


def train_mixed_multilayer_bridge_out(
    model: nn.Module,
    tok: Any,
    bundle: dict[str, Any],
    verbatim_items: list[dict[str, Any]],
    z_map: dict[str, torch.Tensor],
    qa_fact_ids: list[str],
    *,
    canonical_dim: int,
    rows_per_layer: int = 8,
    latent_dim: int = 1024,
    epochs: int = 10,
    batch_size: int = 8,
    lr: float = 1e-3,
    device: str = "cuda:0",
    seed: int = 42,
) -> MultiLayerHostBridgeOut:
    """Train 3-layer Perceiver Bridge_Out jointly on Self-Supervised Verbatim Recall + Fluent QA."""
    torch.manual_seed(seed)
    bridge_out = MultiLayerHostBridgeOut(
        canonical_dim=canonical_dim,
        host_dim=bundle["hidden_dim"],
        layer_ids=bundle["layer_inj_ids"],
        max_row_norms=bundle["max_row_norms"],
        rows_per_layer=rows_per_layer,
        latent_dim=latent_dim,
        num_heads=8,
        num_layers=2,
        dropout=0.1,
        soft_norm_cap=True,
        init_row_gain=0.0,
    ).to(device)

    qa_items = [dict(it, kind="qa") for it in bundle["train_items"]]
    all_items = qa_items + verbatim_items
    neutral_items = bundle["neutral_items"]
    pad_id = int(tok.pad_token_id)

    steps_per_ep = max(1, math.ceil(len(all_items) / batch_size))
    opt = torch.optim.AdamW(bridge_out.parameters(), lr=lr, weight_decay=2e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps_per_ep * epochs)
    rng = random.Random(seed)
    fid_to_idx = {fid: i for i, fid in enumerate(qa_fact_ids)}

    def _pack_batch(batch: list[dict[str, Any]]) -> tuple[torch.Tensor, torch.Tensor]:
        max_l = max(int(it["full_ids"].shape[1]) for it in batch)
        inp = torch.full((len(batch), max_l), pad_id, dtype=torch.long, device=device)
        mask = torch.zeros((len(batch), max_l), dtype=torch.long, device=device)
        for bi, it in enumerate(batch):
            seq = it["full_ids"][0]
            L = int(seq.shape[0])
            inp[bi, :L] = seq
            mask[bi, :L] = 1
        return inp, mask

    with MultiLayerDifferentiableSinterInjector(model, bundle["layer_inj_ids"]) as inj:
        bridge_out.train()
        for ep in range(epochs):
            rng.shuffle(all_items)
            ep_qa_ce = ep_verb_ce = ep_neg_ce = ep_neut_kl = 0.0
            n_qa = n_verb = n_neg = n_neut = 0

            for b_idx, start_i in enumerate(range(0, len(all_items), batch_size)):
                batch = all_items[start_i : start_i + batch_size]
                bsz = len(batch)
                opt.zero_grad()

                z_pos = torch.stack([z_map[it["fact_id"]] for it in batch], dim=0).float().to(device)
                inp_ids, attn_mask = _pack_batch(batch)
                lmap = bridge_out(z_pos)
                inj.set_memories(lmap)
                logits_b = _extract_logits(model(inp_ids, attention_mask=attn_mask, use_cache=False)).float()
                inj.clear_memories()

                loss_sum = torch.zeros((), device=device)
                qa_indices = []
                for bi, it in enumerate(batch):
                    L = int(it["full_ids"].shape[1])
                    st = max(0, int(it["prompt_len"]) - 1)
                    pred = logits_b[bi, st : L - 1]
                    tgt = inp_ids[bi, st + 1 : L]
                    ce = F.cross_entropy(pred, tgt)
                    if it["kind"] == "qa":
                        kl = _topk_kl_loss(pred, it["ora_top_vals"].to(device), it["ora_top_idx"].to(device))
                        loss_sum = loss_sum + (0.5 * ce + 0.5 * kl)
                        ep_qa_ce += float(ce.item())
                        n_qa += 1
                        qa_indices.append(bi)
                    else:
                        # Self-supervised verbatim reconstruction from Z_sinter!
                        loss_sum = loss_sum + 0.85 * ce
                        ep_verb_ce += float(ce.item())
                        n_verb += 1
                loss = loss_sum / bsz

                # Contrastive wrong-fact check on QA items every 3rd batch
                if qa_indices and (b_idx % 3 == 0):
                    q_sub = [batch[bi] for bi in qa_indices]
                    q_inp, q_mask = _pack_batch(q_sub)
                    neg_zs = []
                    for bi, it in enumerate(q_sub):
                        fi = fid_to_idx.get(it["fact_id"], 0)
                        nfid = qa_fact_ids[(fi + 17 + (ep * 13 + start_i + bi) % max(len(qa_fact_ids) - 18, 1)) % len(qa_fact_ids)]
                        neg_zs.append(z_map[nfid])
                    lmap_n = bridge_out(torch.stack(neg_zs, dim=0).float().to(device))
                    inj.set_memories(lmap_n)
                    logits_n = _extract_logits(model(q_inp, attention_mask=q_mask, use_cache=False)).float()
                    inj.clear_memories()
                    n_kl_s = torch.zeros((), device=device)
                    n_hg_s = torch.zeros((), device=device)
                    for bi, it in enumerate(q_sub):
                        L = int(it["full_ids"].shape[1])
                        st = max(0, int(it["prompt_len"]) - 1)
                        pn = logits_n[bi, st : L - 1]
                        ce_n = F.cross_entropy(pn, q_inp[bi, st + 1 : L])
                        ep_neg_ce += float(ce_n.item())
                        n_neg += 1
                        n_kl_s = n_kl_s + _topk_kl_loss(pn, it["off_top_vals"].to(device), it["off_top_idx"].to(device))
                        n_hg_s = n_hg_s + F.relu(float(it["off_nll"]) - ce_n + 0.02)
                    loss = loss + 0.35 * (n_kl_s / len(q_sub)) + 0.25 * (n_hg_s / len(q_sub))

                # Neutral fluency KL anchor every 4th batch
                if neutral_items and (b_idx % 4 == 0):
                    nb = [neutral_items[(ep * steps_per_ep + b_idx + k) % len(neutral_items)] for k in range(min(bsz, len(neutral_items)))]
                    n_inp, n_mask = _pack_batch(nb)
                    lmap_sub = {lid: (r[: len(nb)], g) for lid, (r, g) in lmap.items()}
                    inj.set_memories(lmap_sub)
                    n_logits = _extract_logits(model(n_inp, attention_mask=n_mask, use_cache=False)).float()
                    inj.clear_memories()
                    nkl_s = torch.zeros((), device=device)
                    for bi, ns in enumerate(nb):
                        L = int(ns["full_ids"].shape[1])
                        st = max(0, int(ns["prompt_len"]) - 1)
                        nkl_s = nkl_s + _topk_kl_loss(n_logits[bi, st : L - 1], ns["off_top_vals"].to(device), ns["off_top_idx"].to(device))
                    nkl = nkl_s / len(nb)
                    loss = loss + 0.60 * nkl
                    ep_neut_kl += float(nkl.item())
                    n_neut += 1

                loss.backward()
                torch.nn.utils.clip_grad_norm_(bridge_out.parameters(), 1.0)
                opt.step()
                sched.step()

            if ep in (0, epochs // 2, epochs - 1):
                print(
                    f"    [ep {ep+1:02d}/{epochs}] qa_ce={ep_qa_ce/max(n_qa,1):.3f} | "
                    f"verb_ce={ep_verb_ce/max(n_verb,1):.3f} | neg_ce={ep_neg_ce/max(n_neg,1):.3f} | "
                    f"neut_kl={ep_neut_kl/max(n_neut,1):.4f}",
                    flush=True,
                )

    bridge_out.eval()
    return bridge_out


@torch.no_grad()
def eval_unseen_verbatim_recall(
    tag: str,
    model: nn.Module,
    tok: Any,
    layer_inj_ids: list[int],
    bridge_out: MultiLayerHostBridgeOut,
    z_eval_map: dict[str, torch.Tensor],
    test_facts: list[dict[str, Any]],
    device: str,
) -> list[dict[str, str]]:
    """Direct diagnostic: ask host LLM to repeat an UNSEEN fact from ONLY Z_sinter!"""
    p_ids = encode_chat_ids(tok, USER_VERBATIM, SYS_VERBATIM)
    p_t = torch.tensor([p_ids], dtype=torch.long, device=device)
    samples = []
    with MultiLayerDifferentiableSinterInjector(model, layer_inj_ids) as inj:
        for fobj in test_facts[:8]:
            z = z_eval_map[fobj["fact_id"]].float().to(device)
            inj.set_memories(bridge_out(z))
            gen = model.generate(
                input_ids=p_t,
                attention_mask=torch.ones_like(p_t),
                max_new_tokens=32,
                do_sample=False,
                pad_token_id=tok.pad_token_id,
                use_cache=True,
            )
            rep = tok.decode(gen[0, p_t.shape[1] :], skip_special_tokens=True).strip()
            inj.clear_memories()
            samples.append({"orig": fobj["fact"], "recalled": rep})
            print(f"    [{tag} Verbatim] ORIG: {fobj['fact']}  ==>  RECALLED: {rep}", flush=True)
    return samples


def main() -> None:
    p = argparse.ArgumentParser(description="Phase 2 & 3: SinterDualCodec Bridges + Mind Transplant")
    p.add_argument("--model-a", default="/models/Llama-3.2-3B-Instruct")
    p.add_argument("--model-b", default="/models/Ministral-3-3B-Instruct-2512-BF16")
    p.add_argument(
        "--backbone",
        default="/root/.cache/huggingface/hub/models--BAAI--bge-large-en-v1.5/snapshots/d4aa6901d3a41ba39fb536a557fa166f842b0e09",
    )
    p.add_argument("--squad-json", default="/squad_v2/train-v2.0.json")
    p.add_argument("--corpus-root", default="/llm_experimence")
    p.add_argument("--out-dir", default="/out")
    p.add_argument("--num-verbatim", type=int, default=1200)
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    t_start = time.time()
    out_dir = Path(args.out_dir)
    snap_store = VersionedPadCheckpointStore(out_dir / "snapshots_stage05_sinter_codec")

    train_facts, test_facts, extra_sents = load_clean_corpus(args.corpus_root, num_test_people=10, seed=args.seed)
    train_fids = [f["fact_id"] for f in train_facts]
    test_fids = [f["fact_id"] for f in test_facts]

    # Sample 1,200 diverse SQuAD v2 sentences for self-supervised verbatim calibration
    squad_pairs = load_squad_v2_pairs(Path(args.squad_json), max_pairs=args.num_verbatim * 2, seed=args.seed)
    seen_sq: set[str] = set()
    squad_sents: list[tuple[str, str]] = []
    for sp in squad_pairs:
        s = sp["fact"]
        if s.lower() in seen_sq or len(s) > 150:
            continue
        seen_sq.add(s.lower())
        squad_sents.append((f"SQ{len(squad_sents):04d}", s))
        if len(squad_sents) >= args.num_verbatim:
            break

    # 1. Load frozen SinterDualCodec v1 and encode ALL texts once (~15s!)
    print("=== Loading Frozen SinterDualCodec v1 ===", flush=True)
    codec, codec_tok, codec_cfg = load_frozen_sinter_codec(
        args.backbone, out_dir / "snapshots_sinter_codec", args.device
    )
    d_z = codec_cfg.canonical_dim
    n_slots = codec_cfg.num_slots

    all_text_map: dict[str, str] = {f["fact_id"]: f["fact"] for f in (train_facts + test_facts)}
    for idx, s in enumerate(extra_sents):
        all_text_map[f"E{idx:04d}"] = s
    for sid, s in squad_sents:
        all_text_map[sid] = s

    z_map = encode_with_codec(codec, codec_tok, all_text_map, device=args.device)
    print(f"Encoded {len(z_map)} texts into frozen SinterDualCodec space (S={n_slots}, d_z={d_z})", flush=True)
    del codec
    gc.collect()
    torch.cuda.empty_cache()

    spec = CanonicalSpec(
        num_slots=n_slots, canonical_dim=d_z, anchor_kind="z_sinter_codec", anchor_id="sinter_codec_bge_large_v1"
    )

    # 2. Load both host models resident on 32 GB MI100 + cached Stage 0.5 bundles!
    print("\n=== Loading Model A (Llama-3.2-3B) & Model B (Ministral-3-3B) + Cached Bundles ===", flush=True)
    model_a, tok_a = _load_model_and_tok(args.model_a, device=args.device)
    model_b, tok_b = _load_model_and_tok(args.model_b, device=args.device)
    bundle_a = torch.load(out_dir / "stage05_bundle_A.pt", map_location="cpu", weights_only=False)
    bundle_b = torch.load(out_dir / "stage05_bundle_B.pt", map_location="cpu", weights_only=False)

    # 3. Train Bridge_In_A & Bridge_In_B (8,043 clean sentences -> SinterDualCodec 16x1024)
    bridge_in_train_keys = train_fids + [f"E{i:04d}" for i in range(len(extra_sents))]
    print(f"\n=== Training Bridge_In_A & Bridge_In_B (d_z={d_z}, n={len(bridge_in_train_keys)}) ===", flush=True)
    in_a, in_a_m = train_scaled_bridge_in(
        bundle_a["h_read_map"], z_map, list(bridge_in_train_keys), test_fids,
        host_dim=bundle_a["hidden_dim"], canonical_dim=d_z, num_slots=n_slots,
        latent_dim=1024, device=args.device, seed=args.seed,
    )
    print(f"  [Bridge_In_A] unseen slot cos = {in_a_m['test_slot_cos']:.4f} (train={in_a_m['train_slot_cos']:.4f})", flush=True)

    in_b, in_b_m = train_scaled_bridge_in(
        bundle_b["h_read_map"], z_map, list(bridge_in_train_keys), test_fids,
        host_dim=bundle_b["hidden_dim"], canonical_dim=d_z, num_slots=n_slots,
        latent_dim=1024, device=args.device, seed=args.seed,
    )
    print(f"  [Bridge_In_B] unseen slot cos = {in_b_m['test_slot_cos']:.4f} (train={in_b_m['train_slot_cos']:.4f})", flush=True)

    with torch.no_grad():
        z_from_a = {fid: in_a(bundle_a["h_read_map"][fid].float().to(args.device)).cpu() for fid in test_fids}
        z_from_b = {fid: in_b(bundle_b["h_read_map"][fid].float().to(args.device)).cpu() for fid in test_fids}

    # 4. Train 3-layer Bridge_Out_A & Bridge_Out_B with Mixed Verbatim (1,200 SQuAD) + Fluent QA (890)!
    verb_a = build_verbatim_items(tok_a, squad_sents)
    verb_b = build_verbatim_items(tok_b, squad_sents)
    print(f"\n=== Training Bridge_Out_A (Mixed {len(verb_a)} Verbatim + {len(bundle_a['train_items'])} QA) ===", flush=True)
    out_a = train_mixed_multilayer_bridge_out(
        model_a, tok_a, bundle_a, verb_a, z_map, train_fids,
        canonical_dim=d_z, rows_per_layer=8, latent_dim=1024,
        epochs=args.epochs, batch_size=args.batch_size, lr=1e-3, device=args.device, seed=args.seed,
    )

    print(f"\n=== Training Bridge_Out_B (Mixed {len(verb_b)} Verbatim + {len(bundle_b['train_items'])} QA, independent of A) ===", flush=True)
    out_b = train_mixed_multilayer_bridge_out(
        model_b, tok_b, bundle_b, verb_b, z_map, train_fids,
        canonical_dim=d_z, rows_per_layer=8, latent_dim=1024,
        epochs=args.epochs, batch_size=args.batch_size, lr=1e-3, device=args.device, seed=args.seed,
    )

    # 5. Evaluate Bidirectional Transfer + Verbatim Recall on 10 UNSEEN people!
    print("\n=== DIRECT VERBATIM RECALL FROM CROSS-MODEL Z_sinter (Llama -> Ministral, UNSEEN people!) ===", flush=True)
    verb_samples_a2b = eval_unseen_verbatim_recall(
        "A->B", model_b, tok_b, bundle_b["layer_inj_ids"], out_b, z_from_a, test_facts, args.device
    )

    print("\n=== BIDIRECTIONAL UNSEEN EVAL (SinterDualCodec v1) ===", flush=True)
    arms: dict[str, Any] = {}
    arms["SC_DIRECT_A"] = evaluate_hardened_arm("SC_DIRECT_A", model_a, tok_a, bundle_a, out_a, z_map, test_facts, device=args.device)
    arms["SC_TRANSFER_B2A"] = evaluate_hardened_arm("SC_TRANSFER_B2A", model_a, tok_a, bundle_a, out_a, z_from_b, test_facts, device=args.device)
    arms["SC_SHUFFLE_A"] = evaluate_hardened_arm("SC_SHUFFLE_A", model_a, tok_a, bundle_a, out_a, z_from_b, test_facts, shuffle_control=True, device=args.device)
    arms["SC_DIRECT_B"] = evaluate_hardened_arm("SC_DIRECT_B", model_b, tok_b, bundle_b, out_b, z_map, test_facts, device=args.device)
    arms["SC_TRANSFER_A2B"] = evaluate_hardened_arm("SC_TRANSFER_A2B", model_b, tok_b, bundle_b, out_b, z_from_a, test_facts, device=args.device)
    arms["SC_SHUFFLE_B"] = evaluate_hardened_arm("SC_SHUFFLE_B", model_b, tok_b, bundle_b, out_b, z_from_a, test_facts, shuffle_control=True, device=args.device)

    meta_a = {
        "spec": spec.to_dict(),
        "latent_dim": 1024,
        "rows_per_layer": 8,
        "model_path": args.model_a,
        "layer_read": bundle_a["layer_read"],
        "layer_inj_ids": bundle_a["layer_inj_ids"],
        "max_row_norms": bundle_a["max_row_norms"],
    }
    meta_b = {
        "spec": spec.to_dict(),
        "latent_dim": 1024,
        "rows_per_layer": 8,
        "model_path": args.model_b,
        "layer_read": bundle_b["layer_read"],
        "layer_inj_ids": bundle_b["layer_inj_ids"],
        "max_row_norms": bundle_b["max_row_norms"],
    }
    snap_store.save_snapshot(
        {**meta_a, "bridge_in": {k: v.cpu() for k, v in in_a.state_dict().items()}, "bridge_out": {k: v.cpu() for k, v in out_a.state_dict().items()}},
        tag="stage05_sinter_codec_llama32",
    )
    snap_store.save_snapshot(
        {**meta_b, "bridge_in": {k: v.cpu() for k, v in in_b.state_dict().items()}, "bridge_out": {k: v.cpu() for k, v in out_b.state_dict().items()}},
        tag="stage05_sinter_codec_ministral3",
    )

    # 6. Immediately run Stage 1 (MoE Physics) & Stage 2 (Live Mind Transplant) on SinterDualCodec!
    s1_ids = [f["fact_id"] for f in (train_facts + test_facts)[:200]]
    stage1_res = run_stage1_physics(z_map, s1_ids, out_dir, "sinter_codec", args.device)
    stage2_res = run_stage2_mind_transplant(
        model_a, tok_a, meta_a, in_a,
        model_b, tok_b, meta_b, in_b, out_b,
        test_facts, out_dir, args.device,
    )

    final_res = {
        "spec": spec.to_dict(),
        "bridge_in": {"a": in_a_m, "b": in_b_m},
        "verbatim_samples_a2b": verb_samples_a2b,
        "bridge_arms": arms,
        "stage1": stage1_res,
        "stage2": stage2_res,
        "elapsed_s": round(time.time() - t_start, 1),
    }
    out_path = out_dir / "sinter_codec_full_pipeline_results.json"
    out_path.write_text(json.dumps(final_res, indent=2), encoding="utf-8")
    print(f"\n=== FULL SINTER-CODEC PIPELINE COMPLETE in {final_res['elapsed_s']}s -> {out_path} ===", flush=True)


if __name__ == "__main__":
    main()
