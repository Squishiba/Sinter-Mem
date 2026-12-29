#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Train & verify Dual-Head Sinter-Codec (Z_sinter) on BAAI/bge-large-en-v1.5.

Trains on:
  - ~22,000 clean real sentences + (fact, question, hard unanswerable distractor)
    pairs extracted from SQuAD v2,
  - All 445 clean local train facts + their questions & look-alikes,
  - Synthetic negation/supersession pairs so Slot 0 clusters same-entity updates
    while Slots 1..15 preserve exact polarity/words verbatim.

Strictly holds out the 10 unseen people (50 facts, 100 QAs) and reports BEFORE
vs AFTER on:
  1. Slot-0 Top-1 Question->Fact retrieval & hyperspherical isotropy.
  2. Verbatim token reconstruction accuracy from ONLY Slots 1..15 (printing real
     decoded unseen sentences like "Finn Hale owns a golden retriever named Biscuit.").
  3. Negation/supersession key vs. payload separation.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import random
import re
import time
from typing import Any

import torch
from torch.nn import functional as F

from experiments.stage0_5_harden_z1 import load_clean_corpus
from universal_attn_memory.canonical_bridge import VersionedPadCheckpointStore
from universal_attn_memory.sinter_codec import (
    CodecReconstructionDecoder,
    SinterCodecConfig,
    SinterDualCodec,
    contrastive_routing_loss,
    uniformity_loss,
)


def _split_sentences(text: str) -> list[str]:
    parts = re.split(r"(?<=[.!?])\s+", text.strip())
    return [p.strip() for p in parts if 20 <= len(p.strip()) <= 220]


def load_squad_v2_pairs(
    squad_json: Path,
    *,
    max_pairs: int = 24000,
    seed: int = 42,
) -> list[dict[str, str]]:
    """Extract clean ``(sentence, question, hard_neg_question)`` triples from SQuAD v2."""
    raw = json.loads(squad_json.read_text(encoding="utf-8"))
    pairs: list[dict[str, str]] = []
    seen_s: set[str] = set()

    for art in raw.get("data", []):
        for para in art.get("paragraphs", []):
            ctx = str(para.get("context", ""))
            sents = _split_sentences(ctx)
            if not sents:
                continue
            qas = para.get("qas", [])
            unans_qs = [str(q["question"]).strip() for q in qas if q.get("is_impossible") and q.get("question")]
            for qa in qas:
                if qa.get("is_impossible"):
                    continue
                q_txt = str(qa.get("question", "")).strip()
                answers = qa.get("answers") or []
                if not q_txt or not answers:
                    continue
                ans_start = int(answers[0].get("answer_start", -1))
                # Locate exact sentence containing the answer span
                chosen = None
                pos = 0
                for s in sents:
                    idx = ctx.find(s, pos)
                    if idx < 0:
                        continue
                    pos = idx + len(s)
                    if idx <= ans_start < pos:
                        chosen = s
                        break
                if chosen is None:
                    continue
                key = (chosen.lower(), q_txt.lower())
                if key in seen_s:
                    continue
                seen_s.add(key)
                hn = unans_qs[len(pairs) % len(unans_qs)] if unans_qs else ""
                pairs.append({"fact": chosen, "question": q_txt, "hard_neg": hn})

    rng = random.Random(seed)
    rng.shuffle(pairs)
    return pairs[:max_pairs]


def _make_negated_fact(fact: str) -> str | None:
    """Synthesize a clean minimal-pair negation/flip for polarity training."""
    swaps = [
        (" is ", " is not "),
        (" are ", " are not "),
        (" was ", " was not "),
        (" were ", " were not "),
        (" has ", " does not have "),
        (" owns ", " does not own "),
        (" drinks ", " never drinks "),
        (" works ", " never works "),
        (" only ", " never "),
    ]
    for src, dst in swaps:
        if src in fact and dst not in fact:
            return fact.replace(src, dst, 1)
    return None


@torch.no_grad()
def evaluate_codec(
    tag: str,
    codec: SinterDualCodec,
    decoder: CodecReconstructionDecoder,
    tok: Any,
    test_facts: list[dict[str, Any]],
    device: str,
) -> dict[str, Any]:
    codec.eval()
    decoder.eval()

    fact_texts = [f["fact"] for f in test_facts]
    f_enc = tok(fact_texts, return_tensors="pt", padding=True, truncation=True, max_length=64).to(device)
    z_f = codec(f_enc.input_ids, attention_mask=f_enc.attention_mask)  # [50, S, D]
    f_keys = z_f[:, 0, :]  # [50, D]

    # 1. Isotropy: mean pairwise off-diagonal cosine of Slot 0 across 50 unseen facts
    gram = f_keys @ f_keys.transpose(0, 1)
    n = gram.shape[0]
    offdiag_cos = float(((gram.sum() - gram.diag().sum()) / max(n * (n - 1), 1)).item())

    # 2. Slot-0 Top-1 & Top-3 Question -> Exact Fact retrieval across all 50 unseen facts!
    q_texts = []
    q_gold_idx = []
    for fi, fobj in enumerate(test_facts):
        for qa in fobj["qas"]:
            q_texts.append(qa["q"])
            q_gold_idx.append(fi)
    q_enc = tok(q_texts, return_tensors="pt", padding=True, truncation=True, max_length=64).to(device)
    z_q = codec(q_enc.input_ids, attention_mask=q_enc.attention_mask)
    q_keys = z_q[:, 0, :]  # [100, D]
    sim = q_keys @ f_keys.transpose(0, 1)  # [100, 50]
    gold_t = torch.tensor(q_gold_idx, device=device)
    top1 = float((sim.argmax(dim=-1) == gold_t).float().mean().item())
    top3_idx = sim.topk(k=3, dim=-1).indices
    top3 = float((top3_idx == gold_t.unsqueeze(1)).any(dim=-1).float().mean().item())

    # 3. Verbatim token reconstruction accuracy from ONLY Payload Slots 1..S-1!
    pad_id = int(tok.pad_token_id)
    bos_id = int(tok.cls_token_id if tok.cls_token_id is not None else tok.bos_token_id)
    eos_id = int(tok.sep_token_id if tok.sep_token_id is not None else tok.eos_token_id)

    dec_logits = decoder(f_enc.input_ids[:, :-1], z_f[:, 1:])
    targets = f_enc.input_ids[:, 1:]
    valid_m = targets != pad_id
    tok_acc = float(((dec_logits.argmax(dim=-1) == targets) & valid_m).sum().item() / max(valid_m.sum().item(), 1))
    rec_nll = float(F.cross_entropy(dec_logits.reshape(-1, dec_logits.shape[-1]), targets.reshape(-1), ignore_index=pad_id).item())

    reconstructions = []
    exact_match_cnt = 0
    for i in range(len(fact_texts)):
        rec_ids = decoder.greedy_reconstruct(z_f[i, 1:], bos_id=bos_id, eos_id=eos_id, max_tokens=48)
        rec_txt = tok.decode(rec_ids, skip_special_tokens=True).strip()
        if rec_txt.lower() == fact_texts[i].lower():
            exact_match_cnt += 1
        if i < 10:
            reconstructions.append({"orig": fact_texts[i], "decoded": rec_txt})

    # 4. Negation / Supersession Geometry check
    neg_pairs = [
        ("Kira Novak is allergic to peanuts.", "Kira Novak is not allergic to peanuts."),
        ("Orion Vance drinks black coffee every morning.", "Orion Vance never drinks black coffee every morning."),
        ("Finn Hale works in-office on Thursdays.", "Finn Hale never works in-office on Thursdays."),
    ]
    k_cos_list, p_cos_list = [], []
    for a, b in neg_pairs:
        ea = tok([a, b], return_tensors="pt", padding=True, truncation=True, max_length=64).to(device)
        za = codec(ea.input_ids, attention_mask=ea.attention_mask)
        k_cos_list.append(float((za[0, 0] * za[1, 0]).sum().item()))
        p_cos_list.append(float((za[0, 1:] * za[1, 1:]).sum(dim=-1).mean().item()))

    res = {
        "tag": tag,
        "slot0_top1_acc": round(top1, 4),
        "slot0_top3_acc": round(top3, 4),
        "slot0_offdiag_cos": round(offdiag_cos, 4),
        "payload_tok_acc": round(tok_acc, 4),
        "payload_rec_nll": round(rec_nll, 4),
        "payload_exact_sentence_match": f"{exact_match_cnt}/{len(fact_texts)}",
        "neg_key_cos": round(sum(k_cos_list) / len(k_cos_list), 4),
        "neg_payload_cos": round(sum(p_cos_list) / len(p_cos_list), 4),
        "sample_reconstructions": reconstructions,
    }
    print(
        f"  [{tag:<14}] Slot0 Top1={100*top1:.1f}% Top3={100*top3:.1f}% (offdiag={offdiag_cos:.3f}) | "
        f"Payload TokAcc={100*tok_acc:.1f}% RecNLL={rec_nll:.3f} Exact={exact_match_cnt}/{len(fact_texts)} | "
        f"Neg(key={res['neg_key_cos']:.3f}, pay={res['neg_payload_cos']:.3f})",
        flush=True,
    )
    return res


def main() -> None:
    p = argparse.ArgumentParser(description="Train Dual-Head Sinter-Codec on BAAI/bge-large-en-v1.5")
    p.add_argument(
        "--backbone",
        default="/root/.cache/huggingface/hub/models--BAAI--bge-large-en-v1.5/snapshots/d4aa6901d3a41ba39fb536a557fa166f842b0e09",
    )
    p.add_argument("--squad-json", default="/squad_v2/train-v2.0.json")
    p.add_argument("--corpus-root", default="/llm_experimence")
    p.add_argument("--out-dir", default="/out")
    p.add_argument("--max-squad-pairs", type=int, default=20000)
    p.add_argument("--num-slots", type=int, default=16)
    p.add_argument("--unfreeze-top", type=int, default=8)
    p.add_argument("--epochs", type=int, default=6)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    t0 = time.time()
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    snap_store = VersionedPadCheckpointStore(out_dir / "snapshots_sinter_codec")

    from transformers import AutoModel, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.backbone, local_files_only=True)
    backbone = AutoModel.from_pretrained(args.backbone, local_files_only=True)
    d_z = int(backbone.config.hidden_size)
    vocab_size = int(backbone.config.vocab_size)
    pad_id = int(tok.pad_token_id)

    cfg = SinterCodecConfig(
        backbone_name="BAAI/bge-large-en-v1.5",
        canonical_dim=d_z,
        num_slots=args.num_slots,
        unfreeze_top_layers=args.unfreeze_top,
        dropout=0.05,
    )
    codec = SinterDualCodec(backbone, cfg).to(args.device)
    decoder = CodecReconstructionDecoder(
        vocab_size=vocab_size,
        canonical_dim=d_z,
        d_model=512,
        num_layers=3,
        num_heads=8,
        max_len=96,
        dropout=0.05,
    ).to(args.device)

    # Load clean local corpus (strictly holding out the 10 unseen test people!) + SQuAD v2
    train_facts, test_facts, _ = load_clean_corpus(args.corpus_root, num_test_people=10, seed=args.seed)
    squad_pairs = load_squad_v2_pairs(Path(args.squad_json), max_pairs=args.max_squad_pairs, seed=args.seed)

    local_pairs: list[dict[str, str]] = []
    for f in train_facts:
        for qa in f["qas"]:
            local_pairs.append({"fact": f["fact"], "question": qa["q"], "hard_neg": ""})

    # Oversample local train facts 4x so personal-style episodic facts are well represented alongside 20k SQuAD
    train_pairs = squad_pairs + local_pairs * 4
    # Also add negated/flipped variants for polarity verbatim training
    neg_extras: list[dict[str, str]] = []
    for item in train_pairs[:3000]:
        nf = _make_negated_fact(item["fact"])
        if nf:
            neg_extras.append({"fact": nf, "question": item["question"], "hard_neg": ""})
    train_pairs.extend(neg_extras)
    print(
        f"=== Training SinterDualCodec (d_z={d_z}, S={args.num_slots}, unfreeze_top={args.unfreeze_top}) | "
        f"{len(train_pairs)} train pairs ({len(squad_pairs)} SQuAD + {len(local_pairs)*4} local + {len(neg_extras)} neg) ===",
        flush=True,
    )

    before_eval = evaluate_codec("BEFORE_INIT", codec, decoder, tok, test_facts, args.device)

    # Separate LRs: gentle LR on pretrained top backbone layers, faster LR on Dual Heads + Decoder
    bb_params = [p for n, p in codec.named_parameters() if p.requires_grad and n.startswith("backbone.")]
    head_params = [p for n, p in codec.named_parameters() if p.requires_grad and not n.startswith("backbone.")]
    dec_params = list(decoder.parameters())

    opt = torch.optim.AdamW(
        [
            {"params": bb_params, "lr": 5e-5, "weight_decay": 1e-2},
            {"params": head_params, "lr": 5e-4, "weight_decay": 1e-2},
            {"params": dec_params, "lr": 1e-3, "weight_decay": 1e-2},
        ]
    )
    steps_per_ep = max(1, math.ceil(len(train_pairs) / args.batch_size))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps_per_ep * args.epochs)

    for ep in range(args.epochs):
        codec.train()
        decoder.train()
        rng.shuffle(train_pairs)
        ep_r = ep_u = ep_rec = 0.0
        n_b = 0

        for i in range(0, len(train_pairs), args.batch_size):
            batch = train_pairs[i : i + args.batch_size]
            if len(batch) < 4:
                continue
            f_texts = [x["fact"] for x in batch]
            q_texts = [x["question"] for x in batch]
            hn_texts = [x["hard_neg"] for x in batch]
            has_hn = all(bool(h) for h in hn_texts)

            f_enc = tok(f_texts, return_tensors="pt", padding=True, truncation=True, max_length=64).to(args.device)
            q_enc = tok(q_texts, return_tensors="pt", padding=True, truncation=True, max_length=64).to(args.device)

            opt.zero_grad()
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                z_f = codec(f_enc.input_ids, attention_mask=f_enc.attention_mask)
                z_q = codec(q_enc.input_ids, attention_mask=q_enc.attention_mask)
                z_hn_k = None
                if has_hn:
                    hn_enc = tok(hn_texts, return_tensors="pt", padding=True, truncation=True, max_length=64).to(args.device)
                    z_hn_k = codec(hn_enc.input_ids, attention_mask=hn_enc.attention_mask)[:, 0, :]

                r_loss, _ = contrastive_routing_loss(z_f[:, 0, :], z_q[:, 0, :], z_hn_k)
                u_loss = uniformity_loss(z_f[:, 0, :], t=2.0)

                # Autoencoder exact token reconstruction from ONLY Payload Slots 1..S-1!
                dec_logits = decoder(f_enc.input_ids[:, :-1], z_f[:, 1:, :])
                rec_loss = F.cross_entropy(
                    dec_logits.float().reshape(-1, vocab_size),
                    f_enc.input_ids[:, 1:].reshape(-1),
                    ignore_index=pad_id,
                )
                loss = r_loss + 0.15 * u_loss + 1.5 * rec_loss

            loss.backward()
            torch.nn.utils.clip_grad_norm_(bb_params + head_params + dec_params, 1.0)
            opt.step()
            sched.step()

            ep_r += float(r_loss.item())
            ep_u += float(u_loss.item())
            ep_rec += float(rec_loss.item())
            n_b += 1

        print(
            f"  [Epoch {ep+1:02d}/{args.epochs}] route={ep_r/n_b:.3f} unif={ep_u/n_b:.3f} rec_nll={ep_rec/n_b:.3f}",
            flush=True,
        )
        if ep in (0, args.epochs // 2, args.epochs - 1):
            _ = evaluate_codec(f"EPOCH_{ep+1:02d}", codec, decoder, tok, test_facts, args.device)

    after_eval = evaluate_codec("FINAL_CODEC", codec, decoder, tok, test_facts, args.device)
    print("\n=== Sample UNSEEN Fact Reconstructions (from ONLY 15x1024 floats!) ===", flush=True)
    for s in after_eval["sample_reconstructions"][:6]:
        print(f"  ORIG   : {s['orig']}", flush=True)
        print(f"  DECODED: {s['decoded']}", flush=True)

    rec = snap_store.save_snapshot(
        {
            "config": cfg.to_dict(),
            "trainable_state": codec.state_dict_trainable(),
            "decoder_state": {k: v.detach().cpu() for k, v in decoder.state_dict().items()},
        },
        tag="sinter_codec_bge_large_v1",
        metrics={
            "slot0_top1": after_eval["slot0_top1_acc"],
            "payload_tok_acc": after_eval["payload_tok_acc"],
            "slot0_offdiag_cos": after_eval["slot0_offdiag_cos"],
        },
    )
    res_payload = {
        "snapshot_id": rec.snapshot_id,
        "config": cfg.to_dict(),
        "before": before_eval,
        "after": after_eval,
        "elapsed_s": round(time.time() - t0, 1),
    }
    res_path = out_dir / "sinter_codec_v1_results.json"
    res_path.write_text(json.dumps(res_payload, indent=2), encoding="utf-8")
    print(f"\n=== SinterDualCodec v1 COMPLETE in {res_payload['elapsed_s']}s -> {res_path} ===", flush=True)


if __name__ == "__main__":
    main()
