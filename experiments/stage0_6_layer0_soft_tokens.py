#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Stage 0.6 — Layer-0 VLM-Style Soft-Token Bridge Diagnostic (Zero Text Sidecar).

Tests whether moving HostBridge_Out from mid-layers [9, 12, 16] to Layer 0
(16 soft embeddings prepended into ``inputs_embeds`` at the turn boundary so ALL
26-28 layers + early lexical/copy/induction heads attend to them natively) +
scaling self-supervised verbatim training to 6,000 diverse SQuAD v2 sentences
cracks the open-ended / verbatim proper-noun wall for pure latent memory!

Evaluated on the EXACT SAME 10 strictly UNSEEN people (50 facts, 100 QAs) on
Ministral-3-3B-Instruct-2512-BF16 using frozen SinterDualCodec v1 (16x1024).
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
    NEUTRAL_QUESTIONS,
    SYS_CONCISE,
    _answer_match,
    _extract_logits,
    _load_model_and_tok,
    _topk_kl_loss,
    encode_chat_ids,
    load_clean_corpus,
)
from experiments.stage2_sinter_codec_pipeline import (
    SYS_VERBATIM,
    USER_VERBATIM,
    encode_with_codec,
    load_frozen_sinter_codec,
)
from experiments.train_sinter_codec import load_squad_v2_pairs
from universal_attn_memory.canonical_bridge import _PerceiverBlock


class Layer0SoftTokenProjector(nn.Module):
    """VLM-style Layer-0 projector mapping canonical slots ``[B, S, d_z] -> [B, S, D_host]``."""

    def __init__(
        self,
        canonical_dim: int,
        host_dim: int,
        *,
        num_slots: int = 16,
        hidden_dim: int = 2048,
        embed_rms_scale: float = 0.04,
        dropout: float = 0.05,
    ) -> None:
        super().__init__()
        self.canonical_dim = int(canonical_dim)
        self.host_dim = int(host_dim)
        self.num_slots = int(num_slots)
        self.embed_rms_scale = float(embed_rms_scale)

        self.in_norm = nn.LayerNorm(self.canonical_dim)
        # Positional slot embeddings + self-attention block so slots coordinate before Layer 0
        self.slot_pos = nn.Parameter(torch.randn(1, self.num_slots, self.canonical_dim) * 0.02)
        self.refine = _PerceiverBlock(self.canonical_dim, num_heads=8, ffn_mult=2.0, dropout=dropout)
        self.out_norm = nn.LayerNorm(self.canonical_dim)
        self.mlp = nn.Sequential(
            nn.Linear(self.canonical_dim, hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout) if dropout > 0 else nn.Identity(),
            nn.Linear(hidden_dim, self.host_dim),
        )
        # Learnable scale initialized to match host token embedding RMS norm
        self.out_scale = nn.Parameter(torch.tensor(self.embed_rms_scale, dtype=torch.float32))

    def forward(self, z_slots: torch.Tensor) -> torch.Tensor:
        squeeze = z_slots.ndim == 2
        z = z_slots.unsqueeze(0) if squeeze else z_slots
        h = self.in_norm(z.float()) + self.slot_pos
        h = self.refine(h, h)
        raw = self.mlp(self.out_norm(h))
        # Normalize each soft token embedding to host embedding RMS scale for clean Layer-0 entry
        rms = raw.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-6)
        soft_emb = (raw / rms) * self.out_scale.clamp(min=0.005, max=2.0)
        return soft_emb.squeeze(0) if squeeze else soft_emb


def _get_input_embeddings(model: nn.Module) -> nn.Embedding:
    if hasattr(model, "get_input_embeddings"):
        emb = model.get_input_embeddings()
        if emb is not None:
            return emb
    raise ValueError("Could not locate input embeddings on model")


def main() -> None:
    p = argparse.ArgumentParser(description="Stage 0.6: Layer-0 Soft-Token Bridge Diagnostic")
    p.add_argument("--model", default="/models/Ministral-3-3B-Instruct-2512-BF16")
    p.add_argument(
        "--backbone",
        default="/root/.cache/huggingface/hub/models--BAAI--bge-large-en-v1.5/snapshots/d4aa6901d3a41ba39fb536a557fa166f842b0e09",
    )
    p.add_argument("--squad-json", default="/squad_v2/train-v2.0.json")
    p.add_argument("--corpus-root", default="/llm_experimence")
    p.add_argument("--out-dir", default="/out")
    p.add_argument("--num-verbatim", type=int, default=6000)
    p.add_argument("--epochs", type=int, default=4)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--lr", type=float, default=6e-4)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    t0 = time.time()
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    out_dir = Path(args.out_dir)

    # 1. Load clean corpus + 6,000 diverse SQuAD v2 sentences
    train_facts, test_facts, _ = load_clean_corpus(args.corpus_root, num_test_people=10, seed=args.seed)
    squad_pairs = load_squad_v2_pairs(Path(args.squad_json), max_pairs=args.num_verbatim * 2, seed=args.seed)
    seen_sq: set[str] = set()
    squad_sents: list[tuple[str, str]] = []
    for sp in squad_pairs:
        s = sp["fact"]
        if s.lower() in seen_sq or len(s) > 140:
            continue
        seen_sq.add(s.lower())
        squad_sents.append((f"SQ{len(squad_sents):04d}", s))
        if len(squad_sents) >= args.num_verbatim:
            break

    # 2. Encode all texts through frozen SinterDualCodec v1 (~15s!)
    print("=== Loading Frozen SinterDualCodec v1 ===", flush=True)
    codec, codec_tok, codec_cfg = load_frozen_sinter_codec(
        args.backbone, out_dir / "snapshots_sinter_codec", args.device
    )
    all_text_map: dict[str, str] = {f["fact_id"]: f["fact"] for f in (train_facts + test_facts)}
    for sid, s in squad_sents:
        all_text_map[sid] = s
    z_map = encode_with_codec(codec, codec_tok, all_text_map, device=args.device)
    d_z, n_slots = codec_cfg.canonical_dim, codec_cfg.num_slots
    del codec
    gc.collect()
    torch.cuda.empty_cache()

    # 3. Load Host Model (Ministral-3-3B) + Cached Bundle B (fluent Oracle QAs + Neutral items!)
    print(f"=== Loading Host Model {args.model} + Cached Bundle B ===", flush=True)
    model, tok = _load_model_and_tok(args.model, device=args.device)
    bundle_b = torch.load(out_dir / "stage05_bundle_B.pt", map_location="cpu", weights_only=False)
    emb_layer = _get_input_embeddings(model)
    host_dim = int(emb_layer.weight.shape[1])
    emb_rms = float(emb_layer.weight.float().pow(2).mean().sqrt().item())
    print(f"Host D={host_dim}, token embedding RMS={emb_rms:.5f}", flush=True)

    # Build mixed training items: 6,000 diverse verbatim SQuAD + 890 fluent Oracle QA (oversampled 3x!)
    p_verb_ids = encode_chat_ids(tok, USER_VERBATIM, SYS_VERBATIM)
    verb_items: list[dict[str, Any]] = []
    for sid, s in squad_sents:
        s_ids = tok(s, add_special_tokens=False, truncation=True, max_length=44).input_ids
        if len(s_ids) < 4:
            continue
        verb_items.append(
            {
                "kind": "verbatim",
                "fact_id": sid,
                "full_ids": torch.tensor([p_verb_ids + s_ids], dtype=torch.long),
                "prompt_len": len(p_verb_ids),
            }
        )
    # Also include local train facts as verbatim items so personal fact phrasing is represented
    for f in train_facts:
        s_ids = tok(f["fact"], add_special_tokens=False, truncation=True, max_length=44).input_ids
        if len(s_ids) >= 4:
            verb_items.append(
                {
                    "kind": "verbatim",
                    "fact_id": f["fact_id"],
                    "full_ids": torch.tensor([p_verb_ids + s_ids], dtype=torch.long),
                    "prompt_len": len(p_verb_ids),
                }
            )

    qa_items = [dict(it, kind="qa") for it in bundle_b["train_items"]]
    all_items = verb_items + qa_items * 3
    print(
        f"Training Layer0SoftTokenProjector ({n_slots}x{d_z} -> {n_slots}x{host_dim}) on "
        f"{len(verb_items)} verbatim + {len(qa_items)*3} QA items ({args.epochs} epochs, B={args.batch_size})",
        flush=True,
    )

    proj = Layer0SoftTokenProjector(
        canonical_dim=d_z,
        host_dim=host_dim,
        num_slots=n_slots,
        hidden_dim=2048,
        embed_rms_scale=emb_rms,
        dropout=0.05,
    ).to(args.device)

    pad_id = int(tok.pad_token_id)
    steps_per_ep = max(1, math.ceil(len(all_items) / args.batch_size))
    opt = torch.optim.AdamW(proj.parameters(), lr=args.lr, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps_per_ep * args.epochs)
    target_dtype = emb_layer.weight.dtype

    # Prepend soft tokens right before the prompt (equivalent to turn-boundary prefix when single-turn)
    def _forward_with_soft_prefix(batch: list[dict[str, Any]], soft_emb: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        bsz = len(batch)
        max_l = max(int(it["full_ids"].shape[1]) for it in batch)
        inp = torch.full((bsz, max_l), pad_id, dtype=torch.long, device=args.device)
        mask = torch.zeros((bsz, max_l), dtype=torch.long, device=args.device)
        for bi, it in enumerate(batch):
            seq = it["full_ids"][0]
            L = int(seq.shape[0])
            inp[bi, :L] = seq
            mask[bi, :L] = 1
        tok_emb = emb_layer(inp)  # [B, L, D]
        full_emb = torch.cat([soft_emb.to(dtype=target_dtype), tok_emb], dim=1)  # [B, S+L, D]
        soft_mask = torch.ones((bsz, n_slots), dtype=torch.long, device=args.device)
        full_mask = torch.cat([soft_mask, mask], dim=1)
        out = model(inputs_embeds=full_emb, attention_mask=full_mask, use_cache=False)
        logits = _extract_logits(out).float()[:, n_slots:, :]  # align with inp positions!
        return logits, inp

    proj.train()
    for ep in range(args.epochs):
        rng.shuffle(all_items)
        ep_v = ep_q = 0.0
        n_v = n_q = 0
        for b_idx, start_i in enumerate(range(0, len(all_items), args.batch_size)):
            batch = all_items[start_i : start_i + args.batch_size]
            bsz = len(batch)
            opt.zero_grad()

            z_b = torch.stack([z_map[it["fact_id"]] for it in batch], dim=0).float().to(args.device)
            soft_emb = proj(z_b)
            logits, inp = _forward_with_soft_prefix(batch, soft_emb)

            loss_sum = torch.zeros((), device=args.device)
            for bi, it in enumerate(batch):
                L = int(it["full_ids"].shape[1])
                st = max(0, int(it["prompt_len"]) - 1)
                pred = logits[bi, st : L - 1]
                tgt = inp[bi, st + 1 : L]
                ce = F.cross_entropy(pred, tgt)
                if it["kind"] == "qa":
                    kl = _topk_kl_loss(pred, it["ora_top_vals"].to(args.device), it["ora_top_idx"].to(args.device))
                    loss_sum = loss_sum + (0.5 * ce + 0.5 * kl)
                    ep_q += float(ce.item())
                    n_q += 1
                else:
                    loss_sum = loss_sum + ce
                    ep_v += float(ce.item())
                    n_v += 1
            loss = loss_sum / bsz
            loss.backward()
            torch.nn.utils.clip_grad_norm_(proj.parameters(), 1.0)
            opt.step()
            sched.step()

        print(
            f"  [Layer-0 ep {ep+1:02d}/{args.epochs}] verb_ce={ep_v/max(n_v,1):.3f} | "
            f"qa_ce={ep_q/max(n_q,1):.3f} | scale={float(proj.out_scale.item()):.4f}",
            flush=True,
        )

    # 4. Evaluate on the 10 strictly UNSEEN people (50 facts, 100 QAs)!
    proj.eval()
    print("\n=== LAYER-0 COLD VERBATIM RECALL ON UNSEEN PEOPLE (ZERO TEXT SIDECAR!) ===", flush=True)
    p_vt = torch.tensor([p_verb_ids], dtype=torch.long, device=args.device)
    p_vemb = emb_layer(p_vt)
    verb_samples = []
    with torch.no_grad():
        for fobj in test_facts[:10]:
            z = z_map[fobj["fact_id"]].float().to(args.device)
            s_emb = proj(z).unsqueeze(0).to(dtype=target_dtype)
            full_emb = torch.cat([s_emb, p_vemb], dim=1)
            full_mask = torch.ones((1, full_emb.shape[1]), dtype=torch.long, device=args.device)
            gen = model.generate(
                inputs_embeds=full_emb,
                attention_mask=full_mask,
                max_new_tokens=32,
                do_sample=False,
                pad_token_id=pad_id,
                use_cache=True,
            )
            rep = tok.decode(gen[0], skip_special_tokens=True).strip()
            verb_samples.append({"orig": fobj["fact"], "recalled": rep})
            print(f"  ORIG    : {fobj['fact']}", flush=True)
            print(f"  RECALLED: {rep}", flush=True)

    print("\n=== LAYER-0 100-QA UNSEEN EVAL (Ministral-3-3B, ZERO TEXT SIDECAR) ===", flush=True)
    fids = [f["fact_id"] for f in test_facts]

    def _eval_l0(arm: str, shuffle: bool) -> dict[str, Any]:
        z_lk = {fids[i]: z_map[fids[(i + 5) % len(fids)]] for i in range(len(fids))} if shuffle else z_map
        yn_h = yn_t = op_h = op_t = 0
        off_nlls, on_nlls = [], []
        samples = []
        with torch.no_grad():
            for fobj in test_facts:
                fid = fobj["fact_id"]
                s_emb = proj(z_lk[fid].float().to(args.device)).unsqueeze(0).to(dtype=target_dtype)
                for qa in bundle_b["test_qa_by_fact"][fid]:
                    off_nlls.append(float(qa["off_nll"]))
                    # NLL
                    full_ids = qa["full_ids"].to(args.device)
                    tok_e = emb_layer(full_ids)
                    fe = torch.cat([s_emb, tok_e], dim=1)
                    fm = torch.ones((1, fe.shape[1]), dtype=torch.long, device=args.device)
                    lg = _extract_logits(model(inputs_embeds=fe, attention_mask=fm, use_cache=False))[0, n_slots:].float()
                    st = max(0, int(qa["prompt_len"]) - 1)
                    on_nlls.append(float(F.cross_entropy(lg[st:-1], full_ids[0, st + 1 :]).item()))
                    # Greedy generate
                    p_t = torch.tensor([qa["prompt_ids"]], dtype=torch.long, device=args.device)
                    ge = torch.cat([s_emb, emb_layer(p_t)], dim=1)
                    gm = torch.ones((1, ge.shape[1]), dtype=torch.long, device=args.device)
                    gen = model.generate(
                        inputs_embeds=ge,
                        attention_mask=gm,
                        max_new_tokens=28,
                        do_sample=False,
                        pad_token_id=pad_id,
                        use_cache=True,
                    )
                    rep = tok.decode(gen[0], skip_special_tokens=True).strip()
                    hit = _answer_match(qa["a"], rep, qa["is_yn"])
                    if qa["is_yn"]:
                        yn_t += 1
                        yn_h += int(hit)
                    else:
                        op_t += 1
                        op_h += int(hit)
                    if len(samples) < 8:
                        samples.append({"fact": fobj["fact"], "q": qa["q"], "gold": qa["a"], "reply": rep[:100], "hit": hit})

            # Neutral fluency delta
            unrel_d = []
            for fid in fids[:6]:
                s_emb = proj(z_lk[fid].float().to(args.device)).unsqueeze(0).to(dtype=target_dtype)
                for ns in bundle_b["neutral_items"][:6]:
                    n_ids = ns["full_ids"].to(args.device)
                    fe = torch.cat([s_emb, emb_layer(n_ids)], dim=1)
                    fm = torch.ones((1, fe.shape[1]), dtype=torch.long, device=args.device)
                    lg = _extract_logits(model(inputs_embeds=fe, attention_mask=fm, use_cache=False))[0, n_slots:].float()
                    st = max(0, int(ns["prompt_len"]) - 1)
                    unrel_d.append(float(F.cross_entropy(lg[st:-1], n_ids[0, st + 1 :]).item()) - float(ns["off_nll"]))

        m_off = sum(off_nlls) / max(len(off_nlls), 1)
        m_on = sum(on_nlls) / max(len(on_nlls), 1)
        m_un = sum(unrel_d) / max(len(unrel_d), 1)
        res = {
            "arm": arm,
            "off_nll": round(m_off, 4),
            "on_nll": round(m_on, 4),
            "nll_drop": round(m_off - m_on, 4),
            "yn": f"{yn_h}/{yn_t}",
            "open": f"{op_h}/{op_t}",
            "total": f"{yn_h + op_h}/{yn_t + op_t}",
            "unrel_delta": round(m_un, 4),
            "samples": samples,
        }
        print(
            f"  [{arm:<18}] NLL: {m_off:.3f}->{m_on:.3f} ({m_off - m_on:+.3f}) | "
            f"YN={res['yn']} | Open={res['open']} | Total={res['total']} | Unrel={m_un:+.4f}",
            flush=True,
        )
        return res

    l0_res = {
        "LAYER0_DIRECT": _eval_l0("LAYER0_DIRECT", shuffle=False),
        "LAYER0_SHUFFLE": _eval_l0("LAYER0_SHUFFLE", shuffle=True),
    }

    payload = {
        "verbatim_samples": verb_samples,
        "arms": l0_res,
        "elapsed_s": round(time.time() - t0, 1),
    }
    out_path = out_dir / "stage06_layer0_results.json"
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\n=== Stage 0.6 Layer-0 Diagnostic COMPLETE in {payload['elapsed_s']}s -> {out_path} ===", flush=True)


if __name__ == "__main__":
    main()
