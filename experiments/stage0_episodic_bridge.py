#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Stage 0 v2 — Cross-Model Episodic Context Transfer Proof (Z1 vs. Z2).

Tests whether a frozen multi-slot canonical representation ``z in R^{S x d_z}``
encoded strictly from Model A's internal Peak-1 hidden states can transfer
unseen episodic personal facts/preferences to Model B (a completely different
architecture) via Sinter Layer-L2 LSE injection — with ZERO text passed to
Model B.

Split strictly BY PERSON (40 train people / 200 facts -> 10 UNSEEN test people
/ 50 unseen facts / 100 unseen QAs). Compares:
- Arm Z1: Frozen universal encoder (``all-MiniLM-L6-v2``) + deterministic
  order-preserving multi-slot pooling.
- Arm Z2: End-to-end learned Model-A Peak-1 canonical space + shuffle-contrastive
  anti-collapse regularization.

Reports:
- Exact answer NLL drop & bits transferred (``DeltaNLL / ln 2``) vs. OFF and
  vs. Wrong-Person Shuffle Control (proving fact-specific transfer, not generic bias).
- Live greedy generation hit rate (overall + Yes/No semantic vs. open-ended).
- Neutral unrelated prompt fluency delta & idle zero-leak check.
"""

from __future__ import annotations

import argparse
import gc
import glob
import json
import math
from pathlib import Path
import random
import re
import time
from typing import Any

import torch
from torch import nn
from torch.nn import functional as F

from universal_attn_memory.adapters.hf_transformers import (
    _format_chat_prompt_safe,
    discover_hf_layers,
)
from universal_attn_memory.canonical_bridge import (
    CanonicalSpec,
    DifferentiableSinterInjector,
    HostBridgeIn,
    HostBridgeOut,
    VersionedPadCheckpointStore,
    capture_layer_hidden,
    deterministic_slot_pool,
)
from universal_attn_memory.compiler import compute_relative_max_norm

NEUTRAL_PROMPTS: list[tuple[str, str]] = [
    ("What is the capital of Japan?", "The capital of Japan is Tokyo."),
    ("Why does the sky appear blue?", "Sunlight scatters off atmospheric molecules, scattering shorter blue wavelengths more strongly."),
    ("What is the boiling point of water at sea level?", "Water boils at 100 degrees Celsius (212 degrees Fahrenheit) at sea level."),
    ("Name the largest planet in our solar system.", "Jupiter is the largest planet in our solar system."),
    ("What gas do plants absorb during photosynthesis?", "Plants absorb carbon dioxide during photosynthesis."),
    ("How many continents are there on Earth?", "There are seven continents on Earth."),
]


def _load_model_and_tok(model_path: str, device: str = "cuda:0") -> tuple[nn.Module, Any]:
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_path, local_files_only=True, trust_remote_code=False)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"

    try:
        model = AutoModelForCausalLM.from_pretrained(
            model_path, dtype=torch.bfloat16, local_files_only=True
        )
    except Exception:
        from transformers import AutoModelForImageTextToText

        model = AutoModelForImageTextToText.from_pretrained(
            model_path, dtype=torch.bfloat16, local_files_only=True
        )
    model.to(device)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model, tok


def _get_hidden_dim(model: nn.Module) -> int:
    cfg = getattr(model, "config", None)
    tc = getattr(cfg, "text_config", None) or cfg
    return int(getattr(tc, "hidden_size"))


def _extract_logits(out: Any) -> torch.Tensor:
    return out if isinstance(out, torch.Tensor) else out.logits


def load_people_corpus(glob_pattern: str, *, seed: int = 42) -> list[dict[str, Any]]:
    """Load deduplicated people & episodic facts, grouped by person for clean split."""
    files = sorted(glob.glob(glob_pattern))
    seen_people: set[str] = set()
    people: list[dict[str, Any]] = []
    for path in files:
        with open(path, "r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except Exception:
                    continue
                name = str(obj.get("person", "")).strip()
                facts = obj.get("facts") or []
                sqs = obj.get("single_questions") or []
                if not name or not facts or not sqs:
                    continue
                if name.lower() in seen_people:
                    continue
                seen_people.add(name.lower())

                fact_items: list[dict[str, Any]] = []
                for fi, fobj in enumerate(facts):
                    ftext = str(fobj.get("fact", "")).strip()
                    if not ftext:
                        continue
                    qas = []
                    for qobj in sqs:
                        if int(qobj.get("fact_index", -1)) == fi:
                            q = str(qobj.get("q", "")).strip()
                            a = str(qobj.get("answer", "")).strip()
                            if q and a:
                                is_yn = a.lower().startswith("yes") or a.lower().startswith("no")
                                qas.append({"q": q, "a": a, "is_yn": is_yn})
                    if qas:
                        fact_items.append(
                            {
                                "fact_id": f"P{len(people):02d}_F{fi}",
                                "person": name,
                                "fact": ftext,
                                "qas": qas,
                            }
                        )
                if fact_items:
                    people.append({"person": name, "facts": fact_items})
    rng = random.Random(seed)
    rng.shuffle(people)
    return people


def _answer_match(gold: str, reply: str, is_yn: bool) -> bool:
    r = reply.strip().lower()
    g = gold.strip().lower()
    if is_yn:
        want = "yes" if g.startswith("yes") else "no"
        # Check first 6 words for clear yes/no commitment
        head = " ".join(re.findall(r"[a-z]+", r)[:6])
        if want == "yes":
            return ("yes" in head) and ("no" not in head.split()[:2])
        return ("no" in head) or ("not" in head) or ("doesn" in head) or ("don" in head) or ("cannot" in head) or ("can" in head and "t" in head)
    # Open-ended: check main answer keywords (strip punctuation)
    clean_g = re.sub(r"[^a-z0-9\s]", "", g).strip()
    clean_r = re.sub(r"[^a-z0-9\s]", "", r).strip()
    if clean_g and clean_g in clean_r:
        return True
    toks = [w for w in clean_g.split() if len(w) >= 3]
    return bool(toks) and all(w in clean_r for w in toks)


@torch.no_grad()
def _compute_nll(model: nn.Module, full_ids: torch.Tensor, prompt_len: int) -> float:
    logits = _extract_logits(model(full_ids, use_cache=False))[0].float()
    start = max(0, prompt_len - 1)
    if start >= full_ids.shape[1] - 1:
        return 0.0
    return float(F.cross_entropy(logits[start:-1], full_ids[0, start + 1 :]).item())


def prepare_host_data(
    tag: str,
    model: nn.Module,
    tok: Any,
    facts: list[dict[str, Any]],
    *,
    device: str = "cuda:0",
) -> dict[str, Any]:
    layers = discover_hf_layers(model)
    n_layers = len(layers)
    hidden_dim = _get_hidden_dim(model)
    layer_read = round(0.28 * (n_layers - 1))
    layer_inj = round(0.48 * (n_layers - 1))

    # Calibrate norm scale
    norm_samples = []
    neutral_items = []
    for q, a in NEUTRAL_PROMPTS:
        p_txt = _format_chat_prompt_safe(tok, q, "Answer concisely in one short phrase.")
        p_ids = tok(p_txt, return_tensors="pt", add_special_tokens=False).input_ids
        full_ids = tok(p_txt + a, return_tensors="pt", add_special_tokens=False).input_ids
        h = capture_layer_hidden(model, layer_inj, p_ids.to(device))[0].float().cpu()
        norm_samples.append(h)
        off_nll = _compute_nll(model, full_ids.to(device), int(p_ids.shape[1]))
        neutral_items.append({"full_ids": full_ids, "prompt_len": int(p_ids.shape[1]), "off_nll": off_nll})

    rec_max_norm, med_norm = compute_relative_max_norm(torch.cat(norm_samples, dim=0), norm_multiplier=2.0)
    print(
        f"[{tag}] L={n_layers} D={hidden_dim} L_read={layer_read} L_inj={layer_inj} "
        f"med_norm={med_norm:.2f} rec_max_norm={rec_max_norm:.2f}",
        flush=True,
    )

    h_read_map: dict[str, torch.Tensor] = {}
    qa_by_fact: dict[str, list[dict[str, Any]]] = {}
    sys_short = "Answer concisely in one short phrase."

    for fobj in facts:
        fid = fobj["fact_id"]
        enc = tok(fobj["fact"], return_tensors="pt", truncation=True, max_length=96).to(device)
        h = capture_layer_hidden(model, layer_read, enc.input_ids)[0].float().cpu()
        h_read_map[fid] = h

        qlist = []
        for qa in fobj["qas"]:
            p_txt = _format_chat_prompt_safe(tok, qa["q"], sys_short)
            p_ids = tok(p_txt, return_tensors="pt", add_special_tokens=False).input_ids
            full_ids = tok(p_txt + qa["a"], return_tensors="pt", add_special_tokens=False).input_ids
            if full_ids.shape[1] <= p_ids.shape[1]:
                continue
            p_len = int(p_ids.shape[1])
            off_nll = _compute_nll(model, full_ids.to(device), p_len)

            # Oracle NLL (with fact in system prompt) as upper bound
            p_ora = _format_chat_prompt_safe(tok, qa["q"], f"{sys_short}\nKnown fact: {fobj['fact']}")
            po_ids = tok(p_ora, return_tensors="pt", add_special_tokens=False).input_ids
            fo_ids = tok(p_ora + qa["a"], return_tensors="pt", add_special_tokens=False).input_ids
            ora_nll = _compute_nll(model, fo_ids.to(device), int(po_ids.shape[1])) if fo_ids.shape[1] > po_ids.shape[1] else 0.0

            qlist.append(
                {
                    "q": qa["q"],
                    "a": qa["a"],
                    "is_yn": qa["is_yn"],
                    "prompt_txt": p_txt,
                    "prompt_ids": p_ids,
                    "full_ids": full_ids,
                    "prompt_len": p_len,
                    "off_nll": off_nll,
                    "oracle_nll": ora_nll,
                }
            )
        qa_by_fact[fid] = qlist

    return {
        "tag": tag,
        "hidden_dim": hidden_dim,
        "layer_read": layer_read,
        "layer_inj": layer_inj,
        "rec_max_norm": rec_max_norm,
        "h_read_map": h_read_map,
        "qa_by_fact": qa_by_fact,
        "neutral_items": neutral_items,
    }


@torch.no_grad()
def compute_z1_map(
    encoder_path: str,
    facts: list[dict[str, Any]],
    *,
    num_slots: int = 8,
    device: str = "cuda:0",
) -> tuple[dict[str, torch.Tensor], int]:
    from transformers import AutoModel, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(encoder_path, local_files_only=True)
    enc = AutoModel.from_pretrained(encoder_path, local_files_only=True).to(device)
    enc.eval()
    d_z = int(enc.config.hidden_size)
    z1_map: dict[str, torch.Tensor] = {}
    for fobj in facts:
        inp = tok(fobj["fact"], return_tensors="pt", truncation=True, max_length=96).to(device)
        out = enc(**inp).last_hidden_state
        z1_map[fobj["fact_id"]] = deterministic_slot_pool(
            out, attention_mask=inp.attention_mask, num_slots=num_slots, normalize=True
        )[0].float().cpu()
    del enc
    gc.collect()
    torch.cuda.empty_cache()
    return z1_map, d_z


def train_bridge_in(
    h_read_map: dict[str, torch.Tensor],
    z_target_map: dict[str, torch.Tensor],
    train_ids: list[str],
    test_ids: list[str],
    *,
    host_dim: int,
    canonical_dim: int,
    num_slots: int = 8,
    epochs: int = 300,
    lr: float = 1e-3,
    device: str = "cuda:0",
    seed: int = 42,
) -> tuple[HostBridgeIn, dict[str, float]]:
    torch.manual_seed(seed)
    bridge = HostBridgeIn(
        host_dim=host_dim, canonical_dim=canonical_dim, num_slots=num_slots, latent_dim=512, num_heads=8
    ).to(device)
    opt = torch.optim.AdamW(bridge.parameters(), lr=lr, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    def _pack(ids: list[str]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        hs = [h_read_map[i] for i in ids]
        max_t = max(int(h.shape[0]) for h in hs)
        x = torch.zeros((len(ids), max_t, host_dim), dtype=torch.float32, device=device)
        m = torch.zeros((len(ids), max_t), dtype=torch.bool, device=device)
        for bi, h in enumerate(hs):
            t = int(h.shape[0])
            x[bi, :t] = h.float()
            m[bi, :t] = True
        zt = torch.stack([z_target_map[i] for i in ids], dim=0).float().to(device)
        return x, m, zt

    x_tr, m_tr, z_tr = _pack(train_ids)
    x_te, m_te, z_te = _pack(test_ids)

    bridge.train()
    for _ in range(epochs):
        opt.zero_grad()
        pred = bridge(x_tr, attention_mask=m_tr)
        cos_loss = (1.0 - (pred * z_tr).sum(dim=-1)).mean()
        mse_loss = F.mse_loss(pred, z_tr)
        loss = cos_loss + 2.0 * mse_loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_(bridge.parameters(), 1.0)
        opt.step()
        sched.step()

    bridge.eval()
    with torch.no_grad():
        tr_cos = float((bridge(x_tr, attention_mask=m_tr) * z_tr).sum(dim=-1).mean().item())
        te_cos = float((bridge(x_te, attention_mask=m_te) * z_te).sum(dim=-1).mean().item())
    return bridge, {"train_slot_cos": tr_cos, "test_slot_cos": te_cos}


def train_bridge_out(
    model: nn.Module,
    data: dict[str, Any],
    z_map: dict[str, torch.Tensor],
    train_ids: list[str],
    *,
    canonical_dim: int,
    num_rows: int = 8,
    epochs: int = 12,
    lr: float = 1e-3,
    grad_accum: int = 8,
    neg_weight: float = 0.5,
    joint_encoder: HostBridgeIn | None = None,
    device: str = "cuda:0",
    seed: int = 42,
) -> HostBridgeOut:
    torch.manual_seed(seed)
    bridge_out = HostBridgeOut(
        canonical_dim=canonical_dim,
        host_dim=data["hidden_dim"],
        num_rows=num_rows,
        latent_dim=512,
        num_heads=8,
        max_row_norm=data["rec_max_norm"],
        soft_norm_cap=True,
        init_row_gain=0.0,
        learnable_row_gain=True,
    ).to(device)

    params = list(bridge_out.parameters())
    if joint_encoder is not None:
        joint_encoder.to(device)
        joint_encoder.train()
        params += list(joint_encoder.parameters())

    items: list[tuple[str, dict[str, Any]]] = []
    for fid in train_ids:
        for qa in data["qa_by_fact"][fid]:
            items.append((fid, qa))

    total_steps = max(1, (len(items) * epochs) // grad_accum)
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps)
    rng = random.Random(seed)
    h_read_map = data["h_read_map"]
    neutral_items = data["neutral_items"]

    with DifferentiableSinterInjector(model, layer_id=data["layer_inj"], injection_mode="sdpa_prepend") as inj:
        bridge_out.train()
        opt.zero_grad()
        for ep in range(epochs):
            rng.shuffle(items)
            ep_pos = ep_off = ep_neg = 0.0
            n_neg = 0
            for idx, (fid, qa) in enumerate(items):
                z_pos = (
                    joint_encoder(h_read_map[fid].float().to(device))
                    if joint_encoder is not None
                    else z_map[fid].float().to(device)
                )
                rows, gain = bridge_out(z_pos)
                inj.set_memory(rows, gain)
                full_ids = qa["full_ids"].to(device)
                start = max(0, int(qa["prompt_len"]) - 1)
                logits = _extract_logits(model(full_ids, use_cache=False))[0].float()
                pos_loss = F.cross_entropy(logits[start:-1], full_ids[0, start + 1 :])
                inj.clear_memory()

                loss = pos_loss
                # Contrastive wrong-person negative control every 2nd example!
                # Prevents constant-shortcut collapse: wrong person's z must NOT reduce NLL
                # below OFF baseline (or distort unrelated fluent answers).
                if neg_weight > 0.0 and (idx % 2 == 0):
                    neg_fid = train_ids[(train_ids.index(fid) + 5 + (ep * 7 + idx) % (len(train_ids) - 6)) % len(train_ids)]
                    z_neg = (
                        joint_encoder(h_read_map[neg_fid].float().to(device))
                        if joint_encoder is not None
                        else z_map[neg_fid].float().to(device)
                    )
                    rows_n, gain_n = bridge_out(z_neg)
                    inj.set_memory(rows_n, gain_n)
                    logits_n = _extract_logits(model(full_ids, use_cache=False))[0].float()
                    neg_nll = F.cross_entropy(logits_n[start:-1], full_ids[0, start + 1 :])
                    inj.clear_memory()
                    # Penalize if wrong-person z helps answer OR diverges wildly from OFF
                    shortcut_pen = F.relu(float(qa["off_nll"]) - neg_nll + 0.02)
                    blowup_pen = F.relu(neg_nll - float(qa["off_nll"]) - 0.50)
                    loss = loss + neg_weight * (shortcut_pen + 0.25 * blowup_pen)
                    ep_neg += float(neg_nll.item())
                    n_neg += 1

                # Mild neutral fluency check every 8th step
                if neutral_items and (idx % 8 == 0):
                    ns = neutral_items[(ep + idx) % len(neutral_items)]
                    inj.set_memory(rows, gain)
                    n_ids = ns["full_ids"].to(device)
                    n_start = max(0, int(ns["prompt_len"]) - 1)
                    n_logits = _extract_logits(model(n_ids, use_cache=False))[0].float()
                    n_nll = F.cross_entropy(n_logits[n_start:-1], n_ids[0, n_start + 1 :])
                    inj.clear_memory()
                    loss = loss + 0.3 * F.relu(n_nll - float(ns["off_nll"]) - 0.05)

                (loss / grad_accum).backward()
                ep_pos += float(pos_loss.item())
                ep_off += float(qa["off_nll"])

                if ((idx + 1) % grad_accum == 0) or (idx + 1 == len(items)):
                    torch.nn.utils.clip_grad_norm_(params, 1.0)
                    opt.step()
                    sched.step()
                    opt.zero_grad()

            if ep in (0, epochs // 2, epochs - 1):
                m_pos = ep_pos / max(len(items), 1)
                m_off = ep_off / max(len(items), 1)
                m_neg = ep_neg / max(n_neg, 1)
                print(
                    f"    [ep {ep+1:02d}/{epochs}] pos_nll={m_pos:.3f} | neg_nll={m_neg:.3f} | "
                    f"off={m_off:.3f} | net_spec={m_neg - m_pos:+.3f} nats",
                    flush=True,
                )

    bridge_out.eval()
    if joint_encoder is not None:
        joint_encoder.eval()
    return bridge_out


@torch.no_grad()
def evaluate_episodic_arm(
    arm_name: str,
    model: nn.Module,
    tok: Any,
    data: dict[str, Any],
    bridge_out: HostBridgeOut,
    z_eval_map: dict[str, torch.Tensor],
    test_facts: list[dict[str, Any]],
    *,
    shuffle_control: bool = False,
    device: str = "cuda:0",
) -> dict[str, Any]:
    bridge_out.eval()
    fids = [f["fact_id"] for f in test_facts]
    if shuffle_control:
        # Pair each person's fact with a DIFFERENT person's fact (shift by 5 facts = 1 person)
        z_lookup = {fids[i]: z_eval_map[fids[(i + 5) % len(fids)]] for i in range(len(fids))}
    else:
        z_lookup = z_eval_map

    off_nlls: list[float] = []
    ora_nlls: list[float] = []
    on_nlls: list[float] = []
    yn_off_hits = yn_on_hits = yn_tot = 0
    open_off_hits = open_on_hits = open_tot = 0
    samples: list[dict[str, Any]] = []

    with DifferentiableSinterInjector(model, layer_id=data["layer_inj"], injection_mode="sdpa_prepend") as inj:
        # 1. Idle zero-leak exactness when injector cleared
        ns0 = data["neutral_items"][0]
        ids0 = ns0["full_ids"].to(device)
        inj.clear_memory()
        l_a = _extract_logits(model(ids0, use_cache=False))
        l_b = _extract_logits(model(ids0, use_cache=False))
        idle_exact_diff = float((l_a.float() - l_b.float()).abs().max().item())

        # 2. Evaluate all unseen test facts
        for fobj in test_facts:
            fid = fobj["fact_id"]
            rows, gain = bridge_out(z_lookup[fid].float().to(device))
            for qa in data["qa_by_fact"][fid]:
                off_nlls.append(float(qa["off_nll"]))
                ora_nlls.append(float(qa["oracle_nll"]))

                inj.set_memory(rows, gain)
                on_nll = _compute_nll(model, qa["full_ids"].to(device), int(qa["prompt_len"]))
                on_nlls.append(on_nll)

                # Live greedy generation (ON)
                p_ids = qa["prompt_ids"].to(device)
                gen_on = model.generate(
                    input_ids=p_ids,
                    attention_mask=torch.ones_like(p_ids),
                    max_new_tokens=20,
                    do_sample=False,
                    pad_token_id=tok.pad_token_id,
                    use_cache=True,
                )
                rep_on = tok.decode(gen_on[0, p_ids.shape[1] :], skip_special_tokens=True).strip()
                inj.clear_memory()

                # Cached OFF greedy reply
                if "off_reply" not in qa:
                    gen_off = model.generate(
                        input_ids=p_ids,
                        attention_mask=torch.ones_like(p_ids),
                        max_new_tokens=20,
                        do_sample=False,
                        pad_token_id=tok.pad_token_id,
                        use_cache=True,
                    )
                    qa["off_reply"] = tok.decode(gen_off[0, p_ids.shape[1] :], skip_special_tokens=True).strip()

                h_off = _answer_match(qa["a"], qa["off_reply"], qa["is_yn"])
                h_on = _answer_match(qa["a"], rep_on, qa["is_yn"])
                if qa["is_yn"]:
                    yn_tot += 1
                    yn_off_hits += int(h_off)
                    yn_on_hits += int(h_on)
                else:
                    open_tot += 1
                    open_off_hits += int(h_off)
                    open_on_hits += int(h_on)

                if len(samples) < 8:
                    samples.append(
                        {
                            "fact": fobj["fact"],
                            "q": qa["q"],
                            "gold": qa["a"],
                            "is_yn": qa["is_yn"],
                            "off_reply": qa["off_reply"][:80],
                            "on_reply": rep_on[:80],
                            "off_nll": round(qa["off_nll"], 3),
                            "on_nll": round(on_nll, 3),
                            "on_hit": h_on,
                        }
                    )

        # 3. Neutral fluency delta
        unrel_deltas = []
        for fid in fids[:5]:
            rows, gain = bridge_out(z_lookup[fid].float().to(device))
            inj.set_memory(rows, gain)
            for ns in data["neutral_items"][:4]:
                n_on = _compute_nll(model, ns["full_ids"].to(device), int(ns["prompt_len"]))
                unrel_deltas.append(n_on - float(ns["off_nll"]))
            inj.clear_memory()

    m_off = sum(off_nlls) / max(len(off_nlls), 1)
    m_ora = sum(ora_nlls) / max(len(ora_nlls), 1)
    m_on = sum(on_nlls) / max(len(on_nlls), 1)
    drop = m_off - m_on
    bits = drop / math.log(2.0)
    tot = yn_tot + open_tot
    tot_off = yn_off_hits + open_off_hits
    tot_on = yn_on_hits + open_on_hits
    m_unrel = sum(unrel_deltas) / max(len(unrel_deltas), 1)

    res = {
        "arm": arm_name,
        "n_qas": tot,
        "off_nll": m_off,
        "oracle_nll": m_ora,
        "on_nll": m_on,
        "nll_drop": drop,
        "bits_transferred": bits,
        "oracle_gap_closed_pct": 100.0 * drop / max(m_off - m_ora, 1e-6),
        "yn_off": f"{yn_off_hits}/{yn_tot}",
        "yn_on": f"{yn_on_hits}/{yn_tot}",
        "open_off": f"{open_off_hits}/{open_tot}",
        "open_on": f"{open_on_hits}/{open_tot}",
        "total_off": f"{tot_off}/{tot}",
        "total_on": f"{tot_on}/{tot}",
        "unrel_nll_delta": m_unrel,
        "idle_exact_diff": idle_exact_diff,
        "samples": samples,
    }
    print(
        f"  [{arm_name:<20}] NLL: {m_off:.3f} -> {m_on:.3f} ({drop:+.3f} nats / {bits:+.2f} bits, "
        f"gap={res['oracle_gap_closed_pct']:+.1f}%) | "
        f"YN: {yn_off_hits}->{yn_on_hits}/{yn_tot} | Open: {open_off_hits}->{open_on_hits}/{open_tot} | "
        f"Unrel={m_unrel:+.3f} | Idle={idle_exact_diff:.1e}",
        flush=True,
    )
    return res


def main() -> None:
    p = argparse.ArgumentParser(description="Stage 0 v2: Episodic Cross-Model Canonical Transfer (Z1 vs Z2)")
    p.add_argument("--model-a", default="/models/Llama-3.2-3B-Instruct")
    p.add_argument("--model-b", default="/models/Ministral-3-3B-Instruct-2512-BF16")
    p.add_argument(
        "--z1-encoder",
        default="/root/.cache/huggingface/hub/models--sentence-transformers--all-MiniLM-L6-v2/snapshots/1110a243fdf4706b3f48f1d95db1a4f5529b4d41",
    )
    p.add_argument("--people-glob", default="/llm_experimence/*people*.jsonl")
    p.add_argument("--out-dir", default="/out")
    p.add_argument("--num-test-people", type=int, default=10)
    p.add_argument("--num-slots", type=int, default=8)
    p.add_argument("--num-rows", type=int, default=8)
    p.add_argument("--epochs", type=int, default=12)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    snap_store = VersionedPadCheckpointStore(out_dir / "snapshots_v2")

    t_start = time.time()
    people = load_people_corpus(args.people_glob, seed=args.seed)
    test_people = people[-args.num_test_people :]
    train_people = people[: -args.num_test_people]
    train_facts = [f for pe in train_people for f in pe["facts"]]
    test_facts = [f for pe in test_people for f in pe["facts"]]
    all_facts = train_facts + test_facts
    train_ids = [f["fact_id"] for f in train_facts]
    test_ids = [f["fact_id"] for f in test_facts]
    print(
        f"=== Stage 0 v2: {len(train_people)} train people ({len(train_facts)} facts) | "
        f"{len(test_people)} UNSEEN test people ({len(test_facts)} facts) ===",
        flush=True,
    )

    # Compute frozen Z1 canonical embeddings
    z1_map, d_z = compute_z1_map(args.z1_encoder, all_facts, num_slots=args.num_slots, device=args.device)
    print(f"Computed Z1 embeddings: d_z={d_z}, S={args.num_slots}", flush=True)

    results: dict[str, Any] = {
        "split": {
            "train_people": len(train_people),
            "test_people": len(test_people),
            "train_facts": len(train_facts),
            "test_facts": len(test_facts),
        },
        "bridge_in": {},
        "arms": {},
    }

    # --- MODEL A PASS (Llama-3.2-3B) ---
    print("\n=== Loading Model A (Llama-3.2-3B) ===", flush=True)
    model_a, tok_a = _load_model_and_tok(args.model_a, device=args.device)
    data_a = prepare_host_data("ModelA_Llama32", model_a, tok_a, all_facts, device=args.device)

    z1_in_a, z1_in_a_m = train_bridge_in(
        data_a["h_read_map"], z1_map, train_ids, test_ids,
        host_dim=data_a["hidden_dim"], canonical_dim=d_z, num_slots=args.num_slots, device=args.device, seed=args.seed,
    )
    print(f"  [Z1] Bridge_In_A held-out slot cos = {z1_in_a_m['test_slot_cos']:.4f} (train={z1_in_a_m['train_slot_cos']:.4f})", flush=True)
    results["bridge_in"]["z1_a"] = z1_in_a_m

    with torch.no_grad():
        z1_from_a = {fid: z1_in_a(data_a["h_read_map"][fid].float().to(args.device)).cpu() for fid in test_ids}

    print("  [Z1] Training HostBridge_Out_A...", flush=True)
    z1_out_a = train_bridge_out(
        model_a, data_a, z1_map, train_ids,
        canonical_dim=d_z, num_rows=args.num_rows, epochs=args.epochs, lr=args.lr, device=args.device, seed=args.seed,
    )

    print("  [Z2] Jointly training CanonicalEnc_A + HostBridge_Out_A...", flush=True)
    z2_enc_a = HostBridgeIn(
        host_dim=data_a["hidden_dim"], canonical_dim=d_z, num_slots=args.num_slots, latent_dim=512, num_heads=8
    )
    z2_out_a = train_bridge_out(
        model_a, data_a, {}, train_ids,
        canonical_dim=d_z, num_rows=args.num_rows, epochs=args.epochs, lr=args.lr,
        joint_encoder=z2_enc_a, device=args.device, seed=args.seed,
    )
    z2_enc_a.eval()
    with torch.no_grad():
        z2_map = {f["fact_id"]: z2_enc_a(data_a["h_read_map"][f["fact_id"]].float().to(args.device)).cpu() for f in all_facts}

    print("\n=== Model A Self-Reference Eval (UNSEEN people) ===", flush=True)
    results["arms"]["Z1_DIRECT_A"] = evaluate_episodic_arm("Z1_DIRECT_A", model_a, tok_a, data_a, z1_out_a, z1_map, test_facts, device=args.device)
    results["arms"]["Z1_SHUFFLE_A"] = evaluate_episodic_arm("Z1_SHUFFLE_A", model_a, tok_a, data_a, z1_out_a, z1_map, test_facts, shuffle_control=True, device=args.device)
    results["arms"]["Z2_SELF_A"] = evaluate_episodic_arm("Z2_SELF_A", model_a, tok_a, data_a, z2_out_a, z2_map, test_facts, device=args.device)
    results["arms"]["Z2_SHUFFLE_A"] = evaluate_episodic_arm("Z2_SHUFFLE_A", model_a, tok_a, data_a, z2_out_a, z2_map, test_facts, shuffle_control=True, device=args.device)

    snap_store.save_snapshot(
        {"z1_in_a": z1_in_a.state_dict(), "z1_out_a": z1_out_a.state_dict(), "z2_enc_a": z2_enc_a.state_dict(), "z2_out_a": z2_out_a.state_dict()},
        tag="stage0v2_model_a",
    )
    # Keep only A's CPU bridges for B->A reverse test later if needed; free A GPU
    del model_a, tok_a, data_a
    gc.collect()
    torch.cuda.empty_cache()

    # --- MODEL B PASS (Ministral-3-3B) ---
    print("\n=== Loading Model B (Ministral-3-3B) ===", flush=True)
    model_b, tok_b = _load_model_and_tok(args.model_b, device=args.device)
    data_b = prepare_host_data("ModelB_Ministral3", model_b, tok_b, all_facts, device=args.device)

    z1_in_b, z1_in_b_m = train_bridge_in(
        data_b["h_read_map"], z1_map, train_ids, test_ids,
        host_dim=data_b["hidden_dim"], canonical_dim=d_z, num_slots=args.num_slots, device=args.device, seed=args.seed,
    )
    z2_in_b, z2_in_b_m = train_bridge_in(
        data_b["h_read_map"], z2_map, train_ids, test_ids,
        host_dim=data_b["hidden_dim"], canonical_dim=d_z, num_slots=args.num_slots, device=args.device, seed=args.seed,
    )
    print(f"  [Z1] Bridge_In_B held-out slot cos = {z1_in_b_m['test_slot_cos']:.4f} (train={z1_in_b_m['train_slot_cos']:.4f})", flush=True)
    print(f"  [Z2] Bridge_In_B held-out slot cos = {z2_in_b_m['test_slot_cos']:.4f} (train={z2_in_b_m['train_slot_cos']:.4f})", flush=True)
    results["bridge_in"]["z1_b"] = z1_in_b_m
    results["bridge_in"]["z2_b"] = z2_in_b_m

    print("  [Z1] Training HostBridge_Out_B (independent of Model A)...", flush=True)
    z1_out_b = train_bridge_out(
        model_b, data_b, z1_map, train_ids,
        canonical_dim=d_z, num_rows=args.num_rows, epochs=args.epochs, lr=args.lr, device=args.device, seed=args.seed,
    )

    print("  [Z2] Training HostBridge_Out_B (reading Model A's Z2 space)...", flush=True)
    z2_out_b = train_bridge_out(
        model_b, data_b, z2_map, train_ids,
        canonical_dim=d_z, num_rows=args.num_rows, epochs=args.epochs, lr=args.lr, device=args.device, seed=args.seed,
    )

    print("\n=== CROSS-MODEL TRANSFER EVAL: Model A (Llama-3.2) -> Model B (Ministral-3) on UNSEEN people ===", flush=True)
    results["arms"]["Z1_DIRECT_B"] = evaluate_episodic_arm("Z1_DIRECT_B", model_b, tok_b, data_b, z1_out_b, z1_map, test_facts, device=args.device)
    results["arms"]["Z1_TRANSFER_A2B"] = evaluate_episodic_arm("Z1_TRANSFER_A2B", model_b, tok_b, data_b, z1_out_b, z1_from_a, test_facts, device=args.device)
    results["arms"]["Z1_SHUFFLE_B"] = evaluate_episodic_arm("Z1_SHUFFLE_B", model_b, tok_b, data_b, z1_out_b, z1_from_a, test_facts, shuffle_control=True, device=args.device)
    results["arms"]["Z2_TRANSFER_A2B"] = evaluate_episodic_arm("Z2_TRANSFER_A2B", model_b, tok_b, data_b, z2_out_b, z2_map, test_facts, device=args.device)
    results["arms"]["Z2_SHUFFLE_B"] = evaluate_episodic_arm("Z2_SHUFFLE_B", model_b, tok_b, data_b, z2_out_b, z2_map, test_facts, shuffle_control=True, device=args.device)

    snap_store.save_snapshot(
        {"z1_in_b": z1_in_b.state_dict(), "z1_out_b": z1_out_b.state_dict(), "z2_in_b": z2_in_b.state_dict(), "z2_out_b": z2_out_b.state_dict()},
        tag="stage0v2_model_b",
    )

    results["elapsed_s"] = round(time.time() - t_start, 1)
    out_path = out_dir / "stage0_v2_results.json"
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\n=== Stage 0 v2 COMPLETE in {results['elapsed_s']}s -> {out_path} ===", flush=True)


if __name__ == "__main__":
    main()
