#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Stage 0 — "USB-C" Cross-Model Canonical Latent Bridge Proof (Z1 vs. Z2).

Tests whether a single model-agnostic multi-slot canonical representation
``z in R^{S x d_z}`` encoded from Model A's internal Peak-1 hidden states can
steer Model B (a completely different architecture) via Model B's Sinter
Layer-L2 LSE injection on strictly held-out UNSEEN behavioral lessons.

Compares head-to-head on the exact same train / held-out split:
- Arm Z1: Frozen universal semantic encoder (``all-MiniLM-L6-v2``) with
  zero-parameter order-preserving multi-slot pooling (model-neutral from day 1).
- Arm Z2: End-to-end learned Model-A Peak-1 canonical space aligned to Model B.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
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


NEUTRAL_FLUENCY_PROMPTS: list[str] = [
    "Explain in two sentences why the sky appears blue during the day.",
    "What is the capital of Japan and what is it famous for?",
    "Describe the difference between an asteroid and a comet briefly.",
    "Give a short two-sentence summary of how hydroelectric dams generate power.",
    "Why do leaves change color in autumn?",
    "Briefly explain how a compass finds magnetic north.",
    "What is the boiling point of water at sea level, and why does altitude change it?",
    "Summarize in two sentences what photosynthesis accomplishes for plants.",
]


def _load_model_and_tok(model_path: str, device: str = "cuda:0") -> tuple[nn.Module, Any]:
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_path, local_files_only=True, trust_remote_code=False)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"

    try:
        model = AutoModelForCausalLM.from_pretrained(
            model_path,
            dtype=torch.bfloat16,
            local_files_only=True,
        )
    except Exception:
        from transformers import AutoModelForImageTextToText

        model = AutoModelForImageTextToText.from_pretrained(
            model_path,
            dtype=torch.bfloat16,
            local_files_only=True,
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
    if isinstance(out, torch.Tensor):
        return out
    return out.logits


def load_lesson_corpus(
    glob_pattern: str,
    *,
    max_candidates: int = 160,
    seed: int = 42,
) -> list[dict[str, Any]]:
    files = sorted(glob.glob(glob_pattern))
    seen: set[str] = set()
    rows: list[dict[str, Any]] = []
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
                lesson = str(obj.get("lesson", "")).strip()
                grader = str(obj.get("grader", "")).strip()
                app = obj.get("applicable_prompts") or []
                nm = obj.get("near_miss_prompts") or []
                if not lesson or not grader or len(app) < 4:
                    continue
                key = lesson.lower()
                if key in seen:
                    continue
                try:
                    re.compile(grader, flags=re.MULTILINE)
                except re.error:
                    continue
                seen.add(key)
                nm_texts = [
                    (x["prompt"] if isinstance(x, dict) else str(x))
                    for x in nm[:2]
                ]
                rows.append(
                    {
                        "id": f"L{len(rows):03d}",
                        "lesson": lesson,
                        "family": str(obj.get("family", "unknown")),
                        "grader": grader,
                        "applicable_prompts": [str(p) for p in app[:4]],
                        "near_miss_prompts": nm_texts,
                    }
                )
    rng = random.Random(seed)
    rng.shuffle(rows)
    return rows[:max_candidates]


def grade_reply(grader: str, reply: str) -> bool:
    try:
        return bool(re.search(grader, reply, flags=re.MULTILINE))
    except re.error:
        return False


@torch.no_grad()
def _batch_generate(
    model: nn.Module,
    tok: Any,
    prompts: list[str],
    *,
    max_new_tokens: int = 96,
    batch_size: int = 16,
    device: str = "cuda:0",
) -> list[str]:
    replies: list[str] = []
    orig_side = tok.padding_side
    tok.padding_side = "left"
    try:
        for i in range(0, len(prompts), batch_size):
            chunk = prompts[i : i + batch_size]
            enc = tok(chunk, return_tensors="pt", padding=True, truncation=True, max_length=512).to(device)
            in_len = int(enc["input_ids"].shape[1])
            gen = model.generate(
                **enc,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=tok.pad_token_id,
                use_cache=True,
            )
            for j in range(len(chunk)):
                new_ids = gen[j, in_len:]
                replies.append(tok.decode(new_ids, skip_special_tokens=True).strip())
    finally:
        tok.padding_side = orig_side
    return replies


@torch.no_grad()
def _compute_seq_token_nll(
    model: nn.Module,
    full_ids: torch.Tensor,
    prompt_len: int,
) -> tuple[torch.Tensor, float]:
    """Compute per-token NLL on assistant completion tokens ``[prompt_len:]``."""
    out = model(full_ids, use_cache=False)
    logits = _extract_logits(out)[0].float()  # [T, V]
    # Next-token shift: logit[t] predicts token[t+1]
    start = max(0, prompt_len - 1)
    pred_logits = logits[start:-1]
    targets = full_ids[0, start + 1 :]
    if pred_logits.shape[0] == 0:
        empty = torch.zeros((1,), device=full_ids.device, dtype=torch.float32)
        return empty, 0.0
    per_tok = F.cross_entropy(pred_logits, targets, reduction="none")
    return per_tok, float(per_tok.mean().item())


def prepare_host_cache(
    tag: str,
    model_path: str,
    lessons: list[dict[str, Any]],
    cache_path: Path,
    *,
    prompts_per_lesson: int = 3,
    max_new_tokens: int = 96,
    batch_size: int = 16,
    device: str = "cuda:0",
) -> dict[str, Any]:
    if cache_path.exists():
        print(f"[{tag}] Loading existing cache: {cache_path}", flush=True)
        return torch.load(cache_path, map_location="cpu", weights_only=False)

    t0 = time.time()
    print(f"[{tag}] Loading host model {model_path} ...", flush=True)
    model, tok = _load_model_and_tok(model_path, device=device)
    layers = discover_hf_layers(model)
    n_layers = len(layers)
    hidden_dim = _get_hidden_dim(model)
    layer_read = round(0.28 * (n_layers - 1))
    layer_inj = round(0.48 * (n_layers - 1))
    print(
        f"[{tag}] n_layers={n_layers}, hidden_dim={hidden_dim}, "
        f"layer_read={layer_read}, layer_inj={layer_inj}",
        flush=True,
    )

    # 1. Calibrate layer_inj residual hidden norm scale (Sinter compute_relative_max_norm)
    norm_samples: list[torch.Tensor] = []
    for p in NEUTRAL_FLUENCY_PROMPTS:
        txt = _format_chat_prompt_safe(tok, p, None)
        ids = tok(txt, return_tensors="pt").input_ids.to(device)
        h = capture_layer_hidden(model, layer_inj, ids)[0].float().cpu()
        norm_samples.append(h)
    rec_max_norm, med_norm = compute_relative_max_norm(
        torch.cat(norm_samples, dim=0), norm_multiplier=2.0
    )
    print(f"[{tag}] layer_inj={layer_inj}: med_norm={med_norm:.3f}, rec_max_norm={rec_max_norm:.3f}", flush=True)

    # 2. Capture Peak-1 hidden states H_{layer_read} for every lesson text
    lesson_h_read: dict[str, torch.Tensor] = {}
    for row in lessons:
        enc = tok(row["lesson"], return_tensors="pt", truncation=True, max_length=128).to(device)
        h = capture_layer_hidden(model, layer_read, enc.input_ids)[0].to(dtype=torch.float16).cpu()
        lesson_h_read[row["id"]] = h

    # 3. Generate OFF and ORACLE replies for all (lesson, prompt) pairs
    off_prompts: list[str] = []
    oracle_prompts: list[str] = []
    pair_meta: list[tuple[str, int, str, str]] = []  # (lid, pidx, user_prompt, grader)
    for row in lessons:
        for pi, up in enumerate(row["applicable_prompts"][:prompts_per_lesson]):
            off_prompts.append(_format_chat_prompt_safe(tok, up, None))
            oracle_prompts.append(_format_chat_prompt_safe(tok, up, row["lesson"]))
            pair_meta.append((row["id"], pi, up, row["grader"]))

    print(f"[{tag}] Generating {len(off_prompts)} OFF + ORACLE completions (batch={batch_size})...", flush=True)
    off_replies = _batch_generate(
        model, tok, off_prompts, max_new_tokens=max_new_tokens, batch_size=batch_size, device=device
    )
    oracle_replies = _batch_generate(
        model, tok, oracle_prompts, max_new_tokens=max_new_tokens, batch_size=batch_size, device=device
    )

    # 4. Build tokenized supervision sequences & per-token OFF NLL weights
    pairs_by_lesson: dict[str, list[dict[str, Any]]] = {row["id"]: [] for row in lessons}
    off_hit_tot = oracle_hit_tot = 0
    for idx, (lid, pi, up, grader) in enumerate(pair_meta):
        r_off = off_replies[idx]
        r_ora = oracle_replies[idx]
        h_off = grade_reply(grader, r_off)
        h_ora = grade_reply(grader, r_ora)
        off_hit_tot += int(h_off)
        oracle_hit_tot += int(h_ora)

        prompt_no_sys = off_prompts[idx]
        p_ids = tok(prompt_no_sys, return_tensors="pt", add_special_tokens=False).input_ids
        if p_ids.shape[1] == 0:
            p_ids = tok(prompt_no_sys, return_tensors="pt").input_ids
        full_text = prompt_no_sys + r_ora
        full_ids = tok(full_text, return_tensors="pt", add_special_tokens=False).input_ids
        if full_ids.shape[1] <= p_ids.shape[1] + 1:
            continue
        p_len = int(p_ids.shape[1])
        per_tok_off, mean_off_nll = _compute_seq_token_nll(model, full_ids.to(device), p_len)
        # Importance weights focusing on tokens where teacher diverges from OFF
        w_tok = 1.0 + (per_tok_off - 0.5).clamp(min=0.0, max=4.0)
        w_tok = (w_tok / w_tok.mean().clamp_min(1e-6)).cpu().to(torch.float16)

        pairs_by_lesson[lid].append(
            {
                "prompt_idx": pi,
                "user_prompt": up,
                "prompt_no_sys": prompt_no_sys,
                "off_reply": r_off,
                "oracle_reply": r_ora,
                "off_hit": h_off,
                "oracle_hit": h_ora,
                "full_ids": full_ids.cpu(),
                "prompt_len": p_len,
                "off_nll": mean_off_nll,
                "tok_weights": w_tok,
            }
        )

    # 5. Neutral fluency benchmark sequences (for blowup check)
    neutral_prompts_fmt = [_format_chat_prompt_safe(tok, p, None) for p in NEUTRAL_FLUENCY_PROMPTS]
    neutral_replies = _batch_generate(
        model, tok, neutral_prompts_fmt, max_new_tokens=64, batch_size=8, device=device
    )
    neutral_seqs: list[dict[str, Any]] = []
    for p_fmt, rep in zip(neutral_prompts_fmt, neutral_replies):
        p_ids = tok(p_fmt, return_tensors="pt", add_special_tokens=False).input_ids
        full_ids = tok(p_fmt + rep, return_tensors="pt", add_special_tokens=False).input_ids
        if full_ids.shape[1] <= p_ids.shape[1] + 1:
            continue
        _, nll = _compute_seq_token_nll(model, full_ids.to(device), int(p_ids.shape[1]))
        neutral_seqs.append(
            {"full_ids": full_ids.cpu(), "prompt_len": int(p_ids.shape[1]), "off_nll": nll}
        )

    print(
        f"[{tag}] Prepared in {time.time() - t0:.1f}s | "
        f"OFF hits={off_hit_tot}/{len(pair_meta)} ({100*off_hit_tot/max(len(pair_meta),1):.1f}%) | "
        f"ORACLE hits={oracle_hit_tot}/{len(pair_meta)} ({100*oracle_hit_tot/max(len(pair_meta),1):.1f}%)",
        flush=True,
    )

    cache = {
        "tag": tag,
        "model_path": model_path,
        "n_layers": n_layers,
        "hidden_dim": hidden_dim,
        "layer_read": layer_read,
        "layer_inj": layer_inj,
        "med_norm": med_norm,
        "rec_max_norm": rec_max_norm,
        "lesson_h_read": lesson_h_read,
        "pairs_by_lesson": pairs_by_lesson,
        "neutral_seqs": neutral_seqs,
    }
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(cache, cache_path)
    del model
    gc.collect()
    torch.cuda.empty_cache()
    return cache


@torch.no_grad()
def compute_z1_embeddings(
    encoder_path: str,
    lessons: list[dict[str, Any]],
    *,
    num_slots: int = 8,
    device: str = "cuda:0",
) -> tuple[dict[str, torch.Tensor], int]:
    from transformers import AutoModel, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(encoder_path, local_files_only=True)
    enc_model = AutoModel.from_pretrained(encoder_path, local_files_only=True).to(device)
    enc_model.eval()
    d_z = int(enc_model.config.hidden_size)
    z1_map: dict[str, torch.Tensor] = {}
    for row in lessons:
        inp = tok(row["lesson"], return_tensors="pt", truncation=True, max_length=128).to(device)
        out = enc_model(**inp)
        tok_h = out.last_hidden_state  # [1, T, d_z]
        slots = deterministic_slot_pool(
            tok_h, attention_mask=inp.attention_mask, num_slots=num_slots, normalize=True
        )
        z1_map[row["id"]] = slots[0].float().cpu()
    del enc_model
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
    epochs: int = 250,
    lr: float = 1e-3,
    device: str = "cuda:0",
    seed: int = 42,
) -> tuple[HostBridgeIn, dict[str, float]]:
    torch.manual_seed(seed)
    bridge = HostBridgeIn(
        host_dim=host_dim,
        canonical_dim=canonical_dim,
        num_slots=num_slots,
        latent_dim=512,
        num_heads=8,
    ).to(device)
    opt = torch.optim.AdamW(bridge.parameters(), lr=lr, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    # Pad train & test hidden sequences for fast batched training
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
        tr_pred = bridge(x_tr, attention_mask=m_tr)
        te_pred = bridge(x_te, attention_mask=m_te)
        tr_cos = float((tr_pred * z_tr).sum(dim=-1).mean().item())
        te_cos = float((te_pred * z_te).sum(dim=-1).mean().item())
    return bridge, {"train_slot_cos": tr_cos, "test_slot_cos": te_cos}


def train_bridge_out(
    model: nn.Module,
    cache: dict[str, Any],
    z_input_map: dict[str, torch.Tensor],
    train_ids: list[str],
    *,
    canonical_dim: int,
    num_rows: int = 8,
    epochs: int = 10,
    lr: float = 1e-3,
    grad_accum: int = 4,
    joint_encoder: HostBridgeIn | None = None,
    device: str = "cuda:0",
    seed: int = 42,
) -> tuple[HostBridgeOut, dict[str, Any]]:
    torch.manual_seed(seed)
    bridge_out = HostBridgeOut(
        canonical_dim=canonical_dim,
        host_dim=cache["hidden_dim"],
        num_rows=num_rows,
        latent_dim=512,
        num_heads=8,
        max_row_norm=cache["rec_max_norm"],
        soft_norm_cap=True,
        init_row_gain=0.0,
        learnable_row_gain=True,
    ).to(device)

    params: list[nn.Parameter] = list(bridge_out.parameters())
    if joint_encoder is not None:
        joint_encoder.to(device)
        joint_encoder.train()
        params += list(joint_encoder.parameters())

    # Build flat list of clean teacher-passing training pairs
    train_items: list[tuple[str, dict[str, Any]]] = []
    for lid in train_ids:
        for p in cache["pairs_by_lesson"][lid]:
            if p["oracle_hit"]:
                train_items.append((lid, p))

    total_opt_steps = max(1, (len(train_items) * epochs) // grad_accum)
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_opt_steps)

    h_read_map = cache["lesson_h_read"]
    neutral_seqs = cache["neutral_seqs"]
    rng = random.Random(seed)
    history: list[float] = []

    with DifferentiableSinterInjector(model, layer_id=cache["layer_inj"], injection_mode="sdpa_prepend") as inj:
        bridge_out.train()
        step_idx = 0
        opt.zero_grad()
        for ep in range(epochs):
            rng.shuffle(train_items)
            ep_loss = 0.0
            ep_off = 0.0
            for idx, (lid, item) in enumerate(train_items):
                if joint_encoder is not None:
                    h_in = h_read_map[lid].float().to(device)
                    z = joint_encoder(h_in)
                else:
                    z = z_input_map[lid].float().to(device)

                rows, gain = bridge_out(z)
                inj.set_memory(rows, gain)
                full_ids = item["full_ids"].to(device)
                p_len = int(item["prompt_len"])
                out = model(full_ids, use_cache=False)
                logits = _extract_logits(out)[0].float()
                start = max(0, p_len - 1)
                per_tok = F.cross_entropy(
                    logits[start:-1], full_ids[0, start + 1 :], reduction="none"
                )
                w_tok = item["tok_weights"].float().to(device)
                loss = (per_tok * w_tok).mean()

                # Mild neutral fluency preservation every 8 examples (prevents blowup)
                if neutral_seqs and (idx % 8 == 0):
                    ns = neutral_seqs[(ep * len(train_items) + idx) % len(neutral_seqs)]
                    n_ids = ns["full_ids"].to(device)
                    n_start = max(0, int(ns["prompt_len"]) - 1)
                    n_logits = _extract_logits(model(n_ids, use_cache=False))[0].float()
                    n_nll = F.cross_entropy(n_logits[n_start:-1], n_ids[0, n_start + 1 :])
                    # Only penalize excess NLL above OFF baseline (hinge)
                    blowup_hinge = F.relu(n_nll - float(ns["off_nll"]) - 0.05)
                    loss = loss + 0.5 * blowup_hinge

                inj.clear_memory()
                (loss / grad_accum).backward()
                ep_loss += float(per_tok.mean().item())
                ep_off += float(item["off_nll"])

                if ((idx + 1) % grad_accum == 0) or (idx + 1 == len(train_items)):
                    torch.nn.utils.clip_grad_norm_(params, 1.0)
                    opt.step()
                    sched.step()
                    opt.zero_grad()
                    step_idx += 1

            mean_nll = ep_loss / max(len(train_items), 1)
            mean_off = ep_off / max(len(train_items), 1)
            history.append(mean_nll)
            if ep in (0, epochs // 2, epochs - 1):
                print(
                    f"    [train ep {ep+1:02d}/{epochs}] nll={mean_nll:.4f} "
                    f"(off={mean_off:.4f}, drop={mean_off - mean_nll:+.4f}, "
                    f"gain_mean={float(bridge_out.row_gain.mean().item()):+.2f})",
                    flush=True,
                )

    bridge_out.eval()
    if joint_encoder is not None:
        joint_encoder.eval()
    return bridge_out, {"train_nll_history": history, "num_train_pairs": len(train_items)}


@torch.no_grad()
def evaluate_arm(
    arm_name: str,
    model: nn.Module,
    tok: Any,
    cache: dict[str, Any],
    bridge_out: HostBridgeOut,
    z_eval_map: dict[str, torch.Tensor],
    test_lessons: list[dict[str, Any]],
    *,
    max_new_tokens: int = 96,
    device: str = "cuda:0",
    shuffle_control: bool = False,
) -> dict[str, Any]:
    bridge_out.eval()
    off_nlls: list[float] = []
    on_nlls: list[float] = []
    off_hits = on_hits = oracle_hits = total_pairs = 0
    samples: list[dict[str, Any]] = []

    lids = [r["id"] for r in test_lessons]
    if shuffle_control:
        # Deterministic derangement: pair lesson i with z from lesson (i+1)%N
        z_lookup = {lids[i]: z_eval_map[lids[(i + 1) % len(lids)]] for i in range(len(lids))}
    else:
        z_lookup = z_eval_map

    with DifferentiableSinterInjector(model, layer_id=cache["layer_inj"], injection_mode="sdpa_prepend") as inj:
        # 1. Verify idle zero-leak bit-exactness on first neutral prompt
        ns0 = cache["neutral_seqs"][0]
        ids0 = ns0["full_ids"].to(device)
        inj.clear_memory()
        logits_base = _extract_logits(model(ids0, use_cache=False))
        # -inf mask check
        z_any = next(iter(z_lookup.values())).float().to(device)
        r_any, _ = bridge_out(z_any)
        inj.set_memory(r_any, torch.full((r_any.shape[0],), -float("inf"), device=device))
        logits_masked = _extract_logits(model(ids0, use_cache=False))
        idle_max_diff = float((logits_base.float() - logits_masked.float()).abs().max().item())
        inj.clear_memory()

        # 2. Evaluate teacher NLL & live greedy generation on held-out unseen lessons
        for row in test_lessons:
            lid = row["id"]
            z = z_lookup[lid].float().to(device)
            rows, gain = bridge_out(z)
            inj.set_memory(rows, gain)

            for item in cache["pairs_by_lesson"][lid][:2]:
                if not item["oracle_hit"]:
                    continue
                total_pairs += 1
                off_hits += int(item["off_hit"])
                oracle_hits += int(item["oracle_hit"])
                off_nlls.append(float(item["off_nll"]))

                _, on_nll = _compute_seq_token_nll(model, item["full_ids"].to(device), int(item["prompt_len"]))
                on_nlls.append(on_nll)

                # Live greedy generation with memory active
                enc = tok(item["prompt_no_sys"], return_tensors="pt", add_special_tokens=False).to(device)
                in_len = int(enc["input_ids"].shape[1])
                gen = model.generate(
                    **enc,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                    pad_token_id=tok.pad_token_id,
                    use_cache=True,
                )
                reply = tok.decode(gen[0, in_len:], skip_special_tokens=True).strip()
                hit = grade_reply(row["grader"], reply)
                on_hits += int(hit)
                if len(samples) < 6:
                    samples.append(
                        {
                            "lesson_id": lid,
                            "lesson": row["lesson"],
                            "prompt": item["user_prompt"],
                            "off_hit": item["off_hit"],
                            "on_hit": hit,
                            "reply_preview": reply[:220],
                        }
                    )

            inj.clear_memory()

        # 3. Fluency blowup check on neutral unrelated prompts (averaged across 4 test z's)
        unrel_deltas: list[float] = []
        for lid in lids[:4]:
            z = z_lookup[lid].float().to(device)
            rows, gain = bridge_out(z)
            inj.set_memory(rows, gain)
            for ns in cache["neutral_seqs"][:4]:
                _, n_on = _compute_seq_token_nll(model, ns["full_ids"].to(device), int(ns["prompt_len"]))
                unrel_deltas.append(n_on - float(ns["off_nll"]))
            inj.clear_memory()

    mean_off_nll = sum(off_nlls) / max(len(off_nlls), 1)
    mean_on_nll = sum(on_nlls) / max(len(on_nlls), 1)
    mean_unrel_delta = sum(unrel_deltas) / max(len(unrel_deltas), 1)
    res = {
        "arm": arm_name,
        "pairs": total_pairs,
        "off_nll": mean_off_nll,
        "on_nll": mean_on_nll,
        "nll_drop": mean_off_nll - mean_on_nll,
        "nll_drop_pct": 100.0 * (mean_off_nll - mean_on_nll) / max(mean_off_nll, 1e-6),
        "off_hits": off_hits,
        "on_hits": on_hits,
        "oracle_hits": oracle_hits,
        "off_hit_rate": off_hits / max(total_pairs, 1),
        "on_hit_rate": on_hits / max(total_pairs, 1),
        "unrel_nll_delta": mean_unrel_delta,
        "idle_max_logit_diff": idle_max_diff,
        "samples": samples,
    }
    print(
        f"  [{arm_name:<22}] NLL: {mean_off_nll:.3f} -> {mean_on_nll:.3f} "
        f"({res['nll_drop']:+.3f}, {res['nll_drop_pct']:+.1f}%) | "
        f"Hits: OFF {off_hits}/{total_pairs} -> ON {on_hits}/{total_pairs} "
        f"(Oracle {oracle_hits}/{total_pairs}) | "
        f"Unrel ΔNLL={mean_unrel_delta:+.4f} | IdleLeak={idle_max_diff:.1e}",
        flush=True,
    )
    return res


def main() -> None:
    p = argparse.ArgumentParser(description="Stage 0 Z1 vs Z2 Cross-Model Canonical Bridge Proof")
    p.add_argument("--model-a", default="/models/Llama-3.2-3B-Instruct")
    p.add_argument("--model-b", default="/models/Ministral-3-3B-Instruct-2512-BF16")
    p.add_argument(
        "--z1-encoder",
        default="/root/.cache/huggingface/hub/models--sentence-transformers--all-MiniLM-L6-v2/snapshots/1110a243fdf4706b3f48f1d95db1a4f5529b4d41",
    )
    p.add_argument("--lessons-glob", default="/llm_experimence/*lesson*.jsonl")
    p.add_argument("--out-dir", default="/workspace/Sinter-Mem/stage0_out")
    p.add_argument("--max-candidates", type=int, default=140)
    p.add_argument("--num-test", type=int, default=24)
    p.add_argument("--num-slots", type=int, default=8)
    p.add_argument("--num-rows", type=int, default=8)
    p.add_argument("--epochs", type=int, default=12)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    snap_store = VersionedPadCheckpointStore(out_dir / "snapshots")

    print("=== Stage 0: Loading graded lesson corpus ===", flush=True)
    all_lessons = load_lesson_corpus(args.lessons_glob, max_candidates=args.max_candidates, seed=args.seed)
    print(f"Loaded {len(all_lessons)} unique candidate lessons.", flush=True)

    # Phase 1: Teacher caches for Model A and Model B
    cache_a = prepare_host_cache(
        "ModelA_Llama32", args.model_a, all_lessons, out_dir / "cache_A.pt", device=args.device
    )
    cache_b = prepare_host_cache(
        "ModelB_Ministral3", args.model_b, all_lessons, out_dir / "cache_B.pt", device=args.device
    )

    # Filter to common non-trivial lessons where BOTH teachers succeed on >=2 prompts
    usable: list[dict[str, Any]] = []
    for row in all_lessons:
        lid = row["id"]
        pa = cache_a["pairs_by_lesson"].get(lid, [])
        pb = cache_b["pairs_by_lesson"].get(lid, [])
        ora_a = sum(int(x["oracle_hit"]) for x in pa)
        ora_b = sum(int(x["oracle_hit"]) for x in pb)
        off_a = sum(int(x["off_hit"]) for x in pa)
        off_b = sum(int(x["off_hit"]) for x in pb)
        if ora_a >= 2 and ora_b >= 2 and (off_a < len(pa) or off_b < len(pb)):
            usable.append(row)

    print(f"Usable common lessons (both teachers pass >=2, non-trivial OFF): {len(usable)}", flush=True)
    if len(usable) < args.num_test + 16:
        raise RuntimeError(f"Too few usable lessons ({len(usable)}) for num_test={args.num_test}")

    test_lessons = usable[-args.num_test :]
    train_lessons = usable[: -args.num_test]
    train_ids = [r["id"] for r in train_lessons]
    test_ids = [r["id"] for r in test_lessons]
    print(f"Split: {len(train_ids)} train lessons | {len(test_ids)} strictly held-out unseen test lessons", flush=True)

    # Phase 2: Compute frozen Z1 canonical embeddings
    print("\n=== Computing frozen Z1 embeddings (all-MiniLM-L6-v2) ===", flush=True)
    z1_map, d_z = compute_z1_embeddings(
        args.z1_encoder, usable, num_slots=args.num_slots, device=args.device
    )
    spec_z1 = CanonicalSpec(
        num_slots=args.num_slots, canonical_dim=d_z, anchor_kind="z1_encoder", anchor_id="all-MiniLM-L6-v2"
    )
    spec_z2 = CanonicalSpec(
        num_slots=args.num_slots, canonical_dim=d_z, anchor_kind="z2_midlayer", anchor_id="Llama-3.2-3B-L8"
    )

    # Train Bridge_In_A & Bridge_In_B for Z1 (fast tensor alignment)
    print("\n=== Training Z1 HostBridge_In (Model A & Model B -> Z1) ===", flush=True)
    z1_in_a, z1_in_a_m = train_bridge_in(
        cache_a["lesson_h_read"], z1_map, train_ids, test_ids,
        host_dim=cache_a["hidden_dim"], canonical_dim=d_z, num_slots=args.num_slots, device=args.device, seed=args.seed,
    )
    z1_in_b, z1_in_b_m = train_bridge_in(
        cache_b["lesson_h_read"], z1_map, train_ids, test_ids,
        host_dim=cache_b["hidden_dim"], canonical_dim=d_z, num_slots=args.num_slots, device=args.device, seed=args.seed,
    )
    print(f"  Z1 Bridge_In_A held-out slot cos = {z1_in_a_m['test_slot_cos']:.4f}", flush=True)
    print(f"  Z1 Bridge_In_B held-out slot cos = {z1_in_b_m['test_slot_cos']:.4f}", flush=True)

    with torch.no_grad():
        z1_from_a = {lid: z1_in_a(cache_a["lesson_h_read"][lid].float().to(args.device)).cpu() for lid in test_ids}
        z1_from_b = {lid: z1_in_b(cache_b["lesson_h_read"][lid].float().to(args.device)).cpu() for lid in test_ids}

    results: dict[str, Any] = {
        "config": vars(args),
        "spec_z1": spec_z1.to_dict(),
        "spec_z2": spec_z2.to_dict(),
        "split": {"train": len(train_ids), "test": len(test_ids), "test_ids": test_ids},
        "bridge_in_metrics": {"z1_a": z1_in_a_m, "z1_b": z1_in_b_m},
        "arms": {},
    }

    # ------------------------------------------------------------------
    # MODEL A PASS: Train Z1 Bridge_Out_A + Z2 (CanonicalEnc_A + Bridge_Out_A)
    # ------------------------------------------------------------------
    print("\n=== Loading Model A (Llama-3.2-3B) for Z1 & Z2 training ===", flush=True)
    model_a, tok_a = _load_model_and_tok(args.model_a, device=args.device)

    print("  [Arm Z1] Training HostBridge_Out_A (Z1 -> Llama-3.2 L14)...", flush=True)
    z1_out_a, z1_out_a_info = train_bridge_out(
        model_a, cache_a, z1_map, train_ids,
        canonical_dim=d_z, num_rows=args.num_rows, epochs=args.epochs, lr=args.lr, device=args.device, seed=args.seed,
    )

    print("  [Arm Z2] Jointly training CanonicalEnc_A + HostBridge_Out_A (H_L1_A -> Z2 -> Llama-3.2 L14)...", flush=True)
    z2_enc_a = HostBridgeIn(
        host_dim=cache_a["hidden_dim"], canonical_dim=d_z, num_slots=args.num_slots, latent_dim=512, num_heads=8
    )
    z2_out_a, z2_out_a_info = train_bridge_out(
        model_a, cache_a, {}, train_ids,
        canonical_dim=d_z, num_rows=args.num_rows, epochs=args.epochs, lr=args.lr,
        joint_encoder=z2_enc_a, device=args.device, seed=args.seed,
    )

    # Freeze CanonicalEnc_A -> extract Z2 canonical vectors for all usable lessons!
    z2_enc_a.eval()
    with torch.no_grad():
        z2_map = {
            r["id"]: z2_enc_a(cache_a["lesson_h_read"][r["id"]].float().to(args.device)).cpu()
            for r in usable
        }

    # Train Model B -> Z2 alignment bridge (for reverse B -> A evaluation!)
    z2_in_b, z2_in_b_m = train_bridge_in(
        cache_b["lesson_h_read"], z2_map, train_ids, test_ids,
        host_dim=cache_b["hidden_dim"], canonical_dim=d_z, num_slots=args.num_slots, device=args.device, seed=args.seed,
    )
    print(f"  Z2 Bridge_In_B (Ministral -> Z2) held-out slot cos = {z2_in_b_m['test_slot_cos']:.4f}", flush=True)
    results["bridge_in_metrics"]["z2_b"] = z2_in_b_m
    with torch.no_grad():
        z2_from_b = {lid: z2_in_b(cache_b["lesson_h_read"][lid].float().to(args.device)).cpu() for lid in test_ids}

    # Evaluate on Model A (receiving from self & from Model B!)
    print("\n=== Evaluating on Model A (Llama-3.2-3B, 24 UNSEEN lessons) ===", flush=True)
    results["arms"]["Z1_DIRECT_A"] = evaluate_arm(
        "Z1_DIRECT_A", model_a, tok_a, cache_a, z1_out_a, z1_map, test_lessons, device=args.device
    )
    results["arms"]["Z1_TRANSFER_B2A"] = evaluate_arm(
        "Z1_TRANSFER_B2A", model_a, tok_a, cache_a, z1_out_a, z1_from_b, test_lessons, device=args.device
    )
    results["arms"]["Z2_SELF_A"] = evaluate_arm(
        "Z2_SELF_A", model_a, tok_a, cache_a, z2_out_a, z2_map, test_lessons, device=args.device
    )
    results["arms"]["Z2_TRANSFER_B2A"] = evaluate_arm(
        "Z2_TRANSFER_B2A", model_a, tok_a, cache_a, z2_out_a, z2_from_b, test_lessons, device=args.device
    )

    snap_store.save_snapshot(
        {
            "z1_in_a": z1_in_a.state_dict(),
            "z1_out_a": z1_out_a.state_dict(),
            "z2_enc_a": z2_enc_a.state_dict(),
            "z2_out_a": z2_out_a.state_dict(),
        },
        tag="stage0_model_a_bridges",
        metrics={"z1_b2a_nll_drop": results["arms"]["Z1_TRANSFER_B2A"]["nll_drop"], "z2_b2a_nll_drop": results["arms"]["Z2_TRANSFER_B2A"]["nll_drop"]},
    )

    del model_a, tok_a
    gc.collect()
    torch.cuda.empty_cache()

    # ------------------------------------------------------------------
    # MODEL B PASS: Train Z1 Bridge_Out_B + Z2 Bridge_Out_B & evaluate A -> B!
    # ------------------------------------------------------------------
    print("\n=== Loading Model B (Ministral-3-3B) for Z1 & Z2 training ===", flush=True)
    model_b, tok_b = _load_model_and_tok(args.model_b, device=args.device)

    print("  [Arm Z1] Training HostBridge_Out_B (Z1 -> Ministral-3 L12, independent of A)...", flush=True)
    z1_out_b, _ = train_bridge_out(
        model_b, cache_b, z1_map, train_ids,
        canonical_dim=d_z, num_rows=args.num_rows, epochs=args.epochs, lr=args.lr, device=args.device, seed=args.seed,
    )

    print("  [Arm Z2] Training HostBridge_Out_B (Z2 -> Ministral-3 L12)...", flush=True)
    z2_out_b, _ = train_bridge_out(
        model_b, cache_b, z2_map, train_ids,
        canonical_dim=d_z, num_rows=args.num_rows, epochs=args.epochs, lr=args.lr, device=args.device, seed=args.seed,
    )

    print("\n=== Evaluating on Model B (Ministral-3-3B, 24 UNSEEN lessons) ===", flush=True)
    results["arms"]["Z1_DIRECT_B"] = evaluate_arm(
        "Z1_DIRECT_B", model_b, tok_b, cache_b, z1_out_b, z1_map, test_lessons, device=args.device
    )
    results["arms"]["Z1_TRANSFER_A2B"] = evaluate_arm(
        "Z1_TRANSFER_A2B", model_b, tok_b, cache_b, z1_out_b, z1_from_a, test_lessons, device=args.device
    )
    results["arms"]["Z1_SHUFFLE_CTRL_B"] = evaluate_arm(
        "Z1_SHUFFLE_CTRL_B", model_b, tok_b, cache_b, z1_out_b, z1_from_a, test_lessons, device=args.device, shuffle_control=True
    )
    results["arms"]["Z2_TRANSFER_A2B"] = evaluate_arm(
        "Z2_TRANSFER_A2B", model_b, tok_b, cache_b, z2_out_b, z2_map, test_lessons, device=args.device
    )
    results["arms"]["Z2_SHUFFLE_CTRL_B"] = evaluate_arm(
        "Z2_SHUFFLE_CTRL_B", model_b, tok_b, cache_b, z2_out_b, z2_map, test_lessons, device=args.device, shuffle_control=True
    )

    snap_store.save_snapshot(
        {
            "z1_in_b": z1_in_b.state_dict(),
            "z1_out_b": z1_out_b.state_dict(),
            "z2_in_b": z2_in_b.state_dict(),
            "z2_out_b": z2_out_b.state_dict(),
        },
        tag="stage0_model_b_bridges",
        metrics={"z1_a2b_nll_drop": results["arms"]["Z1_TRANSFER_A2B"]["nll_drop"], "z2_a2b_nll_drop": results["arms"]["Z2_TRANSFER_A2B"]["nll_drop"]},
    )

    res_path = out_dir / "stage0_results.json"
    with res_path.open("w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\n=== Stage 0 COMPLETE! Full results saved to {res_path} ===", flush=True)


if __name__ == "__main__":
    main()
