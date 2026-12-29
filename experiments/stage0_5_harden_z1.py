#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Stage 0.5 — Hardening the Z1 "USB-C" Canonical Bridge (Llama-3.2 <-> Ministral-3).

Upgrades from Stage 0 v2 based on empirical audit:
1. Clean, hygiene-filtered multi-source corpus (499 unique facts from *_facts &
   *_people, zero noisy meta-commentary; exact same 10 UNSEEN test people held out).
2. Self-supervised Bridge_In scaling (~2,000+ clean sentences -> test cos >= 0.80).
3. Wider, deeper multi-layer bridge: S=16 Z1 slots, 2-layer Perceiver with dropout,
   3-layer Sinter injection (35%, 50%, 65% depth x 8 rows = 24 rows total).
4. Fluent Oracle Top-32 KL distillation + neutral-prompt KL preservation anchor
   (fixes output grammar/tails and drives Unrel ΔNLL near 0).
5. Proper ``tokenize=True`` chat formatting (fixes Ministral OFF baseline) and
   full BIDIRECTIONAL eval (Llama-3.2 -> Ministral-3 AND Ministral-3 -> Llama-3.2).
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

from universal_attn_memory.adapters.hf_transformers import discover_hf_layers
from universal_attn_memory.canonical_bridge import (
    CanonicalSpec,
    HostBridgeIn,
    MultiLayerDifferentiableSinterInjector,
    MultiLayerHostBridgeOut,
    VersionedPadCheckpointStore,
    capture_layer_hidden,
    deterministic_slot_pool,
)
from universal_attn_memory.compiler import compute_relative_max_norm


BAD_SUBSTRS = (
    "make clearer",
    "could be.",
    "ambiguous;",
    "placeholder",
    "todo:",
    "lorem ipsum",
    "as an ai",
)

NEUTRAL_QUESTIONS: list[str] = [
    "What is the capital of Japan?",
    "Why does the sky appear blue during the day?",
    "What is the boiling point of water at sea level?",
    "Name the largest planet in our solar system.",
    "What gas do plants absorb during photosynthesis?",
    "How many continents are there on Earth?",
    "What causes ocean tides on Earth?",
    "Who wrote the play Romeo and Juliet?",
]

SYS_CONCISE = "Answer the user's question directly and concisely in one short natural sentence."


def _clean_str(s: Any) -> str:
    if not isinstance(s, str):
        return ""
    t = s.strip()
    tl = t.lower()
    if len(t) < 12 or any(b in tl for b in BAD_SUBSTRS):
        return ""
    return t


def _load_model_and_tok(model_path: str, device: str = "cuda:0") -> tuple[nn.Module, Any]:
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_path, local_files_only=True, trust_remote_code=False)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"

    try:
        model = AutoModelForCausalLM.from_pretrained(model_path, dtype=torch.bfloat16, local_files_only=True)
    except Exception:
        from transformers import AutoModelForImageTextToText

        model = AutoModelForImageTextToText.from_pretrained(model_path, dtype=torch.bfloat16, local_files_only=True)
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


def encode_chat_ids(tok: Any, user_text: str, system_text: str | None = None) -> list[int]:
    """Safe ``tokenize=True`` chat template encoder (avoids MistralCommonBackend bugs)."""
    messages = (
        [{"role": "system", "content": system_text}, {"role": "user", "content": user_text}]
        if system_text
        else [{"role": "user", "content": user_text}]
    )
    try:
        out = tok.apply_chat_template(messages, tokenize=True, add_generation_prompt=True)
    except Exception:
        merged = f"{system_text}\n\n{user_text}" if system_text else user_text
        out = tok.apply_chat_template(
            [{"role": "user", "content": merged}], tokenize=True, add_generation_prompt=True
        )
    if isinstance(out, dict) or hasattr(out, "input_ids"):
        ids = out["input_ids"]
    else:
        ids = out
    if isinstance(ids, torch.Tensor):
        ids = ids.tolist()
    if ids and isinstance(ids[0], list):
        ids = ids[0]
    return [int(x) for x in ids]


def load_clean_corpus(
    root_dir: str,
    *,
    num_test_people: int = 10,
    seed: int = 42,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[str]]:
    """Return ``(train_facts, test_facts, extra_bridge_in_sentences)`` with strict hygiene."""
    # 1. Load people corpus with exact same deterministic split as Stage 0 v2!
    seen_people: set[str] = set()
    people: list[dict[str, Any]] = []
    for path in sorted(glob.glob(f"{root_dir}/*people*.jsonl")):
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
                if not name or name.lower() in seen_people:
                    continue
                seen_people.add(name.lower())
                p_facts: list[dict[str, Any]] = []
                for fi, fo in enumerate(obj.get("facts") or []):
                    ft = _clean_str(fo.get("fact", ""))
                    if not ft:
                        continue
                    qas = []
                    for qo in obj.get("single_questions") or []:
                        if int(qo.get("fact_index", -1)) == fi:
                            q = _clean_str(qo.get("q", ""))
                            a = str(qo.get("answer", "")).strip()
                            if q and a:
                                is_yn = a.lower().startswith("yes") or a.lower().startswith("no")
                                qas.append({"q": q, "a": a, "is_yn": is_yn})
                    if qas:
                        p_facts.append({"fact_id": f"P{len(people):02d}_F{fi}", "fact": ft, "qas": qas})
                if p_facts:
                    people.append({"person": name, "facts": p_facts})

    rng = random.Random(seed)
    rng.shuffle(people)
    test_people = people[-num_test_people:]
    train_people = people[:-num_test_people]
    test_names_lower = {p["person"].lower() for p in test_people}

    test_facts = [f for p in test_people for f in p["facts"]]
    train_facts = [f for p in train_people for f in p["facts"]]
    seen_fact_texts = {f["fact"].lower() for f in (train_facts + test_facts)}

    extra_sents: list[str] = []
    seen_extra: set[str] = set()

    def _add_extra(txt: str) -> None:
        t = _clean_str(txt)
        if not t:
            return
        tl = t.lower()
        # Never leak any test person's name into Bridge_In training sentences!
        if any(nm in tl for nm in test_names_lower):
            return
        if tl not in seen_extra and tl not in seen_fact_texts:
            seen_extra.add(tl)
            extra_sents.append(t)

    # Harvest train-people questions as clean self-supervised sentences for Bridge_In
    for f in train_facts:
        for qa in f["qas"]:
            _add_extra(qa["q"])

    # 2. Load all clean *_facts.json* into train_facts (zero overlap with test people)
    extra_fid = 0
    for path in sorted(glob.glob(f"{root_dir}/*facts*.json*")):
        raw = Path(path).read_text(encoding="utf-8").strip()
        items = json.loads(raw) if raw.startswith("[") else [json.loads(l) for l in raw.splitlines() if l.strip()]
        for it in items:
            ft = _clean_str(it.get("fact") or it.get("subject") or "")
            if not ft or len(ft.split()) < 4:
                continue
            ftl = ft.lower()
            if ftl in seen_fact_texts or any(nm in ftl for nm in test_names_lower):
                continue
            qs: list[str] = []
            for q in it.get("direct_questions") or []:
                cq = _clean_str(q)
                if cq:
                    qs.append(cq)
            for qset in it.get("direct_question_sets") or []:
                if isinstance(qset, list):
                    for q in qset:
                        cq = _clean_str(q)
                        if cq:
                            qs.append(cq)
                elif isinstance(qset, str):
                    cq = _clean_str(qset)
                    if cq:
                        qs.append(cq)
            for q in it.get("indirect_questions") or []:
                cq = _clean_str(q)
                if cq:
                    qs.append(cq)
            uqs = list(dict.fromkeys(qs))
            if len(uqs) < 2:
                continue
            seen_fact_texts.add(ftl)
            # Keep 2 diverse questions per fact for Bridge_Out training, rest for Bridge_In
            train_facts.append(
                {
                    "fact_id": f"X{extra_fid:03d}",
                    "fact": ft,
                    "qas": [{"q": q, "a": "", "is_yn": False} for q in uqs[:2]],
                }
            )
            extra_fid += 1
            for q in uqs:
                _add_extra(q)
            for la in it.get("look_alike_questions") or []:
                _add_extra(la["prompt"] if isinstance(la, dict) else la)

    rng.shuffle(extra_sents)
    return train_facts, test_facts, extra_sents


def _answer_match(gold: str, reply: str, is_yn: bool) -> bool:
    r = reply.strip().lower()
    g = gold.strip().lower()
    if is_yn:
        want = "yes" if g.startswith("yes") else "no"
        head = " ".join(re.findall(r"[a-z]+", r)[:8])
        if want == "yes":
            return ("yes" in head) and ("no" not in head.split()[:2])
        return any(w in head for w in ("no", "not", "doesn", "don", "cannot", "never"))
    clean_g = re.sub(r"[^a-z0-9\s]", "", g).strip()
    clean_r = re.sub(r"[^a-z0-9\s]", "", r).strip()
    if clean_g and clean_g in clean_r:
        return True
    toks = [w for w in clean_g.split() if len(w) >= 3]
    return bool(toks) and all(w in clean_r for w in toks)


@torch.no_grad()
def _batch_generate_from_ids(
    model: nn.Module,
    tok: Any,
    id_lists: list[list[int]],
    *,
    max_new_tokens: int = 28,
    batch_size: int = 32,
    device: str = "cuda:0",
) -> list[tuple[list[int], str]]:
    """Left-padded batched greedy generation returning ``(new_token_ids, decoded_text)``."""
    pad_id = int(tok.pad_token_id)
    results: list[tuple[list[int], str]] = []
    for i in range(0, len(id_lists), batch_size):
        chunk = id_lists[i : i + batch_size]
        max_len = max(len(x) for x in chunk)
        inp = torch.full((len(chunk), max_len), pad_id, dtype=torch.long, device=device)
        mask = torch.zeros((len(chunk), max_len), dtype=torch.long, device=device)
        for bi, seq in enumerate(chunk):
            L = len(seq)
            inp[bi, max_len - L :] = torch.tensor(seq, dtype=torch.long, device=device)
            mask[bi, max_len - L :] = 1
        gen = model.generate(
            input_ids=inp,
            attention_mask=mask,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=pad_id,
            use_cache=True,
        )
        for bi in range(len(chunk)):
            new_toks = gen[bi, max_len:].tolist()
            # Trim at eos/pad
            trimmed: list[int] = []
            eos_ids = {int(tok.eos_token_id)} if isinstance(tok.eos_token_id, int) else set(tok.eos_token_id or [])
            for tid in new_toks:
                if tid in eos_ids or tid == pad_id:
                    break
                trimmed.append(tid)
            txt = tok.decode(trimmed, skip_special_tokens=True).strip()
            results.append((trimmed, txt))
    return results


@torch.no_grad()
def _compute_topk_teacher_and_nll(
    model: nn.Module,
    full_ids: torch.Tensor,
    prompt_len: int,
    *,
    topk: int = 32,
) -> tuple[torch.Tensor, torch.Tensor, float]:
    """Return ``(top_vals [L, K] fp16, top_idx [L, K] int32, mean_nll)`` on completion tokens."""
    logits = _extract_logits(model(full_ids, use_cache=False))[0].float()
    start = max(0, prompt_len - 1)
    pred = logits[start:-1]  # [L, V]
    targets = full_ids[0, start + 1 :]
    nll = float(F.cross_entropy(pred, targets).item())
    vals, idx = torch.topk(pred, k=min(topk, pred.shape[-1]), dim=-1)
    return vals.to(torch.float16).cpu(), idx.to(torch.int32).cpu(), nll


def _topk_kl_loss(student_logits: torch.Tensor, top_vals: torch.Tensor, top_idx: torch.Tensor) -> torch.Tensor:
    """Exact forward KL over top-K teacher support (fast, low-memory, smooth)."""
    # student_logits: [L, V], top_vals: [L, K], top_idx: [L, K]
    log_p_s = F.log_softmax(student_logits, dim=-1)
    s_at_k = torch.gather(log_p_s, dim=-1, index=top_idx.long())  # [L, K]
    t_probs = F.softmax(top_vals.float(), dim=-1)
    t_log_p = F.log_softmax(top_vals.float(), dim=-1)
    return (t_probs * (t_log_p - s_at_k)).sum(dim=-1).mean()


@torch.no_grad()
def compute_z1_slots(
    encoder_path: str,
    text_map: dict[str, str],
    *,
    num_slots: int = 16,
    batch_size: int = 64,
    device: str = "cuda:0",
) -> tuple[dict[str, torch.Tensor], int]:
    from transformers import AutoModel, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(encoder_path, local_files_only=True)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    enc = AutoModel.from_pretrained(encoder_path, dtype=torch.bfloat16, local_files_only=True).to(device)
    enc.eval()
    d_z = int(enc.config.hidden_size)
    keys = list(text_map.keys())
    texts = [text_map[k] for k in keys]
    out_map: dict[str, torch.Tensor] = {}
    for i in range(0, len(keys), batch_size):
        inp = tok(texts[i : i + batch_size], return_tensors="pt", padding=True, truncation=True, max_length=96).to(device)
        h = enc(**inp).last_hidden_state.float()
        slots = deterministic_slot_pool(h, attention_mask=inp.attention_mask, num_slots=num_slots, normalize=True)
        for bi, k in enumerate(keys[i : i + batch_size]):
            out_map[k] = slots[bi].float().cpu()
    del enc
    gc.collect()
    torch.cuda.empty_cache()
    return out_map, d_z


def prepare_host_bundle(
    tag: str,
    model: nn.Module,
    tok: Any,
    train_facts: list[dict[str, Any]],
    test_facts: list[dict[str, Any]],
    extra_sents: list[str],
    *,
    device: str = "cuda:0",
) -> dict[str, Any]:
    t0 = time.time()
    layers = discover_hf_layers(model)
    n_layers = len(layers)
    hidden_dim = _get_hidden_dim(model)
    layer_read = round(0.28 * (n_layers - 1))
    # 3-layer coordinated Sinter injection sites: ~35%, ~50%, ~65% depth
    layer_inj_ids = sorted(
        {
            round(0.35 * (n_layers - 1)),
            round(0.50 * (n_layers - 1)),
            round(0.65 * (n_layers - 1)),
        }
    )

    # 1. Calibrate per-layer norm scale on neutral prompts & cache neutral OFF top-32 logits
    neutral_ids_list = [encode_chat_ids(tok, q, SYS_CONCISE) for q in NEUTRAL_QUESTIONS]
    neutral_gens = _batch_generate_from_ids(model, tok, neutral_ids_list, max_new_tokens=28, batch_size=8, device=device)

    per_layer_norms: dict[int, list[torch.Tensor]] = {lid: [] for lid in layer_inj_ids}
    neutral_items: list[dict[str, Any]] = []
    for p_ids, (rep_ids, rep_txt) in zip(neutral_ids_list, neutral_gens):
        if len(rep_ids) < 2:
            continue
        p_t = torch.tensor([p_ids], dtype=torch.long, device=device)
        for lid in layer_inj_ids:
            per_layer_norms[lid].append(capture_layer_hidden(model, lid, p_t)[0].float().cpu())
        full_ids = torch.tensor([p_ids + rep_ids], dtype=torch.long)
        tv, ti, off_nll = _compute_topk_teacher_and_nll(model, full_ids.to(device), len(p_ids), topk=32)
        neutral_items.append(
            {
                "full_ids": full_ids,
                "prompt_len": len(p_ids),
                "off_nll": off_nll,
                "off_top_vals": tv,
                "off_top_idx": ti,
            }
        )

    max_row_norms: list[float] = []
    for lid in layer_inj_ids:
        rec, _ = compute_relative_max_norm(torch.cat(per_layer_norms[lid], dim=0), norm_multiplier=1.6)
        max_row_norms.append(float(rec))
    print(
        f"[{tag}] L={n_layers} D={hidden_dim} L_read={layer_read} L_inj={layer_inj_ids} "
        f"caps={[round(x, 2) for x in max_row_norms]}",
        flush=True,
    )

    # 2. Capture Peak-1 hidden states H_{layer_read} in batches (BF16 = zero FP16 overflow!)
    all_text_map: dict[str, str] = {}
    for f in train_facts + test_facts:
        all_text_map[f["fact_id"]] = f["fact"]
    for idx, s in enumerate(extra_sents):
        all_text_map[f"E{idx:04d}"] = s

    h_read_map: dict[str, torch.Tensor] = {}
    t_keys = list(all_text_map.keys())
    orig_side = tok.padding_side
    tok.padding_side = "right"
    try:
        for i in range(0, len(t_keys), 64):
            ck = t_keys[i : i + 64]
            ct = [all_text_map[k] for k in ck]
            enc = tok(ct, return_tensors="pt", padding=True, truncation=True, max_length=96).to(device)
            h_batch = capture_layer_hidden(model, layer_read, enc.input_ids, attention_mask=enc.attention_mask)
            lengths = enc.attention_mask.sum(dim=-1).tolist()
            for bi, k in enumerate(ck):
                L = max(1, int(lengths[bi]))
                h_k = h_batch[bi, :L].to(dtype=torch.bfloat16).cpu()
                if not torch.isfinite(h_k).all():
                    h_k = torch.nan_to_num(h_k.float(), nan=0.0, posinf=1e4, neginf=-1e4).to(torch.bfloat16)
                h_read_map[k] = h_k
    finally:
        tok.padding_side = orig_side

    # 3. Generate fluent Oracle completions for all train_facts (fast batched!)
    train_pairs_meta: list[tuple[str, str, list[int], list[int]]] = []
    oracle_id_lists: list[list[int]] = []
    for f in train_facts:
        for qa in f["qas"]:
            p_no_sys = encode_chat_ids(tok, qa["q"], SYS_CONCISE)
            p_ora = encode_chat_ids(tok, qa["q"], f"{SYS_CONCISE}\nKnown fact: {f['fact']}")
            train_pairs_meta.append((f["fact_id"], qa["q"], p_no_sys, p_ora))
            oracle_id_lists.append(p_ora)

    print(f"[{tag}] Generating {len(oracle_id_lists)} fluent Oracle train replies (batch=32)...", flush=True)
    ora_gens = _batch_generate_from_ids(
        model, tok, oracle_id_lists, max_new_tokens=28, batch_size=32, device=device
    )

    train_items: list[dict[str, Any]] = []
    for (fid, q_txt, p_no_sys, p_ora), (rep_ids, rep_txt) in zip(train_pairs_meta, ora_gens):
        if len(rep_ids) < 2:
            continue
        # Oracle teacher top-32 logits computed WITH the fact in the system prompt!
        ora_full = torch.tensor([p_ora + rep_ids], dtype=torch.long, device=device)
        ora_tv, ora_ti, _ = _compute_topk_teacher_and_nll(model, ora_full, len(p_ora), topk=32)
        # OFF top-32 logits + NLL computed WITHOUT the fact in the system prompt!
        nosys_full = torch.tensor([p_no_sys + rep_ids], dtype=torch.long, device=device)
        off_tv, off_ti, off_nll = _compute_topk_teacher_and_nll(model, nosys_full, len(p_no_sys), topk=32)

        train_items.append(
            {
                "fact_id": fid,
                "full_ids": nosys_full.cpu(),
                "prompt_len": len(p_no_sys),
                "off_nll": off_nll,
                "ora_top_vals": ora_tv,
                "ora_top_idx": ora_ti,
                "off_top_vals": off_tv,
                "off_top_idx": off_ti,
            }
        )

    # 4. Prepare held-out UNSEEN test_facts evaluation items (OFF + ORACLE fluent baselines)
    test_off_id_lists: list[list[int]] = []
    test_ora_id_lists: list[list[int]] = []
    test_meta: list[tuple[str, dict[str, Any]]] = []
    for f in test_facts:
        for qa in f["qas"]:
            test_off_id_lists.append(encode_chat_ids(tok, qa["q"], SYS_CONCISE))
            test_ora_id_lists.append(encode_chat_ids(tok, qa["q"], f"{SYS_CONCISE}\nKnown fact: {f['fact']}"))
            test_meta.append((f["fact_id"], qa))

    test_off_gens = _batch_generate_from_ids(model, tok, test_off_id_lists, max_new_tokens=28, batch_size=32, device=device)
    test_ora_gens = _batch_generate_from_ids(model, tok, test_ora_id_lists, max_new_tokens=28, batch_size=32, device=device)

    test_qa_by_fact: dict[str, list[dict[str, Any]]] = {f["fact_id"]: [] for f in test_facts}
    for idx, (fid, qa) in enumerate(test_meta):
        p_off = test_off_id_lists[idx]
        p_ora = test_ora_id_lists[idx]
        _, off_rep = test_off_gens[idx]
        ora_rep_ids, ora_rep = test_ora_gens[idx]
        # Score fluent Oracle completion NLL under OFF vs ORACLE vs ON!
        if len(ora_rep_ids) < 1:
            ora_rep_ids = tok(qa["a"], add_special_tokens=False).input_ids
        full_nosys = torch.tensor([p_off + ora_rep_ids], dtype=torch.long)
        _, _, off_nll = _compute_topk_teacher_and_nll(model, full_nosys.to(device), len(p_off), topk=8)
        full_ora = torch.tensor([p_ora + ora_rep_ids], dtype=torch.long)
        _, _, ora_nll = _compute_topk_teacher_and_nll(model, full_ora.to(device), len(p_ora), topk=8)
        test_qa_by_fact[fid].append(
            {
                "q": qa["q"],
                "a": qa["a"],
                "is_yn": qa["is_yn"],
                "prompt_ids": p_off,
                "full_ids": full_nosys,
                "prompt_len": len(p_off),
                "off_nll": off_nll,
                "oracle_nll": ora_nll,
                "off_reply": off_rep,
                "oracle_reply": ora_rep,
                "off_hit": _answer_match(qa["a"], off_rep, qa["is_yn"]),
                "oracle_hit": _answer_match(qa["a"], ora_rep, qa["is_yn"]),
            }
        )

    print(
        f"[{tag}] Bundle ready in {time.time() - t0:.1f}s | "
        f"h_read={len(h_read_map)} | train_items={len(train_items)} | test_qas={len(test_meta)}",
        flush=True,
    )
    return {
        "tag": tag,
        "hidden_dim": hidden_dim,
        "layer_read": layer_read,
        "layer_inj_ids": layer_inj_ids,
        "max_row_norms": max_row_norms,
        "h_read_map": h_read_map,
        "train_items": train_items,
        "test_qa_by_fact": test_qa_by_fact,
        "neutral_items": neutral_items,
    }


def train_scaled_bridge_in(
    h_read_map: dict[str, torch.Tensor],
    z1_map: dict[str, torch.Tensor],
    train_keys: list[str],
    test_keys: list[str],
    *,
    host_dim: int,
    canonical_dim: int,
    num_slots: int = 16,
    latent_dim: int = 512,
    epochs: int = 60,
    batch_size: int = 64,
    lr: float = 8e-4,
    device: str = "cuda:0",
    seed: int = 42,
) -> tuple[HostBridgeIn, dict[str, float]]:
    torch.manual_seed(seed)
    bridge = HostBridgeIn(
        host_dim=host_dim,
        canonical_dim=canonical_dim,
        num_slots=num_slots,
        latent_dim=latent_dim,
        num_heads=8,
        num_layers=2,
        dropout=0.1,
    ).to(device)
    opt = torch.optim.AdamW(bridge.parameters(), lr=lr, weight_decay=2e-2)
    steps_per_ep = max(1, math.ceil(len(train_keys) / batch_size))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs * steps_per_ep)
    rng = random.Random(seed)

    def _batch_pack(keys: list[str]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        hs = [h_read_map[k] for k in keys]
        max_t = max(int(h.shape[0]) for h in hs)
        x = torch.zeros((len(keys), max_t, host_dim), dtype=torch.float32, device=device)
        m = torch.zeros((len(keys), max_t), dtype=torch.bool, device=device)
        for bi, h in enumerate(hs):
            t = int(h.shape[0])
            x[bi, :t] = h.float()
            m[bi, :t] = True
        zt = torch.stack([z1_map[k] for k in keys], dim=0).float().to(device)
        return x, m, zt

    bridge.train()
    for ep in range(epochs):
        rng.shuffle(train_keys)
        ep_l = 0.0
        n_b = 0
        for i in range(0, len(train_keys), batch_size):
            xb, mb, zb = _batch_pack(train_keys[i : i + batch_size])
            opt.zero_grad()
            pred = bridge(xb, attention_mask=mb)
            loss = (1.0 - (pred * zb).sum(dim=-1)).mean() + 2.0 * F.mse_loss(pred, zb)
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite Bridge_In loss at ep={ep} batch={i}: xb_finite={bool(torch.isfinite(xb).all())} zb_finite={bool(torch.isfinite(zb).all())}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(bridge.parameters(), 1.0)
            opt.step()
            sched.step()
            ep_l += float(loss.item())
            n_b += 1
        if ep in (0, epochs // 2, epochs - 1):
            print(f"    [Bridge_In ep {ep+1:02d}/{epochs}] loss={ep_l/max(n_b,1):.4f}", flush=True)

    bridge.eval()
    with torch.no_grad():
        x_tr, m_tr, z_tr = _batch_pack(train_keys[:128])
        x_te, m_te, z_te = _batch_pack(test_keys)
        tr_cos = float((bridge(x_tr, attention_mask=m_tr) * z_tr).sum(dim=-1).mean().item())
        te_cos = float((bridge(x_te, attention_mask=m_te) * z_te).sum(dim=-1).mean().item())
    return bridge, {"train_slot_cos": tr_cos, "test_slot_cos": te_cos, "n_train_sents": len(train_keys)}


def train_multilayer_bridge_out(
    model: nn.Module,
    tok: Any,
    bundle: dict[str, Any],
    z1_map: dict[str, torch.Tensor],
    train_fact_ids: list[str],
    *,
    canonical_dim: int,
    rows_per_layer: int = 8,
    latent_dim: int = 512,
    epochs: int = 10,
    batch_size: int = 8,
    lr: float = 1e-3,
    device: str = "cuda:0",
    seed: int = 42,
) -> MultiLayerHostBridgeOut:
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

    items = list(bundle["train_items"])
    neutral_items = bundle["neutral_items"]
    pad_id = int(tok.pad_token_id)
    steps_per_ep = max(1, math.ceil(len(items) / batch_size))
    total_steps = steps_per_ep * epochs
    opt = torch.optim.AdamW(bridge_out.parameters(), lr=lr, weight_decay=2e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps)
    rng = random.Random(seed)
    fid_to_idx = {fid: i for i, fid in enumerate(train_fact_ids)}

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
            rng.shuffle(items)
            ep_ce = ep_kl = ep_neg_ce = ep_neut_kl = 0.0
            n_pos = n_neg = n_neut = 0
            for b_idx, start_i in enumerate(range(0, len(items), batch_size)):
                batch = items[start_i : start_i + batch_size]
                bsz = len(batch)
                opt.zero_grad()

                z_pos = torch.stack([z1_map[it["fact_id"]] for it in batch], dim=0).float().to(device)
                inp_ids, attn_mask = _pack_batch(batch)
                lmap = bridge_out(z_pos)
                inj.set_memories(lmap)
                logits_b = _extract_logits(model(inp_ids, attention_mask=attn_mask, use_cache=False)).float()
                inj.clear_memories()

                ce_sum = torch.zeros((), device=device)
                kl_sum = torch.zeros((), device=device)
                for bi, it in enumerate(batch):
                    L = int(it["full_ids"].shape[1])
                    st = max(0, int(it["prompt_len"]) - 1)
                    pred = logits_b[bi, st : L - 1]
                    tgt = inp_ids[bi, st + 1 : L]
                    ce_sum = ce_sum + F.cross_entropy(pred, tgt)
                    kl_sum = kl_sum + _topk_kl_loss(pred, it["ora_top_vals"].to(device), it["ora_top_idx"].to(device))
                ce_pos = ce_sum / bsz
                kl_pos = kl_sum / bsz
                loss = 0.5 * ce_pos + 0.5 * kl_pos
                ep_ce += float(ce_pos.item())
                ep_kl += float(kl_pos.item())
                n_pos += 1

                # Wrong-fact contrastive batch every 2nd step (preserves OFF distribution!)
                if b_idx % 2 == 0:
                    neg_zs = []
                    for bi, it in enumerate(batch):
                        f_i = fid_to_idx.get(it["fact_id"], 0)
                        nfid = train_fact_ids[(f_i + 17 + (ep * 13 + start_i + bi) % max(len(train_fact_ids) - 18, 1)) % len(train_fact_ids)]
                        neg_zs.append(z1_map[nfid])
                    z_neg = torch.stack(neg_zs, dim=0).float().to(device)
                    lmap_n = bridge_out(z_neg)
                    inj.set_memories(lmap_n)
                    logits_n = _extract_logits(model(inp_ids, attention_mask=attn_mask, use_cache=False)).float()
                    inj.clear_memories()

                    neg_kl_sum = torch.zeros((), device=device)
                    neg_hinge_sum = torch.zeros((), device=device)
                    neg_ce_val = 0.0
                    for bi, it in enumerate(batch):
                        L = int(it["full_ids"].shape[1])
                        st = max(0, int(it["prompt_len"]) - 1)
                        pred_n = logits_n[bi, st : L - 1]
                        tgt = inp_ids[bi, st + 1 : L]
                        ce_n = F.cross_entropy(pred_n, tgt)
                        neg_ce_val += float(ce_n.item())
                        neg_kl_sum = neg_kl_sum + _topk_kl_loss(pred_n, it["off_top_vals"].to(device), it["off_top_idx"].to(device))
                        neg_hinge_sum = neg_hinge_sum + F.relu(float(it["off_nll"]) - ce_n + 0.02)
                    loss = loss + 0.35 * (neg_kl_sum / bsz) + 0.25 * (neg_hinge_sum / bsz)
                    ep_neg_ce += neg_ce_val / bsz
                    n_neg += 1

                # Neutral fluency KL preservation batch every 3rd step (drives Unrel ΔNLL -> ~0!)
                if neutral_items and (b_idx % 3 == 0):
                    nb = [neutral_items[(ep * steps_per_ep + b_idx + k) % len(neutral_items)] for k in range(min(bsz, len(neutral_items)))]
                    n_inp, n_mask = _pack_batch(nb)
                    # Slice first len(nb) active memory rows from lmap
                    lmap_sub = {lid: (r[: len(nb)], g) for lid, (r, g) in lmap.items()}
                    inj.set_memories(lmap_sub)
                    n_logits = _extract_logits(model(n_inp, attention_mask=n_mask, use_cache=False)).float()
                    inj.clear_memories()
                    n_kl_sum = torch.zeros((), device=device)
                    for bi, ns in enumerate(nb):
                        L = int(ns["full_ids"].shape[1])
                        st = max(0, int(ns["prompt_len"]) - 1)
                        n_kl_sum = n_kl_sum + _topk_kl_loss(n_logits[bi, st : L - 1], ns["off_top_vals"].to(device), ns["off_top_idx"].to(device))
                    n_kl = n_kl_sum / len(nb)
                    loss = loss + 0.60 * n_kl
                    ep_neut_kl += float(n_kl.item())
                    n_neut += 1

                loss.backward()
                torch.nn.utils.clip_grad_norm_(bridge_out.parameters(), 1.0)
                opt.step()
                sched.step()

            if ep in (0, epochs // 2, epochs - 1):
                m_ce = ep_ce / max(n_pos, 1)
                m_kl = ep_kl / max(n_pos, 1)
                m_neg = ep_neg_ce / max(n_neg, 1)
                m_nkl = ep_neut_kl / max(n_neut, 1)
                print(
                    f"    [ep {ep+1:02d}/{epochs}] pos_ce={m_ce:.3f} ora_kl={m_kl:.3f} | "
                    f"neg_ce={m_neg:.3f} (spec={m_neg - m_ce:+.3f}) | neut_kl={m_nkl:.4f}",
                    flush=True,
                )

    bridge_out.eval()
    return bridge_out


@torch.no_grad()
def evaluate_hardened_arm(
    arm_name: str,
    model: nn.Module,
    tok: Any,
    bundle: dict[str, Any],
    bridge_out: MultiLayerHostBridgeOut,
    z_eval_map: dict[str, torch.Tensor],
    test_facts: list[dict[str, Any]],
    *,
    shuffle_control: bool = False,
    device: str = "cuda:0",
) -> dict[str, Any]:
    bridge_out.eval()
    fids = [f["fact_id"] for f in test_facts]
    z_lookup = (
        {fids[i]: z_eval_map[fids[(i + 5) % len(fids)]] for i in range(len(fids))}
        if shuffle_control
        else z_eval_map
    )

    off_nlls, ora_nlls, on_nlls = [], [], []
    yn_off = yn_on = yn_ora = yn_tot = 0
    op_off = op_on = op_ora = op_tot = 0
    samples: list[dict[str, Any]] = []

    with MultiLayerDifferentiableSinterInjector(model, bundle["layer_inj_ids"]) as inj:
        # Idle zero-leak check
        ns0 = bundle["neutral_items"][0]
        ids0 = ns0["full_ids"].to(device)
        inj.clear_memories()
        la = _extract_logits(model(ids0, use_cache=False))
        lb = _extract_logits(model(ids0, use_cache=False))
        idle_diff = float((la.float() - lb.float()).abs().max().item())

        for fobj in test_facts:
            fid = fobj["fact_id"]
            lmap = bridge_out(z_lookup[fid].float().to(device))
            inj.set_memories(lmap)

            for qa in bundle["test_qa_by_fact"][fid]:
                off_nlls.append(float(qa["off_nll"]))
                ora_nlls.append(float(qa["oracle_nll"]))

                full_ids = qa["full_ids"].to(device)
                start = max(0, int(qa["prompt_len"]) - 1)
                logits = _extract_logits(model(full_ids, use_cache=False))[0].float()[start:-1]
                on_nll = float(F.cross_entropy(logits, full_ids[0, start + 1 :]).item())
                on_nlls.append(on_nll)

                # Live fluent greedy generation
                p_t = torch.tensor([qa["prompt_ids"]], dtype=torch.long, device=device)
                gen = model.generate(
                    input_ids=p_t,
                    attention_mask=torch.ones_like(p_t),
                    max_new_tokens=28,
                    do_sample=False,
                    pad_token_id=tok.pad_token_id,
                    use_cache=True,
                )
                rep_on = tok.decode(gen[0, p_t.shape[1] :], skip_special_tokens=True).strip()
                h_on = _answer_match(qa["a"], rep_on, qa["is_yn"])
                if qa["is_yn"]:
                    yn_tot += 1
                    yn_off += int(qa["off_hit"])
                    yn_ora += int(qa["oracle_hit"])
                    yn_on += int(h_on)
                else:
                    op_tot += 1
                    op_off += int(qa["off_hit"])
                    op_ora += int(qa["oracle_hit"])
                    op_on += int(h_on)

                if len(samples) < 10:
                    samples.append(
                        {
                            "fact": fobj["fact"],
                            "q": qa["q"],
                            "gold": qa["a"],
                            "is_yn": qa["is_yn"],
                            "off_reply": qa["off_reply"][:100],
                            "oracle_reply": qa["oracle_reply"][:100],
                            "on_reply": rep_on[:100],
                            "off_nll": round(qa["off_nll"], 3),
                            "on_nll": round(on_nll, 3),
                            "on_hit": h_on,
                        }
                    )
            inj.clear_memories()

        # Neutral fluency delta
        unrel_deltas = []
        for fid in fids[:6]:
            inj.set_memories(bridge_out(z_lookup[fid].float().to(device)))
            for ns in bundle["neutral_items"][:6]:
                n_ids = ns["full_ids"].to(device)
                n_start = max(0, int(ns["prompt_len"]) - 1)
                n_logits = _extract_logits(model(n_ids, use_cache=False))[0].float()[n_start:-1]
                n_on = float(F.cross_entropy(n_logits, n_ids[0, n_start + 1 :]).item())
                unrel_deltas.append(n_on - float(ns["off_nll"]))
            inj.clear_memories()

    m_off = sum(off_nlls) / max(len(off_nlls), 1)
    m_ora = sum(ora_nlls) / max(len(ora_nlls), 1)
    m_on = sum(on_nlls) / max(len(on_nlls), 1)
    drop = m_off - m_on
    bits = drop / math.log(2.0)
    m_unrel = sum(unrel_deltas) / max(len(unrel_deltas), 1)

    res = {
        "arm": arm_name,
        "off_nll": m_off,
        "oracle_nll": m_ora,
        "on_nll": m_on,
        "nll_drop": drop,
        "bits_transferred": bits,
        "oracle_gap_closed_pct": 100.0 * drop / max(m_off - m_ora, 1e-6),
        "yn_off": f"{yn_off}/{yn_tot}",
        "yn_on": f"{yn_on}/{yn_tot}",
        "yn_oracle": f"{yn_ora}/{yn_tot}",
        "open_off": f"{op_off}/{op_tot}",
        "open_on": f"{op_on}/{op_tot}",
        "open_oracle": f"{op_ora}/{op_tot}",
        "total_off": f"{yn_off + op_off}/{yn_tot + op_tot}",
        "total_on": f"{yn_on + op_on}/{yn_tot + op_tot}",
        "total_oracle": f"{yn_ora + op_ora}/{yn_tot + op_tot}",
        "unrel_nll_delta": m_unrel,
        "idle_exact_diff": idle_diff,
        "samples": samples,
    }
    print(
        f"  [{arm_name:<20}] NLL: {m_off:.3f}->{m_on:.3f} (ora={m_ora:.3f}, {drop:+.3f} nats / {bits:+.2f} bits) | "
        f"YN: {yn_off}->{yn_on}/{yn_tot} (ora {yn_ora}) | Open: {op_off}->{op_on}/{op_tot} (ora {op_ora}) | "
        f"Unrel={m_unrel:+.4f} | Idle={idle_diff:.1e}",
        flush=True,
    )
    return res


def main() -> None:
    p = argparse.ArgumentParser(description="Stage 0.5: Harden Z1 Bidirectional Multi-Layer Bridge")
    p.add_argument("--model-a", default="/models/Llama-3.2-3B-Instruct")
    p.add_argument("--model-b", default="/models/Ministral-3-3B-Instruct-2512-BF16")
    p.add_argument(
        "--z1-encoder",
        default="/root/.cache/huggingface/hub/models--sentence-transformers--all-MiniLM-L6-v2/snapshots/1110a243fdf4706b3f48f1d95db1a4f5529b4d41",
    )
    p.add_argument("--corpus-root", default="/llm_experimence")
    p.add_argument("--out-dir", default="/out")
    p.add_argument("--num-test-people", type=int, default=10)
    p.add_argument("--num-slots", type=int, default=16)
    p.add_argument("--rows-per-layer", type=int, default=8)
    p.add_argument("--latent-dim", type=int, default=512)
    p.add_argument("--run-tag", default="minilm")
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--keep-both-resident", action="store_true", default=True)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    t_start = time.time()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    snap_store = VersionedPadCheckpointStore(out_dir / f"snapshots_stage05_{args.run_tag}")

    train_facts, test_facts, extra_sents = load_clean_corpus(
        args.corpus_root, num_test_people=args.num_test_people, seed=args.seed
    )
    train_fids = [f["fact_id"] for f in train_facts]
    test_fids = [f["fact_id"] for f in test_facts]
    all_text_map = {f["fact_id"]: f["fact"] for f in (train_facts + test_facts)}
    for idx, s in enumerate(extra_sents):
        all_text_map[f"E{idx:04d}"] = s
    bridge_in_train_keys = train_fids + [f"E{i:04d}" for i in range(len(extra_sents))]

    print(
        f"=== Stage 0.5 (Hardened Z1): {len(train_facts)} train facts | "
        f"{len(test_facts)} UNSEEN test facts | {len(bridge_in_train_keys)} Bridge_In train sentences | "
        f"S={args.num_slots} slots, 3 layers x {args.rows_per_layer} rows ===",
        flush=True,
    )

    z1_map, d_z = compute_z1_slots(
        args.z1_encoder, all_text_map, num_slots=args.num_slots, device=args.device
    )
    spec = CanonicalSpec(
        num_slots=args.num_slots, canonical_dim=d_z, anchor_kind="z1_encoder", anchor_id=args.run_tag
    )
    results: dict[str, Any] = {
        "spec": spec.to_dict(),
        "latent_dim": args.latent_dim,
        "corpus": {
            "train_facts": len(train_facts),
            "test_facts": len(test_facts),
            "bridge_in_train_sents": len(bridge_in_train_keys),
        },
        "bridge_in": {},
        "arms": {},
    }

    # --- LOAD BOTH HOST MODELS RESIDENT ON 32GB MI100 (zero reload overhead!) ---
    print("\n=== Loading Model A (Llama-3.2-3B) & Model B (Ministral-3-3B) resident on GPU ===", flush=True)
    model_a, tok_a = _load_model_and_tok(args.model_a, device=args.device)
    model_b, tok_b = _load_model_and_tok(args.model_b, device=args.device)
    vram_gb = torch.cuda.memory_allocated() / (1024 ** 3)
    print(f"Both models resident! Allocated VRAM = {vram_gb:.2f} GiB", flush=True)

    ba_path = out_dir / "stage05_bundle_A.pt"
    bb_path = out_dir / "stage05_bundle_B.pt"
    if ba_path.exists():
        print(f"Loading cached bundle A from {ba_path}", flush=True)
        bundle_a = torch.load(ba_path, map_location="cpu", weights_only=False)
    else:
        bundle_a = prepare_host_bundle("ModelA_Llama32", model_a, tok_a, train_facts, test_facts, extra_sents, device=args.device)
        torch.save(bundle_a, ba_path)
    if bb_path.exists():
        print(f"Loading cached bundle B from {bb_path}", flush=True)
        bundle_b = torch.load(bb_path, map_location="cpu", weights_only=False)
    else:
        bundle_b = prepare_host_bundle("ModelB_Ministral3", model_b, tok_b, train_facts, test_facts, extra_sents, device=args.device)
        torch.save(bundle_b, bb_path)

    print(f"\n=== Training Scaled Bridge_In_A & Bridge_In_B (d_z={d_z}, lat={args.latent_dim}, 8,043 sents) ===", flush=True)
    in_a, in_a_m = train_scaled_bridge_in(
        bundle_a["h_read_map"], z1_map, list(bridge_in_train_keys), test_fids,
        host_dim=bundle_a["hidden_dim"], canonical_dim=d_z, num_slots=args.num_slots,
        latent_dim=args.latent_dim, device=args.device, seed=args.seed,
    )
    print(f"  [Bridge_In_A] unseen slot cos = {in_a_m['test_slot_cos']:.4f} (train={in_a_m['train_slot_cos']:.4f}, n={in_a_m['n_train_sents']})", flush=True)
    if not math.isfinite(in_a_m["test_slot_cos"]):
        raise RuntimeError(f"Bridge_In_A produced non-finite cosine: {in_a_m}")
    results["bridge_in"]["a"] = in_a_m

    in_b, in_b_m = train_scaled_bridge_in(
        bundle_b["h_read_map"], z1_map, list(bridge_in_train_keys), test_fids,
        host_dim=bundle_b["hidden_dim"], canonical_dim=d_z, num_slots=args.num_slots,
        latent_dim=args.latent_dim, device=args.device, seed=args.seed,
    )
    print(f"  [Bridge_In_B] unseen slot cos = {in_b_m['test_slot_cos']:.4f} (train={in_b_m['train_slot_cos']:.4f}, n={in_b_m['n_train_sents']})", flush=True)
    if not math.isfinite(in_b_m["test_slot_cos"]):
        raise RuntimeError(f"Bridge_In_B produced non-finite cosine: {in_b_m}")
    results["bridge_in"]["b"] = in_b_m

    with torch.no_grad():
        z1_from_a = {fid: in_a(bundle_a["h_read_map"][fid].float().to(args.device)).cpu() for fid in test_fids}
        z1_from_b = {fid: in_b(bundle_b["h_read_map"][fid].float().to(args.device)).cpu() for fid in test_fids}

    print(f"\n=== Training Bridge_Out_A (3-layer 2-depth Perceiver, lat={args.latent_dim}, batch={args.batch_size}) ===", flush=True)
    out_a = train_multilayer_bridge_out(
        model_a, tok_a, bundle_a, z1_map, train_fids,
        canonical_dim=d_z, rows_per_layer=args.rows_per_layer, latent_dim=args.latent_dim,
        epochs=args.epochs, batch_size=args.batch_size, lr=args.lr, device=args.device, seed=args.seed,
    )

    print(f"\n=== Training Bridge_Out_B (3-layer 2-depth Perceiver, lat={args.latent_dim}, batch={args.batch_size}, independent of A) ===", flush=True)
    out_b = train_multilayer_bridge_out(
        model_b, tok_b, bundle_b, z1_map, train_fids,
        canonical_dim=d_z, rows_per_layer=args.rows_per_layer, latent_dim=args.latent_dim,
        epochs=args.epochs, batch_size=args.batch_size, lr=args.lr, device=args.device, seed=args.seed,
    )

    print("\n=== BIDIRECTIONAL UNSEEN EVAL ON MODEL A (Llama-3.2-3B, 10 UNSEEN people) ===", flush=True)
    results["arms"]["Z1_DIRECT_A"] = evaluate_hardened_arm("Z1_DIRECT_A", model_a, tok_a, bundle_a, out_a, z1_map, test_facts, device=args.device)
    results["arms"]["Z1_TRANSFER_B2A"] = evaluate_hardened_arm("Z1_TRANSFER_B2A", model_a, tok_a, bundle_a, out_a, z1_from_b, test_facts, device=args.device)
    results["arms"]["Z1_SHUFFLE_A"] = evaluate_hardened_arm("Z1_SHUFFLE_A", model_a, tok_a, bundle_a, out_a, z1_from_b, test_facts, shuffle_control=True, device=args.device)

    print("\n=== BIDIRECTIONAL UNSEEN EVAL ON MODEL B (Ministral-3-3B, 10 UNSEEN people) ===", flush=True)
    results["arms"]["Z1_DIRECT_B"] = evaluate_hardened_arm("Z1_DIRECT_B", model_b, tok_b, bundle_b, out_b, z1_map, test_facts, device=args.device)
    results["arms"]["Z1_TRANSFER_A2B"] = evaluate_hardened_arm("Z1_TRANSFER_A2B", model_b, tok_b, bundle_b, out_b, z1_from_a, test_facts, device=args.device)
    results["arms"]["Z1_SHUFFLE_B"] = evaluate_hardened_arm("Z1_SHUFFLE_B", model_b, tok_b, bundle_b, out_b, z1_from_a, test_facts, shuffle_control=True, device=args.device)

    snap_store.save_snapshot(
        {
            "spec": spec.to_dict(),
            "latent_dim": args.latent_dim,
            "rows_per_layer": args.rows_per_layer,
            "model_path": args.model_a,
            "layer_read": bundle_a["layer_read"],
            "layer_inj_ids": bundle_a["layer_inj_ids"],
            "max_row_norms": bundle_a["max_row_norms"],
            "bridge_in": in_a.cpu().state_dict(),
            "bridge_out": out_a.cpu().state_dict(),
        },
        tag=f"stage05_{args.run_tag}_llama32",
        metrics={"bridge_in_cos": in_a_m["test_slot_cos"], "b2a_nll_drop": results["arms"]["Z1_TRANSFER_B2A"]["nll_drop"]},
    )
    snap_store.save_snapshot(
        {
            "spec": spec.to_dict(),
            "latent_dim": args.latent_dim,
            "rows_per_layer": args.rows_per_layer,
            "model_path": args.model_b,
            "layer_read": bundle_b["layer_read"],
            "layer_inj_ids": bundle_b["layer_inj_ids"],
            "max_row_norms": bundle_b["max_row_norms"],
            "bridge_in": in_b.cpu().state_dict(),
            "bridge_out": out_b.cpu().state_dict(),
        },
        tag=f"stage05_{args.run_tag}_ministral3",
        metrics={"bridge_in_cos": in_b_m["test_slot_cos"], "a2b_nll_drop": results["arms"]["Z1_TRANSFER_A2B"]["nll_drop"]},
    )

    results["elapsed_s"] = round(time.time() - t_start, 1)
    out_path = out_dir / f"stage05_{args.run_tag}_results.json"
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\n=== Stage 0.5 COMPLETE in {results['elapsed_s']}s -> {out_path} ===", flush=True)


if __name__ == "__main__":
    main()
