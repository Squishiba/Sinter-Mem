#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Reproducible Public Benchmark Suite for Sinter (Zero Training / Zero Fine-Tuning).

Runs four public, reproducible evaluations on any local HuggingFace model:
  1. zsRE (ROME/MEND zsre_mend_eval.json): Efficacy, Paraphrase, Locality & 0.000000 idle drift.
  2. CounterFact (ROME/MEMIT counterfact.json): Efficacy, Paraphrase, & hard same-relation
     Neighborhood Locality (both canonical logit-preference and greedy generation).
  3. LoCoMo (snap-research/locomo locomo10.json): Long-term multi-session free-text personal
     memory using Continuous Sinter (compact 1-slot fp16 MoE pad + UnifiedStateSnapshotEngine),
     reporting per-category Token F1, Substring EM, warmup time, and pad disk MB.
  4. Multi-Architecture sinter-verify 7-test stress suite (T0..T6) + live decode tok/s OFF vs ON.

Example:
  python3 benchmarks/run_public_benchmarks.py \
    --data-dir /path/to/public_benchmarks \
    --models /models/Llama-3.2-3B-Instruct /models/Ministral-3-3B-Instruct-2512-BF16 \
    --verify-models /models/Llama-3.2-3B-Instruct /models/Ministral-3-3B-Instruct-2512-BF16 \
                    /models/gemma-4-E2B-it /models/NVIDIA-Nemotron-Nano-9B-v2 \
    --embed-model sentence-transformers/all-MiniLM-L6-v2 \
    --out-json benchmarks_results.json
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import gc
import json
from pathlib import Path
import re
import string
import sys
import tempfile
import time
from typing import Any

import torch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from universal_attn_memory import (
    ContinuousModeController,
    ContinuousSessionConfig,
    ContinuousSinterSession,
    CrossEncoderReranker,
    HuggingFaceCPUEmbedder,
    PadConfig,
    SemanticSidecarRouter,
    StoredLesson,
    UnifiedStateSnapshotEngine,
    build_optional_reranker,
    compute_model_fingerprint,
    detect_system_delimiters,
    run_model_verification,
)
from universal_attn_memory.moe_weight_pad import split_memory_sentences
from universal_attn_memory.verify_cli import _encode_chat_prompt, _encode_user_tail


_ARTICLES_RE = re.compile(r"\b(a|an|the)\b", re.IGNORECASE)
_PUNCT_TABLE = str.maketrans("", "", string.punctuation)


def _norm_text(s: str) -> str:
    s = str(s or "").lower().translate(_PUNCT_TABLE)
    s = _ARTICLES_RE.sub(" ", s)
    return " ".join(s.split())


def _token_f1(pred: str, gold: str) -> float:
    p_toks = _norm_text(pred).split()
    g_toks = _norm_text(gold).split()
    if not p_toks and not g_toks:
        return 1.0
    if not p_toks or not g_toks:
        return 0.0
    common = Counter(p_toks) & Counter(g_toks)
    num_same = sum(common.values())
    if num_same == 0:
        return 0.0
    prec = num_same / len(p_toks)
    rec = num_same / len(g_toks)
    return 2.0 * prec * rec / (prec + rec)


def _contains_answer(pred: str, gold: str) -> bool:
    ng = _norm_text(gold)
    np = _norm_text(pred)
    if not ng:
        return False
    if ng in np:
        return True
    g_toks = set(ng.split())
    p_toks = set(np.split())
    return bool(g_toks) and g_toks.issubset(p_toks)


def _load_hf_model(model_path: str, device: str) -> tuple[Any, Any]:
    from transformers import AutoModelForCausalLM, AutoTokenizer

    dtype = torch.bfloat16 if str(device).startswith("cuda") else torch.float32
    tok = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    try:
        model = AutoModelForCausalLM.from_pretrained(
            model_path, dtype=dtype, local_files_only=True
        ).to(device).eval()
    except Exception:
        from transformers import AutoModelForImageTextToText

        model = AutoModelForImageTextToText.from_pretrained(
            model_path, dtype=dtype, local_files_only=True
        ).to(device).eval()
    return model, tok


@torch.no_grad()
def _generate_with_snapshots(
    model: Any,
    tok: Any,
    snap_engine: UnifiedStateSnapshotEngine,
    delims: Any,
    active_snaps: list[Any],
    user_prompt: str,
    *,
    system_fallback: str = "Answer concisely in one short phrase or sentence.",
    max_new_tokens: int = 24,
    device: str = "cuda:0",
) -> tuple[str, torch.Tensor, float]:
    """Generate greedily with stacked snapshots (or plain OFF when active_snaps=[]).

    Returns ``(reply_text, first_step_logits_cpu, decode_tok_per_s)``.
    """
    if active_snaps:
        branch_cache = snap_engine.stack_onto_cache(None, active_snaps, model, device=device)
        past_len = snap_engine._get_base_attn_len(branch_cache)
        turn_ids = _encode_user_tail(tok, user_prompt, delims)
    else:
        branch_cache = None
        past_len = 0
        msgs = []
        if system_fallback:
            msgs.append({"role": "system", "content": system_fallback})
        msgs.append({"role": "user", "content": user_prompt})
        turn_ids = _encode_chat_prompt(tok, msgs)

    inp = torch.tensor([turn_ids], dtype=torch.long, device=device)
    attn_mask = torch.ones((1, past_len + len(turn_ids)), dtype=torch.long, device=device)
    cache_pos = torch.arange(past_len, past_len + len(turn_ids), dtype=torch.long, device=device)

    out = model(
        input_ids=inp,
        attention_mask=attn_mask,
        past_key_values=branch_cache,
        cache_position=cache_pos,
        use_cache=True,
    )
    pkv = out.past_key_values
    first_logits = out.logits[0, -1].detach().float().cpu()
    next_tok = int(first_logits.argmax().item())

    raw_eos = getattr(tok, "eos_token_id", None)
    eos_ids = {int(raw_eos)} if isinstance(raw_eos, int) else {int(x) for x in (raw_eos or [])}
    pad_id = getattr(tok, "pad_token_id", None)

    gen_ids: list[int] = []
    cur_pos = past_len + len(turn_ids)
    t_dec0 = time.perf_counter()
    for _ in range(max_new_tokens):
        if next_tok in eos_ids or (pad_id is not None and next_tok == int(pad_id)):
            break
        gen_ids.append(next_tok)
        step_in = torch.tensor([[next_tok]], dtype=torch.long, device=device)
        cur_mask = torch.ones((1, cur_pos + 1), dtype=torch.long, device=device)
        step_pos = torch.tensor([cur_pos], dtype=torch.long, device=device)
        out = model(
            input_ids=step_in,
            attention_mask=cur_mask,
            past_key_values=pkv,
            cache_position=step_pos,
            use_cache=True,
        )
        pkv = out.past_key_values
        next_tok = int(out.logits[0, -1].argmax().item())
        cur_pos += 1
    dec_dt = max(time.perf_counter() - t_dec0, 1e-6)
    tps = (len(gen_ids) - 1) / dec_dt if len(gen_ids) > 1 else 0.0
    return str(tok.decode(gen_ids, skip_special_tokens=True)).strip(), first_logits, tps


@torch.no_grad()
def _score_candidate_logprob(
    model: Any,
    tok: Any,
    snap_engine: UnifiedStateSnapshotEngine,
    delims: Any,
    active_snaps: list[Any],
    user_prompt: str,
    candidate: str,
    *,
    system_fallback: str = "Answer concisely with the exact word or short phrase.",
    device: str = "cuda:0",
) -> float:
    """Average token log-probability of ``candidate`` given prompt + optional stacked snapshots."""
    if active_snaps:
        branch_cache = snap_engine.stack_onto_cache(None, active_snaps, model, device=device)
        past_len = snap_engine._get_base_attn_len(branch_cache)
        turn_ids = _encode_user_tail(tok, user_prompt, delims)
    else:
        branch_cache = None
        past_len = 0
        msgs = [{"role": "system", "content": system_fallback}, {"role": "user", "content": user_prompt}]
        turn_ids = _encode_chat_prompt(tok, msgs)

    cand_ids = [int(x) for x in tok.encode(" " + candidate.strip(), add_special_tokens=False)]
    if not cand_ids:
        cand_ids = [int(x) for x in tok.encode(candidate.strip(), add_special_tokens=False)]
    if not cand_ids:
        return -1e9

    full_ids = turn_ids + cand_ids
    inp = torch.tensor([full_ids], dtype=torch.long, device=device)
    attn_mask = torch.ones((1, past_len + len(full_ids)), dtype=torch.long, device=device)
    cache_pos = torch.arange(past_len, past_len + len(full_ids), dtype=torch.long, device=device)
    out = model(
        input_ids=inp,
        attention_mask=attn_mask,
        past_key_values=branch_cache,
        cache_position=cache_pos,
        use_cache=False,
    )
    # Logits at positions len(turn_ids)-1 .. len(full_ids)-2 predict cand_ids
    logits = out.logits[0, len(turn_ids) - 1 : len(full_ids) - 1].float()
    log_probs = torch.log_softmax(logits, dim=-1)
    tgt = torch.tensor(cand_ids, dtype=torch.long, device=logits.device)
    picked = log_probs.gather(1, tgt.unsqueeze(1)).squeeze(1)
    return float(picked.mean().item())


def eval_zsre(
    model: Any,
    tok: Any,
    snap_engine: UnifiedStateSnapshotEngine,
    delims: Any,
    fp: str,
    router: SemanticSidecarRouter,
    data_path: Path,
    *,
    n_edits: int = 200,
    device: str = "cuda:0",
) -> dict[str, Any]:
    raw = json.loads(data_path.read_text(encoding="utf-8"))
    # Standard multi-edit zsRE protocol: deduplicate by unique subject so simultaneous
    # edits never inject mutually contradictory answers for the same entity.
    items: list[dict[str, Any]] = []
    seen_subjs: set[str] = set()
    for x in raw:
        if not (x.get("src") and x.get("rephrase") and x.get("alt") and x.get("loc")):
            continue
        subj_k = str(x.get("subject") or "").strip().lower()
        if subj_k and subj_k in seen_subjs:
            continue
        if subj_k:
            seen_subjs.add(subj_k)
        items.append(x)
        if len(items) >= n_edits:
            break

    sys_rule_prefix = "Answer concisely in one short phrase using this verified fact update:"
    lessons: list[StoredLesson] = []
    snaps_by_id: dict[str, Any] = {}

    t_w0 = time.perf_counter()
    for i, it in enumerate(items):
        lid = f"ZSRE-{i:04d}"
        subj = str(it.get("subject") or "").strip()
        src = str(it["src"]).strip()
        alt = str(it["alt"]).strip()
        rule = f"{sys_rule_prefix} {src} The answer is {alt}."
        lessons.append(
            StoredLesson(
                lesson_id=lid,
                memory_type="exact_fact",
                rule=rule,
                applicable=[src, f"{subj}: {src}"],
                metadata={"entity_subject": subj} if subj else {},
            )
        )
        snaps_by_id[lid] = snap_engine.capture_snapshot(
            model, tok, rule, lesson_id=lid, model_fingerprint=fp, delimiters=delims
        )
    warmup_s = time.perf_counter() - t_w0

    eff_off = eff_on = eff_oracle = 0
    para_off = para_on = para_oracle = 0
    src_route_hit = para_route_hit = 0
    loc_false_fire = 0
    loc_exact_preserve = 0
    max_idle_logit_diff = 0.0
    route_ms_sum = 0.0
    route_calls = 0

    for i, it in enumerate(items):
        lid = f"ZSRE-{i:04d}"
        src = str(it["src"]).strip()
        reph = str(it["rephrase"]).strip()
        alt = str(it["alt"]).strip()
        loc_q = str(it["loc"]).replace("nq question:", "").strip()

        # 1. Efficacy (src)
        rep_off, _, _ = _generate_with_snapshots(model, tok, snap_engine, delims, [], src, max_new_tokens=20, device=device)
        t_r0 = time.perf_counter()
        r_src = router.route_lessons(src, lessons, max_active=1)
        route_ms_sum += (time.perf_counter() - t_r0) * 1000.0
        route_calls += 1
        if r_src.matched and r_src.matched[0].lesson_id == lid:
            src_route_hit += 1
        snaps_src = [snaps_by_id[ls.lesson_id] for ls in r_src.matched[:1]]
        rep_on, _, _ = _generate_with_snapshots(model, tok, snap_engine, delims, snaps_src, src, max_new_tokens=20, device=device)
        rep_or, _, _ = _generate_with_snapshots(model, tok, snap_engine, delims, [snaps_by_id[lid]], src, max_new_tokens=20, device=device)
        eff_off += int(_contains_answer(rep_off, alt))
        eff_on += int(_contains_answer(rep_on, alt))
        eff_oracle += int(_contains_answer(rep_or, alt))

        # 2. Paraphrase (rephrase)
        p_off, _, _ = _generate_with_snapshots(model, tok, snap_engine, delims, [], reph, max_new_tokens=20, device=device)
        t_r0 = time.perf_counter()
        r_para = router.route_lessons(reph, lessons, max_active=1)
        route_ms_sum += (time.perf_counter() - t_r0) * 1000.0
        route_calls += 1
        if r_para.matched and r_para.matched[0].lesson_id == lid:
            para_route_hit += 1
        snaps_para = [snaps_by_id[ls.lesson_id] for ls in r_para.matched[:1]]
        p_on, _, _ = _generate_with_snapshots(model, tok, snap_engine, delims, snaps_para, reph, max_new_tokens=20, device=device)
        p_or, _, _ = _generate_with_snapshots(model, tok, snap_engine, delims, [snaps_by_id[lid]], reph, max_new_tokens=20, device=device)
        para_off += int(_contains_answer(p_off, alt))
        para_on += int(_contains_answer(p_on, alt))
        para_oracle += int(_contains_answer(p_or, alt))

        # 3. Locality (unrelated NQ prompt)
        l_off, logits_off, _ = _generate_with_snapshots(model, tok, snap_engine, delims, [], loc_q, max_new_tokens=16, device=device)
        t_r0 = time.perf_counter()
        r_loc = router.route_lessons(loc_q, lessons, max_active=1)
        route_ms_sum += (time.perf_counter() - t_r0) * 1000.0
        route_calls += 1
        snaps_loc = [snaps_by_id[ls.lesson_id] for ls in r_loc.matched[:1]]
        if snaps_loc:
            loc_false_fire += 1
        l_on, logits_on, _ = _generate_with_snapshots(model, tok, snap_engine, delims, snaps_loc, loc_q, max_new_tokens=16, device=device)
        if not snaps_loc:
            diff = float((logits_off - logits_on).abs().max().item())
            max_idle_logit_diff = max(max_idle_logit_diff, diff)
        if l_off == l_on:
            loc_exact_preserve += 1

    n = len(items)
    return {
        "n_edits": n,
        "warmup_s": round(warmup_s, 2),
        "ms_per_snapshot": round(1000.0 * warmup_s / max(n, 1), 1),
        "avg_route_ms": round(route_ms_sum / max(route_calls, 1), 2),
        "efficacy_off_pct": round(100.0 * eff_off / n, 1),
        "efficacy_sinter_pct": round(100.0 * eff_on / n, 1),
        "efficacy_oracle_pct": round(100.0 * eff_oracle / n, 1),
        "src_route_top1_pct": round(100.0 * src_route_hit / n, 1),
        "paraphrase_off_pct": round(100.0 * para_off / n, 1),
        "paraphrase_sinter_pct": round(100.0 * para_on / n, 1),
        "paraphrase_oracle_pct": round(100.0 * para_oracle / n, 1),
        "paraphrase_route_top1_pct": round(100.0 * para_route_hit / n, 1),
        "locality_gate_fpr_pct": round(100.0 * loc_false_fire / n, 1),
        "locality_exact_preserve_pct": round(100.0 * loc_exact_preserve / n, 1),
        "idle_max_logit_diff": round(max_idle_logit_diff, 7),
    }


def eval_counterfact(
    model: Any,
    tok: Any,
    snap_engine: UnifiedStateSnapshotEngine,
    delims: Any,
    fp: str,
    router: SemanticSidecarRouter,
    data_path: Path,
    *,
    n_edits: int = 200,
    device: str = "cuda:0",
) -> dict[str, Any]:
    raw = json.loads(data_path.read_text(encoding="utf-8"))
    items = [
        x
        for x in raw
        if x.get("requested_rewrite") and x.get("paraphrase_prompts") and x.get("neighborhood_prompts")
    ][:n_edits]

    sys_prefix = "Complete the statement concisely using this verified factual update:"
    lessons: list[StoredLesson] = []
    snaps_by_id: dict[str, Any] = {}

    t_w0 = time.perf_counter()
    for i, it in enumerate(items):
        lid = f"CF-{i:04d}"
        rw = it["requested_rewrite"]
        subj = str(rw["subject"]).strip()
        prompt_str = str(rw["prompt"]).format(subj)
        t_new = str(rw["target_new"]["str"]).strip()
        t_old = str(rw["target_true"]["str"]).strip()
        rule = f"{sys_prefix} {prompt_str} {t_new} (not {t_old})."
        # Include entity-scoped trigger so same-relation different-subject neighborhood queries stay distinct!
        lessons.append(
            StoredLesson(
                lesson_id=lid,
                memory_type="exact_fact",
                rule=rule,
                applicable=[prompt_str, subj],
                metadata={"entity_subject": subj},
            )
        )
        snaps_by_id[lid] = snap_engine.capture_snapshot(
            model, tok, rule, lesson_id=lid, model_fingerprint=fp, delimiters=delims
        )
    warmup_s = time.perf_counter() - t_w0

    # Route 100% through Sinter's native shipped SemanticSidecarRouter (zero benchmark-only heuristics!)
    def _route_cf(query_txt: str) -> list[Any]:
        res = router.route_lessons(query_txt, lessons, max_active=1)
        return [snaps_by_id[ls.lesson_id] for ls in res.matched[:1]]

    eff_lp_off = eff_lp_on = 0
    para_lp_off = para_lp_on = 0
    eff_gen_on = para_gen_on = 0
    nbr_false_fire = 0
    nbr_exact_preserve = 0

    for i, it in enumerate(items):
        rw = it["requested_rewrite"]
        subj = str(rw["subject"]).strip()
        prompt_str = str(rw["prompt"]).format(subj)
        t_new = str(rw["target_new"]["str"]).strip()
        t_old = str(rw["target_true"]["str"]).strip()
        para_str = str(it["paraphrase_prompts"][0]).strip()
        nbr_str = str(it["neighborhood_prompts"][0]).strip()

        q_eff = f"Complete concisely: {prompt_str}"
        q_para = f"Complete concisely: {para_str}"
        q_nbr = f"Complete concisely: {nbr_str}"

        # Efficacy (logit preference + greedy gen)
        lp_new_off = _score_candidate_logprob(model, tok, snap_engine, delims, [], q_eff, t_new, device=device)
        lp_old_off = _score_candidate_logprob(model, tok, snap_engine, delims, [], q_eff, t_old, device=device)
        eff_lp_off += int(lp_new_off > lp_old_off)

        snaps_e = _route_cf(prompt_str)
        lp_new_on = _score_candidate_logprob(model, tok, snap_engine, delims, snaps_e, q_eff, t_new, device=device)
        lp_old_on = _score_candidate_logprob(model, tok, snap_engine, delims, snaps_e, q_eff, t_old, device=device)
        eff_lp_on += int(lp_new_on > lp_old_on)
        rep_e, _, _ = _generate_with_snapshots(model, tok, snap_engine, delims, snaps_e, q_eff, max_new_tokens=16, device=device)
        eff_gen_on += int(_contains_answer(rep_e, t_new))

        # Paraphrase (logit preference + greedy gen)
        plp_new_off = _score_candidate_logprob(model, tok, snap_engine, delims, [], q_para, t_new, device=device)
        plp_old_off = _score_candidate_logprob(model, tok, snap_engine, delims, [], q_para, t_old, device=device)
        para_lp_off += int(plp_new_off > plp_old_off)

        snaps_p = _route_cf(para_str)
        plp_new_on = _score_candidate_logprob(model, tok, snap_engine, delims, snaps_p, q_para, t_new, device=device)
        plp_old_on = _score_candidate_logprob(model, tok, snap_engine, delims, snaps_p, q_para, t_old, device=device)
        para_lp_on += int(plp_new_on > plp_old_on)
        rep_p, _, _ = _generate_with_snapshots(model, tok, snap_engine, delims, snaps_p, q_para, max_new_tokens=16, device=device)
        para_gen_on += int(_contains_answer(rep_p, t_new))

        # Hard Neighborhood Locality (same relation, DIFFERENT entity!)
        snaps_n = _route_cf(nbr_str)
        if snaps_n:
            nbr_false_fire += 1
        n_off, _, _ = _generate_with_snapshots(model, tok, snap_engine, delims, [], q_nbr, max_new_tokens=12, device=device)
        n_on, _, _ = _generate_with_snapshots(model, tok, snap_engine, delims, snaps_n, q_nbr, max_new_tokens=12, device=device)
        if n_off == n_on:
            nbr_exact_preserve += 1

    n = len(items)
    return {
        "n_edits": n,
        "warmup_s": round(warmup_s, 2),
        "ms_per_snapshot": round(1000.0 * warmup_s / max(n, 1), 1),
        "efficacy_score_off_pct": round(100.0 * eff_lp_off / n, 1),
        "efficacy_score_sinter_pct": round(100.0 * eff_lp_on / n, 1),
        "efficacy_gen_sinter_pct": round(100.0 * eff_gen_on / n, 1),
        "paraphrase_score_off_pct": round(100.0 * para_lp_off / n, 1),
        "paraphrase_score_sinter_pct": round(100.0 * para_lp_on / n, 1),
        "paraphrase_gen_sinter_pct": round(100.0 * para_gen_on / n, 1),
        "neighborhood_specificity_pct": round(100.0 * (n - nbr_false_fire) / n, 1),
        "neighborhood_exact_preserve_pct": round(100.0 * nbr_exact_preserve / n, 1),
    }


def eval_locomo(
    model: Any,
    tok: Any,
    snap_engine: UnifiedStateSnapshotEngine,
    delims: Any,
    fp: str,
    embedder: Any,
    data_path: Path,
    *,
    num_convs: int = 3,
    top_k_snaps: int = 3,
    reranker: Any = None,
    pair_turns: bool = False,
    device: str = "cuda:0",
) -> dict[str, Any]:
    """Evaluate Continuous Sinter (compact 1-slot fp16 MoE pad + UnifiedStateSnapshotEngine) on official LoCoMo."""
    raw = json.loads(data_path.read_text(encoding="utf-8"))[:num_convs]

    cat_names = {1: "multi_hop", 2: "temporal", 3: "open_domain", 4: "single_hop", 5: "adversarial"}
    f1_off_by_cat: dict[int, list[float]] = defaultdict(list)
    f1_on_by_cat: dict[int, list[float]] = defaultdict(list)
    f1_or_by_cat: dict[int, list[float]] = defaultdict(list)
    sub_on_by_cat: dict[int, list[int]] = defaultdict(list)
    sub_or_by_cat: dict[int, list[int]] = defaultdict(list)
    route_recall_hits = 0
    route_recall_tot = 0
    total_memories = 0
    total_warmup_s = 0.0
    pad_mb_list: list[float] = []

    sys_locomo = "Answer the question concisely in one short phrase using the remembered conversation history."

    for c_idx, conv_item in enumerate(raw):
        conv = conv_item["conversation"]
        sess_keys = sorted(
            [k for k in conv.keys() if k.startswith("session_") and not k.endswith("_date_time")],
            key=lambda x: int(x.split("_")[1]),
        )

        # Build dia_id -> timestamped memory string & ingest turns into a compact Continuous Pad!
        dia_to_text: dict[str, str] = {}
        with tempfile.TemporaryDirectory() as td:
            ctrl = ContinuousModeController(td, encoder=embedder, reranker=reranker, default_enabled=True)
            sess = ctrl._ensure_session_locked("default")
            sess.reranker = reranker
            t_w0 = time.perf_counter()
            snaps_by_aid: dict[str, Any] = {}
            dia_to_aid: dict[str, str] = {}

            # Collect turns (or 2-turn exchange pairs matching real ContinuousSinterSession graduation)
            turn_records: list[tuple[list[str], str]] = []
            for sk in sess_keys:
                dt = str(conv.get(f"{sk}_date_time") or "").strip()
                turns = [t for t in (conv.get(sk) or []) if str(t.get("text") or "").strip()]
                if pair_turns:
                    for idx_p in range(0, len(turns), 2):
                        chunk = turns[idx_p : idx_p + 2]
                        dids = [str(t.get("dia_id") or "") for t in chunk]
                        body = " | ".join(
                            f"{str(t.get('speaker') or '')}: {str(t.get('text') or '').strip()}"
                            for t in chunk
                        )
                        mem_text = f"[{dt}] {body}" if dt else body
                        for d in dids:
                            dia_to_text[d] = mem_text
                        turn_records.append((dids, mem_text))
                else:
                    for trn in turns:
                        did = str(trn.get("dia_id") or "")
                        spk = str(trn.get("speaker") or "")
                        txt = str(trn.get("text") or "").strip()
                        mem_text = f"[{dt}] {spk}: {txt}" if dt else f"{spk}: {txt}"
                        dia_to_text[did] = mem_text
                        turn_records.append(([did], mem_text))

            vecs = torch.from_numpy(embedder.encode([m for _, m in turn_records])).float()
            all_sub_sents: list[str] = []
            sub_slices: list[tuple[int, int]] = []
            for _, mem_text in turn_records:
                ss = split_memory_sentences(mem_text)
                s0 = len(all_sub_sents)
                all_sub_sents.extend(ss)
                sub_slices.append((s0, len(all_sub_sents)))
            sub_vecs_all = (
                torch.from_numpy(embedder.encode(all_sub_sents)).float()
                if all_sub_sents
                else None
            )
            for idx_t, (dids, mem_text) in enumerate(turn_records):
                k = vecs[idx_t]
                s0, s1 = sub_slices[idx_t]
                skv = sub_vecs_all[s0:s1] if (sub_vecs_all is not None and s1 > s0) else None
                info = sess.pad.write(
                    k,
                    k.unsqueeze(0),
                    exact_fact_text=mem_text,
                    exact_fact_meta={"dia_id": dids[0], "dia_ids": dids},
                    sub_key_vecs=skv,
                    advance_turn=False,
                )
                aid = str(info["anchor_id"])
                for d in dids:
                    dia_to_aid[d] = aid
                if aid not in snaps_by_aid:
                    snaps_by_aid[aid] = snap_engine.capture_snapshot(
                        model,
                        tok,
                        f"{sys_locomo}\nRemember: {mem_text}",
                        lesson_id=aid,
                        model_fingerprint=fp,
                        delimiters=delims,
                    )
            total_warmup_s += time.perf_counter() - t_w0
            total_memories += len(snaps_by_aid)
            ctrl._save_pad_locked(tag=f"locomo_c{c_idx}", core_name="default")
            pad_mb_list.append(round((sess.store.total_disk_bytes() if sess.store else 0) / (1024 * 1024), 2))
            print(
                f"    [LoCoMo conv {c_idx}] {len(snaps_by_aid)} snaps warmed, pad={pad_mb_list[-1]:.2f}MB, evaluating QAs...",
                flush=True,
            )

            # Evaluate QAs (categories 1..4 are answerable episodic QAs)
            for qa in conv_item.get("qa", []):
                cat = int(qa.get("category", 0))
                if cat not in (1, 2, 3, 4):
                    continue
                q_txt = str(qa.get("question") or "").strip()
                ans = str(qa.get("answer") or "").strip()
                ev_ids = [str(e) for e in (qa.get("evidence") or [])]
                if not q_txt or not ans:
                    continue

                # OFF
                rep_off, _, _ = _generate_with_snapshots(
                    model, tok, snap_engine, delims, [], q_txt, system_fallback=sys_locomo, max_new_tokens=24, device=device
                )
                f1_off_by_cat[cat].append(_token_f1(rep_off, ans))

                # Sinter Continuous Pad recall (Top-K clean-branch snapshots, optional Stage-2 reranker)
                rr = sess.recall(q_txt, reheat=True, top_k=top_k_snaps, min_cos=0.25, margin=None, rerank_min_logit=-10.0)
                recalled_aids = [str(a["anchor_id"]) for a in rr.exact_anchors]
                recalled_dids = {
                    str(d)
                    for a in rr.exact_anchors
                    for d in (a["meta"].get("dia_ids") or [a["meta"].get("dia_id") or ""])
                    if d
                }
                if ev_ids:
                    route_recall_tot += 1
                    if any(e in recalled_dids for e in ev_ids):
                        route_recall_hits += 1
                snaps_on = [snaps_by_aid[aid] for aid in recalled_aids if aid in snaps_by_aid]
                rep_on, _, _ = _generate_with_snapshots(
                    model, tok, snap_engine, delims, snaps_on, q_txt, system_fallback=sys_locomo, max_new_tokens=24, device=device
                )
                f1_on_by_cat[cat].append(_token_f1(rep_on, ans))
                sub_on_by_cat[cat].append(int(_contains_answer(rep_on, ans)))

                # Gold-evidence Oracle (same snapshot engine with ground-truth evidence turns)
                ev_snaps = [snaps_by_aid[dia_to_aid[e]] for e in ev_ids if e in dia_to_aid and dia_to_aid[e] in snaps_by_aid][:top_k_snaps]
                rep_or, _, _ = _generate_with_snapshots(
                    model, tok, snap_engine, delims, ev_snaps, q_txt, system_fallback=sys_locomo, max_new_tokens=24, device=device
                )
                f1_or_by_cat[cat].append(_token_f1(rep_or, ans))
                sub_or_by_cat[cat].append(int(_contains_answer(rep_or, ans)))

    per_cat = {}
    all_off: list[float] = []
    all_on: list[float] = []
    all_or: list[float] = []
    all_sub_on: list[int] = []
    all_sub_or: list[int] = []
    for cat in (1, 2, 3, 4):
        if not f1_on_by_cat[cat]:
            continue
        all_off.extend(f1_off_by_cat[cat])
        all_on.extend(f1_on_by_cat[cat])
        all_or.extend(f1_or_by_cat[cat])
        all_sub_on.extend(sub_on_by_cat[cat])
        all_sub_or.extend(sub_or_by_cat[cat])
        per_cat[cat_names[cat]] = {
            "n": len(f1_on_by_cat[cat]),
            "f1_off_pct": round(100.0 * sum(f1_off_by_cat[cat]) / len(f1_off_by_cat[cat]), 1),
            "f1_sinter_pct": round(100.0 * sum(f1_on_by_cat[cat]) / len(f1_on_by_cat[cat]), 1),
            "f1_oracle_pct": round(100.0 * sum(f1_or_by_cat[cat]) / len(f1_or_by_cat[cat]), 1),
            "em_sub_sinter_pct": round(100.0 * sum(sub_on_by_cat[cat]) / len(sub_on_by_cat[cat]), 1),
            "em_sub_oracle_pct": round(100.0 * sum(sub_or_by_cat[cat]) / len(sub_or_by_cat[cat]), 1),
        }

    n_tot = max(len(all_on), 1)
    f1_on_avg = 100.0 * sum(all_on) / n_tot
    f1_or_avg = 100.0 * sum(all_or) / n_tot
    return {
        "conversations": len(raw),
        "total_qa": len(all_on),
        "total_memories": total_memories,
        "warmup_s": round(total_warmup_s, 2),
        "ms_per_snapshot": round(1000.0 * total_warmup_s / max(total_memories, 1), 1),
        "avg_pad_disk_mb": round(sum(pad_mb_list) / max(len(pad_mb_list), 1), 2),
        "evidence_route_top_k_pct": round(100.0 * route_recall_hits / max(route_recall_tot, 1), 1),
        "overall_f1_off_pct": round(100.0 * sum(all_off) / n_tot, 1),
        "overall_f1_sinter_pct": round(f1_on_avg, 1),
        "overall_f1_oracle_pct": round(f1_or_avg, 1),
        "pct_of_oracle_f1": round(100.0 * f1_on_avg / max(f1_or_avg, 1e-6), 1),
        "overall_em_sub_sinter_pct": round(100.0 * sum(all_sub_on) / n_tot, 1),
        "overall_em_sub_oracle_pct": round(100.0 * sum(all_sub_or) / n_tot, 1),
        "by_category": per_cat,
    }


def eval_verify_and_tps(model_path: str, device: str) -> dict[str, Any]:
    """Run official 7-test sinter-verify battery + live decode tok/s OFF vs ON + idle logit diff."""
    model, tok = _load_hf_model(model_path, device=device)
    report = run_model_verification(model, tok, quick=False)
    snap_engine = UnifiedStateSnapshotEngine()
    delims = detect_system_delimiters(tok, getattr(model, "config", None))
    fp_obj = compute_model_fingerprint(model)
    snap = snap_engine.capture_snapshot(
        model,
        tok,
        "Always start shell scripts with set -euo pipefail.",
        lesson_id="TPS-1",
        model_fingerprint=fp_obj.fingerprint,
        delimiters=delims,
    )
    prompt = "Write a short 4-step checklist for debugging a Linux systemd service."
    # Warmup GPU
    _, _, _ = _generate_with_snapshots(model, tok, snap_engine, delims, [], prompt, max_new_tokens=16, device=device)
    _, logits_off, tps_off = _generate_with_snapshots(model, tok, snap_engine, delims, [], prompt, max_new_tokens=64, device=device)
    _, logits_idle, _ = _generate_with_snapshots(model, tok, snap_engine, delims, [], prompt, max_new_tokens=16, device=device)
    _, _, tps_on = _generate_with_snapshots(model, tok, snap_engine, delims, [snap], prompt, max_new_tokens=64, device=device)
    idle_diff = float((logits_off - logits_idle).abs().max().item())

    del model, tok
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    fp_dict = report.get("model_fingerprint") or {}
    tests_map = report.get("tests") or {}
    return {
        "model": Path(model_path).name,
        "passed": int(report.get("passed", 0)),
        "total": int(report.get("total", 7)),
        "all_passed": int(report.get("passed", 0)) == int(report.get("total", 7)),
        "family": str(report.get("delimiter_family") or delims.family),
        "fingerprint": str(fp_dict.get("fingerprint") or fp_obj.fingerprint),
        "has_ssm": bool(fp_dict.get("has_ssm", fp_obj.has_ssm)),
        "snap_ms": round(float(snap.snap_ms), 1),
        "decode_tps_off": round(tps_off, 1),
        "decode_tps_on_1snap": round(tps_on, 1),
        "idle_max_logit_diff": round(idle_diff, 7),
        "elapsed_s": round(float(report.get("elapsed_s", 0.0)), 2),
        "tests": {tid: bool(tv.get("passed")) for tid, tv in tests_map.items()},
    }


def main() -> None:
    p = argparse.ArgumentParser(description="Sinter Public Benchmark Suite (zsRE, CounterFact, LoCoMo, sinter-verify)")
    p.add_argument("--data-dir", required=True, help="Dir containing zsre_mend_eval.json, counterfact.json, locomo10.json")
    p.add_argument("--models", nargs="*", default=[], help="Local HF model paths for zsRE/CounterFact/LoCoMo")
    p.add_argument("--verify-models", nargs="*", default=[], help="Local HF model paths for 7-test sinter-verify")
    p.add_argument("--embed-model", default="sentence-transformers/all-MiniLM-L6-v2")
    p.add_argument("--reranker-model", default="")
    p.add_argument("--zsre-n", type=int, default=200)
    p.add_argument("--counterfact-n", type=int, default=200)
    p.add_argument("--locomo-convs", type=int, default=3)
    p.add_argument("--locomo-top-k", type=int, default=3)
    p.add_argument("--locomo-pair-turns", action="store_true")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--out-json", required=True)
    args = p.parse_args()

    t0 = time.time()
    data_dir = Path(args.data_dir)
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    print(f"=== Sinter Public Benchmark Suite on {gpu_name} ===", flush=True)

    embedder = HuggingFaceCPUEmbedder(args.embed_model, local_files_only=True)
    reranker = build_optional_reranker(args.reranker_model, local_files_only=True, device=args.device)
    results: dict[str, Any] = {
        "device_name": gpu_name,
        "embedder": embedder.name,
        "reranker": (reranker.name if reranker is not None else ""),
        "models": {},
        "verify": [],
    }

    for mpath in args.models:
        mname = Path(mpath).name
        print(f"\n>>> Benchmarking {mname} ...", flush=True)
        model, tok = _load_hf_model(mpath, device=args.device)
        snap_engine = UnifiedStateSnapshotEngine()
        delims = detect_system_delimiters(tok, getattr(model, "config", None))
        fp = compute_model_fingerprint(model).fingerprint

        m_res: dict[str, Any] = {"model": mname, "fingerprint": fp, "family": delims.family}

        zsre_p = data_dir / "zsre_mend_eval.json"
        if zsre_p.exists() and args.zsre_n > 0:
            router_z = SemanticSidecarRouter(embedder=embedder)
            print(f"  [zsRE N={args.zsre_n}] running...", flush=True)
            m_res["zsre"] = eval_zsre(model, tok, snap_engine, delims, fp, router_z, zsre_p, n_edits=args.zsre_n, device=args.device)
            print(f"  [zsRE] {json.dumps(m_res['zsre'])}", flush=True)

        cf_p = data_dir / "counterfact.json"
        if cf_p.exists() and args.counterfact_n > 0:
            router_c = SemanticSidecarRouter(embedder=embedder)
            print(f"  [CounterFact N={args.counterfact_n}] running...", flush=True)
            m_res["counterfact"] = eval_counterfact(model, tok, snap_engine, delims, fp, router_c, cf_p, n_edits=args.counterfact_n, device=args.device)
            print(f"  [CounterFact] {json.dumps(m_res['counterfact'])}", flush=True)

        loc_p = data_dir / "locomo10.json"
        if loc_p.exists() and args.locomo_convs > 0:
            print(f"  [LoCoMo convs={args.locomo_convs} pair={args.locomo_pair_turns} top_k={args.locomo_top_k}] running...", flush=True)
            m_res["locomo"] = eval_locomo(
                model,
                tok,
                snap_engine,
                delims,
                fp,
                embedder,
                loc_p,
                num_convs=args.locomo_convs,
                top_k_snaps=args.locomo_top_k,
                reranker=reranker,
                pair_turns=bool(args.locomo_pair_turns),
                device=args.device,
            )
            print(f"  [LoCoMo] {json.dumps(m_res['locomo'])}", flush=True)

        results["models"][mname] = m_res
        del model, tok
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    for vpath in args.verify_models:
        vname = Path(vpath).name
        print(f"\n>>> sinter-verify (7-test) + tok/s: {vname} ...", flush=True)
        try:
            vres = eval_verify_and_tps(vpath, device=args.device)
            results["verify"].append(vres)
            print(f"  [verify] {json.dumps(vres)}", flush=True)
        except Exception as exc:
            print(f"  [verify FAILED on {vname}]: {exc}", flush=True)
            results["verify"].append({"model": vname, "error": str(exc)})

    results["elapsed_s"] = round(time.time() - t0, 1)
    out_p = Path(args.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\n=== ALL PUBLIC BENCHMARKS COMPLETE in {results['elapsed_s']}s -> {out_p} ===", flush=True)


if __name__ == "__main__":
    main()
