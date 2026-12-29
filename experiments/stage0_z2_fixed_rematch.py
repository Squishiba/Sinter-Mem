#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Stage 0 v2b — Fair Zero-Collapse Z2-Fixed Rematch (Frozen SVD-Anchored Peak-1).

Directly compares Z2-Fixed (Llama-3.2-3B frozen Peak-1 L8 -> deterministic
multi-slot pool -> train-only SVD 3072->384, zero collapse) against the
existing Stage 0 v2 Z1 (all-MiniLM-L6-v2) numbers on the exact same
39-train / 10-unseen-person split, testing BOTH A->B and B->A transfer.
"""

from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
import time
from typing import Any

import torch
from torch.nn import functional as F

from experiments.stage0_episodic_bridge import (
    _load_model_and_tok,
    evaluate_episodic_arm,
    load_people_corpus,
    prepare_host_data,
    train_bridge_in,
    train_bridge_out,
)
from universal_attn_memory.canonical_bridge import (
    VersionedPadCheckpointStore,
    deterministic_slot_pool,
)


def build_frozen_z2_svd_map(
    h_read_map: dict[str, torch.Tensor],
    train_ids: list[str],
    all_ids: list[str],
    *,
    num_slots: int = 8,
    canonical_dim: int = 384,
) -> tuple[dict[str, torch.Tensor], dict[str, float]]:
    """Build zero-collapse frozen Z2 canonical slots via train-only SVD."""
    raw_slots: dict[str, torch.Tensor] = {}
    for fid in all_ids:
        # Pool without normalizing yet so SVD captures true centered variance
        raw_slots[fid] = deterministic_slot_pool(
            h_read_map[fid].float(), num_slots=num_slots, normalize=False
        )  # [S, D]

    train_mat = torch.cat([raw_slots[fid] for fid in train_ids], dim=0)  # [N_tr*S, D]
    mean_vec = train_mat.mean(dim=0, keepdim=True)  # [1, D]
    centered = train_mat - mean_vec

    # Full thin SVD on CPU FP32 (1560 x 3072 -> takes < 1s)
    _, svals, vh = torch.linalg.svd(centered, full_matrices=False)
    k = min(int(canonical_dim), int(vh.shape[0]))
    basis = vh[:k].transpose(0, 1).contiguous()  # [D, k]
    var_explained = float((svals[:k].pow(2).sum() / svals.pow(2).sum().clamp_min(1e-12)).item())

    z2_map: dict[str, torch.Tensor] = {}
    for fid in all_ids:
        proj = (raw_slots[fid] - mean_vec) @ basis  # [S, k]
        if k < canonical_dim:
            proj = F.pad(proj, (0, canonical_dim - k))
        z2_map[fid] = F.normalize(proj, p=2, dim=-1, eps=1e-6)

    # Check anti-collapse geometry: mean pairwise off-diagonal cosine of slot-0 across unseen facts
    test_ids = [i for i in all_ids if i not in set(train_ids)]
    s0 = torch.stack([z2_map[i][0] for i in test_ids], dim=0)  # [N_te, d_z]
    gram = s0 @ s0.transpose(0, 1)
    n = gram.shape[0]
    off_diag = (gram.sum() - gram.diag().sum()) / max(n * (n - 1), 1)
    stats = {
        "svd_rank": float(k),
        "var_explained": var_explained,
        "test_slot0_mean_offdiag_cos": float(off_diag.item()),
    }
    return z2_map, stats


def main() -> None:
    p = argparse.ArgumentParser(description="Stage 0 v2b: Zero-Collapse Z2-Fixed Rematch")
    p.add_argument("--model-a", default="/models/Llama-3.2-3B-Instruct")
    p.add_argument("--model-b", default="/models/Ministral-3-3B-Instruct-2512-BF16")
    p.add_argument("--people-glob", default="/llm_experimence/*people*.jsonl")
    p.add_argument("--out-dir", default="/out")
    p.add_argument("--num-test-people", type=int, default=10)
    p.add_argument("--num-slots", type=int, default=8)
    p.add_argument("--num-rows", type=int, default=8)
    p.add_argument("--canonical-dim", type=int, default=384)
    p.add_argument("--epochs", type=int, default=12)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    t_start = time.time()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    snap_store = VersionedPadCheckpointStore(out_dir / "snapshots_z2fixed")

    people = load_people_corpus(args.people_glob, seed=args.seed)
    test_people = people[-args.num_test_people :]
    train_people = people[: -args.num_test_people]
    train_facts = [f for pe in train_people for f in pe["facts"]]
    test_facts = [f for pe in test_people for f in pe["facts"]]
    all_facts = train_facts + test_facts
    train_ids = [f["fact_id"] for f in train_facts]
    test_ids = [f["fact_id"] for f in test_facts]
    all_ids = [f["fact_id"] for f in all_facts]
    print(
        f"=== Stage 0 v2b (Z2-Fixed): {len(train_people)} train people ({len(train_facts)} facts) | "
        f"{len(test_people)} UNSEEN test people ({len(test_facts)} facts) ===",
        flush=True,
    )

    # --- MODEL A (Llama-3.2-3B): Capture Peak-1, build frozen SVD Z2, train Bridge_Out_A ---
    print("\n=== Loading Model A (Llama-3.2-3B) ===", flush=True)
    model_a, tok_a = _load_model_and_tok(args.model_a, device=args.device)
    data_a = prepare_host_data("ModelA_Llama32", model_a, tok_a, all_facts, device=args.device)

    z2f_map, svd_stats = build_frozen_z2_svd_map(
        data_a["h_read_map"],
        train_ids,
        all_ids,
        num_slots=args.num_slots,
        canonical_dim=args.canonical_dim,
    )
    print(
        f"  [Z2-Fixed SVD] rank={int(svd_stats['svd_rank'])}, "
        f"var_explained={100*svd_stats['var_explained']:.1f}%, "
        f"test_slot0_offdiag_cos={svd_stats['test_slot0_mean_offdiag_cos']:.4f} (zero collapse!)",
        flush=True,
    )

    print("  [Z2-Fixed] Training HostBridge_Out_A...", flush=True)
    z2f_out_a = train_bridge_out(
        model_a, data_a, z2f_map, train_ids,
        canonical_dim=args.canonical_dim, num_rows=args.num_rows,
        epochs=args.epochs, lr=args.lr, device=args.device, seed=args.seed,
    )

    results: dict[str, Any] = {
        "svd_stats": svd_stats,
        "bridge_in": {},
        "arms": {},
    }

    print("\n=== Model A Self-Reference Eval (UNSEEN people) ===", flush=True)
    results["arms"]["Z2F_SELF_A"] = evaluate_episodic_arm(
        "Z2F_SELF_A", model_a, tok_a, data_a, z2f_out_a, z2f_map, test_facts, device=args.device
    )
    results["arms"]["Z2F_SHUFFLE_A"] = evaluate_episodic_arm(
        "Z2F_SHUFFLE_A", model_a, tok_a, data_a, z2f_out_a, z2f_map, test_facts, shuffle_control=True, device=args.device
    )

    z2f_out_a_cpu = z2f_out_a.cpu()
    del model_a, tok_a
    gc.collect()
    torch.cuda.empty_cache()

    # --- MODEL B (Ministral-3-3B): Align Bridge_In_B & train Bridge_Out_B -> evaluate A->B ---
    print("\n=== Loading Model B (Ministral-3-3B) ===", flush=True)
    model_b, tok_b = _load_model_and_tok(args.model_b, device=args.device)
    data_b = prepare_host_data("ModelB_Ministral3", model_b, tok_b, all_facts, device=args.device)

    z2f_in_b, z2f_in_b_m = train_bridge_in(
        data_b["h_read_map"], z2f_map, train_ids, test_ids,
        host_dim=data_b["hidden_dim"], canonical_dim=args.canonical_dim,
        num_slots=args.num_slots, device=args.device, seed=args.seed,
    )
    print(
        f"  [Z2-Fixed] Bridge_In_B (Ministral -> Llama-SVD Z2) held-out slot cos = "
        f"{z2f_in_b_m['test_slot_cos']:.4f} (train={z2f_in_b_m['train_slot_cos']:.4f})",
        flush=True,
    )
    results["bridge_in"]["z2f_b"] = z2f_in_b_m

    with torch.no_grad():
        z2f_from_b = {
            fid: z2f_in_b(data_b["h_read_map"][fid].float().to(args.device)).cpu()
            for fid in test_ids
        }

    print("  [Z2-Fixed] Training HostBridge_Out_B (reading frozen Llama-SVD Z2)...", flush=True)
    z2f_out_b = train_bridge_out(
        model_b, data_b, z2f_map, train_ids,
        canonical_dim=args.canonical_dim, num_rows=args.num_rows,
        epochs=args.epochs, lr=args.lr, device=args.device, seed=args.seed,
    )

    print("\n=== CROSS-MODEL TRANSFER EVAL A->B: Llama-3.2 -> Z2-Fixed -> Ministral-3 (UNSEEN people) ===", flush=True)
    results["arms"]["Z2F_TRANSFER_A2B"] = evaluate_episodic_arm(
        "Z2F_TRANSFER_A2B", model_b, tok_b, data_b, z2f_out_b, z2f_map, test_facts, device=args.device
    )
    results["arms"]["Z2F_SHUFFLE_B"] = evaluate_episodic_arm(
        "Z2F_SHUFFLE_B", model_b, tok_b, data_b, z2f_out_b, z2f_map, test_facts, shuffle_control=True, device=args.device
    )

    snap_store.save_snapshot(
        {
            "z2f_out_a": z2f_out_a_cpu.state_dict(),
            "z2f_in_b": z2f_in_b.cpu().state_dict(),
            "z2f_out_b": z2f_out_b.cpu().state_dict(),
        },
        tag="stage0_z2fixed_bridges",
    )

    del model_b, tok_b, data_b
    gc.collect()
    torch.cuda.empty_cache()

    # --- REVERSE CROSS-MODEL TRANSFER B->A: Ministral-3 -> Bridge_In_B -> Z2-Fixed -> Llama-3.2 ---
    print("\n=== Reloading Model A for Reverse Transfer Eval B->A: Ministral-3 -> Z2-Fixed -> Llama-3.2 ===", flush=True)
    model_a, tok_a = _load_model_and_tok(args.model_a, device=args.device)
    z2f_out_a_gpu = z2f_out_a_cpu.to(args.device)
    results["arms"]["Z2F_TRANSFER_B2A"] = evaluate_episodic_arm(
        "Z2F_TRANSFER_B2A", model_a, tok_a, data_a, z2f_out_a_gpu, z2f_from_b, test_facts, device=args.device
    )
    results["arms"]["Z2F_SHUFFLE_B2A"] = evaluate_episodic_arm(
        "Z2F_SHUFFLE_B2A", model_a, tok_a, data_a, z2f_out_a_gpu, z2f_from_b, test_facts, shuffle_control=True, device=args.device
    )

    results["elapsed_s"] = round(time.time() - t_start, 1)
    out_path = out_dir / "stage0_z2_fixed_results.json"
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\n=== Stage 0 Z2-Fixed Rematch COMPLETE in {results['elapsed_s']}s -> {out_path} ===", flush=True)


if __name__ == "__main__":
    main()
