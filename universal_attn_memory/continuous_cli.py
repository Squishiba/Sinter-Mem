#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Interactive CLI for Continuous Sinter (Stage 3).

Chat across restarts with a never-erased multi-timescale weight-pad, watch
older memories smoothly fade and reheat on recall, supersede outdated facts
live, roll back to SHA-256 checkpoints, and hot-swap local HF host models
(e.g. Llama-3.2 <-> Ministral-3) in ~2 seconds with zero bridge training.

Example:
  python3 -m universal_attn_memory.continuous_cli \\
    --model /models/Ministral-3-3B-Instruct-2512-BF16 \\
    --pad-dir ./my_continuous_mind \\
    --codec-backbone /path/to/bge-large-en-v1.5 \\
    --codec-dir /path/to/snapshots_sinter_codec
"""

from __future__ import annotations

import argparse
import gc
from pathlib import Path
import sys
from typing import Any

import torch

from .continuous_session import ContinuousSessionConfig, ContinuousSinterSession
from .semantic_router import HashNgramEmbedder, HuggingFaceCPUEmbedder
from .sinter_codec import SinterDualCodecEmbedder


def _heat_bar(heat: float, width: int = 10) -> str:
    h = min(1.0, max(0.0, float(heat)))
    filled = int(round(h * width))
    return "[" + ("█" * filled) + ("░" * (width - filled)) + f"] {h:.2f}"


def _load_hf_host(model_path: str, device: str) -> tuple[Any, Any]:
    from transformers import AutoModelForCausalLM, AutoTokenizer

    dtype = torch.bfloat16 if str(device).startswith("cuda") else torch.float32
    tok = AutoTokenizer.from_pretrained(model_path)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    try:
        model = AutoModelForCausalLM.from_pretrained(model_path, torch_dtype=dtype).to(device).eval()
    except Exception:
        from transformers import AutoModelForImageTextToText

        model = AutoModelForImageTextToText.from_pretrained(model_path, torch_dtype=dtype).to(device).eval()
    return model, tok


def _build_encoder(args: argparse.Namespace) -> Any:
    if args.codec_dir and args.codec_backbone:
        print(f"[encoder] Loading SinterDualCodec from {args.codec_dir}...", flush=True)
        return SinterDualCodecEmbedder.from_checkpoint(
            args.codec_backbone,
            args.codec_dir,
            device=args.codec_device,
        )
    if args.embedder:
        print(f"[encoder] Loading HuggingFaceCPUEmbedder({args.embedder})...", flush=True)
        return HuggingFaceCPUEmbedder(args.embedder)
    print("[encoder] Using zero-dependency HashNgramEmbedder (pass --codec-dir or --embedder for neural routing).", flush=True)
    return HashNgramEmbedder(dim=384)


def _print_help() -> None:
    print(
        "\nContinuous Sinter Commands:\n"
        "  /remember <fact>                Store a lived fact/preference (auto-supersedes matching topic)\n"
        "  /pin <fact>                     Store a non-fading core identity truth\n"
        "  /supersede <old> || <new>       Explicitly supersede an older fact with a newer truth\n"
        "  /memories                       List all active memories with live heat bars & history\n"
        "  /status                         Show pad turn clock, MoE bank stats, and host info\n"
        "  /fade <N>                       Simulate N conversational turns passing (watch smooth fade)\n"
        "  /save [tag]                     Save an atomic SHA-256 snapshot of the lived pad\n"
        "  /snapshots                      List saved SHA-256 snapshots\n"
        "  /rollback [version]             Roll back lived pad + host KV cache to a saved snapshot\n"
        "  /swap <model_path>              Hot-swap to another local HF model (~2s warmup, same mind!)\n"
        "  /forget <anchor_id>             Remove an anchor by ID\n"
        "  /clear-window                   Clear rolling short-term turns (keeps M_theta intact)\n"
        "  /help                           Show this help\n"
        "  /quit                           Save & exit\n",
        flush=True,
    )


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Interactive Continuous Sinter CLI (Stage 3)")
    p.add_argument("--model", required=True, help="Path or HF ID of local host model")
    p.add_argument("--pad-dir", default="./sinter_continuous_pad", help="Persistent SHA-256 pad directory")
    p.add_argument("--codec-backbone", default="", help="Path/ID of SinterDualCodec backbone (e.g. bge-large-en-v1.5)")
    p.add_argument("--codec-dir", default="", help="Directory of trained SinterDualCodec snapshot store")
    p.add_argument("--embedder", default="", help="Optional fallback HF CPU embedder (e.g. all-MiniLM-L6-v2)")
    p.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    p.add_argument("--codec-device", default="cpu", help="Device for SinterDualCodec (cpu keeps GPU free)")
    p.add_argument("--recent-window", type=int, default=6, help="Recent turns kept verbatim before gradual graduation")
    p.add_argument("--max-new-tokens", type=int, default=160)
    p.add_argument("--autosave-every", type=int, default=5)
    args = p.parse_args(argv)

    encoder = _build_encoder(args)
    sess_cfg = ContinuousSessionConfig(
        recent_window_turns=args.recent_window,
        max_new_tokens=args.max_new_tokens,
        autosave_every_turns=args.autosave_every,
    )
    sess = ContinuousSinterSession.open(
        Path(args.pad_dir),
        encoder=encoder,
        session_config=sess_cfg,
        device="cpu",
    )

    print(f"[host] Loading {args.model} on {args.device}...", flush=True)
    model, tok = _load_hf_host(args.model, args.device)
    rep = sess.attach_host(model, tok, host_name=Path(args.model).name, device=args.device)
    print(
        f"[ready] Host={rep.host_name} ({rep.model_fingerprint}, {rep.delimiters_family}) | "
        f"Warmed {rep.snapshots_captured}/{rep.anchors_total} snapshots in {rep.warmup_s:.2f}s "
        f"({rep.ms_per_snapshot:.1f} ms/mem) | Turn={sess.pad.status_summary()['turn']}",
        flush=True,
    )
    print("Type /help for commands, or start chatting.\n", flush=True)

    try:
        while True:
            try:
                line = input("you> ").strip()
            except EOFError:
                break
            if not line:
                continue

            if line in ("/quit", "/exit"):
                rec = sess.save_checkpoint(tag="exit")
                print(f"[saved] Snapshot v{rec.version} ({rec.snapshot_id}, sha256={rec.sha256[:12]}...)", flush=True)
                break
            if line == "/help":
                _print_help()
                continue
            if line == "/status":
                st = sess.pad.status_summary()
                print(
                    f"  Host: {sess._host_name} ({sess._host_fingerprint})\n"
                    f"  Turn: {st['turn']} | Recent window: {len(sess.recent_turns)}/{sess.cfg.recent_window_turns}\n"
                    f"  MoE Banks: {st['num_banks']} (mean heat {st['mean_bank_heat']:.2f}) | W_slow writes: {st['slow_writes']}\n"
                    f"  Anchors: {st['num_anchors']} (pinned={st['pinned_anchors']}, core={st['core_anchors']}, "
                    f"fading={st['fading_anchors']}, superseded={st['superseded_revisions']}, mean_heat={st['mean_anchor_heat']:.2f})",
                    flush=True,
                )
                continue
            if line == "/memories":
                mems = sess.list_memories()
                if not mems:
                    print("  (no memories stored yet)", flush=True)
                for m in mems:
                    flags = []
                    if m["pinned"]:
                        flags.append("PIN")
                    if m["core"]:
                        flags.append("CORE")
                    if m["superseded_history"]:
                        flags.append(f"rev+{len(m['superseded_history'])}")
                    ftag = f" [{' '.join(flags)}]" if flags else ""
                    print(
                        f"  {m['anchor_id']} {_heat_bar(m['heat'])} (recalls={m['recall_count']}, t={m['turn']}){ftag}\n"
                        f"    {m['text']}",
                        flush=True,
                    )
                continue
            if line.startswith("/remember "):
                fact = line[len("/remember ") :].strip()
                info = sess.remember(fact)
                tag = "superseded" if info.get("superseded_anchor_id") else "stored"
                print(
                    f"  [{tag}] {info['anchor_id']} -> bank #{info['bank_id']} "
                    f"(banks={info['num_banks']}, snap={info['snapshot_captured']})",
                    flush=True,
                )
                continue
            if line.startswith("/pin "):
                fact = line[len("/pin ") :].strip()
                info = sess.remember(fact, pinned=True, consolidate_slow=True)
                print(f"  [pinned] {info['anchor_id']} -> bank #{info['bank_id']} + W_slow", flush=True)
                continue
            if line.startswith("/supersede "):
                body = line[len("/supersede ") :].strip()
                if "||" not in body:
                    print("  Usage: /supersede <old fact or topic> || <new updated fact>", flush=True)
                    continue
                old_part, new_part = [s.strip() for s in body.split("||", 1)]
                info = sess.supersede(old_part, new_part)
                print(
                    f"  [superseded] {info['anchor_id']} (prior_cos={info['matched_prior_cos']:.3f}) -> {new_part}",
                    flush=True,
                )
                continue
            if line.startswith("/fade "):
                try:
                    n_turns = int(line[len("/fade ") :].strip())
                except ValueError:
                    print("  Usage: /fade <integer_turns>", flush=True)
                    continue
                st = sess.simulate_turns_passing(n_turns)
                print(
                    f"  [faded +{n_turns} turns -> t={st['turn']}] "
                    f"mean_anchor_heat={st['mean_anchor_heat']:.3f}, fading={st['fading_anchors']}/{st['num_anchors']}",
                    flush=True,
                )
                continue
            if line.startswith("/save"):
                tag = line[len("/save") :].strip() or "manual"
                rec = sess.save_checkpoint(tag=tag)
                print(f"  [saved] v{rec.version} ({rec.snapshot_id}, sha256={rec.sha256[:12]}...)", flush=True)
                continue
            if line == "/snapshots":
                snaps = sess.list_snapshots()
                if not snaps:
                    print("  (no snapshots yet)", flush=True)
                for s in snaps:
                    print(f"  v{s.version}: {s.snapshot_id} | sha256={s.sha256[:12]}... | {s.created_at}", flush=True)
                continue
            if line.startswith("/rollback"):
                arg = line[len("/rollback") :].strip()
                ver = int(arg) if arg else None
                rec = sess.rollback(version=ver)
                print(
                    f"  [rolled back] v{rec.version} ({rec.snapshot_id}) | "
                    f"anchors={len(sess.pad.exact_anchors)}, window={len(sess.recent_turns)}",
                    flush=True,
                )
                continue
            if line.startswith("/forget "):
                aid = line[len("/forget ") :].strip()
                ok = sess.pad.forget_anchor(aid)
                print(f"  [{'removed' if ok else 'not found'}] {aid}", flush=True)
                continue
            if line == "/clear-window":
                sess.recent_turns.clear()
                print("  [window cleared; M_theta preserved]", flush=True)
                continue
            if line.startswith("/swap "):
                new_path = line[len("/swap ") :].strip()
                sess.detach_host()
                del model, tok
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                print(f"  [swap] Loading {new_path} on {args.device}...", flush=True)
                model, tok = _load_hf_host(new_path, args.device)
                rep = sess.attach_host(model, tok, host_name=Path(new_path).name, device=args.device)
                print(
                    f"  [swapped!] Host={rep.host_name} ({rep.model_fingerprint}) | "
                    f"Warmed {rep.snapshots_captured} snapshots in {rep.warmup_s:.2f}s ({rep.ms_per_snapshot:.1f} ms/mem)",
                    flush=True,
                )
                continue

            # Regular continuous chat turn!
            res = sess.chat(line)
            if res.recalled_anchors:
                rec_bits = ", ".join(
                    f"{a['anchor_id']}(cos={a['score']:.2f}, heat={a['heat_before']:.2f}->{a['heat']:.2f})"
                    for a in res.recalled_anchors
                )
                print(f"  [memory: {rec_bits} | snaps={res.snapshots_stacked} | {res.latency_ms:.0f}ms]", flush=True)
            else:
                print(f"  [memory: idle | {res.latency_ms:.0f}ms]", flush=True)
            if res.graduated_turn:
                print(f"  [graduated old turn t={res.graduated_turn['origin_turn']} -> {res.graduated_turn['anchor_id']}]", flush=True)
            print(f"ai> {res.reply}\n", flush=True)
    except KeyboardInterrupt:
        print("\n[interrupted]", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
