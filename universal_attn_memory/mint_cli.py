# SPDX-License-Identifier: Apache-2.0
"""Fast CLI for zero-dreaming lesson minting, inspection, and removal (.ball.pt).

Examples:
  python -m universal_attn_memory.mint_cli --mode instant \
    --writer writer.pt --lesson-id PB-02 --lesson-hidden rule.pt \
    --bundle ball.ball.pt --out ball.ball.pt --layer-id 15
  python -m universal_attn_memory.mint_cli --mode info --bundle ball.ball.pt
  python -m universal_attn_memory.mint_cli --mode remove --bundle ball.ball.pt --lesson-id PB-02 --out ball.ball.pt
"""

from __future__ import annotations

import argparse
import json
import pathlib
import time
import urllib.request
from typing import Any, Sequence

import torch

from .adapter import (
    GenericGQAMemoryAdapter,
    MemoryAttentionAdapter,
    NemoChonkDSAMemoryAdapter,
    Qwen4QSAMemoryAdapter,
)
from .compiler import LessonCompiler, load_lesson_sources_jsonl
from .consolidator import AnalyticProjectionConsolidator
from .lesson_writer import LessonWriterHead
from .lifecycle import MemoryLifecycleManager
from .memory_ball import MemoryBall
from .relevance_gate import LayerHiddenRelevanceGate
from .serving_hook import MemoryBallBundle
from .store import SQLiteLessonStore


def _build_adapter(
    adapter_name: str,
    *,
    layer_id: int,
    hidden_dim: int,
    existing_bundle: MemoryBallBundle | None = None,
) -> MemoryAttentionAdapter:
    if existing_bundle is not None:
        info = existing_bundle.adapter_info
        return GenericGQAMemoryAdapter(
            layer_id=layer_id,
            num_q_heads=int(info["num_q_heads"]),
            num_kv_heads=int(info["num_kv_heads"]),
            head_dim=int(info["head_dim"]),
            v_head_dim=int(info["v_head_dim"]),
            kv_dtype=str(info["kv_dtype"]),
            rope_mode=str(info["rope_mode"]),
        )
    if adapter_name == "qwen4_mi100":
        return Qwen4QSAMemoryAdapter.for_mi100_qwen4_35b(layer_id=layer_id)
    if adapter_name == "qwen4_v620":
        return Qwen4QSAMemoryAdapter.for_v620_swift15(layer_id=layer_id)
    if adapter_name == "nemochonk_nano":
        return NemoChonkDSAMemoryAdapter.for_nemochonk_nano(layer_id=layer_id)
    return GenericGQAMemoryAdapter(
        layer_id=layer_id,
        num_q_heads=1,
        num_kv_heads=1,
        head_dim=hidden_dim,
        v_head_dim=hidden_dim,
        kv_dtype="float32",
        rope_mode="none",
    )


def _load_lesson_hidden_file(path: str | pathlib.Path) -> torch.Tensor:
    obj = torch.load(str(path), map_location="cpu", weights_only=False)
    if isinstance(obj, torch.Tensor):
        return obj
    if isinstance(obj, dict):
        for key in ("hidden", "lesson_hidden", "hidden_states", "rows"):
            if key in obj:
                return torch.as_tensor(obj[key])
        raise ValueError(f"Unrecognized hidden checkpoint keys: {sorted(obj.keys())}")
    raise ValueError(f"Unsupported hidden payload type: {type(obj).__name__}")


def _capture_hidden_from_endpoint(
    base_url: str,
    lesson_text: str,
    *,
    layer_id: int,
    endpoint_path: str = "/v1/attn_memory/capture_hidden",
    timeout_s: float = 30.0,
) -> torch.Tensor:
    url = base_url.rstrip("/") + endpoint_path
    body = json.dumps({"text": lesson_text, "layer_id": int(layer_id)}).encode("utf-8")
    req = urllib.request.Request(
        url, data=body, headers={"Content-Type": "application/json"}, method="POST"
    )
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    if "hidden" not in data:
        raise ValueError(f"Endpoint {url} response missing 'hidden' field")
    return torch.tensor(data["hidden"], dtype=torch.float32)


def _bundle_info_dict(bundle: MemoryBallBundle) -> dict[str, Any]:
    gs = bundle.gate_state or {}
    entries = gs.get("entries", {})
    lessons = []
    for lid, sp in sorted(bundle.spans.items(), key=lambda kv: (kv[1].layer_id, kv[1].start)):
        ge = entries.get(lid)
        lessons.append(
            {
                "lesson_id": lid,
                "layer_id": sp.layer_id,
                "span": [sp.start, sp.end],
                "num_rows": sp.end - sp.start,
                "threshold": (None if ge is None else float(ge["threshold"])),
                "gain_active": (None if ge is None else float(ge["gain_active"])),
            }
        )
    return {
        "layer_ids": list(bundle.layer_ids),
        "adapter": dict(bundle.adapter_info),
        "has_raw_lessons": bundle.raw_lessons is not None,
        "gate_pool_mode": gs.get("pool_mode", "none" if not gs else "vector"),
        "window_size": gs.get("window_size"),
        "window_stride": gs.get("window_stride"),
        "num_lessons": len(lessons),
        "lessons": lessons,
    }


def _cmd_instant(args: argparse.Namespace) -> dict[str, Any]:
    t0 = time.perf_counter()
    writer_ckpt = torch.load(str(args.writer), map_location="cpu", weights_only=False)
    writer = LessonWriterHead.from_state_dict(writer_ckpt, device="cpu")

    if args.lesson_hidden:
        hidden = _load_lesson_hidden_file(args.lesson_hidden)
    elif args.base_url and args.lesson_text:
        hidden = _capture_hidden_from_endpoint(
            args.base_url, args.lesson_text, layer_id=args.layer_id
        )
    else:
        raise SystemExit("--mode instant requires either --lesson-hidden or (--base-url + --lesson-text)")

    bundle_path = pathlib.Path(args.bundle) if args.bundle else None
    existing: MemoryBallBundle | None = None
    if bundle_path is not None and bundle_path.exists():
        existing = MemoryBallBundle.load(bundle_path)

    adapter = _build_adapter(
        args.adapter,
        layer_id=args.layer_id,
        hidden_dim=writer.hidden_dim,
        existing_bundle=existing,
    )

    w_k = w_v = k_norm = router_w = None
    if args.proj_ckpt:
        pc = torch.load(str(args.proj_ckpt), map_location="cpu", weights_only=False)
        w_k = torch.as_tensor(pc["w_k"])
        w_v = torch.as_tensor(pc["w_v"])
        if "k_norm_weight" in pc and pc["k_norm_weight"] is not None:
            k_norm = torch.as_tensor(pc["k_norm_weight"])
        if "router_weight" in pc and pc["router_weight"] is not None:
            router_w = torch.as_tensor(pc["router_weight"])

    spec, gate_entry = writer.mint_lesson(
        args.lesson_id,
        hidden,
        layer_id=args.layer_id,
        threshold=args.threshold,
        gain_active=args.gain_active,
        router_weight=router_w,
        adapter=(adapter if (w_k is not None and w_v is not None) else None),
        w_k=w_k,
        w_v=w_v,
        k_norm_weight=k_norm,
    )

    if existing is not None:
        if existing.raw_lessons is None:
            raise ValueError("Existing bundle lacks raw_lessons; cannot reconsolidate on add")
        ball, gate = existing.materialize(device="cpu")
        if args.layer_id not in ball.layer_ids:
            raise ValueError(f"layer_id={args.layer_id} not in bundle layer_ids={ball.layer_ids}")
    else:
        ball = MemoryBall(layer_ids=(args.layer_id,))
        gate = LayerHiddenRelevanceGate(
            feature_dim=writer.hidden_dim,
            pool_mode=args.pool_mode,
            window_size=args.window_size,
            window_stride=args.window_stride,
        )

    if gate is None:
        gate = LayerHiddenRelevanceGate(
            feature_dim=writer.hidden_dim,
            pool_mode=args.pool_mode,
            window_size=args.window_size,
            window_stride=args.window_stride,
        )

    ball.add_lesson(spec)
    consolidator = AnalyticProjectionConsolidator(ortho_strength=args.ortho_strength)
    ball.consolidate(consolidator)
    gate.add_entry(gate_entry)

    out_path = pathlib.Path(args.out or args.bundle)
    if out_path is None:
        raise SystemExit("--out (or existing --bundle) is required")
    updated = MemoryBallBundle.from_components(ball, adapter, gate, include_raw_lessons=True)
    updated.save(out_path)
    elapsed_ms = (time.perf_counter() - t0) * 1e3
    return {"mode": "instant", "out": str(out_path), "elapsed_ms": round(elapsed_ms, 2), **_bundle_info_dict(updated)}


def _cmd_info(args: argparse.Namespace) -> dict[str, Any]:
    out: dict[str, Any] = {"mode": "info"}
    if args.bundle:
        bundle = MemoryBallBundle.load(args.bundle)
        out["bundle"] = str(args.bundle)
        out.update(_bundle_info_dict(bundle))
    if args.db:
        with SQLiteLessonStore(args.db) as db:
            lessons = db.list_lessons()
            by_status: dict[str, int] = {}
            for ls in lessons:
                by_status[ls.status] = by_status.get(ls.status, 0) + 1
            out["db"] = str(args.db)
            out["has_fts5"] = db.has_fts5
            out["db_num_lessons"] = len(lessons)
            out["db_by_status"] = by_status
            out["db_artifacts"] = len(db.get_artifact_refs())
            out["db_lessons"] = [ls.to_dict() for ls in lessons]
    return out


def _cmd_remove(args: argparse.Namespace) -> dict[str, Any]:
    bundle = MemoryBallBundle.load(args.bundle)
    if bundle.raw_lessons is None:
        raise ValueError("Bundle lacks raw_lessons; cannot reconsolidate after remove")
    ball, gate = bundle.materialize(device="cpu")
    removed = ball.remove_lesson(args.lesson_id)
    if gate is not None:
        gate.remove_lesson(args.lesson_id)
    if removed:
        ball.consolidate(AnalyticProjectionConsolidator(ortho_strength=args.ortho_strength))
    else:
        ball._dirty = False
    info = bundle.adapter_info
    adapter = GenericGQAMemoryAdapter(
        layer_id=int(info["layer_id"]),
        num_q_heads=int(info["num_q_heads"]),
        num_kv_heads=int(info["num_kv_heads"]),
        head_dim=int(info["head_dim"]),
        v_head_dim=int(info["v_head_dim"]),
        kv_dtype=str(info["kv_dtype"]),
        rope_mode=str(info["rope_mode"]),
    )
    updated = MemoryBallBundle.from_components(ball, adapter, gate, include_raw_lessons=True, metadata=bundle.metadata)
    out_path = pathlib.Path(args.out or args.bundle)
    updated.save(out_path)
    return {"mode": "remove", "lesson_id": args.lesson_id, "removed": removed, "out": str(out_path), **_bundle_info_dict(updated)}


def _cmd_compile(args: argparse.Namespace) -> dict[str, Any]:
    sources = load_lesson_sources_jsonl(args.sources)
    writer = None
    if args.writer:
        writer_ckpt = torch.load(str(args.writer), map_location="cpu", weights_only=False)
        writer = LessonWriterHead.from_state_dict(writer_ckpt, device="cpu")
    existing = MemoryBallBundle.load(args.bundle) if (args.bundle and pathlib.Path(args.bundle).exists()) else None
    off_kl_map: dict[str, float] = {}
    if args.off_kl_json:
        off_kl_map = {str(k): float(v) for k, v in json.loads(pathlib.Path(args.off_kl_json).read_text(encoding="utf-8")).items()}
    hidden_dir = pathlib.Path(args.hidden_dir) if args.hidden_dir else None

    w_k = w_v = k_norm = router_w = None
    if args.proj_ckpt:
        pc = torch.load(str(args.proj_ckpt), map_location="cpu", weights_only=False)
        w_k = torch.as_tensor(pc["w_k"])
        w_v = torch.as_tensor(pc["w_v"])
        if "k_norm_weight" in pc and pc["k_norm_weight"] is not None:
            k_norm = torch.as_tensor(pc["k_norm_weight"])
        if "router_weight" in pc and pc["router_weight"] is not None:
            router_w = torch.as_tensor(pc["router_weight"])

    adapter = None
    if existing is None and writer is not None:
        adapter = _build_adapter(args.adapter, layer_id=args.layer_id, hidden_dim=writer.hidden_dim)

    def _get_hidden(rec):
        if hidden_dir is None:
            raise SystemExit("--mode compile with --writer requires --hidden-dir")
        return _load_lesson_hidden_file(hidden_dir / f"{rec.lesson_id}.pt")

    measure_fn = (lambda rec: off_kl_map[rec.lesson_id]) if args.off_kl_json else None
    # Note: when an off_kl map is supplied, skip entries present with values below threshold.
    if args.off_kl_json:
        measure_fn = lambda rec: off_kl_map.get(rec.lesson_id, float("inf"))

    compiler = LessonCompiler(
        layer_id=args.layer_id,
        writer=writer,
        consolidator=AnalyticProjectionConsolidator(ortho_strength=args.ortho_strength),
        off_kl_threshold=args.off_kl_threshold,
        duplicate_cos_threshold=args.duplicate_cos_threshold,
        pool_mode=args.pool_mode,
        window_size=args.window_size,
        window_stride=args.window_stride,
    )
    bundle, report = compiler.compile_sources(
        sources,
        get_lesson_hidden=(_get_hidden if writer is not None else None),
        measure_off_kl=measure_fn,
        router_weight=router_w,
        adapter=adapter,
        w_k=w_k,
        w_v=w_v,
        k_norm_weight=k_norm,
        existing_bundle=existing,
    )
    out_path = pathlib.Path(args.out or args.bundle)
    bundle.save(out_path)
    return {"mode": "compile", "out": str(out_path), "report": report.to_dict(), **_bundle_info_dict(bundle)}


def _cmd_prune(args: argparse.Namespace) -> dict[str, Any]:
    db_ctx: SQLiteLessonStore | None = SQLiteLessonStore(args.db) if args.db else None
    try:
        mgr = MemoryLifecycleManager(store=db_ctx)
        if db_ctx is None:
            mgr.load_from_jsonl(args.sources)
        report = mgr.prune_stale(max_idle_days=args.max_idle_days, dry_run=args.dry_run)
        synced = 0
        bundle_removed: list[str] = []
        if not args.dry_run:
            if args.sources:
                synced = mgr.sync_jsonl(args.sources)
            if args.bundle and pathlib.Path(args.bundle).exists() and report.archived_ids:
                bundle = MemoryBallBundle.load(args.bundle)
                if bundle.raw_lessons is not None:
                    ball, gate = bundle.materialize(device="cpu")
                    for lid in report.archived_ids:
                        if ball.remove_lesson(lid):
                            bundle_removed.append(lid)
                        if gate is not None:
                            gate.remove_lesson(lid)
                    if bundle_removed:
                        ball.consolidate(AnalyticProjectionConsolidator(ortho_strength=args.ortho_strength))
                    else:
                        ball._dirty = False
                    info = bundle.adapter_info
                    adapter = GenericGQAMemoryAdapter(
                        layer_id=int(info["layer_id"]),
                        num_q_heads=int(info["num_q_heads"]),
                        num_kv_heads=int(info["num_kv_heads"]),
                        head_dim=int(info["head_dim"]),
                        v_head_dim=int(info["v_head_dim"]),
                        kv_dtype=str(info["kv_dtype"]),
                        rope_mode=str(info["rope_mode"]),
                    )
                    updated = MemoryBallBundle.from_components(
                        ball, adapter, gate, include_raw_lessons=True, metadata=bundle.metadata
                    )
                    updated.save(pathlib.Path(args.out or args.bundle))
        return {
            "mode": "prune",
            "sources": (None if not args.sources else str(args.sources)),
            "db": (None if not args.db else str(args.db)),
            "max_idle_days": float(args.max_idle_days),
            "synced": synced,
            "bundle_removed": bundle_removed,
            "report": report.to_dict(),
        }
    finally:
        if db_ctx is not None:
            db_ctx.close()


def _cmd_restore(args: argparse.Namespace) -> dict[str, Any]:
    db_ctx: SQLiteLessonStore | None = SQLiteLessonStore(args.db) if args.db else None
    try:
        mgr = MemoryLifecycleManager(store=db_ctx)
        if db_ctx is None:
            mgr.load_from_jsonl(args.sources)
        rec = mgr.restore(args.lesson_id, reason="cli_restore")
        synced = mgr.sync_jsonl(args.sources) if args.sources else 0
        return {
            "mode": "restore",
            "sources": (None if not args.sources else str(args.sources)),
            "db": (None if not args.db else str(args.db)),
            "lesson_id": args.lesson_id,
            "synced": synced,
            "record": rec.to_dict(),
        }
    finally:
        if db_ctx is not None:
            db_ctx.close()


def _cmd_import_jsonl(args: argparse.Namespace) -> dict[str, Any]:
    with SQLiteLessonStore(args.db) as db:
        count = db.import_jsonl(args.sources)
        return {"mode": "import-jsonl", "db": str(args.db), "sources": str(args.sources), "imported": count}


def _cmd_export_jsonl(args: argparse.Namespace) -> dict[str, Any]:
    with SQLiteLessonStore(args.db) as db:
        count = db.export_jsonl(args.out)
        return {"mode": "export-jsonl", "db": str(args.db), "out": str(args.out), "exported": count}


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Zero-dreaming UAM lesson minting CLI (.ball.pt)")
    p.add_argument(
        "--mode",
        choices=("instant", "info", "remove", "compile", "prune", "restore", "import-jsonl", "export-jsonl"),
        required=True,
    )
    p.add_argument("--db", type=str, help="Optional SQLite LessonStore path (e.g. sinter.db)")
    p.add_argument("--sources", type=str, help="Path to portable lessons JSONL (for --mode compile/prune/restore/import-jsonl)")
    p.add_argument("--max-idle-days", type=float, default=60.0, help="Idle threshold in days for --mode prune")
    p.add_argument("--dry-run", action="store_true", help="Report stale lessons without modifying files (--mode prune)")
    p.add_argument("--hidden-dir", type=str, help="Directory with <lesson_id>.pt Layer-L hidden tensors")
    p.add_argument("--off-kl-json", type=str, help="Optional JSON mapping {lesson_id: off_kl}")
    p.add_argument("--off-kl-threshold", type=float, default=2.5)
    p.add_argument("--duplicate-cos-threshold", type=float, default=0.92)
    p.add_argument("--bundle", type=str, help="Path to existing (or target) .ball.pt bundle")
    p.add_argument("--out", type=str, help="Output .ball.pt path (defaults to --bundle)")
    p.add_argument("--writer", type=str, help="Path to LessonWriterHead checkpoint (.pt)")
    p.add_argument("--lesson-id", type=str, help="Lesson ID to mint or remove")
    p.add_argument("--lesson-hidden", type=str, help="Path to .pt tensor of lesson Layer-L hidden states")
    p.add_argument("--lesson-text", type=str, help="Lesson rule text (with --base-url)")
    p.add_argument("--base-url", type=str, help="Optional OpenAI-compatible capture server URL")
    p.add_argument("--proj-ckpt", type=str, help="Optional .pt with w_k, w_v, k_norm_weight, router_weight")
    p.add_argument("--adapter", choices=("generic_gqa", "qwen4_mi100", "qwen4_v620", "nemochonk_nano"), default="generic_gqa")
    p.add_argument("--layer-id", type=int, default=15)
    p.add_argument("--threshold", type=float, default=0.55)
    p.add_argument("--gain-active", type=float, default=5.0)
    p.add_argument("--ortho-strength", type=float, default=0.8)
    p.add_argument("--pool-mode", choices=("vector", "window_max"), default="window_max")
    p.add_argument("--window-size", type=int, default=8)
    p.add_argument("--window-stride", type=int, default=2)
    return p


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.mode == "instant":
        if not args.writer or not args.lesson_id:
            raise SystemExit("--mode instant requires --writer and --lesson-id")
        res = _cmd_instant(args)
    elif args.mode == "info":
        if not args.bundle and not args.db:
            raise SystemExit("--mode info requires --bundle and/or --db")
        res = _cmd_info(args)
    elif args.mode == "compile":
        if not args.sources or not (args.out or args.bundle):
            raise SystemExit("--mode compile requires --sources and --out (or --bundle)")
        res = _cmd_compile(args)
    elif args.mode == "prune":
        if not args.sources and not args.db:
            raise SystemExit("--mode prune requires --sources and/or --db")
        res = _cmd_prune(args)
    elif args.mode == "restore":
        if (not args.sources and not args.db) or not args.lesson_id:
            raise SystemExit("--mode restore requires (--sources and/or --db) and --lesson-id")
        res = _cmd_restore(args)
    elif args.mode == "import-jsonl":
        if not args.db or not args.sources:
            raise SystemExit("--mode import-jsonl requires --db and --sources")
        res = _cmd_import_jsonl(args)
    elif args.mode == "export-jsonl":
        if not args.db or not args.out:
            raise SystemExit("--mode export-jsonl requires --db and --out")
        res = _cmd_export_jsonl(args)
    else:
        if not args.bundle or not args.lesson_id:
            raise SystemExit("--mode remove requires --bundle and --lesson-id")
        res = _cmd_remove(args)
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
