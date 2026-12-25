# SPDX-License-Identifier: Apache-2.0
"""``sinter-ui`` launcher — opens the Frutiger Aero Memory DB Manager in a browser server."""

from __future__ import annotations

import argparse
from typing import Sequence

from demo import server as demo_server


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        prog="sinter-ui",
        description="Launch the Sinter Frutiger Aero Browser UI (defaulting to the Memory DB tab).",
    )
    p.add_argument("--db", default="sinter.db", help="Path to SQLite sinter.db (default: sinter.db)")
    p.add_argument("--vault-dir", default="", help="Optional multi-user encrypted vault directory")
    p.add_argument("--idle-timeout-s", type=float, default=1800.0, help="Idle timeout in seconds for unlocked user vaults")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--vllm-url", default=None, help="Optional live OpenAI-compatible vLLM URL (runs offline --mock if omitted)")
    p.add_argument("--mock", action="store_true", help="Force offline mock backend")
    p.add_argument("--model", default="sinter-model")
    p.add_argument("--backend", action="append", default=[], help="Additional backend model_id=http://host:port (repeatable)")
    p.add_argument("--layer-id", type=int, default=demo_server.DEFAULT_LAYER_ID)
    p.add_argument("--artifact-dir", default=None)
    p.add_argument("--lessons-jsonl", default=None)
    p.add_argument("--ball7-ckpt", default=None)
    p.add_argument("--default-tab", choices=("cinema", "lab", "db"), default="db")
    p.add_argument("--brand-name", default=demo_server.BRAND_NAME)
    args = p.parse_args(list(argv) if argv is not None else None)

    forwarded: list[str] = [
        "--host", str(args.host),
        "--port", str(args.port),
        "--db", str(args.db),
        "--default-tab", str(args.default_tab),
        "--model", str(args.model),
        "--layer-id", str(args.layer_id),
        "--brand-name", str(args.brand_name),
    ]
    if args.vllm_url:
        forwarded.extend(["--vllm-url", str(args.vllm_url)])
    if args.mock or not args.vllm_url:
        forwarded.append("--mock")
    if args.artifact_dir:
        forwarded.extend(["--artifact-dir", str(args.artifact_dir)])
    if args.lessons_jsonl:
        forwarded.extend(["--lessons-jsonl", str(args.lessons_jsonl)])
    if args.ball7_ckpt:
        forwarded.extend(["--ball7-ckpt", str(args.ball7_ckpt)])
    if args.vault_dir:
        forwarded.extend(["--vault-dir", str(args.vault_dir), "--idle-timeout-s", str(args.idle_timeout_s)])
    for spec in (args.backend or []):
        forwarded.extend(["--backend", str(spec)])
    return demo_server.main(forwarded)


if __name__ == "__main__":
    raise SystemExit(main())
