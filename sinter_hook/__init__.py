# SPDX-License-Identifier: Apache-2.0
"""Ultra-fast, pure-stdlib lifecycle hook bridge for Sinter (``sinter-hook``).

Kept in its own top-level package so invoking ``sinter-hook`` NEVER imports
``torch``, ``numpy``, or ``transformers`` (~20-45 ms total end-to-end latency),
and fails open cleanly (``{}``) whenever the gateway is offline.

Supported harnesses:
  - ``antigravity``: Antigravity ``PreInvocation`` hook (``~/.gemini/config/hooks.json``)
  - ``claude-code``: Claude Code ``UserPromptSubmit`` hook (``~/.claude/settings.json``)
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import subprocess
import sys
import urllib.request
from typing import Any, IO, Sequence


def _detect_git_project(cwd: str) -> str:
    if not cwd:
        return "global"
    try:
        p = subprocess.run(
            ["git", "rev-parse", "--show-toplevel"],
            cwd=cwd,
            capture_output=True,
            text=True,
            timeout=1.0,
        )
        if p.returncode == 0 and p.stdout.strip():
            name = pathlib.Path(p.stdout.strip()).name.strip()
            if name:
                return name
    except Exception:
        pass
    return "global"


def _call_gateway_recall(
    gateway_url: str,
    *,
    query: str,
    project: str,
    model: str,
    session_id: str,
    source: str,
    token: str = "",
    timeout_s: float = 2.0,
) -> dict[str, Any] | None:
    url = gateway_url.rstrip("/") + "/api/recall"
    body = json.dumps({
        "query": query,
        "project": project or "global",
        "model": model or "",
        "session_id": session_id or "default",
        "source": source,
    }).encode("utf-8")
    hdrs = {"Content-Type": "application/json", "User-Agent": "sinter-hook/0.4.3"}
    if token:
        hdrs["X-Sinter-Token"] = token
    req = urllib.request.Request(url, data=body, headers=hdrs, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            if resp.status != 200:
                return None
            parsed = json.loads(resp.read().decode("utf-8"))
            return parsed if isinstance(parsed, dict) else None
    except Exception:
        return None


def handle_antigravity_hook(
    payload: dict[str, Any],
    *,
    gateway_url: str = "http://127.0.0.1:8770",
    project_override: str = "",
    token: str = "",
    timeout_s: float = 2.0,
    show_notice: bool = True,
) -> dict[str, Any]:
    """Process one Antigravity ``PreInvocation`` stdin payload -> strict protojson output."""
    inv_num = payload.get("invocationNum", 0)
    try:
        if int(inv_num) != 0:
            return {}
    except Exception:
        pass

    query = str(payload.get("lastUserInput") or "").strip()
    if not query:
        return {}

    cwd = str(payload.get("cwd") or "")
    if not cwd:
        wsp = payload.get("workspacePaths")
        if isinstance(wsp, list) and wsp:
            cwd = str(wsp[0] or "")
    project = project_override.strip() if project_override else _detect_git_project(cwd)
    model = str(payload.get("modelName") or "")
    session_id = str(payload.get("conversationId") or "default")

    res = _call_gateway_recall(
        gateway_url,
        query=query,
        project=project,
        model=model,
        session_id=session_id,
        source="antigravity",
        token=token,
        timeout_s=timeout_s,
    )
    if not res or res.get("idle") or not res.get("injected_text"):
        return {}

    sys_step: dict[str, Any] = {"systemMessage": str(res["injected_text"])}
    notice = str(res.get("notice") or "").strip()
    if show_notice and notice:
        sys_step["metadata"] = {"user_markdown": f"*{notice}*"}
    return {"injectSteps": [{"systemMessage": sys_step}]}


def handle_claude_code_hook(
    payload: dict[str, Any],
    *,
    gateway_url: str = "http://127.0.0.1:8770",
    project_override: str = "",
    token: str = "",
    timeout_s: float = 2.0,
) -> dict[str, Any]:
    """Process one Claude Code ``UserPromptSubmit`` stdin payload."""
    query = str(payload.get("prompt") or payload.get("user_prompt") or "").strip()
    if not query:
        return {}
    cwd = str(payload.get("cwd") or "")
    project = project_override.strip() if project_override else _detect_git_project(cwd)
    session_id = str(payload.get("session_id") or "default")
    model = str(payload.get("model") or "")

    res = _call_gateway_recall(
        gateway_url,
        query=query,
        project=project,
        model=model,
        session_id=session_id,
        source="claude-code",
        token=token,
        timeout_s=timeout_s,
    )
    if not res or res.get("idle") or not res.get("injected_text"):
        return {}

    return {
        "hookSpecificOutput": {
            "hookEventName": "UserPromptSubmit",
            "additionalContext": str(res["injected_text"]),
        }
    }


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="sinter-hook",
        description="Ultra-fast pure-stdlib lifecycle hook bridge to a running Sinter Gateway.",
    )
    p.add_argument("harness", choices=("antigravity", "claude-code"), help="Target harness hook schema")
    p.add_argument("--url", default="http://127.0.0.1:8770", help="Sinter Gateway base URL (default: http://127.0.0.1:8770)")
    p.add_argument("--project", default="", help="Override project scope (default: auto-detect git repo or global)")
    p.add_argument("--token-env", default="SINTER_TOKEN", help="Env var holding vault token for multi-user mode")
    p.add_argument("--timeout-s", type=float, default=2.0, help="HTTP timeout in seconds (fails open to {})")
    p.add_argument("--no-notice", action="store_true", help="Do not emit inline user_markdown notice in Antigravity")
    return p


def main(
    argv: Sequence[str] | None = None,
    *,
    stdin: IO[str] | None = None,
    stdout: IO[str] | None = None,
) -> int:
    args = build_parser().parse_args(argv)
    inp = stdin if stdin is not None else sys.stdin
    out = stdout if stdout is not None else sys.stdout

    raw = inp.read().strip()
    try:
        payload = json.loads(raw) if raw else {}
        if not isinstance(payload, dict):
            payload = {}
    except Exception:
        payload = {}

    tok = os.environ.get(args.token_env, "").strip()
    if args.harness == "antigravity":
        result = handle_antigravity_hook(
            payload,
            gateway_url=args.url,
            project_override=args.project,
            token=tok,
            timeout_s=float(args.timeout_s),
            show_notice=not args.no_notice,
        )
    else:
        result = handle_claude_code_hook(
            payload,
            gateway_url=args.url,
            project_override=args.project,
            token=tok,
            timeout_s=float(args.timeout_s),
        )

    out.write(json.dumps(result) + "\n")
    out.flush()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
