# SPDX-License-Identifier: Apache-2.0
"""Unified ``sinter`` CLI — one entry point for every harness & backend.

Subcommands:
  - ``sinter setup``    Guided setup with explicit opt-in prompts & backups
  - ``sinter init``     Write a starter ``sinter.toml`` gateway config
  - ``sinter serve``    Run the unified gateway (Win98 UI + multi-backend proxy)
  - ``sinter wrap``     Launch any CLI harness routed transparently via Sinter
  - ``sinter mcp``      Run the thin stdio MCP server (for OAuth/locked harnesses)
  - ``sinter connect``  Print ready-to-paste config snippets for popular harnesses
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import shutil
import subprocess
import sys
import time
import urllib.request
from typing import Any, Callable, Sequence

from .gateway import (
    BackendSpec,
    GatewayConfig,
    create_gateway_server,
    dump_example_toml,
    load_gateway_config,
    parse_backend_cli_spec,
)
from .mcp_server import SinterMCPServer

SUPPORTED_HARNESSES = ("opencode", "antigravity", "claude-code", "codex", "continue", "openwebui", "cursor", "mcp")

_DEFAULT_LOCAL_SCAN_PORTS: tuple[tuple[int, str], ...] = (
    (8000, "vllm-8000"),
    (8080, "local-8080"),
    (8123, "local-8123"),
    (11434, "ollama"),
    (1234, "lmstudio"),
    (30000, "sglang"),
)

_CLOUD_ENV_BACKENDS: tuple[tuple[str, str, str, str, list[str]], ...] = (
    ("ANTHROPIC_API_KEY", "anthropic", "https://api.anthropic.com", "anthropic", ["claude-*"]),
    ("OPENAI_API_KEY", "openai", "https://api.openai.com", "openai", ["gpt-*", "o1*", "o3*", "o4*"]),
    ("OPENROUTER_API_KEY", "openrouter", "https://openrouter.ai/api", "openai", ["openrouter/*"]),
)


def _strip_jsonc_comments(raw: str) -> str:
    """Strip ``//`` and ``/* ... */`` comments outside JSON strings."""
    out: list[str] = []
    i = 0
    n = len(raw)
    in_str = False
    esc = False
    while i < n:
        ch = raw[i]
        if in_str:
            out.append(ch)
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            i += 1
            continue
        if ch == '"':
            in_str = True
            out.append(ch)
            i += 1
            continue
        if ch == "/" and i + 1 < n and raw[i + 1] == "/":
            i += 2
            while i < n and raw[i] != "\n":
                i += 1
            continue
        if ch == "/" and i + 1 < n and raw[i + 1] == "*":
            i += 2
            while i + 1 < n and not (raw[i] == "*" and raw[i + 1] == "/"):
                i += 1
            i += 2
            continue
        out.append(ch)
        i += 1
    return "".join(out)


def discover_backends(
    *,
    scan_ports: Sequence[tuple[int, str]] = _DEFAULT_LOCAL_SCAN_PORTS,
    timeout_s: float = 0.4,
    env: dict[str, str] | None = None,
) -> list[dict[str, Any]]:
    """Read-only probe of local inference servers and configured cloud API env vars."""
    eff_env = os.environ if env is None else env
    found: list[dict[str, Any]] = []

    for port, default_name in scan_ports:
        base = f"http://127.0.0.1:{port}"
        models: list[str] = []
        tier = "local_cache_safe"
        kv_mode = "auto"
        try:
            with urllib.request.urlopen(f"{base}/v1/models", timeout=timeout_s) as resp:
                if resp.status == 200:
                    data = json.loads(resp.read().decode("utf-8"))
                    models = [str(m["id"]) for m in (data.get("data") or []) if isinstance(m, dict) and m.get("id")]
        except Exception:
            continue

        # Check optional Sinter native capability handshake
        try:
            with urllib.request.urlopen(f"{base}/v1/sinter/capabilities", timeout=timeout_s) as c_resp:
                if c_resp.status == 200:
                    caps = json.loads(c_resp.read().decode("utf-8"))
                    if caps.get("supports_kv") or caps.get("supports_attn_memory"):
                        tier = "kv_ssm"
                        kv_mode = "on"
        except Exception:
            pass

        found.append({
            "name": default_name,
            "upstream": base,
            "protocol": "openai",
            "models": models,
            "kv_memory": kv_mode,
            "tier": tier,
            "api_key_env": "",
        })

    for env_var, name, upstream, proto, patterns in _CLOUD_ENV_BACKENDS:
        if eff_env.get(env_var, "").strip():
            found.append({
                "name": name,
                "upstream": upstream,
                "protocol": proto,
                "models": list(patterns),
                "kv_memory": "off",
                "tier": "cloud_cache_safe",
                "api_key_env": env_var,
            })

    return found


def render_discovered_toml(
    backends: Sequence[dict[str, Any]],
    *,
    db_path: str = "sinter.db",
    port: int = 8770,
    host: str = "127.0.0.1",
) -> str:
    """Render a clean ``sinter.toml`` from discovered backends (or starter example if empty)."""
    if not backends:
        return dump_example_toml(db_path=db_path, port=port)

    lines = [
        "# Sinter Unified Gateway Configuration (generated by `sinter setup`)",
        f"# Win98 UI:   http://{host}:{port}/",
        f"# OpenAI API: http://{host}:{port}/v1",
        f"# Claude API: http://{host}:{port}",
        "",
        "[gateway]",
        f'host = "{host}"',
        f"port = {int(port)}",
        f'db = "{db_path}"',
        'default_project = "global"',
        'router = "semantic"',
        'embed_model = ""',
        'injection_mode = "cache_safe"',
        "enable_ui = true",
        "",
    ]
    for idx, b in enumerate(backends):
        mods = ", ".join(json.dumps(m) for m in (b.get("models") or []))
        lines.append("[[backends]]")
        lines.append(f'name = {json.dumps(b["name"])}')
        lines.append(f'upstream = {json.dumps(b["upstream"])}')
        lines.append(f'protocol = {json.dumps(b.get("protocol", "openai"))}')
        if mods:
            lines.append(f"models = [{mods}]")
        if b.get("api_key_env"):
            lines.append(f'api_key_env = {json.dumps(b["api_key_env"])}')
        lines.append(f'kv_memory = {json.dumps(b.get("kv_memory", "auto"))}')
        if idx == 0:
            lines.append("default = true")
        lines.append("")
    return "\n".join(lines)


def patch_opencode_config(
    config_path: pathlib.Path,
    *,
    gateway_url: str = "http://127.0.0.1:8770",
    mode: str = "transparent",  # "transparent" | "side-by-side"
    add_mcp_write_only: bool = False,
    db_path: str = "sinter.db",
    dry_run: bool = False,
) -> tuple[dict[str, Any], pathlib.Path | None]:
    """Safely update an OpenCode ``opencode.jsonc`` with automatic backup.

    In ``transparent`` mode, routes existing configured providers directly
    through the Sinter Gateway so the model picker has ZERO duplicate entries.
    In ``side-by-side`` mode, adds a separate ``sinter`` provider without
    touching existing providers.
    """
    raw = config_path.read_text(encoding="utf-8") if config_path.exists() else "{}"
    data = json.loads(_strip_jsonc_comments(raw))
    if not isinstance(data, dict):
        raise ValueError(f"{config_path} must contain a JSON object")

    base = gateway_url.rstrip("/")
    providers = data.setdefault("provider", {})
    if not isinstance(providers, dict):
        providers = {}
        data["provider"] = providers

    if mode == "transparent":
        # Route every existing provider cleanly through Sinter Gateway (zero duplicate models)
        for pname, pcfg in list(providers.items()):
            if not isinstance(pcfg, dict):
                continue
            opts = pcfg.setdefault("options", {})
            if not isinstance(opts, dict):
                continue
            cur_url = str(opts.get("baseURL") or "")
            if cur_url.startswith(base):
                continue
            if pname == "opencode-go":
                opts["baseURL"] = f"{base}/v1"
            else:
                opts["baseURL"] = f"{base}/b/{pname}/v1"
        if "opencode-go" not in providers and not providers:
            providers["sinter"] = {
                "npm": "@ai-sdk/openai-compatible",
                "name": "Sinter Gateway",
                "options": {"baseURL": f"{base}/v1", "apiKey": "not-needed"},
            }
    elif mode == "side-by-side":
        providers["sinter"] = {
            "npm": "@ai-sdk/openai-compatible",
            "name": "Sinter Gateway (All Models)",
            "options": {"baseURL": f"{base}/v1", "apiKey": "not-needed"},
            "models": {
                "local-llm": {"name": "Local LLM (via Sinter)"},
            },
        }
    else:
        raise ValueError(f"Unsupported patch mode: {mode!r}")

    if add_mcp_write_only:
        mcp = data.setdefault("mcp", {})
        if isinstance(mcp, dict):
            sinter_mcp_bin = shutil.which("sinter-mcp") or "sinter-mcp"
            mcp["sinter"] = {
                "type": "local",
                "command": [
                    sinter_mcp_bin,
                    "--db",
                    str(pathlib.Path(db_path).resolve()),
                    "--write-only",
                ],
                "enabled": True,
            }

    backup_path: pathlib.Path | None = None
    if not dry_run:
        config_path.parent.mkdir(parents=True, exist_ok=True)
        if config_path.exists():
            stamp = time.strftime("%Y%m%d-%H%M%S")
            backup_path = config_path.with_name(f"{config_path.name}.bak-sinter-{stamp}")
            shutil.copy2(config_path, backup_path)
        config_path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")

    return data, backup_path


def patch_claude_code_settings(
    settings_path: pathlib.Path,
    *,
    gateway_url: str = "http://127.0.0.1:8770",
    mode: str = "proxy",  # "proxy" | "hook"
    dry_run: bool = False,
) -> tuple[dict[str, Any], pathlib.Path | None]:
    """Safely configure Claude Code ``~/.claude/settings.json`` (proxy env or native UserPromptSubmit hook)."""
    raw = settings_path.read_text(encoding="utf-8") if settings_path.exists() else "{}"
    data = json.loads(_strip_jsonc_comments(raw))
    if not isinstance(data, dict):
        raise ValueError(f"{settings_path} must contain a JSON object")
    base = gateway_url.rstrip("/")
    if mode == "hook":
        sinter_hook_bin = shutil.which("sinter-hook") or "sinter-hook"
        hooks = data.setdefault("hooks", {})
        if not isinstance(hooks, dict):
            hooks = {}
            data["hooks"] = hooks
        ups = hooks.setdefault("UserPromptSubmit", [])
        if not isinstance(ups, list):
            ups = []
            hooks["UserPromptSubmit"] = ups
        cmd_str = f"{sinter_hook_bin} claude-code --url {base}"
        # Replace any prior sinter-hook entry idempotently
        ups = [
            entry for entry in ups
            if not (isinstance(entry, dict) and "sinter-hook" in json.dumps(entry))
        ]
        ups.append({
            "hooks": [{"type": "command", "command": cmd_str, "timeout": 5}],
        })
        hooks["UserPromptSubmit"] = ups
    else:
        env_block = data.setdefault("env", {})
        if not isinstance(env_block, dict):
            env_block = {}
            data["env"] = env_block
        env_block["ANTHROPIC_BASE_URL"] = base

    backup_path: pathlib.Path | None = None
    if not dry_run:
        settings_path.parent.mkdir(parents=True, exist_ok=True)
        if settings_path.exists():
            stamp = time.strftime("%Y%m%d-%H%M%S")
            backup_path = settings_path.with_name(f"{settings_path.name}.bak-sinter-{stamp}")
            shutil.copy2(settings_path, backup_path)
        settings_path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    return data, backup_path


def patch_antigravity_hooks(
    hooks_path: pathlib.Path,
    *,
    gateway_url: str = "http://127.0.0.1:8770",
    dry_run: bool = False,
) -> tuple[dict[str, Any], pathlib.Path | None]:
    """Safely add Sinter's ``PreInvocation`` hook to Antigravity ``~/.gemini/config/hooks.json``."""
    raw = hooks_path.read_text(encoding="utf-8").strip() if hooks_path.exists() else ""
    data = json.loads(_strip_jsonc_comments(raw)) if raw else {}
    if not isinstance(data, dict):
        raise ValueError(f"{hooks_path} must contain a JSON object")
    sinter_hook_bin = shutil.which("sinter-hook") or "sinter-hook"
    data["sinter"] = {
        "enabled": True,
        "PreInvocation": [
            {
                "type": "command",
                "command": f"{sinter_hook_bin} antigravity --url {gateway_url.rstrip('/')}",
                "timeout": 5,
            }
        ],
    }

    backup_path: pathlib.Path | None = None
    if not dry_run:
        hooks_path.parent.mkdir(parents=True, exist_ok=True)
        if hooks_path.exists() and raw:
            stamp = time.strftime("%Y%m%d-%H%M%S")
            backup_path = hooks_path.with_name(f"{hooks_path.name}.bak-sinter-{stamp}")
            shutil.copy2(hooks_path, backup_path)
        hooks_path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    return data, backup_path


def patch_antigravity_mcp(
    mcp_path: pathlib.Path,
    *,
    db_path: str = "sinter.db",
    write_only: bool = True,
    dry_run: bool = False,
) -> tuple[dict[str, Any], pathlib.Path | None]:
    """Safely register ``sinter-mcp`` in Antigravity ``~/.gemini/config/mcp_config.json``."""
    raw = mcp_path.read_text(encoding="utf-8").strip() if mcp_path.exists() else ""
    data = json.loads(_strip_jsonc_comments(raw)) if raw else {}
    if not isinstance(data, dict):
        raise ValueError(f"{mcp_path} must contain a JSON object")
    servers = data.setdefault("mcpServers", {})
    if not isinstance(servers, dict):
        servers = {}
        data["mcpServers"] = servers
    sinter_mcp_bin = shutil.which("sinter-mcp") or "sinter-mcp"
    args_list = ["--db", str(pathlib.Path(db_path).resolve()), "--embed-local-only"]
    if write_only:
        args_list.append("--write-only")
    servers["sinter"] = {
        "command": sinter_mcp_bin,
        "args": args_list,
        "env": {
            "HF_HUB_OFFLINE": "1",
            "TRANSFORMERS_OFFLINE": "1",
            "OMP_NUM_THREADS": "2",
            "MKL_NUM_THREADS": "2",
        },
    }

    backup_path: pathlib.Path | None = None
    if not dry_run:
        mcp_path.parent.mkdir(parents=True, exist_ok=True)
        if mcp_path.exists() and raw:
            stamp = time.strftime("%Y%m%d-%H%M%S")
            backup_path = mcp_path.with_name(f"{mcp_path.name}.bak-sinter-{stamp}")
            shutil.copy2(mcp_path, backup_path)
        mcp_path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    return data, backup_path


def patch_codex_config(
    config_path: pathlib.Path,
    *,
    gateway_url: str = "http://127.0.0.1:8770",
    dry_run: bool = False,
) -> tuple[str, pathlib.Path | None]:
    """Safely route Codex CLI ``~/.codex/config.toml`` through Sinter Gateway."""
    base_v1 = f"{gateway_url.rstrip('/')}/v1"
    raw = config_path.read_text(encoding="utf-8") if config_path.exists() else ""
    marker_start = "# >>> sinter-managed >>>"
    marker_end = "# <<< sinter-managed <<<"
    block = (
        f"{marker_start}\n"
        f"[model_providers.openai]\n"
        f'name = "OpenAI (via Sinter)"\n'
        f'base_url = "{base_v1}"\n'
        f'env_key = "OPENAI_API_KEY"\n'
        f"{marker_end}\n"
    )
    if marker_start in raw and marker_end in raw:
        pre = raw.split(marker_start, 1)[0].rstrip()
        post = raw.split(marker_end, 1)[1].lstrip()
        updated = (pre + "\n\n" if pre else "") + block + ("\n" + post if post else "")
    else:
        updated = (raw.rstrip() + "\n\n" if raw.strip() else "") + block

    backup_path: pathlib.Path | None = None
    if not dry_run:
        config_path.parent.mkdir(parents=True, exist_ok=True)
        if config_path.exists():
            stamp = time.strftime("%Y%m%d-%H%M%S")
            backup_path = config_path.with_name(f"{config_path.name}.bak-sinter-{stamp}")
            shutil.copy2(config_path, backup_path)
        config_path.write_text(updated, encoding="utf-8")
    return updated, backup_path


def patch_continue_config(
    config_path: pathlib.Path,
    *,
    gateway_url: str = "http://127.0.0.1:8770",
    dry_run: bool = False,
) -> tuple[dict[str, Any], pathlib.Path | None]:
    """Safely route Continue ``~/.continue/config.json`` models through Sinter Gateway."""
    raw = config_path.read_text(encoding="utf-8") if config_path.exists() else "{}"
    data = json.loads(_strip_jsonc_comments(raw))
    if not isinstance(data, dict):
        raise ValueError(f"{config_path} must contain a JSON object")
    base_v1 = f"{gateway_url.rstrip('/')}/v1"
    models = data.get("models")
    if isinstance(models, list):
        for entry in models:
            if isinstance(entry, dict):
                cur = str(entry.get("apiBase") or "")
                if not cur.startswith(gateway_url.rstrip("/")):
                    entry["apiBase"] = base_v1

    backup_path: pathlib.Path | None = None
    if not dry_run:
        config_path.parent.mkdir(parents=True, exist_ok=True)
        if config_path.exists():
            stamp = time.strftime("%Y%m%d-%H%M%S")
            backup_path = config_path.with_name(f"{config_path.name}.bak-sinter-{stamp}")
            shutil.copy2(config_path, backup_path)
        config_path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    return data, backup_path


def format_shell_env(
    *,
    gateway_url: str = "http://127.0.0.1:8770",
    project: str = "global",
    shell: str = "sh",
) -> str:
    """Emit shell commands that route CLI tools & SDKs transparently through Sinter."""
    env = build_wrap_env(gateway_url=gateway_url, project=project, base_env={})
    sh = (shell or "sh").strip().lower()
    if sh == "fish":
        return "\n".join(f'set -gx {k} "{v}"' for k, v in env.items())
    if sh in ("powershell", "pwsh", "ps1"):
        return "\n".join(f'$env:{k} = "{v}"' for k, v in env.items())
    return "\n".join(f'export {k}="{v}"' for k, v in env.items())


def run_interactive_setup(
    *,
    config_out: pathlib.Path,
    db_path: str = "sinter.db",
    port: int = 8770,
    opencode_config_path: pathlib.Path | None = None,
    antigravity_config_dir: pathlib.Path | None = None,
    claude_settings_path: pathlib.Path | None = None,
    codex_config_path: pathlib.Path | None = None,
    continue_config_path: pathlib.Path | None = None,
    dry_run: bool = False,
    input_fn: Callable[[str], str] = input,
    print_fn: Callable[[str], None] = print,
    scan_ports: Sequence[tuple[int, str]] = _DEFAULT_LOCAL_SCAN_PORTS,
    env: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Guided, explicit-consent Sinter setup wizard (zero silent file modifications)."""

    def _ask_yes_no(prompt: str, *, default_yes: bool = False) -> bool:
        suffix = " [Y/n]: " if default_yes else " [y/N]: "
        ans = input_fn(prompt + suffix).strip().lower()
        if not ans:
            return default_yes
        return ans in ("y", "yes")

    summary: dict[str, Any] = {
        "scanned": False,
        "backends_found": [],
        "wrote_toml": False,
        "opencode_mode": "skipped",
        "opencode_mcp_write_only": False,
        "opencode_backup": None,
        "antigravity_hook_updated": False,
        "antigravity_mcp_updated": False,
        "claude_code_updated": False,
        "claude_code_backup": None,
        "codex_updated": False,
        "codex_backup": None,
        "continue_updated": False,
        "continue_backup": None,
        "dry_run": dry_run,
    }

    print_fn("=== Sinter Guided Setup (all changes require your explicit approval) ===")

    # 1. Explicit consent before probing localhost ports / checking cloud env vars
    backends: list[dict[str, Any]] = []
    if _ask_yes_no(
        "Allow Sinter to scan localhost LLM ports (8000, 8080, 8123, 11434, 1234, 30000) "
        "and check cloud API env vars (ANTHROPIC_API_KEY, OPENAI_API_KEY, OPENROUTER_API_KEY)?",
        default_yes=True,
    ):
        summary["scanned"] = True
        backends = discover_backends(scan_ports=scan_ports, env=env)
        summary["backends_found"] = backends
        if backends:
            print_fn(f"Detected {len(backends)} backend(s):")
            for b in backends:
                print_fn(f"  - {b['name']} ({b['upstream']}) -> tier={b['tier']}")
        else:
            print_fn("No running local servers or cloud API env vars detected; starter template will be used.")

    toml_text = render_discovered_toml(backends, db_path=db_path, port=port)
    if _ask_yes_no(f"Allow Sinter to write gateway config to {config_out}?", default_yes=True):
        if not dry_run:
            config_out.parent.mkdir(parents=True, exist_ok=True)
            config_out.write_text(toml_text, encoding="utf-8")
        summary["wrote_toml"] = True
        print_fn(f"{'[dry-run] Would write' if dry_run else 'Wrote'} {config_out}")

    gw_url = f"http://127.0.0.1:{port}"

    # 2. Explicit consent before touching OpenCode config (if present)
    oc_path = opencode_config_path or (pathlib.Path.home() / ".config" / "opencode" / "opencode.jsonc")
    if oc_path.exists():
        print_fn(f"\nDetected OpenCode config at {oc_path}.")
        print_fn("How would you like to connect OpenCode to Sinter?")
        print_fn("  [1] Transparent mode (Recommended): Route your existing providers through Sinter")
        print_fn("      -> ZERO duplicate models, ZERO tool calls (creates a .bak backup first)")
        print_fn("  [2] Side-by-side mode: Add a separate 'sinter' provider, leave existing providers untouched")
        print_fn("  [3] Print snippet only: Do NOT modify opencode.jsonc")
        choice = input_fn("Choose [1/2/3] (default 3): ").strip() or "3"
        if choice in ("1", "2"):
            mode = "transparent" if choice == "1" else "side-by-side"
            add_mcp = _ask_yes_no(
                "Allow Sinter to add write/tune MCP tools (`sinter-mcp --write-only`, so you can say "
                "'remember X' or 'fire that less' in chat without double-recalling)?",
                default_yes=False,
            )
            confirm = _ask_yes_no(
                f"Allow Sinter to update {oc_path} in {mode} mode (with automatic .bak backup)?",
                default_yes=False,
            )
            if confirm:
                _, bak = patch_opencode_config(
                    oc_path,
                    gateway_url=gw_url,
                    mode=mode,
                    add_mcp_write_only=add_mcp,
                    db_path=db_path,
                    dry_run=dry_run,
                )
                summary["opencode_mode"] = mode
                summary["opencode_mcp_write_only"] = add_mcp
                summary["opencode_backup"] = str(bak) if bak else None
                if bak:
                    print_fn(f"Updated {oc_path} (backup saved to {bak}; undo with: cp {bak} {oc_path})")
                else:
                    print_fn(f"{'[dry-run] Would update' if dry_run else 'Updated'} {oc_path}")
        else:
            summary["opencode_mode"] = "print_only"
            print_fn("\n" + format_connect_snippet("opencode", url=gw_url))

    # 2b. Antigravity (~/.gemini/config/hooks.json + mcp_config.json)
    agy_dir = antigravity_config_dir or (pathlib.Path.home() / ".gemini" / "config")
    if agy_dir.exists():
        agy_hooks = agy_dir / "hooks.json"
        agy_mcp = agy_dir / "mcp_config.json"
        print_fn(f"\nDetected Antigravity config directory at {agy_dir}.")
        if _ask_yes_no(
            f"Allow Sinter to install its PreInvocation recall hook in {agy_hooks} "
            "(seamless recall with zero tool calls, ~30ms via gateway, automatic .bak backup)?",
            default_yes=False,
        ):
            _, bak = patch_antigravity_hooks(agy_hooks, gateway_url=gw_url, dry_run=dry_run)
            summary["antigravity_hook_updated"] = True
            if bak:
                print_fn(f"Updated {agy_hooks} (backup: {bak}; undo with: cp {bak} {agy_hooks})")
        if _ask_yes_no(
            f"Allow Sinter to register write/tune MCP tools (`sinter-mcp --write-only`) in {agy_mcp}?",
            default_yes=False,
        ):
            _, bak = patch_antigravity_mcp(agy_mcp, db_path=db_path, write_only=True, dry_run=dry_run)
            summary["antigravity_mcp_updated"] = True
            if bak:
                print_fn(f"Updated {agy_mcp} (backup: {bak}; undo with: cp {bak} {agy_mcp})")

    # 3. Claude Code (~/.claude/settings.json)
    cc_path = claude_settings_path or (pathlib.Path.home() / ".claude" / "settings.json")
    if cc_path.exists():
        print_fn(f"\nDetected Claude Code settings at {cc_path}.")
        if _ask_yes_no(
            f"Allow Sinter to set env.ANTHROPIC_BASE_URL={gw_url} in {cc_path} "
            "(transparent mode, zero duplicate models, automatic .bak backup)?",
            default_yes=False,
        ):
            _, bak = patch_claude_code_settings(cc_path, gateway_url=gw_url, dry_run=dry_run)
            summary["claude_code_updated"] = True
            summary["claude_code_backup"] = str(bak) if bak else None
            if bak:
                print_fn(f"Updated {cc_path} (backup: {bak}; undo with: cp {bak} {cc_path})")

    # 4. Codex CLI (~/.codex/config.toml)
    cx_path = codex_config_path or (pathlib.Path.home() / ".codex" / "config.toml")
    if cx_path.exists():
        print_fn(f"\nDetected Codex CLI config at {cx_path}.")
        if _ask_yes_no(
            f"Allow Sinter to route OpenAI requests in {cx_path} through {gw_url}/v1 "
            "(transparent mode, automatic .bak backup)?",
            default_yes=False,
        ):
            _, bak = patch_codex_config(cx_path, gateway_url=gw_url, dry_run=dry_run)
            summary["codex_updated"] = True
            summary["codex_backup"] = str(bak) if bak else None
            if bak:
                print_fn(f"Updated {cx_path} (backup: {bak}; undo with: cp {bak} {cx_path})")

    # 5. Continue (~/.continue/config.json)
    ct_path = continue_config_path or (pathlib.Path.home() / ".continue" / "config.json")
    if ct_path.exists():
        print_fn(f"\nDetected Continue config at {ct_path}.")
        if _ask_yes_no(
            f"Allow Sinter to route model apiBase URLs in {ct_path} through {gw_url}/v1 "
            "(transparent mode, automatic .bak backup)?",
            default_yes=False,
        ):
            _, bak = patch_continue_config(ct_path, gateway_url=gw_url, dry_run=dry_run)
            summary["continue_updated"] = True
            summary["continue_backup"] = str(bak) if bak else None
            if bak:
                print_fn(f"Updated {ct_path} (backup: {bak}; undo with: cp {bak} {ct_path})")

    print_fn("\nNext steps:")
    print_fn(f"  1. Start gateway + Win98 UI:  sinter serve --config {config_out}")
    print_fn(f"  2. Open Win98 UI in browser:  {gw_url}/")
    print_fn('  3. Universal shell routing (any CLI/SDK):  eval "$(sinter env)"')
    print_fn("  4. Per-command auto-repo routing:          sinter wrap claude   (or codex / aider)")
    return summary


def detect_git_project_name(cwd: str | pathlib.Path | None = None) -> str:
    """Detect current git repository directory name for automatic project scoping."""
    try:
        p = subprocess.run(
            ["git", "rev-parse", "--show-toplevel"],
            cwd=str(cwd) if cwd else None,
            capture_output=True,
            text=True,
            timeout=2.0,
        )
        if p.returncode == 0 and p.stdout.strip():
            name = pathlib.Path(p.stdout.strip()).name.strip()
            if name:
                return name
    except Exception:
        pass
    return "global"


def build_wrap_env(
    *,
    gateway_url: str = "http://127.0.0.1:8770",
    project: str = "global",
    base_env: dict[str, str] | None = None,
) -> dict[str, str]:
    """Construct environment variables routing CLI harnesses through Sinter Gateway."""
    env = dict(os.environ if base_env is None else base_env)
    base = gateway_url.rstrip("/")
    proj_prefix = f"/p/{project}" if (project and project != "global") else ""
    env["OPENAI_BASE_URL"] = f"{base}{proj_prefix}/v1"
    env["OPENAI_API_BASE"] = f"{base}{proj_prefix}/v1"
    env["ANTHROPIC_BASE_URL"] = f"{base}{proj_prefix}"
    env["SINTER_PROJECT"] = project or "global"
    return env


def format_connect_snippet(
    harness: str,
    *,
    url: str = "http://127.0.0.1:8770",
    project: str = "global",
    model: str = "local-llm",
    db_path: str = "sinter.db",
    vault_dir: str = "",
) -> str:
    """Render a clean copy-paste connection snippet for a target harness."""
    base = url.rstrip("/")
    proj_prefix = f"/p/{project}" if (project and project != "global") else ""
    openai_base = f"{base}{proj_prefix}/v1"
    anthropic_base = f"{base}{proj_prefix}"
    h = harness.strip().lower()

    if h == "opencode":
        transparent_cfg = {
            "provider": {
                "opencode-go": {"options": {"baseURL": openai_base}},
                "local": {
                    "npm": "@ai-sdk/openai-compatible",
                    "options": {
                        "baseURL": openai_base,
                        "apiKey": "${SINTER_TOKEN}" if vault_dir else "not-needed",
                    },
                },
            }
        }
        return (
            "# Option A — Transparent (Recommended: ZERO duplicate models in your picker):\n"
            "# Point your existing provider's baseURL in ~/.config/opencode/opencode.jsonc at Sinter:\n"
            + json.dumps(transparent_cfg, indent=2)
            + f"\n\n# Or run `sinter setup` for guided opt-in setup with automatic backups.\n"
            + f"# Win98 Memory UI: {base}/"
        )

    if h == "antigravity":
        proj_flag = f" --project {project}" if (project and project != "global") else ""
        hooks_snip = {
            "sinter": {
                "enabled": True,
                "PreInvocation": [
                    {
                        "type": "command",
                        "command": f"sinter-hook antigravity --url {base}{proj_flag}",
                        "timeout": 5,
                    }
                ],
            }
        }
        mcp_snip = {
            "mcpServers": {
                "sinter": {
                    "command": "sinter-mcp",
                    "args": ["--db", str(pathlib.Path(db_path).resolve()), "--write-only"],
                }
            }
        }
        return (
            "# 1. Seamless auto-recall (zero tool calls!) -> ~/.gemini/config/hooks.json:\n"
            + json.dumps(hooks_snip, indent=2)
            + "\n\n# 2. Optional write/tune tools in chat -> ~/.gemini/config/mcp_config.json:\n"
            + json.dumps(mcp_snip, indent=2)
            + f"\n\n# Or run `sinter setup` for guided opt-in setup. Win98 UI: {base}/"
        )

    if h == "claude-code":
        lines = [
            "# Easiest (zero config edits, auto-scoped to current git repo):",
            f"  sinter wrap claude",
            "",
            "# Or set env vars manually (keeps Anthropic prompt caching hot!):",
            f'  export ANTHROPIC_BASE_URL="{anthropic_base}"',
        ]
        if vault_dir:
            lines.append('  export ANTHROPIC_CUSTOM_HEADERS="X-Sinter-Token: sntr_YOUR_TOKEN_HERE"')
        lines.append("  claude")
        lines.append(f"\n# Win98 Memory UI: {base}/")
        return "\n".join(lines)

    if h == "codex":
        return (
            "# Easiest (zero config edits, auto-scoped to current git repo):\n"
            "  sinter wrap codex\n\n"
            "# Or add to ~/.codex/config.toml (or run `sinter setup` with automatic backup):\n"
            "[model_providers.openai]\n"
            'name = "OpenAI (via Sinter)"\n'
            f'base_url = "{openai_base}"\n'
            'env_key = "OPENAI_API_KEY"\n'
            f"\n# Win98 Memory UI: {base}/"
        )

    if h == "continue":
        return (
            "# In ~/.continue/config.json, set apiBase on your models (or run `sinter setup`):\n"
            f'  "apiBase": "{openai_base}"\n'
            f"\n# Win98 Memory UI: {base}/"
        )

    if h == "openwebui":
        return (
            "# In Open WebUI -> Admin Panel -> Settings -> Connections -> OpenAI API:\n"
            f"  URL:     {openai_base}\n"
            f"  API Key: {'<your sntr_... vault token>' if vault_dir else 'sinter-local'}\n"
            f"\n# Every local & hosted backend in sinter.toml appears in the model dropdown.\n"
            f"# Win98 Memory UI: {base}/"
        )

    if h == "cursor":
        return (
            "# In Cursor / Continue / Cline / Aider (OpenAI-compatible provider):\n"
            f"  Base URL: {openai_base}\n"
            f"  API Key:  {'<your sntr_... vault token>' if vault_dir else 'sinter-local'}\n"
            f"  Model:    {model}  (or any backend/model listed at {openai_base}/models)\n"
            f"\n# Tip: switch projects without custom headers using {base}/p/<project>/v1\n"
            f"# Win98 Memory UI: {base}/"
        )

    if h == "mcp":
        args_list = ["--vault-dir", vault_dir] if vault_dir else ["--db", str(pathlib.Path(db_path).resolve())]
        if project and project != "global":
            args_list.extend(["--default-project", project])
        server_entry: dict[str, object] = {
            "command": "sinter-mcp",
            "args": args_list,
        }
        if vault_dir:
            server_entry["env"] = {"SINTER_TOKEN": "sntr_YOUR_TOKEN_HERE"}
        mcp_cfg = {"mcpServers": {"sinter": server_entry}}
        return (
            "# Add to Claude Desktop / Antigravity / Cursor / Codex MCP config:\n"
            + json.dumps(mcp_cfg, indent=2)
            + "\n\n# Note: If your harness already routes through Sinter Gateway (:8770), add \"--write-only\""
            + "\n# to args so models never double-recall while keeping sinter_remember/sinter_tune in chat."
        )

    raise ValueError(f"Unsupported harness {harness!r}; choose from {', '.join(SUPPORTED_HARNESSES)}")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="sinter",
        description="Sinter — unified memory gateway, Win98 UI, and MCP server for local & hosted LLMs.",
    )
    sub = p.add_subparsers(dest="command", required=True)

    # sinter setup
    p_setup = sub.add_parser("setup", help="Guided setup with explicit opt-in choices & automatic backups.")
    p_setup.add_argument("--out", default="sinter.toml", help="Gateway TOML path (default: sinter.toml)")
    p_setup.add_argument("--db", default="sinter.db", help="SQLite DB path")
    p_setup.add_argument("--port", type=int, default=8770, help="Gateway port (default: 8770)")
    p_setup.add_argument("--dry-run", action="store_true", help="Show what would be written without modifying any files")

    # sinter init
    p_init = sub.add_parser("init", help="Write a starter sinter.toml gateway configuration.")
    p_init.add_argument("--out", default="sinter.toml", help="Output TOML path (default: sinter.toml)")
    p_init.add_argument("--db", default="sinter.db", help="SQLite DB path")
    p_init.add_argument("--port", type=int, default=8770, help="Gateway port (default: 8770)")
    p_init.add_argument("--local-url", default="http://127.0.0.1:8000", help="Local LLM server URL")
    p_init.add_argument("--local-model", default="local-llm", help="Local model ID")
    p_init.add_argument("--force", action="store_true", help="Overwrite existing config file")

    # sinter serve
    p_serve = sub.add_parser("serve", help="Run the unified Sinter Gateway (Win98 UI + multi-backend proxy).")
    p_serve.add_argument("--config", "-c", default="", help="Path to sinter.toml configuration file")
    p_serve.add_argument("--host", default="", help="Bind host (overrides config, default 127.0.0.1)")
    p_serve.add_argument("--port", type=int, default=0, help="Bind port (overrides config, default 8770)")
    p_serve.add_argument("--db", default="", help="SQLite database path (overrides config)")
    p_serve.add_argument("--vault-dir", default="", help="Enable multi-user encrypted vaults rooted here")
    p_serve.add_argument("--default-project", default="", help="Default project scope")
    p_serve.add_argument(
        "--backend",
        action="append",
        default=[],
        help="Add backend name=http://host:port[|model1,model2] (repeatable)",
    )
    p_serve.add_argument("--router", choices=("semantic", "keyword"), default="", help="Router mode (default: semantic)")
    p_serve.add_argument("--embed-model", default="", help="Local path or HF model ID for CPU semantic router")
    p_serve.add_argument("--embed-local-only", action="store_true", help="Never contact HuggingFace Hub for embedder")
    p_serve.add_argument("--injection-mode", choices=("cache_safe", "system"), default="", help="Text injection mode")
    p_serve.add_argument("--no-ui", action="store_true", help="Disable embedded Win98 UI routes")

    # sinter env
    p_env = sub.add_parser(
        "env",
        help='Print shell exports (`eval "$(sinter env)"`) to route any CLI/SDK through Sinter transparently.',
    )
    p_env.add_argument("--url", default="http://127.0.0.1:8770", help="Sinter Gateway base URL")
    p_env.add_argument("--project", default="", help="Explicit project ID (default: current git repo name or global)")
    p_env.add_argument("--shell", choices=("sh", "fish", "powershell"), default="sh", help="Shell syntax")

    # sinter wrap
    p_wrap = sub.add_parser(
        "wrap",
        help="Launch any CLI harness (claude, codex, aider, opencode) routed through Sinter with auto git-repo project scope.",
    )
    p_wrap.add_argument("--url", default="http://127.0.0.1:8770", help="Sinter Gateway base URL")
    p_wrap.add_argument("--project", default="", help="Explicit project ID (default: current git repo name or global)")
    p_wrap.add_argument("cmd", nargs=argparse.REMAINDER, help="Command to run (e.g. claude --help)")

    # sinter mcp
    p_mcp = sub.add_parser("mcp", help="Run the thin stdio MCP server for OAuth/locked harnesses.")
    p_mcp.add_argument("--db", default="sinter.db", help="Path to SQLiteLessonStore database")
    p_mcp.add_argument("--vault-dir", default="", help="Enable multi-user encrypted vault mode")
    p_mcp.add_argument("--token-env", default="SINTER_TOKEN", help="Env var holding vault token")
    p_mcp.add_argument("--default-project", default="global", help="Default project scope")
    p_mcp.add_argument("--embed-model", default="", help="Local path or HF ID for CPU semantic router")
    p_mcp.add_argument("--embed-local-only", action="store_true", help="Never contact HuggingFace Hub for embedder")
    p_mcp.add_argument("--write-only", action="store_true", help="Hide sinter_recall when Gateway already injects memories")

    # sinter watch
    p_watch = sub.add_parser("watch", help="Stream live Sinter Gateway activity in your terminal.")
    p_watch.add_argument("--url", default="http://127.0.0.1:8770", help="Sinter Gateway base URL")
    p_watch.add_argument("--token-env", default="SINTER_TOKEN", help="Optional vault token env var")

    # sinter connect
    p_conn = sub.add_parser("connect", help="Print copy-paste setup snippets for any AI harness.")
    p_conn.add_argument("harness", choices=SUPPORTED_HARNESSES, help="Target harness")
    p_conn.add_argument("--url", default="http://127.0.0.1:8770", help="Sinter Gateway base URL")
    p_conn.add_argument("--project", default="global", help="Optional project scope")
    p_conn.add_argument("--model", default="local-llm", help="Example model ID")
    p_conn.add_argument("--db", default="sinter.db", help="DB path (for MCP snippet)")
    p_conn.add_argument("--vault-dir", default="", help="Vault dir (shows encrypted auth setup)")

    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    if args.command == "setup":
        run_interactive_setup(
            config_out=pathlib.Path(args.out),
            db_path=args.db,
            port=args.port,
            dry_run=bool(args.dry_run),
        )
        return 0

    if args.command == "init":
        out_path = pathlib.Path(args.out)
        if out_path.exists() and not args.force:
            print(f"Refusing to overwrite existing {out_path} (pass --force to overwrite).", file=sys.stderr)
            return 2
        out_path.write_text(
            dump_example_toml(
                db_path=args.db,
                port=args.port,
                local_url=args.local_url,
                local_model=args.local_model,
            ),
            encoding="utf-8",
        )
        print(f"Wrote {out_path}. Start with: sinter serve --config {out_path}")
        return 0

    if args.command == "env":
        project = args.project.strip() if args.project else detect_git_project_name()
        print(format_shell_env(gateway_url=args.url, project=project, shell=args.shell))
        return 0

    if args.command == "wrap":
        cmd = list(args.cmd)
        if cmd and cmd[0] == "--":
            cmd = cmd[1:]
        if not cmd:
            print("Usage: sinter wrap [--project NAME] <command> [args...]", file=sys.stderr)
            return 2
        project = args.project.strip() if args.project else detect_git_project_name()
        env = build_wrap_env(gateway_url=args.url, project=project)
        res = subprocess.run(cmd, env=env)
        return int(res.returncode)

    if args.command == "watch":
        base = args.url.rstrip("/")
        stream_url = f"{base}/api/activity/stream"
        tok = os.environ.get(args.token_env, "").strip()
        hdrs = {"Accept": "text/event-stream"}
        if tok:
            hdrs["X-Sinter-Token"] = tok
        req = urllib.request.Request(stream_url, headers=hdrs, method="GET")
        print(f"Watching Sinter Gateway activity at {stream_url} (Ctrl-C to stop)...", flush=True)
        try:
            with urllib.request.urlopen(req, timeout=None) as resp:
                while True:
                    line = resp.readline()
                    if not line:
                        break
                    s = line.decode("utf-8", "ignore").strip()
                    if not s.startswith("data:"):
                        continue
                    try:
                        ev = json.loads(s[5:].strip())
                    except Exception:
                        continue
                    ts = time.strftime("%H:%M:%S", time.localtime(ev.get("ts", time.time())))
                    kind = str(ev.get("event", "idle")).upper()
                    mod = ev.get("model") or ev.get("backend") or ""
                    proj = ev.get("project") or "global"
                    ids = list(ev.get("behaviors") or []) + list(ev.get("facts") or []) + list(ev.get("skills") or [])
                    detail = ", ".join(ids) if ids else ("0 extra tokens" if kind == "IDLE" else kind.lower())
                    ms = f"{float(ev.get('latency_ms', 0.0)):.1f}ms"
                    print(f"[{ts}] {kind:4s}  {mod:28s} [{proj}]  {detail}  ({ms})", flush=True)
        except KeyboardInterrupt:
            pass
        return 0

    if args.command == "connect":
        print(
            format_connect_snippet(
                args.harness,
                url=args.url,
                project=args.project,
                model=args.model,
                db_path=args.db,
                vault_dir=args.vault_dir,
            )
        )
        return 0

    if args.command == "mcp":
        tok = os.environ.get(args.token_env, "").strip() if args.vault_dir else ""
        srv = SinterMCPServer(
            db_path=str(pathlib.Path(args.db)),
            vault_dir=args.vault_dir,
            vault_token=tok,
            default_project=args.default_project,
            embed_model=args.embed_model,
            embed_local_only=bool(args.embed_local_only),
            write_only=bool(args.write_only),
        )
        try:
            srv.serve_stdio()
        except KeyboardInterrupt:
            pass
        finally:
            srv.close()
        return 0

    if args.command == "serve":
        if args.config:
            cfg = load_gateway_config(args.config)
        else:
            cfg = GatewayConfig()
        if args.host:
            cfg.host = args.host
        if args.port:
            cfg.port = int(args.port)
        if args.db:
            cfg.db_path = str(pathlib.Path(args.db))
        if args.vault_dir:
            cfg.vault_dir = args.vault_dir
        if args.default_project:
            cfg.default_project = args.default_project
        if args.router:
            cfg.router_mode = args.router
        if args.embed_model:
            cfg.embed_model = args.embed_model
        if args.embed_local_only:
            cfg.embed_local_only = True
        if args.injection_mode:
            cfg.injection_mode = args.injection_mode
        if args.no_ui:
            cfg.enable_ui = False
        for spec in args.backend:
            cfg.backends.append(parse_backend_cli_spec(spec))

        httpd, gw = create_gateway_server(cfg)
        b_names = ", ".join(b.name for b in gw.backends) or "(ui-only)"
        print(
            f"Sinter Gateway listening on http://{cfg.host}:{httpd.server_port} "
            f"(UI={'on' if gw.console_state is not None else 'off'}, "
            f"router={gw.proxy.router_mode}, backends=[{b_names}])",
            flush=True,
        )
        try:
            httpd.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            httpd.server_close()
            gw.close()
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
