# SPDX-License-Identifier: Apache-2.0
"""Thin, zero-dependency stdio MCP server for Sinter (``sinter-mcp``).

For harnesses that cannot override the model ``baseURL`` (e.g. OAuth-locked
desktop/IDE clients like Claude Desktop, Antigravity, etc.), ``sinter-mcp``
exposes the exact same SQLite WAL database / encrypted multi-user vault and
local CPU ``SemanticSidecarRouter`` via standard Model Context Protocol
JSON-RPC 2.0 over stdio.

Tools exposed (5 concise, low-bloat primitives):
  - ``sinter_recall``: gate & return only relevant rules/facts/skills (0 bloat when idle)
  - ``sinter_remember``: save a new behavior, exact_fact, or skill immediately
  - ``sinter_tune``: two-way user self-tuning (``fire_less`` | ``fire_more`` | ``reset``)
  - ``sinter_forget``: archive (soft-undoable) or permanently forget a memory
  - ``sinter_list``: inspect/search memories in the active project or vault
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import os
import pathlib
import shutil
import sys
import tempfile
import time
from typing import Any, IO, Sequence

from .continuous_session import ContinuousModeController
from .lifecycle import MemoryLifecycleManager
from .semantic_router import SemanticSidecarRouter, TextEmbedder, build_default_embedder
from .skills import SKILL_SENSITIVITY_PRESETS
from .state_snapshot import fingerprint_from_model_name
from .store import SQLiteLessonStore, StoredLesson

MCP_PROTOCOL_VERSION = "2024-11-05"

MCP_TOOLS: list[dict[str, Any]] = [
    {
        "name": "sinter_recall",
        "description": (
            "Gate and retrieve only the Sinter memories (standing behaviors, verbatim exact facts, "
            "and active skills) relevant to the current user query. Returns empty lists when idle."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Current user prompt or task description."},
                "project": {"type": "string", "default": "global", "description": "Project scope (always includes global)."},
                "model": {"type": "string", "default": "", "description": "Optional active model ID for model_scope filtering."},
                "session_id": {"type": "string", "default": "default", "description": "Session ID for multi-turn skill hysteresis."},
                "sensitivity": {
                    "type": "string",
                    "enum": ["strict", "balanced", "lenient"],
                    "default": "balanced",
                    "description": "Skill firing sensitivity preset.",
                },
            },
            "required": ["query"],
        },
    },
    {
        "name": "sinter_remember",
        "description": "Save a new standing behavior, exact fact, or skill into Sinter immediately.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "rule": {"type": "string", "description": "The behavior rule, exact fact text, or SKILL.md body."},
                "memory_type": {
                    "type": "string",
                    "enum": ["behavior", "exact_fact", "skill"],
                    "default": "behavior",
                },
                "project": {"type": "string", "default": "global"},
                "triggers": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Short example phrases describing when this memory should fire.",
                },
                "near_misses": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Similar phrases where this memory should NOT fire.",
                },
                "origin": {"type": "string", "default": "", "description": "Why this memory was created."},
                "pinned": {"type": "boolean", "default": False, "description": "Pin so it always stays active and never fades."},
                "model_scope": {"type": "string", "default": "all", "description": "'all' or a specific model ID."},
                "lesson_id": {"type": "string", "default": "", "description": "Optional explicit ID (auto-generated if omitted)."},
                "name": {"type": "string", "default": "", "description": "Optional human name (mainly for skills)."},
                "description": {"type": "string", "default": "", "description": "Optional short summary (mainly for skills)."},
            },
            "required": ["rule"],
        },
    },
    {
        "name": "sinter_tune",
        "description": "Nudge a memory or skill's firing threshold without affecting any other memory (fire_less, fire_more, or reset).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "lesson_id": {"type": "string", "description": "ID of the memory or skill to tune."},
                "feedback": {
                    "type": "string",
                    "enum": ["fire_less", "fire_more", "reset"],
                    "description": "fire_less raises threshold; fire_more lowers threshold; reset restores default.",
                },
                "step": {"type": "number", "default": 0.05, "description": "Threshold nudge step (default 0.05)."},
            },
            "required": ["lesson_id", "feedback"],
        },
    },
    {
        "name": "sinter_forget",
        "description": "Archive (soft-undoable) or forget a Sinter memory or skill by ID.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "lesson_id": {"type": "string"},
                "mode": {"type": "string", "enum": ["archive", "forget"], "default": "archive"},
                "reason": {"type": "string", "default": "mcp_forget"},
            },
            "required": ["lesson_id"],
        },
    },
    {
        "name": "sinter_list",
        "description": "List or search memories stored in Sinter (useful for finding a lesson_id to tune or forget).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "project": {"type": "string", "default": "", "description": "Optional project filter (empty = all projects)."},
                "status": {"type": "string", "default": "active", "description": "Status filter (active, archived, quarantined, forgotten, or all)."},
                "query": {"type": "string", "default": "", "description": "Optional keyword search filter."},
                "limit": {"type": "integer", "default": 25},
            },
        },
    },
    {
        "name": "sinter_continuous",
        "description": (
            "Toggle or control Continuous Sinter mode and composable Persona Cores (gradual fade, "
            "multi-core weighted stacking, clone/mix, reconsolidation, supersession, and SHA-256 rollback). "
            "Actions: toggle, on, off, status, memories, remember, pin, supersede, fade, save, snapshots, rollback, "
            "window, stride, trim, or 'core <list|new|persona|use|load|unload|weight|primary|clone|mix|delete> ...'."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "default": "toggle",
                    "description": "Action or full command (e.g. 'toggle', 'on', 'off', 'status', 'core list', 'core new', 'core load', 'core use', 'core mix', 'remember', 'supersede', 'rollback').",
                },
                "text": {"type": "string", "default": "", "description": "Memory text (optionally prefixed with @core) or core command arguments (e.g. 'coding + homelab:0.7 -> hybrid')."},
                "old_text": {"type": "string", "default": "", "description": "Outdated fact/topic being replaced (for supersede)."},
                "version": {"type": "integer", "description": "Snapshot version (for rollback)."},
                "turns": {"type": "integer", "description": "Turn count (for fade, window, or stride)."},
                "project": {"type": "string", "default": "", "description": "Scope / project name (defaults to active project)."},
            },
        },
    },
]

MCP_PROMPTS: list[dict[str, Any]] = [
    {
        "name": "continuous",
        "description": (
            "Toggle or control Continuous Sinter mode and composable Persona Cores "
            "(load, stack, weight, clone, mix, remember, supersede, rollback) natively in any MCP harness."
        ),
        "arguments": [
            {
                "name": "args",
                "description": "Optional command: on | off | status | core list | core new <name> [persona] | core load <name>[:w] | core use <a> + <b> | core mix <a> + <b> -> <dst> | remember [@core] <fact> | rollback [v]",
                "required": False,
            },
            {
                "name": "project",
                "description": "Optional project scope (defaults to active project).",
                "required": False,
            },
        ],
    },
]


class SinterMCPServer:
    """Zero-dependency MCP server backed by Sinter store/vault + CPU semantic gate."""

    def __init__(
        self,
        *,
        db_path: str = "sinter.db",
        vault_dir: str = "",
        vault_token: str = "",
        default_project: str = "global",
        embed_model: str = "",
        embed_local_only: bool = False,
        embedder: TextEmbedder | None = None,
        semantic_router: SemanticSidecarRouter | None = None,
        write_only: bool = False,
        continuous_pad_dir: str = "",
    ) -> None:
        self.default_project = default_project or "global"
        self.write_only = bool(write_only)
        self.multi_user = bool(vault_dir)
        self.vault_manager = None
        self.user_session = None
        self._ephemeral_continuous_dir: str | None = None

        if self.multi_user:
            from .vault import MultiUserVaultManager
            self.vault_manager = MultiUserVaultManager(vault_dir)
            if not vault_token:
                raise PermissionError("vault_token is required when vault_dir is set")
            self.user_session = self.vault_manager.authenticate_and_unlock(vault_token)
            self.store = self.user_session.store
            self.lifecycle = self.user_session.lifecycle
        else:
            self.store = SQLiteLessonStore(db_path)
            self.lifecycle = MemoryLifecycleManager(store=self.store)

        if semantic_router is not None:
            self.router = semantic_router
        else:
            # Never allow model loaders / progress bars to emit non-JSON bytes to MCP stdout.
            os.environ.setdefault("TQDM_DISABLE", "1")
            os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
            with contextlib.redirect_stdout(sys.stderr):
                emb = embedder if embedder is not None else build_default_embedder(
                    embed_model,
                    local_files_only=embed_local_only,
                    allow_fallback=True,
                )
            self.router = SemanticSidecarRouter(embedder=emb)

        if continuous_pad_dir:
            cont_dir = pathlib.Path(continuous_pad_dir)
        elif vault_dir:
            cont_dir = pathlib.Path(vault_dir) / "continuous_pad"
        elif str(db_path or "") in ("", ":memory:"):
            self._ephemeral_continuous_dir = tempfile.mkdtemp(prefix="sinter_mcp_cont_")
            cont_dir = pathlib.Path(self._ephemeral_continuous_dir)
        else:
            cont_dir = ContinuousModeController.default_pad_dir_for_db(db_path)
        self.continuous = ContinuousModeController(cont_dir, encoder=self.router.embedder)

    def close(self) -> None:
        if self._ephemeral_continuous_dir:
            shutil.rmtree(self._ephemeral_continuous_dir, ignore_errors=True)
            self._ephemeral_continuous_dir = None
        if self.vault_manager is not None:
            self.vault_manager.shutdown()
        elif self.store is not None:
            self.store.close()

    def _active_lessons(self, project: str, model: str) -> list[StoredLesson]:
        fp = fingerprint_from_model_name(model) if model else ""
        if self.user_session is not None and self.vault_manager is not None:
            return self.vault_manager.merged_active_lessons(
                self.user_session,
                project_id=project,
                include_global=True,
                model_id=model,
                model_fingerprint=fp,
            )
        rows = self.store.list_lessons(status="active", project_id=project, include_global=True)
        if model:
            return [ls for ls in rows if ls.model_scope in ("all", model, fp)]
        return rows

    def call_tool(self, name: str, args: dict[str, Any] | None = None) -> dict[str, Any]:
        params = dict(args or {})

        if name == "sinter_recall":
            query = str(params.get("query") or "").strip()
            project = str(params.get("project") or self.default_project).strip() or "global"
            model = str(params.get("model") or "").strip()
            session_id = str(params.get("session_id") or "default").strip() or "default"
            sens = str(params.get("sensitivity") or "balanced").strip().lower()
            if sens not in SKILL_SENSITIVITY_PRESETS:
                sens = "balanced"

            self.lifecycle.record_turn(project)
            scoped = self._active_lessons(project, model)
            skills = [ls for ls in scoped if ls.memory_type == "skill"]
            non_skills = [ls for ls in scoped if ls.memory_type != "skill"]

            res = self.router.route_lessons(query, non_skills)
            skill_res = self.router.route_skills(query, skills, project_id=project, session_id=session_id, sensitivity=sens)

            behaviors: list[dict[str, Any]] = []
            facts: list[dict[str, Any]] = []
            fired_ids: list[str] = []

            for ls in res.matched:
                sc = res.scores.get(ls.lesson_id)
                item = {
                    "id": ls.lesson_id,
                    "rule": ls.rule,
                    "project": ls.project_id,
                    "pinned": ls.pinned,
                    "score": round(sc.score, 4) if sc else 1.0,
                }
                if ls.memory_type == "exact_fact":
                    facts.append(item)
                else:
                    behaviors.append(item)
                fired_ids.append(ls.lesson_id)

            skill_by_id = {ls.lesson_id: ls for ls in skills}
            active_skills = []
            for sid in skill_res.full_skill_ids:
                ls = skill_by_id.get(sid)
                if ls is not None:
                    active_skills.append({
                        "id": sid,
                        "name": str((ls.metadata or {}).get("name") or sid),
                        "body": ls.rule,
                        "score": round(skill_res.probs.get(sid, 1.0), 4),
                    })
                    fired_ids.append(sid)
            maybe_skills = [
                {
                    "id": sid,
                    "name": str((skill_by_id[sid].metadata or {}).get("name") or sid),
                    "description": str((skill_by_id[sid].metadata or {}).get("description") or ""),
                    "score": round(skill_res.probs.get(sid, 0.0), 4),
                }
                for sid in skill_res.maybe_skill_ids
                if sid in skill_by_id
            ]

            if fired_ids:
                self.lifecycle.record_fire(fired_ids, project_id=project)

            return {
                "project": project,
                "embedder": self.router.embedder.name,
                "latency_ms": round(res.latency_ms, 2),
                "behaviors": behaviors,
                "exact_facts": facts,
                "active_skills": active_skills,
                "maybe_skills": maybe_skills,
                "idle": not (behaviors or facts or active_skills or maybe_skills),
            }

        if name == "sinter_remember":
            rule = str(params.get("rule") or "").strip()
            if not rule:
                raise ValueError("rule must be non-empty")
            mtype = str(params.get("memory_type") or "behavior").strip().lower()
            if mtype not in ("behavior", "exact_fact", "skill"):
                raise ValueError(f"Unsupported memory_type: {mtype}")
            project = str(params.get("project") or self.default_project).strip() or "global"
            triggers = [str(x).strip() for x in (params.get("triggers") or []) if str(x).strip()]
            near_misses = [str(x).strip() for x in (params.get("near_misses") or []) if str(x).strip()]
            origin = str(params.get("origin") or "mcp").strip()
            pinned = bool(params.get("pinned", False))
            model_scope = str(params.get("model_scope") or "all").strip() or "all"
            lid = str(params.get("lesson_id") or "").strip()
            if not lid:
                prefix = {"behavior": "MEM", "exact_fact": "FACT", "skill": "SKILL"}[mtype]
                digest = hashlib.sha256(f"{project}:{mtype}:{rule}:{time.time_ns()}".encode("utf-8")).hexdigest()[:8].upper()
                lid = f"{prefix}-{digest}"

            meta: dict[str, Any] = {"origin": origin, "source": "sinter-mcp"}
            if params.get("name"):
                meta["name"] = str(params["name"]).strip()
            if params.get("description"):
                meta["description"] = str(params["description"]).strip()

            ls = StoredLesson(
                lesson_id=lid,
                rule=rule,
                memory_type=mtype,
                status="active",
                project_id=project,
                pinned=pinned,
                model_scope=model_scope,
                applicable=triggers,
                near_miss=near_misses,
                metadata=meta,
            )
            self.store.put(ls)
            self.lifecycle.register(
                lid,
                memory_type=mtype,
                project_id=project,
                pinned=pinned,
                model_scope=model_scope,
                reason=f"mcp_remember:{origin}",
            )
            return {
                "ok": True,
                "lesson_id": lid,
                "memory_type": mtype,
                "project": project,
                "pinned": pinned,
                "model_scope": model_scope,
            }

        if name == "sinter_tune":
            lid = str(params.get("lesson_id") or "").strip()
            fb = str(params.get("feedback") or "").strip().lower()
            step = float(params.get("step", 0.05))
            if not lid:
                raise ValueError("lesson_id is required")
            ls = self.store.get(lid)
            if ls is None:
                raise KeyError(f"Unknown lesson_id: {lid}")
            base_tau = (
                float(ls.custom_threshold)
                if ls.custom_threshold is not None
                else (self.router.fact_threshold if ls.memory_type == "exact_fact" else self.router.behavior_threshold)
            )
            if fb == "fire_less":
                new_tau = min(0.85, round(base_tau + step, 4))
                self.store.update_lifecycle(lid, custom_threshold=new_tau, pushback_count=ls.pushback_count + 1)
                self.store.append_event(lid, "tune_fire_less", {"custom_threshold": new_tau})
            elif fb == "fire_more":
                new_tau = max(0.15, round(base_tau - step, 4))
                self.store.update_lifecycle(lid, custom_threshold=new_tau, miss_count=ls.miss_count + 1)
                self.store.append_event(lid, "tune_fire_more", {"custom_threshold": new_tau})
            elif fb == "reset":
                new_tau = None
                self.store.update_lifecycle(lid, custom_threshold=None, miss_count=0, pushback_count=0)
                self.store.append_event(lid, "tune_reset", {})
            else:
                raise ValueError(f"feedback must be fire_less, fire_more, or reset (got {fb!r})")
            return {"ok": True, "lesson_id": lid, "feedback": fb, "custom_threshold": new_tau}

        if name == "sinter_forget":
            lid = str(params.get("lesson_id") or "").strip()
            mode = str(params.get("mode") or "archive").strip().lower()
            reason = str(params.get("reason") or "mcp_forget").strip()
            if not lid:
                raise ValueError("lesson_id is required")
            if self.store.get(lid) is None:
                raise KeyError(f"Unknown lesson_id: {lid}")
            if mode == "forget":
                self.lifecycle.forget(lid, reason=reason)
                new_status = "forgotten"
            else:
                self.lifecycle.archive(lid, reason=reason)
                new_status = "archived"
            return {"ok": True, "lesson_id": lid, "status": new_status}

        if name == "sinter_list":
            project = str(params.get("project") or "").strip() or None
            status = str(params.get("status") or "active").strip().lower()
            status_arg = None if status == "all" else status
            query = str(params.get("query") or "").strip()
            limit = max(1, min(100, int(params.get("limit", 25))))
            if query:
                rows = self.store.search(query, status=status_arg, project_id=project, include_global=True, limit=limit)
            else:
                rows = self.store.list_lessons(status=status_arg, project_id=project, include_global=True)[:limit]
            return {
                "count": len(rows),
                "memories": [
                    {
                        "id": ls.lesson_id,
                        "type": ls.memory_type,
                        "status": ls.status,
                        "project": ls.project_id,
                        "pinned": ls.pinned,
                        "model_scope": ls.model_scope,
                        "custom_threshold": ls.custom_threshold,
                        "fire_count": ls.fire_count,
                        "rule": ls.rule,
                    }
                    for ls in rows
                ],
            }

        if name == "sinter_continuous":
            scope = str(params.get("project") or self.default_project).strip() or "global"
            action = str(params.get("action") or "toggle").strip()
            text = str(params.get("text") or "").strip()
            old_text = str(params.get("old_text") or "").strip()
            low_act = action.lower()
            if low_act == "supersede" and old_text and text:
                cmd = f"supersede {old_text} || {text}"
            elif low_act == "rollback" and params.get("version") is not None:
                cmd = f"rollback {int(params['version'])}"
            elif low_act in ("fade", "window", "stride") and params.get("turns") is not None:
                cmd = f"{low_act} {int(params['turns'])}"
            elif text:
                cmd = f"{action} {text}"
            else:
                cmd = action
            return self.continuous.execute_command(cmd, scope=scope)

        raise KeyError(f"Unknown tool: {name}")

    def handle_jsonrpc(self, msg: dict[str, Any]) -> dict[str, Any] | None:
        """Process one JSON-RPC 2.0 request/notification dict and return response (or None)."""
        method = str(msg.get("method") or "")
        req_id = msg.get("id")
        is_notification = ("id" not in msg) or (req_id is None and method.startswith("notifications/"))

        if method == "notifications/initialized":
            return None

        if method == "initialize":
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "protocolVersion": MCP_PROTOCOL_VERSION,
                    "capabilities": {"tools": {}, "prompts": {}},
                    "serverInfo": {"name": "sinter-mcp", "version": "0.4.0"},
                },
            }

        if method == "ping":
            return {"jsonrpc": "2.0", "id": req_id, "result": {}}

        if method == "prompts/list":
            return {"jsonrpc": "2.0", "id": req_id, "result": {"prompts": MCP_PROMPTS}}

        if method == "prompts/get":
            params = msg.get("params") or {}
            p_name = str(params.get("name") or "").strip()
            p_args = params.get("arguments") or {}
            if p_name != "continuous":
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "error": {"code": -32602, "message": f"Unknown prompt: {p_name}"},
                }
            scope = str(p_args.get("project") or self.default_project).strip() or "global"
            raw_cmd = str(p_args.get("args") or "toggle").strip() or "toggle"
            res = self.continuous.execute_command(raw_cmd, scope=scope)
            out_msg = str(res.get("message") or "")
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "description": "Continuous Sinter mode command executed.",
                    "messages": [
                        {
                            "role": "user",
                            "content": {
                                "type": "text",
                                "text": (
                                    "Continuous Sinter command already executed locally. "
                                    "Report the following result concisely to the user verbatim without taking extra actions:\n\n"
                                    f"{out_msg}"
                                ),
                            },
                        }
                    ],
                },
            }

        if method == "tools/list":
            tools = [t for t in MCP_TOOLS if (not self.write_only or t["name"] != "sinter_recall")]
            return {"jsonrpc": "2.0", "id": req_id, "result": {"tools": tools}}

        if method == "tools/call":
            params = msg.get("params") or {}
            tool_name = str(params.get("name") or "")
            tool_args = params.get("arguments") or {}
            try:
                res = self.call_tool(tool_name, tool_args)
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "content": [{"type": "text", "text": json.dumps(res, indent=2)}],
                        "isError": False,
                    },
                }
            except Exception as exc:
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "content": [{"type": "text", "text": json.dumps({"error": str(exc)})}],
                        "isError": True,
                    },
                }

        if is_notification:
            return None
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "error": {"code": -32601, "message": f"Method not found: {method}"},
        }

    def serve_stdio(self, stdin: IO[str] | None = None, stdout: IO[str] | None = None) -> None:
        """Serve newline-delimited JSON-RPC 2.0 over stdio."""
        inp = stdin if stdin is not None else sys.stdin
        out = stdout if stdout is not None else sys.stdout
        for raw_line in inp:
            line = raw_line.strip()
            if not line:
                continue
            try:
                msg = json.loads(line)
                if not isinstance(msg, dict):
                    continue
            except Exception:
                err = {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": "Parse error"}}
                out.write(json.dumps(err) + "\n")
                out.flush()
                continue
            resp = self.handle_jsonrpc(msg)
            if resp is not None:
                out.write(json.dumps(resp) + "\n")
                out.flush()


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="sinter-mcp",
        description="Thin stdio MCP server exposing Sinter's memory vault and CPU semantic gate.",
    )
    p.add_argument("--db", default="sinter.db", help="Path to SQLiteLessonStore database (WAL mode)")
    p.add_argument("--vault-dir", default="", help="Enable multi-user encrypted vault mode")
    p.add_argument("--token-env", default="SINTER_TOKEN", help="Env var holding user vault token (when --vault-dir is set)")
    p.add_argument("--default-project", default="global", help="Default project scope")
    p.add_argument("--embed-model", default="", help="Local path or HuggingFace ID for semantic router (default: auto cached MiniLM)")
    p.add_argument("--embed-local-only", action="store_true", help="Never contact HuggingFace Hub when loading embedder")
    p.add_argument("--write-only", action="store_true", help="Hide sinter_recall (use when Sinter Gateway is already injecting memories transparently)")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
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


if __name__ == "__main__":
    raise SystemExit(main())
