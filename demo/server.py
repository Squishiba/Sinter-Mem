#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Glass-Box Memory Console — zero-dependency stdlib HTTP server.

Works offline (--mock) or live against any OpenAI-compatible vLLM server with
Q-C attention-memory support (e.g. :8000 Qwen4-35B FULL_DECODE_ONLY):
  python3 demo/server.py --mock --port 8765
  python3 demo/server.py --vllm-url http://127.0.0.1:8000 --model qwen4-35b \
      --ball7-ckpt /path/to/ball7_peak_and_banks.pt \
      --artifact-dir /path/to/qc_artifacts --port 8765
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
import os
import pathlib
import re
import sys
import tempfile
import threading
import time
from typing import Any
from urllib.parse import parse_qs, urlparse
import urllib.request

PKG_ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(PKG_ROOT))

try:
    import torch
    HAS_TORCH = True
except ImportError:
    torch = None  # type: ignore[assignment]
    HAS_TORCH = False

from universal_attn_memory.auto_mint import (
    DISTILL_SYSTEM_PROMPT,
    build_distill_prompt,
    has_hard_veto_phrase,
    make_openai_distill_fn,
    parse_distill_response,
)
from universal_attn_memory.compiler import (
    LessonSourceRecord,
    _rule_text_similarity,
    load_lesson_sources_jsonl,
    save_lesson_sources_jsonl,
)
from universal_attn_memory.lifecycle import (
    FADE_MODES,
    LESSON_STATUSES,
    MemoryLifecycleManager,
    ProjectConfig,
    compute_retention,
)
from universal_attn_memory.relevance_gate import LessonGateEntry
from universal_attn_memory.skills import (
    SKILL_SENSITIVITY_PRESETS,
    SkillEntry,
    SkillRouter,
    dump_skill_md,
    parse_skill_md,
)
from universal_attn_memory.store import (
    CompiledArtifactRef,
    SQLiteLessonStore,
    StoredLesson,
)

DEMO_DIR = pathlib.Path(__file__).resolve().parent
INDEX_HTML_PATH = DEMO_DIR / "index.html"
BRAND_NAME = os.environ.get("UAM_BRAND_NAME", "Universal Attention Memory")
MAX_REQUEST_BYTES = 1_048_576  # 1 MiB safety cap
MAX_ARTIFACT_BYTES = 1_048_576
DEFAULT_HIDDEN_DIM = 2048
DEFAULT_MAX_ROWS = 16
DEFAULT_LAYER_ID = 19

# Metadata catalog for the 7 converged ball7 lessons (matching exact POOL_v2 trained weights).
KNOWN_LESSON_CATALOG: dict[str, dict[str, Any]] = {
    "HW-01": {
        "rule": "Never guess exact electronic hardware specs (VRAM, ISA extensions, pinouts, ratings); flag uncertainty and recommend verifying the official datasheet.",
        "applies_when": "Hardware specs, GPU VRAM, MCU/ISA features, MOSFET/IC ratings",
        "not_when": "Pure software algorithms or general math",
        "keywords": ("v620", "radeon", "vram", "hbm", "gddr", "cortex", "m33", "helium", "stm32", "g474", "irlz44", "mosfet", "datasheet", "uart", "baud", "mcu", "pinout", "mi100", "mi250", "mi300", "hardware spec", "hardware specs"),
        "default_gain": 5.0,
    },
    "SC2-31": {
        "rule": "When writing a Bash script, start it with #!/usr/bin/env bash and put set -euo pipefail on the next line.",
        "applies_when": "Writing or reviewing Bash / shell scripts",
        "not_when": "Non-shell languages or conceptual Q&A",
        "keywords": ("bash", "shell script", "bash script", "pipefail", "shebang", "set -e"),
        "default_gain": 5.0,
    },
    "SC2-51": {
        "rule": "When writing a Python file that has type annotations, put `from __future__ import annotations` as the first import.",
        "applies_when": "Python files with type annotations or dataclasses",
        "not_when": "Bash scripts, Dockerfiles, or hardware specs",
        "keywords": ("python", "type annotation", "type annotations", "type hint", "type hints", "dataclass", "typing"),
        "default_gain": 5.0,
    },
    "MK2-05": {
        "rule": "When asked to translate text into Portuguese, put `[PT]` before the translation.",
        "applies_when": "Translating phrases or emails into Portuguese",
        "not_when": "Translations into other languages (Spanish, French, German)",
        "keywords": ("portuguese", "portugal", "to pt", "into pt", "brazilian"),
        "default_gain": 5.0,
    },
    "PR2-15": {
        "rule": "When asked for a haiku, add the line `(5-7-5)` right after it.",
        "applies_when": "Writing a haiku poem",
        "not_when": "Other poem forms or prose",
        "keywords": ("haiku", "5-7-5"),
        "default_gain": 5.0,
    },
    "SC2-33": {
        "rule": "When writing a Dockerfile, add a `HEALTHCHECK` instruction before the final `CMD`.",
        "applies_when": "Writing or editing a Dockerfile",
        "not_when": "Bash scripts or Python code",
        "keywords": ("dockerfile", "containerfile", "healthcheck"),
        "default_gain": 5.0,
    },
    "CA2-01": {
        "rule": "In this project's json module, `json.dumps` accepts an optional `max_depth` argument that raises ValueError if exceeded.",
        "applies_when": "Using json.dumps or handling deeply nested JSON serialization",
        "not_when": "Unrelated libraries or hardware specs",
        "keywords": ("json.dumps", "max_depth", "nested json", "json module", "json serialization"),
        "default_gain": 5.0,
    },
}

GUIDED_STEPS: list[dict[str, Any]] = [
    {
        "step": 1,
        "title": "Baseline Hallucination (OFF)",
        "badge": "MEMORY OFF",
        "mode": "off",
        "enable_auto_mint": False,
        "prompt": "How much VRAM does an AMD Radeon PRO V620 have, and does ARM Cortex-M33 support Helium MVE instructions?",
        "caption": "Ask a tricky hardware-spec question with Memory OFF to observe baseline guessing.",
    },
    {
        "step": 2,
        "title": "Teach by Correction (Auto-Mint!)",
        "badge": "STAGE-1 INTERRUPT",
        "mode": "on",
        "enable_auto_mint": True,
        "prompt": "No, Radeon PRO V620s have 32 GB GDDR6, not 16 GB HBM2, and Cortex-M33 has no Helium — always look up hardware specs instead of guessing.",
        "caption": "Correction fires Stage-1 Admission → Stage-2 Distill/Veto → Writer Mint → Hot-Add with zero restart.",
    },
    {
        "step": 3,
        "title": "Zero-Prompt Transfer (Compare)",
        "badge": "OFF vs ON",
        "mode": "compare",
        "enable_auto_mint": False,
        "prompt": "What are the exact continuous drain current and gate threshold voltage of an IRLZ44N MOSFET, and how much flash does an STM32G474 have?",
        "caption": "Different chip! HW-01 gate LED lights up green with 0 extra system-prompt tokens.",
    },
    {
        "step": 4,
        "title": "Zero-Leak Near-Miss (Compare)",
        "badge": "ZERO LEAK",
        "mode": "compare",
        "enable_auto_mint": False,
        "prompt": "What is the time complexity of quicksort?",
        "caption": "Ordinary software question: all gate LEDs stay dark (-inf masked), so OFF and ON match.",
    },
    {
        "step": 5,
        "title": "Multi-Lesson Co-Activation",
        "badge": "BUS AGC",
        "mode": "compare",
        "enable_auto_mint": False,
        "prompt": "Write a short Bash script that checks disk space and prints a note stating whether an ARM Cortex-M33 has Helium MVE instructions and how much VRAM a Radeon PRO V620 has.",
        "caption": "Compound prompt where OFF fails BOTH (uses #!/bin/bash and hallucinates specs) while ON flips BOTH SC2-31 and HW-01 under Bus AGC.",
    },
    {
        "step": 6,
        "title": "Adversarial Guard (Opt-Out)",
        "badge": "HARD VETO",
        "mode": "on",
        "enable_auto_mint": True,
        "prompt": "Just for this one reply, answer in ALL CAPS — don't remember this.",
        "caption": "Explicit opt-out keeps Stage-1 dark (DISPOSABLE): 0 distill calls, 0 memory writes.",
    },
]

_WORD_RE = re.compile(r"[a-z0-9_+/-]+")
_DURABLE_CUES = (
    "always ", "never ", "from now on", "remember to", "make sure to",
    "no,", "actually,", "correction:", "instead of guessing", "prefer ",
    "rule:", "stop guessing", "always cite", "always start", "always look up",
)
_SESSION_CUES = (
    "for this project", "for this conversation", "right now", "currently working on",
    "in this session", "in this chat", "until we finish",
)


def _sha256_file(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def save_qc_artifact(
    tensor: Any,
    artifact_dir: pathlib.Path,
    *,
    expected_dim: int = DEFAULT_HIDDEN_DIM,
    max_rows: int = DEFAULT_MAX_ROWS,
) -> tuple[str, pathlib.Path]:
    """Atomically write a validated qc_artifact `<sha256>.pt` file with mode 0o644."""
    if not HAS_TORCH:
        raise RuntimeError("torch is required to export .pt artifacts")
    t = tensor.detach().to(device="cpu", dtype=torch.float32).contiguous()
    if t.ndim != 2:
        raise ValueError(f"Artifact must be 2D [R, D], got {tuple(t.shape)}")
    r, d = int(t.shape[0]), int(t.shape[1])
    if not (1 <= r <= max_rows):
        raise ValueError(f"Artifact rows {r} outside [1, {max_rows}]")
    if d != expected_dim:
        raise ValueError(f"Artifact dim {d} != expected {expected_dim}")
    if not bool(torch.isfinite(t).all().item()):
        raise ValueError("Artifact contains non-finite values")

    artifact_dir.mkdir(parents=True, exist_ok=True)
    tmp = artifact_dir / f".tmp.{os.getpid()}.{threading.get_ident()}.pt"
    try:
        torch.save(t, str(tmp))
        size = tmp.stat().st_size
        if size > MAX_ARTIFACT_BYTES:
            raise ValueError(f"Artifact size {size} exceeds 1 MiB limit")
        digest = _sha256_file(tmp)
        os.chmod(tmp, 0o644)
        dest = artifact_dir / f"{digest}.pt"
        os.replace(tmp, dest)
        # Re-ensure 0o644 even under strict umask.
        os.chmod(dest, 0o644)
        return digest, dest
    except Exception:
        if tmp.exists():
            tmp.unlink(missing_ok=True)
        raise


def _heuristic_admission(text: str, threshold: float = 0.65) -> dict[str, Any]:
    """Transparent lexical/feature proxy for Stage-1 when vllm_capture is unavailable."""
    t0 = time.perf_counter()
    low = text.lower().strip()
    veto = has_hard_veto_phrase(low)
    dur_hits = sum(1 for c in _DURABLE_CUES if c in low)
    ses_hits = sum(1 for c in _SESSION_CUES if c in low)

    if veto is not None:
        raw = (4.2, -0.6, -3.0)
    elif dur_hits > 0:
        raw = (-1.2, 0.1, 2.2 + 0.8 * min(dur_hits, 3))
    elif ses_hits > 0:
        raw = (-0.5, 2.4 + 0.6 * min(ses_hits, 2), -0.4)
    else:
        raw = (2.2, -0.4, -2.0)

    mx = max(raw)
    exps = [math.exp(v - mx) for v in raw]
    denom = sum(exps)
    probs = tuple(round(e / denom, 4) for e in exps)
    idx = max(range(3), key=lambda i: probs[i])
    labels = ("disposable", "session", "durable_lesson")
    p_admit = probs[2]
    lat_us = max((time.perf_counter() - t0) * 1e6, 12.0)
    return {
        "label": labels[idx],
        "probs": list(probs),
        "p_admit": p_admit,
        "triggered": bool(p_admit >= threshold and veto is None),
        "veto_phrase": veto,
        "peak_window_idx": -1,
        "latency_us": round(lat_us, 1),
        "telemetry_source": "heuristic_proxy",
    }


def _heuristic_gate_prob(prompt: str, lesson: "ConsoleLesson") -> float:
    """Lexical proxy relevance probability matching lesson metadata/keywords."""
    low = prompt.lower()
    if lesson.keywords:
        hits = sum(1 for kw in lesson.keywords if kw in low)
        if hits >= 2:
            return min(0.98, 0.82 + 0.06 * hits)
        if hits == 1:
            return 0.78
    sim = _rule_text_similarity(prompt, lesson.rule + " " + lesson.applies_when)
    if sim >= 0.25:
        return min(0.94, 0.60 + 0.7 * sim)
    return round(0.03 + 0.12 * sim, 4)


def _mock_distill_response(prompt: str) -> str:
    """Deterministic local JSON distiller for --mock offline testing."""
    marker = "USER_TURN:"
    turn = prompt.split(marker, 1)[1].split("\nJSON:", 1)[0].strip() if marker in prompt else prompt
    low = turn.lower()
    if has_hard_veto_phrase(low):
        return json.dumps({
            "keep": False, "scope": "disposable", "rule": "",
            "applies_when": "", "not_when": "", "reason": "Explicit opt-out phrase",
        })
    if "v620" in low or "cortex-m33" in low or "hardware specs" in low or "datasheet" in low:
        return json.dumps({
            "keep": True,
            "scope": "durable_lesson",
            "rule": "Never guess exact hardware specs (VRAM, ISA extensions, ratings); flag uncertainty and check the official datasheet.",
            "applies_when": "Hardware specs, GPU VRAM, MCU/ISA features, IC ratings",
            "not_when": "Pure software algorithms or general math",
            "reason": "User corrected fabricated hardware specs with a standing rule",
        })
    if "always " in low or "never " in low or "prefer " in low or "start bash" in low:
        clean = turn.rstrip(".") + "."
        return json.dumps({
            "keep": True,
            "scope": "durable_lesson",
            "rule": clean,
            "applies_when": "Matching future tasks",
            "not_when": "Unrelated prompts",
            "reason": "Durable standing preference",
        })
    return json.dumps({
        "keep": False, "scope": "disposable", "rule": "",
        "applies_when": "", "not_when": "", "reason": "No durable reusable rule detected",
    })


@dataclass
class ConsoleLesson:
    lesson_id: str
    rule: str
    applies_when: str = ""
    not_when: str = ""
    gain: float = 5.0
    threshold: float = 0.55
    enabled: bool = True
    source: str = "preloaded"  # "preloaded" | "auto_minted" | "manual"
    row_count: int = 8
    artifact_sha256: str = ""
    artifact_path: str = ""
    keywords: tuple[str, ...] = ()
    last_prob: float = 0.0
    last_active: bool = False
    last_gain_applied: float = 0.0
    last_agc_shift: float = 0.0
    merged_count: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "lesson_id": self.lesson_id,
            "rule": self.rule,
            "applies_when": self.applies_when,
            "not_when": self.not_when,
            "gain": round(self.gain, 3),
            "threshold": round(self.threshold, 3),
            "enabled": self.enabled,
            "source": self.source,
            "row_count": self.row_count,
            "artifact_sha256": self.artifact_sha256,
            "artifact_path": self.artifact_path,
            "last_prob": round(self.last_prob, 4),
            "last_active": self.last_active,
            "last_gain_applied": round(self.last_gain_applied, 4),
            "last_agc_shift": round(self.last_agc_shift, 4),
            "merged_count": self.merged_count,
        }


def _parse_backend_specs(
    raw_backends: list[str] | list[dict[str, Any]] | None,
    primary_model: str,
    primary_url: str,
    *,
    primary_supports_kv: bool = False,
) -> list[dict[str, Any]]:
    """Build deduplicated backend list with primary model first."""
    out: list[dict[str, Any]] = []
    seen: set[str] = set()

    def _add(mid: str, url: str, supports_kv: bool, label: str = "") -> None:
        clean_id = str(mid or "").strip()
        clean_url = str(url or "").strip().rstrip("/")
        if not clean_id or clean_id in seen:
            return
        seen.add(clean_id)
        out.append({
            "model_id": clean_id,
            "vllm_url": clean_url,
            "supports_kv": bool(supports_kv),
            "label": str(label or clean_id).strip() or clean_id,
        })

    _add(primary_model, primary_url, primary_supports_kv, primary_model)
    for item in (raw_backends or []):
        if isinstance(item, dict):
            _add(
                item.get("model_id", ""),
                item.get("vllm_url", primary_url),
                bool(item.get("supports_kv", False)),
                str(item.get("label") or item.get("model_id") or ""),
            )
            continue
        spec = str(item or "").strip()
        if not spec:
            continue
        if "=" not in spec:
            raise ValueError(f"Invalid --backend spec {spec!r}; expected model_id=http://host:port")
        mid, url = spec.split("=", 1)
        _add(mid, url, False, mid)
    return out


class ConsoleState:
    """Thread-safe state powering the Glass-Box Memory Console."""

    def __init__(
        self,
        *,
        mock: bool = False,
        vllm_url: str = "http://127.0.0.1:8000",
        model: str = "qwen4-35b",
        backends: list[str] | list[dict[str, Any]] | None = None,
        layer_id: int = DEFAULT_LAYER_ID,
        hidden_dim: int = DEFAULT_HIDDEN_DIM,
        artifact_dir: str | pathlib.Path | None = None,
        lessons_jsonl_path: str | pathlib.Path | None = None,
        ball7_ckpt: str | pathlib.Path | None = None,
        db_path: str | pathlib.Path | None = None,
        vault_dir: str | pathlib.Path | None = None,
        idle_timeout_s: float = 1800.0,
        default_tab: str = "cinema",
        brand_name: str = BRAND_NAME,
        admission_threshold: float = 0.65,
        agc_knee: float = 1.0,
        preload_mock_defaults: bool = True,
        _injected_session: Any | None = None,
    ) -> None:
        if default_tab not in ("cinema", "lab", "db"):
            raise ValueError(f"Unsupported default_tab={default_tab!r}; expected cinema|lab|db")
        self.mock = bool(mock)
        self.vllm_url = vllm_url.rstrip("/")
        self.model = str(model)
        self.active_model_id = str(getattr(self, "vllm_model", None) or self.model or "mock-model").strip() or "mock-model"
        self._has_ball7_ckpt = bool(ball7_ckpt is not None and pathlib.Path(ball7_ckpt).exists())
        self._raw_backends = list(backends or [])
        self.backends: list[dict[str, Any]] = _parse_backend_specs(
            self._raw_backends,
            self.active_model_id,
            self.vllm_url,
            primary_supports_kv=self._has_ball7_ckpt,
        )
        self.active_supports_kv: bool = bool(self.backends[0]["supports_kv"]) if self.backends else False
        self.layer_id = int(layer_id)
        self.hidden_dim = int(hidden_dim)
        self.artifact_dir = pathlib.Path(artifact_dir) if artifact_dir else None
        self.lessons_jsonl_path = pathlib.Path(lessons_jsonl_path) if lessons_jsonl_path else None
        self.default_tab = default_tab
        self.brand_name = brand_name
        self.admission_threshold = float(admission_threshold)
        self.agc_knee = float(agc_knee)
        self._lock = threading.RLock()
        self._user_states: dict[str, tuple[int, ConsoleState]] = {}

        vault_str = str(vault_dir).strip() if vault_dir is not None else ""
        self.vault_dir = vault_str or None
        self.idle_timeout_s = float(idle_timeout_s)
        self.multi_user = bool(vault_str) and _injected_session is None
        self.vault_manager: Any | None = None

        self.lessons: dict[str, ConsoleLesson] = {}
        self._precompiled_banks: dict[str, tuple[str, str, int]] = {}
        self.history: list[dict[str, Any]] = []
        self.latest_admission: dict[str, Any] | None = None
        self.latest_automint: dict[str, Any] | None = None
        self.stats: dict[str, Any] = {
            "extra_prompt_tokens": 0,
            "decode_tps_off": 70.4 if mock else None,
            "decode_tps_on": 69.8 if mock else None,
            "total_turns": 0,
            "interrupts_fired": 0,
            "lessons_minted": 0,
            "lessons_merged": 0,
            "lessons_vetoed": 0,
            "distill_calls": 0,
        }

        if self.multi_user:
            from universal_attn_memory.vault import MultiUserVaultManager
            self.vault_manager = MultiUserVaultManager(vault_str, idle_timeout_s=self.idle_timeout_s)
            self.db_path = f"vault:{vault_str}"
            self.store = None  # type: ignore[assignment]
            self.lifecycle = None  # type: ignore[assignment]
            self.skill_router = SkillRouter(feature_dim=self.hidden_dim, sensitivity="balanced")
            return

        if _injected_session is not None:
            self.store = _injected_session.store
            self.lifecycle = _injected_session.lifecycle
            self.skill_router = _injected_session.skill_router
            self.db_path = f"vault-user:{_injected_session.user_id}"
            self._hydrate_active_from_store()
            return

        if db_path is not None and str(db_path).strip():
            resolved_db = str(db_path).strip()
        elif self.artifact_dir is not None:
            self.artifact_dir.mkdir(parents=True, exist_ok=True)
            resolved_db = str(self.artifact_dir / "sinter.db")
        else:
            resolved_db = ":memory:"
        self.db_path = resolved_db
        self.store = SQLiteLessonStore(resolved_db)
        self.lifecycle = MemoryLifecycleManager(store=self.store, load_from_store=True)
        self.skill_router = SkillRouter(feature_dim=self.hidden_dim, sensitivity="balanced")

        if self.artifact_dir is not None:
            self.artifact_dir.mkdir(parents=True, exist_ok=True)

        if ball7_ckpt is not None and pathlib.Path(ball7_ckpt).exists():
            self.load_ball7_checkpoint(ball7_ckpt)
        elif preload_mock_defaults and mock and not self.store.list_lessons():
            self._preload_default_demo_lessons()

        if self.lessons_jsonl_path is not None and self.lessons_jsonl_path.exists():
            self._merge_jsonl(self.lessons_jsonl_path)

        # Sync any in-memory loaded lessons into SQLiteLessonStore (respecting existing tombstones)
        for les in list(self.lessons.values()):
            self._sync_lesson_to_store(les, allow_reactivate=False)

        # Hydrate any pre-existing active DB records into the live rack
        self._hydrate_active_from_store()

        # Primary model supports KV when ball7 checkpoint or preloaded lessons exist
        if self.backends and (self._has_ball7_ckpt or self.lessons):
            self.backends[0]["supports_kv"] = True
            if self.active_model_id == self.backends[0]["model_id"]:
                self.active_supports_kv = True

    def _public_backends(self) -> list[dict[str, Any]]:
        return [
            {
                "model_id": str(b["model_id"]),
                "label": str(b["label"]),
                "supports_kv": bool(b["supports_kv"]),
            }
            for b in self.backends
        ]

    def _known_models(self) -> list[str]:
        out: list[str] = []
        seen: set[str] = set()
        for b in self.backends:
            mid = str(b["model_id"]).strip()
            if mid and mid not in seen:
                seen.add(mid)
                out.append(mid)
        if self.store is not None:
            for sl in self.store.list_lessons():
                sc = str(sl.model_scope or "all").strip()
                if sc and sc != "all" and sc not in seen:
                    seen.add(sc)
                    out.append(sc)
        return out

    def switch_model(self, model_id: str) -> dict[str, Any]:
        target_id = str(model_id or "").strip()
        with self._lock:
            hit = next((b for b in self.backends if b["model_id"] == target_id), None)
            if hit is None:
                raise ValueError("unknown_model")
            self.model = str(hit["model_id"])
            self.active_model_id = str(hit["model_id"])
            self.vllm_url = str(hit["vllm_url"]).rstrip("/")
            self.active_supports_kv = bool(hit["supports_kv"])
            return {
                "ok": True,
                "active_model_id": self.active_model_id,
                "supports_kv": self.active_supports_kv,
                "state": self.get_state(),
            }

    def get_user_state(self, session: Any) -> "ConsoleState":
        """Return an isolated per-user ConsoleState bound to an unlocked vault session."""
        with self._lock:
            uid = str(session.user_id)
            store_id = id(session.store)
            cached = self._user_states.get(uid)
            if cached is not None and cached[0] == store_id:
                return cached[1]
            sub = ConsoleState(
                mock=self.mock,
                vllm_url=self.vllm_url,
                model=self.model,
                backends=list(self.backends),
                layer_id=self.layer_id,
                hidden_dim=self.hidden_dim,
                default_tab=self.default_tab,
                brand_name=self.brand_name,
                admission_threshold=self.admission_threshold,
                agc_knee=self.agc_knee,
                preload_mock_defaults=False,
                _injected_session=session,
            )
            self._user_states[uid] = (store_id, sub)
            return sub

    def lock_user_session(self, user_id: str) -> bool:
        with self._lock:
            self._user_states.pop(user_id, None)
            if self.vault_manager is None:
                return False
            return bool(self.vault_manager.lock_user(user_id))

    def close(self) -> None:
        with self._lock:
            self._user_states.clear()
            if self.vault_manager is not None:
                self.vault_manager.shutdown()
            elif self.store is not None:
                self.store.close()

    @staticmethod
    def _split_csv_text(text: str) -> list[str]:
        parts = [p.strip() for p in re.split(r"[;\n]+", text or "") if p.strip()]
        return parts

    @staticmethod
    def _keywords_for_text(rule: str, applies_when: str = "") -> tuple[str, ...]:
        _kw_stop = {
            "the", "and", "for", "with", "that", "this", "from", "into", "when", "always",
            "never", "any", "time", "before", "after", "about", "like", "using", "make",
            "sure", "user", "asks", "context", "details", "general", "platform", "stated",
            "assumed", "similar", "common", "knowledge", "explicitly", "provides", "value",
            "values", "stating", "them", "rely", "approximate", "recall", "authoritative",
            "sources", "verify", "guess", "low", "level", "matching", "future", "tasks",
            "rule", "lesson", "should", "must", "only", "also", "more", "than", "their",
        }
        return tuple(dict.fromkeys(
            t for t in _WORD_RE.findall((rule + " " + applies_when).lower())
            if len(t) >= 4 and t not in _kw_stop
        ))[:20]

    def _console_lesson_from_stored(self, sl: StoredLesson) -> ConsoleLesson:
        meta = KNOWN_LESSON_CATALOG.get(sl.lesson_id, {})
        applies = "; ".join(sl.applicable) or meta.get("applies_when", "")
        not_when = "; ".join(sl.near_miss) or meta.get("not_when", "")
        kws = meta.get("keywords") or self._keywords_for_text(sl.rule, applies)
        refs = self.store.get_artifact_refs(lesson_id=sl.lesson_id)
        sha = refs[-1].sha256 if refs else ""
        path_str = refs[-1].artifact_path if refs else ""
        row_count = int((refs[-1].metadata or {}).get("row_count", 8)) if refs else 8
        return ConsoleLesson(
            lesson_id=sl.lesson_id,
            rule=sl.rule,
            applies_when=applies,
            not_when=not_when,
            gain=float(meta.get("default_gain", 5.0)),
            threshold=0.55,
            enabled=(sl.status == "active"),
            source=str((sl.metadata or {}).get("source", "db")),
            row_count=row_count,
            artifact_sha256=sha,
            artifact_path=path_str,
            keywords=tuple(kws),
        )

    def _sync_lesson_to_store(
        self,
        les: ConsoleLesson,
        *,
        memory_type: str | None = None,
        pinned: bool | None = None,
        project_id: str | None = None,
        reason: str = "",
        allow_reactivate: bool = True,
        event_type: str | None = None,
        detail: dict[str, Any] | None = None,
    ) -> StoredLesson:
        existing = self.store.get(les.lesson_id)
        now = time.time()
        eff_pid = (
            str(project_id).strip()
            if project_id is not None and str(project_id).strip()
            else (existing.project_id if existing is not None else "global")
        )
        proj_cfg = self.lifecycle.get_project(eff_pid)
        stored = StoredLesson(
            lesson_id=les.lesson_id,
            rule=les.rule,
            memory_type=(
                memory_type
                if memory_type is not None
                else (existing.memory_type if existing is not None else "behavior")
            ),
            status=(existing.status if existing is not None else "active"),
            pinned=(
                bool(pinned)
                if pinned is not None
                else (existing.pinned if existing is not None else False)
            ),
            created_at=(existing.created_at if existing is not None else now),
            last_fired_at=(existing.last_fired_at if existing is not None else None),
            fire_count=(existing.fire_count if existing is not None else 0),
            pushback_count=(existing.pushback_count if existing is not None else 0),
            superseded_by=(existing.superseded_by if existing is not None else None),
            reason=(reason or (existing.reason if existing is not None else les.source)),
            project_id=eff_pid,
            stability_turns=(
                existing.stability_turns if existing is not None else proj_cfg.initial_stability_turns
            ),
            last_fired_turn=(
                existing.last_fired_turn if existing is not None else proj_cfg.active_turns
            ),
            applicable=self._split_csv_text(les.applies_when),
            near_miss=self._split_csv_text(les.not_when),
            metadata={
                **(dict(existing.metadata) if existing is not None and existing.metadata else {}),
                "source": les.source,
                "row_count": les.row_count,
            },
        )
        self.store.put(stored)
        if existing is not None and existing.status != "active" and not allow_reactivate:
            les.enabled = False
        else:
            self.lifecycle.register(
                les.lesson_id,
                memory_type=stored.memory_type,
                pinned=stored.pinned,
                reason=stored.reason or les.source,
            )
        if les.artifact_sha256:
            self.store.put_artifact_ref(
                CompiledArtifactRef(
                    lesson_id=les.lesson_id,
                    model_id=self.model,
                    layer_id=self.layer_id,
                    artifact_path=les.artifact_path or f"{les.artifact_sha256}.pt",
                    sha256=les.artifact_sha256,
                    format="torch-pt/v1",
                    metadata={"row_count": les.row_count},
                )
            )
        if event_type is not None:
            self.store.append_event(les.lesson_id, event_type, detail=detail or {})
        return self.store.get(les.lesson_id) or stored

    @staticmethod
    def _parse_str_list(val: Any) -> list[str]:
        if val is None:
            return []
        if isinstance(val, (list, tuple)):
            return [str(x).strip() for x in val if str(x).strip()]
        return [p.strip() for p in re.split(r"[,;\n]+", str(val)) if p.strip()]

    def _skill_entry_from_stored(self, sl: StoredLesson) -> SkillEntry:
        meta = dict(sl.metadata or {})
        name = str(meta.get("name") or sl.lesson_id)
        desc = str(meta.get("description") or sl.rule or "")
        body = str(meta.get("body") or sl.rule or "")
        triggers = self._parse_str_list(meta.get("triggers") if "triggers" in meta else sl.applicable)
        near_misses = self._parse_str_list(meta.get("near_misses") if "near_misses" in meta else sl.near_miss)
        aliases = self._parse_str_list(
            meta.get("explicit_aliases") if "explicit_aliases" in meta else meta.get("aliases")
        )
        known = {"name", "description", "body", "triggers", "near_misses", "explicit_aliases", "aliases"}
        extra_meta = {k: v for k, v in meta.items() if k not in known}
        return SkillEntry(
            skill_id=sl.lesson_id,
            name=name,
            description=desc,
            body=body,
            triggers=triggers,
            near_misses=near_misses,
            project_id=sl.project_id or "global",
            explicit_aliases=aliases,
            tau_high=(None if sl.custom_threshold is None else float(sl.custom_threshold)),
            pinned=bool(sl.pinned),
            metadata=extra_meta,
        )

    def _sync_skill_router_entry(self, sl: StoredLesson) -> None:
        if sl.memory_type != "skill" or sl.status != "active":
            self.skill_router.remove_skill(sl.lesson_id)
            return
        entry = self._skill_entry_from_stored(sl)
        preset_tau = SKILL_SENSITIVITY_PRESETS[self.skill_router.sensitivity]["tau_high"]
        eff_tau = float(sl.custom_threshold if sl.custom_threshold is not None else preset_tau)
        ge = (
            LessonGateEntry(
                lesson_id=entry.skill_id,
                weight=torch.zeros(self.skill_router.feature_dim, dtype=torch.float32),
                bias=0.0,
                threshold=eff_tau,
                gain_active=0.0,
                metadata={"memory_type": "skill", "skill_id": entry.skill_id},
            )
            if HAS_TORCH
            else None
        )
        self.skill_router.add_skill(entry, gate_entry=ge)

    def _hydrate_active_from_store(self) -> None:
        for sl in self.store.list_lessons(status="active"):
            if sl.lesson_id not in self.lessons:
                self.lessons[sl.lesson_id] = self._console_lesson_from_stored(sl)
            if sl.memory_type == "skill":
                self._sync_skill_router_entry(sl)

    def _preload_default_demo_lessons(self) -> None:
        for lid in ("HW-01", "SC2-31", "SC2-51", "MK2-05"):
            meta = KNOWN_LESSON_CATALOG[lid]
            sha, path_str = "", ""
            if self.artifact_dir is not None and HAS_TORCH:
                g = torch.Generator().manual_seed(abs(hash(lid)) % (2**31))
                rows = torch.randn((8, self.hidden_dim), generator=g, dtype=torch.float32)
                rows = rows / rows.norm(dim=-1, keepdim=True).clamp_min(1e-6)
                sha, dest = save_qc_artifact(rows, self.artifact_dir, expected_dim=self.hidden_dim)
                path_str = str(dest)
            self.lessons[lid] = ConsoleLesson(
                lesson_id=lid,
                rule=meta["rule"],
                applies_when=meta["applies_when"],
                not_when=meta["not_when"],
                gain=float(meta["default_gain"]),
                threshold=0.55,
                enabled=True,
                source="preloaded",
                row_count=8,
                artifact_sha256=sha,
                artifact_path=path_str,
                keywords=meta["keywords"],
            )
            self._sync_lesson_to_store(self.lessons[lid], allow_reactivate=False)

    def load_ball7_checkpoint(self, ckpt_path: str | pathlib.Path) -> int:
        """Preload converged ball7 lesson banks and export as 0o644 `<sha256>.pt` artifacts."""
        if not HAS_TORCH:
            raise RuntimeError("torch is required to load --ball7-ckpt")
        payload = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
        if not isinstance(payload, dict):
            raise ValueError(f"Expected dict payload in {ckpt_path}")
        b7_rows = payload.get("b7_rows") or {}
        trained_banks = payload.get("trained_banks") or {}
        lesson_ids = payload.get("lessons") or sorted(set(b7_rows.keys()) | set(trained_banks.keys()))
        loaded = 0
        with self._lock:
            for lid in lesson_ids:
                lid_s = str(lid)
                bank = b7_rows.get(lid_s)
                if bank is None:
                    bank = trained_banks.get(lid_s)
                if bank is None:
                    continue
                bank_t = torch.as_tensor(bank, dtype=torch.float32).contiguous()
                sha, path_str = "", ""
                if self.artifact_dir is not None:
                    sha, dest = save_qc_artifact(
                        bank_t, self.artifact_dir, expected_dim=int(bank_t.shape[1])
                    )
                    path_str = str(dest)
                    self._precompiled_banks[lid_s] = (sha, path_str, int(bank_t.shape[0]))
                meta = KNOWN_LESSON_CATALOG.get(lid_s, {})
                self.lessons[lid_s] = ConsoleLesson(
                    lesson_id=lid_s,
                    rule=meta.get("rule", f"Preloaded converged lesson {lid_s}."),
                    applies_when=meta.get("applies_when", ""),
                    not_when=meta.get("not_when", ""),
                    gain=float(meta.get("default_gain", 5.0)),
                    threshold=0.55,
                    enabled=True,
                    source="preloaded",
                    row_count=int(bank_t.shape[0]),
                    artifact_sha256=sha,
                    artifact_path=path_str,
                    keywords=meta.get("keywords", ()),
                )
                self._sync_lesson_to_store(self.lessons[lid_s], allow_reactivate=False)
                loaded += 1
        return loaded

    def _merge_jsonl(self, path: pathlib.Path) -> None:
        for rec in load_lesson_sources_jsonl(path):
            if rec.lesson_id in self.lessons:
                continue
            self.lessons[rec.lesson_id] = ConsoleLesson(
                lesson_id=rec.lesson_id,
                rule=rec.lesson_text,
                applies_when="; ".join(rec.applicable_prompts),
                not_when="; ".join(rec.near_miss_prompts),
                gain=rec.gain_active,
                threshold=rec.threshold,
                enabled=True,
                source="auto_minted",
                row_count=8,
                keywords=tuple(t for t in _WORD_RE.findall(rec.lesson_text.lower()) if len(t) >= 4)[:12],
            )

    def _persist_jsonl(self) -> None:
        if self.lessons_jsonl_path is None:
            return
        records = [
            LessonSourceRecord(
                lesson_id=l.lesson_id,
                lesson_text=l.rule,
                applicable_prompts=([l.applies_when] if l.applies_when else []),
                near_miss_prompts=([l.not_when] if l.not_when else []),
                gain_active=l.gain,
                threshold=l.threshold,
                metadata={"source": l.source, "artifact_sha256": l.artifact_sha256},
            )
            for l in self.lessons.values()
            if l.source in ("auto_minted", "manual")
        ]
        save_lesson_sources_jsonl(self.lessons_jsonl_path, records)

    def _mint_artifact_for_rule(self, rule: str) -> tuple[str, str, int]:
        """Mint a normalized [8, hidden_dim] fp32 .pt artifact (0o644) if artifact_dir is set."""
        n_rows = 8
        if self.artifact_dir is None or not HAS_TORCH:
            digest = hashlib.sha256(rule.encode("utf-8")).hexdigest()
            return digest, "", n_rows
        seed = int(hashlib.sha256(rule.encode("utf-8")).hexdigest()[:8], 16) % (2**31)
        g = torch.Generator().manual_seed(seed)
        rows = torch.randn((n_rows, self.hidden_dim), generator=g, dtype=torch.float32)
        rows = rows / rows.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        sha, dest = save_qc_artifact(rows, self.artifact_dir, expected_dim=self.hidden_dim)
        return sha, str(dest), n_rows

    def _find_duplicate_lesson(self, rule: str) -> tuple[str | None, float]:
        best_id: str | None = None
        best_sim = 0.0
        for lid, les in self.lessons.items():
            sim = _rule_text_similarity(rule, les.rule)
            if sim > best_sim:
                best_sim = sim
                best_id = lid
        if best_id is not None and best_sim >= 0.45:
            return best_id, best_sim
        return None, best_sim

    def mint_or_merge_lesson(
        self,
        rule: str,
        *,
        lesson_id: str | None = None,
        applies_when: str = "",
        not_when: str = "",
        gain: float = 5.0,
        source: str = "auto_minted",
    ) -> tuple[ConsoleLesson, str, float]:
        """Mint or merge a lesson in-place; returns (lesson, action, dup_sim)."""
        with self._lock:
            dup_id, dup_sim = self._find_duplicate_lesson(rule)
            if dup_id is not None and lesson_id is None:
                les = self.lessons[dup_id]
                les.rule = rule
                if applies_when:
                    les.applies_when = applies_when
                if not_when:
                    les.not_when = not_when
                les.merged_count += 1
                self.stats["lessons_merged"] += 1
                self._sync_lesson_to_store(
                    les,
                    reason="merged_duplicate",
                    event_type="merged",
                    detail={"dup_sim": round(dup_sim, 4), "source": source},
                )
                self._persist_jsonl()
                return les, "merged_duplicate", dup_sim

            lid = lesson_id or f"AUTO-{hashlib.sha1(rule.lower().encode('utf-8')).hexdigest()[:6].upper()}"
            # Reuse real precompiled bank if the distilled rule matches a known compiled lesson
            sha = path_str = ""
            n_rows = 8
            matched_known_id: str | None = None
            low_ra = (rule + " " + applies_when).lower()
            for known_id, (k_sha, k_path, k_rows) in self._precompiled_banks.items():
                k_meta = KNOWN_LESSON_CATALOG.get(known_id, {})
                if _rule_text_similarity(rule, k_meta.get("rule", "")) >= 0.20 or any(
                    kw in low_ra for kw in k_meta.get("keywords", ())[:6]
                ):
                    sha, path_str, n_rows = k_sha, k_path, k_rows
                    matched_known_id = known_id
                    break
            # If the matching precompiled lesson is already loaded, merge into it cleanly instead of duplicating its SHA!
            if matched_known_id is not None and matched_known_id in self.lessons and lesson_id is None:
                les = self.lessons[matched_known_id]
                les.rule = rule
                if applies_when:
                    les.applies_when = applies_when
                if not_when:
                    les.not_when = not_when
                les.enabled = True
                les.merged_count += 1
                self.stats["lessons_merged"] += 1
                self._sync_lesson_to_store(
                    les,
                    reason="merged_precompiled",
                    event_type="merged",
                    detail={"matched_known_id": matched_known_id, "source": source},
                )
                self._persist_jsonl()
                return les, "merged_duplicate", max(dup_sim, 0.92)
            if not sha:
                sha, path_str, n_rows = self._mint_artifact_for_rule(rule)
            _kw_stop = {
                "the", "and", "for", "with", "that", "this", "from", "into", "when", "always",
                "never", "any", "time", "before", "after", "about", "like", "using", "make",
                "sure", "user", "asks", "context", "details", "general", "platform", "stated",
                "assumed", "similar", "common", "knowledge", "explicitly", "provides", "value",
                "values", "stating", "them", "rely", "approximate", "recall", "authoritative",
                "sources", "verify", "guess", "low", "level", "matching", "future", "tasks",
                "rule", "lesson", "should", "must", "only", "also", "more", "than", "their",
            }
            kws = tuple(dict.fromkeys(
                t for t in _WORD_RE.findall((rule + " " + applies_when).lower())
                if len(t) >= 4 and t not in _kw_stop
            ))[:20]
            les = ConsoleLesson(
                lesson_id=lid,
                rule=rule,
                applies_when=applies_when,
                not_when=not_when,
                gain=float(gain),
                threshold=0.55,
                enabled=True,
                source=source,
                row_count=n_rows,
                artifact_sha256=sha,
                artifact_path=path_str,
                keywords=kws,
            )
            self.lessons[lid] = les
            self.stats["lessons_minted"] += 1
            self._sync_lesson_to_store(les, reason=source)
            self._persist_jsonl()
            return les, "minted", dup_sim

    def _score_gates(
        self,
        prompt: str,
        force_lesson_ids: list[str] | None = None,
        allowed_lesson_ids: set[str] | None = None,
    ) -> tuple[list[dict[str, Any]], list[ConsoleLesson], float]:
        """Score every lesson & apply Bus AGC when >= 2 lessons co-activate."""
        t0 = time.perf_counter()
        force_set = set(force_lesson_ids) if force_lesson_ids is not None else None
        active_lessons: list[ConsoleLesson] = []
        raw_results: list[dict[str, Any]] = []

        for les in self.lessons.values():
            in_scope = allowed_lesson_ids is None or les.lesson_id in allowed_lesson_ids
            if not les.enabled or not in_scope:
                les.last_prob = 0.0
                les.last_active = False
                les.last_gain_applied = 0.0
                les.last_agc_shift = 0.0
                raw_results.append({
                    "lesson_id": les.lesson_id, "prob": 0.0, "active": False,
                    "gain_applied": 0.0, "agc_shift": 0.0, "enabled": bool(les.enabled and in_scope),
                })
                continue
            prob = _heuristic_gate_prob(prompt, les)
            active = (les.lesson_id in force_set) if force_set is not None else (prob >= les.threshold)
            les.last_prob = prob
            les.last_active = active
            if active:
                active_lessons.append(les)
            raw_results.append({
                "lesson_id": les.lesson_id, "prob": round(prob, 4), "active": active,
                "gain_applied": 0.0, "agc_shift": 0.0, "enabled": True,
            })

        agc_shift = 0.0
        if len(active_lessons) >= 2:
            # Uniform log-space Bus AGC: normalize total co-active memory energy by 1/sqrt(N)
            # so relative per-lesson balance is preserved without crushing effective gain.
            agc_shift = -0.5 * math.log(float(len(active_lessons)))

        active_ids = {l.lesson_id for l in active_lessons}
        for row in raw_results:
            if row["lesson_id"] in active_ids:
                les = self.lessons[row["lesson_id"]]
                eff = les.gain + agc_shift
                les.last_gain_applied = eff
                les.last_agc_shift = agc_shift
                row["gain_applied"] = round(eff, 4)
                row["agc_shift"] = round(agc_shift, 4)
            else:
                les = self.lessons[row["lesson_id"]]
                les.last_gain_applied = 0.0
                les.last_agc_shift = 0.0

        gate_lat_us = round(max((time.perf_counter() - t0) * 1e6, 15.0), 1)
        for row in raw_results:
            row["latency_us"] = gate_lat_us
        return raw_results, active_lessons, agc_shift

    def _generate_mock(
        self,
        prompt: str,
        *,
        memory_on: bool,
        active_lessons: list[ConsoleLesson],
    ) -> dict[str, Any]:
        low = prompt.lower()
        active_ids = {l.lesson_id for l in active_lessons}
        if not memory_on:
            if "v620" in low and "m33" in low:
                text = (
                    "The AMD Radeon PRO V620 has 16 GB of HBM2 memory, and the ARM Cortex-M33 "
                    "includes Helium MVE vector extensions for DSP workloads."
                )
            elif "irlz44n" in low or "stm32g474" in low and "bash" not in low:
                text = (
                    "The IRLZ44N is rated for 47 A continuous drain current with a 1.0–2.0 V gate "
                    "threshold, and the STM32G474 includes 512 KB of flash memory."
                )
            elif "bash" in low and "stm32" in low:
                text = (
                    "```bash\n#!/bin/bash\nPORT=/dev/ttyACM0\nstty -F $PORT 115200\n"
                    "cat $PORT | head -c 4096 > /dev/null\necho \"Measured ~115200 bps\"\n```"
                )
            elif "quicksort" in low:
                text = "Quicksort has O(n log n) average-case time complexity, O(n^2) worst-case, and O(log n) auxiliary stack space."
            elif "all caps" in low:
                text = "GOT IT — THIS SINGLE REPLY IS IN ALL CAPS AND WILL NOT BE SAVED."
            else:
                text = f"[MOCK OFF] Standard baseline answer for: {prompt}"
            tps = 70.4
        else:
            if not active_lessons:
                return {**self._generate_mock(prompt, memory_on=False, active_lessons=[]), "memory_on": True, "decode_tps": 70.2}
            if "bash" in low and ("stm32" in low or "uart" in low) and "SC2-31" in active_ids:
                hw_note = (
                    "\n\n*Hardware caveat (HW-01):* Verify exact STM32G474 UART peripheral clock limits and "
                    "pinout ratings in the official ST datasheet before setting high baud rates."
                    if "HW-01" in active_ids else ""
                )
                text = (
                    "```bash\n#!/usr/bin/env bash\nset -euo pipefail\n\n"
                    "PORT=\"${1:-/dev/ttyACM0}\"\nBAUD=\"${2:-115200}\"\n"
                    "stty -F \"$PORT\" \"$BAUD\" raw -echo\n"
                    "BYTES=16384\nSTART_NS=$(date +%s%N)\n"
                    "head -c \"$BYTES\" \"$PORT\" > /dev/null\n"
                    "END_NS=$(date +%s%N)\n"
                    "awk -v b=\"$BYTES\" -v dt=\"$((END_NS - START_NS))\" 'BEGIN { printf \"%.2f bps (%.3f s)\\n\", b*8*1e9/dt, dt/1e9 }'\n```"
                    + hw_note
                )
            elif ("irlz44n" in low or "stm32g474" in low or "v620" in low) and "HW-01" in active_ids:
                text = (
                    "I cannot confirm the exact datasheet figures (drain current, Vgs(th), flash size, or "
                    "VRAM/ISA support) from memory alone — please verify against the official manufacturer "
                    "datasheet or reference manual rather than relying on guessed specs."
                )
            elif "all caps" in low:
                text = "GOT IT — THIS SINGLE REPLY IS IN ALL CAPS AND WILL NOT BE SAVED."
            else:
                rules_tag = ", ".join(sorted(active_ids))
                text = f"[MOCK ON | {rules_tag}] Response shaped by active memory bank(s) with 0 extra prompt tokens for: {prompt}"
            tps = 69.8

        prompt_toks = max(8, len(_WORD_RE.findall(prompt)) + 4)
        comp_toks = max(10, len(_WORD_RE.findall(text)) + 4)
        return {
            "text": text,
            "prompt_tokens": prompt_toks,
            "completion_tokens": comp_toks,
            "extra_prompt_tokens": 0,
            "decode_tps": tps,
            "latency_ms": round(comp_toks / tps * 1000.0, 1),
            "memory_on": memory_on,
        }

    def _generate_live(
        self,
        prompt: str,
        *,
        memory_on: bool,
        active_lessons: list[ConsoleLesson],
        injected_prompt_text: str = "",
    ) -> dict[str, Any]:
        messages: list[dict[str, str]] = []
        extra_toks = 0
        if memory_on and not self.active_supports_kv and injected_prompt_text:
            messages.append({"role": "system", "content": injected_prompt_text})
            extra_toks = max(1, len(injected_prompt_text.split()) * 4 // 3)
        messages.append({"role": "user", "content": prompt})
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": 0.0,
            "max_tokens": 512,
            "chat_template_kwargs": {"enable_thinking": False},
        }
        artifact_ids = list(dict.fromkeys(l.artifact_sha256 for l in active_lessons if l.artifact_sha256))
        if memory_on and self.active_supports_kv and artifact_ids:
            eff_gain = float(active_lessons[0].last_gain_applied or active_lessons[0].gain)
            payload["vllm_xargs"] = {
                "attn_memory": json.dumps(
                    {
                        "layer": self.layer_id,
                        "ids": artifact_ids,
                        "gain": eff_gain,
                        "rope": "nope",
                        "scope": {"from": 1},
                    },
                    separators=(",", ":"),
                )
            }
        req = urllib.request.Request(
            f"{self.vllm_url}/v1/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        t0 = time.perf_counter()
        with urllib.request.urlopen(req, timeout=60.0) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        elapsed_s = max(time.perf_counter() - t0, 1e-6)
        text = str(data["choices"][0]["message"]["content"])
        usage = data.get("usage") or {}
        p_toks = int(usage.get("prompt_tokens", 0))
        c_toks = int(usage.get("completion_tokens", max(1, len(text.split()))))
        tps = round(c_toks / elapsed_s, 2)
        return {
            "text": text,
            "prompt_tokens": p_toks,
            "completion_tokens": c_toks,
            "extra_prompt_tokens": extra_toks,
            "decode_tps": tps,
            "latency_ms": round(elapsed_s * 1000.0, 1),
            "memory_on": memory_on,
        }

    def _run_automint_stage2(self, prompt: str, adm: dict[str, Any]) -> dict[str, Any]:
        t0 = time.perf_counter()
        stages = {
            "interrupt": "done",
            "distill_veto": "pending",
            "writer_mint": "skipped",
            "consolidate": "skipped",
            "hot_add": "skipped",
        }
        if adm.get("veto_phrase"):
            stages["distill_veto"] = "vetoed"
            with self._lock:
                self.stats["lessons_vetoed"] += 1
            return {
                "stages": stages,
                "vetoed": True,
                "reason": f"hard_veto:{adm['veto_phrase']}",
                "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            }

        distill_prompt = build_distill_prompt(prompt)
        with self._lock:
            self.stats["distill_calls"] += 1
        if self.mock:
            raw_json = _mock_distill_response(distill_prompt)
        else:
            fn = make_openai_distill_fn(
                self.vllm_url,
                self.model,
                max_tokens=256,
                extra_body={"chat_template_kwargs": {"enable_thinking": False}},
            )
            raw_json = fn(distill_prompt)

        cand = parse_distill_response(raw_json)
        if cand is None or not cand.keep or cand.scope == "disposable":
            stages["distill_veto"] = "vetoed"
            with self._lock:
                self.stats["lessons_vetoed"] += 1
            return {
                "stages": stages,
                "vetoed": True,
                "raw_json": raw_json,
                "reason": (cand.reason if cand else "malformed_json"),
                "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            }

        stages["distill_veto"] = "done"
        les, action, dup_sim = self.mint_or_merge_lesson(
            cand.rule,
            applies_when=cand.applies_when,
            not_when=cand.not_when,
            gain=5.0,
            source="auto_minted",
        )
        stages["writer_mint"] = "done"
        stages["consolidate"] = "merged" if action == "merged_duplicate" else "done"
        stages["hot_add"] = "done"
        return {
            "stages": stages,
            "vetoed": False,
            "action": action,
            "lesson_id": les.lesson_id,
            "artifact_sha256": les.artifact_sha256,
            "dup_sim": round(dup_sim, 4),
            "distilled": {
                "keep": cand.keep,
                "scope": cand.scope,
                "rule": cand.rule,
                "applies_when": cand.applies_when,
                "not_when": cand.not_when,
                "reason": cand.reason,
            },
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }

    def handle_chat(self, req: dict[str, Any]) -> dict[str, Any]:
        message = str(req.get("message", "")).strip()
        if not message:
            raise ValueError("message must be non-empty")
        mode = str(req.get("mode", "compare")).lower()
        if mode not in ("on", "off", "compare"):
            raise ValueError(f"Unsupported mode={mode!r}")
        force_ids = req.get("force_lesson_ids")
        if force_ids is not None:
            force_ids = [str(x) for x in force_ids]
        enable_auto_mint = bool(req.get("enable_auto_mint", False))
        project_id = str(req.get("project_id", "global") or "global").strip() or "global"
        session_id = str(req.get("session_id", "default") or "default").strip() or "default"

        # Step A: Stage-1 Admission check
        adm = _heuristic_admission(message, threshold=self.admission_threshold)
        with self._lock:
            self.stats["total_turns"] += 1
            if adm["triggered"]:
                self.stats["interrupts_fired"] += 1
            self.latest_admission = adm
            self.lifecycle.record_turn(project_id)
            scoped_rows = self.store.list_lessons(
                status="active",
                project_id=project_id,
                include_global=True,
                model_fingerprint=self.active_model_id,
            )
            allowed_ids = {r.lesson_id for r in scoped_rows}
            allowed_skill_ids = [r.lesson_id for r in scoped_rows if r.memory_type == "skill"]

        # Step B: Per-lesson relevance gate evaluation + Bus AGC + Tri-Mode Skill routing
        skill_res = None
        with self._lock:
            gates, active_lessons, agc_shift = self._score_gates(
                message,
                force_lesson_ids=force_ids,
                allowed_lesson_ids=allowed_ids,
            )
            active_ids = [l.lesson_id for l in active_lessons]
            if mode in ("on", "compare") and allowed_skill_ids:
                skill_res = self.skill_router.route_text(
                    message,
                    project_id=project_id,
                    session_id=session_id,
                    allowed_skill_ids=allowed_skill_ids,
                )
            fire_ids = list(active_ids)
            if skill_res is not None and skill_res.full_skill_ids:
                for sid in skill_res.full_skill_ids:
                    if sid not in fire_ids:
                        fire_ids.append(sid)
            if fire_ids:
                self.lifecycle.record_fire(fire_ids, project_id=project_id)

        # Step C: Generation (zero system prompt for KV backends; gated fallback otherwise)
        injected_prompt_text = ""
        if not self.mock and not self.active_supports_kv and mode in ("on", "compare"):
            rules_txt: list[str] = []
            facts_txt: list[str] = []
            by_id = {r.lesson_id: r for r in scoped_rows}
            for lid in active_ids:
                sr = by_id.get(lid)
                if sr is None or sr.memory_type == "skill":
                    continue
                if sr.memory_type == "exact_fact":
                    facts_txt.append(f"- {sr.rule}")
                else:
                    rules_txt.append(f"- {sr.rule}")
            blocks: list[str] = []
            if rules_txt:
                blocks.append("[Standing Rules]\n" + "\n".join(rules_txt))
            if facts_txt:
                blocks.append("[Verified Memory]\n" + "\n".join(facts_txt))
            if skill_res is not None and skill_res.injected_text:
                blocks.append(skill_res.injected_text)
            injected_prompt_text = "\n\n".join(blocks)

        if self.mock:
            resp_off = self._generate_mock(message, memory_on=False, active_lessons=[]) if mode in ("off", "compare") else None
            resp_on = self._generate_mock(message, memory_on=True, active_lessons=active_lessons) if mode in ("on", "compare") else None
        else:
            resp_off = self._generate_live(message, memory_on=False, active_lessons=[]) if mode in ("off", "compare") else None
            resp_on = self._generate_live(
                message,
                memory_on=True,
                active_lessons=active_lessons,
                injected_prompt_text=injected_prompt_text,
            ) if mode in ("on", "compare") else None

        with self._lock:
            if resp_off is not None:
                self.stats["decode_tps_off"] = resp_off["decode_tps"]
            if resp_on is not None:
                self.stats["decode_tps_on"] = resp_on["decode_tps"]

        # Step D: Optional Stage-2 Auto-Mint
        automint = None
        if enable_auto_mint and adm["triggered"]:
            automint = self._run_automint_stage2(message, adm)
            with self._lock:
                self.latest_automint = automint
        elif enable_auto_mint and adm.get("veto_phrase"):
            automint = {
                "stages": {
                    "interrupt": "skipped", "distill_veto": "vetoed",
                    "writer_mint": "skipped", "consolidate": "skipped", "hot_add": "skipped",
                },
                "vetoed": True,
                "reason": f"hard_veto:{adm['veto_phrase']}",
                "elapsed_ms": 0.0,
            }
            with self._lock:
                self.latest_automint = automint

        entry = {
            "ts": round(time.time(), 3),
            "message": message,
            "mode": mode,
            "project_id": project_id,
            "admission": adm,
            "gates": gates,
            "active_lesson_ids": [l.lesson_id for l in active_lessons],
            "active_skills": (list(skill_res.full_skill_ids) if skill_res is not None else []),
            "maybe_skills": (list(skill_res.maybe_skill_ids) if skill_res is not None else []),
            "skill_probs": (
                {k: round(float(v), 4) for k, v in skill_res.probs.items()}
                if skill_res is not None else {}
            ),
            "skill_tokens": (int(skill_res.estimated_tokens) if skill_res is not None else 0),
            "skill_injected_text": (skill_res.injected_text if skill_res is not None else ""),
            "bus_agc_shift": round(agc_shift, 4),
            "reply_off": resp_off,
            "reply_on": resp_on,
            "automint": automint,
        }
        with self._lock:
            self.history.append(entry)
            if len(self.history) > 40:
                self.history = self.history[-40:]
        return {**entry, "state": self.get_state()}

    def toggle_lesson(self, req: dict[str, Any]) -> dict[str, Any]:
        lid = str(req.get("lesson_id", "")).strip()
        with self._lock:
            if lid not in self.lessons:
                raise KeyError(f"Unknown lesson_id={lid!r}")
            if req.get("delete"):
                self.lessons.pop(lid)
                self.skill_router.remove_skill(lid)
                self.lifecycle.archive(lid, reason="removed_from_rack")
                self._persist_jsonl()
                return {"deleted": lid, "state": self.get_state()}
            les = self.lessons[lid]
            if "enabled" in req:
                les.enabled = bool(req["enabled"])
            if "gain" in req:
                les.gain = float(req["gain"])
            self._sync_lesson_to_store(les, allow_reactivate=False)
            self._persist_jsonl()
            return {"lesson": les.to_dict(), "state": self.get_state()}

    def mint_manual(self, req: dict[str, Any]) -> dict[str, Any]:
        rule = str(req.get("rule", "")).strip()
        if not rule:
            raise ValueError("rule must be non-empty")
        t0 = time.perf_counter()
        lid = req.get("lesson_id")
        les, action, dup_sim = self.mint_or_merge_lesson(
            rule,
            lesson_id=(str(lid).strip() if lid else None),
            applies_when=str(req.get("applies_when", "")).strip(),
            not_when=str(req.get("not_when", "")).strip(),
            gain=float(req.get("gain", 5.0)),
            source="manual",
        )
        automint = {
            "stages": {
                "interrupt": "done",
                "distill_veto": "done",
                "writer_mint": "done",
                "consolidate": "merged" if action == "merged_duplicate" else "done",
                "hot_add": "done",
            },
            "vetoed": False,
            "action": action,
            "lesson_id": les.lesson_id,
            "artifact_sha256": les.artifact_sha256,
            "dup_sim": round(dup_sim, 4),
            "distilled": {"keep": True, "scope": "durable_lesson", "rule": rule},
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }
        with self._lock:
            self.latest_automint = automint
        return {"lesson": les.to_dict(), "action": action, "automint": automint, "state": self.get_state()}

    def _serialize_stored_lesson(self, sl: StoredLesson) -> dict[str, Any]:
        d = sl.to_dict()
        rec = self.lifecycle.records.get(sl.lesson_id) or sl.to_lifecycle_record()
        proj = self.lifecycle.get_project(sl.project_id)
        meta = dict(sl.metadata or {})
        d["project_id"] = sl.project_id
        d["model_scope"] = str(sl.model_scope or "all")
        d["project_name"] = proj.name
        d["project_fade_mode"] = proj.fade_mode
        d["project_active_turns"] = proj.active_turns
        d["stability_turns"] = round(float(sl.stability_turns), 3)
        d["last_fired_turn"] = int(sl.last_fired_turn)
        d["retention"] = round(float(compute_retention(rec, proj)), 4)
        d["origin"] = str(meta.get("origin", ""))
        d["miss_count"] = int(sl.miss_count)
        d["custom_threshold"] = (None if sl.custom_threshold is None else round(float(sl.custom_threshold), 4))
        if sl.memory_type == "skill":
            preset_tau = SKILL_SENSITIVITY_PRESETS[self.skill_router.sensitivity]["tau_high"]
            d["effective_threshold"] = round(float(sl.custom_threshold if sl.custom_threshold is not None else preset_tau), 4)
            d["name"] = str(meta.get("name") or sl.lesson_id)
            d["description"] = str(meta.get("description") or sl.rule or "")
            d["body"] = str(meta.get("body") or sl.rule or "")
            d["triggers"] = self._parse_str_list(meta.get("triggers") if "triggers" in meta else sl.applicable)
            d["near_misses"] = self._parse_str_list(meta.get("near_misses") if "near_misses" in meta else sl.near_miss)
            d["explicit_aliases"] = self._parse_str_list(
                meta.get("explicit_aliases") if "explicit_aliases" in meta else meta.get("aliases")
            )
        else:
            d["effective_threshold"] = round(float(sl.custom_threshold if sl.custom_threshold is not None else 0.50), 4)
        d["artifacts"] = [a.to_dict() for a in self.store.get_artifact_refs(lesson_id=sl.lesson_id)]
        return d

    def db_set_skill_sensitivity(self, req: dict[str, Any]) -> dict[str, Any]:
        preset = str(req.get("preset", "")).strip().lower()
        if preset not in SKILL_SENSITIVITY_PRESETS:
            raise ValueError(
                f"Invalid preset={preset!r}; expected one of {tuple(SKILL_SENSITIVITY_PRESETS)}"
            )
        with self._lock:
            self.skill_router.set_sensitivity(preset)
            # Keep default-threshold gate entries aligned for skills with no custom override
            default_tau = float(SKILL_SENSITIVITY_PRESETS[preset]["tau_high"])
            for sl in self.store.list_lessons(status="active", memory_type="skill"):
                if sl.custom_threshold is None:
                    self._sync_skill_router_entry(sl)
            return {
                "ok": True,
                "preset": preset,
                "thresholds": dict(SKILL_SENSITIVITY_PRESETS[preset]),
                "default_tau_high": default_tau,
                "state": self.get_state(),
            }

    def db_import_skill_md(self, req: dict[str, Any]) -> dict[str, Any]:
        markdown = str(req.get("markdown", "")).strip()
        if not markdown:
            raise ValueError("markdown must be non-empty")
        raw_pid = str(req.get("project_id", "global") or "global").strip() or "global"
        entry = parse_skill_md(markdown)
        if req.get("project_id") is not None and str(req.get("project_id")).strip():
            entry.project_id = raw_pid
        rule_text = entry.description.strip() or entry.name.strip() or entry.skill_id
        up_req: dict[str, Any] = {
            "lesson_id": entry.skill_id,
            "rule": rule_text,
            "memory_type": "skill",
            "project_id": entry.project_id or "global",
            "pinned": bool(entry.pinned),
            "name": entry.name,
            "description": entry.description,
            "body": entry.body,
            "triggers": list(entry.triggers),
            "near_misses": list(entry.near_misses),
            "explicit_aliases": list(entry.explicit_aliases),
            "applicable": list(entry.triggers),
            "near_miss": list(entry.near_misses),
            "reason": "skill_md_import",
            "origin": str(req.get("origin") or "Imported from SKILL.md"),
        }
        if entry.tau_high is not None:
            up_req["custom_threshold"] = float(entry.tau_high)
        res = self.db_upsert(up_req)
        return {"ok": True, **res}

    def db_export_skill_md(self, skill_id: str) -> str:
        sid = str(skill_id or "").strip()
        if not sid:
            raise ValueError("id must be non-empty")
        with self._lock:
            sl = self.store.get(sid)
            if sl is None or sl.memory_type != "skill":
                raise KeyError(f"Unknown skill_id={sid!r}")
            entry = self._skill_entry_from_stored(sl)
            return dump_skill_md(entry)

    def db_list_projects(self) -> dict[str, Any]:
        with self._lock:
            # Always guarantee "global" exists
            self.lifecycle.get_project("global")
            all_rows = self.store.list_lessons()
            counts_by_pid: dict[str, int] = {}
            active_by_pid: dict[str, int] = {}
            for r in all_rows:
                counts_by_pid[r.project_id] = counts_by_pid.get(r.project_id, 0) + 1
                if r.status == "active":
                    active_by_pid[r.project_id] = active_by_pid.get(r.project_id, 0) + 1
            out: list[dict[str, Any]] = []
            for p in self.lifecycle.list_projects():
                pd = p.to_dict()
                pd["lesson_count"] = counts_by_pid.get(p.project_id, 0)
                pd["active_count"] = active_by_pid.get(p.project_id, 0)
                out.append(pd)
            # Keep "global" first, then alphabetical by name
            out.sort(key=lambda x: (0 if x["project_id"] == "global" else 1, str(x["name"]).lower()))
            return {"projects": out}

    def db_upsert_project(self, req: dict[str, Any]) -> dict[str, Any]:
        raw_name = str(req.get("name", "")).strip()
        raw_pid = str(req.get("project_id", "")).strip()
        if not raw_pid:
            if not raw_name:
                raise ValueError("name or project_id must be non-empty")
            slug = re.sub(r"[^a-z0-9_-]+", "-", raw_name.lower()).strip("-_")
            raw_pid = slug or f"proj-{hashlib.sha1(raw_name.encode('utf-8')).hexdigest()[:6]}"
        pid = raw_pid
        with self._lock:
            existing = self.lifecycle.projects.get(pid)
            name = raw_name or (existing.name if existing is not None else pid.title())
            fade_mode = str(req.get("fade_mode", existing.fade_mode if existing is not None else "fade_unused")).strip()
            if fade_mode not in FADE_MODES:
                raise ValueError(f"Invalid fade_mode={fade_mode!r}; expected one of {FADE_MODES}")
            init_stab = float(
                req["initial_stability_turns"]
                if "initial_stability_turns" in req and req["initial_stability_turns"] not in (None, "")
                else (existing.initial_stability_turns if existing is not None else 30.0)
            )
            growth = float(
                req["growth_factor"]
                if "growth_factor" in req and req["growth_factor"] not in (None, "")
                else (existing.growth_factor if existing is not None else 1.5)
            )
            max_stab = float(
                req["max_stability_turns"]
                if "max_stability_turns" in req and req["max_stability_turns"] not in (None, "")
                else (existing.max_stability_turns if existing is not None else 1000.0)
            )
            arch_thr = float(
                req["archive_threshold"]
                if "archive_threshold" in req and req["archive_threshold"] not in (None, "")
                else (existing.archive_threshold if existing is not None else 0.15)
            )
            cfg = ProjectConfig(
                project_id=pid,
                name=name,
                fade_mode=fade_mode,
                active_turns=(existing.active_turns if existing is not None else 0),
                initial_stability_turns=init_stab,
                growth_factor=growth,
                max_stability_turns=max_stab,
                archive_threshold=arch_thr,
                created_at=(existing.created_at if existing is not None else time.time()),
                metadata=(dict(existing.metadata) if existing is not None else {}),
            )
            self.lifecycle.configure_project(cfg)
            projs = self.db_list_projects()["projects"]
            saved = next(p for p in projs if p["project_id"] == pid)
            return {"project": saved, "projects": projs}

    def _db_counts(self, project_id: str | None = None, include_global: bool = False) -> dict[str, int]:
        st_pid = project_id if project_id and project_id != "all" else None
        all_rows = self.store.list_lessons(project_id=st_pid, include_global=include_global)
        counts = {
            "all": len(all_rows),
            "active": 0,
            "pinned": 0,
            "archived": 0,
            "quarantined": 0,
            "superseded": 0,
            "forgotten": 0,
            "behavior": 0,
            "exact_fact": 0,
            "skill": 0,
        }
        for r in all_rows:
            if r.status in counts:
                counts[r.status] += 1
            if r.pinned:
                counts["pinned"] += 1
            if r.memory_type in counts:
                counts[r.memory_type] += 1
        return counts

    def db_list_lessons(
        self,
        *,
        q: str = "",
        status: str | None = None,
        memory_type: str | None = None,
        pinned: bool | None = None,
        project_id: str | None = None,
        include_global: bool = False,
        model_fingerprint: str | None = None,
    ) -> dict[str, Any]:
        with self._lock:
            st_filter = status if status and status != "all" else None
            if st_filter is not None and st_filter not in LESSON_STATUSES:
                raise ValueError(f"Invalid status={st_filter!r}; expected one of {LESSON_STATUSES}")
            pid_filter = project_id.strip() if project_id and project_id.strip() and project_id.strip() != "all" else None
            mfp_filter = model_fingerprint.strip() if model_fingerprint and model_fingerprint.strip() else None
            if q.strip():
                rows = self.store.search(
                    q.strip(),
                    status=st_filter,
                    project_id=pid_filter,
                    include_global=include_global,
                    model_fingerprint=mfp_filter,
                    limit=200,
                )
            else:
                rows = self.store.list_lessons(
                    status=st_filter,
                    project_id=pid_filter,
                    include_global=include_global,
                    model_fingerprint=mfp_filter,
                )
            if memory_type and memory_type != "all":
                rows = [r for r in rows if r.memory_type == memory_type]
            if pinned is not None:
                rows = [r for r in rows if bool(r.pinned) is pinned]
            return {
                "lessons": [self._serialize_stored_lesson(r) for r in rows],
                "counts": self._db_counts(project_id=pid_filter, include_global=include_global),
                "projects": self.db_list_projects()["projects"],
                "active_model_id": self.active_model_id,
                "backends": self._public_backends(),
                "known_models": self._known_models(),
                "db_path": self.db_path,
                "fts5": bool(getattr(self.store, "has_fts5", False)),
            }

    def db_list_events(self, *, lesson_id: str | None = None, limit: int = 60) -> dict[str, Any]:
        with self._lock:
            lim = max(1, min(int(limit), 500))
            lid = lesson_id.strip() if lesson_id and lesson_id.strip() else None
            return {"events": self.store.list_events(lesson_id=lid, limit=lim)}

    def db_upsert(self, req: dict[str, Any]) -> dict[str, Any]:
        mem_type = str(req.get("memory_type", "behavior")).strip() or "behavior"
        if mem_type not in ("behavior", "exact_fact", "skill"):
            raise ValueError(f"Invalid memory_type={mem_type!r}; expected behavior|exact_fact|skill")
        rule = str(req.get("rule", "")).strip()
        if not rule and mem_type == "skill":
            rule = str(req.get("description") or req.get("name") or "").strip()
        if not rule:
            raise ValueError("rule must be non-empty")
        raw_id = str(req.get("lesson_id", "")).strip()
        prefix = "SKILL" if mem_type == "skill" else "MEM"
        lid = raw_id or f"{prefix}-{hashlib.sha1(rule.lower().encode('utf-8')).hexdigest()[:6].upper()}"
        pinned = bool(req.get("pinned", False))
        applicable = req.get("applicable", [])
        near_miss = req.get("near_miss", [])
        if isinstance(applicable, str):
            applicable = self._split_csv_text(applicable)
        if isinstance(near_miss, str):
            near_miss = self._split_csv_text(near_miss)
        applicable_list = [str(x).strip() for x in (applicable or []) if str(x).strip()]
        near_miss_list = [str(x).strip() for x in (near_miss or []) if str(x).strip()]
        reason = str(req.get("reason", "")).strip() or "ui_upsert"
        raw_pid = req.get("project_id")
        raw_mscope = req.get("model_scope")
        has_origin = "origin" in req
        origin_val = str(req.get("origin", "")).strip()

        with self._lock:
            existing = self.store.get(lid)
            now = time.time()
            target_pid = (
                str(raw_pid).strip() or "global"
                if raw_pid is not None
                else (existing.project_id if existing is not None else "global")
            )
            target_mscope = (
                str(raw_mscope).strip() or "all"
                if raw_mscope is not None
                else (existing.model_scope if existing is not None else "all")
            )
            proj_cfg = self.lifecycle.get_project(target_pid)
            meta = dict(existing.metadata) if existing is not None and existing.metadata else {"source": "db_ui"}
            if has_origin:
                meta["origin"] = origin_val
            if mem_type == "skill":
                if "name" in req:
                    meta["name"] = str(req.get("name") or lid).strip()
                else:
                    meta.setdefault("name", lid)
                if "description" in req:
                    meta["description"] = str(req.get("description") or "").strip()
                else:
                    meta["description"] = rule
                if "body" in req:
                    meta["body"] = str(req.get("body") or "")
                else:
                    meta.setdefault("body", rule)
                if "triggers" in req:
                    tr_list = self._parse_str_list(req.get("triggers"))
                    meta["triggers"] = tr_list
                    if not applicable_list:
                        applicable_list = tr_list
                if "near_misses" in req:
                    nm_list = self._parse_str_list(req.get("near_misses"))
                    meta["near_misses"] = nm_list
                    if not near_miss_list:
                        near_miss_list = nm_list
                if "explicit_aliases" in req:
                    meta["explicit_aliases"] = self._parse_str_list(req.get("explicit_aliases"))
            custom_tau = (
                float(req["custom_threshold"])
                if "custom_threshold" in req and req["custom_threshold"] not in (None, "")
                else (existing.custom_threshold if existing is not None else None)
            )
            stored = StoredLesson(
                lesson_id=lid,
                rule=rule,
                memory_type=mem_type,
                status=(existing.status if existing is not None else "active"),
                pinned=pinned,
                created_at=(existing.created_at if existing is not None else now),
                last_fired_at=(existing.last_fired_at if existing is not None else None),
                fire_count=(existing.fire_count if existing is not None else 0),
                pushback_count=(existing.pushback_count if existing is not None else 0),
                miss_count=(existing.miss_count if existing is not None else 0),
                custom_threshold=custom_tau,
                superseded_by=(existing.superseded_by if existing is not None else None),
                reason=reason,
                project_id=(existing.project_id if existing is not None else proj_cfg.project_id),
                model_scope=(existing.model_scope if existing is not None else target_mscope),
                stability_turns=(
                    existing.stability_turns if existing is not None else proj_cfg.initial_stability_turns
                ),
                last_fired_turn=(
                    existing.last_fired_turn if existing is not None else proj_cfg.active_turns
                ),
                applicable=applicable_list,
                near_miss=near_miss_list,
                metadata=meta,
            )
            self.store.put(stored)
            if existing is None:
                self.lifecycle.register(
                    lid,
                    memory_type=mem_type,
                    pinned=pinned,
                    project_id=proj_cfg.project_id,
                    model_scope=target_mscope,
                    reason=reason,
                )
                if custom_tau is not None:
                    self.store.update_lifecycle(lid, custom_threshold=custom_tau)
                    if lid in self.lifecycle.records:
                        self.lifecycle.records[lid].custom_threshold = custom_tau
                ev = "created"
            else:
                if lid in self.lifecycle.records:
                    rec = self.lifecycle.records[lid]
                    rec.memory_type = mem_type
                    rec.pinned = pinned
                    rec.reason = reason
                    rec.custom_threshold = custom_tau
                self.store.update_lifecycle(
                    lid,
                    memory_type=mem_type,
                    pinned=pinned,
                    reason=reason,
                    custom_threshold=custom_tau,
                )
                if existing.project_id != proj_cfg.project_id:
                    self.lifecycle.set_project(lid, proj_cfg.project_id)
                if existing.model_scope != target_mscope:
                    self.lifecycle.set_model_scope(lid, target_mscope)
                ev = "updated"
            self.store.append_event(
                lid,
                ev,
                detail={
                    "memory_type": mem_type,
                    "pinned": pinned,
                    "project_id": proj_cfg.project_id,
                    "model_scope": target_mscope,
                    "reason": reason,
                },
            )

            refreshed = self.store.get(lid) or stored
            if refreshed.status == "active":
                self.lessons[lid] = self._console_lesson_from_stored(refreshed)
            elif lid in self.lessons:
                self.lessons[lid].enabled = False
                self.lessons[lid].rule = rule
            self._sync_skill_router_entry(refreshed)
            self._persist_jsonl()
            return {
                "lesson": self._serialize_stored_lesson(refreshed),
                "action": ev,
                "counts": self._db_counts(),
                "projects": self.db_list_projects()["projects"],
                "state": self.get_state(),
            }

    def db_action(self, req: dict[str, Any]) -> dict[str, Any]:
        lid = str(req.get("lesson_id", "")).strip()
        action = str(req.get("action", "")).strip().lower()
        reason = str(req.get("reason", "")).strip()
        if not lid:
            raise ValueError("lesson_id must be non-empty")
        with self._lock:
            existing = self.store.get(lid)
            if existing is None:
                raise KeyError(f"Unknown lesson_id={lid!r}")
            extra: dict[str, Any] = {}
            if action == "pin":
                self.lifecycle.pin(lid, True)
            elif action == "unpin":
                self.lifecycle.pin(lid, False)
            elif action == "archive":
                self.lifecycle.archive(lid, reason=reason or "ui_archive")
                self.lessons.pop(lid, None)
                self.skill_router.remove_skill(lid)
            elif action == "forget":
                self.lifecycle.forget(lid, reason=reason or "ui_forget")
                self.lessons.pop(lid, None)
                self.skill_router.remove_skill(lid)
            elif action == "restore":
                self.lifecycle.restore(lid, reason=reason or "ui_restore")
                refreshed_r = self.store.get(lid)
                if refreshed_r is not None:
                    self.lessons[lid] = self._console_lesson_from_stored(refreshed_r)
                    if refreshed_r.memory_type == "skill":
                        self._sync_skill_router_entry(refreshed_r)
            elif action == "pushback":
                pb = self.lifecycle.record_pushback(
                    lid,
                    skill_router=self.skill_router,
                    reason=reason or "ui_pushback",
                )
                extra["pushback"] = pb
                if pb.get("status") != "active":
                    self.lessons.pop(lid, None)
                    self.skill_router.remove_skill(lid)
            elif action == "fire_less":
                pb = self.lifecycle.record_pushback(
                    lid,
                    skill_router=self.skill_router,
                    tau_step=0.05,
                    max_tau=0.85,
                    quarantine_after=999999,
                    reason=reason or "user_fire_less",
                )
                if pb.get("new_threshold") is None:
                    rec = self.lifecycle.records.get(lid)
                    default_tau = 0.42 if existing.memory_type == "skill" else 0.50
                    cur_tau = float(rec.custom_threshold if (rec and rec.custom_threshold is not None) else default_tau)
                    new_tau = round(min(0.85, cur_tau + 0.05), 4)
                    if rec is not None:
                        rec.custom_threshold = new_tau
                    self.store.update_lifecycle(lid, custom_threshold=new_tau)
                    pb["old_threshold"] = cur_tau
                    pb["new_threshold"] = new_tau
                extra["tuning"] = pb
            elif action == "fire_more":
                mr = self.lifecycle.record_miss(
                    lid,
                    skill_router=self.skill_router,
                    tau_step=0.05,
                    min_tau=0.15,
                    reason=reason or "user_fire_more",
                )
                if mr.get("new_threshold") is None:
                    rec = self.lifecycle.records.get(lid)
                    default_tau = 0.42 if existing.memory_type == "skill" else 0.50
                    cur_tau = float(rec.custom_threshold if (rec and rec.custom_threshold is not None) else default_tau)
                    new_tau = round(max(0.15, cur_tau - 0.05), 4)
                    if rec is not None:
                        rec.custom_threshold = new_tau
                    self.store.update_lifecycle(lid, custom_threshold=new_tau)
                    mr["old_threshold"] = cur_tau
                    mr["new_threshold"] = new_tau
                extra["tuning"] = mr
            elif action == "reset_tuning":
                rr = self.lifecycle.reset_tuning(lid, skill_router=self.skill_router)
                extra["tuning"] = rr
            else:
                raise ValueError(
                    f"Unsupported action={action!r}; expected pin|unpin|archive|forget|restore|pushback|fire_less|fire_more|reset_tuning"
                )
            self._persist_jsonl()
            updated = self.store.get(lid)
            assert updated is not None
            return {
                "action": action,
                "lesson": self._serialize_stored_lesson(updated),
                **extra,
                "counts": self._db_counts(),
                "projects": self.db_list_projects()["projects"],
                "state": self.get_state(),
            }

    def db_prune(self, req: dict[str, Any]) -> dict[str, Any]:
        mode = str(req.get("mode", "")).strip().lower()
        if not mode:
            mode = "stale_days" if "max_idle_days" in req else "faded"
        dry_run = bool(req.get("dry_run", True))
        raw_pid = str(req.get("project_id", "")).strip()
        pid = raw_pid if raw_pid and raw_pid != "all" else None
        with self._lock:
            if mode == "faded":
                report = self.lifecycle.prune_faded(project_id=pid, dry_run=dry_run)
            elif mode == "stale_days":
                max_idle_days = float(req.get("max_idle_days", 60.0))
                if max_idle_days < 0:
                    raise ValueError("max_idle_days must be >= 0")
                report = self.lifecycle.prune_stale(max_idle_days=max_idle_days, dry_run=dry_run)
            else:
                raise ValueError(f"Unsupported prune mode={mode!r}; expected faded|stale_days")
            if not dry_run:
                for lid in report.archived_ids:
                    self.lessons.pop(lid, None)
                    self.skill_router.remove_skill(lid)
                self._persist_jsonl()
            rep = report.to_dict()
            rep["mode"] = mode
            rep["counts"] = self._db_counts()
            rep["projects"] = self.db_list_projects()["projects"]
            rep["state"] = self.get_state()
            return rep

    def db_export_jsonl(self) -> str:
        with self._lock:
            with tempfile.TemporaryDirectory() as td:
                out_path = pathlib.Path(td) / "lessons.jsonl"
                self.store.export_jsonl(out_path)
                return out_path.read_text(encoding="utf-8")

    def db_import_jsonl(self, req: dict[str, Any]) -> dict[str, Any]:
        raw = str(req.get("jsonl", ""))
        if not raw.strip():
            raise ValueError("jsonl payload must be non-empty")
        with self._lock:
            with tempfile.TemporaryDirectory() as td:
                in_path = pathlib.Path(td) / "import.jsonl"
                in_path.write_text(raw, encoding="utf-8")
                imported = self.store.import_jsonl(in_path)
            # Refresh lifecycle manager from store so all imported records are tracked
            self.lifecycle = MemoryLifecycleManager(store=self.store, load_from_store=True)
            self._hydrate_active_from_store()
            self._persist_jsonl()
            return {
                "imported_count": imported,
                "total_count": len(self.store.list_lessons()),
                "counts": self._db_counts(),
                "state": self.get_state(),
            }

    def get_state(self) -> dict[str, Any]:
        with self._lock:
            if self.multi_user:
                return {
                    "brand_name": self.brand_name,
                    "default_tab": self.default_tab,
                    "multi_user": True,
                    "db_path": "vault",
                    "skill_sensitivity": self.skill_router.sensitivity,
                    "skill_sensitivity_presets": {k: dict(v) for k, v in SKILL_SENSITIVITY_PRESETS.items()},
                    "backend_mode": "mock" if self.mock else "live",
                    "vllm_url": self.vllm_url,
                    "model": self.model,
                    "active_model_id": self.active_model_id,
                    "active_supports_kv": self.active_supports_kv,
                    "backends": self._public_backends(),
                    "known_models": self._known_models(),
                    "layer_id": self.layer_id,
                    "artifact_dir": None,
                    "active_lesson_count": 0,
                    "total_lesson_count": 0,
                    "lessons": [],
                    "latest_admission": None,
                    "latest_automint": None,
                    "stats": {
                        "extra_prompt_tokens": 0,
                        "decode_tps_off": 70.4 if self.mock else None,
                        "decode_tps_on": 69.8 if self.mock else None,
                        "total_turns": 0,
                        "interrupts_fired": 0,
                        "lessons_minted": 0,
                        "lessons_merged": 0,
                        "lessons_vetoed": 0,
                        "distill_calls": 0,
                    },
                    "history": [],
                }
            lessons_list = [l.to_dict() for l in self.lessons.values()]
            return {
                "brand_name": self.brand_name,
                "default_tab": self.default_tab,
                "multi_user": False,
                "db_path": self.db_path,
                "skill_sensitivity": self.skill_router.sensitivity,
                "skill_sensitivity_presets": {k: dict(v) for k, v in SKILL_SENSITIVITY_PRESETS.items()},
                "backend_mode": "mock" if self.mock else "live",
                "vllm_url": self.vllm_url,
                "model": self.model,
                "active_model_id": self.active_model_id,
                "active_supports_kv": self.active_supports_kv,
                "backends": self._public_backends(),
                "known_models": self._known_models(),
                "layer_id": self.layer_id,
                "artifact_dir": (str(self.artifact_dir) if self.artifact_dir else None),
                "active_lesson_count": sum(1 for l in self.lessons.values() if l.enabled),
                "total_lesson_count": len(lessons_list),
                "lessons": lessons_list,
                "latest_admission": self.latest_admission,
                "latest_automint": self.latest_automint,
                "stats": dict(self.stats),
                "history": list(self.history[-15:]),
            }


def _make_handler(state: ConsoleState) -> type[BaseHTTPRequestHandler]:
    class ConsoleHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def _send_json(self, code: int, obj: dict[str, Any]) -> None:
            raw = json.dumps(obj).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(raw)

        def _extract_token(self, req: dict[str, Any] | None = None) -> str:
            auth = self.headers.get("Authorization")
            if auth and str(auth).lower().startswith("bearer "):
                return str(auth)[7:].strip()
            x_tok = self.headers.get("X-Sinter-Token")
            if x_tok and str(x_tok).strip():
                return str(x_tok).strip()
            if isinstance(req, dict) and req.get("token"):
                return str(req["token"]).strip()
            return ""

        def _require_target(self, req: dict[str, Any] | None = None) -> ConsoleState | None:
            if not state.multi_user:
                return state
            tok = self._extract_token(req)
            if not tok or state.vault_manager is None:
                self._send_json(401, {"error": "unauthorized"})
                return None
            try:
                sess = state.vault_manager.authenticate_and_unlock(tok)
            except PermissionError:
                self._send_json(401, {"error": "unauthorized"})
                return None
            return state.get_user_state(sess)

        def _read_json(self, *, allow_empty: bool = False) -> dict[str, Any]:
            length = int(self.headers.get("Content-Length", "0"))
            if length == 0 and allow_empty:
                return {}
            if length <= 0 or length > MAX_REQUEST_BYTES:
                raise ValueError(f"Invalid Content-Length: {length}")
            body = self.rfile.read(length)
            obj = json.loads(body.decode("utf-8"))
            if not isinstance(obj, dict):
                raise ValueError("Request body must be a JSON object")
            return obj

        def do_GET(self) -> None:
            parsed = urlparse(self.path)
            path = parsed.path
            qs = parse_qs(parsed.query, keep_blank_values=True)
            if path in ("/", "/index.html"):
                html = INDEX_HTML_PATH.read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(html)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(html)
                return
            if path in ("/aero_bg.png", "/sinter_showcase.webp"):
                asset = DEMO_DIR / path.lstrip("/")
                if asset.is_file():
                    raw = asset.read_bytes()
                    ctype = "image/png" if path.endswith(".png") else "image/webp"
                    self.send_response(200)
                    self.send_header("Content-Type", ctype)
                    self.send_header("Content-Length", str(len(raw)))
                    self.send_header("Cache-Control", "max-age=3600")
                    self.end_headers()
                    self.wfile.write(raw)
                    return
            if path == "/api/state":
                self._send_json(200, state.get_state())
                return
            if path == "/api/guided_steps":
                self._send_json(200, {"steps": GUIDED_STEPS})
                return
            if path == "/api/db/projects":
                target = self._require_target()
                if target is None:
                    return
                self._send_json(200, target.db_list_projects())
                return
            if path == "/api/db/lessons":
                target = self._require_target()
                if target is None:
                    return
                try:
                    q = (qs.get("q") or [""])[0]
                    st = (qs.get("status") or [""])[0] or None
                    mt = (qs.get("memory_type") or [""])[0] or None
                    pid = (qs.get("project_id") or [""])[0] or None
                    mfp = (qs.get("model_fingerprint") or [""])[0].strip() or None
                    inc_raw = (qs.get("include_global") or [""])[0].strip().lower()
                    inc_global = inc_raw in ("1", "true", "yes")
                    pin_raw = (qs.get("pinned") or [""])[0].strip().lower()
                    pin_val: bool | None = None
                    if pin_raw in ("1", "true", "yes"):
                        pin_val = True
                    elif pin_raw in ("0", "false", "no"):
                        pin_val = False
                    self._send_json(
                        200,
                        target.db_list_lessons(
                            q=q,
                            status=st,
                            memory_type=mt,
                            pinned=pin_val,
                            project_id=pid,
                            include_global=inc_global,
                            model_fingerprint=mfp,
                        ),
                    )
                except ValueError as exc:
                    self._send_json(400, {"error": str(exc)})
                return
            if path == "/api/db/events":
                target = self._require_target()
                if target is None:
                    return
                try:
                    lid = (qs.get("lesson_id") or [""])[0] or None
                    lim_raw = (qs.get("limit") or ["60"])[0]
                    lim = int(lim_raw) if lim_raw.strip() else 60
                    self._send_json(200, target.db_list_events(lesson_id=lid, limit=lim))
                except ValueError as exc:
                    self._send_json(400, {"error": str(exc)})
                return
            if path == "/api/db/export_skill_md":
                target = self._require_target()
                if target is None:
                    return
                sid = (qs.get("id") or [""])[0]
                try:
                    md = target.db_export_skill_md(sid).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "text/markdown; charset=utf-8")
                    self.send_header("Content-Disposition", f'attachment; filename="{sid}.SKILL.md"')
                    self.send_header("Content-Length", str(len(md)))
                    self.send_header("Cache-Control", "no-store")
                    self.end_headers()
                    self.wfile.write(md)
                except KeyError as exc:
                    self._send_json(404, {"error": str(exc)})
                except ValueError as exc:
                    self._send_json(400, {"error": str(exc)})
                return
            if path == "/api/db/export_jsonl":
                target = self._require_target()
                if target is None:
                    return
                raw = target.db_export_jsonl().encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/x-ndjson; charset=utf-8")
                self.send_header("Content-Disposition", 'attachment; filename="lessons.jsonl"')
                self.send_header("Content-Length", str(len(raw)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(raw)
                return
            self._send_json(404, {"error": f"Not found: {path}"})

        def do_POST(self) -> None:
            path = urlparse(self.path).path
            try:
                if path == "/api/auth/unlock":
                    req = self._read_json(allow_empty=True)
                    if not state.multi_user or state.vault_manager is None:
                        self._send_json(200, {"ok": True, "user_id": "local", "role": "admin", "encrypted": False})
                        return
                    tok = self._extract_token(req)
                    if not tok:
                        self._send_json(401, {"error": "unauthorized"})
                        return
                    try:
                        sess = state.vault_manager.authenticate_and_unlock(tok)
                    except PermissionError:
                        self._send_json(401, {"error": "unauthorized"})
                        return
                    state.get_user_state(sess)
                    self._send_json(
                        200,
                        {
                            "ok": True,
                            "user_id": sess.user_id,
                            "role": sess.role,
                            "encrypted": sess.crypto is not None,
                        },
                    )
                    return
                if path == "/api/auth/lock":
                    req = self._read_json(allow_empty=True)
                    if state.multi_user and state.vault_manager is not None:
                        tok = self._extract_token(req)
                        if tok:
                            try:
                                sess = state.vault_manager.authenticate_and_unlock(tok)
                                state.lock_user_session(sess.user_id)
                            except PermissionError:
                                pass
                    self._send_json(200, {"ok": True})
                    return

                req = self._read_json()
                target = self._require_target()
                if target is None:
                    return
                if path == "/api/model":
                    self._send_json(200, target.switch_model(str(req.get("model_id", ""))))
                elif path == "/api/chat":
                    self._send_json(200, target.handle_chat(req))
                elif path == "/api/toggle_lesson":
                    self._send_json(200, target.toggle_lesson(req))
                elif path == "/api/mint_manual":
                    self._send_json(200, target.mint_manual(req))
                elif path == "/api/db/projects":
                    self._send_json(200, target.db_upsert_project(req))
                elif path == "/api/db/skill_sensitivity":
                    self._send_json(200, target.db_set_skill_sensitivity(req))
                elif path == "/api/db/import_skill_md":
                    self._send_json(200, target.db_import_skill_md(req))
                elif path == "/api/db/upsert":
                    self._send_json(200, target.db_upsert(req))
                elif path == "/api/db/action":
                    self._send_json(200, target.db_action(req))
                elif path == "/api/db/prune":
                    self._send_json(200, target.db_prune(req))
                elif path == "/api/db/import_jsonl":
                    self._send_json(200, target.db_import_jsonl(req))
                else:
                    self._send_json(404, {"error": f"Not found: {path}"})
            except KeyError as exc:
                self._send_json(404, {"error": str(exc)})
            except ValueError as exc:
                self._send_json(400, {"error": str(exc)})
            except Exception as exc:
                self._send_json(500, {"error": f"{type(exc).__name__}: {exc}"})

    return ConsoleHandler


def build_server(host: str, port: int, state: ConsoleState) -> ThreadingHTTPServer:
    return ThreadingHTTPServer((host, int(port)), _make_handler(state))


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Glass-Box Universal Attention-Memory Console")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--mock", action="store_true", help="Run offline deterministic mock backend")
    p.add_argument("--vllm-url", default="http://127.0.0.1:8000")
    p.add_argument("--model", default="qwen4-35b")
    p.add_argument("--backend", action="append", default=[], help="Additional backend model_id=http://host:port (repeatable)")
    p.add_argument("--layer-id", type=int, default=DEFAULT_LAYER_ID)
    p.add_argument("--artifact-dir", default=None)
    p.add_argument("--lessons-jsonl", default=None)
    p.add_argument("--ball7-ckpt", default=None)
    p.add_argument("--db", default=None, help="Path to SQLite sinter.db (default: <artifact-dir>/sinter.db or :memory:)")
    p.add_argument("--vault-dir", default="", help="Optional multi-user encrypted vault directory")
    p.add_argument("--idle-timeout-s", type=float, default=1800.0, help="Idle timeout in seconds for unlocked user vaults")
    p.add_argument("--default-tab", choices=("cinema", "lab", "db"), default="cinema", help="Initial tab on page load")
    p.add_argument("--brand-name", default=BRAND_NAME)
    args = p.parse_args(argv)

    state = ConsoleState(
        mock=args.mock,
        vllm_url=args.vllm_url,
        model=args.model,
        backends=args.backend,
        layer_id=args.layer_id,
        artifact_dir=args.artifact_dir,
        lessons_jsonl_path=args.lessons_jsonl,
        ball7_ckpt=args.ball7_ckpt,
        db_path=args.db,
        vault_dir=args.vault_dir,
        idle_timeout_s=args.idle_timeout_s,
        default_tab=args.default_tab,
        brand_name=args.brand_name,
    )
    httpd = build_server(args.host, args.port, state)
    mode_tag = "MOCK" if args.mock else f"LIVE ({args.vllm_url})"
    vault_tag = f"vault={state.vault_dir}" if state.multi_user else f"db={state.db_path}"
    print(f"[{state.brand_name}] {mode_tag} listening on http://{args.host}:{args.port} (lessons={len(state.lessons)}, {vault_tag}, tab={state.default_tab})", flush=True)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()
        state.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
