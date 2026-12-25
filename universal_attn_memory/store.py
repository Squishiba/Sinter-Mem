# SPDX-License-Identifier: Apache-2.0
"""Storage-Agnostic ``LessonStore`` Layer (``SQLiteLessonStore`` + ``JsonlLessonStore``).

Design principle:
- Keep metadata, rules, exact facts, lifecycle telemetry, tombstones, audit
  events, and flat artifact path/SHA-256 pointers in SQLite (``sinter.db``).
- NEVER bloat SQLite with bulk FP16 ``(K, V)`` tensor blobs — those stay in
  mmap-friendly ``.sinter.bin`` / ``.pt`` files referenced via
  ``CompiledArtifactRef``.
- Zero external dependencies (stdlib ``sqlite3`` only).
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import os
import pathlib
import re
import sqlite3
import threading
import time
from typing import Any, Protocol, Sequence, runtime_checkable

from .compiler import LessonSourceRecord
from .lifecycle import FADE_MODES, LESSON_STATUSES, LessonLifecycleRecord, ProjectConfig


def _now_ts(ts: float | None) -> float:
    return float(time.time() if ts is None else ts)


def _atomic_write_text(path: pathlib.Path, content: str) -> pathlib.Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + f".tmp.{os.getpid()}.{threading.get_ident()}")
    tmp_path.write_text(content, encoding="utf-8")
    os.replace(tmp_path, path)
    return path


_FTS_TOKEN_RE = re.compile(r"[A-Za-z0-9_]+")


@dataclass
class StoredLesson:
    """Portable record unifying lesson source text, metadata, and lifecycle state."""

    lesson_id: str
    rule: str
    memory_type: str = "behavior"
    status: str = "active"
    pinned: bool = False
    created_at: float = field(default_factory=time.time)
    last_fired_at: float | None = None
    fire_count: int = 0
    pushback_count: int = 0
    superseded_by: str | None = None
    reason: str = ""
    applicable: list[str] = field(default_factory=list)
    near_miss: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)
    project_id: str = "global"
    stability_turns: float = 30.0
    last_fired_turn: int = 0
    miss_count: int = 0
    custom_threshold: float | None = None
    model_scope: str = "all"

    def __post_init__(self) -> None:
        if not self.lesson_id:
            raise ValueError("lesson_id must be non-empty")
        if self.status not in LESSON_STATUSES:
            raise ValueError(f"Invalid status {self.status!r}; expected one of {LESSON_STATUSES}")
        if not self.project_id:
            self.project_id = "global"
        if not self.model_scope:
            self.model_scope = "all"
        self.created_at = float(self.created_at)
        self.last_fired_at = None if self.last_fired_at is None else float(self.last_fired_at)
        self.fire_count = int(self.fire_count)
        self.pushback_count = int(self.pushback_count)
        self.miss_count = int(self.miss_count)
        self.custom_threshold = None if self.custom_threshold is None else float(self.custom_threshold)
        self.pinned = bool(self.pinned)
        self.stability_turns = max(1e-6, float(self.stability_turns))
        self.last_fired_turn = max(0, int(self.last_fired_turn))

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "lesson_id": self.lesson_id,
            "lesson_text": self.rule,
            "rule": self.rule,
            "memory_type": self.memory_type,
            "status": self.status,
            "pinned": self.pinned,
            "created_at": self.created_at,
            "last_fired_at": self.last_fired_at,
            "fire_count": self.fire_count,
            "pushback_count": self.pushback_count,
            "miss_count": self.miss_count,
            "custom_threshold": self.custom_threshold,
            "superseded_by": self.superseded_by,
            "reason": self.reason,
            "project_id": self.project_id,
            "model_scope": self.model_scope,
            "stability_turns": self.stability_turns,
            "last_fired_turn": self.last_fired_turn,
            "applicable_prompts": list(self.applicable),
            "near_miss_prompts": list(self.near_miss),
        }
        if self.metadata:
            out["metadata"] = dict(self.metadata)
        return out

    @classmethod
    def from_dict(cls, obj: dict[str, Any], *, default_ts: float | None = None) -> "StoredLesson":
        lid = obj.get("lesson_id") or obj.get("id")
        if not lid:
            raise ValueError(f"StoredLesson dict missing lesson_id: {sorted(obj.keys())}")
        rule = str(obj.get("rule") or obj.get("lesson_text") or obj.get("text") or "")
        meta = dict(obj.get("metadata") or {})
        raw_mt = obj.get("memory_type") or meta.get("memory_type") or "behavior"
        status = str(obj.get("status", "active"))
        if status not in LESSON_STATUSES:
            status = "active"
        app = obj.get("applicable", obj.get("applicable_prompts", obj.get("pos_prompts", [])))
        nm = obj.get("near_miss", obj.get("near_miss_prompts", obj.get("hard_neg_prompts", [])))
        known = {
            "lesson_id", "id", "lesson_text", "rule", "text",
            "memory_type", "status", "pinned", "created_at", "last_fired_at",
            "fire_count", "pushback_count", "miss_count", "custom_threshold",
            "superseded_by", "reason",
            "project_id", "model_scope", "stability_turns", "last_fired_turn",
            "applicable", "applicable_prompts", "pos_prompts",
            "near_miss", "near_miss_prompts", "hard_neg_prompts",
            "metadata", "history",
        }
        for k, v in obj.items():
            if k not in known:
                meta[k] = v
        lf = obj.get("last_fired_at")
        raw_ct = obj.get("custom_threshold")
        ts = _now_ts(default_ts)
        return cls(
            lesson_id=str(lid),
            rule=rule,
            memory_type=str(raw_mt),
            status=status,
            pinned=bool(obj.get("pinned", False)),
            created_at=float(obj.get("created_at", ts)),
            last_fired_at=(None if lf is None else float(lf)),
            fire_count=int(obj.get("fire_count", 0)),
            pushback_count=int(obj.get("pushback_count", 0)),
            superseded_by=(None if obj.get("superseded_by") is None else str(obj["superseded_by"])),
            reason=str(obj.get("reason", "")),
            applicable=[str(x) for x in app],
            near_miss=[str(x) for x in nm],
            metadata=meta,
            project_id=str(obj.get("project_id") or meta.get("project_id") or "global"),
            stability_turns=float(obj.get("stability_turns", 30.0)),
            last_fired_turn=int(obj.get("last_fired_turn", 0)),
            miss_count=int(obj.get("miss_count", 0)),
            custom_threshold=(None if raw_ct is None else float(raw_ct)),
            model_scope=str(obj.get("model_scope") or meta.get("model_scope") or "all"),
        )

    def to_source_record(self) -> LessonSourceRecord:
        meta = dict(self.metadata)
        meta["memory_type"] = self.memory_type
        meta["model_scope"] = self.model_scope
        return LessonSourceRecord(
            lesson_id=self.lesson_id,
            lesson_text=(self.rule or self.lesson_id),
            applicable_prompts=list(self.applicable),
            near_miss_prompts=list(self.near_miss),
            family=(None if meta.get("family") is None else str(meta["family"])),
            gain_active=float(meta.get("gain_active", 5.0)),
            threshold=float(meta.get("threshold", 0.55)),
            metadata=meta,
        )

    @classmethod
    def from_source_record(
        cls,
        rec: LessonSourceRecord,
        *,
        status: str = "active",
        pinned: bool = False,
        created_at: float | None = None,
    ) -> "StoredLesson":
        meta = dict(rec.metadata)
        if rec.family is not None:
            meta["family"] = rec.family
        meta.setdefault("gain_active", rec.gain_active)
        meta.setdefault("threshold", rec.threshold)
        return cls(
            lesson_id=rec.lesson_id,
            rule=rec.lesson_text,
            memory_type=str(meta.get("memory_type", "behavior")),
            status=status,
            pinned=pinned,
            created_at=_now_ts(created_at),
            applicable=list(rec.applicable_prompts),
            near_miss=list(rec.near_miss_prompts),
            metadata=meta,
            model_scope=str(meta.get("model_scope", "all")),
        )

    def to_lifecycle_record(self) -> LessonLifecycleRecord:
        return LessonLifecycleRecord(
            lesson_id=self.lesson_id,
            status=self.status,
            memory_type=self.memory_type,
            pinned=self.pinned,
            created_at=self.created_at,
            last_fired_at=self.last_fired_at,
            fire_count=self.fire_count,
            pushback_count=self.pushback_count,
            superseded_by=self.superseded_by,
            reason=self.reason,
            project_id=self.project_id,
            stability_turns=self.stability_turns,
            last_fired_turn=self.last_fired_turn,
            miss_count=self.miss_count,
            custom_threshold=self.custom_threshold,
            model_scope=self.model_scope,
        )


@dataclass(frozen=True)
class CompiledArtifactRef:
    """Pointer to an external flat ``.sinter.bin`` / ``.pt`` tensor artifact (no blobs in DB)."""

    lesson_id: str
    model_id: str
    layer_id: int
    artifact_path: str
    sha256: str
    format: str = "sinter-bin/v1"
    updated_at: float = field(default_factory=time.time)
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "lesson_id": self.lesson_id,
            "model_id": self.model_id,
            "layer_id": int(self.layer_id),
            "artifact_path": self.artifact_path,
            "sha256": self.sha256,
            "format": self.format,
            "updated_at": float(self.updated_at),
            "metadata": dict(self.metadata),
        }


@runtime_checkable
class LessonStore(Protocol):
    """Minimal storage-agnostic persistence contract for Sinter metadata & telemetry."""

    def put(self, lesson: StoredLesson) -> None: ...

    def get(self, lesson_id: str) -> StoredLesson | None: ...

    def list_lessons(
        self,
        *,
        status: str | None = None,
        memory_type: str | None = None,
        pinned: bool | None = None,
        project_id: str | None = None,
        include_global: bool = False,
        model_fingerprint: str | None = None,
    ) -> list[StoredLesson]: ...

    def update_lifecycle(self, lesson_id: str, **fields: Any) -> StoredLesson: ...

    def record_fire_batch(self, lesson_ids: Sequence[str], *, ts: float | None = None) -> None: ...

    def append_event(
        self,
        lesson_id: str,
        event_type: str,
        detail: dict[str, Any] | None = None,
        *,
        ts: float | None = None,
    ) -> None: ...

    def list_events(self, lesson_id: str | None = None, *, limit: int = 100) -> list[dict[str, Any]]: ...

    def search(
        self,
        query: str,
        *,
        status: str | None = None,
        project_id: str | None = None,
        include_global: bool = False,
        model_fingerprint: str | None = None,
        limit: int = 20,
    ) -> list[StoredLesson]: ...

    def put_project(self, cfg: ProjectConfig) -> ProjectConfig: ...

    def get_project(self, project_id: str) -> ProjectConfig | None: ...

    def list_projects(self) -> list[ProjectConfig]: ...

    def increment_project_turn(self, project_id: str, delta: int = 1) -> int: ...


_ALLOWED_LIFECYCLE_FIELDS: frozenset[str] = frozenset({
    "memory_type",
    "status",
    "pinned",
    "created_at",
    "last_fired_at",
    "fire_count",
    "pushback_count",
    "superseded_by",
    "reason",
    "project_id",
    "stability_turns",
    "last_fired_turn",
    "miss_count",
    "custom_threshold",
    "model_scope",
})


class SQLiteLessonStore:
    """Zero-dependency WAL-mode SQLite ``LessonStore`` with FTS5 (and LIKE fallback)."""

    def __init__(self, path: str | pathlib.Path = ":memory:", *, enable_fts: bool = True) -> None:
        self.path = str(path)
        self._is_memory = self.path == ":memory:"
        self._enable_fts = bool(enable_fts)
        if not self._is_memory:
            pathlib.Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(self.path, check_same_thread=False, timeout=10.0)
        self._conn.row_factory = sqlite3.Row
        self._has_fts5 = False
        self._init_schema()

    def _init_schema(self) -> None:
        with self._lock:
            if not self._is_memory:
                self._conn.execute("PRAGMA journal_mode=WAL;")
            self._conn.execute("PRAGMA synchronous=NORMAL;")
            self._conn.execute("PRAGMA busy_timeout=5000;")
            self._conn.execute("PRAGMA foreign_keys=ON;")
            self._conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS projects (
                    project_id              TEXT PRIMARY KEY,
                    name                    TEXT NOT NULL,
                    fade_mode               TEXT NOT NULL DEFAULT 'fade_unused',
                    active_turns            INTEGER NOT NULL DEFAULT 0,
                    initial_stability_turns REAL NOT NULL DEFAULT 30.0,
                    growth_factor           REAL NOT NULL DEFAULT 1.5,
                    max_stability_turns     REAL NOT NULL DEFAULT 1000.0,
                    archive_threshold       REAL NOT NULL DEFAULT 0.15,
                    created_at              REAL NOT NULL,
                    metadata_json           TEXT NOT NULL DEFAULT '{}'
                );

                CREATE TABLE IF NOT EXISTS lessons (
                    lesson_id      TEXT PRIMARY KEY,
                    rule           TEXT NOT NULL,
                    memory_type    TEXT NOT NULL DEFAULT 'behavior',
                    status         TEXT NOT NULL DEFAULT 'active',
                    pinned         INTEGER NOT NULL DEFAULT 0,
                    created_at     REAL NOT NULL,
                    last_fired_at  REAL,
                    fire_count     INTEGER NOT NULL DEFAULT 0,
                    pushback_count INTEGER NOT NULL DEFAULT 0,
                    superseded_by  TEXT,
                    reason         TEXT NOT NULL DEFAULT '',
                    project_id     TEXT NOT NULL DEFAULT 'global',
                    stability_turns REAL NOT NULL DEFAULT 30.0,
                    last_fired_turn INTEGER NOT NULL DEFAULT 0,
                    miss_count     INTEGER NOT NULL DEFAULT 0,
                    custom_threshold REAL,
                    model_scope    TEXT NOT NULL DEFAULT 'all',
                    applicable_json TEXT NOT NULL DEFAULT '[]',
                    near_miss_json  TEXT NOT NULL DEFAULT '[]',
                    metadata_json   TEXT NOT NULL DEFAULT '{}'
                );
                CREATE INDEX IF NOT EXISTS idx_lessons_status ON lessons(status);
                CREATE INDEX IF NOT EXISTS idx_lessons_type ON lessons(memory_type);
                CREATE INDEX IF NOT EXISTS idx_lessons_pinned ON lessons(pinned);
                CREATE INDEX IF NOT EXISTS idx_lessons_last_fired ON lessons(last_fired_at);

                CREATE TABLE IF NOT EXISTS lifecycle_events (
                    id          INTEGER PRIMARY KEY AUTOINCREMENT,
                    lesson_id   TEXT NOT NULL,
                    event_type  TEXT NOT NULL,
                    ts          REAL NOT NULL,
                    detail_json TEXT NOT NULL DEFAULT '{}'
                );
                CREATE INDEX IF NOT EXISTS idx_events_lesson_ts ON lifecycle_events(lesson_id, ts);

                CREATE TABLE IF NOT EXISTS compiled_artifacts (
                    lesson_id     TEXT NOT NULL,
                    model_id      TEXT NOT NULL,
                    layer_id      INTEGER NOT NULL,
                    artifact_path TEXT NOT NULL,
                    sha256        TEXT NOT NULL,
                    format        TEXT NOT NULL DEFAULT 'sinter-bin/v1',
                    updated_at    REAL NOT NULL,
                    metadata_json TEXT NOT NULL DEFAULT '{}',
                    PRIMARY KEY (lesson_id, model_id, layer_id),
                    FOREIGN KEY (lesson_id) REFERENCES lessons(lesson_id) ON DELETE CASCADE
                );
                """
            )
            # Idempotent migration for legacy sinter.db files missing project/fade columns.
            existing_cols = {
                str(r["name"]) for r in self._conn.execute("PRAGMA table_info(lessons);").fetchall()
            }
            if "project_id" not in existing_cols:
                self._conn.execute("ALTER TABLE lessons ADD COLUMN project_id TEXT NOT NULL DEFAULT 'global';")
            if "stability_turns" not in existing_cols:
                self._conn.execute("ALTER TABLE lessons ADD COLUMN stability_turns REAL NOT NULL DEFAULT 30.0;")
            if "last_fired_turn" not in existing_cols:
                self._conn.execute("ALTER TABLE lessons ADD COLUMN last_fired_turn INTEGER NOT NULL DEFAULT 0;")
            if "miss_count" not in existing_cols:
                self._conn.execute("ALTER TABLE lessons ADD COLUMN miss_count INTEGER NOT NULL DEFAULT 0;")
            if "custom_threshold" not in existing_cols:
                self._conn.execute("ALTER TABLE lessons ADD COLUMN custom_threshold REAL;")
            if "model_scope" not in existing_cols:
                self._conn.execute("ALTER TABLE lessons ADD COLUMN model_scope TEXT NOT NULL DEFAULT 'all';")
            self._conn.execute("CREATE INDEX IF NOT EXISTS idx_lessons_project ON lessons(project_id);")
            self._conn.execute("CREATE INDEX IF NOT EXISTS idx_lessons_model_scope ON lessons(model_scope);")
            # Ensure default "global" project always exists.
            self._conn.execute(
                """
                INSERT OR IGNORE INTO projects (
                    project_id, name, fade_mode, active_turns,
                    initial_stability_turns, growth_factor, max_stability_turns,
                    archive_threshold, created_at, metadata_json
                ) VALUES ('global', 'Global', 'fade_unused', 0, 30.0, 1.5, 1000.0, 0.15, ?, '{}')
                """,
                (time.time(),),
            )
            if self._enable_fts:
                try:
                    self._conn.execute(
                        """
                        CREATE VIRTUAL TABLE IF NOT EXISTS lessons_fts USING fts5(
                            lesson_id UNINDEXED,
                            rule,
                            applicable_text,
                            near_miss_text
                        );
                        """
                    )
                    self._has_fts5 = True
                    # Backfill any pre-existing legacy rows missing from lessons_fts.
                    missing_fts = self._conn.execute(
                        """
                        SELECT l.* FROM lessons l
                        WHERE NOT EXISTS (
                            SELECT 1 FROM lessons_fts f WHERE f.lesson_id = l.lesson_id
                        )
                        """
                    ).fetchall()
                    for row in missing_fts:
                        self._upsert_fts(self._row_to_lesson(row))
                except sqlite3.OperationalError:
                    self._has_fts5 = False
            else:
                self._has_fts5 = False
            self._conn.commit()

    def _upsert_fts(self, lesson: StoredLesson) -> None:
        if not self._has_fts5:
            return
        self._conn.execute("DELETE FROM lessons_fts WHERE lesson_id = ?", (lesson.lesson_id,))
        self._conn.execute(
            "INSERT INTO lessons_fts(lesson_id, rule, applicable_text, near_miss_text) VALUES (?, ?, ?, ?)",
            (
                lesson.lesson_id,
                lesson.rule,
                " ".join(lesson.applicable),
                " ".join(lesson.near_miss),
            ),
        )

    @staticmethod
    def _row_to_lesson(row: sqlite3.Row) -> StoredLesson:
        return StoredLesson(
            lesson_id=str(row["lesson_id"]),
            rule=str(row["rule"]),
            memory_type=str(row["memory_type"]),
            status=str(row["status"]),
            pinned=bool(row["pinned"]),
            created_at=float(row["created_at"]),
            last_fired_at=(None if row["last_fired_at"] is None else float(row["last_fired_at"])),
            fire_count=int(row["fire_count"]),
            pushback_count=int(row["pushback_count"]),
            superseded_by=(None if row["superseded_by"] is None else str(row["superseded_by"])),
            reason=str(row["reason"]),
            applicable=list(json.loads(row["applicable_json"] or "[]")),
            near_miss=list(json.loads(row["near_miss_json"] or "[]")),
            metadata=dict(json.loads(row["metadata_json"] or "{}")),
            project_id=str(row["project_id"] or "global"),
            stability_turns=float(row["stability_turns"]),
            last_fired_turn=int(row["last_fired_turn"]),
            miss_count=int(row["miss_count"]),
            custom_threshold=(None if row["custom_threshold"] is None else float(row["custom_threshold"])),
            model_scope=str(row["model_scope"] or "all"),
        )

    @staticmethod
    def _row_to_project(row: sqlite3.Row) -> ProjectConfig:
        return ProjectConfig(
            project_id=str(row["project_id"]),
            name=str(row["name"]),
            fade_mode=str(row["fade_mode"]),
            active_turns=int(row["active_turns"]),
            initial_stability_turns=float(row["initial_stability_turns"]),
            growth_factor=float(row["growth_factor"]),
            max_stability_turns=float(row["max_stability_turns"]),
            archive_threshold=float(row["archive_threshold"]),
            created_at=float(row["created_at"]),
            metadata=dict(json.loads(row["metadata_json"] or "{}")),
        )

    def put_project(self, cfg: ProjectConfig) -> ProjectConfig:
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO projects (
                    project_id, name, fade_mode, active_turns,
                    initial_stability_turns, growth_factor, max_stability_turns,
                    archive_threshold, created_at, metadata_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(project_id) DO UPDATE SET
                    name = excluded.name,
                    fade_mode = excluded.fade_mode,
                    active_turns = excluded.active_turns,
                    initial_stability_turns = excluded.initial_stability_turns,
                    growth_factor = excluded.growth_factor,
                    max_stability_turns = excluded.max_stability_turns,
                    archive_threshold = excluded.archive_threshold,
                    metadata_json = excluded.metadata_json
                """,
                (
                    cfg.project_id,
                    cfg.name,
                    cfg.fade_mode,
                    int(cfg.active_turns),
                    float(cfg.initial_stability_turns),
                    float(cfg.growth_factor),
                    float(cfg.max_stability_turns),
                    float(cfg.archive_threshold),
                    float(cfg.created_at),
                    json.dumps(cfg.metadata, ensure_ascii=False),
                ),
            )
            self._conn.commit()
            return cfg

    def get_project(self, project_id: str) -> ProjectConfig | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM projects WHERE project_id = ?", (str(project_id),)
            ).fetchone()
            return None if row is None else self._row_to_project(row)

    def list_projects(self) -> list[ProjectConfig]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM projects ORDER BY CASE WHEN project_id='global' THEN 0 ELSE 1 END, project_id ASC"
            ).fetchall()
            return [self._row_to_project(r) for r in rows]

    def increment_project_turn(self, project_id: str, delta: int = 1) -> int:
        pid = str(project_id or "global")
        with self._lock:
            if self.get_project(pid) is None:
                self.put_project(ProjectConfig(project_id=pid, name=pid.title()))
            self._conn.execute(
                "UPDATE projects SET active_turns = MAX(0, active_turns + ?) WHERE project_id = ?",
                (int(delta), pid),
            )
            self._conn.commit()
            row = self._conn.execute(
                "SELECT active_turns FROM projects WHERE project_id = ?", (pid,)
            ).fetchone()
            return int(row["active_turns"]) if row is not None else 0

    @property
    def has_fts5(self) -> bool:
        return self._has_fts5

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def __enter__(self) -> "SQLiteLessonStore":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def put(self, lesson: StoredLesson) -> None:
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO lessons (
                    lesson_id, rule, memory_type, status, pinned,
                    created_at, last_fired_at, fire_count, pushback_count,
                    superseded_by, reason, project_id, stability_turns, last_fired_turn,
                    miss_count, custom_threshold, model_scope,
                    applicable_json, near_miss_json, metadata_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(lesson_id) DO UPDATE SET
                    rule = excluded.rule,
                    memory_type = excluded.memory_type,
                    status = excluded.status,
                    pinned = excluded.pinned,
                    created_at = excluded.created_at,
                    last_fired_at = excluded.last_fired_at,
                    fire_count = excluded.fire_count,
                    pushback_count = excluded.pushback_count,
                    superseded_by = excluded.superseded_by,
                    reason = excluded.reason,
                    project_id = excluded.project_id,
                    stability_turns = excluded.stability_turns,
                    last_fired_turn = excluded.last_fired_turn,
                    miss_count = excluded.miss_count,
                    custom_threshold = excluded.custom_threshold,
                    model_scope = excluded.model_scope,
                    applicable_json = excluded.applicable_json,
                    near_miss_json = excluded.near_miss_json,
                    metadata_json = excluded.metadata_json
                """,
                (
                    lesson.lesson_id,
                    lesson.rule,
                    lesson.memory_type,
                    lesson.status,
                    int(lesson.pinned),
                    float(lesson.created_at),
                    lesson.last_fired_at,
                    int(lesson.fire_count),
                    int(lesson.pushback_count),
                    lesson.superseded_by,
                    lesson.reason,
                    lesson.project_id,
                    float(lesson.stability_turns),
                    int(lesson.last_fired_turn),
                    int(lesson.miss_count),
                    lesson.custom_threshold,
                    lesson.model_scope,
                    json.dumps(lesson.applicable, ensure_ascii=False),
                    json.dumps(lesson.near_miss, ensure_ascii=False),
                    json.dumps(lesson.metadata, ensure_ascii=False),
                ),
            )
            self._upsert_fts(lesson)
            self._conn.commit()

    def get(self, lesson_id: str) -> StoredLesson | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM lessons WHERE lesson_id = ?", (lesson_id,)
            ).fetchone()
            return None if row is None else self._row_to_lesson(row)

    def list_lessons(
        self,
        *,
        status: str | None = None,
        memory_type: str | None = None,
        pinned: bool | None = None,
        project_id: str | None = None,
        include_global: bool = False,
        model_fingerprint: str | None = None,
    ) -> list[StoredLesson]:
        clauses: list[str] = []
        params: list[Any] = []
        if status is not None:
            clauses.append("status = ?")
            params.append(str(status))
        if memory_type is not None:
            clauses.append("memory_type = ?")
            params.append(str(memory_type))
        if pinned is not None:
            clauses.append("pinned = ?")
            params.append(int(bool(pinned)))
        if project_id is not None:
            if include_global and project_id != "global":
                clauses.append("project_id IN (?, 'global')")
                params.append(str(project_id))
            else:
                clauses.append("project_id = ?")
                params.append(str(project_id))
        if model_fingerprint is not None:
            clauses.append("model_scope IN ('all', ?)")
            params.append(str(model_fingerprint))
        where = (" WHERE " + " AND ".join(clauses)) if clauses else ""
        with self._lock:
            rows = self._conn.execute(
                f"SELECT * FROM lessons{where} ORDER BY created_at ASC, lesson_id ASC",
                params,
            ).fetchall()
            return [self._row_to_lesson(r) for r in rows]

    def update_lifecycle(self, lesson_id: str, **fields: Any) -> StoredLesson:
        bad = set(fields.keys()) - _ALLOWED_LIFECYCLE_FIELDS
        if bad:
            raise ValueError(f"Unsupported lifecycle fields: {sorted(bad)}")
        if "status" in fields and fields["status"] not in LESSON_STATUSES:
            raise ValueError(f"Invalid status {fields['status']!r}")
        now = time.time()
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM lessons WHERE lesson_id = ?", (lesson_id,)
            ).fetchone()
            if row is None:
                lesson = StoredLesson(lesson_id=lesson_id, rule="", created_at=now)
                for k, v in fields.items():
                    setattr(lesson, k, v)
                self.put(lesson)
                return lesson
            if not fields:
                return self._row_to_lesson(row)
            sets: list[str] = []
            params: list[Any] = []
            for k, v in fields.items():
                sets.append(f"{k} = ?")
                params.append(int(bool(v)) if k == "pinned" else v)
            params.append(lesson_id)
            self._conn.execute(
                f"UPDATE lessons SET {', '.join(sets)} WHERE lesson_id = ?",
                params,
            )
            self._conn.commit()
            updated = self._conn.execute(
                "SELECT * FROM lessons WHERE lesson_id = ?", (lesson_id,)
            ).fetchone()
            assert updated is not None
            return self._row_to_lesson(updated)

    def record_fire_batch(self, lesson_ids: Sequence[str], *, ts: float | None = None) -> None:
        if not lesson_ids:
            return
        fire_ts = _now_ts(ts)
        with self._lock:
            for lid in lesson_ids:
                cur = self._conn.execute(
                    """
                    UPDATE lessons
                    SET fire_count = fire_count + 1,
                        last_fired_at = CASE
                            WHEN last_fired_at IS NULL OR last_fired_at < ? THEN ?
                            ELSE last_fired_at
                        END
                    WHERE lesson_id = ?
                    """,
                    (fire_ts, fire_ts, lid),
                )
                if cur.rowcount == 0:
                    self._conn.execute(
                        """
                        INSERT INTO lessons (lesson_id, rule, created_at, last_fired_at, fire_count)
                        VALUES (?, '', ?, ?, 1)
                        """,
                        (lid, fire_ts, fire_ts),
                    )
            self._conn.commit()

    def append_event(
        self,
        lesson_id: str,
        event_type: str,
        detail: dict[str, Any] | None = None,
        *,
        ts: float | None = None,
    ) -> None:
        ev_ts = _now_ts(ts)
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO lifecycle_events (lesson_id, event_type, ts, detail_json)
                VALUES (?, ?, ?, ?)
                """,
                (lesson_id, str(event_type), ev_ts, json.dumps(detail or {}, ensure_ascii=False)),
            )
            self._conn.commit()

    def list_events(self, lesson_id: str | None = None, *, limit: int = 100) -> list[dict[str, Any]]:
        lim = max(0, int(limit))
        with self._lock:
            if lesson_id is None:
                rows = self._conn.execute(
                    "SELECT id, lesson_id, event_type, ts, detail_json FROM lifecycle_events "
                    "ORDER BY ts DESC, id DESC LIMIT ?",
                    (lim,),
                ).fetchall()
            else:
                rows = self._conn.execute(
                    "SELECT id, lesson_id, event_type, ts, detail_json FROM lifecycle_events "
                    "WHERE lesson_id = ? ORDER BY ts DESC, id DESC LIMIT ?",
                    (lesson_id, lim),
                ).fetchall()
            return [
                {
                    "id": int(r["id"]),
                    "lesson_id": str(r["lesson_id"]),
                    "event_type": str(r["event_type"]),
                    "ts": float(r["ts"]),
                    "detail": dict(json.loads(r["detail_json"] or "{}")),
                }
                for r in rows
            ]

    def search(
        self,
        query: str,
        *,
        status: str | None = None,
        project_id: str | None = None,
        include_global: bool = False,
        model_fingerprint: str | None = None,
        limit: int = 20,
    ) -> list[StoredLesson]:
        q = query.strip()
        lim = max(0, int(limit))
        if not q or lim == 0:
            return []
        extra_clauses: list[str] = []
        extra_params: list[Any] = []
        if status is not None:
            extra_clauses.append("status = ?")
            extra_params.append(str(status))
        if project_id is not None:
            if include_global and project_id != "global":
                extra_clauses.append("project_id IN (?, 'global')")
                extra_params.append(str(project_id))
            else:
                extra_clauses.append("project_id = ?")
                extra_params.append(str(project_id))
        if model_fingerprint is not None:
            extra_clauses.append("model_scope IN ('all', ?)")
            extra_params.append(str(model_fingerprint))
        with self._lock:
            if self._has_fts5:
                toks = _FTS_TOKEN_RE.findall(q)
                if toks:
                    fts_query = " AND ".join(f'"{t}"*' for t in toks)
                    try:
                        extra_sql = (" AND " + " AND ".join(f"l.{c}" for c in extra_clauses)) if extra_clauses else ""
                        rows = self._conn.execute(
                            f"""
                            SELECT l.* FROM lessons_fts f
                            JOIN lessons l ON l.lesson_id = f.lesson_id
                            WHERE lessons_fts MATCH ?{extra_sql}
                            ORDER BY bm25(lessons_fts) LIMIT ?
                            """,
                            [fts_query, *extra_params, lim],
                        ).fetchall()
                        return [self._row_to_lesson(r) for r in rows]
                    except sqlite3.OperationalError:
                        pass
            like_q = f"%{q}%"
            extra_sql = (" AND " + " AND ".join(extra_clauses)) if extra_clauses else ""
            rows = self._conn.execute(
                f"""
                SELECT * FROM lessons
                WHERE (rule LIKE ? OR applicable_json LIKE ? OR near_miss_json LIKE ? OR lesson_id LIKE ?){extra_sql}
                ORDER BY fire_count DESC, lesson_id ASC LIMIT ?
                """,
                [like_q, like_q, like_q, like_q, *extra_params, lim],
            ).fetchall()
            return [self._row_to_lesson(r) for r in rows]

    def put_artifact_ref(self, ref: CompiledArtifactRef) -> None:
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO compiled_artifacts (
                    lesson_id, model_id, layer_id, artifact_path, sha256,
                    format, updated_at, metadata_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(lesson_id, model_id, layer_id) DO UPDATE SET
                    artifact_path = excluded.artifact_path,
                    sha256 = excluded.sha256,
                    format = excluded.format,
                    updated_at = excluded.updated_at,
                    metadata_json = excluded.metadata_json
                """,
                (
                    ref.lesson_id,
                    ref.model_id,
                    int(ref.layer_id),
                    ref.artifact_path,
                    ref.sha256,
                    ref.format,
                    float(ref.updated_at),
                    json.dumps(ref.metadata, ensure_ascii=False),
                ),
            )
            self._conn.commit()

    def get_artifact_refs(
        self,
        *,
        lesson_id: str | None = None,
        model_id: str | None = None,
        layer_id: int | None = None,
    ) -> list[CompiledArtifactRef]:
        clauses: list[str] = []
        params: list[Any] = []
        if lesson_id is not None:
            clauses.append("lesson_id = ?")
            params.append(str(lesson_id))
        if model_id is not None:
            clauses.append("model_id = ?")
            params.append(str(model_id))
        if layer_id is not None:
            clauses.append("layer_id = ?")
            params.append(int(layer_id))
        where = (" WHERE " + " AND ".join(clauses)) if clauses else ""
        with self._lock:
            rows = self._conn.execute(
                f"SELECT * FROM compiled_artifacts{where} ORDER BY lesson_id, model_id, layer_id",
                params,
            ).fetchall()
            return [
                CompiledArtifactRef(
                    lesson_id=str(r["lesson_id"]),
                    model_id=str(r["model_id"]),
                    layer_id=int(r["layer_id"]),
                    artifact_path=str(r["artifact_path"]),
                    sha256=str(r["sha256"]),
                    format=str(r["format"]),
                    updated_at=float(r["updated_at"]),
                    metadata=dict(json.loads(r["metadata_json"] or "{}")),
                )
                for r in rows
            ]

    def export_jsonl(self, path: str | pathlib.Path) -> int:
        lessons = self.list_lessons()
        lines = [json.dumps(ls.to_dict(), ensure_ascii=False) for ls in lessons]
        _atomic_write_text(pathlib.Path(path), "\n".join(lines) + ("\n" if lines else ""))
        return len(lessons)

    def import_jsonl(self, path: str | pathlib.Path) -> int:
        p = pathlib.Path(path)
        if not p.exists():
            return 0
        count = 0
        now = time.time()
        with self._lock:
            for raw_line in p.read_text(encoding="utf-8").splitlines():
                stripped = raw_line.strip()
                if not stripped or stripped.startswith("#"):
                    continue
                obj = json.loads(stripped)
                if not isinstance(obj, dict):
                    continue
                lesson = StoredLesson.from_dict(obj, default_ts=now)
                self.put(lesson)
                count += 1
        return count


class JsonlLessonStore:
    """Flat-file ``lessons.jsonl`` implementation of ``LessonStore`` (atomic replace)."""

    def __init__(self, path: str | pathlib.Path) -> None:
        self.path = pathlib.Path(path)
        self._projects_path = pathlib.Path(str(self.path) + ".projects.json")
        self._lock = threading.RLock()
        self._lessons: dict[str, StoredLesson] = {}
        self._projects: dict[str, ProjectConfig] = {"global": ProjectConfig(project_id="global", name="Global")}
        self._events: list[dict[str, Any]] = []
        self._load()

    def _load(self) -> None:
        with self._lock:
            self._lessons.clear()
            if self._projects_path.exists():
                try:
                    raw_p = json.loads(self._projects_path.read_text(encoding="utf-8"))
                    if isinstance(raw_p, dict):
                        self._projects = {str(k): ProjectConfig.from_dict(v) for k, v in raw_p.items()}
                except json.JSONDecodeError:
                    pass
            if "global" not in self._projects:
                self._projects["global"] = ProjectConfig(project_id="global", name="Global")
            if not self.path.exists():
                return
            now = time.time()
            for raw_line in self.path.read_text(encoding="utf-8").splitlines():
                stripped = raw_line.strip()
                if not stripped or stripped.startswith("#"):
                    continue
                try:
                    obj = json.loads(stripped)
                except json.JSONDecodeError:
                    continue
                if not isinstance(obj, dict):
                    continue
                ls = StoredLesson.from_dict(obj, default_ts=now)
                self._lessons[ls.lesson_id] = ls

    def _flush_projects(self) -> None:
        _atomic_write_text(
            self._projects_path,
            json.dumps({pid: p.to_dict() for pid, p in self._projects.items()}, indent=2, ensure_ascii=False) + "\n",
        )

    def put_project(self, cfg: ProjectConfig) -> ProjectConfig:
        with self._lock:
            self._projects[cfg.project_id] = cfg
            self._flush_projects()
            return cfg

    def get_project(self, project_id: str) -> ProjectConfig | None:
        with self._lock:
            return self._projects.get(str(project_id))

    def list_projects(self) -> list[ProjectConfig]:
        with self._lock:
            return sorted(self._projects.values(), key=lambda p: (0 if p.project_id == "global" else 1, p.project_id))

    def increment_project_turn(self, project_id: str, delta: int = 1) -> int:
        pid = str(project_id or "global")
        with self._lock:
            proj = self._projects.get(pid)
            if proj is None:
                proj = ProjectConfig(project_id=pid, name=pid.title())
                self._projects[pid] = proj
            proj.active_turns = max(0, int(proj.active_turns) + int(delta))
            self._flush_projects()
            return proj.active_turns

    def _flush(self) -> None:
        lines = [json.dumps(ls.to_dict(), ensure_ascii=False) for ls in self._lessons.values()]
        _atomic_write_text(self.path, "\n".join(lines) + ("\n" if lines else ""))

    def put(self, lesson: StoredLesson) -> None:
        with self._lock:
            self._lessons[lesson.lesson_id] = lesson
            self._flush()

    def get(self, lesson_id: str) -> StoredLesson | None:
        with self._lock:
            return self._lessons.get(lesson_id)

    def list_lessons(
        self,
        *,
        status: str | None = None,
        memory_type: str | None = None,
        pinned: bool | None = None,
        project_id: str | None = None,
        include_global: bool = False,
        model_fingerprint: str | None = None,
    ) -> list[StoredLesson]:
        with self._lock:
            out: list[StoredLesson] = []
            for ls in self._lessons.values():
                if status is not None and ls.status != status:
                    continue
                if memory_type is not None and ls.memory_type != memory_type:
                    continue
                if pinned is not None and ls.pinned != bool(pinned):
                    continue
                if project_id is not None:
                    if include_global and project_id != "global":
                        if ls.project_id not in (project_id, "global"):
                            continue
                    elif ls.project_id != project_id:
                        continue
                if model_fingerprint is not None and ls.model_scope not in ("all", model_fingerprint):
                    continue
                out.append(ls)
            out.sort(key=lambda x: (x.created_at, x.lesson_id))
            return out

    def update_lifecycle(self, lesson_id: str, **fields: Any) -> StoredLesson:
        bad = set(fields.keys()) - _ALLOWED_LIFECYCLE_FIELDS
        if bad:
            raise ValueError(f"Unsupported lifecycle fields: {sorted(bad)}")
        if "status" in fields and fields["status"] not in LESSON_STATUSES:
            raise ValueError(f"Invalid status {fields['status']!r}")
        with self._lock:
            ls = self._lessons.get(lesson_id)
            if ls is None:
                ls = StoredLesson(lesson_id=lesson_id, rule="")
                self._lessons[lesson_id] = ls
            for k, v in fields.items():
                setattr(ls, k, bool(v) if k == "pinned" else v)
            self._flush()
            return ls

    def record_fire_batch(self, lesson_ids: Sequence[str], *, ts: float | None = None) -> None:
        if not lesson_ids:
            return
        fire_ts = _now_ts(ts)
        with self._lock:
            for lid in lesson_ids:
                ls = self._lessons.get(lid)
                if ls is None:
                    ls = StoredLesson(lesson_id=lid, rule="", created_at=fire_ts)
                    self._lessons[lid] = ls
                ls.fire_count += 1
                if ls.last_fired_at is None or fire_ts > ls.last_fired_at:
                    ls.last_fired_at = fire_ts
            self._flush()

    def append_event(
        self,
        lesson_id: str,
        event_type: str,
        detail: dict[str, Any] | None = None,
        *,
        ts: float | None = None,
    ) -> None:
        ev_ts = _now_ts(ts)
        with self._lock:
            self._events.append(
                {
                    "id": len(self._events) + 1,
                    "lesson_id": str(lesson_id),
                    "event_type": str(event_type),
                    "ts": ev_ts,
                    "detail": dict(detail or {}),
                }
            )

    def list_events(self, lesson_id: str | None = None, *, limit: int = 100) -> list[dict[str, Any]]:
        lim = max(0, int(limit))
        with self._lock:
            items = (
                self._events
                if lesson_id is None
                else [e for e in self._events if e["lesson_id"] == lesson_id]
            )
            return list(reversed(items))[:lim]

    def search(
        self,
        query: str,
        *,
        status: str | None = None,
        project_id: str | None = None,
        include_global: bool = False,
        model_fingerprint: str | None = None,
        limit: int = 20,
    ) -> list[StoredLesson]:
        q = query.strip().lower()
        lim = max(0, int(limit))
        if not q or lim == 0:
            return []
        terms = [t for t in _FTS_TOKEN_RE.findall(q)] or [q]
        with self._lock:
            hits: list[StoredLesson] = []
            for ls in self._lessons.values():
                if status is not None and ls.status != status:
                    continue
                if project_id is not None:
                    if include_global and project_id != "global":
                        if ls.project_id not in (project_id, "global"):
                            continue
                    elif ls.project_id != project_id:
                        continue
                if model_fingerprint is not None and ls.model_scope not in ("all", model_fingerprint):
                    continue
                hay = " ".join([ls.lesson_id, ls.rule, " ".join(ls.applicable), " ".join(ls.near_miss)]).lower()
                if all(t in hay for t in terms):
                    hits.append(ls)
            hits.sort(key=lambda x: (-x.fire_count, x.lesson_id))
            return hits[:lim]
