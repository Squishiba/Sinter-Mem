# SPDX-License-Identifier: Apache-2.0
"""Multi-User Per-User Encrypted Vaults (AES-256-GCM + scrypt).

Zero custom cryptography:
- Key derivation via stdlib ``hashlib.scrypt``.
- Authenticated encryption via lazy-imported
  ``cryptography.hazmat.primitives.ciphers.aead.AESGCM`` (fresh 12-byte
  ``os.urandom(12)`` nonce + per-field AAD binding).
- Encrypted SQLite stores disable FTS5 so zero plaintext ever lands on disk.
- Core Sinter stays importable without ``cryptography`` when encryption is off.
"""

from __future__ import annotations

import base64
from dataclasses import dataclass, field
import hashlib
import hmac
import json
import os
import pathlib
import re
import secrets
import threading
import time
from typing import Any, Sequence

from .lifecycle import MemoryLifecycleManager
from .skills import SkillRouter
from .state_snapshot import UnifiedStateSnapshot
from .store import CompiledArtifactRef, ProjectConfig, SQLiteLessonStore, StoredLesson

_MAGIC = b"SNTRENC1"
_NONCE_LEN = 12
_TEXT_PREFIX = "enc:v1:"
_USER_ID_RE = re.compile(r"^[a-zA-Z0-9_-]{1,48}$")
_SCRYPT_N = 16384
_SCRYPT_R = 8
_SCRYPT_P = 1


def _scrypt_derive(secret: str, salt: bytes, *, n: int = _SCRYPT_N, r: int = _SCRYPT_R, p: int = _SCRYPT_P) -> bytes:
    maxmem = max(32 * 1024 * 1024, 256 * n * r)
    return hashlib.scrypt(
        secret.encode("utf-8"),
        salt=salt,
        n=int(n),
        r=int(r),
        p=int(p),
        maxmem=maxmem,
        dklen=32,
    )


def _chmod_safe(path: pathlib.Path, mode: int) -> None:
    try:
        os.chmod(str(path), mode)
    except OSError:
        pass


def _atomic_write_json_private(path: pathlib.Path, data: Any) -> pathlib.Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    _chmod_safe(path.parent, 0o700)
    tmp = path.with_suffix(path.suffix + f".tmp.{os.getpid()}.{threading.get_ident()}")
    raw = (json.dumps(data, indent=2, ensure_ascii=False) + "\n").encode("utf-8")
    fd = os.open(str(tmp), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    try:
        os.write(fd, raw)
    finally:
        os.close(fd)
    os.replace(tmp, path)
    _chmod_safe(path, 0o600)
    return path


class VaultCrypto:
    """AES-256-GCM authenticated encryption backed by a mutable, zeroizable key."""

    def __init__(self, key_bytes: bytes | bytearray) -> None:
        if len(key_bytes) != 32:
            raise ValueError(f"AES-256-GCM requires a 32-byte key, got {len(key_bytes)}")
        self._key = bytearray(key_bytes)
        self._locked = False
        self._lock = threading.RLock()

    @classmethod
    def from_secret(
        cls,
        secret: str,
        salt: bytes,
        *,
        n: int = _SCRYPT_N,
        r: int = _SCRYPT_R,
        p: int = _SCRYPT_P,
    ) -> "VaultCrypto":
        return cls(_scrypt_derive(secret, salt, n=n, r=r, p=p))

    def _get_aead(self):
        if self._locked:
            raise RuntimeError("VaultCrypto is locked / zeroized")
        from cryptography.hazmat.primitives.ciphers.aead import AESGCM
        return AESGCM(bytes(self._key))

    def encrypt_bytes(self, plaintext: bytes, aad: bytes = b"") -> bytes:
        with self._lock:
            aead = self._get_aead()
            nonce = os.urandom(_NONCE_LEN)
            ct = aead.encrypt(nonce, plaintext, aad or None)
            return _MAGIC + nonce + ct

    def decrypt_bytes(self, blob: bytes, aad: bytes = b"") -> bytes:
        with self._lock:
            aead = self._get_aead()
            if len(blob) < len(_MAGIC) + _NONCE_LEN + 16:
                raise ValueError("Ciphertext blob truncated or malformed")
            if blob[: len(_MAGIC)] != _MAGIC:
                raise ValueError("Invalid ciphertext magic header")
            nonce = blob[len(_MAGIC) : len(_MAGIC) + _NONCE_LEN]
            ct = blob[len(_MAGIC) + _NONCE_LEN :]
            try:
                return aead.decrypt(nonce, ct, aad or None)
            except Exception as exc:
                raise ValueError("Decryption failed: wrong key, AAD mismatch, or tampered data") from exc

    def encrypt_text(self, text: str, aad: str = "") -> str:
        blob = self.encrypt_bytes(text.encode("utf-8"), aad.encode("utf-8"))
        return _TEXT_PREFIX + base64.urlsafe_b64encode(blob).decode("ascii")

    def decrypt_text(self, token: str, aad: str = "", *, allow_plaintext: bool = False) -> str:
        if not token.startswith(_TEXT_PREFIX):
            if allow_plaintext:
                return token
            raise ValueError("Missing enc:v1: ciphertext prefix")
        b64 = token[len(_TEXT_PREFIX) :]
        try:
            blob = base64.urlsafe_b64decode(b64.encode("ascii"))
        except Exception as exc:
            raise ValueError("Invalid base64 ciphertext token") from exc
        return self.decrypt_bytes(blob, aad.encode("utf-8")).decode("utf-8")

    def zeroize(self) -> None:
        with self._lock:
            for i in range(len(self._key)):
                self._key[i] = 0
            self._locked = True

    @property
    def is_locked(self) -> bool:
        return self._locked


def _is_enc_token(val: Any) -> bool:
    return isinstance(val, str) and val.startswith(_TEXT_PREFIX)


class EncryptedLessonStore:
    """Field-encrypted wrapper around ``SQLiteLessonStore(enable_fts=False)``."""

    def __init__(self, db_path: str | pathlib.Path, crypto: VaultCrypto, *, user_id: str) -> None:
        self.path = str(db_path)
        self.user_id = str(user_id)
        self.crypto = crypto
        self._inner = SQLiteLessonStore(db_path, enable_fts=False)
        if self.path != ":memory:":
            _chmod_safe(pathlib.Path(self.path), 0o600)

    def _aad(self, lesson_id: str, field_name: str) -> str:
        return f"{self.user_id}:{lesson_id}:{field_name}"

    def _encrypt_lesson(self, lesson: StoredLesson, crypto: VaultCrypto | None = None) -> StoredLesson:
        c = crypto if crypto is not None else self.crypto
        enc_rule = c.encrypt_text(lesson.rule, self._aad(lesson.lesson_id, "rule"))
        enc_app = [c.encrypt_text(json.dumps(lesson.applicable, ensure_ascii=False), self._aad(lesson.lesson_id, "applicable"))]
        enc_nm = [c.encrypt_text(json.dumps(lesson.near_miss, ensure_ascii=False), self._aad(lesson.lesson_id, "near_miss"))]
        enc_meta = {"_enc": c.encrypt_text(json.dumps(lesson.metadata, ensure_ascii=False), self._aad(lesson.lesson_id, "metadata"))}
        enc_reason = (
            c.encrypt_text(lesson.reason, self._aad(lesson.lesson_id, "reason"))
            if lesson.reason
            else ""
        )
        return StoredLesson(
            lesson_id=lesson.lesson_id,
            rule=enc_rule,
            memory_type=lesson.memory_type,
            status=lesson.status,
            pinned=lesson.pinned,
            created_at=lesson.created_at,
            last_fired_at=lesson.last_fired_at,
            fire_count=lesson.fire_count,
            pushback_count=lesson.pushback_count,
            superseded_by=lesson.superseded_by,
            reason=enc_reason,
            applicable=enc_app,
            near_miss=enc_nm,
            metadata=enc_meta,
            project_id=lesson.project_id,
            stability_turns=lesson.stability_turns,
            last_fired_turn=lesson.last_fired_turn,
            miss_count=lesson.miss_count,
            custom_threshold=lesson.custom_threshold,
            model_scope=lesson.model_scope,
        )

    def _decrypt_lesson(self, raw: StoredLesson, crypto: VaultCrypto | None = None) -> StoredLesson:
        c = crypto if crypto is not None else self.crypto
        rule = c.decrypt_text(raw.rule, self._aad(raw.lesson_id, "rule"), allow_plaintext=False) if raw.rule else ""
        if len(raw.applicable) == 1 and _is_enc_token(raw.applicable[0]):
            applicable = list(json.loads(c.decrypt_text(raw.applicable[0], self._aad(raw.lesson_id, "applicable"))))
        else:
            applicable = list(raw.applicable)
        if len(raw.near_miss) == 1 and _is_enc_token(raw.near_miss[0]):
            near_miss = list(json.loads(c.decrypt_text(raw.near_miss[0], self._aad(raw.lesson_id, "near_miss"))))
        else:
            near_miss = list(raw.near_miss)
        if isinstance(raw.metadata, dict) and "_enc" in raw.metadata and _is_enc_token(raw.metadata["_enc"]):
            metadata = dict(json.loads(c.decrypt_text(raw.metadata["_enc"], self._aad(raw.lesson_id, "metadata"))))
        else:
            metadata = dict(raw.metadata)
        reason = (
            c.decrypt_text(raw.reason, self._aad(raw.lesson_id, "reason"), allow_plaintext=True)
            if raw.reason
            else ""
        )
        return StoredLesson(
            lesson_id=raw.lesson_id,
            rule=rule,
            memory_type=raw.memory_type,
            status=raw.status,
            pinned=raw.pinned,
            created_at=raw.created_at,
            last_fired_at=raw.last_fired_at,
            fire_count=raw.fire_count,
            pushback_count=raw.pushback_count,
            superseded_by=raw.superseded_by,
            reason=reason,
            applicable=applicable,
            near_miss=near_miss,
            metadata=metadata,
            project_id=raw.project_id,
            stability_turns=raw.stability_turns,
            last_fired_turn=raw.last_fired_turn,
            miss_count=raw.miss_count,
            custom_threshold=raw.custom_threshold,
            model_scope=raw.model_scope,
        )

    def close(self) -> None:
        self._inner.close()

    def __enter__(self) -> "EncryptedLessonStore":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def put(self, lesson: StoredLesson) -> None:
        self._inner.put(self._encrypt_lesson(lesson))

    def get(self, lesson_id: str) -> StoredLesson | None:
        raw = self._inner.get(lesson_id)
        return None if raw is None else self._decrypt_lesson(raw)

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
        raws = self._inner.list_lessons(
            status=status,
            memory_type=memory_type,
            pinned=pinned,
            project_id=project_id,
            include_global=include_global,
            model_fingerprint=model_fingerprint,
        )
        return [self._decrypt_lesson(r) for r in raws]

    def update_lifecycle(self, lesson_id: str, **fields: Any) -> StoredLesson:
        fwd = dict(fields)
        if "reason" in fwd and fwd["reason"]:
            r_val = str(fwd["reason"])
            if not _is_enc_token(r_val):
                fwd["reason"] = self.crypto.encrypt_text(r_val, self._aad(lesson_id, "reason"))
        raw = self._inner.update_lifecycle(lesson_id, **fwd)
        return self._decrypt_lesson(raw)

    def record_fire_batch(self, lesson_ids: Sequence[str], *, ts: float | None = None) -> None:
        self._inner.record_fire_batch(lesson_ids, ts=ts)

    def append_event(
        self,
        lesson_id: str,
        event_type: str,
        detail: dict[str, Any] | None = None,
        *,
        ts: float | None = None,
    ) -> None:
        aad = self._aad(lesson_id, f"event:{event_type}")
        enc_detail = {"_enc": self.crypto.encrypt_text(json.dumps(detail or {}, ensure_ascii=False), aad)}
        self._inner.append_event(lesson_id, event_type, detail=enc_detail, ts=ts)

    def list_events(self, lesson_id: str | None = None, *, limit: int = 100) -> list[dict[str, Any]]:
        raws = self._inner.list_events(lesson_id=lesson_id, limit=limit)
        out: list[dict[str, Any]] = []
        for ev in raws:
            det = ev.get("detail") or {}
            if isinstance(det, dict) and "_enc" in det and _is_enc_token(det["_enc"]):
                aad = self._aad(ev["lesson_id"], f"event:{ev['event_type']}")
                det = dict(json.loads(self.crypto.decrypt_text(det["_enc"], aad)))
            out.append({**ev, "detail": det})
        return out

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
        candidates = self.list_lessons(
            status=status,
            project_id=project_id,
            include_global=include_global,
            model_fingerprint=model_fingerprint,
        )
        hits: list[StoredLesson] = []
        for ls in candidates:
            hay = " ".join([ls.lesson_id, ls.rule, " ".join(ls.applicable), " ".join(ls.near_miss)]).lower()
            if q in hay:
                hits.append(ls)
        hits.sort(key=lambda x: (-x.fire_count, x.lesson_id))
        return hits[:lim]

    def put_project(self, cfg: ProjectConfig) -> ProjectConfig:
        return self._inner.put_project(cfg)

    def get_project(self, project_id: str) -> ProjectConfig | None:
        return self._inner.get_project(project_id)

    def list_projects(self) -> list[ProjectConfig]:
        return self._inner.list_projects()

    def increment_project_turn(self, project_id: str, delta: int = 1) -> int:
        return self._inner.increment_project_turn(project_id, delta=delta)

    def put_artifact_ref(self, ref: CompiledArtifactRef) -> None:
        self._inner.put_artifact_ref(ref)

    def get_artifact_refs(
        self,
        *,
        lesson_id: str | None = None,
        model_id: str | None = None,
        layer_id: int | None = None,
    ) -> list[CompiledArtifactRef]:
        return self._inner.get_artifact_refs(lesson_id=lesson_id, model_id=model_id, layer_id=layer_id)

    def export_jsonl(self, path: str | pathlib.Path) -> int:
        lessons = self.list_lessons()
        p = pathlib.Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        lines = [json.dumps(ls.to_dict(), ensure_ascii=False) for ls in lessons]
        p.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
        return len(lessons)

    def import_jsonl(self, path: str | pathlib.Path) -> int:
        p = pathlib.Path(path)
        if not p.exists():
            return 0
        count = 0
        now = time.time()
        for raw_line in p.read_text(encoding="utf-8").splitlines():
            s = raw_line.strip()
            if not s or s.startswith("#"):
                continue
            obj = json.loads(s)
            if isinstance(obj, dict):
                self.put(StoredLesson.from_dict(obj, default_ts=now))
                count += 1
        return count

    def reencrypt_in_place(self, new_crypto: VaultCrypto) -> int:
        """Decrypt all lessons & lifecycle events under current key and re-encrypt under ``new_crypto``."""
        with self._inner._lock:
            raw_lessons = self._inner.list_lessons()
            dec_lessons = [self._decrypt_lesson(r, self.crypto) for r in raw_lessons]
            ev_rows = self._inner._conn.execute(
                "SELECT id, lesson_id, event_type, detail_json FROM lifecycle_events"
            ).fetchall()
            re_events: list[tuple[str, int]] = []
            for row in ev_rows:
                lid = str(row["lesson_id"])
                etype = str(row["event_type"])
                det = dict(json.loads(row["detail_json"] or "{}"))
                aad = self._aad(lid, f"event:{etype}")
                if "_enc" in det and _is_enc_token(det["_enc"]):
                    plain_json = self.crypto.decrypt_text(det["_enc"], aad)
                else:
                    plain_json = json.dumps(det, ensure_ascii=False)
                new_det = {"_enc": new_crypto.encrypt_text(plain_json, aad)}
                re_events.append((json.dumps(new_det, ensure_ascii=False), int(row["id"])))

            # Rewrite lessons & events in one atomic transaction.
            for dl in dec_lessons:
                el = self._encrypt_lesson(dl, new_crypto)
                self._inner._conn.execute(
                    """
                    UPDATE lessons SET rule = ?, applicable_json = ?, near_miss_json = ?,
                        metadata_json = ?, reason = ?
                    WHERE lesson_id = ?
                    """,
                    (
                        el.rule,
                        json.dumps(el.applicable, ensure_ascii=False),
                        json.dumps(el.near_miss, ensure_ascii=False),
                        json.dumps(el.metadata, ensure_ascii=False),
                        el.reason,
                        el.lesson_id,
                    ),
                )
            for new_json, ev_id in re_events:
                self._inner._conn.execute(
                    "UPDATE lifecycle_events SET detail_json = ? WHERE id = ?",
                    (new_json, ev_id),
                )
            self._inner._conn.commit()
            self.crypto = new_crypto
            return len(dec_lessons)


@dataclass
class UserVaultRecord:
    """Serialized user authentication & encryption-salt record (never stores raw tokens)."""

    user_id: str
    display_name: str
    role: str
    auth_salt_b64: str
    auth_hash_b64: str
    enc_salt_b64: str
    encrypted: bool = True
    disabled: bool = False
    created_at: float = field(default_factory=time.time)

    def to_dict(self) -> dict[str, Any]:
        return {
            "user_id": self.user_id,
            "display_name": self.display_name,
            "role": self.role,
            "auth_salt_b64": self.auth_salt_b64,
            "auth_hash_b64": self.auth_hash_b64,
            "enc_salt_b64": self.enc_salt_b64,
            "encrypted": bool(self.encrypted),
            "disabled": bool(self.disabled),
            "created_at": float(self.created_at),
        }

    def to_public_dict(self) -> dict[str, Any]:
        return {
            "user_id": self.user_id,
            "display_name": self.display_name,
            "role": self.role,
            "encrypted": bool(self.encrypted),
            "disabled": bool(self.disabled),
            "created_at": float(self.created_at),
        }

    @classmethod
    def from_dict(cls, obj: dict[str, Any]) -> "UserVaultRecord":
        return cls(
            user_id=str(obj["user_id"]),
            display_name=str(obj.get("display_name") or obj["user_id"]),
            role=str(obj.get("role", "user")),
            auth_salt_b64=str(obj["auth_salt_b64"]),
            auth_hash_b64=str(obj["auth_hash_b64"]),
            enc_salt_b64=str(obj["enc_salt_b64"]),
            encrypted=bool(obj.get("encrypted", True)),
            disabled=bool(obj.get("disabled", False)),
            created_at=float(obj.get("created_at", time.time())),
        )


@dataclass
class UnlockedUserSession:
    """In-memory unlocked per-user vault session (zeroized on idle eviction / lock)."""

    user_id: str
    role: str
    store: EncryptedLessonStore | SQLiteLessonStore
    lifecycle: MemoryLifecycleManager
    skill_router: SkillRouter
    snapshot_dir: pathlib.Path
    crypto: VaultCrypto | None
    last_used_at: float = field(default_factory=time.time)
    lock: threading.RLock = field(default_factory=threading.RLock)


class MultiUserVaultManager:
    """Manages isolated per-user encrypted vaults plus an optional shared read-only vault."""

    def __init__(
        self,
        vault_dir: str | pathlib.Path,
        *,
        idle_timeout_s: float = 1800.0,
        shared_vault_enabled: bool = True,
    ) -> None:
        self.vault_dir = pathlib.Path(vault_dir)
        self.users_json = self.vault_dir / "users.json"
        self.users_dir = self.vault_dir / "users"
        self.shared_dir = self.vault_dir / "shared"
        self.idle_timeout_s = float(idle_timeout_s)
        self.shared_vault_enabled = bool(shared_vault_enabled)
        self._lock = threading.RLock()
        self._sessions: dict[str, UnlockedUserSession] = {}
        self._shared_store: SQLiteLessonStore | None = None

        self.vault_dir.mkdir(parents=True, exist_ok=True)
        self.users_dir.mkdir(parents=True, exist_ok=True)
        _chmod_safe(self.vault_dir, 0o700)
        _chmod_safe(self.users_dir, 0o700)
        if self.shared_vault_enabled:
            self.shared_dir.mkdir(parents=True, exist_ok=True)
            _chmod_safe(self.shared_dir, 0o700)
        self._users: dict[str, UserVaultRecord] = self._load_users()

    def _load_users(self) -> dict[str, UserVaultRecord]:
        if not self.users_json.exists():
            return {}
        raw = json.loads(self.users_json.read_text(encoding="utf-8"))
        return {str(uid): UserVaultRecord.from_dict(obj) for uid, obj in (raw or {}).items()}

    def _save_users(self) -> None:
        _atomic_write_json_private(
            self.users_json,
            {uid: rec.to_dict() for uid, rec in self._users.items()},
        )

    def _user_paths(self, user_id: str) -> tuple[pathlib.Path, pathlib.Path, pathlib.Path]:
        udir = self.users_dir / user_id
        return udir, udir / "sinter.db", udir / "snapshots"

    def create_user(
        self,
        user_id: str,
        *,
        display_name: str = "",
        role: str = "user",
        encrypted: bool = True,
        token: str | None = None,
    ) -> tuple[UserVaultRecord, str]:
        if not _USER_ID_RE.match(user_id):
            raise ValueError(f"Invalid user_id {user_id!r}; must match [a-zA-Z0-9_-]{{1,48}}")
        if role not in ("user", "admin"):
            raise ValueError(f"Invalid role {role!r}; expected 'user' or 'admin'")
        with self._lock:
            if user_id in self._users:
                raise ValueError(f"User {user_id!r} already exists")
            raw_token = token if token is not None else f"sinter_{user_id}_{secrets.token_hex(24)}"
            auth_salt = os.urandom(16)
            auth_hash = _scrypt_derive(raw_token, auth_salt)
            enc_salt = os.urandom(16)
            rec = UserVaultRecord(
                user_id=user_id,
                display_name=display_name or user_id,
                role=role,
                auth_salt_b64=base64.b64encode(auth_salt).decode("ascii"),
                auth_hash_b64=base64.b64encode(auth_hash).decode("ascii"),
                enc_salt_b64=base64.b64encode(enc_salt).decode("ascii"),
                encrypted=bool(encrypted),
                disabled=False,
            )
            udir, db_path, snap_dir = self._user_paths(user_id)
            udir.mkdir(parents=True, exist_ok=True)
            snap_dir.mkdir(parents=True, exist_ok=True)
            _chmod_safe(udir, 0o700)
            _chmod_safe(snap_dir, 0o700)
            if encrypted:
                crypto = VaultCrypto.from_secret(raw_token, enc_salt)
                try:
                    store = EncryptedLessonStore(db_path, crypto, user_id=user_id)
                    store.close()
                finally:
                    crypto.zeroize()
            else:
                store = SQLiteLessonStore(db_path)
                store.close()
            _chmod_safe(db_path, 0o600)
            self._users[user_id] = rec
            self._save_users()
            return rec, raw_token

    def _verify_token(self, rec: UserVaultRecord, raw_token: str) -> bool:
        if rec.disabled:
            return False
        salt = base64.b64decode(rec.auth_salt_b64.encode("ascii"))
        expected = base64.b64decode(rec.auth_hash_b64.encode("ascii"))
        actual = _scrypt_derive(raw_token, salt)
        return hmac.compare_digest(actual, expected)

    def _match_user(self, raw_token: str) -> UserVaultRecord | None:
        if not raw_token:
            return None
        # Fast path for canonical sinter_<user_id>_<hex> tokens.
        if raw_token.startswith("sinter_"):
            rest = raw_token[len("sinter_") :]
            for uid, rec in self._users.items():
                if rest.startswith(uid + "_"):
                    return rec if self._verify_token(rec, raw_token) else None
        # Fallback scan for custom tokens.
        matched: UserVaultRecord | None = None
        for rec in self._users.values():
            if self._verify_token(rec, raw_token):
                matched = rec
        return matched

    def authenticate_and_unlock(self, raw_token: str) -> UnlockedUserSession:
        if not raw_token or not isinstance(raw_token, str):
            raise PermissionError("Missing or invalid token")
        with self._lock:
            self._users = self._load_users()
            rec = self._match_user(raw_token)
            if rec is None or rec.disabled:
                raise PermissionError("Unauthorized: invalid or disabled token")
            sess = self._sessions.get(rec.user_id)
            if sess is not None:
                sess.last_used_at = time.time()
                return sess
            _udir, db_path, snap_dir = self._user_paths(rec.user_id)
            crypto: VaultCrypto | None = None
            if rec.encrypted:
                enc_salt = base64.b64decode(rec.enc_salt_b64.encode("ascii"))
                crypto = VaultCrypto.from_secret(raw_token, enc_salt)
                store: EncryptedLessonStore | SQLiteLessonStore = EncryptedLessonStore(db_path, crypto, user_id=rec.user_id)
            else:
                store = SQLiteLessonStore(db_path)
            lifecycle = MemoryLifecycleManager(store=store)
            sr = SkillRouter(feature_dim=1, sensitivity="balanced")
            sess = UnlockedUserSession(
                user_id=rec.user_id,
                role=rec.role,
                store=store,
                lifecycle=lifecycle,
                skill_router=sr,
                snapshot_dir=snap_dir,
                crypto=crypto,
                last_used_at=time.time(),
            )
            self._sessions[rec.user_id] = sess
            return sess

    def rotate_token(self, user_id: str, old_token: str, new_token: str | None = None) -> str:
        with self._lock:
            self._users = self._load_users()
            rec = self._users.get(user_id)
            if rec is None or not self._verify_token(rec, old_token):
                raise PermissionError("Invalid user_id or old_token")
            eff_new = new_token if new_token is not None else f"sinter_{user_id}_{secrets.token_hex(24)}"
            new_auth_salt = os.urandom(16)
            new_auth_hash = _scrypt_derive(eff_new, new_auth_salt)
            new_enc_salt = os.urandom(16)

            self.lock_user(user_id)
            _udir, db_path, snap_dir = self._user_paths(user_id)
            if rec.encrypted:
                old_enc_salt = base64.b64decode(rec.enc_salt_b64.encode("ascii"))
                old_crypto = VaultCrypto.from_secret(old_token, old_enc_salt)
                new_crypto = VaultCrypto.from_secret(eff_new, new_enc_salt)
                try:
                    estore = EncryptedLessonStore(db_path, old_crypto, user_id=user_id)
                    try:
                        estore.reencrypt_in_place(new_crypto)
                    finally:
                        estore.close()
                    if snap_dir.exists():
                        for pt in sorted(snap_dir.rglob("*.pt")):
                            snap = UnifiedStateSnapshot.load(pt, crypto=old_crypto)
                            snap.save(pt, crypto=new_crypto)
                            _chmod_safe(pt, 0o600)
                finally:
                    old_crypto.zeroize()
                    new_crypto.zeroize()

            rec.auth_salt_b64 = base64.b64encode(new_auth_salt).decode("ascii")
            rec.auth_hash_b64 = base64.b64encode(new_auth_hash).decode("ascii")
            rec.enc_salt_b64 = base64.b64encode(new_enc_salt).decode("ascii")
            self._save_users()
            return eff_new

    def disable_user(self, user_id: str) -> None:
        with self._lock:
            self._users = self._load_users()
            rec = self._users.get(user_id)
            if rec is None:
                raise KeyError(f"Unknown user_id: {user_id!r}")
            rec.disabled = True
            self._save_users()
            self.lock_user(user_id)

    def enable_user(self, user_id: str) -> None:
        with self._lock:
            self._users = self._load_users()
            rec = self._users.get(user_id)
            if rec is None:
                raise KeyError(f"Unknown user_id: {user_id!r}")
            rec.disabled = False
            self._save_users()

    def list_users(self) -> list[dict[str, Any]]:
        with self._lock:
            self._users = self._load_users()
            return [self._users[uid].to_public_dict() for uid in sorted(self._users.keys())]

    def get_shared_store(self) -> SQLiteLessonStore | None:
        if not self.shared_vault_enabled:
            return None
        with self._lock:
            if self._shared_store is None:
                self.shared_dir.mkdir(parents=True, exist_ok=True)
                self._shared_store = SQLiteLessonStore(self.shared_dir / "sinter.db")
            return self._shared_store

    def merged_active_lessons(
        self,
        session: UnlockedUserSession,
        *,
        project_id: str = "global",
        include_global: bool = True,
        model_id: str = "",
        model_fingerprint: str = "",
    ) -> list[StoredLesson]:
        """Combine user's private active lessons + shared lessons (private wins on ID collision)."""
        private = session.store.list_lessons(
            status="active",
            project_id=project_id,
            include_global=include_global,
        )
        by_id: dict[str, StoredLesson] = {}
        shared = self.get_shared_store()
        if shared is not None:
            for ls in shared.list_lessons(
                status="active",
                project_id=project_id,
                include_global=include_global,
            ):
                by_id[ls.lesson_id] = ls
        for ls in private:
            by_id[ls.lesson_id] = ls
        out = list(by_id.values())
        if model_id or model_fingerprint:
            allowed = {"all"}
            if model_id:
                allowed.add(model_id)
            if model_fingerprint:
                allowed.add(model_fingerprint)
            out = [ls for ls in out if ls.model_scope in allowed]
        return out

    def lock_user(self, user_id: str) -> bool:
        with self._lock:
            sess = self._sessions.pop(user_id, None)
            if sess is None:
                return False
            try:
                sess.store.close()
            except Exception:
                pass
            if sess.crypto is not None:
                sess.crypto.zeroize()
            return True

    def evict_idle(self, now: float | None = None) -> list[str]:
        ts = float(time.time() if now is None else now)
        evicted: list[str] = []
        with self._lock:
            for uid in list(self._sessions.keys()):
                sess = self._sessions[uid]
                if (ts - sess.last_used_at) > self.idle_timeout_s:
                    self.lock_user(uid)
                    evicted.append(uid)
        return evicted

    def shutdown(self) -> None:
        with self._lock:
            for uid in list(self._sessions.keys()):
                self.lock_user(uid)
            if self._shared_store is not None:
                try:
                    self._shared_store.close()
                except Exception:
                    pass
                self._shared_store = None
