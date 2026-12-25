# SPDX-License-Identifier: Apache-2.0
"""CPU security & isolation tests for Sinter v0.3.0 Multi-User Encrypted Vaults."""

from __future__ import annotations

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
import pathlib
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request

import torch

ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import sinter
from universal_attn_memory import (
    EncryptedLessonStore,
    LessonStore,
    MultiUserVaultManager,
    SinterProxyConfig,
    StoredLesson,
    UnifiedStateSnapshot,
    VaultCrypto,
    create_proxy_server,
)


def test_vault_crypto_aead_tamper_and_zeroize() -> None:
    salt = os.urandom(16)
    c1 = VaultCrypto.from_secret("alice-secret-token", salt)
    c2 = VaultCrypto.from_secret("bob-secret-token", salt)

    pt = b"TOP_SECRET_PAYLOAD_9988"
    blob = c1.encrypt_bytes(pt, aad=b"alice:L1:rule")
    assert b"TOP_SECRET" not in blob
    assert blob.startswith(b"SNTRENC1")
    assert c1.decrypt_bytes(blob, aad=b"alice:L1:rule") == pt

    # Wrong key fails
    try:
        c2.decrypt_bytes(blob, aad=b"alice:L1:rule")
        raise AssertionError("expected ValueError on wrong key")
    except ValueError:
        pass

    # AAD swap fails
    try:
        c1.decrypt_bytes(blob, aad=b"bob:L1:rule")
        raise AssertionError("expected ValueError on AAD mismatch")
    except ValueError:
        pass

    # Bit-flip fails
    tampered = bytearray(blob)
    tampered[-1] ^= 0x01
    try:
        c1.decrypt_bytes(bytes(tampered), aad=b"alice:L1:rule")
        raise AssertionError("expected ValueError on tampered ciphertext")
    except ValueError:
        pass

    # Text wrapper round-trip
    tok = c1.encrypt_text("hello encrypted world", aad="u:1:r")
    assert tok.startswith("enc:v1:") and "hello" not in tok
    assert c1.decrypt_text(tok, aad="u:1:r") == "hello encrypted world"

    # Zeroize blocks reuse and zeroes key bytearray
    c1.zeroize()
    assert c1.is_locked and all(b == 0 for b in c1._key)
    try:
        c1.encrypt_bytes(b"nope")
        raise AssertionError("expected RuntimeError after zeroize")
    except RuntimeError:
        pass
    print("[PASS] test_vault_crypto_aead_tamper_and_zeroize")


def test_disk_ciphertext_audit_db_and_snapshot() -> None:
    secret_str = "TOP_SECRET_NAS_9988"
    salt = os.urandom(16)
    crypto = VaultCrypto.from_secret("strong-token-abc", salt)

    with tempfile.TemporaryDirectory() as td:
        db_p = pathlib.Path(td) / "sinter.db"
        snap_p = pathlib.Path(td) / "snap.pt"

        with EncryptedLessonStore(db_p, crypto, user_id="alice") as estore:
            assert isinstance(estore, LessonStore)
            estore.put(StoredLesson(
                lesson_id="NAS",
                rule=f"Home NAS is {secret_str}",
                memory_type="exact_fact",
                applicable=[f"What is {secret_str}?"],
                near_miss=[f"Not {secret_str}"],
                metadata={"note": f"private {secret_str}"},
                reason=f"saved {secret_str}",
            ))
            estore.append_event("NAS", "created", {"detail": f"audit {secret_str}"})
            got = estore.get("NAS")
            assert got is not None and secret_str in got.rule
            assert got.applicable == [f"What is {secret_str}?"]
            assert got.metadata["note"] == f"private {secret_str}"
            assert secret_str in estore.search("9988")[0].rule
            assert secret_str in estore.list_events("NAS")[0]["detail"]["detail"]

        snap = UnifiedStateSnapshot(
            kv_layers={0: (torch.randn(1, 1, 3, 4), torch.randn(1, 1, 3, 4))},
            n_open=1, n_close=1, n_total=3, bos_len=0,
            model_fingerprint="fp_1234", lesson_id=secret_str, content_hash="abc",
        )
        snap.save(snap_p, crypto=crypto)
        loaded = UnifiedStateSnapshot.load(snap_p, crypto=crypto)
        assert loaded.lesson_id == secret_str
        assert torch.equal(loaded.kv_layers[0][0], snap.kv_layers[0][0])

        # Raw disk byte audit: ZERO plaintext in DB (or WAL/SHM) or snapshot!
        for p in pathlib.Path(td).glob("sinter.db*"):
            assert secret_str.encode("utf-8") not in p.read_bytes(), f"plaintext leaked in {p.name}!"
        assert secret_str.encode("utf-8") not in snap_p.read_bytes(), "plaintext leaked in snapshot!"

        # Wrong key cannot decrypt snapshot
        wrong = VaultCrypto.from_secret("wrong-token", salt)
        try:
            UnifiedStateSnapshot.load(snap_p, crypto=wrong)
            raise AssertionError("expected ValueError with wrong key")
        except ValueError:
            pass
    print("[PASS] test_disk_ciphertext_audit_db_and_snapshot (0 plaintext bytes on disk)")


def test_multi_user_isolation_and_shared_vault() -> None:
    with tempfile.TemporaryDirectory() as td:
        mgr = MultiUserVaultManager(td)
        try:
            rec_a, tok_a = mgr.create_user("alice", display_name="Alice")
            rec_b, tok_b = mgr.create_user("bob", display_name="Bob")
            assert rec_a.encrypted and rec_b.encrypted
            assert tok_a.startswith("sinter_alice_") and tok_b.startswith("sinter_bob_")

            # users.json must NEVER contain raw Bearer tokens
            raw_users = (pathlib.Path(td) / "users.json").read_text(encoding="utf-8")
            assert tok_a not in raw_users and tok_b not in raw_users

            sa = mgr.authenticate_and_unlock(tok_a)
            sb = mgr.authenticate_and_unlock(tok_b)
            sa.store.put(StoredLesson(lesson_id="PRIV", rule="Alice secret Mochi", memory_type="exact_fact"))
            sa.store.put(StoredLesson(lesson_id="SHARED-OVERRIDE", rule="Alice custom override"))
            sb.store.put(StoredLesson(lesson_id="PRIV", rule="Bob secret Nimbus", memory_type="exact_fact"))

            shared = mgr.get_shared_store()
            assert shared is not None
            shared.put(StoredLesson(lesson_id="SHARED-1", rule="Global shared rule"))
            shared.put(StoredLesson(lesson_id="SHARED-OVERRIDE", rule="Default shared rule"))

            ma = {ls.lesson_id: ls.rule for ls in mgr.merged_active_lessons(sa)}
            mb = {ls.lesson_id: ls.rule for ls in mgr.merged_active_lessons(sb)}
            assert ma["PRIV"] == "Alice secret Mochi"
            assert mb["PRIV"] == "Bob secret Nimbus"
            assert ma["SHARED-1"] == "Global shared rule" and mb["SHARED-1"] == "Global shared rule"
            assert ma["SHARED-OVERRIDE"] == "Alice custom override"  # private wins!
            assert mb["SHARED-OVERRIDE"] == "Default shared rule"

            # Disabled user rejected
            mgr.disable_user("bob")
            try:
                mgr.authenticate_and_unlock(tok_b)
                raise AssertionError("disabled user must raise PermissionError")
            except PermissionError:
                pass
            mgr.enable_user("bob")
            assert mgr.authenticate_and_unlock(tok_b).user_id == "bob"

            # Bad token rejected
            try:
                mgr.authenticate_and_unlock("sinter_alice_wrong")
                raise AssertionError("bad token must raise PermissionError")
            except PermissionError:
                pass
        finally:
            mgr.shutdown()
    print("[PASS] test_multi_user_isolation_and_shared_vault")


def test_token_rotation_reencrypts_db_and_snapshots() -> None:
    secret = "ROTATE_SECRET_4455"
    with tempfile.TemporaryDirectory() as td:
        mgr = MultiUserVaultManager(td)
        try:
            _rec, old_tok = mgr.create_user("alice")
            sa = mgr.authenticate_and_unlock(old_tok)
            sa.store.put(StoredLesson(lesson_id="R1", rule=f"Key is {secret}", memory_type="exact_fact"))
            sa.store.append_event("R1", "created", {"note": f"ev {secret}"})
            snap_p = sa.snapshot_dir / "R1.pt"
            UnifiedStateSnapshot(
                kv_layers={0: (torch.ones(1, 1, 2, 4), torch.ones(1, 1, 2, 4))},
                n_open=0, n_close=0, n_total=2, bos_len=0, lesson_id=secret,
            ).save(snap_p, crypto=sa.crypto)

            new_tok = mgr.rotate_token("alice", old_tok)
            assert new_tok != old_tok

            # Old token rejected!
            try:
                mgr.authenticate_and_unlock(old_tok)
                raise AssertionError("old token must be rejected after rotation")
            except PermissionError:
                pass

            # New token unlocks both DB & snapshot cleanly!
            sa2 = mgr.authenticate_and_unlock(new_tok)
            assert secret in sa2.store.get("R1").rule
            assert secret in sa2.store.list_events("R1")[0]["detail"]["note"]
            loaded_snap = UnifiedStateSnapshot.load(snap_p, crypto=sa2.crypto)
            assert loaded_snap.lesson_id == secret

            # Still zero plaintext on disk!
            for p in (pathlib.Path(td) / "users" / "alice").rglob("*"):
                if p.is_file():
                    assert secret.encode("utf-8") not in p.read_bytes(), f"plaintext leaked in {p}"
        finally:
            mgr.shutdown()
    print("[PASS] test_token_rotation_reencrypts_db_and_snapshots")


def test_idle_eviction_and_reunlock() -> None:
    with tempfile.TemporaryDirectory() as td:
        mgr = MultiUserVaultManager(td, idle_timeout_s=10.0)
        try:
            _rec, tok = mgr.create_user("alice")
            s1 = mgr.authenticate_and_unlock(tok)
            s1.store.put(StoredLesson(lesson_id="L1", rule="Persist across eviction"))
            old_crypto = s1.crypto
            assert old_crypto is not None and not old_crypto.is_locked

            s1.last_used_at = time.time() - 30.0
            evicted = mgr.evict_idle()
            assert evicted == ["alice"]
            assert old_crypto.is_locked

            s2 = mgr.authenticate_and_unlock(tok)
            assert s2 is not s1
            assert s2.store.get("L1").rule == "Persist across eviction"
        finally:
            mgr.shutdown()
    print("[PASS] test_idle_eviction_and_reunlock")


def test_proxy_multi_user_bearer_isolation() -> None:
    captured: list[dict] = []

    class _Up(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        def log_message(self, fmt, *args): pass
        def do_POST(self):
            ln = int(self.headers.get("Content-Length", "0"))
            captured.append(json.loads(self.rfile.read(ln).decode("utf-8")))
            b = json.dumps({"id": "1", "choices": [{"message": {"role": "assistant", "content": "ok"}}]}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(b)))
            self.end_headers()
            self.wfile.write(b)

    up = ThreadingHTTPServer(("127.0.0.1", 0), _Up)
    threading.Thread(target=up.serve_forever, daemon=True).start()

    with tempfile.TemporaryDirectory() as td:
        vm = MultiUserVaultManager(td)
        _ra, tok_a = vm.create_user("alice")
        _rb, tok_b = vm.create_user("bob")
        sa = vm.authenticate_and_unlock(tok_a)
        sb = vm.authenticate_and_unlock(tok_b)
        sa.store.put(StoredLesson(lesson_id="A_PET", rule="Alice's cat is Mochi.", memory_type="exact_fact", applicable=["cat name"]))
        sb.store.put(StoredLesson(lesson_id="B_PET", rule="Bob's cat is Nimbus.", memory_type="exact_fact", applicable=["cat name"]))
        vm.shutdown()

        cfg = SinterProxyConfig(upstream_url=f"http://127.0.0.1:{up.server_port}", vault_dir=td)
        px_srv, px = create_proxy_server(cfg, port=0)
        threading.Thread(target=px_srv.serve_forever, daemon=True).start()
        url = f"http://127.0.0.1:{px_srv.server_port}"
        try:
            # /health works without auth
            with urllib.request.urlopen(url + "/health", timeout=5.0) as r:
                h = json.loads(r.read().decode("utf-8"))
            assert h["status"] == "ok" and h["multi_user"] is True

            def _chat(tok: str | None, msg: str):
                hdrs = {"Content-Type": "application/json"}
                if tok:
                    hdrs["Authorization"] = f"Bearer {tok}"
                req = urllib.request.Request(
                    url + "/v1/chat/completions",
                    data=json.dumps({"model": "m", "messages": [{"role": "user", "content": msg}]}).encode("utf-8"),
                    headers=hdrs,
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=5.0) as r:
                    return r.status, dict(r.headers.items())

            # Missing & invalid token -> 401
            for bad in (None, "sinter_alice_bad"):
                try:
                    _chat(bad, "cat name?")
                    raise AssertionError(f"expected 401 for token={bad}")
                except urllib.error.HTTPError as err:
                    assert err.code == 401

            # Alice sees ONLY Alice's fact
            st_a, h_a = _chat(tok_a, "What is my cat name?")
            assert st_a == 200 and h_a["X-Sinter-User"] == "alice"
            assert h_a["X-Sinter-Active-Facts"] == "A_PET"
            assert "Mochi" in captured[-1]["messages"][0]["content"]
            assert "Nimbus" not in captured[-1]["messages"][0]["content"]

            # Bob sees ONLY Bob's fact
            st_b, h_b = _chat(tok_b, "What is my cat name?")
            assert st_b == 200 and h_b["X-Sinter-User"] == "bob"
            assert h_b["X-Sinter-Active-Facts"] == "B_PET"
            assert "Nimbus" in captured[-1]["messages"][0]["content"]
            assert "Mochi" not in captured[-1]["messages"][0]["content"]
        finally:
            px_srv.shutdown()
            px_srv.server_close()
            px.close()
            up.shutdown()
            up.server_close()
    print("[PASS] test_proxy_multi_user_bearer_isolation (401 auth + strict Alice/Bob isolation)")


def test_vault_cli_roundtrip() -> None:
    with tempfile.TemporaryDirectory() as td:
        def _cli(*args: str) -> dict:
            p = subprocess.run(
                [sys.executable, "-m", "universal_attn_memory.vault_cli", "--vault-dir", td, *args],
                cwd=str(ROOT), capture_output=True, text=True, check=True,
            )
            return json.loads(p.stdout)

        c = _cli("create-user", "carol", "--display-name", "Carol")
        assert c["user"]["user_id"] == "carol" and c["token"].startswith("sinter_carol_")
        lu = _cli("list-users")
        assert lu["users"][0]["user_id"] == "carol" and "auth_hash_b64" not in lu["users"][0]
        dis = _cli("disable-user", "carol")
        assert dis["disabled"] is True
        sh = _cli("add-shared", "--id", "SH-1", "--rule", "Shared rule.", "--type", "behavior")
        assert sh["shared"]["lesson_id"] == "SH-1"

    for name in ("VaultCrypto", "EncryptedLessonStore", "UserVaultRecord", "UnlockedUserSession", "MultiUserVaultManager"):
        assert hasattr(sinter, name), f"sinter missing {name}"
    print("[PASS] test_vault_cli_roundtrip")


def main() -> None:
    test_vault_crypto_aead_tamper_and_zeroize()
    test_disk_ciphertext_audit_db_and_snapshot()
    test_multi_user_isolation_and_shared_vault()
    test_token_rotation_reencrypts_db_and_snapshots()
    test_idle_eviction_and_reunlock()
    test_proxy_multi_user_bearer_isolation()
    test_vault_cli_roundtrip()
    print("ALL test_vault.py CHECKS PASSED")


if __name__ == "__main__":
    main()
