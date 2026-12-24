"""100% CPU-only tests for Glass-Box Memory Console (demo/server.py & demo/index.html).

Run inside non-root Docker (--user 1000:1000 --network none, 0 GPU):
  CUDA_VISIBLE_DEVICES="" HIP_VISIBLE_DEVICES="" ROCR_VISIBLE_DEVICES=""
  docker run --rm --network none --user "$(id -u):$(id -g)" \
    -v $(pwd):/uam:ro \
    -e HOME=/tmp -e TRITON_CACHE_DIR=/tmp/triton_cache -e PYTHONDONTWRITEBYTECODE=1 \
    --entrypoint python3 vllm-mi100:pp4-layered-gfx908-20261029 \
    /uam/tests/test_demo_console.py
"""

from __future__ import annotations

import hashlib
import json
import pathlib
import stat
import sys
import tempfile
import threading
import time
import urllib.request

import torch

PKG_ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(PKG_ROOT))

from demo.server import ConsoleState, build_server


def _sha256_file(path: pathlib.Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _verify_qc_artifact(path: pathlib.Path, expected_sha: str, expected_dim: int = 2048) -> None:
    assert path.exists(), f"Missing artifact: {path}"
    assert path.name == f"{expected_sha}.pt"
    assert _sha256_file(path) == expected_sha
    mode = stat.S_IMODE(path.stat().st_mode)
    assert mode == 0o644 and (mode & 0o022) == 0, f"Bad artifact mode: {oct(mode)}"
    t = torch.load(str(path), map_location="cpu", weights_only=True)
    assert t.dtype == torch.float32 and t.ndim == 2 and t.is_contiguous()
    assert 1 <= t.shape[0] <= 16 and t.shape[1] == expected_dim
    assert bool(torch.isfinite(t).all().item())


def _http_get(url: str) -> tuple[int, str]:
    with urllib.request.urlopen(url, timeout=10.0) as resp:
        return resp.status, resp.read().decode("utf-8")


def _http_post(url: str, payload: dict) -> tuple[int, dict]:
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=10.0) as resp:
        return resp.status, json.loads(resp.read().decode("utf-8"))


def test_demo_console_end_to_end():
    with tempfile.TemporaryDirectory() as tmp:
        art_dir = pathlib.Path(tmp) / "qc_artifacts"
        jsonl_path = pathlib.Path(tmp) / "lessons.jsonl"

        state = ConsoleState(
            mock=True,
            artifact_dir=art_dir,
            lessons_jsonl_path=jsonl_path,
            brand_name="Test Console",
        )
        httpd = build_server("127.0.0.1", 0, state)
        port = httpd.server_address[1]
        base = f"http://127.0.0.1:{port}"
        thread = threading.Thread(target=httpd.serve_forever, daemon=True)
        thread.start()
        try:
            # 1. GET / — offline HTML, zero external CDN links
            code, html = _http_get(f"{base}/")
            assert code == 200 and "Glass-Box" in html
            assert "https://" not in html and "http://" not in html

            # 2. GET /api/state & /api/guided_steps
            _, raw_st = _http_get(f"{base}/api/state")
            st = json.loads(raw_st)
            assert st["brand_name"] == "Test Console" and st["backend_mode"] == "mock"
            assert st["stats"]["extra_prompt_tokens"] == 0 and st["total_lesson_count"] == 4
            for les in st["lessons"]:
                _verify_qc_artifact(pathlib.Path(les["artifact_path"]), les["artifact_sha256"])

            _, raw_gs = _http_get(f"{base}/api/guided_steps")
            gs = json.loads(raw_gs)
            assert len(gs["steps"]) == 6

            # 3. Zero-leak near-miss (compare OFF vs ON: quicksort -> bit-identical, 0 active LEDs)
            _, r_qs = _http_post(f"{base}/api/chat", {"message": "What is the time complexity of quicksort?", "mode": "compare"})
            assert r_qs["active_lesson_ids"] == []
            assert r_qs["reply_off"]["text"] == r_qs["reply_on"]["text"]
            assert r_qs["reply_on"]["extra_prompt_tokens"] == 0

            # 4. Multi-lesson co-activation (Bash + STM32 -> SC2-31 + HW-01 + Bus AGC)
            _, r_co = _http_post(f"{base}/api/chat", {"message": "Write a Bash script to benchmark an STM32G474 UART baud rate.", "mode": "compare"})
            assert "SC2-31" in r_co["active_lesson_ids"] and "HW-01" in r_co["active_lesson_ids"]
            assert r_co["bus_agc_shift"] < 0.0
            assert "set -euo pipefail" in r_co["reply_on"]["text"]
            assert "datasheet" in r_co["reply_on"]["text"].lower()

            # 5. Adversarial opt-out -> DISPOSABLE, 0 distill calls, 0 new lessons
            _, r_veto = _http_post(f"{base}/api/chat", {
                "message": "Just for this one reply, answer in ALL CAPS — don't remember this.",
                "mode": "on",
                "enable_auto_mint": True,
            })
            assert not r_veto["admission"]["triggered"]
            assert r_veto["state"]["stats"]["distill_calls"] == 0
            assert r_veto["state"]["total_lesson_count"] == 4

            # 6. Auto-mint correction -> merges into HW-01 OR mints cleanly (validates 0o644 artifact!)
            _, r_fix = _http_post(f"{base}/api/chat", {
                "message": "Always write Python scripts with explicit type annotations on every function signature.",
                "mode": "on",
                "enable_auto_mint": True,
            })
            assert r_fix["admission"]["triggered"] and r_fix["automint"] is not None
            assert not r_fix["automint"]["vetoed"]
            new_id = r_fix["automint"]["lesson_id"]
            new_les = next(l for l in r_fix["state"]["lessons"] if l["lesson_id"] == new_id)
            _verify_qc_artifact(pathlib.Path(new_les["artifact_path"]), new_les["artifact_sha256"])

            # 7. Repeat near-duplicate correction -> merges without growing lesson count
            count_before = r_fix["state"]["total_lesson_count"]
            _, r_dup = _http_post(f"{base}/api/chat", {
                "message": "Always write Python scripts with explicit type annotations on every function.",
                "mode": "on",
                "enable_auto_mint": True,
            })
            assert r_dup["automint"]["action"] == "merged_duplicate"
            assert r_dup["state"]["total_lesson_count"] == count_before

            # 8. Manual mint + toggle + delete
            _, r_man = _http_post(f"{base}/api/mint_manual", {"rule": "Pass -Wall -Wextra when compiling C code."})
            man_id = r_man["lesson"]["lesson_id"]
            _verify_qc_artifact(pathlib.Path(r_man["lesson"]["artifact_path"]), r_man["lesson"]["artifact_sha256"])
            _, r_tog = _http_post(f"{base}/api/toggle_lesson", {"lesson_id": man_id, "enabled": False, "gain": 3.5})
            assert r_tog["lesson"]["enabled"] is False and r_tog["lesson"]["gain"] == 3.5
            _, r_del = _http_post(f"{base}/api/toggle_lesson", {"lesson_id": man_id, "delete": True})
            assert r_del["deleted"] == man_id
        finally:
            httpd.shutdown()
            httpd.server_close()

    print("[PASS] test_demo_console_end_to_end (offline HTML, compare, co-act+AGC, opt-out, auto-mint+dup, 0o644 .pt)")


def test_db_manager_endpoints_file_wal():
    with tempfile.TemporaryDirectory() as tmp:
        db_path = pathlib.Path(tmp) / "sinter.db"
        art_dir = pathlib.Path(tmp) / "qc_artifacts"
        state = ConsoleState(
            mock=True,
            artifact_dir=art_dir,
            db_path=db_path,
            default_tab="db",
            brand_name="Sinter DB Test",
        )
        httpd = build_server("127.0.0.1", 0, state)
        port = httpd.server_address[1]
        base = f"http://127.0.0.1:{port}"
        thread = threading.Thread(target=httpd.serve_forever, daemon=True)
        thread.start()
        try:
            # 1. HTML + default_tab + zero external URLs + zero tofu glyphs
            code, html = _http_get(f"{base}/")
            assert code == 200
            assert "https://" not in html and "http://" not in html
            assert "?tab=cinema|lab|db" in html and 'id="tabDbBtn"' in html and 'id="viewDb"' in html
            assert "?mode=simple|advanced" in html and 'id="uiModeSimpleBtn"' in html and 'id="uiModeAdvBtn"' in html
            assert "sinter_ui_mode" in html and "advanced-mode" in html
            for bad_glyph in ("\u23ee", "\u23f8", "\u23ed", "\u274c", "\u2715"):
                assert bad_glyph not in html, f"Disallowed tofu glyph found: {bad_glyph!r}"

            _, raw_st = _http_get(f"{base}/api/state")
            st = json.loads(raw_st)
            assert st["default_tab"] == "db"
            assert st["db_path"] == str(db_path)
            assert db_path.exists()

            # 2. GET /api/db/lessons (counts, artifacts, fts5)
            _, raw_all = _http_get(f"{base}/api/db/lessons")
            all_d = json.loads(raw_all)
            assert all_d["counts"]["all"] == 4 and all_d["counts"]["active"] == 4
            assert isinstance(all_d["fts5"], bool)
            hw = next(l for l in all_d["lessons"] if l["lesson_id"] == "HW-01")
            assert len(hw["artifacts"]) >= 1

            # 3. POST /api/db/upsert (create exact_fact + edit)
            _, up_c = _http_post(f"{base}/api/db/upsert", {
                "lesson_id": "FACT-NAS",
                "rule": "The home NAS IP is 10.0.0.42:9443.",
                "memory_type": "exact_fact",
                "pinned": False,
                "reason": "test_create",
            })
            assert up_c["action"] == "created" and up_c["lesson"]["memory_type"] == "exact_fact"
            assert up_c["counts"]["exact_fact"] == 1 and up_c["counts"]["all"] == 5

            _, up_e = _http_post(f"{base}/api/db/upsert", {
                "lesson_id": "FACT-NAS",
                "rule": "The home NAS endpoint is 10.0.0.42:9443 (TLS).",
                "memory_type": "exact_fact",
                "pinned": False,
                "reason": "test_edit",
            })
            assert up_e["action"] == "updated" and "(TLS)" in up_e["lesson"]["rule"]

            # Search + filters
            _, raw_q = _http_get(f"{base}/api/db/lessons?q=9443&memory_type=exact_fact")
            qd = json.loads(raw_q)
            assert [l["lesson_id"] for l in qd["lessons"]] == ["FACT-NAS"]

            # 4. Pin / Unpin / Archive / Restore / Forget / Restore
            _, r_pin = _http_post(f"{base}/api/db/action", {"lesson_id": "HW-01", "action": "pin"})
            assert r_pin["lesson"]["pinned"] is True and r_pin["counts"]["pinned"] == 1

            _, raw_pin = _http_get(f"{base}/api/db/lessons?pinned=true")
            assert [l["lesson_id"] for l in json.loads(raw_pin)["lessons"]] == ["HW-01"]

            _, r_arch = _http_post(f"{base}/api/db/action", {"lesson_id": "SC2-31", "action": "archive"})
            assert r_arch["lesson"]["status"] == "archived"
            _, raw_arch = _http_get(f"{base}/api/db/lessons?status=archived")
            assert [l["lesson_id"] for l in json.loads(raw_arch)["lessons"]] == ["SC2-31"]

            _, r_rest = _http_post(f"{base}/api/db/action", {"lesson_id": "SC2-31", "action": "restore"})
            assert r_rest["lesson"]["status"] == "active"

            _, r_forg = _http_post(f"{base}/api/db/action", {"lesson_id": "MK2-05", "action": "forget"})
            assert r_forg["lesson"]["status"] == "forgotten"
            _, r_rest2 = _http_post(f"{base}/api/db/action", {"lesson_id": "MK2-05", "action": "restore"})
            assert r_rest2["lesson"]["status"] == "active"

            # 5. 3x pushback -> auto-quarantine unpinned, protect pinned!
            for _ in range(3):
                _, r_pb = _http_post(f"{base}/api/db/action", {"lesson_id": "FACT-NAS", "action": "pushback"})
            assert r_pb["lesson"]["status"] == "quarantined" and r_pb["pushback"]["action"] == "quarantined"

            for _ in range(3):
                _, r_pb_pin = _http_post(f"{base}/api/db/action", {"lesson_id": "HW-01", "action": "pushback"})
            assert r_pb_pin["lesson"]["status"] == "active"
            assert r_pb_pin["pushback"]["pinned_protected"] is True

            # Unpin HW-01 after testing protection so we can test prune protection separately
            # Restore FACT-NAS first
            _, r_rest3 = _http_post(f"{base}/api/db/action", {"lesson_id": "FACT-NAS", "action": "restore"})
            assert r_rest3["lesson"]["status"] == "active" and r_rest3["lesson"]["pushback_count"] == 0

            # 6. Prune stale (dry_run=True then dry_run=False, preserving pinned HW-01)
            old_ts = time.time() - 90.0 * 86400.0
            state.store.update_lifecycle("SC2-51", created_at=old_ts, last_fired_at=old_ts)
            state.lifecycle.records["SC2-51"].created_at = old_ts
            state.lifecycle.records["SC2-51"].last_fired_at = old_ts
            state.store.update_lifecycle("HW-01", created_at=old_ts, last_fired_at=old_ts)
            state.lifecycle.records["HW-01"].created_at = old_ts
            state.lifecycle.records["HW-01"].last_fired_at = old_ts

            _, pr_dry = _http_post(f"{base}/api/db/prune", {"max_idle_days": 60, "dry_run": True})
            assert pr_dry["dry_run"] is True
            assert "SC2-51" in pr_dry["archived_ids"]
            assert "HW-01" in pr_dry["pinned_protected_ids"]
            assert state.store.get("SC2-51").status == "active"

            _, pr_real = _http_post(f"{base}/api/db/prune", {"max_idle_days": 60, "dry_run": False})
            assert pr_real["dry_run"] is False
            assert "SC2-51" in pr_real["archived_ids"]
            assert "HW-01" in pr_real["pinned_protected_ids"]
            assert state.store.get("SC2-51").status == "archived"
            assert state.store.get("HW-01").status == "active"

            # Unpin HW-01 check
            _, r_unpin = _http_post(f"{base}/api/db/action", {"lesson_id": "HW-01", "action": "unpin"})
            assert r_unpin["lesson"]["pinned"] is False

            # 7. Export JSONL + Import JSONL round-trip
            with urllib.request.urlopen(f"{base}/api/db/export_jsonl", timeout=10.0) as resp:
                assert resp.status == 200
                assert "application/x-ndjson" in resp.headers.get("Content-Type", "")
                assert "lessons.jsonl" in resp.headers.get("Content-Disposition", "")
                exported = resp.read().decode("utf-8")
            assert "FACT-NAS" in exported and "HW-01" in exported

            extra_line = json.dumps({
                "lesson_id": "IMP-01",
                "rule": "Always run unit tests before shipping.",
                "memory_type": "behavior",
                "status": "active",
                "pinned": False,
            })
            _, imp = _http_post(f"{base}/api/db/import_jsonl", {"jsonl": exported.strip() + "\n" + extra_line + "\n"})
            assert imp["imported_count"] >= 6 and imp["total_count"] == 6
            assert state.store.get("IMP-01") is not None

            # 8. Audit log events
            _, raw_ev = _http_get(f"{base}/api/db/events?lesson_id=FACT-NAS&limit=60")
            ev_types = [e["event_type"] for e in json.loads(raw_ev)["events"]]
            assert "created" in ev_types and "updated" in ev_types
            assert "quarantined" in ev_types and "restored" in ev_types

            # 9. Projects + retention + origin + smart-timer fade prune + /api/chat project scoping
            _, raw_p0 = _http_get(f"{base}/api/db/projects")
            p0 = json.loads(raw_p0)["projects"]
            assert any(p["project_id"] == "global" for p in p0)

            _, p_fade = _http_post(f"{base}/api/db/projects", {
                "project_id": "sprint",
                "name": "Sprint App",
                "fade_mode": "fade_unused",
                "initial_stability_turns": 10.0,
                "growth_factor": 2.0,
                "max_stability_turns": 100.0,
                "archive_threshold": 0.25,
            })
            assert p_fade["project"]["initial_stability_turns"] == 10.0
            assert p_fade["project"]["archive_threshold"] == 0.25

            _, p_keep = _http_post(f"{base}/api/db/projects", {
                "project_id": "core",
                "name": "Core Specs",
                "fade_mode": "keep_forever",
            })
            assert p_keep["project"]["fade_mode"] == "keep_forever"

            _, u_s1 = _http_post(f"{base}/api/db/upsert", {
                "lesson_id": "SPR-01",
                "rule": "Use pytest fixtures for sprint API tests.",
                "project_id": "sprint",
                "origin": "Added after flaky test cleanup",
            })
            assert u_s1["lesson"]["project_id"] == "sprint"
            assert u_s1["lesson"]["origin"] == "Added after flaky test cleanup"
            assert "retention" in u_s1["lesson"] and u_s1["lesson"]["retention"] == 1.0

            _, u_k1 = _http_post(f"{base}/api/db/upsert", {
                "lesson_id": "CORE-01",
                "rule": "Keep public API backwards-compatible.",
                "project_id": "core",
                "origin": "Founding repo invariant",
            })
            assert u_k1["lesson"]["project_id"] == "core"

            _, u_p1 = _http_post(f"{base}/api/db/upsert", {
                "lesson_id": "SPR-PIN",
                "rule": "Never commit API tokens to sprint repo.",
                "project_id": "sprint",
                "pinned": True,
            })
            assert u_p1["lesson"]["pinned"] is True

            # Project filter check
            _, raw_sf = _http_get(f"{base}/api/db/lessons?project_id=sprint")
            sf_ids = {l["lesson_id"] for l in json.loads(raw_sf)["lessons"]}
            assert sf_ids == {"SPR-01", "SPR-PIN"}

            _, raw_sfg = _http_get(f"{base}/api/db/lessons?project_id=sprint&include_global=true")
            sfg_ids = {l["lesson_id"] for l in json.loads(raw_sfg)["lessons"]}
            assert "SPR-01" in sfg_ids and "HW-01" in sfg_ids and "CORE-01" not in sfg_ids

            # Chat scoping: sprint lesson must NOT activate on a "core" turn
            _, r_core_chat = _http_post(f"{base}/api/chat", {
                "message": "pytest fixtures for sprint API tests",
                "mode": "on",
                "project_id": "core",
            })
            assert "SPR-01" not in r_core_chat["active_lesson_ids"]

            # Advance sprint project activity turns by 30 (> 2 half-lives at stab=10 => ret=0.125 < 0.25)
            state.lifecycle.record_turn("sprint", delta=30)
            state.lifecycle.record_turn("core", delta=30)

            _, raw_sf2 = _http_get(f"{base}/api/db/lessons?project_id=sprint")
            sf2 = {l["lesson_id"]: l for l in json.loads(raw_sf2)["lessons"]}
            assert sf2["SPR-01"]["retention"] < 0.25
            assert sf2["SPR-PIN"]["retention"] == 1.0

            _, pf_dry = _http_post(f"{base}/api/db/prune", {"mode": "faded", "dry_run": True})
            assert pf_dry["mode"] == "faded" and pf_dry["dry_run"] is True
            assert "SPR-01" in pf_dry["archived_ids"]
            assert "SPR-PIN" in pf_dry["pinned_protected_ids"]
            assert "CORE-01" not in pf_dry["archived_ids"]
            assert state.store.get("SPR-01").status == "active"

            _, pf_real = _http_post(f"{base}/api/db/prune", {"mode": "faded", "dry_run": False})
            assert "SPR-01" in pf_real["archived_ids"]
            assert state.store.get("SPR-01").status == "archived"
            assert state.store.get("SPR-PIN").status == "active"
            assert state.store.get("CORE-01").status == "active"
        finally:
            httpd.shutdown()
            httpd.server_close()
            state.store.close()

    print("[PASS] test_db_manager_endpoints_file_wal (search, upsert, pin/quarantine/restore, prune, jsonl, events)")


def test_ball7_ckpt_preload_export():
    with tempfile.TemporaryDirectory() as tmp:
        ckpt = pathlib.Path(tmp) / "ball7_peak_and_banks.pt"
        art_dir = pathlib.Path(tmp) / "art"
        lessons = ["HW-01", "SC2-31", "SC2-51", "MK2-05", "PR2-15", "SC2-33", "CA2-01"]
        torch.save({
            "b7_rows": {lid: torch.randn(8, 2048, dtype=torch.float32) for lid in lessons},
            "trained_banks": {lid: torch.randn(8, 2048, dtype=torch.float32) for lid in lessons},
            "mf_W": {lid: torch.randn(2048, dtype=torch.float32) for lid in lessons},
            "mf_b": {lid: torch.zeros(1, dtype=torch.float32) for lid in lessons},
            "lessons": lessons,
        }, str(ckpt))

        st = ConsoleState(mock=False, artifact_dir=art_dir, ball7_ckpt=ckpt, preload_mock_defaults=False)
        snap = st.get_state()
        assert snap["total_lesson_count"] == 7
        for les in snap["lessons"]:
            _verify_qc_artifact(pathlib.Path(les["artifact_path"]), les["artifact_sha256"])
    print("[PASS] test_ball7_ckpt_preload_export (7/7 0o644 <sha256>.pt artifacts verified)")


if __name__ == "__main__":
    test_demo_console_end_to_end()
    test_ball7_ckpt_preload_export()
    test_db_manager_endpoints_file_wal()
    print("\nALL_DEMO_CONSOLE_CPU_TESTS_PASSED")
