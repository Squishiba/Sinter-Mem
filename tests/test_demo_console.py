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
import os
import pathlib
import stat
import sys
import tempfile
import threading
import time
import urllib.error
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
            for bad_glyph in ("\u23ee", "\u23f8", "\u23ed", "\u274c", "\u2715", "\U0001f9ea", "\u25b8"):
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


def test_skills_and_self_tuning_endpoints():
    with tempfile.TemporaryDirectory() as tmp:
        db_path = pathlib.Path(tmp) / "skills.db"
        state = ConsoleState(mock=True, db_path=db_path, default_tab="db", brand_name="Sinter Skills Test")
        httpd = build_server("127.0.0.1", 0, state)
        port = httpd.server_address[1]
        base = f"http://127.0.0.1:{port}"
        thread = threading.Thread(target=httpd.serve_forever, daemon=True)
        thread.start()
        try:
            # 1. HTML hygiene & v0.2.0 controls
            code, html = _http_get(f"{base}/")
            assert code == 200
            assert "https://" not in html and "http://" not in html
            for bad_glyph in ("\u23ee", "\u23f8", "\u23ed", "\u274c", "\u2715", "\U0001f9ea", "\u25b8"):
                assert bad_glyph not in html, f"Disallowed tofu glyph found: {bad_glyph!r}"
            for needle in ("Fire Less", "Fire More", "Strict", "Balanced", "Lenient", "SKILL.md"):
                assert needle in html, f"Missing UI text: {needle!r}"

            # 2. Import SKILL.md & Export SKILL.md round-trip
            skill_md = (
                "---\n"
                "skill_id: pcb-bringup\n"
                "name: PCB Bring-up\n"
                "description: Safe first power-on checklist for new PCBs\n"
                "triggers:\n"
                "  - new board bring-up\n"
                "  - first power on pcb\n"
                "near_misses:\n"
                "  - python web server\n"
                "aliases:\n"
                "  - bringup\n"
                "---\n"
                "1. Check continuity between VCC and GND.\n"
                "2. Limit bench supply current to 100 mA.\n"
            )
            _, imp = _http_post(f"{base}/api/db/import_skill_md", {"markdown": skill_md, "project_id": "global"})
            assert imp["ok"] is True
            assert imp["lesson"]["lesson_id"] == "pcb-bringup"
            assert imp["lesson"]["memory_type"] == "skill"
            assert imp["counts"]["skill"] == 1
            assert imp["lesson"]["effective_threshold"] == 0.42
            assert imp["lesson"]["custom_threshold"] is None

            with urllib.request.urlopen(f"{base}/api/db/export_skill_md?id=pcb-bringup", timeout=10.0) as resp:
                assert resp.status == 200
                assert "text/markdown" in resp.headers.get("Content-Type", "")
                exp_md = resp.read().decode("utf-8")
            assert "skill_id: pcb-bringup" in exp_md
            assert "Check continuity between VCC and GND." in exp_md

            # 404 for unknown skill export
            try:
                _http_get(f"{base}/api/db/export_skill_md?id=does-not-exist")
                raise AssertionError("Expected 404 for unknown skill")
            except urllib.error.HTTPError as exc:
                assert exc.code == 404

            # 3. Skill sensitivity presets: strict -> lenient -> balanced
            for preset, exp_tau in (("strict", 0.55), ("lenient", 0.35), ("balanced", 0.42)):
                _, sres = _http_post(f"{base}/api/db/skill_sensitivity", {"preset": preset})
                assert sres["ok"] is True and sres["preset"] == preset
                assert sres["state"]["skill_sensitivity"] == preset
                assert "skill_sensitivity_presets" in sres["state"]
                _, raw_l = _http_get(f"{base}/api/db/lessons?memory_type=skill")
                sk = json.loads(raw_l)["lessons"][0]
                assert abs(sk["effective_threshold"] - exp_tau) < 1e-6

            # 4. Self-tuning: fire_more -> fire_less (x2, never quarantines!) -> reset_tuning
            _, fm = _http_post(f"{base}/api/db/action", {"lesson_id": "pcb-bringup", "action": "fire_more"})
            assert fm["lesson"]["miss_count"] == 1
            assert abs(fm["lesson"]["custom_threshold"] - 0.37) < 1e-6
            assert fm["lesson"]["status"] == "active"

            _, fl1 = _http_post(f"{base}/api/db/action", {"lesson_id": "pcb-bringup", "action": "fire_less"})
            assert abs(fl1["lesson"]["custom_threshold"] - 0.42) < 1e-6
            for _ in range(4):
                _, flx = _http_post(f"{base}/api/db/action", {"lesson_id": "pcb-bringup", "action": "fire_less"})
            assert flx["lesson"]["status"] == "active"  # gentle nudge must NOT auto-quarantine!
            assert abs(flx["lesson"]["custom_threshold"] - 0.62) < 1e-6

            # Persistence check via fresh SQLiteLessonStore read
            assert abs(state.store.get("pcb-bringup").custom_threshold - 0.62) < 1e-6
            assert state.store.get("pcb-bringup").miss_count == 1

            _, rt = _http_post(f"{base}/api/db/action", {"lesson_id": "pcb-bringup", "action": "reset_tuning"})
            assert rt["lesson"]["custom_threshold"] is None
            assert abs(rt["lesson"]["effective_threshold"] - 0.42) < 1e-6
            assert state.store.get("pcb-bringup").custom_threshold is None

            # 5. Non-skill gentle tuning works too
            _, m_fm = _http_post(f"{base}/api/db/action", {"lesson_id": "HW-01", "action": "fire_more"})
            assert abs(m_fm["lesson"]["custom_threshold"] - 0.45) < 1e-6
            _, m_rt = _http_post(f"{base}/api/db/action", {"lesson_id": "HW-01", "action": "reset_tuning"})
            assert m_rt["lesson"]["custom_threshold"] is None

            # 6. /api/chat skill routing (match vs unrelated 0-token miss)
            _, c_hit = _http_post(f"{base}/api/chat", {
                "message": "Help me do a new board bring-up on my PCB",
                "mode": "compare",
                "project_id": "global",
            })
            assert "pcb-bringup" in c_hit["active_skills"]
            assert c_hit["skill_tokens"] > 0
            assert "Check continuity" in c_hit["skill_injected_text"]

            _, c_miss = _http_post(f"{base}/api/chat", {
                "message": "Write a python web server returning JSON",
                "mode": "compare",
                "project_id": "global",
            })
            assert c_miss["active_skills"] == []
            assert c_miss["skill_tokens"] == 0
            assert c_miss["skill_injected_text"] == ""
        finally:
            httpd.shutdown()
            httpd.server_close()
            state.store.close()

    print("[PASS] test_skills_and_self_tuning_endpoints (SKILL.md round-trip, sensitivity, fire_less/more/reset, chat routing)")


def test_model_scoped_memories_endpoints():
    with tempfile.TemporaryDirectory() as tmp:
        db_path = pathlib.Path(tmp) / "model_scope.db"
        state = ConsoleState(
            mock=True,
            model="active-model-v1",
            db_path=db_path,
            default_tab="db",
            brand_name="Sinter Model Scope Test",
        )
        httpd = build_server("127.0.0.1", 0, state)
        port = httpd.server_address[1]
        base = f"http://127.0.0.1:{port}"
        thread = threading.Thread(target=httpd.serve_forever, daemon=True)
        thread.start()
        try:
            # 1. HTML hygiene & UI selectors
            code, html = _http_get(f"{base}/")
            assert code == 200
            assert "https://" not in html and "http://" not in html
            for bad_glyph in ("\u23ee", "\u23f8", "\u23ed", "\u274c", "\u2715", "\U0001f9ea", "\u25b8"):
                assert bad_glyph not in html, f"Disallowed tofu glyph found: {bad_glyph!r}"
            for needle in ("All Models", "(active)", "Compatible Only", "dbInspModelScope", "dbNewModelScope", "dbModelFilterPill"):
                assert needle in html, f"Missing UI marker: {needle!r}"

            # 2. active_model_id exposed in /api/state and /api/db/lessons
            _, raw_st = _http_get(f"{base}/api/state")
            assert json.loads(raw_st)["active_model_id"] == "active-model-v1"

            _, raw_all0 = _http_get(f"{base}/api/db/lessons")
            all0 = json.loads(raw_all0)
            assert all0["active_model_id"] == "active-model-v1"
            assert all(l["model_scope"] == "all" for l in all0["lessons"])

            # 3. Upsert memories with "all", active model, and "other-model"
            _, u_all = _http_post(f"{base}/api/db/upsert", {
                "lesson_id": "MS-ALL",
                "rule": "Use cobalt widget formatting everywhere.",
                "model_scope": "all",
            })
            assert u_all["lesson"]["model_scope"] == "all"

            _, u_cur = _http_post(f"{base}/api/db/upsert", {
                "lesson_id": "MS-CUR",
                "rule": "Use zephyr token guard on active model.",
                "model_scope": "active-model-v1",
            })
            assert u_cur["lesson"]["model_scope"] == "active-model-v1"

            _, u_other = _http_post(f"{base}/api/db/upsert", {
                "lesson_id": "MS-OTHER",
                "rule": "Use crimson override exclusively on other model.",
                "model_scope": "other-model",
            })
            assert u_other["lesson"]["model_scope"] == "other-model"

            # Skill scoped to other-model should also be isolated on /api/chat
            _, u_sk_other = _http_post(f"{base}/api/db/upsert", {
                "lesson_id": "SK-OTHER",
                "rule": "Other-model-only skill",
                "memory_type": "skill",
                "triggers": ["emerald diagnostic ritual"],
                "body": "Run other-model diagnostic steps.",
                "model_scope": "other-model",
            })
            assert u_sk_other["lesson"]["model_scope"] == "other-model"

            # 4. model_fingerprint filtering on GET /api/db/lessons
            _, raw_comp = _http_get(f"{base}/api/db/lessons?model_fingerprint=active-model-v1")
            comp_ids = {l["lesson_id"] for l in json.loads(raw_comp)["lessons"]}
            assert "MS-ALL" in comp_ids and "MS-CUR" in comp_ids
            assert "MS-OTHER" not in comp_ids and "SK-OTHER" not in comp_ids

            _, raw_other = _http_get(f"{base}/api/db/lessons?model_fingerprint=other-model")
            other_ids = {l["lesson_id"] for l in json.loads(raw_other)["lessons"]}
            assert "MS-ALL" in other_ids and "MS-OTHER" in other_ids and "SK-OTHER" in other_ids
            assert "MS-CUR" not in other_ids

            # Search + model_fingerprint combined
            _, raw_sc = _http_get(f"{base}/api/db/lessons?q=crimson&model_fingerprint=active-model-v1")
            assert json.loads(raw_sc)["lessons"] == []
            _, raw_so = _http_get(f"{base}/api/db/lessons?q=crimson&model_fingerprint=other-model")
            assert [l["lesson_id"] for l in json.loads(raw_so)["lessons"]] == ["MS-OTHER"]

            # 5. /api/chat isolation: active + all fire, other-model memory & skill do NOT fire
            _, r_chat_hit = _http_post(f"{base}/api/chat", {
                "message": "Please apply cobalt widget formatting and zephyr token guard.",
                "mode": "on",
            })
            assert "MS-ALL" in r_chat_hit["active_lesson_ids"]
            assert "MS-CUR" in r_chat_hit["active_lesson_ids"]

            _, r_chat_iso = _http_post(f"{base}/api/chat", {
                "message": "Please apply crimson override and emerald diagnostic ritual.",
                "mode": "on",
            })
            assert "MS-OTHER" not in r_chat_iso["active_lesson_ids"]
            assert "SK-OTHER" not in r_chat_iso["active_skills"]

            # 6. Updating existing lesson's model_scope calls lifecycle.set_model_scope
            _, u_move = _http_post(f"{base}/api/db/upsert", {
                "lesson_id": "MS-OTHER",
                "rule": "Use crimson override exclusively on other model.",
                "model_scope": "active-model-v1",
            })
            assert u_move["lesson"]["model_scope"] == "active-model-v1"
            _, raw_ev = _http_get(f"{base}/api/db/events?lesson_id=MS-OTHER&limit=20")
            assert "set_model_scope" in [e["event_type"] for e in json.loads(raw_ev)["events"]]
            _, r_chat_after = _http_post(f"{base}/api/chat", {
                "message": "Please apply crimson override.",
                "mode": "on",
            })
            assert "MS-OTHER" in r_chat_after["active_lesson_ids"]
        finally:
            httpd.shutdown()
            httpd.server_close()
            state.store.close()

    print("[PASS] test_model_scoped_memories_endpoints (model_scope upsert, fingerprint filter, chat isolation, set_model_scope)")


def test_multi_user_vault_ui_isolation():
    import subprocess
    from universal_attn_memory.vault import MultiUserVaultManager

    with tempfile.TemporaryDirectory() as tmp:
        vdir = pathlib.Path(tmp) / "vault"
        vm = MultiUserVaultManager(vdir)
        _, alice_tok = vm.create_user("alice", display_name="Alice", encrypted=True)
        _, bob_tok = vm.create_user("bob", display_name="Bob", encrypted=True)
        vm.shutdown()

        state = ConsoleState(
            mock=True,
            vault_dir=vdir,
            idle_timeout_s=1800.0,
            default_tab="db",
            brand_name="Sinter Vault Test",
        )
        httpd = build_server("127.0.0.1", 0, state)
        port = httpd.server_address[1]
        base = f"http://127.0.0.1:{port}"
        thread = threading.Thread(target=httpd.serve_forever, daemon=True)
        thread.start()

        def _req(method: str, path: str, payload: dict | None = None, token: str | None = None) -> tuple[int, dict]:
            headers = {}
            data = None
            if payload is not None:
                data = json.dumps(payload).encode("utf-8")
                headers["Content-Type"] = "application/json"
            if token:
                headers["Authorization"] = f"Bearer {token}"
            req = urllib.request.Request(f"{base}{path}", data=data, headers=headers, method=method)
            try:
                with urllib.request.urlopen(req, timeout=10.0) as resp:
                    raw = resp.read().decode("utf-8")
                    return resp.status, (json.loads(raw) if raw else {})
            except urllib.error.HTTPError as exc:
                raw = exc.read().decode("utf-8")
                return exc.code, (json.loads(raw) if raw else {})

        try:
            # 1. HTML hygiene & Win98 Logon Dialog markers
            code, html = _http_get(f"{base}/")
            assert code == 200
            assert "https://" not in html and "http://" not in html
            for bad_glyph in ("\u23ee", "\u23f8", "\u23ed", "\u274c", "\u2715", "\U0001f9ea", "\u25b8"):
                assert bad_glyph not in html, f"Disallowed tofu glyph found: {bad_glyph!r}"
            for needle in ("Sinter Vault Logon", "Unlock Vault", "sinter_vault_token", "sessionStorage", "vaultLockBtn"):
                assert needle in html, f"Missing multi-user UI marker: {needle!r}"
            assert "localStorage.setItem(\"sinter_vault_token\"" not in html

            # 2. /api/state exposes multi_user=True with zero leaked user data
            c_st, st = _req("GET", "/api/state")
            assert c_st == 200 and st["multi_user"] is True
            assert st["lessons"] == [] and st["total_lesson_count"] == 0

            # 3. Unauthenticated & invalid-token requests return 401
            for m, pth, body in (
                ("GET", "/api/db/lessons", None),
                ("GET", "/api/db/projects", None),
                ("GET", "/api/db/events", None),
                ("POST", "/api/chat", {"message": "hello", "mode": "on"}),
                ("POST", "/api/db/upsert", {"rule": "nope"}),
            ):
                c0, e0 = _req(m, pth, body, token=None)
                assert c0 == 401 and e0.get("error") == "unauthorized", f"Expected 401 on {m} {pth}, got {c0}"
                c_bad, e_bad = _req(m, pth, body, token="sinter_alice_invalid")
                assert c_bad == 401 and e_bad.get("error") == "unauthorized"

            c_ubad, _ = _req("POST", "/api/auth/unlock", {"token": "bad_tok"})
            assert c_ubad == 401

            # 4. Alice unlocks & writes ALICE_SECRET_777; Bob unlocks & writes BOB_SECRET_888
            c_ua, ua = _req("POST", "/api/auth/unlock", token=alice_tok)
            assert c_ua == 200 and ua["ok"] is True and ua["user_id"] == "alice" and ua["encrypted"] is True
            c_ub, ub = _req("POST", "/api/auth/unlock", {"token": bob_tok})
            assert c_ub == 200 and ub["ok"] is True and ub["user_id"] == "bob" and ub["encrypted"] is True

            c_aup, _ = _req("POST", "/api/db/upsert", {
                "lesson_id": "A-1",
                "rule": "ALICE_SECRET_777 always use metric bolts.",
            }, token=alice_tok)
            assert c_aup == 200

            c_bup, _ = _req("POST", "/api/db/upsert", {
                "lesson_id": "B-1",
                "rule": "BOB_SECRET_888 always use imperial nuts.",
            }, token=bob_tok)
            assert c_bup == 200

            # 5. Strict per-user isolation on /api/db/lessons & /api/chat
            _, al = _req("GET", "/api/db/lessons", token=alice_tok)
            assert [x["lesson_id"] for x in al["lessons"]] == ["A-1"]
            assert "BOB_SECRET_888" not in json.dumps(al)

            _, bl = _req("GET", "/api/db/lessons", token=bob_tok)
            assert [x["lesson_id"] for x in bl["lessons"]] == ["B-1"]
            assert "ALICE_SECRET_777" not in json.dumps(bl)

            _, ach = _req("POST", "/api/chat", {"message": "metric bolts and imperial nuts", "mode": "on"}, token=alice_tok)
            assert "A-1" in ach["active_lesson_ids"] and "B-1" not in ach["active_lesson_ids"]

            _, bch = _req("POST", "/api/chat", {"message": "metric bolts and imperial nuts", "mode": "on"}, token=bob_tok)
            assert "B-1" in bch["active_lesson_ids"] and "A-1" not in bch["active_lesson_ids"]

            # 6. Lock Alice cleanly & verify re-unlock still reads encrypted persistence
            c_lk, lk = _req("POST", "/api/auth/lock", {}, token=alice_tok)
            assert c_lk == 200 and lk["ok"] is True
            assert "alice" not in state._user_states

            c_re, re_d = _req("POST", "/api/auth/unlock", token=alice_tok)
            assert c_re == 200 and re_d["user_id"] == "alice"
            _, al2 = _req("GET", "/api/db/lessons", token=alice_tok)
            assert [x["lesson_id"] for x in al2["lessons"]] == ["A-1"]
        finally:
            httpd.shutdown()
            httpd.server_close()
            state.close()

        # 7. Verify ui_cli --help lists --vault-dir & --idle-timeout-s
        proc = subprocess.run(
            [sys.executable, "-m", "universal_attn_memory.ui_cli", "--help"],
            capture_output=True, text=True, check=True,
            env={**os.environ, "PYTHONPATH": str(PKG_ROOT)},
        )
        assert "--vault-dir" in proc.stdout and "--idle-timeout-s" in proc.stdout

    print("[PASS] test_multi_user_vault_ui_isolation (401 gates, encrypted unlock/lock, alice/bob isolation, ui_cli --vault-dir)")


def test_multi_backend_model_switcher():
    import subprocess

    with tempfile.TemporaryDirectory() as tmp:
        db_path = pathlib.Path(tmp) / "backends.db"
        state = ConsoleState(
            mock=True,
            model="qwen4-35b",
            vllm_url="http://127.0.0.1:9991",
            backends=["nemochonk-nano-95b-a7b=http://127.0.0.1:9992"],
            db_path=db_path,
            default_tab="db",
            brand_name="Sinter Switcher Test",
        )
        httpd = build_server("127.0.0.1", 0, state)
        port = httpd.server_address[1]
        base = f"http://127.0.0.1:{port}"
        thread = threading.Thread(target=httpd.serve_forever, daemon=True)
        thread.start()
        try:
            # 1. HTML hygiene & switcher marker
            code, html = _http_get(f"{base}/")
            assert code == 200
            assert "https://" not in html and "http://" not in html
            for bad_glyph in ("\u23ee", "\u23f8", "\u23ed", "\u274c", "\u2715", "\U0001f9ea", "\u25b8"):
                assert bad_glyph not in html, f"Disallowed tofu glyph found: {bad_glyph!r}"
            assert 'id="activeModelSelect"' in html and "/api/model" in html

            # 2. /api/state exposes safe backends (no raw URLs) & known_models
            _, raw_st = _http_get(f"{base}/api/state")
            st = json.loads(raw_st)
            assert st["active_model_id"] == "qwen4-35b"
            b_ids = [b["model_id"] for b in st["backends"]]
            assert b_ids == ["qwen4-35b", "nemochonk-nano-95b-a7b"]
            assert st["backends"][0]["supports_kv"] is True
            assert st["backends"][1]["supports_kv"] is False
            assert all("vllm_url" not in b for b in st["backends"])
            assert "qwen4-35b" in st["known_models"] and "nemochonk-nano-95b-a7b" in st["known_models"]

            # 3. Upsert model-scoped memories (plus one custom model scope)
            _http_post(f"{base}/api/db/upsert", {
                "lesson_id": "QW-ONLY",
                "rule": "Apply qwenalpha formatting rule.",
                "model_scope": "qwen4-35b",
            })
            _http_post(f"{base}/api/db/upsert", {
                "lesson_id": "NC-ONLY",
                "rule": "Apply nemobeta formatting rule.",
                "model_scope": "nemochonk-nano-95b-a7b",
            })
            _http_post(f"{base}/api/db/upsert", {
                "lesson_id": "CUSTOM-ONLY",
                "rule": "Custom model rule.",
                "model_scope": "llama3-70b",
            })

            _, raw_l = _http_get(f"{base}/api/db/lessons")
            dl = json.loads(raw_l)
            assert "llama3-70b" in dl["known_models"]

            # 4. On qwen4-35b, QW-ONLY fires and NC-ONLY does NOT
            _, c_qw = _http_post(f"{base}/api/chat", {
                "message": "qwenalpha formatting rule and nemobeta formatting rule",
                "mode": "on",
            })
            assert "QW-ONLY" in c_qw["active_lesson_ids"]
            assert "NC-ONLY" not in c_qw["active_lesson_ids"]

            # 5. Unknown model returns 400 {"error": "unknown_model"}
            try:
                _http_post(f"{base}/api/model", {"model_id": "does-not-exist"})
                raise AssertionError("Expected 400 for unknown model")
            except urllib.error.HTTPError as exc:
                assert exc.code == 400
                assert json.loads(exc.read().decode("utf-8"))["error"] == "unknown_model"

            # 6. Switch to nemochonk-nano-95b-a7b -> NC-ONLY fires, QW-ONLY does NOT
            _, sw = _http_post(f"{base}/api/model", {"model_id": "nemochonk-nano-95b-a7b"})
            assert sw["ok"] is True
            assert sw["active_model_id"] == "nemochonk-nano-95b-a7b"
            assert sw["supports_kv"] is False
            assert sw["state"]["active_model_id"] == "nemochonk-nano-95b-a7b"

            _, raw_comp = _http_get(f"{base}/api/db/lessons?model_fingerprint=nemochonk-nano-95b-a7b")
            comp_ids = {l["lesson_id"] for l in json.loads(raw_comp)["lessons"]}
            assert "NC-ONLY" in comp_ids and "QW-ONLY" not in comp_ids and "CUSTOM-ONLY" not in comp_ids

            _, c_nc = _http_post(f"{base}/api/chat", {
                "message": "qwenalpha formatting rule and nemobeta formatting rule",
                "mode": "on",
            })
            assert "NC-ONLY" in c_nc["active_lesson_ids"]
            assert "QW-ONLY" not in c_nc["active_lesson_ids"]
        finally:
            httpd.shutdown()
            httpd.server_close()
            state.close()

        # 7. ui_cli --help lists --backend
        proc = subprocess.run(
            [sys.executable, "-m", "universal_attn_memory.ui_cli", "--help"],
            capture_output=True, text=True, check=True,
            env={**os.environ, "PYTHONPATH": str(PKG_ROOT)},
        )
        assert "--backend" in proc.stdout

    print("[PASS] test_multi_backend_model_switcher (backends, known_models, /api/model switch, 400 unknown, chat isolation, ui_cli --backend)")


if __name__ == "__main__":
    test_demo_console_end_to_end()
    test_ball7_ckpt_preload_export()
    test_db_manager_endpoints_file_wal()
    test_skills_and_self_tuning_endpoints()
    test_model_scoped_memories_endpoints()
    test_multi_user_vault_ui_isolation()
    test_multi_backend_model_switcher()
    print("\nALL_DEMO_CONSOLE_CPU_TESTS_PASSED")
