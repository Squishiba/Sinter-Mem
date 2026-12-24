# SPDX-License-Identifier: Apache-2.0
"""CPU unit tests for storage-agnostic LessonStore (SQLiteLessonStore + JsonlLessonStore)."""

from __future__ import annotations

import json
import pathlib
import subprocess
import sys
import tempfile
import threading

import torch

ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import sinter
from universal_attn_memory import (
    CompiledArtifactRef,
    GenericGQAMemoryAdapter,
    JsonlLessonStore,
    LessonGateEntry,
    LessonSpec,
    LessonStore,
    MemoryLifecycleManager,
    ProjectConfig,
    SQLiteLessonStore,
    SinterEngine,
    StoredLesson,
)


def _run_shared_contract_tests(store: LessonStore, label: str) -> None:
    assert isinstance(store, LessonStore), f"{label} does not satisfy LessonStore protocol"

    t0 = 1_700_000_000.0
    l1 = StoredLesson(
        lesson_id="SC2-31",
        rule="Always start Bash scripts with set -euo pipefail.",
        memory_type="behavior",
        status="active",
        pinned=True,
        created_at=t0,
        applicable=["Write a bash script to back up logs"],
        near_miss=["Explain bash history expansion"],
        metadata={"family": "shell", "gain_active": 4.0},
    )
    l2 = StoredLesson(
        lesson_id="FACT-CAT",
        rule="The user's cat is named Mochi.",
        memory_type="exact_fact",
        status="active",
        pinned=False,
        created_at=t0 + 1.0,
        applicable=["What is my cat's name?"],
    )
    l3 = StoredLesson(
        lesson_id="OLD-01",
        rule="Deprecated legacy Python formatting rule.",
        memory_type="behavior",
        status="archived",
        pinned=False,
        created_at=t0 + 2.0,
        reason="stale",
    )

    store.put(l1)
    store.put(l2)
    store.put(l3)

    got1 = store.get("SC2-31")
    assert got1 is not None
    assert got1.rule == l1.rule
    assert got1.pinned is True
    assert got1.applicable == l1.applicable
    assert store.get("NOPE") is None

    # Filtering
    assert {x.lesson_id for x in store.list_lessons(status="active")} == {"SC2-31", "FACT-CAT"}
    assert {x.lesson_id for x in store.list_lessons(memory_type="exact_fact")} == {"FACT-CAT"}
    assert {x.lesson_id for x in store.list_lessons(pinned=True)} == {"SC2-31"}
    assert {x.lesson_id for x in store.list_lessons(status="archived")} == {"OLD-01"}

    # Atomic batch fire + lifecycle update
    store.record_fire_batch(["SC2-31", "FACT-CAT", "SC2-31"], ts=t0 + 50.0)
    assert store.get("SC2-31").fire_count == 2
    assert store.get("SC2-31").last_fired_at == t0 + 50.0
    assert store.get("FACT-CAT").fire_count == 1

    upd = store.update_lifecycle("FACT-CAT", pushback_count=2, reason="tightened")
    assert upd.pushback_count == 2
    assert upd.reason == "tightened"
    assert store.get("FACT-CAT").rule == l2.rule  # rule text preserved!

    # Events
    store.append_event("SC2-31", "registered", {"src": "test"}, ts=t0)
    store.append_event("SC2-31", "pin", {"pinned": True}, ts=t0 + 5.0)
    store.append_event("FACT-CAT", "tightened", {"step": 1}, ts=t0 + 6.0)
    evs_sc = store.list_events("SC2-31", limit=10)
    assert len(evs_sc) == 2
    assert evs_sc[0]["event_type"] == "pin"
    assert len(store.list_events(limit=2)) == 2

    # Search
    hits_bash = store.search("pipefail")
    assert [h.lesson_id for h in hits_bash] == ["SC2-31"]
    hits_mochi = store.search("Mochi", status="active")
    assert [h.lesson_id for h in hits_mochi] == ["FACT-CAT"]
    assert store.search("legacy", status="active") == []
    assert [h.lesson_id for h in store.search("legacy", status="archived")] == ["OLD-01"]

    # Round-trip helpers
    sr = got1.to_source_record()
    assert StoredLesson.from_source_record(sr).lesson_id == "SC2-31"
    got1_after = store.get("SC2-31")
    assert got1_after is not None
    lr = got1_after.to_lifecycle_record()
    assert lr.pinned is True and lr.fire_count == 2
    print(f"[PASS] shared_contract ({label})")


def test_sqlite_and_jsonl_contracts() -> None:
    with tempfile.TemporaryDirectory() as td:
        db_path = pathlib.Path(td) / "sinter.db"
        jsonl_path = pathlib.Path(td) / "lessons.jsonl"

        with SQLiteLessonStore(db_path) as sdb:
            wal_mode = sdb._conn.execute("PRAGMA journal_mode;").fetchone()[0]
            assert str(wal_mode).lower() == "wal", f"expected WAL mode, got {wal_mode}"
            _run_shared_contract_tests(sdb, f"SQLiteLessonStore(fts5={sdb.has_fts5})")

        jstore = JsonlLessonStore(jsonl_path)
        _run_shared_contract_tests(jstore, "JsonlLessonStore")
        # Reload JsonlLessonStore from disk to confirm atomic persistence
        jstore2 = JsonlLessonStore(jsonl_path)
        assert jstore2.get("SC2-31").fire_count == 2
        assert jstore2.get("FACT-CAT").pushback_count == 2


def test_sqlite_multithreaded_stress() -> None:
    with tempfile.TemporaryDirectory() as td:
        db_path = pathlib.Path(td) / "stress.db"
        with SQLiteLessonStore(db_path) as sdb:
            sdb.put(StoredLesson(lesson_id="HOT", rule="Always check return codes."))
            errors: list[Exception] = []

            def _worker(tid: int) -> None:
                try:
                    for i in range(25):
                        sdb.record_fire_batch(["HOT"], ts=1_700_000_000.0 + tid * 100 + i)
                        sdb.put(
                            StoredLesson(
                                lesson_id=f"T{tid}_{i}",
                                rule=f"Worker {tid} rule {i}",
                                memory_type="behavior",
                            )
                        )
                except Exception as exc:  # pragma: no cover
                    errors.append(exc)

            threads = [threading.Thread(target=_worker, args=(t,)) for t in range(4)]
            for th in threads:
                th.start()
            for th in threads:
                th.join()

            assert not errors, f"Concurrent SQLite errors: {errors}"
            assert sdb.get("HOT").fire_count == 100
            assert len(sdb.list_lessons()) == 101
    print("[PASS] test_sqlite_multithreaded_stress (4 threads x 25 ops, fire_count=100)")


def test_compiled_artifact_refs() -> None:
    with tempfile.TemporaryDirectory() as td:
        db_path = pathlib.Path(td) / "artifacts.db"
        with SQLiteLessonStore(db_path) as sdb:
            sdb.put(StoredLesson(lesson_id="SC2-31", rule="Always start Bash scripts with set -euo pipefail."))
            refs = [
                CompiledArtifactRef("SC2-31", "qwen4-35b", 19, "artifacts/qwen4_l19.sinter.bin", "aa" * 32, "sinter-bin/v1"),
                CompiledArtifactRef("SC2-31", "llama-3.2-3b", 18, "artifacts/llama_l18.sinter.bin", "bb" * 32, "sinter-bin/v1"),
                CompiledArtifactRef("SC2-31", "gemma-4-e2b", 14, "artifacts/gemma_l14.sinter.bin", "cc" * 32, "sinter-bin/v1"),
            ]
            for r in refs:
                sdb.put_artifact_ref(r)
            all_refs = sdb.get_artifact_refs(lesson_id="SC2-31")
            assert len(all_refs) == 3
            assert [r.layer_id for r in all_refs] == [14, 18, 19]
            assert sdb.get_artifact_refs(model_id="llama-3.2-3b")[0].sha256 == "bb" * 32
            assert sdb.get_artifact_refs(layer_id=19)[0].model_id == "qwen4-35b"
            # Verify DB stays tiny (pointers only, no tensor blobs!)
            assert db_path.stat().st_size < 128 * 1024
            # Verify compiled_artifacts has zero BLOB columns
            cols = sdb._conn.execute("PRAGMA table_info(compiled_artifacts);").fetchall()
            assert all(str(c["type"]).upper() != "BLOB" for c in cols)
    print("[PASS] test_compiled_artifact_refs (3 models indexed, 0 BLOB columns)")


def test_jsonl_export_import_roundtrip() -> None:
    t0 = 1_700_000_000.0
    with tempfile.TemporaryDirectory() as td:
        db1_p = pathlib.Path(td) / "db1.db"
        db2_p = pathlib.Path(td) / "db2.db"
        jl_p = pathlib.Path(td) / "export.jsonl"
        plain_p = pathlib.Path(td) / "plain.jsonl"

        with SQLiteLessonStore(db1_p) as db1:
            db1.put(StoredLesson(
                lesson_id="OLD", rule="Use tabs.", status="superseded",
                superseded_by="NEW", pinned=False, created_at=t0, fire_count=7,
                last_fired_at=t0 + 10.0, reason="style change",
            ))
            db1.put(StoredLesson(
                lesson_id="NEW", rule="Use four spaces.", status="active",
                pinned=True, created_at=t0 + 11.0, fire_count=3,
                last_fired_at=t0 + 20.0,
            ))
            db1.put(StoredLesson(
                lesson_id="GONE", rule="Temp rule.", status="forgotten",
                created_at=t0 + 12.0, reason="user_forget",
            ))
            assert db1.export_jsonl(jl_p) == 3

        with SQLiteLessonStore(db2_p) as db2:
            assert db2.import_jsonl(jl_p) == 3
            old = db2.get("OLD")
            new = db2.get("NEW")
            gone = db2.get("GONE")
            assert old.status == "superseded" and old.superseded_by == "NEW" and old.fire_count == 7
            assert new.pinned is True and new.fire_count == 3 and new.status == "active"
            assert gone.status == "forgotten" and gone.reason == "user_forget"
            assert len(db2.search("spaces")) == 1

            # Plain legacy lessons.jsonl (no lifecycle fields) imports cleanly!
            plain_p.write_text(
                json.dumps({"lesson_id": "LEG-1", "lesson_text": "Plain legacy rule."}) + "\n",
                encoding="utf-8",
            )
            assert db2.import_jsonl(plain_p) == 1
            leg = db2.get("LEG-1")
            assert leg.status == "active" and leg.pinned is False and leg.fire_count == 0
    print("[PASS] test_jsonl_export_import_roundtrip")


def test_lifecycle_manager_sqlite_and_engine_e2e() -> None:
    d = 32
    adapter = GenericGQAMemoryAdapter(
        layer_id=19, num_q_heads=2, num_kv_heads=1, head_dim=d, v_head_dim=d,
        kv_dtype="float32", rope_mode="none",
    )
    va = torch.zeros(d); va[0] = 1.0
    vb = torch.zeros(d); vb[1] = 1.0
    vc = torch.zeros(d); vc[2] = 1.0
    with tempfile.TemporaryDirectory() as td:
        db_path = pathlib.Path(td) / "sinter.db"
        with SQLiteLessonStore(db_path) as db:
            db.put(StoredLesson(lesson_id="L_A", rule="Rule A behavior.", created_at=1_700_000_000.0))
            db.put(StoredLesson(lesson_id="L_B", rule="Rule B behavior.", created_at=1_700_000_000.0))
            db.put(StoredLesson(lesson_id="L_C", rule="Rule C behavior.", created_at=1_700_000_000.0))
            mgr = MemoryLifecycleManager(store=db)
            eng = SinterEngine(adapter, rows_per_lesson=4, pool_mode="window_max", window_size=4, window_stride=2, lifecycle=mgr)
            eng.add_behavior_lesson(
                LessonSpec("L_A", torch.randn(4, 1, d), torch.randn(4, 1, d), layer_id=19),
                LessonGateEntry("L_A", va * 4.0, -1.5, threshold=0.55, gain_active=2.0, layer_id=19),
            )
            eng.add_behavior_lesson(
                LessonSpec("L_B", torch.randn(4, 1, d), torch.randn(4, 1, d), layer_id=19),
                LessonGateEntry("L_B", vb * 4.0, -1.5, threshold=0.55, gain_active=2.0, layer_id=19),
            )
            eng.add_behavior_lesson(
                LessonSpec("L_C", torch.randn(4, 1, d), torch.randn(4, 1, d), layer_id=19),
                LessonGateEntry("L_C", vc * 4.0, -1.5, threshold=0.55, gain_active=2.0, layer_id=19),
            )

            # Fires persisted automatically
            eng.prepare_turn(va.unsqueeze(0).repeat(6, 1))
            eng.prepare_turn(va.unsqueeze(0).repeat(6, 1))
            assert db.get("L_A").fire_count == 2

            # Pushback quarantine persisted automatically
            for _ in range(3):
                mgr.record_pushback("L_B", engine=eng, quarantine_after=3)
            assert db.get("L_B").status == "quarantined"

            # Archive + restore persisted automatically
            mgr.archive("L_C", engine=eng, reason="seasonal")
            assert db.get("L_C").status == "archived"
            mgr.restore("L_C", reason="needed_again")
            assert db.get("L_C").status == "active"

            # Audit trail captured
            assert any(e["event_type"] == "quarantined" for e in db.list_events("L_B"))
            assert [e["event_type"] for e in db.list_events("L_C")][:2] == ["restored", "archived"]

        # Reload into a brand-new manager instance
        with SQLiteLessonStore(db_path) as db2:
            mgr2 = MemoryLifecycleManager(store=db2)
            assert mgr2.records["L_A"].fire_count == 2
            assert mgr2.records["L_A"].status == "active"
            assert mgr2.records["L_B"].status == "quarantined"
            assert mgr2.records["L_B"].pushback_count == 3
            assert mgr2.records["L_C"].status == "active"
    print("[PASS] test_lifecycle_manager_sqlite_and_engine_e2e")


def test_cli_sqlite_roundtrip() -> None:
    now = 1_800_000_000.0
    old_ts = now - 120 * 86400.0
    with tempfile.TemporaryDirectory() as td:
        td_p = pathlib.Path(td)
        src_p = td_p / "src.jsonl"
        db_p = td_p / "sinter.db"
        out_p = td_p / "out.jsonl"
        rows = [
            {"lesson_id": "STALE-1", "lesson_text": "Old stale habit.", "created_at": old_ts, "last_fired_at": old_ts, "pinned": False},
            {"lesson_id": "PIN-1", "lesson_text": "Core pinned habit.", "created_at": old_ts, "last_fired_at": old_ts, "pinned": True},
        ]
        src_p.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

        p_imp = subprocess.run(
            [sys.executable, "-m", "universal_attn_memory.mint_cli", "--mode", "import-jsonl",
             "--db", str(db_p), "--sources", str(src_p)],
            cwd=str(ROOT), capture_output=True, text=True, check=True,
        )
        assert json.loads(p_imp.stdout)["imported"] == 2

        p_info = subprocess.run(
            [sys.executable, "-m", "universal_attn_memory.mint_cli", "--mode", "info", "--db", str(db_p)],
            cwd=str(ROOT), capture_output=True, text=True, check=True,
        )
        info_obj = json.loads(p_info.stdout)
        assert info_obj["db_num_lessons"] == 2
        assert info_obj["db_by_status"]["active"] == 2

        p_pr = subprocess.run(
            [sys.executable, "-m", "universal_attn_memory.mint_cli", "--mode", "prune",
             "--db", str(db_p), "--max-idle-days", "60"],
            cwd=str(ROOT), capture_output=True, text=True, check=True,
        )
        pr_obj = json.loads(p_pr.stdout)
        assert pr_obj["report"]["archived_ids"] == ["STALE-1"]
        assert pr_obj["report"]["pinned_protected_ids"] == ["PIN-1"]

        p_rs = subprocess.run(
            [sys.executable, "-m", "universal_attn_memory.mint_cli", "--mode", "restore",
             "--db", str(db_p), "--lesson-id", "STALE-1"],
            cwd=str(ROOT), capture_output=True, text=True, check=True,
        )
        assert json.loads(p_rs.stdout)["record"]["status"] == "active"

        p_exp = subprocess.run(
            [sys.executable, "-m", "universal_attn_memory.mint_cli", "--mode", "export-jsonl",
             "--db", str(db_p), "--out", str(out_p)],
            cwd=str(ROOT), capture_output=True, text=True, check=True,
        )
        assert json.loads(p_exp.stdout)["exported"] == 2
        reloaded = JsonlLessonStore(out_p)
        assert reloaded.get("STALE-1").status == "active"
        assert reloaded.get("PIN-1").pinned is True
    print("[PASS] test_cli_sqlite_roundtrip")


def test_legacy_db_migration_and_project_filters() -> None:
    import sqlite3

    with tempfile.TemporaryDirectory() as td:
        db_p = pathlib.Path(td) / "legacy.db"
        conn = sqlite3.connect(str(db_p))
        conn.executescript(
            """
            CREATE TABLE lessons (
                lesson_id       TEXT PRIMARY KEY,
                rule            TEXT NOT NULL,
                memory_type     TEXT NOT NULL DEFAULT 'behavior',
                status          TEXT NOT NULL DEFAULT 'active',
                pinned          INTEGER NOT NULL DEFAULT 0,
                created_at      REAL NOT NULL,
                last_fired_at   REAL,
                fire_count      INTEGER NOT NULL DEFAULT 0,
                pushback_count  INTEGER NOT NULL DEFAULT 0,
                superseded_by   TEXT,
                reason          TEXT NOT NULL DEFAULT '',
                applicable_json TEXT NOT NULL DEFAULT '[]',
                near_miss_json  TEXT NOT NULL DEFAULT '[]',
                metadata_json   TEXT NOT NULL DEFAULT '{}'
            );
            INSERT INTO lessons (lesson_id, rule, created_at)
            VALUES ('LEG-OLD', 'Legacy rule preserved across migration.', 1700000000.0);
            """
        )
        conn.commit()
        conn.close()

        with SQLiteLessonStore(db_p) as sdb:
            # Verify migrated columns + default global project
            leg = sdb.get("LEG-OLD")
            assert leg is not None
            assert leg.rule == "Legacy rule preserved across migration."
            assert leg.project_id == "global"
            assert leg.stability_turns == 30.0
            assert leg.last_fired_turn == 0
            assert sdb.get_project("global") is not None

            # Create projects + test filtering & search scoping
            sdb.put_project(ProjectConfig(project_id="sinter", name="Sinter"))
            sdb.put_project(ProjectConfig(project_id="stm32", name="STM32", fade_mode="keep_forever"))
            sdb.put(StoredLesson(lesson_id="SIN-1", rule="Use Lowdin ortho for Sinter.", project_id="sinter", stability_turns=45.0, last_fired_turn=5))
            sdb.put(StoredLesson(lesson_id="MCU-1", rule="Check STM32 clock tree first.", project_id="stm32"))

            assert sdb.increment_project_turn("sinter", 3) == 3
            assert sdb.get_project("stm32").active_turns == 0
            assert {x.lesson_id for x in sdb.list_lessons(project_id="sinter")} == {"SIN-1"}
            assert {x.lesson_id for x in sdb.list_lessons(project_id="sinter", include_global=True)} == {"SIN-1", "LEG-OLD"}
            assert [x.lesson_id for x in sdb.search("clock", project_id="sinter", include_global=True)] == []
            assert [x.lesson_id for x in sdb.search("clock", project_id="stm32")] == ["MCU-1"]
            assert [x.lesson_id for x in sdb.search("Legacy", project_id="stm32", include_global=True)] == ["LEG-OLD"]

            # JSONL round-trip preserves project/fade columns
            jl = pathlib.Path(td) / "proj_export.jsonl"
            assert sdb.export_jsonl(jl) == 3

        jstore = JsonlLessonStore(jl)
        jstore.put_project(ProjectConfig(project_id="stm32", name="STM32", fade_mode="keep_forever"))
        assert jstore.get("SIN-1").project_id == "sinter"
        assert jstore.get("SIN-1").stability_turns == 45.0
        assert jstore.get("SIN-1").last_fired_turn == 5
        assert {x.lesson_id for x in jstore.list_lessons(project_id="sinter", include_global=True)} == {"SIN-1", "LEG-OLD"}
        assert jstore.increment_project_turn("stm32", 4) == 4
        assert JsonlLessonStore(jl).get_project("stm32").active_turns == 4
    print("[PASS] test_legacy_db_migration_and_project_filters")


def test_public_exports() -> None:
    for name in ("StoredLesson", "CompiledArtifactRef", "LessonStore", "SQLiteLessonStore", "JsonlLessonStore", "FADE_MODES", "ProjectConfig"):
        assert hasattr(sinter, name), f"sinter missing {name}"
    print("[PASS] test_public_exports")


def main() -> None:
    torch.manual_seed(0)
    test_public_exports()
    test_sqlite_and_jsonl_contracts()
    test_sqlite_multithreaded_stress()
    test_compiled_artifact_refs()
    test_jsonl_export_import_roundtrip()
    test_lifecycle_manager_sqlite_and_engine_e2e()
    test_cli_sqlite_roundtrip()
    test_legacy_db_migration_and_project_filters()
    print("ALL test_store.py CHECKS PASSED")


if __name__ == "__main__":
    main()
