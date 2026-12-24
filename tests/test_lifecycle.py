# SPDX-License-Identifier: Apache-2.0
"""CPU unit tests for MemoryLifecycleManager, pruning, pushback self-healing & CLI."""

from __future__ import annotations

import json
import pathlib
import subprocess
import sys
import tempfile

import torch

ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import sinter
from universal_attn_memory import (
    LESSON_STATUSES,
    AnalyticProjectionConsolidator,
    AutoMintController,
    ExactFactEntry,
    ExactFactStore,
    GenericGQAMemoryAdapter,
    LayerHiddenRelevanceGate,
    LessonAdmissionHead,
    LessonCompiler,
    LessonGateEntry,
    LessonSourceRecord,
    LessonSpec,
    MemoryBall,
    MemoryBallBundle,
    MemoryLifecycleManager,
    ProjectConfig,
    SinterEngine,
    compute_retention,
    load_lesson_sources_jsonl,
)


def _make_adapter(d: int = 32) -> GenericGQAMemoryAdapter:
    return GenericGQAMemoryAdapter(
        layer_id=19,
        num_q_heads=2,
        num_kv_heads=1,
        head_dim=d,
        v_head_dim=d,
        kv_dtype="float32",
        rope_mode="none",
    )


def _make_spec(lid: str, d: int = 32, r: int = 4, seed: int = 0) -> LessonSpec:
    g = torch.Generator().manual_seed(seed)
    return LessonSpec(
        lesson_id=lid,
        keys=torch.randn((r, 1, d), generator=g),
        values=torch.randn((r, 1, d), generator=g),
        layer_id=19,
        metadata={"lesson_text": lid},
    )


def _unit_vec(idx: int, d: int = 32) -> torch.Tensor:
    v = torch.zeros(d, dtype=torch.float32)
    v[idx] = 1.0
    return v


def test_engine_auto_telemetry() -> None:
    d = 32
    mgr = MemoryLifecycleManager()
    eng = SinterEngine(
        _make_adapter(d),
        rows_per_lesson=4,
        pool_mode="window_max",
        window_size=4,
        window_stride=2,
        lifecycle=mgr,
    )
    va = _unit_vec(0, d)
    vb = _unit_vec(1, d)
    eng.add_behavior_lesson(
        _make_spec("L_BASH", d, 4, seed=1),
        LessonGateEntry("L_BASH", va * 4.0, -1.5, threshold=0.55, gain_active=2.0, layer_id=19),
    )
    eng.add_exact_fact(
        ExactFactEntry("F_CAT", "The user's cat is named Mochi.", threshold=0.55),
        LessonGateEntry("F_CAT", vb * 4.0, -1.5, threshold=0.55, gain_active=0.0, layer_id=19),
    )
    assert set(mgr.active_ids()) == {"L_BASH", "F_CAT"}
    assert mgr.records["L_BASH"].fire_count == 0
    assert mgr.records["F_CAT"].last_fired_at is None

    # Prompt triggering both behavior + exact fact
    seq = ((va + vb) / (2.0 ** 0.5)).unsqueeze(0).repeat(6, 1)
    res = eng.prepare_turn(seq)
    assert res.active_behavior_ids == ["L_BASH"]
    assert res.active_fact_ids == ["F_CAT"]
    assert mgr.records["L_BASH"].fire_count == 1
    assert mgr.records["F_CAT"].fire_count == 1
    assert mgr.records["L_BASH"].last_fired_at is not None
    assert mgr.records["F_CAT"].last_fired_at is not None

    # Second fire on behavior only
    seq_a = va.unsqueeze(0).repeat(6, 1)
    eng.prepare_turn(seq_a)
    assert mgr.records["L_BASH"].fire_count == 2
    assert mgr.records["F_CAT"].fire_count == 1
    print("[PASS] test_engine_auto_telemetry")


def test_pushback_self_healing_and_pin_protection() -> None:
    d = 32
    mgr = MemoryLifecycleManager()
    eng = SinterEngine(
        _make_adapter(d),
        rows_per_lesson=4,
        pool_mode="window_max",
        window_size=4,
        window_stride=2,
        lifecycle=mgr,
    )
    va = _unit_vec(0, d)
    vb = _unit_vec(1, d)
    eng.add_behavior_lesson(
        _make_spec("L_A", d, 4, seed=10),
        LessonGateEntry("L_A", va * 3.0, -1.0, threshold=0.55, gain_active=2.0, layer_id=19),
    )
    eng.add_behavior_lesson(
        _make_spec("L_B", d, 4, seed=20),
        LessonGateEntry("L_B", vb * 3.0, -1.0, threshold=0.55, gain_active=2.0, layer_id=19),
    )
    assert eng.gate is not None
    sib_w_before = eng.gate.entries["L_B"].weight.clone()
    sib_b_before = eng.gate.entries["L_B"].bias
    sib_tau_before = eng.gate.entries["L_B"].threshold
    sib_seq = vb.unsqueeze(0).repeat(6, 1)
    sib_prob_before = float(eng.gate.score_sequence_tensor(sib_seq)[0, 1].item())

    # Misfiring prompt that overlaps va + noise dimension 2
    vc = _unit_vec(2, d)
    misfire_vec = (0.75 * va + 0.66 * vc)
    misfire_vec = misfire_vec / misfire_vec.norm()
    misfire_seq = misfire_vec.unsqueeze(0).repeat(6, 1)

    # Strike 1: tightens ONLY L_A; L_B bit-exact untouched!
    r1 = mgr.record_pushback(
        "L_A",
        hidden_states=misfire_seq,
        engine=eng,
        tau_step=0.06,
        quarantine_after=3,
        neg_steps=20,
        neg_lr=0.4,
    )
    assert r1["action"] == "tightened"
    assert r1["pushback_count"] == 1
    assert r1["neg_prob_after"] < r1["neg_prob_before"]
    assert abs(r1["new_threshold"] - 0.61) < 1e-6
    assert torch.equal(eng.gate.entries["L_B"].weight, sib_w_before)
    assert eng.gate.entries["L_B"].bias == sib_b_before
    assert eng.gate.entries["L_B"].threshold == sib_tau_before
    sib_prob_after = float(eng.gate.score_sequence_tensor(sib_seq)[0, 1].item())
    assert sib_prob_after == sib_prob_before

    # Strike 2: tightens further, still active
    r2 = mgr.record_pushback(
        "L_A",
        hidden_states=misfire_seq,
        engine=eng,
        tau_step=0.06,
        quarantine_after=3,
        neg_steps=20,
        neg_lr=0.4,
    )
    assert r2["action"] == "tightened"
    assert r2["pushback_count"] == 2
    assert r2["new_threshold"] > r1["new_threshold"]
    assert mgr.records["L_A"].status == "active"

    # Strike 3: auto-quarantines unpinned L_A with 0.000000 leak!
    r3 = mgr.record_pushback("L_A", engine=eng, quarantine_after=3)
    assert r3["action"] == "quarantined"
    assert r3["removed_from_engine"] is True
    assert mgr.records["L_A"].status == "quarantined"
    chk = eng.prepare_turn(va.unsqueeze(0).repeat(6, 1))
    assert chk.active_behavior_ids == []
    assert chk.active_rows == 0
    k_act, v_act, rb_act = eng.get_active_kv(0)
    assert k_act.shape[0] == 0 and v_act.shape[0] == 0 and rb_act.shape[0] == 0

    # Pinned protection: L_B survives 3 pushbacks unless force_quarantine=True!
    mgr.pin("L_B", True)
    for _ in range(3):
        rp = mgr.record_pushback("L_B", engine=eng, quarantine_after=3)
    assert rp["action"] == "tightened"
    assert rp["pinned_protected"] is True
    assert mgr.records["L_B"].status == "active"
    assert "L_B" in eng.runtime.library

    rf = mgr.record_pushback("L_B", engine=eng, quarantine_after=3, force_quarantine=True)
    assert rf["action"] == "quarantined"
    assert mgr.records["L_B"].status == "quarantined"
    print("[PASS] test_pushback_self_healing_and_pin_protection")


def test_detect_conflicts() -> None:
    d = 32
    mgr = MemoryLifecycleManager()
    gate = LayerHiddenRelevanceGate(feature_dim=d, pool_mode="window_max")
    w_base = _unit_vec(0, d)
    w_near = 0.96 * _unit_vec(0, d) + 0.28 * _unit_vec(1, d)
    w_near = w_near / w_near.norm()

    gate.add_entry(
        LessonGateEntry(
            "BASH_STRICT",
            w_base,
            0.0,
            metadata={"lesson_text": "Always add set -euo pipefail header to bash scripts"},
        )
    )
    gate.add_entry(
        LessonGateEntry(
            "ARCHIVED_OLD",
            w_base,
            0.0,
            metadata={"lesson_text": "Legacy incompatible python logging convention"},
        )
    )
    mgr.register("BASH_STRICT")
    mgr.archive("ARCHIVED_OLD", reason="old")

    # Contradictory rule in same trigger cone (high cos, low Jaccard) -> FLAGGED!
    conflicts = mgr.detect_conflicts(
        w_near,
        "Omit shell strict mode flags for quick prototypes",
        gate=gate,
        conflict_cos_threshold=0.85,
        max_duplicate_text_sim=0.30,
    )
    assert len(conflicts) == 1
    assert conflicts[0].existing_id == "BASH_STRICT"
    assert conflicts[0].gate_cos >= 0.85
    assert conflicts[0].text_sim < 0.30

    # True duplicate (high cos, high Jaccard) -> NOT flagged as conflict!
    dup_conflicts = mgr.detect_conflicts(
        w_near,
        "Add set -euo pipefail header in bash scripts",
        gate=gate,
        conflict_cos_threshold=0.85,
        max_duplicate_text_sim=0.30,
    )
    assert dup_conflicts == []
    print("[PASS] test_detect_conflicts")


def test_prune_stale_and_restore() -> None:
    d = 32
    t0 = 1_700_000_000.0
    mgr = MemoryLifecycleManager()
    eng = SinterEngine(
        _make_adapter(d),
        rows_per_lesson=4,
        pool_mode="window_max",
        window_size=4,
        window_stride=2,
        lifecycle=mgr,
    )
    sp_old = _make_spec("L_OLD", d, 4, seed=1)
    ge_old = LessonGateEntry("L_OLD", _unit_vec(0, d) * 4.0, -1.0, threshold=0.55, gain_active=2.0, layer_id=19)
    sp_pin = _make_spec("L_PIN", d, 4, seed=2)
    ge_pin = LessonGateEntry("L_PIN", _unit_vec(1, d) * 4.0, -1.0, threshold=0.55, gain_active=2.0, layer_id=19)
    sp_hot = _make_spec("L_HOT", d, 4, seed=3)
    ge_hot = LessonGateEntry("L_HOT", _unit_vec(2, d) * 4.0, -1.0, threshold=0.55, gain_active=2.0, layer_id=19)

    eng.add_behavior_lesson(sp_old, ge_old)
    eng.add_behavior_lesson(sp_pin, ge_pin)
    eng.add_behavior_lesson(sp_hot, ge_hot)

    mgr.records["L_OLD"].created_at = t0
    mgr.records["L_PIN"].created_at = t0
    mgr.pin("L_PIN", True, now=t0)
    mgr.records["L_HOT"].created_at = t0
    mgr.record_fire(["L_HOT"], now=t0 + 80 * 86400.0)

    now = t0 + 90 * 86400.0
    dry = mgr.prune_stale(max_idle_days=60.0, engine=eng, now=now, dry_run=True)
    assert dry.dry_run is True
    assert dry.archived_ids == ["L_OLD"]
    assert dry.pinned_protected_ids == ["L_PIN"]
    assert "L_OLD" in eng.runtime.library  # untouched by dry-run!

    real = mgr.prune_stale(max_idle_days=60.0, engine=eng, now=now, dry_run=False)
    assert real.archived_ids == ["L_OLD"]
    assert mgr.records["L_OLD"].status == "archived"
    assert mgr.records["L_PIN"].status == "active"
    assert mgr.records["L_HOT"].status == "active"
    assert "L_OLD" not in eng.runtime.library

    # Bump pushback then restore -> active, pushback_count == 0, re-mounted!
    mgr.records["L_OLD"].pushback_count = 2
    rec = mgr.restore("L_OLD", spec=sp_old, gate_entry=ge_old, engine=eng, now=now + 10.0)
    assert rec.status == "active"
    assert rec.pushback_count == 0
    assert "L_OLD" in eng.runtime.library
    assert mgr.records["L_OLD"].history[-1]["previous_status"] == "archived"

    # Persistence round-trip via JSON
    with tempfile.TemporaryDirectory() as td:
        p = pathlib.Path(td) / "lifecycle.json"
        mgr.save_json(p)
        mgr2 = MemoryLifecycleManager.load_json(p)
        assert mgr2.records["L_OLD"].status == "active"
        assert mgr2.records["L_PIN"].pinned is True
        assert mgr2.records["L_HOT"].fire_count == 1
    print("[PASS] test_prune_stale_and_restore")


class _AlwaysTriggerHead(LessonAdmissionHead):
    def __init__(self, d: int = 32) -> None:
        super().__init__(hidden_dim=d, bottleneck_dim=0)

    def decide(self, hidden_states, *, threshold=0.65, include_session=False, is_hc=False):
        from universal_attn_memory.admission_head import AdmissionDecision
        return AdmissionDecision(
            label="durable_lesson",
            probs=(0.01, 0.01, 0.98),
            p_admit=0.98,
            triggered=True,
            peak_window_idx=-1,
            latency_us=10.0,
        )


def test_automint_forget_and_replace_dual_mode() -> None:
    d = 32
    mgr = MemoryLifecycleManager()
    compiler = LessonCompiler(layer_id=19, writer=None, consolidator=AnalyticProjectionConsolidator())
    fact_store = ExactFactStore(feature_dim=d, pool_mode="window_max")
    adapter = _make_adapter(d)

    # Seed existing behavior & exact fact
    existing_spec = _make_spec("B_OLD", d, 4, seed=5)
    existing_ge = LessonGateEntry(
        "B_OLD", _unit_vec(0, d) * 3.0, 0.0, threshold=0.55, gain_active=2.0, layer_id=19,
        metadata={"lesson_text": "Always use tabs in Python files."},
    )
    ball = MemoryBall(layer_ids=(19,))
    ball.add_lesson(existing_spec)
    ball.consolidate(AnalyticProjectionConsolidator())
    gate = LayerHiddenRelevanceGate(feature_dim=d, pool_mode="window_max")
    gate.add_entry(existing_ge)
    bundle = MemoryBallBundle.from_components(ball, adapter, gate, include_raw_lessons=True)
    mgr.register("B_OLD", memory_type="behavior")

    f_old = ExactFactEntry("F_OLD", "The user's cat is named Whiskers.")
    f_old_ge = LessonGateEntry("F_OLD", _unit_vec(3, d) * 3.0, 0.0, threshold=0.55, layer_id=19)
    fact_store.add_fact(f_old, f_old_ge)
    mgr.register("F_OLD", memory_type="exact_fact")

    responses: list[str] = []
    prompts_seen: list[str] = []

    def _distill(prompt: str) -> str:
        prompts_seen.append(prompt)
        return responses.pop(0)

    def _fallback_mint(rec: LessonSourceRecord):
        vec_idx = 0 if "Python" in rec.lesson_text or "spaces" in rec.lesson_text else 3
        w = 0.95 * _unit_vec(vec_idx, d) + 0.31 * _unit_vec(4, d)
        w = (w / w.norm()) * 3.0
        sp = _make_spec(rec.lesson_id, d, 4, seed=abs(hash(rec.lesson_id)) % 1000)
        sp.metadata["lesson_text"] = rec.lesson_text
        ge = LessonGateEntry(
            rec.lesson_id, w, 0.0, threshold=0.55, gain_active=2.0, layer_id=19,
            metadata={"lesson_text": rec.lesson_text},
        )
        return sp, ge

    with tempfile.TemporaryDirectory() as td:
        jsonl_path = pathlib.Path(td) / "lessons.jsonl"
        jsonl_path.write_text(
            json.dumps({"lesson_id": "B_OLD", "lesson_text": "Always use tabs in Python files.", "memory_type": "behavior"}) + "\n"
            + json.dumps({"lesson_id": "F_OLD", "lesson_text": "The user's cat is named Whiskers.", "memory_type": "exact_fact"}) + "\n",
            encoding="utf-8",
        )
        ctrl = AutoMintController(
            _AlwaysTriggerHead(d),
            _distill,
            compiler,
            lessons_jsonl_path=jsonl_path,
            bundle=bundle,
            exact_fact_store=fact_store,
            lifecycle=mgr,
        )
        h = torch.randn(4, d)

        # 1. Replace behavior B_OLD
        responses.append(json.dumps({
            "action": "replace",
            "target_id": "B_OLD",
            "keep": True,
            "scope": "durable_lesson",
            "memory_type": "behavior",
            "rule": "Use four spaces instead of tabs for indentation.",
            "reason": "updated style",
        }))
        ev_rb = ctrl.process_turn(
            h,
            "Switch my indentation rule to 4 spaces.",
            existing_lessons=[("B_OLD", "Always use tabs in Python files.")],
            fallback_mint_fn=_fallback_mint,
        )
        assert ev_rb.action == "replace" and not ev_rb.vetoed
        assert "EXISTING_MEMORIES:" in prompts_seen[-1]
        assert mgr.records["B_OLD"].status == "superseded"
        assert mgr.records["B_OLD"].superseded_by == ev_rb.lesson_id
        assert "B_OLD" not in ctrl.bundle.raw_lessons
        assert ev_rb.lesson_id in ctrl.bundle.raw_lessons

        # 2. Add conflicting behavior in same trigger cone -> conflict logged!
        responses.append(json.dumps({
            "action": "add",
            "keep": True,
            "scope": "durable_lesson",
            "memory_type": "behavior",
            "rule": "Never format notebooks automatically.",
            "reason": "separate rule",
        }))
        ev_conf = ctrl.process_turn(
            h,
            "Actually keep my notebooks unformatted.",
            fallback_mint_fn=lambda rec: (
                LessonSpec(rec.lesson_id, torch.randn(4, 1, d), torch.randn(4, 1, d), layer_id=19, metadata={"lesson_text": rec.lesson_text}),
                LessonGateEntry(
                    rec.lesson_id,
                    (0.95 * _unit_vec(0, d) + 0.31 * _unit_vec(5, d)) * 3.0,
                    0.0,
                    threshold=0.55,
                    gain_active=2.0,
                    layer_id=19,
                    metadata={"lesson_text": rec.lesson_text},
                ),
            ),
        )
        assert ev_conf.action == "add" and not ev_conf.vetoed
        assert ev_conf.detail.get("conflicts"), f"expected conflicts, got {ev_conf.detail}"

        # 3. Replace exact_fact F_OLD
        responses.append(json.dumps({
            "action": "replace",
            "target_id": "F_OLD",
            "keep": True,
            "scope": "durable_lesson",
            "memory_type": "exact_fact",
            "rule": "The user's cat is named Mochi.",
            "reason": "corrected pet name",
        }))
        ev_rf = ctrl.process_turn(h, "My cat is actually Mochi.", fallback_mint_fn=_fallback_mint)
        assert ev_rf.action == "replace" and not ev_rf.vetoed
        assert "F_OLD" not in fact_store.entries
        assert ev_rf.lesson_id in fact_store.entries
        assert mgr.records["F_OLD"].status == "superseded"
        assert mgr.records["F_OLD"].superseded_by == ev_rf.lesson_id

        # 4. Forget exact_fact (empty rule allowed!)
        responses.append(json.dumps({
            "action": "forget",
            "target_id": ev_rf.lesson_id,
            "keep": False,
            "rule": "",
            "reason": "user asked to forget cat name",
        }))
        ev_fg = ctrl.process_turn(h, "Please remove that fact about my cat.", fallback_mint_fn=_fallback_mint)
        assert ev_fg.action == "forget" and not ev_fg.vetoed
        assert ev_rf.lesson_id not in fact_store.entries
        assert mgr.records[ev_rf.lesson_id].status == "forgotten"

        # 5. Forget behavior
        responses.append(json.dumps({
            "action": "forget",
            "target_id": ev_rb.lesson_id,
            "keep": False,
            "rule": "",
            "reason": "remove indentation rule",
        }))
        ev_fgb = ctrl.process_turn(h, "Delete the indentation rule.", fallback_mint_fn=_fallback_mint)
        assert ev_fgb.action == "forget" and not ev_fgb.vetoed
        assert ev_rb.lesson_id not in ctrl.bundle.raw_lessons
        assert mgr.records[ev_rb.lesson_id].status == "forgotten"

        # 6. Tombstone persistence & reload from lessons.jsonl
        mgr_reloaded = MemoryLifecycleManager()
        loaded_n = mgr_reloaded.load_from_jsonl(jsonl_path)
        assert loaded_n >= 4
        assert mgr_reloaded.records["B_OLD"].status == "superseded"
        assert mgr_reloaded.records["F_OLD"].status == "superseded"
        assert mgr_reloaded.records[ev_rf.lesson_id].status == "forgotten"
        assert mgr_reloaded.records[ev_rb.lesson_id].status == "forgotten"
        # Ensure load_lesson_sources_jsonl remains 100% backwards-compatible
        src_recs = load_lesson_sources_jsonl(jsonl_path)
        assert any(r.lesson_id == "B_OLD" for r in src_recs)
    print("[PASS] test_automint_forget_and_replace_dual_mode")


def test_cli_prune_and_restore() -> None:
    d = 32
    now = 1_800_000_000.0
    old_ts = now - 90 * 86400.0
    with tempfile.TemporaryDirectory() as td:
        td_p = pathlib.Path(td)
        jsonl_path = td_p / "lessons.jsonl"
        bundle_path = td_p / "ball.ball.pt"
        rows = [
            {"lesson_id": "L_STALE", "lesson_text": "Old stale rule.", "created_at": old_ts, "last_fired_at": old_ts, "pinned": False},
            {"lesson_id": "L_PIN", "lesson_text": "Core pinned rule.", "created_at": old_ts, "last_fired_at": old_ts, "pinned": True},
        ]
        jsonl_path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

        ball = MemoryBall(layer_ids=(19,))
        ball.add_lesson(_make_spec("L_STALE", d, 4, seed=1))
        ball.add_lesson(_make_spec("L_PIN", d, 4, seed=2))
        ball.consolidate(AnalyticProjectionConsolidator())
        gate = LayerHiddenRelevanceGate(feature_dim=d, pool_mode="window_max")
        gate.add_entry(LessonGateEntry("L_STALE", _unit_vec(0, d), 0.0, layer_id=19))
        gate.add_entry(LessonGateEntry("L_PIN", _unit_vec(1, d), 0.0, layer_id=19))
        MemoryBallBundle.from_components(ball, _make_adapter(d), gate, include_raw_lessons=True).save(bundle_path)

        # Dry run
        p_dry = subprocess.run(
            [sys.executable, "-m", "universal_attn_memory.mint_cli", "--mode", "prune",
             "--sources", str(jsonl_path), "--max-idle-days", "60", "--dry-run"],
            cwd=str(ROOT), capture_output=True, text=True, check=True,
        )
        out_dry = json.loads(p_dry.stdout)
        assert out_dry["report"]["archived_ids"] == ["L_STALE"]
        assert out_dry["report"]["pinned_protected_ids"] == ["L_PIN"]

        # Real prune + bundle update
        p_pr = subprocess.run(
            [sys.executable, "-m", "universal_attn_memory.mint_cli", "--mode", "prune",
             "--sources", str(jsonl_path), "--bundle", str(bundle_path), "--out", str(bundle_path),
             "--max-idle-days", "60"],
            cwd=str(ROOT), capture_output=True, text=True, check=True,
        )
        out_pr = json.loads(p_pr.stdout)
        assert out_pr["bundle_removed"] == ["L_STALE"]
        b_after = MemoryBallBundle.load(bundle_path)
        assert "L_STALE" not in b_after.spans and "L_PIN" in b_after.spans

        # Restore L_STALE in JSONL
        p_rs = subprocess.run(
            [sys.executable, "-m", "universal_attn_memory.mint_cli", "--mode", "restore",
             "--sources", str(jsonl_path), "--lesson-id", "L_STALE"],
            cwd=str(ROOT), capture_output=True, text=True, check=True,
        )
        out_rs = json.loads(p_rs.stdout)
        assert out_rs["record"]["status"] == "active"
        mgr_chk = MemoryLifecycleManager()
        mgr_chk.load_from_jsonl(jsonl_path)
        assert mgr_chk.records["L_STALE"].status == "active"
        assert mgr_chk.records["L_PIN"].status == "active"
        assert mgr_chk.records["L_PIN"].pinned is True
    print("[PASS] test_cli_prune_and_restore")


def test_project_activity_fade_and_scoping() -> None:
    d = 32
    mgr = MemoryLifecycleManager()
    mgr.configure_project(ProjectConfig(project_id="sinter", name="Sinter"))
    mgr.configure_project(ProjectConfig(project_id="stm32", name="STM32"))
    mgr.configure_project(ProjectConfig(project_id="forever", name="Forever", fade_mode="keep_forever"))
    mgr.configure_project(
        ProjectConfig(
            project_id="fast",
            name="FastFade",
            initial_stability_turns=4.0,
            growth_factor=2.0,
            max_stability_turns=64.0,
            archive_threshold=0.25,
        )
    )

    eng = SinterEngine(
        _make_adapter(d),
        rows_per_lesson=4,
        pool_mode="window_max",
        window_size=4,
        window_stride=2,
        lifecycle=mgr,
    )
    va = _unit_vec(0, d)  # global
    vb = _unit_vec(1, d)  # sinter (unused -> fades)
    vc = _unit_vec(2, d)  # sinter (frequently fired -> strengthens)
    vd = _unit_vec(3, d)  # stm32 (break-freeze!)
    ve = _unit_vec(4, d)  # forever
    vf = _unit_vec(5, d)  # fast custom fade
    vp = _unit_vec(6, d)  # sinter pinned

    eng.add_behavior_lesson(_make_spec("L_GLOB", d, 4, seed=1), LessonGateEntry("L_GLOB", va * 4.0, -1.5, 0.55, 2.0, 19), project_id="global")
    eng.add_behavior_lesson(_make_spec("L_SIN_IDLE", d, 4, seed=2), LessonGateEntry("L_SIN_IDLE", vb * 4.0, -1.5, 0.55, 2.0, 19), project_id="sinter")
    eng.add_behavior_lesson(_make_spec("L_SIN_HOT", d, 4, seed=3), LessonGateEntry("L_SIN_HOT", vc * 4.0, -1.5, 0.55, 2.0, 19), project_id="sinter")
    eng.add_behavior_lesson(_make_spec("L_STM", d, 4, seed=4), LessonGateEntry("L_STM", vd * 4.0, -1.5, 0.55, 2.0, 19), project_id="stm32")
    eng.add_behavior_lesson(_make_spec("L_PIN", d, 4, seed=5), LessonGateEntry("L_PIN", vp * 4.0, -1.5, 0.55, 2.0, 19), project_id="sinter")
    mgr.pin("L_PIN", True)
    mgr.register("L_FOR", project_id="forever")
    mgr.register("L_FAST", project_id="fast")

    # 1. Zero cross-project bleed during "stm32" turn (sinter lesson blocked -> 0.000000 leak!)
    mix_sin_stm = ((vb + vd) / (2.0 ** 0.5)).unsqueeze(0).repeat(6, 1)
    r_stm = eng.prepare_turn(mix_sin_stm, project_id="stm32")
    assert r_stm.active_behavior_ids == ["L_STM"], f"unexpected bleed: {r_stm.active_behavior_ids}"
    # Global + stm32 both fire at 100% full calibrated strength!
    mix_glob_stm = ((va + vd) / (2.0 ** 0.5)).unsqueeze(0).repeat(6, 1)
    r_gs = eng.prepare_turn(mix_glob_stm, project_id="stm32")
    assert set(r_gs.active_behavior_ids) == {"L_GLOB", "L_STM"}

    # Reset stm32 clock after scoping test to verify pure break-freeze across 200 sinter turns
    stm_turn_before = mgr.get_project("stm32").active_turns
    mgr.records["L_STM"].last_fired_turn = stm_turn_before

    # 2. Spaced-repetition strengthening on L_SIN_HOT while L_SIN_IDLE sleeps
    for t in range(3):
        mgr.record_turn("sinter")
        mgr.record_fire(["L_SIN_HOT"])
    assert abs(mgr.records["L_SIN_HOT"].stability_turns - (30.0 * (1.5 ** 3))) < 1e-6

    # Advance sinter by 90 turns (total 93 turns)
    for _ in range(90):
        mgr.record_turn("sinter")
    assert mgr.get_project("stm32").active_turns == stm_turn_before
    assert mgr.get_retention("L_STM") == 1.0  # 0% fade while on break!
    assert mgr.get_retention("L_PIN") == 1.0  # pinned always 1.0!
    assert mgr.get_retention("L_SIN_IDLE") < 0.15
    assert mgr.get_retention("L_SIN_HOT") > 0.50  # wait: check 2^(-90 / 101.25) = 0.540!

    dry = mgr.prune_faded(project_id="sinter", engine=eng, dry_run=True)
    assert dry.archived_ids == ["L_SIN_IDLE"]
    assert "L_PIN" in dry.pinned_protected_ids
    assert "L_SIN_IDLE" in eng.runtime.library

    real = mgr.prune_faded(project_id="sinter", engine=eng, dry_run=False)
    assert real.archived_ids == ["L_SIN_IDLE"]
    assert mgr.records["L_SIN_IDLE"].status == "archived"
    assert "L_SIN_IDLE" not in eng.runtime.library

    # 3. Restore resets last_fired_turn -> 100% retention immediately!
    mgr.restore("L_SIN_IDLE")
    assert mgr.records["L_SIN_IDLE"].status == "active"
    assert mgr.get_retention("L_SIN_IDLE") == 1.0

    # 4. keep_forever project survives 500 turns untouched
    mgr.record_turn("forever", delta=500)
    assert mgr.get_retention("L_FOR") == 1.0
    rep_for = mgr.prune_faded(project_id="forever")
    assert rep_for.archived_ids == []

    # 5. Advanced timing customization (initial=4.0, growth=2.0, archive=0.25)
    assert mgr.records["L_FAST"].stability_turns == 4.0
    mgr.record_turn("fast", delta=9)  # 2^(-9/4) = 0.210 < 0.25 -> archived!
    assert mgr.get_retention("L_FAST") < 0.25
    rep_fast = mgr.prune_faded(project_id="fast")
    assert rep_fast.archived_ids == ["L_FAST"]
    # Check pure helper directly
    assert compute_retention(mgr.records["L_FOR"], mgr.get_project("forever")) == 1.0
    print("[PASS] test_project_activity_fade_and_scoping")


def test_public_exports() -> None:
    assert LESSON_STATUSES == ("active", "archived", "quarantined", "superseded", "forgotten")
    for name in (
        "LESSON_STATUSES", "LessonLifecycleRecord", "ConflictCandidate",
        "LifecycleReport", "MemoryLifecycleManager", "FADE_MODES", "ProjectConfig", "compute_retention",
    ):
        assert hasattr(sinter, name), f"sinter missing {name}"
    print("[PASS] test_public_exports")


def main() -> None:
    torch.manual_seed(0)
    test_public_exports()
    test_engine_auto_telemetry()
    test_pushback_self_healing_and_pin_protection()
    test_detect_conflicts()
    test_prune_stale_and_restore()
    test_automint_forget_and_replace_dual_mode()
    test_cli_prune_and_restore()
    test_project_activity_fade_and_scoping()
    print("ALL test_lifecycle.py CHECKS PASSED")


if __name__ == "__main__":
    main()
