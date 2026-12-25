# SPDX-License-Identifier: Apache-2.0
"""CPU unit tests for Tri-Mode Skills (SKILL.md, hysteresis, health check) & two-way tuning."""

from __future__ import annotations

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import pathlib
import sqlite3
import sys
import tempfile
import threading
import urllib.request

import torch

ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import sinter
from universal_attn_memory import (
    MEMORY_TYPES,
    SKILL_SENSITIVITY_PRESETS,
    ExactFactEntry,
    GenericGQAMemoryAdapter,
    LessonGateEntry,
    LessonSpec,
    MemoryLifecycleManager,
    SinterEngine,
    SinterProxyConfig,
    SQLiteLessonStore,
    SkillEntry,
    SkillRouter,
    StoredLesson,
    check_skill_gate_health,
    create_proxy_server,
    dump_skill_md,
    load_skills_dir,
    parse_skill_md,
)


def _unit(idx: int, d: int = 32) -> torch.Tensor:
    v = torch.zeros(d, dtype=torch.float32)
    v[idx] = 1.0
    return v


def _win(vec: torch.Tensor, c: int = 3, noise: float = 0.0, seed: int = 0) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    x = vec.unsqueeze(0).repeat(c, 1)
    if noise > 0.0:
        x = x + noise * torch.randn(x.shape, generator=g)
    return x / x.norm(dim=-1, keepdim=True).clamp_min(1e-6)


def test_skill_md_roundtrip_and_dir_load() -> None:
    src = SkillEntry(
        skill_id="sql-review",
        name="SQL Review",
        description="Audit SQL queries for injection and missing indexes",
        body="# Checklist\n1. Check parameterized queries.\n2. Inspect EXPLAIN plan.",
        triggers=["review this SQL query", "check postgres index"],
        near_misses=["write a bash loop"],
        project_id="backend",
        explicit_aliases=["sql", "dbcheck"],
        tau_high=0.48,
        tau_maybe=0.30,
        pinned=True,
        metadata={"author": "core"},
    )
    md = dump_skill_md(src)
    parsed = parse_skill_md(md)
    assert parsed.skill_id == src.skill_id
    assert parsed.name == src.name
    assert parsed.description == src.description
    assert parsed.body == src.body
    assert parsed.triggers == src.triggers
    assert parsed.near_misses == src.near_misses
    assert parsed.project_id == "backend"
    assert parsed.explicit_aliases == ["sql", "dbcheck"]
    assert parsed.tau_high == 0.48 and parsed.tau_maybe == 0.30
    assert parsed.pinned is True
    assert parsed.metadata.get("author") == "core"

    # Inline list syntax + no-frontmatter fallback
    inline_md = (
        "---\n"
        "id: k8s-ops\n"
        "name: K8s Ops\n"
        "triggers: [\"debug pod\", 'restart deployment']\n"
        "aliases: [k8s]\n"
        "---\n"
        "Check kubectl describe pod first.\n"
    )
    p_inline = parse_skill_md(inline_md)
    assert p_inline.skill_id == "k8s-ops"
    assert p_inline.triggers == ["debug pod", "restart deployment"]
    assert p_inline.explicit_aliases == ["k8s"]

    plain_md = "# Quick Note\nDo the simple thing first.\n"
    p_plain = parse_skill_md(plain_md, fallback_id="quick-note")
    assert p_plain.skill_id == "quick-note"
    assert p_plain.name == "Quick Note"
    assert "simple thing" in p_plain.body

    with tempfile.TemporaryDirectory() as td:
        d1 = pathlib.Path(td) / "sql-review"
        d1.mkdir()
        (d1 / "SKILL.md").write_text(md, encoding="utf-8")
        (pathlib.Path(td) / "k8s.skill.md").write_text(inline_md, encoding="utf-8")
        loaded = load_skills_dir(td)
        assert {e.skill_id for e in loaded} == {"sql-review", "k8s-ops"}
    print("[PASS] test_skill_md_roundtrip_and_dir_load")


def test_three_zone_explicit_topk_budget_and_scoping() -> None:
    d = 32
    router = SkillRouter(
        feature_dim=d,
        pool_mode="window_max",
        window_size=4,
        window_stride=2,
        sensitivity="balanced",
        max_full_skills=2,
        max_skill_tokens=40,
        grace_turns=1,
    )
    s_a = SkillEntry("skill-a", "Skill A", "Desc A", " ".join(["alpha"] * 12), project_id="global", explicit_aliases=["sa"])
    s_b = SkillEntry("skill-b", "Skill B", "Desc B", " ".join(["beta"] * 12), project_id="global")
    s_c = SkillEntry("skill-c", "Skill C", "Desc C", " ".join(["gamma"] * 12), project_id="global")
    s_big = SkillEntry("skill-big", "Big", "Huge skill", " ".join(["word"] * 60), project_id="global")
    s_priv = SkillEntry("skill-priv", "Priv", "Private STM32", " ".join(["stm"] * 8), project_id="stm32")

    # Orthogonal directions for clean controlled probabilities
    for idx, entry in enumerate((s_a, s_b, s_c, s_big, s_priv)):
        w = _unit(idx, d) * 4.0
        router.add_skill(entry, gate_entry=LessonGateEntry(entry.skill_id, w, -2.0, threshold=0.42))

    # Construct hidden state that hits A (strong), B (strong), C (strong) -> Top-2 cap sends C to maybe!
    va, vb, vc, vbig, vpriv = (_unit(i, d) for i in range(5))
    h_abc = ((0.62 * va + 0.58 * vb + 0.53 * vc)).unsqueeze(0).repeat(4, 1)
    h_abc = h_abc / h_abc.norm(dim=-1, keepdim=True)
    # Manually set calibrated gate entries with exact thresholds to hit full vs maybe deterministically
    router.gate.add_entry(LessonGateEntry("skill-a", va * 5.0, -2.0, threshold=0.42))  # high
    router.gate.add_entry(LessonGateEntry("skill-b", vb * 4.5, -2.0, threshold=0.42))  # high
    router.gate.add_entry(LessonGateEntry("skill-c", vc * 4.0, -2.0, threshold=0.42))  # high -> overflow to maybe!
    res = router.route_hidden(h_abc, user_text="Run task", project_id="sinter", session_id="s1")
    assert res.full_skill_ids == ["skill-a", "skill-b"], res
    assert "skill-c" in res.maybe_skill_ids, res
    assert "skill-priv" not in res.probs  # project-scoped out!
    assert "[Active Skill: skill-a]" in res.injected_text
    assert "[Available Skill: skill-c" in res.injected_text

    # Token budget cap pushes skill-big (80 est tokens > 40 budget) to maybe even on explicit invoke
    h_zero = _unit(10, d).unsqueeze(0).repeat(4, 1)
    res_big = router.route_hidden(h_zero, user_text="Please use /skill-big", project_id="sinter", session_id="s2")
    assert "skill-big" in res_big.explicit_skill_ids
    assert "skill-big" not in res_big.full_skill_ids
    assert "skill-big" in res_big.maybe_skill_ids

    # Explicit alias /sa forces skill-a full even when hidden state is orthogonal!
    res_exp = router.route_hidden(h_zero, user_text="Apply /sa here", project_id="sinter", session_id="s3")
    assert res_exp.full_skill_ids == ["skill-a"]
    assert res_exp.explicit_skill_ids == ["skill-a"]
    assert res_exp.probs["skill-a"] == 1.0

    # Idle orthogonal prompt -> 0 tokens!
    res_idle = router.route_hidden(h_zero, user_text="Hello world", project_id="sinter", session_id="s4")
    assert res_idle.full_skill_ids == [] and res_idle.maybe_skill_ids == []
    assert res_idle.injected_text == "" and res_idle.estimated_tokens == 0

    # Sensitivity preset validation
    router.set_sensitivity("strict")
    assert router.sensitivity == "strict"
    assert set(SKILL_SENSITIVITY_PRESETS.keys()) == {"strict", "balanced", "lenient"}
    print("[PASS] test_three_zone_explicit_topk_budget_and_scoping")


def test_schmitt_trigger_hysteresis_and_variant_b() -> None:
    d = 32
    router = SkillRouter(feature_dim=d, pool_mode="window_max", window_size=4, window_stride=2, grace_turns=1)
    va, vb = _unit(0, d), _unit(1, d)
    router.add_skill(SkillEntry("skill-a", "A", "Skill A", "Use A"))
    router.add_skill(SkillEntry("skill-b", "B", "Skill B", "Use B"))

    pos_a = [_win(va, noise=0.05, seed=i) for i in range(4)]
    hneg_a = [_win(_unit(5 + i, d), noise=0.05, seed=10 + i) for i in range(4)]
    # Variant B: fit A without putting sibling B into bg_neg!
    ge_a = router.fit_skill_gate_row("skill-a", pos_a, hneg_a)
    assert ge_a.threshold == SKILL_SENSITIVITY_PRESETS["balanced"]["tau_high"]
    router.add_skill(router.skills["skill-b"], gate_entry=LessonGateEntry("skill-b", vb * 4.0, -2.0, threshold=0.42))

    # Turn 1: strong A enters full
    r1 = router.route_hidden(_win(va), user_text="Use skill A", session_id="sess1")
    assert r1.full_skill_ids == ["skill-a"]

    # Turn 2: follow-up continuation with weak orthogonal hidden state -> stays LATCHED via grace turn!
    r2 = router.route_hidden(_win(_unit(15, d)), user_text="Also tweak that part", session_id="sess1")
    assert "skill-a" in r2.full_skill_ids
    assert "skill-a" in r2.latched_skill_ids

    # Turn 3: topic shift cue -> cleanly drops!
    r3 = router.route_hidden(_win(_unit(15, d)), user_text="Switch gears, different topic now", session_id="sess1")
    assert r3.full_skill_ids == []

    # Competing skill entry drops previous latch immediately
    r4 = router.route_hidden(_win(va), user_text="Back to A", session_id="sess2")
    assert r4.full_skill_ids == ["skill-a"]
    r5 = router.route_hidden(_win(vb), user_text="Now do B", session_id="sess2")
    assert r5.full_skill_ids == ["skill-b"]
    print("[PASS] test_schmitt_trigger_hysteresis_and_variant_b")


def test_domain_aware_gate_health_check() -> None:
    d = 32
    va = _unit(0, d)
    # Healthy specific skill
    pos_ok = [_win(va, noise=0.05, seed=i) for i in range(4)]
    hneg_ok = [_win(_unit(1 + i, d), noise=0.05, seed=10 + i) for i in range(3)]
    dom_ok = [_win(_unit(6 + i, d), noise=0.05, seed=20 + i) for i in range(3)]
    rep_ok = check_skill_gate_health("specific-skill", pos_ok, hneg_ok, dom_ok)
    assert rep_ok.status == "HEALTHY", rep_ok
    assert rep_ok.margin >= 0.20

    # Vague ambiguous skill whose domain negatives overlap positives identically
    pos_bad = [_win(va, noise=0.15, seed=i) for i in range(3)]
    hneg_bad = [_win(_unit(10, d), noise=0.05, seed=30)]
    dom_bad = [_win(va, noise=0.15, seed=40 + i) for i in range(3)]
    rep_bad = check_skill_gate_health("vague-coding-skill", pos_bad, hneg_bad, dom_bad)
    assert rep_bad.status in ("UNHEALTHY_AMBIGUOUS", "WARN_NARROW_MARGIN"), rep_bad
    assert rep_bad.margin < rep_ok.margin
    print(f"[PASS] test_domain_aware_gate_health_check (ok={rep_ok.status}:{rep_ok.margin:.2f}, bad={rep_bad.status}:{rep_bad.margin:.2f})")


def test_two_way_user_self_tuning_zero_sibling_drift() -> None:
    d = 32
    mgr = MemoryLifecycleManager()
    router = SkillRouter(feature_dim=d, pool_mode="window_max", window_size=4, window_stride=2)
    va, vb, vc = _unit(0, d), _unit(1, d), _unit(2, d)
    sa = SkillEntry("sk-a", "A", "A", "Body A")
    sb = SkillEntry("sk-b", "B", "B", "Body B")
    router.add_skill(sa, gate_entry=LessonGateEntry("sk-a", va * 3.0, -0.5, threshold=0.42))
    router.add_skill(sb, gate_entry=LessonGateEntry("sk-b", vb * 3.0, -0.5, threshold=0.42))
    mgr.register("sk-a", memory_type="skill")
    mgr.register("sk-b", memory_type="skill")

    sib_w = router.gate.entries["sk-b"].weight.clone()
    sib_b = router.gate.entries["sk-b"].bias
    sib_tau = router.gate.entries["sk-b"].threshold

    # Pushback tightens ONLY sk-a (higher threshold, lower neg prob)
    misfire = _win((0.7 * va + 0.7 * vc) / (0.98 ** 0.5))
    r_pb = mgr.record_pushback("sk-a", hidden_states=misfire, skill_router=router, tau_step=0.06, max_tau=0.85)
    assert r_pb["action"] == "tightened"
    assert abs(r_pb["new_threshold"] - 0.48) < 1e-6
    assert r_pb["neg_prob_after"] < r_pb["neg_prob_before"]
    assert sa.tau_high == r_pb["new_threshold"]
    assert mgr.records["sk-a"].custom_threshold == r_pb["new_threshold"]
    assert float((router.gate.entries["sk-b"].weight - sib_w).abs().max().item()) == 0.0
    assert router.gate.entries["sk-b"].bias == sib_b and router.gate.entries["sk-b"].threshold == sib_tau

    # Miss boost raises positive prob & lowers threshold ONLY on sk-a
    missed = _win((0.45 * va + 0.89 * vc) / ((0.45**2 + 0.89**2) ** 0.5))
    r_ms = mgr.record_miss("sk-a", hidden_states=missed, skill_router=router, tau_step=0.05, min_tau=0.15)
    assert r_ms["action"] == "miss_boosted"
    assert mgr.records["sk-a"].miss_count == 1
    assert abs(r_ms["new_threshold"] - 0.43) < 1e-6
    assert r_ms["pos_prob_after"] > r_ms["pos_prob_before"]
    assert sa.tau_high == r_ms["new_threshold"]
    assert float((router.gate.entries["sk-b"].weight - sib_w).abs().max().item()) == 0.0

    # Reset tuning snaps back to default 0.42 & clears custom_threshold
    r_rs = mgr.reset_tuning("sk-a", skill_router=router)
    assert r_rs["new_threshold"] == 0.42
    assert mgr.records["sk-a"].custom_threshold is None
    assert sa.tau_high is None
    assert abs(router.gate.entries["sk-a"].threshold - 0.42) < 1e-6
    assert float((router.gate.entries["sk-b"].weight - sib_w).abs().max().item()) == 0.0
    print("[PASS] test_two_way_user_self_tuning_zero_sibling_drift (max_sibling_diff=0.0)")


def test_trimode_engine_sqlite_migration_and_proxy() -> None:
    assert MEMORY_TYPES == ("behavior", "exact_fact", "skill")
    d = 32
    adapter = GenericGQAMemoryAdapter(
        layer_id=19, num_q_heads=2, num_kv_heads=1, head_dim=d, v_head_dim=d,
        kv_dtype="float32", rope_mode="none",
    )
    va, vb, vc = _unit(0, d), _unit(1, d), _unit(2, d)

    with tempfile.TemporaryDirectory() as td:
        # 1. Legacy sinter.db migration (missing miss_count & custom_threshold)
        db_p = pathlib.Path(td) / "legacy.db"
        conn = sqlite3.connect(str(db_p))
        conn.executescript(
            """
            CREATE TABLE lessons (
                lesson_id TEXT PRIMARY KEY, rule TEXT NOT NULL, memory_type TEXT NOT NULL DEFAULT 'behavior',
                status TEXT NOT NULL DEFAULT 'active', pinned INTEGER NOT NULL DEFAULT 0,
                created_at REAL NOT NULL, last_fired_at REAL, fire_count INTEGER NOT NULL DEFAULT 0,
                pushback_count INTEGER NOT NULL DEFAULT 0, superseded_by TEXT, reason TEXT NOT NULL DEFAULT '',
                project_id TEXT NOT NULL DEFAULT 'global', stability_turns REAL NOT NULL DEFAULT 30.0,
                last_fired_turn INTEGER NOT NULL DEFAULT 0, applicable_json TEXT NOT NULL DEFAULT '[]',
                near_miss_json TEXT NOT NULL DEFAULT '[]', metadata_json TEXT NOT NULL DEFAULT '{}'
            );
            INSERT INTO lessons (lesson_id, rule, created_at) VALUES ('OLD-B', 'Legacy behavior.', 1700000000.0);
            """
        )
        conn.commit()
        conn.close()

        with SQLiteLessonStore(db_p) as sdb:
            assert sdb.get("OLD-B").miss_count == 0
            assert sdb.get("OLD-B").custom_threshold is None
            sdb.put(StoredLesson(
                lesson_id="sql-audit",
                rule="Check SQL parameterization and indexes.",
                memory_type="skill",
                applicable=["audit sql query", "review postgres index"],
                near_miss=["write a bash loop"],
                metadata={"name": "SQL Audit", "description": "Audit SQL safely", "explicit_aliases": ["sql"]},
            ))
            mgr = MemoryLifecycleManager(store=sdb)
            sr = SkillRouter(feature_dim=d, pool_mode="window_max", window_size=4, window_stride=2)
            eng = SinterEngine(adapter, rows_per_lesson=4, pool_mode="window_max", window_size=4, window_stride=2, lifecycle=mgr, skill_router=sr)

            eng.add_behavior_lesson(LessonSpec("BEH-1", torch.randn(4, 1, d), torch.randn(4, 1, d), layer_id=19), LessonGateEntry("BEH-1", va * 4.0, -1.5, 0.55, 2.0, 19))
            eng.add_exact_fact(ExactFactEntry("FACT-1", "Home NAS port is 9443."), LessonGateEntry("FACT-1", vb * 4.0, -1.5, 0.55, 0.0, 19))
            eng.add_skill(SkillEntry("sql-audit", "SQL Audit", "Audit SQL", "Check SQL parameterization."), gate_entry=LessonGateEntry("sql-audit", vc * 4.0, -1.5, 0.42, 0.0, 19))

            h_all = ((va + vb + vc) / (3.0 ** 0.5)).unsqueeze(0).repeat(4, 1)
            tr = eng.prepare_turn(h_all, user_text="Audit this query", session_id="t1")
            assert tr.active_behavior_ids == ["BEH-1"]
            assert tr.active_fact_ids == ["FACT-1"]
            assert tr.active_skill_ids == ["sql-audit"]
            assert "[Active Skill: sql-audit]" in tr.skill_context_text
            assert mgr.records["sql-audit"].fire_count == 1
            assert sdb.get("sql-audit").fire_count == 1

            # Persist miss_count & custom_threshold across SQLite reload
            mgr.record_miss("sql-audit", skill_router=sr, tau_step=0.05)
            assert sdb.get("sql-audit").miss_count == 1
            assert abs(sdb.get("sql-audit").custom_threshold - 0.37) < 1e-6

        # 2. SinterOpenAIProxy skill routing + 0 idle token passthrough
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
        px_srv, px = create_proxy_server(SinterProxyConfig(upstream_url=f"http://127.0.0.1:{up.server_port}", db_path=str(db_p)), port=0)
        threading.Thread(target=px_srv.serve_forever, daemon=True).start()
        px_url = f"http://127.0.0.1:{px_srv.server_port}"
        try:
            def _post(text: str, extra: dict | None = None):
                hdrs = {"Content-Type": "application/json", "X-Sinter-Session": "ps1"}
                if extra:
                    hdrs.update(extra)
                req = urllib.request.Request(
                    px_url + "/v1/chat/completions",
                    data=json.dumps({"model": "m", "messages": [{"role": "user", "content": text}]}).encode("utf-8"),
                    headers=hdrs,
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=5.0) as r:
                    return dict(r.headers.items())

            # Unrelated -> 0 idle tokens
            h0 = _post("Explain photosynthesis briefly.")
            assert h0["X-Sinter-Active-Skills"] == "" and h0["X-Sinter-Maybe-Skills"] == ""
            assert captured[-1]["messages"][0]["role"] == "user"

            # Skill trigger -> active skill injected!
            h1 = _post("Please audit this sql query for issues")
            assert h1["X-Sinter-Active-Skills"] == "sql-audit"
            assert "[Active Skill: sql-audit]" in captured[-1]["messages"][0]["content"]
        finally:
            px_srv.shutdown()
            px_srv.server_close()
            px.close()
            up.shutdown()
            up.server_close()
    print("[PASS] test_trimode_engine_sqlite_migration_and_proxy")


def test_public_exports() -> None:
    for name in (
        "SKILL_SENSITIVITY_PRESETS", "SkillEntry", "SkillHealthReport", "SkillRouteResult",
        "SkillRouter", "parse_skill_md", "dump_skill_md", "load_skills_dir", "check_skill_gate_health",
    ):
        assert hasattr(sinter, name), f"sinter missing {name}"
    print("[PASS] test_public_exports")


def main() -> None:
    torch.manual_seed(0)
    test_public_exports()
    test_skill_md_roundtrip_and_dir_load()
    test_three_zone_explicit_topk_budget_and_scoping()
    test_schmitt_trigger_hysteresis_and_variant_b()
    test_domain_aware_gate_health_check()
    test_two_way_user_self_tuning_zero_sibling_drift()
    test_trimode_engine_sqlite_migration_and_proxy()
    print("ALL test_skills.py CHECKS PASSED")


if __name__ == "__main__":
    main()
