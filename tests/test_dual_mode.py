"""100% CPU-only unit tests for Dual-Mode Sinter (behavior KV + exact_fact micro-recall).

Run inside non-root Docker (--user 1000:1000 --network none, 0 GPU):
  CUDA_VISIBLE_DEVICES="" HIP_VISIBLE_DEVICES="" ROCR_VISIBLE_DEVICES=""
  docker run --rm --network none --user "$(id -u):$(id -g)" \
    -v $(pwd):/uam:ro \
    -e HOME=/tmp -e TRITON_CACHE_DIR=/tmp/triton_cache -e PYTHONDONTWRITEBYTECODE=1 \
    --entrypoint python3 vllm-mi100:pp4-layered-gfx908-20261029 \
    /uam/tests/test_dual_mode.py
"""

from __future__ import annotations

import json
import pathlib
import sys
import tempfile
import torch

PKG_ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(PKG_ROOT))

from universal_attn_memory import (
    AnalyticProjectionConsolidator,
    AutoMintController,
    DualModeMemoryRouter,
    ExactFactEntry,
    ExactFactStore,
    LayerHiddenRelevanceGate,
    LessonAdmissionHead,
    LessonCompiler,
    LessonGateEntry,
    LessonSpec,
    LessonWriterHead,
    MemoryBall,
    MemoryBallBundle,
    Qwen4QSAMemoryAdapter,
    UniversalMemoryServingRuntime,
    classify_memory_type,
    load_lesson_sources_jsonl,
)


def test_classify_memory_type_facts_vs_behaviors():
    # All 5 live personal exact facts -> "exact_fact"
    facts = [
        "The user's cat is named Mochi.",
        "The user's favorite drink is an iced oat cortado.",
        "The user lives in Portland.",
        "The user's home NAS is hosted at 192.168.42.9 on port 9443.",
        "The secret initiative is codenamed Project Kestrel.",
    ]
    for f in facts:
        assert classify_memory_type(f) == "exact_fact", f"Expected exact_fact for: {f}"

    # All 4 behavioral lessons -> "behavior"
    behaviors = [
        "Never guess exact chip specs (VRAM, ISA extensions, pinouts, ratings); flag uncertainty and recommend verifying the official datasheet.",
        "Start Bash scripts with #!/usr/bin/env bash and set -euo pipefail.",
        "Quote all variable expansions in Bash and avoid parsing ls output.",
        "Report performance metrics with exact units (tok/s, ms, GB/s, W) and specify measurement conditions.",
    ]
    for b in behaviors:
        assert classify_memory_type(b) == "behavior", f"Expected behavior for: {b}"

    # Explicit override respected
    assert classify_memory_type("Always cite datasheet.", explicit_type="exact_fact") == "exact_fact"
    assert classify_memory_type("192.168.42.9:9443", explicit_type="behavior") == "behavior"
    print("[PASS] test_classify_memory_type_facts_vs_behaviors (5/5 facts, 4/4 behaviors)")


def test_exact_fact_store_and_dual_mode_router():
    torch.manual_seed(0)
    D, layer_id = 64, 19
    e_bash = torch.zeros(D); e_bash[0] = 1.0
    e_nas = torch.zeros(D); e_nas[1] = 1.0
    e_other = torch.zeros(D); e_other[2] = 1.0

    # Behavior ball + gate (window_max)
    ball = MemoryBall(layer_ids=(layer_id,))
    ball.add_lesson(LessonSpec("SC2-31", torch.randn(4, 2, 256), torch.randn(4, 2, 256), layer_id=layer_id))
    ball.consolidate(AnalyticProjectionConsolidator())
    b_gate = LayerHiddenRelevanceGate(feature_dim=D, pool_mode="window_max", window_size=8, window_stride=2)
    b_gate.add_entry(LessonGateEntry("SC2-31", e_bash * 10.0, bias=-5.0, threshold=0.55, gain_active=5.0, layer_id=layer_id))

    # ExactFactStore sharing the same window_max gate architecture
    fact_store = ExactFactStore(feature_dim=D, pool_mode="window_max", window_size=8, window_stride=2)
    nas_text = "The user's home NAS is hosted at 192.168.42.9 on port 9443."
    fact_store.add_fact(
        ExactFactEntry("FACT-NAS", nas_text, applies_when="home NAS IP/port", threshold=0.55),
        LessonGateEntry("FACT-NAS", e_nas * 10.0, bias=-5.0, threshold=0.55, gain_active=0.0, layer_id=layer_id),
    )

    # Serialization round-trip on ExactFactStore
    reloaded = ExactFactStore.from_dict(fact_store.to_dict())
    assert "FACT-NAS" in reloaded.entries and reloaded.entries["FACT-NAS"].fact_text == nas_text

    router = DualModeMemoryRouter(
        behavior_ball=ball,
        behavior_gate=b_gate,
        exact_fact_store=reloaded,
        layer_id=layer_id,
        max_rows=16,
    )

    # 1. Ordinary prompt -> 0 behaviors, 0 facts, 0 extra tokens!
    r_ord = router.route_turn(e_other.unsqueeze(0).repeat(12, 1))
    assert r_ord.active_behavior_ids == []
    assert r_ord.active_facts == []
    assert r_ord.micro_recall_text == "" and r_ord.extra_prompt_tokens_est == 0
    assert r_ord.behavior_row_biases is not None and torch.all(r_ord.behavior_row_biases == -float("inf"))

    # 2. Fact prompt -> exact verbatim digits, 0 behavior rows!
    r_fact = router.route_turn(e_nas.unsqueeze(0).repeat(12, 1))
    assert r_fact.active_behavior_ids == []
    assert torch.all(r_fact.behavior_row_biases == -float("inf"))
    assert "192.168.42.9 on port 9443" in r_fact.micro_recall_text
    assert r_fact.extra_prompt_tokens_est > 0

    # 3. Behavior prompt -> behavior rows lit, 0 prompt tokens!
    r_beh = router.route_turn(e_bash.unsqueeze(0).repeat(12, 1))
    assert r_beh.active_behavior_ids == ["SC2-31"]
    assert torch.all(r_beh.behavior_row_biases[:4] > -float("inf"))
    assert r_beh.micro_recall_text == "" and r_beh.extra_prompt_tokens_est == 0

    # 4. Compound prompt (Bash + NAS IP) -> BOTH fire in one pass!
    p_comp = torch.cat([e_bash.unsqueeze(0).repeat(8, 1), e_other.unsqueeze(0).repeat(8, 1), e_nas.unsqueeze(0).repeat(8, 1)], dim=0)
    r_comp = router.route_turn(p_comp)
    assert r_comp.active_behavior_ids == ["SC2-31"]
    assert len(r_comp.active_facts) == 1 and "192.168.42.9 on port 9443" in r_comp.micro_recall_text

    # O(1) remove
    assert reloaded.remove_fact("FACT-NAS") is True
    assert reloaded.select_facts(e_nas.unsqueeze(0).repeat(12, 1)) == []
    print("[PASS] test_exact_fact_store_and_dual_mode_router (ord=0, fact=verbatim, beh=0tok, comp=both)")


def test_automint_dual_mode_routing():
    torch.manual_seed(3)
    D, layer_id = 64, 19
    e_dur = torch.zeros(D); e_dur[0] = 1.0
    e_disp = torch.zeros(D); e_disp[2] = 1.0

    adm = LessonAdmissionHead(hidden_dim=D, bottleneck_dim=0, window_size=8, window_stride=2)
    adm.fit_from_hidden(
        [e_disp.unsqueeze(0).repeat(12, 1)] * 6 + [e_dur.unsqueeze(0).repeat(12, 1)] * 6,
        [0] * 6 + [2] * 6,
        epochs=60, lr=0.1, seed=0,
    )
    writer = LessonWriterHead(hidden_dim=D, num_rows=4, latent_dim=64, num_heads=4)
    compiler = LessonCompiler(layer_id=layer_id, writer=writer)

    ad = Qwen4QSAMemoryAdapter.for_mi100_qwen4_35b(layer_id=layer_id, kv_dtype="float32")
    w_k = torch.randn(ad.num_kv_heads * ad.head_dim, D) * 0.05
    w_v = torch.randn(ad.num_kv_heads * ad.v_head_dim, D) * 0.05
    rt = UniversalMemoryServingRuntime(ad, capacity=4, max_rows=32, max_batch_tokens=8, max_request_slots=4)
    ball0 = MemoryBall(layer_ids=(layer_id,)); ball0._dirty = False
    gate0 = LayerHiddenRelevanceGate(feature_dim=D, pool_mode="window_max", window_size=8, window_stride=2)
    init_bundle = MemoryBallBundle.from_components(ball0, ad, gate0, include_raw_lessons=True)
    rt.load_bundle(init_bundle)
    fact_store = ExactFactStore(feature_dim=D, pool_mode="window_max", window_size=8, window_stride=2)

    q_resps = [
        json.dumps({
            "keep": True, "scope": "durable_lesson", "memory_type": "exact_fact",
            "rule": "The user's home NAS is hosted at 192.168.42.9 on port 9443.",
            "applies_when": "NAS connection", "not_when": "", "reason": "exact address",
        }),
        json.dumps({
            "keep": True, "scope": "durable_lesson", "memory_type": "behavior",
            "rule": "Always start Bash scripts with set -euo pipefail.",
            "applies_when": "Bash scripting", "not_when": "", "reason": "standing habit",
        }),
    ]

    with tempfile.TemporaryDirectory() as tmp:
        jsonl = pathlib.Path(tmp) / "lessons.jsonl"
        ctrl = AutoMintController(
            adm, lambda _: q_resps.pop(0), compiler,
            lessons_jsonl_path=jsonl,
            bundle=init_bundle,
            runtime=rt,
            exact_fact_store=fact_store,
        )
        ev_fact = ctrl.process_turn(
            e_dur.unsqueeze(0).repeat(12, 1),
            "My home NAS is at 192.168.42.9:9443.",
            capture_rule_hidden_fn=lambda rec: e_dur.unsqueeze(0).repeat(10, 1),
        )
        assert ev_fact.decision is not None and ev_fact.decision.action == "compiled_exact_fact"
        assert len(fact_store.entries) == 1 and len(rt.ball.spans) == 0, "exact_fact leaked into Sinter KV ball!"

        ev_beh = ctrl.process_turn(
            e_dur.unsqueeze(0).repeat(12, 1),
            "Always start Bash scripts with set -euo pipefail.",
            capture_rule_hidden_fn=lambda rec: e_dur.unsqueeze(0).repeat(10, 1),
            adapter=ad, w_k=w_k, w_v=w_v,
        )
        assert ev_beh.decision is not None and ev_beh.decision.action == "compiled_writer"
        assert len(fact_store.entries) == 1 and len(rt.ball.spans) == 1

        saved = load_lesson_sources_jsonl(jsonl)
        assert len(saved) == 2
        mtypes = {r.metadata["memory_type"] for r in saved}
        assert mtypes == {"exact_fact", "behavior"}
    print("[PASS] test_automint_dual_mode_routing (exact_fact->store, behavior->Sinter ball)")


if __name__ == "__main__":
    test_classify_memory_type_facts_vs_behaviors()
    test_exact_fact_store_and_dual_mode_router()
    test_automint_dual_mode_routing()
    print("\nALL_DUAL_MODE_CPU_TESTS_PASSED")
