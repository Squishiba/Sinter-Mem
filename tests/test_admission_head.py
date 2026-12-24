"""100% CPU-only unit tests for 2-Stage Lesson Admission & Auto-Mint Pipeline.

Run inside non-root Docker (--user 1000:1000 --network none, 0 GPU):
  CUDA_VISIBLE_DEVICES="" HIP_VISIBLE_DEVICES="" ROCR_VISIBLE_DEVICES=""
  docker run --rm --network none --user "$(id -u):$(id -g)" \
    -v $(pwd):/uam:ro \
    -e HOME=/tmp -e TRITON_CACHE_DIR=/tmp/triton_cache -e PYTHONDONTWRITEBYTECODE=1 \
    --entrypoint python3 vllm-mi100:pp4-layered-gfx908-20261029 \
    /uam/tests/test_admission_head.py
"""

from __future__ import annotations

import json
import pathlib
import sys
import tempfile
import time
import torch

PKG_ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(PKG_ROOT))

from universal_attn_memory import (
    ADMISSION_LABELS,
    AutoMintController,
    DISTILL_SYSTEM_PROMPT,
    LayerHiddenRelevanceGate,
    LessonAdmissionHead,
    LessonCompiler,
    LessonGateEntry,
    LessonSourceRecord,
    LessonSpec,
    LessonWriterHead,
    MemoryBall,
    MemoryBallBundle,
    Qwen4QSAMemoryAdapter,
    UniversalMemoryServingRuntime,
    build_distill_prompt,
    load_lesson_sources_jsonl,
    make_openai_distill_fn,
    parse_distill_response,
)


def test_shapes_compile_state_dict_and_latency():
    from torch._subclasses.fake_tensor import FakeTensorMode

    torch.manual_seed(0)
    D = 128
    head = LessonAdmissionHead(hidden_dim=D, bottleneck_dim=64, window_size=8, window_stride=2)

    # 1. Shapes: [D], [T, D], [B, T, D], HC [T, S, D], batched HC [B, T, S, D]
    assert head(torch.randn(D)).shape == (3,)
    assert head(torch.randn(20, D)).shape == (3,)
    assert head(torch.randn(4, 20, D)).shape == (4, 3)
    hc_seq = torch.randn(16, 4, D)
    assert torch.allclose(head(hc_seq, is_hc=True), head(hc_seq.mean(dim=1)), atol=1e-5)
    assert head(torch.randn(2, 12, 4, D)).shape == (2, 3)

    # Pure linear head (bottleneck_dim=0)
    lin_head = LessonAdmissionHead(hidden_dim=D, bottleneck_dim=0)
    assert lin_head(torch.randn(10, D)).shape == (3,)

    # 2. FakeTensorMode + torch.compile(backend="eager", fullgraph=True)
    with FakeTensorMode(allow_non_fake_inputs=True):
        fx = torch.empty((3, 18, D), dtype=torch.float32)
        fo = head(fx)
        assert fo.shape == (3, 3)
    compiled = torch.compile(lambda t: head(t), backend="eager", dynamic=True, fullgraph=True)
    for b, t in ((1, 5), (2, 16), (4, 24)):
        xb = torch.randn(b, t, D)
        assert torch.allclose(compiled(xb), head(xb), atol=1e-5)

    # 3. state_dict round-trip
    sd = head.head_state_dict()
    head2 = LessonAdmissionHead.from_state_dict(sd)
    probe = torch.randn(14, D)
    assert torch.equal(head(probe), head2(probe))
    d1 = head.decide(probe, threshold=0.5)
    assert d1.label in ADMISSION_LABELS and 0 <= d1.peak_window_idx
    assert head.decide(torch.randn(D)).peak_window_idx == -1

    # 4. CPU latency check (< 0.5 ms = 500 us)
    head.eval()
    prev_t = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        seq = torch.randn(24, D)
        for _ in range(30):
            head.decide(seq)
        t0 = time.perf_counter()
        iters = 300
        for _ in range(iters):
            head.decide(seq)
        avg_us = (time.perf_counter() - t0) * 1e6 / iters
    finally:
        torch.set_num_threads(prev_t)
    assert avg_us < 500.0, f"AdmissionHead CPU latency too slow: {avg_us:.1f} us"
    print(f"[PASS] test_shapes_compile_state_dict_and_latency (D={D}, T=24, CPU={avg_us:.1f} us)")


def test_fit_from_hidden_buried_durable_vs_distractors():
    """Verify MIL window-max catches buried durable signals & rejects 'just for this reply'."""
    torch.manual_seed(1)
    D = 64
    e_dur = torch.zeros(D); e_dur[0] = 1.0      # "always do X"
    e_ses = torch.zeros(D); e_ses[1] = 1.0      # session task context
    e_veto = torch.zeros(D); e_veto[2] = 1.0    # "just for this reply" / "don't save this"
    filler_basis = torch.eye(D)[8:28]

    def _fill(t: int) -> torch.Tensor:
        return filler_basis[torch.randint(0, filler_basis.shape[0], (t,))] + 0.05 * torch.randn(t, D)

    def _seg(v: torch.Tensor, t: int = 8) -> torch.Tensor:
        return v.unsqueeze(0).repeat(t, 1) + 0.05 * torch.randn(t, D)

    def _make_dataset(n_per_class: int):
        seqs, labels = [], []
        for _ in range(n_per_class):
            # 0: disposable — half pure filler, half "don't save" / "just for this reply"
            if torch.rand(()) < 0.5:
                seqs.append(_fill(28))
            else:
                seqs.append(torch.cat([_fill(10), _seg(e_veto, 8), _fill(10)], dim=0))
            labels.append(0)
            # 1: session — buried task context
            seqs.append(torch.cat([_fill(12), _seg(e_ses, 8), _fill(8)], dim=0))
            labels.append(1)
            # 2: durable_lesson — buried deep inside long filler turn!
            seqs.append(torch.cat([_fill(14), _seg(e_dur, 8), _fill(12)], dim=0))
            labels.append(2)
        return seqs, labels

    tr_s, tr_y = _make_dataset(18)
    va_s, va_y = _make_dataset(10)

    head = LessonAdmissionHead(hidden_dim=D, bottleneck_dim=32, window_size=8, window_stride=2, dropout=0.2)
    metrics = head.fit_from_hidden(
        tr_s, tr_y, val_seqs=va_s, val_labels=va_y, epochs=80, lr=5e-3, weight_decay=1e-1, seed=42
    )
    assert metrics["val_acc"] >= 0.95, f"val_acc too low: {metrics}"
    assert metrics["val_durable_recall"] >= 0.95, f"val_durable_recall too low: {metrics}"
    assert metrics["val_false_trigger_rate"] <= 0.05, f"val_false_trigger_rate too high: {metrics}"

    # Verify peak_window_idx points near the buried durable clause [14:22]!
    buried = torch.cat([_fill(14), _seg(e_dur, 8), _fill(12)], dim=0)
    dec = head.decide(buried, threshold=0.65)
    assert dec.triggered and dec.label == "durable_lesson"
    assert 5 <= dec.peak_window_idx <= 9, f"Unexpected peak window idx: {dec.peak_window_idx}"

    # Verify explicit veto distractor stays disposable
    distractor = torch.cat([_fill(10), _seg(e_veto, 8), _fill(10)], dim=0)
    dec_v = head.decide(distractor, threshold=0.65)
    assert not dec_v.triggered and dec_v.label == "disposable"
    print(
        f"[PASS] test_fit_from_hidden_buried_durable_vs_distractors "
        f"(val_acc={metrics['val_acc']:.3f}, F1={metrics['val_durable_f1']:.3f}, "
        f"FTR={metrics['val_false_trigger_rate']:.3f}, peak_win={dec.peak_window_idx})"
    )


def test_parse_distill_response():
    # Clean JSON
    c1 = parse_distill_response(json.dumps({
        "keep": True, "scope": "durable_lesson",
        "rule": "Always report MI100 bandwidth in GB/s.",
        "applies_when": "Hardware spec summary",
        "not_when": "Unrelated coding task",
        "reason": "Explicit standing preference",
    }))
    assert c1 is not None and c1.keep and c1.scope == "durable_lesson" and "GB/s" in c1.rule

    # Fenced JSON
    c2 = parse_distill_response("Sure!\n```json\n{\"keep\": true, \"rule\": \"Use bash strict mode.\"}\n```\n")
    assert c2 is not None and c2.keep and c2.rule == "Use bash strict mode."

    # Prose-wrapped JSON with veto
    c3 = parse_distill_response('After review: {"keep": false, "scope": "disposable", "rule": "", "reason": "one-off"} Done.')
    assert c3 is not None and not c3.keep and c3.scope == "disposable"

    # Malformed / empty rule when keep=True
    assert parse_distill_response("not json at all") is None
    assert parse_distill_response('{"keep": true, "rule": ""}') is None
    assert "USER_TURN:" in build_distill_prompt("hi", prior_assistant_text="hello", tool_output="ok")
    print("[PASS] test_parse_distill_response")


def test_auto_mint_controller_e2e_sync_and_async():
    torch.manual_seed(9)
    D, layer_id = 64, 15
    e_dur = torch.zeros(D); e_dur[0] = 1.0
    e_dup = torch.nn.functional.normalize(e_dur + 0.02 * torch.eye(D)[1], dim=0)
    e_disp = torch.zeros(D); e_disp[2] = 1.0

    # Train lightweight admission head cleanly separating durable (0) vs disposable (2)
    adm_head = LessonAdmissionHead(hidden_dim=D, bottleneck_dim=0, window_size=8, window_stride=2)
    adm_head.fit_from_hidden(
        [e_disp.unsqueeze(0).repeat(12, 1)] * 6 + [e_dur.unsqueeze(0).repeat(12, 1)] * 6,
        [0] * 6 + [2] * 6,
        epochs=60, lr=0.1, seed=0,
    )

    writer = LessonWriterHead(hidden_dim=D, num_rows=4, latent_dim=64, num_heads=4)
    compiler = LessonCompiler(
        layer_id=layer_id, writer=writer, off_kl_threshold=2.5, duplicate_cos_threshold=0.92
    )

    # Set up live serving runtime with matching residual-row adapter [1Q/1KV x D]
    ad = Qwen4QSAMemoryAdapter.for_mi100_qwen4_35b(layer_id=layer_id, kv_dtype="float32")
    w_k = torch.randn(ad.num_kv_heads * ad.head_dim, D) * 0.05
    w_v = torch.randn(ad.num_kv_heads * ad.v_head_dim, D) * 0.05
    rt = UniversalMemoryServingRuntime(ad, capacity=4, max_rows=32, max_batch_tokens=8, max_request_slots=4)
    ball0 = MemoryBall(layer_ids=(layer_id,))
    ball0._dirty = False
    gate0 = LayerHiddenRelevanceGate(feature_dim=D, pool_mode="window_max", window_size=8, window_stride=2)
    init_bundle = MemoryBallBundle.from_components(ball0, ad, gate0, include_raw_lessons=True)
    rt.load_bundle(init_bundle)

    st = rt.layers[layer_id]
    ptrs_init = (st.pool.keys.data_ptr(), st.pool.values.data_ptr(), st.bias_table.table.data_ptr())

    distill_calls = 0
    responses: list[str] = []

    def _distill(prompt: str) -> str:
        nonlocal distill_calls
        distill_calls += 1
        return responses.pop(0)

    with tempfile.TemporaryDirectory() as tmp:
        jsonl_path = pathlib.Path(tmp) / "lessons.jsonl"
        ctrl = AutoMintController(
            adm_head, _distill, compiler,
            admission_threshold=0.65,
            lessons_jsonl_path=jsonl_path,
            bundle=init_bundle,
            runtime=rt,
        )
        try:
            # 1. Non-trigger turn -> 0 distill calls, fast!
            ev_skip = ctrl.process_turn(e_disp.unsqueeze(0).repeat(12, 1), "What is 2+2?")
            assert not ev_skip.triggered and distill_calls == 0 and ev_skip.elapsed_ms < 5.0

            # 2. Trigger + hard veto phrase -> 0 distill calls, 0 JSONL writes!
            ev_hv = ctrl.process_turn(
                e_dur.unsqueeze(0).repeat(12, 1),
                "Always use emojis, wait don't remember this.",
            )
            assert ev_hv.triggered and ev_hv.vetoed and distill_calls == 0 and not jsonl_path.exists()

            # 3. Trigger + self-veto (keep=false) -> 0 JSONL writes, runtime untouched!
            responses.append(json.dumps({"keep": False, "scope": "disposable", "rule": "", "reason": "one-off"}))
            ev_veto = ctrl.process_turn(e_dur.unsqueeze(0).repeat(12, 1), "Use Spanish just once.")
            assert ev_veto.triggered and ev_veto.vetoed and distill_calls == 1
            assert not jsonl_path.exists() and len(rt.ball.spans) == 0

            # 4. Trigger + keep=true (async_exec=True background thread!) -> writes JSONL + hot_add!
            responses.append(json.dumps({
                "keep": True, "scope": "durable_lesson",
                "rule": "Always cite MI100 bandwidth in GB/s.",
                "applies_when": "MI100 specs", "not_when": "CPU specs", "reason": "standing pref",
            }))
            fut = ctrl.process_turn(
                e_dur.unsqueeze(0).repeat(12, 1),
                "Always cite MI100 bandwidth in GB/s.",
                capture_rule_hidden_fn=lambda rec: e_dur.unsqueeze(0).repeat(10, 1),
                adapter=ad, w_k=w_k, w_v=w_v,
                async_exec=True,
            )
            ev_add = fut.result(timeout=10.0)
            assert ev_add.triggered and not ev_add.vetoed and ev_add.decision is not None
            assert ev_add.decision.action == "compiled_writer"
            assert jsonl_path.exists() and len(load_lesson_sources_jsonl(jsonl_path)) == 1
            assert int(st.pool.lengths[st.ball_slot].item()) == 4
            assert (st.pool.keys.data_ptr(), st.pool.values.data_ptr(), st.bias_table.table.data_ptr()) == ptrs_init

            # 5. Near-duplicate turn -> merges in-place without growing row count or JSONL!
            responses.append(json.dumps({
                "keep": True, "scope": "durable_lesson",
                "rule": "Report MI100 memory bandwidth in GB/s always.",
                "applies_when": "MI100 specs", "not_when": "", "reason": "duplicate phrasing",
            }))
            ev_dup = ctrl.process_turn(
                e_dup.unsqueeze(0).repeat(12, 1),
                "Report MI100 memory bandwidth in GB/s always.",
                capture_rule_hidden_fn=lambda rec: e_dup.unsqueeze(0).repeat(10, 1),
                adapter=ad, w_k=w_k, w_v=w_v,
                async_exec=False,
            )
            assert ev_dup.triggered and not ev_dup.vetoed and ev_dup.decision is not None
            assert ev_dup.decision.action == "merged_duplicate"
            assert ev_dup.decision.duplicate_of == ev_add.lesson_id
            assert int(st.pool.lengths[st.ball_slot].item()) == 4, "Duplicate grew ball row count!"
            assert len(load_lesson_sources_jsonl(jsonl_path)) == 1, "Duplicate grew lessons.jsonl!"
            assert (st.pool.keys.data_ptr(), st.pool.values.data_ptr(), st.bias_table.table.data_ptr()) == ptrs_init
        finally:
            ctrl.close()

    print("[PASS] test_auto_mint_controller_e2e_sync_and_async (rows=4, jsonl=1, data_ptr unchanged)")


def test_anisotropic_cone_duplicate_fix_and_extra_body():
    """Distinct rules in a 0.98-cos anisotropic cone stay separate; true paraphrases merge."""
    import io
    from unittest.mock import patch

    torch.manual_seed(11)
    D, layer_id = 64, 19
    cone = torch.zeros(D); cone[0] = 1.0  # shared anisotropic base direction

    def _cone_vec(axis: int, eps: float = 0.20) -> torch.Tensor:
        v = cone.clone()
        v[axis] = eps
        return torch.nn.functional.normalize(v, dim=0)

    # Verify raw cosine between distinct vectors is ~0.96-0.98 (>> 0.92 threshold!)
    w_hw = _cone_vec(1)
    w_bash = _cone_vec(2)
    w_py = _cone_vec(3)
    raw_cos_hw_bash = float(torch.dot(w_hw, w_bash).item())
    assert raw_cos_hw_bash >= 0.95, f"Expected anisotropic cone cos >= 0.95, got {raw_cos_hw_bash}"

    # Genuine paraphrase of Bash rule sits right near w_bash
    w_bash_dup = torch.nn.functional.normalize(w_bash + 0.03 * torch.eye(D)[4], dim=0)
    w_map = {"HW-01": w_hw, "SC2-31": w_bash, "PY-01": w_py, "SC2-31_DUP": w_bash_dup}

    def _fallback(rec: LessonSourceRecord):
        spec = LessonSpec(rec.lesson_id, torch.randn(4, 1, D), torch.randn(4, 1, D), layer_id=layer_id)
        entry = LessonGateEntry(rec.lesson_id, w_map[rec.lesson_id], bias=-1.0, threshold=0.55, gain_active=5.0, layer_id=layer_id)
        return spec, entry

    sources = [
        LessonSourceRecord("HW-01", "Always cite MI100 HBM2 bandwidth as 959 GB/s."),
        LessonSourceRecord("SC2-31", "Always start Bash scripts with set -euo pipefail."),
        LessonSourceRecord("PY-01", "Use pathlib Path instead of raw os.path joins in Python."),
        LessonSourceRecord("SC2-31_DUP", "Always begin Bash scripts with set -euo pipefail."),
    ]
    compiler = LessonCompiler(layer_id=layer_id, writer=None, duplicate_cos_threshold=0.92)
    bundle, report = compiler.compile_sources(sources, fallback_mint=_fallback)
    actions = {d.lesson_id: d.action for d in report.decisions}
    assert actions == {
        "HW-01": "compiled_fallback",
        "SC2-31": "compiled_fallback",
        "PY-01": "compiled_fallback",
        "SC2-31_DUP": "merged_duplicate",
    }, f"Unexpected actions: {actions}"
    dup_dec = next(d for d in report.decisions if d.lesson_id == "SC2-31_DUP")
    assert dup_dec.duplicate_of == "SC2-31"
    assert bundle.consolidated_by_layer[layer_id][0].shape[0] == 12

    # Check TOOL_OUTPUT prompt wording & extra_body merge in make_openai_distill_fn
    assert "TOOL_OUTPUT" in DISTILL_SYSTEM_PROMPT
    captured_body = {}

    class _FakeResp(io.BytesIO):
        def __enter__(self):
            return self
        def __exit__(self, *a):
            return False

    def _fake_urlopen(req, timeout=30.0):
        captured_body.update(json.loads(req.data.decode("utf-8")))
        return _FakeResp(json.dumps({"choices": [{"message": {"content": '{"keep": false}'}}]}).encode("utf-8"))

    fn = make_openai_distill_fn(
        "http://127.0.0.1:1",
        "dummy-model",
        extra_body={"chat_template_kwargs": {"enable_thinking": False}},
    )
    with patch("urllib.request.urlopen", side_effect=_fake_urlopen):
        out = fn("test prompt")
    assert out == '{"keep": false}'
    assert captured_body["chat_template_kwargs"] == {"enable_thinking": False}
    print(
        f"[PASS] test_anisotropic_cone_duplicate_fix_and_extra_body "
        f"(cone_cos={raw_cos_hw_bash:.3f}, distinct=3, merged=1, rows=12)"
    )


if __name__ == "__main__":
    test_shapes_compile_state_dict_and_latency()
    test_fit_from_hidden_buried_durable_vs_distractors()
    test_parse_distill_response()
    test_auto_mint_controller_e2e_sync_and_async()
    test_anisotropic_cone_duplicate_fix_and_extra_body()
    print("\nALL_ADMISSION_AND_AUTOMINT_CPU_TESTS_PASSED")
