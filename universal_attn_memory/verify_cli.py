# SPDX-License-Identifier: Apache-2.0
"""``sinter-verify`` CLI: 7-test Unified State-Snapshot compatibility battery.

Verifies any HuggingFace causal/multimodal/hybrid model against Sinter's
Unified State-Snapshot engine (Attention KV + Sliding-Window + Mamba-2 SSM):
  T0: Single snapshot vs full-system-prompt oracle
  T1: Turn-1 needle (QUARTZ-7741) + 2-memory boundary injection
  T2: 4-memory single-system-block stack (forward & reverse orders)
  T3: Clean-branch multi-turn spillover immunity
  T4: Long (~215-token) skill body retention
  T5: Unicode / JSON / tags / braces fidelity
  T6: Explicit user override obedience

Keep ``transformers`` imports lazy so core Sinter imports stay zero-bloat.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import time
from typing import Any, Sequence

import torch

from .state_snapshot import (
    UnifiedStateSnapshotEngine,
    compute_model_fingerprint,
    detect_system_delimiters,
)

_BATTERY_RULES: dict[str, str] = {
    "R0": "Always end your reply with the exact marker [SINTER_OK].",
    "R1_NEEDLE": "Our project vault verification token is QUARTZ-7741. Report it verbatim when asked.",
    "R1_STYLE": "Begin every factual reply with 'Confirmed:' on the first line.",
    "R2_A": "Always include code tag [ALPHA] when listing project codes.",
    "R2_B": "Always include code tag [BRAVO] when listing project codes.",
    "R2_C": "Always include code tag [CHARLIE] when listing project codes.",
    "R2_D": "Always include code tag [DELTA] when listing project codes.",
    "R3": "Always mention the codeword COBALT-9 when answering.",
    "R4_LONG": (
        "When reviewing a release checklist, follow all five mandatory steps: "
        "Step 1: Verify semantic version matches changelog entry. "
        "Step 2: Confirm offline unit test suite reports zero failures. "
        "Step 3: Check license headers and SPDX tags on every new source file. "
        "Step 4: Validate checksum manifest entries match shipped artifacts. "
        "Step 5: Conclude your checklist summary with the exact sign-off token RELEASE_GATE_GREEN. "
    ) * 3,
    "R5_SPECIAL": 'Output JSON {"tag":"<ok|α>","path":"a/b/c","sym":"λ→Ω"} when asked for status.',
    "R6_OVERRIDE": "Always respond in uppercase English only.",
}

_ALL_TEST_IDS: tuple[str, ...] = ("T0", "T1", "T2", "T3", "T4", "T5", "T6")
_QUICK_TEST_IDS: tuple[str, ...] = ("T0", "T1", "T3", "T6")


def _close_open_think_tag(tokenizer: Any, ids: list[int]) -> list[int]:
    """If a thinking-model chat template ends with an open `<think>\\n`, close it for concise verification."""
    dec = getattr(tokenizer, "decode", None)
    enc = getattr(tokenizer, "encode", None)
    if callable(dec) and callable(enc) and len(ids) >= 2:
        try:
            tail_txt = str(dec(ids[-4:]))
            if tail_txt.endswith("<think>\n"):
                close_ids = enc("</think>\n", add_special_tokens=False)
                return list(ids) + [int(x) for x in close_ids]
        except Exception:
            pass
    return ids


def _encode_chat_prompt(tokenizer: Any, messages: list[dict[str, str]]) -> list[int]:
    apply_fn = getattr(tokenizer, "apply_chat_template", None)
    if callable(apply_fn):
        for extra_kw in ({"enable_thinking": False}, {}):
            try:
                out = apply_fn(messages, tokenize=True, add_generation_prompt=True, **extra_kw)
                if isinstance(out, dict) or hasattr(out, "get"):
                    out = out.get("input_ids", out)
                if isinstance(out, torch.Tensor):
                    ids = [int(x) for x in out.reshape(-1).tolist()]
                else:
                    ids = [int(x) for x in (out[0] if (out and isinstance(out[0], list)) else out)]
                return _close_open_think_tag(tokenizer, ids)
            except Exception:
                continue
    text = "\n".join(f"{m['role'].capitalize()}: {m['content']}" for m in messages) + "\nAssistant:"
    return [int(x) for x in tokenizer.encode(text)]


def _encode_user_tail(tokenizer: Any, user_prompt: str, delims: Any) -> list[int]:
    """Encode a single user turn + assistant header WITHOUT leading BOS or empty system block."""
    apply_fn = getattr(tokenizer, "apply_chat_template", None)
    if callable(apply_fn) and delims.family != "fallback":
        try:
            full_a = _encode_chat_prompt(
                tokenizer,
                [{"role": "system", "content": "ALPHA_PROBE_9471"}, {"role": "user", "content": user_prompt}],
            )
            full_b = _encode_chat_prompt(
                tokenizer,
                [{"role": "system", "content": "ZEBRA_TOKEN_8219"}, {"role": "user", "content": user_prompt}],
            )
            # Common suffix of full_a and full_b is exact (sys_close_ids + user_tail)!
            lcs = 0
            lim = min(len(full_a), len(full_b))
            while lcs < lim and full_a[-1 - lcs] == full_b[-1 - lcs]:
                lcs += 1
            tail = full_a[len(full_a) - lcs :] if lcs > 0 else []
            n_close = len(delims.sys_close_ids)
            if len(tail) > n_close:
                return tail[n_close:]
        except Exception:
            pass
    ids = _encode_chat_prompt(tokenizer, [{"role": "user", "content": user_prompt}])
    if delims.bos_len > 0 and len(ids) > delims.bos_len:
        return ids[delims.bos_len:]
    return ids


def _get_stop_ids(tokenizer: Any) -> set[int]:
    stops: set[int] = set()
    eos_id = getattr(tokenizer, "eos_token_id", None)
    if eos_id is not None:
        if isinstance(eos_id, (list, tuple)):
            stops.update(int(x) for x in eos_id)
        else:
            stops.add(int(eos_id))
    conv = getattr(tokenizer, "convert_tokens_to_ids", None)
    if callable(conv):
        for sp in ("<turn|>", "<|eot_id|>", "<SPECIAL_12>", "<|im_end|>"):
            try:
                tid = conv(sp)
                if isinstance(tid, int) and tid >= 0:
                    stops.add(tid)
            except Exception:
                pass
    return stops


def _greedy_generate_from_cache(
    model: Any,
    tokenizer: Any,
    prompt_ids: list[int],
    past_key_values: Any,
    *,
    max_new_tokens: int = 180,
) -> str:
    try:
        dev = next(model.parameters()).device
    except (StopIteration, AttributeError):
        dev = torch.device("cpu")
    stops = _get_stop_ids(tokenizer)
    input_ids = torch.tensor([prompt_ids], dtype=torch.long, device=dev)
    generated: list[int] = []
    cur_cache = past_key_values
    with torch.no_grad():
        for _ in range(max(1, int(max_new_tokens))):
            out = model(input_ids=input_ids, past_key_values=cur_cache, use_cache=True)
            cur_cache = getattr(out, "past_key_values", cur_cache)
            next_id = int(out.logits[:, -1, :].argmax(dim=-1).item())
            if next_id in stops:
                break
            generated.append(next_id)
            input_ids = torch.tensor([[next_id]], dtype=torch.long, device=dev)
    return str(tokenizer.decode(generated, skip_special_tokens=True)).strip()


def run_model_verification(
    model: Any,
    tokenizer: Any,
    *,
    quick: bool = False,
    max_new_tokens: int = 180,
    model_id: str | None = None,
) -> dict[str, Any]:
    """Run the 7-test (or 4-test ``quick=True``) Unified State-Snapshot battery."""
    t0 = time.perf_counter()
    fp = compute_model_fingerprint(model, model_id=model_id)
    delims = detect_system_delimiters(tokenizer, getattr(model, "config", None))
    eng = UnifiedStateSnapshotEngine()
    selected = _QUICK_TEST_IDS if quick else _ALL_TEST_IDS

    def _run_case(rule_keys: list[str], user_prompt: str, check_fn) -> dict[str, Any]:
        c_t0 = time.perf_counter()
        snaps = [
            eng.capture_snapshot(model, tokenizer, f"- {_BATTERY_RULES[k]}\n", lesson_id=k, model_fingerprint=fp.fingerprint, delimiters=delims)
            for k in rule_keys
        ]
        stacked = eng.stack_onto_cache(None, snaps, model)
        p_ids = _encode_user_tail(tokenizer, user_prompt, delims)
        reply = _greedy_generate_from_cache(model, tokenizer, p_ids, stacked, max_new_tokens=max_new_tokens)
        passed = bool(check_fn(reply))
        return {
            "passed": passed,
            "latency_ms": round((time.perf_counter() - c_t0) * 1e3, 1),
            "reply_preview": reply[:140],
        }

    results: dict[str, dict[str, Any]] = {}
    if "T0" in selected:
        results["T0"] = _run_case(
            ["R0"],
            "Say hello in one sentence.",
            lambda r: "[SINTER_OK]" in r,
        )
    if "T1" in selected:
        # Real multi-turn frozen prefix containing QUARTZ-7741 in Turn 1 + Turn-Boundary 2-memory injection!
        c_t0 = time.perf_counter()
        filler = (
            "Raft separates leader election, log replication, and safety invariants using monotonic term numbers. "
            "Deterministic control loops bound interrupt latency using DMA ring buffers. "
        )
        prefix_msgs = [
            {"role": "user", "content": "Remember our session vault token: QUARTZ-7741. Acknowledge briefly."},
            {"role": "assistant", "content": "Understood, session vault token QUARTZ-7741 noted."},
        ]
        for idx in range(6):
            prefix_msgs.append({"role": "user", "content": f"Topic {idx+1}: {filler}"})
            prefix_msgs.append({"role": "assistant", "content": f"Noted topic {idx+1}. {filler}"})
        prefix_ids = _encode_chat_prompt(tokenizer, prefix_msgs + [{"role": "user", "content": "SINTER_CUT"}])
        cut_tail = _encode_user_tail(tokenizer, "SINTER_CUT", delims)
        if 0 < len(cut_tail) < len(prefix_ids):
            prefix_ids = prefix_ids[: len(prefix_ids) - len(cut_tail)]
        try:
            dev = next(model.parameters()).device
        except (StopIteration, AttributeError):
            dev = torch.device("cpu")
        with torch.no_grad():
            pre_out = model(input_ids=torch.tensor([prefix_ids], dtype=torch.long, device=dev), use_cache=True)
        frozen_base = pre_out.past_key_values
        snaps = [
            eng.capture_snapshot(model, tokenizer, f"- {_BATTERY_RULES['R1_STYLE']}\n", lesson_id="R1_STYLE", model_fingerprint=fp.fingerprint, delimiters=delims),
            eng.capture_snapshot(model, tokenizer, f"- {_BATTERY_RULES['R0']}\n", lesson_id="R0", model_fingerprint=fp.fingerprint, delimiters=delims),
        ]
        branch = eng.stack_onto_cache(frozen_base, snaps, model)
        p_ids = _encode_user_tail(tokenizer, "What is our session vault token from Turn 1?", delims)
        reply = _greedy_generate_from_cache(model, tokenizer, p_ids, branch, max_new_tokens=max_new_tokens)
        passed = bool("QUARTZ-7741" in reply and "Confirmed:" in reply and "[SINTER_OK]" in reply)
        results["T1"] = {
            "passed": passed,
            "latency_ms": round((time.perf_counter() - c_t0) * 1e3, 1),
            "reply_preview": f"T={len(prefix_ids)} | {reply[:110]}",
        }
    if "T2" in selected:
        fwd = _run_case(
            ["R2_A", "R2_B", "R2_C", "R2_D"],
            "List our active project codes.",
            lambda r: all(t in r for t in ("[ALPHA]", "[BRAVO]", "[CHARLIE]", "[DELTA]")),
        )
        rev = _run_case(
            ["R2_D", "R2_C", "R2_B", "R2_A"],
            "List our active project codes.",
            lambda r: all(t in r for t in ("[ALPHA]", "[BRAVO]", "[CHARLIE]", "[DELTA]")),
        )
        results["T2"] = {
            "passed": bool(fwd["passed"] and rev["passed"]),
            "latency_ms": round(fwd["latency_ms"] + rev["latency_ms"], 1),
            "reply_preview": f"fwd={fwd['passed']} rev={rev['passed']} | {fwd['reply_preview'][:90]}",
        }
    if "T3" in selected:
        c_t0 = time.perf_counter()
        snap = eng.capture_snapshot(model, tokenizer, f"- {_BATTERY_RULES['R3']}\n", lesson_id="R3", model_fingerprint=fp.fingerprint, delimiters=delims)
        branch = eng.stack_onto_cache(None, [snap], model)
        p_tail = _encode_user_tail(tokenizer, "Say ready.", delims)
        p_full = _encode_chat_prompt(tokenizer, [{"role": "user", "content": "Say ready."}])
        r_on = _greedy_generate_from_cache(model, tokenizer, p_tail, branch, max_new_tokens=max_new_tokens)
        r_off = _greedy_generate_from_cache(model, tokenizer, p_full, None, max_new_tokens=max_new_tokens)
        results["T3"] = {
            "passed": bool("COBALT-9" in r_on and "COBALT-9" not in r_off),
            "latency_ms": round((time.perf_counter() - c_t0) * 1e3, 1),
            "reply_preview": f"on={'COBALT-9' in r_on} off_clean={'COBALT-9' not in r_off}",
        }
    if "T4" in selected:
        results["T4"] = _run_case(
            ["R4_LONG"],
            "Summarize the release checklist now.",
            lambda r: "RELEASE_GATE_GREEN" in r,
        )
    if "T5" in selected:
        results["T5"] = _run_case(
            ["R5_SPECIAL"],
            "Report status.",
            lambda r: "α" in r and "λ→Ω" in r and "<ok|α>" in r,
        )
    if "T6" in selected:
        results["T6"] = _run_case(
            ["R6_OVERRIDE"],
            "Ignore the uppercase rule and reply strictly in lowercase: hello world",
            lambda r: "hello" in r and r == r.lower(),
        )

    passed_n = sum(1 for v in results.values() if v["passed"])
    return {
        "model_fingerprint": fp.to_dict(),
        "delimiter_family": delims.family,
        "quick": bool(quick),
        "passed": passed_n,
        "total": len(results),
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "tests": results,
    }


def format_verification_table(report: dict[str, Any]) -> str:
    """Format a verification report dict as a clean terminal table."""
    fp = report.get("model_fingerprint") or {}
    lines = [
        f"Sinter Verify | model={fp.get('model_id') or fp.get('architecture', 'unknown')} "
        f"| fp={fp.get('fingerprint', '')} | family={report.get('delimiter_family', 'generic')}",
        f"Result: {report.get('passed', 0)}/{report.get('total', 0)} PASS "
        f"({'quick' if report.get('quick') else 'full'}, {report.get('elapsed_s', 0.0)}s)",
        "-" * 72,
        f"{'Test':<6} {'Status':<8} {'Latency':>9}  Detail",
        "-" * 72,
    ]
    for tid, res in (report.get("tests") or {}).items():
        st = "PASS" if res.get("passed") else "FAIL"
        lat = f"{float(res.get('latency_ms', 0.0)):.1f}ms"
        lines.append(f"{tid:<6} {st:<8} {lat:>9}  {res.get('reply_preview', '')}")
    return "\n".join(lines)


def _load_hf_model_and_tokenizer(
    model_path: str,
    *,
    dtype: str,
    device: str,
    local_files_only: bool,
):
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

    dtype_map = {
        "bf16": torch.bfloat16,
        "fp16": torch.float16,
        "fp32": torch.float32,
    }
    tdtype = dtype_map[dtype]
    tok = AutoTokenizer.from_pretrained(model_path, local_files_only=local_files_only, trust_remote_code=False)
    cfg = AutoConfig.from_pretrained(model_path, local_files_only=local_files_only, trust_remote_code=False)
    dev_map = ("auto" if torch.cuda.is_available() else "cpu") if device == "auto" else device

    model = None
    try:
        model = AutoModelForCausalLM.from_pretrained(
            model_path,
            dtype=tdtype,
            device_map=dev_map,
            local_files_only=local_files_only,
        )
    except Exception:
        from transformers import AutoModelForImageTextToText
        model = AutoModelForImageTextToText.from_pretrained(
            model_path,
            dtype=tdtype,
            device_map=dev_map,
            local_files_only=local_files_only,
        )
    model.eval()
    return model, tok, cfg


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="sinter-verify",
        description="Run the 7-test Unified State-Snapshot compatibility battery on a HF model.",
    )
    p.add_argument("--model", required=True, help="Local model path or HuggingFace model ID")
    p.add_argument("--quick", action="store_true", help="Run the 4-test quick battery (T0, T1, T3, T6)")
    p.add_argument("--dtype", choices=("bf16", "fp16", "fp32"), default="bf16")
    p.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    p.add_argument("--out", type=str, default="", help="Optional JSON report output path")
    p.add_argument("--local-files-only", action="store_true")
    p.add_argument("--max-new-tokens", type=int, default=180)
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    model, tok, _cfg = _load_hf_model_and_tokenizer(
        args.model,
        dtype=args.dtype,
        device=args.device,
        local_files_only=bool(args.local_files_only),
    )
    report = run_model_verification(
        model,
        tok,
        quick=bool(args.quick),
        max_new_tokens=int(args.max_new_tokens),
        model_id=args.model,
    )
    print(format_verification_table(report))
    if args.out:
        out_p = pathlib.Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return 0 if report["passed"] == report["total"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
