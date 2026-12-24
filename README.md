# Sinter — Zero-Dreaming, Serving-Agnostic Attention Memory for LLMs

![Sinter Showcase](demo/sinter_showcase.webp)

**Sinter** attaches independent, hot-swappable behavioral lessons and exact personal facts to a frozen LLM at a single mid-depth attention layer — with **zero idle dreaming**, **zero permanent context bloat**, **`~0%` decode throughput overhead**, and **`+0.000` leak** on unrelated prompts.

| Approach | Prompt Token Cost | Decode Overhead | Learns Instantly? | Leak on Unrelated Turns |
| --- | --- | --- | --- | --- |
| **System prompts** | Grows linearly forever | Prefill & KV grow forever | Yes | High |
| **RAG / prompt injection** | Extra tokens on every hit | Extra prefill/KV tokens | Yes | Medium |
| **LoRA / fine-tuning** | `0` tokens | Adapter / merge overhead | **No** (offline training) | High (forgetting) |
| **Sinter** | **`0` tokens** *(behaviors)* / gated micro-recall *(exact facts)* | **`~0%`** *(`61.00 → 61.27 tok/s` full-graph)* | **Yes** (`1.7 ms` 0-shot) | **`0.000000`** *(`-∞` masked in `30 µs`)* |

---

## 5-Line HuggingFace Quickstart

```bash
pip install -e .
```

```python
import sinter

cal = sinter.calibrate_hf_model(model, tokenizer)  # 1-time auto-select of (layer_id, max_norm)
engine = sinter.SinterEngine.from_bundle("model.ball.pt")
with sinter.attach_hf_model(model, engine, layer_id=cal.best_layer_id):
    out = model.generate(**inputs, max_new_tokens=128)
engine.export_sinter_bin("model.sinter.bin")  # portable C99 / llama.cpp binary
```

No `transformers` fork, no custom CUDA kernels required, and `import sinter` works identically on **CUDA, ROCm, Apple MPS, and CPU**. See [`examples/01_quickstart_pytorch.py`](examples/01_quickstart_pytorch.py) for a self-contained zero-download runnable demo.

---

## Serving-Agnostic Matrix

| Stack | Integration | Highlights |
| --- | --- | --- |
| **PyTorch / HuggingFace `transformers`** | `sinter.attach_hf_model(model, engine, layer_id=...)` | Zero engine fork, zero `transformers` import in core; `sdpa_prepend` == `lse_merge` (`< 1e-5` FP32); bit-exact `0.000000` leak when gated off; handles Gemma 4 (`is_kv_shared_layer`, `attention_k_eq_v`, `v_norm`, `global_head_dim`), Mistral 3, and Nemotron-H (`layer.mixer`, `layer.norm`, `hybrid_override_pattern`). |
| **Upstream `vLLM` / `SGLang`** | `sinter.VLLMSGLangSinterAdapter(engine)` | Fixed `<= 32`-row active slot, CUDA/HIP-graph safe (`data_ptr()` never changes), `~0%` decode overhead (`61.00 → 61.27 tok/s`), dual-arch zero-spill Triton kernels (`gfx908` Wave64 & `gfx1030` Wave32). |
| **Zero-Python `llama.cpp` / `ggml`** | `engine.export_sinter_bin(...)` + [`c/sinter_ggml.h`](c/sinter_ggml.h) | Portable `SNTR` v1 binary with IEEE CRC32 + single-header C99/C++17 runtime (cyclic Jacobi JIT Löwdin, Bus AGC, GQA attention, bit-exact online LSE merge) verified **`<= 2.98e-7`** max abs diff vs PyTorch under `gcc -O2 -Wall -Wextra -Werror -std=c99`. |

---

## Empirical Highlights

### 5-Architecture Auto-Calibration & Live Generation

All 5 architectures were calibrated automatically with `calibrate_hf_model` using layer-relative norm scaling (`norm_multiplier * median(||h_L||)`), experiencing **`0.00` fluency blowup across 16/16 layer probes** despite a **`155×` natural hidden-norm spread**:

| Model Family | Architecture | Auto-Selected Layer | Val Loss Drop | Blowup | Live `model.generate()` Result | `.sinter.bin` |
| --- | --- | --- | ---: | ---: | --- | ---: |
| **Qwen4-35B-A3B** | 40L GDN+QSA MoE (vLLM) | `L19/40 (47.5%)` | `-5.2` nats *(12L)* | `0.00` | `0/24` raw leaks; full-graph decode `61.00 → 61.27 tok/s` | — |
| **Llama-3.2-3B-Instruct** | 28L dense GQA (HF) | `L18/28 (66.7%)` | `-52.4%` | `0.00` | `SC2-31 3/3`, `FACT-CAT 3/3`, `0.000000` leak | `132.3 KiB` |
| **Gemma-4-E2B-it** | 35L 7 global / 28 sliding + 20 KV-shared + QK-norm (HF) | `L14/35 (41.2%)` | `-83.3%` | `0.00` | `SC2-31 3/3 (100%)`, `0.000000` leak *(raw KV showed `Mittens/Oliver` proper-noun drift)* | `44.3 KiB` |
| **Ministral-3-3B-BF16** | 26L Mistral3 multimodal (HF) | `L04/26 (16.0%)` | `-55.5%` | `0.00` | `SC2-31 3/3 (100%)`, `FACT-CAT 1/3`, `0.000000` leak | `88.3 KiB` |
| **Nemotron-Nano-9B-v2** | 56L Mamba-2 + 4-Attention hybrid (HF) | `L30/56 (54.5%)` | `-77.8%` | `0.00` | Recalled `"cat is named Mochi"` (`2/3`) & `"#!/usr"` inside `<think>`, `0.000000` leak *(`med_norm` `41.6–605.6`)* | `99.3 KiB` |

### Scaling to 10,000 Lessons (`D = 2048`, CPU single-thread)

| `N` | Brute-Force (ms) | `exact_prune` (ms) | Pruned% | `nprobe=8` (ms) | Recall% | Global `BallAdd` | `SlotAdd` ($O(K)$) | Decode Rows |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `10` | `0.122` | `0.115` *(bypass)* | `0.0%` | `0.105` | `100.0%` | `0.85 ms` | **`0.115 ms`** | `80 → ≤32` |
| `100` | `0.194` | `0.187` *(bypass)* | `0.0%` | `0.186` | `100.0%` | `10.59 ms` | **`0.147 ms`** | `800 → ≤32` |
| `1,000` | `2.311` | `0.877` | **`80.6%`** | **`0.752`** | **`100.0%`** | `3,721.84 ms` | **`0.284 ms`** | `8,000 → ≤32` |
| `10,000` | `20.505` | **`8.279`** | **`83.2%`** | **`1.516` (`11.5×`)** | **`100.0%`** | `O(N^3) skip` | **`0.607 ms`** | **`80,000 → ≤32`** |

- **`exact_prune`** guarantees **100.0% exact recall** using spherical triangle-inequality cluster upper bounds (never misses a firing lesson!).
- **Latest-turn windowing (`T = 4096`):** `5.85 ms → 0.11 ms` (**`55×` faster**), identical trigger score.
- **Stage-1 Self-Admission (`LessonAdmissionHead`):** **`46/46 = 100.0%`** held-out 3-class accuracy (`16/16` durable caught, `0/30` false triggers, `333 µs`).

---

## Dual-Mode Design (Honest Compression Boundary)

Empirical sweeps across **Qwen4**, **Gemma 4**, and **Ministral 3** show a clean division of labor:

- **`"behavior"` → Layer-L Sinter KV rows (`0` prompt tokens):** Compressed KV rows excel at reusable procedural and stylistic habits (`HW-01`, `SC2-31`, `SC2-51`, `MK2-05`) that activate pretrained capabilities with a few bits of steering.
- **`"exact_fact"` → Gated Verbatim Micro-Recall (`ExactFactStore`):** Arbitrary strings, digits, ports, and rare proper nouns exhibit a *"tip-of-the-tongue"* compression effect across architectures (e.g., `9443 → 443`, `Mochi → Mittens/Oliver`). Routing `"exact_fact"` entries through `ExactFactStore` behind the **exact same `30 µs` gate** yields **100% bit-exact recall** when active and **`0` prompt tokens** on every other turn.

---

## Exact Online LSE Equivalence

For query $q$, context KV $(K_{\text{ctx}}, V_{\text{ctx}})$, and memory bank $(K_{\text{mem}}, V_{\text{mem}})$ with additive natural-log row bias $g$:

```math
\begin{aligned}
\ell_{\text{ctx}} &= \operatorname{logsumexp}(s \cdot q K_{\text{ctx}}^\top), &
O_{\text{ctx}} &= \operatorname{softmax}(s \cdot q K_{\text{ctx}}^\top) V_{\text{ctx}} \\
\ell_{\text{mem}} &= \operatorname{logsumexp}(s \cdot q K_{\text{mem}}^\top + g), &
O_{\text{mem}} &= \operatorname{softmax}(s \cdot q K_{\text{mem}}^\top + g) V_{\text{mem}}
\end{aligned}
```

```math
m = \max(\ell_{\text{ctx}}, \ell_{\text{mem}}), \quad
w_{\text{ctx}} = e^{\ell_{\text{ctx}} - m}, \quad
w_{\text{mem}} = e^{\ell_{\text{mem}} - m}, \quad
O_{\text{out}} = \frac{w_{\text{ctx}} O_{\text{ctx}} + w_{\text{mem}} O_{\text{mem}}}{w_{\text{ctx}} + w_{\text{mem}}}
```

When a lesson is gated off ($g = -\infty$), $\ell_{\text{mem}} = -\infty$ and the merge kernel performs **zero writes** ($O_{\text{out}} \equiv O_{\text{ctx}}$, bit-exact).

---

## Interactive Glass-Box Demo Console & Memory DB Manager

Launch the zero-dependency offline oscilloscope console (`demo/server.py` + `demo/index.html`) or open straight onto the **`Memory DB`** manager with `sinter-ui`:

```bash
python3 demo/server.py --mock --port 8765
# Or launch the Frutiger Aero Memory DB browser UI directly against sinter.db:
sinter-ui --db sinter.db --port 8765
```

Step through the 6-step guided walkthrough comparing **Memory OFF vs ON** side-by-side, watch Stage-1 interrupts, Stage-2 distillation/veto, glowing Gate LEDs, and Bus AGC shifts live, or inspect, search, edit, pin, prune, import/export JSONL, and undo/restore memories in `sinter.db` via `/api/db/*`.

---

## Memory Lifecycle, Pruning & Self-Healing

`MemoryLifecycleManager` (`universal_attn_memory/lifecycle.py`) manages long-lived memory hygiene with zero dreaming and zero sibling interference:
- **Usage telemetry:** `SinterEngine.prepare_turn` automatically calls `record_fire(...)` (`fire_count`, `last_fired_at`) in $O(1)$.
- **Project tags & smart timer fade:** Each project (`"global"`, `"sinter"`, `"stm32"`, etc.) has its own `active_turns` clock that freezes when inactive, supporting `"fade_unused"` (spaced-repetition `stability_turns` growth, reversible `"archived"` below `archive_threshold`) and `"keep_forever"` modes. Fired lessons always inject at **100% full strength** — fade never injects partial KV gain. `SinterEngine.prepare_turn(..., project_id=...)` enforces zero cross-project bleed.
- **Pushback self-healing:** Strikes `< quarantine_after` run an anchored CPU-only hard-negative BCE update on **only** the offending lesson's independent gate row (zero perturbation to sibling rows) plus a threshold bump. Strike `quarantine_after` auto-quarantines unpinned lessons (`0.000000` residual leak); `pinned=True` protects core rules.
- **Conflict detection:** `detect_conflicts(...)` distinguishes contradictory rules sharing a high-cosine trigger cone (`gate_cos >= 0.85`, `text_sim < 0.30`) from true duplicates.
- **Reversible tombstones & pruning:** `forget`, `supersede`, `archive`, `prune_stale`, and `restore` persist lifecycle state to JSON or `lessons.jsonl` (also exposed via `sinter-mint --mode prune` and `sinter-mint --mode restore`).

---

## Storage Layer (`sinter.db` + `lessons.jsonl` + `.sinter.bin`)

Sinter separates **metadata & audit state** from **bulk tensor blobs** via a tiny storage-agnostic `LessonStore` protocol (`universal_attn_memory/store.py`):
- **`SQLiteLessonStore` (`sinter.db`, default for servers):** Zero-dependency stdlib `sqlite3` in WAL mode with `lessons`, append-only `lifecycle_events`, `compiled_artifacts` (path/SHA-256 pointers only — never FP16 `(K, V)` blobs!), and FTS5 full-text search (with graceful `LIKE` fallback).
- **`JsonlLessonStore` (`lessons.jsonl`, portable/git rulebooks):** Atomic temp-file replace implementing the exact same `LessonStore` protocol.
- **Pluggable backends:** Multi-node deployments can swap in Postgres without modifying Sinter's core. Attach via `MemoryLifecycleManager(store=SQLiteLessonStore("sinter.db"))` or use `sinter-mint --mode import-jsonl / export-jsonl / info --db / prune --db / restore --db`.

---

## OpenAI-Compatible Proxy & `llama.cpp` Integration

- **Drop-in OpenAI proxy (`sinter-proxy`):** Zero-dependency stdlib proxy (`universal_attn_memory/proxy.py`) sitting in front of any vLLM, SGLang, Ollama, or `llama-server` endpoint with WAL `SQLiteLessonStore`, `X-Sinter-Project` scoping, `vllm_xargs.attn_memory` + Bus AGC, SSE streaming passthrough, and optional `[Verified Memory]` / `[Standing Rules]` fallback.
- **Concrete `llama.cpp` guide:** See [`docs/llamacpp_integration.md`](docs/llamacpp_integration.md) for the exact C99 integration sketch with [`c/sinter_ggml.h`](c/sinter_ggml.h).

---

## Module Reference

| Module | Role |
| --- | --- |
| `universal_attn_memory/engine.py` | Top-level `SinterEngine` facade, `SinterServingAdapter`, `SinterTurnResult`, `.ball.pt` & `.sinter.bin` integration. |
| `universal_attn_memory/store.py` | Storage-agnostic `LessonStore` protocol, WAL/FTS5 `SQLiteLessonStore`, `JsonlLessonStore`, `CompiledArtifactRef`. |
| `universal_attn_memory/proxy.py` | Drop-in OpenAI-compatible HTTP proxy (`sinter-proxy`) with SSE streaming, project scoping, and `vllm_xargs.attn_memory`. |
| `universal_attn_memory/lifecycle.py` | `MemoryLifecycleManager`, pushback self-healing, pinned protection, conflict detection, tombstones & stale pruning. |
| `universal_attn_memory/adapters/hf_transformers.py` | Pure-PyTorch / HuggingFace `attach_hf_model`, `calibrate_hf_model`, `project_residual_rows_for_hf_layer`. |
| `universal_attn_memory/adapters/vllm_sglang.py` | `VLLMSGLangSinterAdapter` + integration snippets for upstream vLLM & SGLang. |
| `universal_attn_memory/sinter_bin.py` & `c/sinter_ggml.h` | Portable `SNTR` v1 binary format (CRC32) and header-only C99/C++17 runtime for `llama.cpp` / `ggml`. |
| `universal_attn_memory/scalable_index.py` | `IVFMIPSLessonIndex` (`exact_prune` & `nprobe`), `extract_latest_turn_windows`, `ActiveSlotSinterRuntime`. |
| `universal_attn_memory/dual_mode.py` | `classify_memory_type`, `ExactFactStore`, `DualModeMemoryRouter`. |
| `universal_attn_memory/relevance_gate.py` | Independent O(1) `LayerHiddenRelevanceGate` (`vector` & MIL `window_max`). |
| `universal_attn_memory/memory_ball.py` & `consolidator.py` | `MemoryBall`, Bus AGC, `AnalyticProjectionConsolidator` (Löwdin + router-nullspace), `SetTransformerConsolidator`. |
| `universal_attn_memory/lesson_writer.py` | Zero-dreaming Perceiver `LessonWriterHead` (`1.65–2.88 ms` CPU). |
| `universal_attn_memory/admission_head.py` & `auto_mint.py` | Stage-1 `LessonAdmissionHead` (`333 µs`) and Stage-2 async `AutoMintController`. |
| `universal_attn_memory/compiler.py` & `mint_cli.py` | `LessonCompiler` (`lessons.jsonl` → `.ball.pt`), layer calibration, `sinter-mint` CLI. |
| `universal_attn_memory/kernels.py` & `overlap.py` | Zero-spill `gfx908`/`gfx1030`/CUDA Triton kernels and `AuxStreamOverlapEngine`. |
| `sinter/` | Clean public alias re-exporting the entire `universal_attn_memory` API. |

---

## Running Tests & Examples

```bash
# Run all 14 CPU + C99 parity test suites (zero GPU required)
for t in tests/test_*.py; do
  CUDA_VISIBLE_DEVICES="" HIP_VISIBLE_DEVICES="" ROCR_VISIBLE_DEVICES="" python3 "$t" || exit 1
done

# Run zero-download PyTorch quickstart
python3 examples/01_quickstart_pytorch.py

# Calibrate any HuggingFace model
python3 examples/02_calibrate_hf_model.py --model <hf_model_id_or_path> --out calibration.json

# Compile and run the C99 llama.cpp/ggml bridge example
gcc -O2 -Wall -Wextra -Werror -std=c99 -Ic examples/03_c99_llamacpp_bridge.c -lm -o /tmp/sinter_bridge
```

See [`SINTER_OVERVIEW.md`](SINTER_OVERVIEW.md) for the full technical write-up, [`CONTRIBUTING.md`](CONTRIBUTING.md) for contributor guidelines, and [`CHANGELOG.md`](CHANGELOG.md) for release notes. Licensed under **Apache-2.0** ([`LICENSE`](LICENSE)).
