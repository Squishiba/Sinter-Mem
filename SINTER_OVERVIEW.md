# Sinter — Zero-Dreaming Dual-Mode Attention Memory for LLMs

> **Fuse independent behavioral lessons and exact personal facts into a frozen LLM on the fly — zero idle dreaming, zero permanent context bloat, `~0%` decode throughput hit, and zero leak on unrelated prompts.**

---

## 1. The Problem

Current ways to make an LLM learn from experience force an ugly trade-off:

| Approach | Context Window Cost | Decode Speed Cost | Learns Instantly? | Leak on Unrelated Prompts? |
| --- | --- | --- | --- | --- |
| **System-prompt stuffing** | Grows linearly forever | Prefill & KV cost grows forever | Yes | High (distracts unrelated turns) |
| **RAG / prompt injection** | Extra tokens on every hit | Extra prefill/KV tokens | Yes | Medium (retrieval noise) |
| **LoRA / weight fine-tuning** | `0` tokens | Adapter overhead / merge | **No** (slow offline dreaming) | High (catastrophic forgetting) |
| **Sinter (this work)** | **`0` tokens** *(behaviors)* / gated micro-recall *(exact facts)* | **`~0%`** *(measured `61.00 → 61.27 tok/s` in full HIP graphs)* | **Yes** (`1.7 ms` 0-shot / `~15 s` 6-step polish) | **`+0.000` nats** (`-∞` masked in `30 µs`) |

---

## 2. Architecture Overview

**Sinter** taps **one mid-depth attention layer** (`L`) using model-agnostic components in `universal_attn_memory/` (re-exported via `import sinter`):

```mermaid
flowchart LR
    U["User / Tool Turn"] --> L0["Layers 0 .. L-1"]
    L0 --> H["Mid-Layer Hidden States H_L"]
    H --> ADM["Stage 1: LessonAdmissionHead\n(330 us MIL 3-class interrupt)"]
    ADM -->|"Disposable / Session (99%)"| NOOP["No-Op (0 LLM calls)"]
    ADM -->|"Durable Lesson (1%)"| S2["Stage 2: Async Self-Distill & Veto\n-> lessons.jsonl"]
    S2 -->|"behavior"| WR["LessonWriterHead (1.7 ms)\n+ Analytic Sinter (60 ms)"]
    S2 -->|"exact_fact"| EF["ExactFactStore\n(100% bit-exact verbatim)"]
    WR --> BALL["ActiveSlot / MemoryBall\n(1 fixed-address KV pool)"]
    H --> GATE["LayerHiddenRelevanceGate\n(30 us MIL window_max / IVF-MIPS)"]
    GATE -->|"-inf mask + Bus AGC"| BALL
    GATE -->|"0 tokens unless active"| EF
    BALL --> ATTN["Layer L Attention\n(LSE Merge / SDPA Prepend)"]
    ATTN --> L39["Layers L+1 .. N -> Output"]
```

### Key Mechanisms
1. **Single Fixed-Address Sintered KV Pool (`MemoryBall` / `ActiveSlotSinterRuntime`):**
   - Multiple independent lessons are analytically sintered via symmetric Löwdin orthogonalization, optional MoE router-nullspace projection, and key repulsion — **zero** gradient dreaming, **zero** VRAM reallocation, 100% CUDA/HIP-graph safe.
   - `ActiveSlotSinterRuntime` caps decode attention at `<= max_active * rows_per_lesson` (e.g., `4 × 8 = 32` rows) even when the library holds `10,000+` lessons, running JIT `k×k` Löwdin (`k <= 4`) in microseconds.
2. **Independent `O(1)` MIL `window_max` Relevance Gate (`LayerHiddenRelevanceGate`, `~30 µs`):**
   - Each lesson stores one independent row trained strictly without sibling applicable prompts as negatives, enabling native multi-lesson co-activation on compound prompts.
   - Sliding-window `max_t` pooling prevents long multi-topic turns from diluting trigger clauses.
3. **Zero-Dreaming 2-Stage Auto-Mint (`LessonAdmissionHead` + `LessonWriterHead`):**
   - **Stage 1 (`333 µs`):** Lightweight MIL 3-class head (`disposable` / `session` / `durable_lesson`) taps `H_L` as a hardware interrupt.
   - **Stage 2 (sparse, async):** Self-distills a 1-sentence portable rule (with hard-veto + self-veto), appends to `lessons.jsonl`, performs anisotropic-cone duplicate checking, and hot-adds via `LessonWriterHead` (`1.7 ms` CPU) with zero restart.
4. **Dual-Mode Memory Split (`behavior` vs. `exact_fact`):**
   - **Behavioral / procedural lessons** route into compressed Layer-`L` Sinter KV rows (`0` prompt tokens).
   - **Exact arbitrary facts** (*"home NAS = `198.51.100.42:9443`"*, *"cat = Mochi"*) share the exact same `333 µs` admission head and `30 µs` gate, routing to gated verbatim micro-recall (`ExactFactStore`) so digits/names never drift while costing `0` tokens on unrelated turns.
5. **Cross-Architecture Portability (`LessonCompiler`):**
   - Plain-text `lessons.jsonl` is the universal portable source of truth; `LessonCompiler` compiles `<model>.ball.pt` / `<model>.sinter.bin` natively per architecture, auto-skipping rules the target model already knows via `OFF_KL`.

---

## 3. Verified Live Silicon Results

### A. 6-Depth Layer Sweep (Qwen4-35B-A3B, 40 Layers, MI100 `gfx908`)

Probing 6 depths (`L03..L39`) revealed a clear **two-peak mechanistic structure**:

| Layer | Depth | Role / Empirical Behavior |
| --- | ---: | --- |
| `L03` | `7.7%` | Early surface features; weak abstract transfer |
| `L11` | `28.2%` | **Peak 1 — Best gate separability** (sharp lexical/topic boundaries) |
| `L19` | `48.7%` | **Peak 2 — Optimal injection midpoint** (abstract behavioral habits + compositional recall, `0/24` raw leaks) |
| `L27` | `69.2%` | Dead zone (representation transitioning to output vocabulary) |
| `L35` | `89.7%` | Narrow lexical priming |
| `L39` | `100.0%` | Pure surface recitation only; poor generalization |

### B. 5-Architecture Auto-Calibration & Live Generation

Using layer-relative norm scaling (`norm_multiplier * median(||h_L||)`) and blowup-penalized candidate scoring (`score_layer_probe`), Sinter achieved **`0.00` fluency blowup across 16/16 probes** spanning a **`155×` cross-model hidden-norm spread**:

| Model Family | Layers / Topology | Selected Layer | Val Loss Drop | Blowup | Live Generation Result | `.sinter.bin` |
| --- | --- | --- | ---: | ---: | --- | ---: |
| **Qwen4-35B-A3B** | 40L GDN+QSA MoE (vLLM) | `L19/40 (47.5%)` | `-5.2` nats *(12L)* | `0.00` | `0/24` raw leaks; full-graph decode `61.00 → 61.27 tok/s` | — |
| **Meta Llama-3.2-3B-Instruct** | 28L dense GQA (HF) | `L18/28 (66.7%)` | `-52.4%` | `0.00` | `SC2-31 3/3`, `FACT-CAT 3/3`, `0.000000` leak | `132.3 KiB` |
| **Google Gemma-4-E2B-it** | 35L (7 global / 28 sliding + 20 KV-shared + PLE + QK-norm, HF) | `L14/35 (41.2%)` | `-83.3%` | `0.00` | `SC2-31 3/3 (100%)`, `0.000000` leak *(raw KV drifted `Mochi → Mittens/Oliver`, confirming Dual-Mode!)* | `44.3 KiB` |
| **Mistral Ministral-3-3B-BF16** | 26L Mistral3 multimodal (HF) | `L04/26 (16.0%)` | `-55.5%` | `0.00` | `SC2-31 3/3 (100%)`, `FACT-CAT 1/3`, `0.000000` leak | `88.3 KiB` |
| **NVIDIA Nemotron-Nano-9B-v2** | 56L Mamba-2 + 4-Attention hybrid (HF) | `L30/56 (54.5%)` | `-77.8%` | `0.00` | Recalled `"cat is named Mochi"` (`2/3`) & `"#!/usr"` inside `<think>`, `0.000000` leak *(`med_norm` `41.6–605.6`)* | `99.3 KiB` |

### C. Zero-Leak Scaling, Full-Graph Throughput & Meta-Training (Qwen4-35B-A3B)
- **12-Lesson Sintered Ball (`48` rows, `77.9 ms` consolidation, `112` held-out prompts):** `app = 14.82` *(beats unmasked `16.13` and `OFF 19.58`)*, `near = 0.547 (-89.6%)`, `unrel = 0.165 (-97.5%)`, `cross_FPR = 2.1%`.
- **MIL `window_max` 7-Lesson Converged Demo (`31.3 µs` gate):** `app_TPR = 96.4% (27/28)`, `near_FPR = 3.6% (1/28)`, `unrel_FPR = 0.0% (0/12)`, `cross_FPR = 0.6% (1/168)`, **`0/28` greedy near-miss false-fires**, and compound `SC2-31 + HW-01` flipped both behaviors simultaneously.
- **Full-Graph Decode Throughput (`128`-tok greedy, median of 3, `FULL_DECODE_ONLY` HIP graphs):** `OFF = 61.00 tok/s`, `ON (1 bank) = 60.11 tok/s`, `ON (4 banks) = 61.27 tok/s` (`~0%` overhead).
- **`84L LessonWriterHead` Meta-Training (evaluated on `6` completely unseen lessons):**
  - `OFF`: `22.366` | Random + 6 steps (`~18 s`): `19.176 (-3.190)` | **`0-SHOT LessonWriterHead` (`1.67 ms`): `19.043 (-3.323)`** | **`LessonWriterHead` + 6 steps: `16.358 (-6.008)`**.
- **`LessonAdmissionHead` (`333 µs`):** **`46/46 (100.0%)`** held-out 3-class accuracy (`16/16` durable, `0/30` false triggers).

### D. Sub-Linear Lookup & $O(1)$ Decode Scaling (`N = 10..10,000`, `D = 2048`, CPU single-thread)

| `N` | Brute-Force (ms) | `exact_prune` (ms) | Pruned% | `nprobe=8` (ms) | Recall% | Global `BallAdd` | `SlotAdd` ($O(K)$) | Decode Rows |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `10` | `0.122` | `0.115` *(bypass)* | `0.0%` | `0.105` | `100.0%` | `0.85 ms` | **`0.115 ms`** | `80 → ≤32` |
| `100` | `0.194` | `0.187` *(bypass)* | `0.0%` | `0.186` | `100.0%` | `10.59 ms` | **`0.147 ms`** | `800 → ≤32` |
| `1,000` | `2.311` | `0.877` | **`80.6%`** | **`0.752`** | **`100.0%`** | `3,721.84 ms` | **`0.284 ms`** | `8,000 → ≤32` |
| `10,000` | `20.505` | **`8.279`** | **`83.2%`** | **`1.516` (`11.5×`)** | **`100.0%`** | `O(N^3) skip` | **`0.607 ms`** | **`80,000 → ≤32`** |

- `exact_prune` uses spherical triangle-inequality cluster upper bounds (100.0% exact recall, zero false misses) with zero-copy contiguous packed cluster slices.
- `extract_latest_turn_windows` on `T = 4096` (final 32 tokens): `5.85 ms → 0.11 ms` (**`55×` faster**), identical trigger score.
- Decode attention scan (CPU ref, `2,000` rows vs `32`-row active slot): `1.50 ms → 0.49 ms` (`3.1×` faster).

### E. Two Honest Boundary Findings That Shaped Sinter
1. **Cross-Architecture Memory Rotation (`Qwen4-35B L19` → `NemoChonk-95B L17`):**
   - Keys and prompt representations align (`Bwd Ridge cos = 0.902`, `top-5 retrieval = 93.8%`), transferring routing cleanly (`mem_mass 0.3% → 28–74%`).
   - Behavioral value payloads (`V / Δh`) do **not** linearly rotate across distinct architectures (`0/16` greedy hits). **Conclusion:** keep `lessons.jsonl` portable and compile `<model>.ball.pt` natively per model.
2. **Behaviors vs. Exact Personal Facts:**
   - Compressed Layer-`L` KV rows excel at behavioral habits across all tested models, while arbitrary digits and rare proper nouns can exhibit *"tip-of-the-tongue"* confabulation (`9443 → 443`, `Project Kestrel → Nightingale`, `Mochi → Mittens/Oliver` on Gemma 4). Sinter's **Dual-Mode Router** routes `"exact_fact"` entries through `ExactFactStore` behind the same `30 µs` gate (`100%` exact when active, `0` tokens otherwise).

---

## 4. Serving-Agnostic Layer & C99 `sinter_ggml.h`

Any inference stack needs only **3 tiny hooks** at one global attention layer `L`:
1. Read-only tap of prefill hidden states `H_L [T, D]`.
2. One-time projection of lesson rows `[R, D]` through layer `L`'s `W_k, W_v` (plus optional `k_norm`/`v_norm`, or `fallback_proj_attn` for KV-shared layers like Gemma 4).
3. Inject `<= 32` NoPE K/V rows with additive `row_gain_bias [R]` via either KV-prepend or online LSE merge.

### Built-In Targets
- **Pure PyTorch / HuggingFace `transformers`:** `attach_hf_model` (`sdpa_prepend` == `lse_merge` `< 1e-5` FP32, `0.000000` leak when gated off).
- **Upstream `vLLM` / `SGLang`:** `VLLMSGLangSinterAdapter` + dual-arch zero-spill Wave64 (`gfx908`) / Wave32 (`gfx1030`) Triton kernels.
- **Zero-Python `llama.cpp` / `ggml`:** Portable `.sinter.bin` (`SNTR` v1, 64-byte header + IEEE CRC32 + FP32 gates + FP16 solo K/V) and header-only C99/C++17 [`c/sinter_ggml.h`](c/sinter_ggml.h) (double-precision cyclic Jacobi JIT Löwdin, Bus AGC, GQA attention, bit-exact online LSE merge).

Verified cross-language parity under `gcc -O2 -Wall -Wextra -Werror -std=c99 -lm`:
- Gate probabilities: **`1.19e-07`** | Bus AGC `row_bias`: **`0.00e+00`** *(bit-exact)*
- JIT Löwdin `V`: **`2.38e-07`** | `o_mem`: **`2.98e-07`** | `lse_mem`: **`2.38e-07`** | `o_merged`: **`2.38e-07`**
- Empty LSE merge (`lse_mem == -INFINITY`): **`memcmp == 0`** *(bit-exact)*

---

## 5. Memory Lifecycle, Pruning & Self-Healing

`MemoryLifecycleManager` (`universal_attn_memory/lifecycle.py`) keeps long-running memory libraries healthy without retraining or hard deletes:
- **Zero-overhead telemetry:** `SinterEngine.prepare_turn` updates `fire_count` and `last_fired_at` in $O(1)$.
- **Independent-row pushback self-healing:** Early pushback strikes tighten **only** the offending gate row using an anchored CPU BCE step on the misfiring prompt plus a threshold nudge (sibling rows remain bit-exact). Repeated pushback auto-quarantines unpinned lessons (`0.000000` leak) while `pinned=True` protects core rules.
- **Conflict detection:** `detect_conflicts` flags active rules sharing the same trigger domain (`gate_cos >= 0.85`) with distinct wording (`text_sim < 0.30`).
- **Reversible tombstones:** `forget`, `supersede`, `archive`, `prune_stale`, and `restore` sync cleanly with `lessons.jsonl` and `sinter-mint --mode prune` / `--mode restore`.

---

## 6. Storage Layer (`sinter.db` + `lessons.jsonl` + `.sinter.bin`)

`universal_attn_memory/store.py` decouples persistence from inference behind a `@runtime_checkable` `LessonStore` protocol (zero external dependencies):
- **`SQLiteLessonStore` (`sinter.db`):** WAL-mode stdlib `sqlite3` with indexed `lessons`, append-only `lifecycle_events`, `compiled_artifacts` (external `.sinter.bin`/`.pt` path & SHA-256 pointers — zero bulk tensor blobs in SQLite!), and FTS5 search with automatic `LIKE` fallback.
- **`JsonlLessonStore` (`lessons.jsonl`):** Identical protocol over a portable, git-friendly flat file using atomic temp-file replacement.
- **Seamless lifecycle & CLI wiring:** `MemoryLifecycleManager(store=...)` automatically loads and persists state transitions and audit events; `sinter-mint` adds `--db`, `--mode import-jsonl`, and `--mode export-jsonl`.


---

## 7. Exact Online LSE Equivalence

For query $q$, context KV $(K_{\text{ctx}}, V_{\text{ctx}})$, and memory bank $(K_{\text{mem}}, V_{\text{mem}})$ with additive natural-log row bias $g$:

```math
\begin{aligned}
\ell_{\text{ctx}} &= \mathrm{logsumexp}(s \cdot q K_{\text{ctx}}^\top), &
O_{\text{ctx}} &= \mathrm{softmax}(s \cdot q K_{\text{ctx}}^\top) V_{\text{ctx}} \\
\ell_{\text{mem}} &= \mathrm{logsumexp}(s \cdot q K_{\text{mem}}^\top + g), &
O_{\text{mem}} &= \mathrm{softmax}(s \cdot q K_{\text{mem}}^\top + g) V_{\text{mem}}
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

## 8. Module Reference

| Module | Role |
| --- | --- |
| `universal_attn_memory/engine.py` | Top-level `SinterEngine` facade, `SinterServingAdapter`, `SinterTurnResult`, `.ball.pt` & `.sinter.bin` integration. |
| `universal_attn_memory/store.py` | Storage-agnostic `LessonStore` protocol, WAL/FTS5 `SQLiteLessonStore`, `JsonlLessonStore`, `CompiledArtifactRef`. |
| `universal_attn_memory/proxy.py` | Drop-in OpenAI-compatible HTTP proxy (`sinter-proxy`) with SSE streaming, project scoping, and `vllm_xargs.attn_memory`. |
| `universal_attn_memory/lifecycle.py` | `MemoryLifecycleManager`, Project Tags + Smart Timer Fade, pushback self-healing, pinned protection, conflict detection, tombstones & pruning. |
| `universal_attn_memory/adapters/hf_transformers.py` | Pure-PyTorch / HuggingFace `attach_hf_model`, `calibrate_hf_model`, `project_residual_rows_for_hf_layer`. |
| `universal_attn_memory/adapters/vllm_sglang.py` | `VLLMSGLangSinterAdapter` + integration snippets for upstream vLLM & SGLang. |
| `universal_attn_memory/sinter_bin.py` & `c/sinter_ggml.h` | Portable `SNTR` v1 binary format (CRC32) and header-only C99/C++17 runtime for `llama.cpp` / `ggml`. |
| `universal_attn_memory/scalable_index.py` | `IVFMIPSLessonIndex` (`exact_prune` & `nprobe`), `extract_latest_turn_windows`, `ActiveSlotSinterRuntime`. |
| `universal_attn_memory/dual_mode.py` | `classify_memory_type`, `ExactFactStore`, `DualModeMemoryRouter`. |
| `universal_attn_memory/skills.py` | Tri-Mode `SkillEntry`, pure-stdlib `SKILL.md` parser/dumper, `SkillRouter` (Three-Zone, Schmitt-trigger hysteresis, Top-`K`), and domain-aware `check_skill_gate_health`. |
| `universal_attn_memory/relevance_gate.py` | Independent O(1) `LayerHiddenRelevanceGate` (`vector` & MIL `window_max`). |
| `universal_attn_memory/memory_ball.py` & `consolidator.py` | `MemoryBall`, Bus AGC, `AnalyticProjectionConsolidator` (Löwdin + router-nullspace), `SetTransformerConsolidator`. |
| `universal_attn_memory/lesson_writer.py` | Zero-dreaming Perceiver `LessonWriterHead` (`1.65–2.88 ms` CPU). |
| `universal_attn_memory/admission_head.py` & `auto_mint.py` | Stage-1 `LessonAdmissionHead` (`333 µs`) and Stage-2 async `AutoMintController`. |
| `universal_attn_memory/compiler.py` & `mint_cli.py` | `LessonCompiler` (`lessons.jsonl` → `.ball.pt`), layer calibration, `sinter-mint` CLI. |
| `universal_attn_memory/kernels.py` & `overlap.py` | Zero-spill `gfx908`/`gfx1030`/CUDA Triton kernels and `AuxStreamOverlapEngine`. |
| `sinter/` | Clean public alias re-exporting the entire `universal_attn_memory` API. |
