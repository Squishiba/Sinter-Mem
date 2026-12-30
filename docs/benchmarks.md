# Sinter Benchmarks & Empirical Verification

All numbers on this page were measured directly on local consumer/workstation AMD ROCm hardware (**RX 7900 XT 20 GB** and **MI100 32 GB**) and single-thread CPU — **zero synthetic claims, zero cherry-picking**, with exact reproduction commands included below.

---

## 1. Public Benchmarks (Zero Training / Zero Gradients)

Evaluated with [`benchmarks/run_public_benchmarks.py`](../benchmarks/run_public_benchmarks.py) on an **AMD Radeon RX 7900 XT (20 GB)** using Sinter's shipped **`UnifiedStateSnapshotEngine`** (all-layer clean-branch KV snapshots, zero fine-tuning) and default 22M-param **`all-MiniLM-L6-v2`** CPU router (`OMP_NUM_THREADS=2`).

### A. Official `CounterFact` (`N = 200` Simultaneous Counterfactual Edits)

Every model mounted all 200 counterfactual edits simultaneously via load-time snapshot capture (**~7.2s total, `0` gradients**). Reports both canonical ROME/MEMIT **Logit Preference Score** ($P(\text{new}) > P(\text{old})$) and **Greedy Generation Exact Match**, plus **hard same-relation Neighborhood Locality** (same relation prompt, different subject entity).

| Model | Warmup (`N=200`) | Efficacy OFF → **Sinter** (Logit) | Efficacy **Greedy EM** | Paraphrase OFF → **Sinter** (Logit) | Paraphrase **Greedy EM** | Neighborhood Specificity | Neighborhood Exact Preserve (`OFF == ON`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Ministral-3-3B-Instruct** | `7.21 s` (`36.0 ms/edit`) | `19.5%` → **`89.0%`** | **`90.5%`** | `21.5%` → **`85.5%`** | **`76.5%`** | **`80.0%`** | **`80.0%`** |
| **Llama-3.2-3B-Instruct** | `7.32 s` (`36.6 ms/edit`) | `14.5%` → **`87.5%`** | **`88.0%`** | `19.5%` → **`80.0%`** | **`73.5%`** | **`80.0%`** | **`85.0%`** |

### B. Official `zsRE` (`N = 200` Simultaneous Edits, `zsre_mend_eval.json`)

All 200 edits loaded simultaneously with zero training. Locality is evaluated on unrelated NaturalQuestions prompts, measuring both exact output preservation (`OFF == ON`) and bit-exact idle logit drift.

| Model | Warmup (`N=200`) | Avg CPU Route | Top-1 Route (`src`) | Efficacy OFF → **Sinter** (Oracle) | Paraphrase OFF → **Sinter** (Oracle) | Locality Exact Preserve | Idle Max Logit Diff |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Llama-3.2-3B-Instruct** | `8.74 s` (`43.7 ms/edit`) | `22.8 ms` | **`100.0%`** | `2.5%` → **`85.5%`** (`85.5%`) | `4.0%` → **`50.5%`** (`75.0%`) | **`92.0%`** | **`0.000000`** |
| **Ministral-3-3B-Instruct** | `7.38 s` (`36.9 ms/edit`) | `24.1 ms` | **`100.0%`** | `6.0%` → **`63.0%`** (`63.0%`) | `4.0%` → **`39.0%`** (`58.0%`) | **`91.5%`** | **`0.000000`** |

*Note on `zsRE` paraphrase:* On exact edit queries (`src`), Sinter matched **100.0% of the Oracle ceiling** on both models (`85.5% / 85.5%` and `63.0% / 63.0%`). On unseen `rephrase` queries, the 22M `all-MiniLM-L6-v2` router hit `50.0%` Top-1 recall across 200 simultaneous facts — meaning paraphrase accuracy is currently retrieval-limited rather than snapshot-limited (swapping to a stronger/isotropic embedder directly lifts paraphrase toward the `58–75%` Oracle ceiling).

### C. Official `LoCoMo` Multi-Session Free-Text Personal Memory (`locomo10.json`)

Evaluated across **2 full multi-session conversations (`38` sessions, `708` raw timestamped dialogue turns, `233` answerable episodic QAs)** ingested directly into Sinter's compact **1-slot FP16 Continuous Pad** (`ContinuousModeController` + `UnifiedStateSnapshotEngine`, Top-3 clean-branch snapshots, zero training).

| Model | Warmup (`708` turns) | Pad Size on Disk | Overall F1 OFF → **Sinter** (Oracle) | Single-Hop F1 OFF → **Sinter** (Oracle) | Temporal F1 OFF → **Sinter** | Open-Domain F1 OFF → **Sinter** |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Ministral-3-3B-Instruct** | `40.13 s` (`56.7 ms/turn`) | **`1.21 MB`** | `9.8%` → **`19.5%`** (`40.3%`) | `10.7%` → **`26.7%`** (`54.7%`) | `5.6%` → **`11.3%`** | `19.6%` → **`26.5%`** |
| **Llama-3.2-3B-Instruct** | `42.96 s` (`60.7 ms/turn`) | **`1.21 MB`** | `2.0%` → **`17.1%`** (`31.4%`) | `3.2%` → **`26.4%`** (`45.5%`) | `0.6%` → **`5.3%`** | `1.0%` → **`11.7%`** |

*Note on `LoCoMo`:* Ingested **raw individual chat turns** with no offline summarization or entity extraction and routed with tiny 22M `all-MiniLM-L6-v2` (`28.6%` Top-3 raw-turn evidence recall), reaching **`48–54%` of Gold-Evidence Oracle F1** (`8.5×` over OFF on Llama-3.2) inside a **`1.21 MB`** persistent pad.

---

## 2. Continuous Mode & Cross-Model Portability (MI100 32 GB)

Evaluated on **10 strictly unseen fictional people (`50` free-text episodic facts / `100` QAs + live supersession)** using Sinter's isotropic **`SinterDualCodec v1`** (`bge-large-en-v1.5` top-8 layers + InfoNCE + Wang-Isola uniformity regularization, `offdiag_cos` `0.498 → 0.112`), `PersistentMoEWeightPad`, Adaptive Margin Gating, and `UnifiedStateSnapshotEngine` (**zero per-model bridge training**).

### A. Single Portable Lived Pad Mounted Cold on Two Architectures

| Model / Condition | Per-Host Setup | Route Top-1 | Yes/No | Open-Ended | **Total** | % of Oracle | Supersession |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `Ministral-3-3B` — **OFF** *(baseline)* | — | — | `6/26` | `12/74` | `18/100` | `19.8%` | — |
| `Ministral-3-3B` — **Continuous Sinter** | **`2.33 s`** (`47.6 ms/mem`, `0` train) | `92/100` | **`23/26`** (`100%` Oracle) | **`63/74`** | **`86/100`** | **`94.5%`** | **`4/4` (`100%`)** |
| `Ministral-3-3B` — **ORACLE** *(fact in system prompt)* | — | — | `23/26` | `68/74` | `91/100` | `100.0%` | — |
| `Llama-3.2-3B` — **Continuous Sinter** | **`3.04 s`** (`62.1 ms/mem`, `0` train) | `92/100` | **`24/26`** (`100%` Oracle) | **`59/74`** | **`83/100`** | **`93.3%`** | `3/4` |
| `Llama-3.2-3B` — **ORACLE** *(fact in system prompt)* | — | — | `24/26` | `65/74` | `89/100` | `100.0%` | — |

### B. Live Multi-Turn Graduation, 30-Turn Fade/Reheat, Hot-Swap & SHA-256 Rollback

- **Gradual Turn Graduation + Cross-Model Reheat:** Turn 1 (`"staging Redis cluster password codename is SILVER-PINE"`) on `Llama-3.2-3B` graduated smoothly into `M_theta` on Turn 3, faded over 30 simulated turns (`heat 0.85 → 0.250`), was recalled verbatim after hot-swapping to `Ministral-3-3B` (**`0.21 s` mount** → `"It's **SILVER-PINE**."`), and immediately reheated (`0.250 → 0.451`).
- **Cross-Model Supersession:** `"Kira Novak is allergic to peanuts"` superseded on `Llama-3.2-3B` → `"Yes, Kira Novak is allergic to shellfish."` on `Ministral-3-3B`.
- **SHA-256 Poison & Rollback:** Poisoned `"port 8742 → 9999"`, rolled back to verified snapshot `v2` → `"Project Aurora's telemetry gateway runs on **port 8742**."`
- **Compact Storage Footprint (384D, 50 distinct memories + 50 autosaves):** Single snapshot = **`0.72 MB`**; full ring-buffered store (`keep_auto=4`) = **`2.89 MB` total**.

---

## 3. Multi-Architecture Verification & Decode Throughput

### A. `sinter-verify` 7-Test State-Snapshot Battery & Live Decode Speed (RX 7900 XT, PyTorch/HF Eager)

| Model | Architecture / Delimiters | `sinter-verify` (`T0..T6`) | Snapshot Capture | Decode `tok/s` (OFF → 1 Snap) | Idle Max Logit Diff |
| --- | --- | :---: | ---: | ---: | ---: |
| **Ministral-3-3B-Instruct** | 26L Mistral3 (`mistral`) | `6/7` *(missed `T2` 4-tag stack)* | `32.6 ms` | `27.6 → 23.7` | **`0.000000`** |
| **Llama-3.2-3B-Instruct** | 28L GQA (`llama`) | `5/7` *(passed `T0,T3,T4,T5,T6`)* | `35.5 ms` | **`33.5 → 33.6`** (`~0%`) | **`0.000000`** |
| **Gemma-4-E2B-it** | 35L SWA + KV-Shared + PLE (`gemma`) | `5/7` *(passed `T0,T1,T3,T4,T6`)* | `65.5 ms` | **`15.4 → 16.4`** (`~0%`) | **`0.000000`** |

*(Note: `NVIDIA-Nemotron-Nano-9B-v2` BF16 requires >20 GB VRAM during full-state capture on a 20 GB card; see the 5-architecture 1-layer calibration table below for its verified MI100 32 GB results.)*

### B. 5-Architecture 1-Layer Compiled Sinter Calibration & Full-Graph Serving (MI100 32 GB)

| Model Family | Topology | Auto-Selected Layer | Val Loss Drop | Fluency Blowup | Live Result | `.sinter.bin` |
| --- | --- | --- | ---: | ---: | --- | ---: |
| **Qwen4-35B-A3B** | 40L GDN+QSA MoE (vLLM HIP graphs) | `L19/40 (47.5%)` | `-5.2` nats *(12L)* | `0.00` | `0/24` raw leaks; **`61.00 → 61.27 tok/s`** (`4` banks) | — |
| **Llama-3.2-3B-Instruct** | 28L dense GQA | `L18/28 (66.7%)` | `-52.4%` | `0.00` | `SC2-31 3/3`, `FACT-CAT 3/3`, `0.000000` leak | `132.3 KiB` |
| **Gemma-4-E2B-it** | 35L SWA + KV-shared + PLE + QK-norm | `L14/35 (41.2%)` | `-83.3%` | `0.00` | `SC2-31 3/3 (100%)`, `0.000000` leak | `44.3 KiB` |
| **Ministral-3-3B-BF16** | 26L Mistral3 multimodal | `L04/26 (16.0%)` | `-55.5%` | `0.00` | `SC2-31 3/3 (100%)`, `0.000000` leak | `88.3 KiB` |
| **NVIDIA-Nemotron-Nano-9B-v2** | 56L Mamba-2 + 4-Attention hybrid | `L30/56 (54.5%)` | `-77.8%` | `0.00` | Recalled `"Mochi"` (`2/3`) & `"#!/usr"`, `0.000000` leak | `99.3 KiB` |

---

## 4. Gate Precision, 10,000-Memory Scaling & C99 Parity

- **MIL `window_max` Relevance Gate (Qwen4-35B, `31.3 µs`):** `96.4%` TPR (`27/28`), `3.6%` near-miss FPR (`1/28`), `0.0%` unrelated FPR (`0/12`), `0.6%` cross-lesson FPR (`1/168`), **`0/28` greedy near-miss false fires**.
- **2-Stage Auto-Mint (`LessonAdmissionHead`, `333 µs`):** `46/46 (100.0%)` held-out 3-class accuracy (`16/16` durable, `0/30` false triggers). `LessonWriterHead` (`1.67 ms` 0-shot): `-3.323` val loss drop (`-6.008` after 6-step polish).
- **Sub-Linear IVF-MIPS Scaling (CPU single-thread, `D = 2048`):**

| Library Size `N` | Brute-Force | `exact_prune` (100% exact) | `nprobe=8` (`100%` recall) | Active Decode Rows |
| ---: | ---: | ---: | ---: | ---: |
| `10` | `0.122 ms` | `0.115 ms` | `0.105 ms` | `80 → ≤32` |
| `100` | `0.194 ms` | `0.187 ms` | `0.186 ms` | `800 → ≤32` |
| `1,000` | `2.311 ms` | `0.877 ms` (`80.6%` pruned) | `0.752 ms` | `8,000 → ≤32` |
| `10,000` | `20.505 ms` | `8.279 ms` (`83.2%` pruned) | **`1.516 ms` (`11.5×`)** | **`80,000 → ≤32`** |

- **Zero-Python C99 Header ([`c/sinter_ggml.h`](../c/sinter_ggml.h), `gcc -O2 -Wall -Wextra -Werror -std=c99`):** Max diff vs PyTorch: gate probs `1.19e-7`, Bus AGC `0.00e+00` (bit-exact), JIT Löwdin `2.38e-7`, online LSE merge `2.38e-7`, idle merge `memcmp == 0` (bit-exact).

---

## 5. Honest Limitations & What Still Bottlenecks

1. **Retrieval quality bounds zero-training paraphrase & multi-hop recall:** On `zsRE` and `LoCoMo`, the lightweight 22M `all-MiniLM-L6-v2` CPU embedder is fast (`~8–24 ms`) and zero-GPU, but misses ~50% of tough `zsRE` rephrases and ~70% of raw-turn `LoCoMo` multi-hop evidence. Using a stronger isotropic encoder (like our `SinterDualCodec v1` on `bge-large`, which hit `92/100` Top-1 routing and `94.5%` of Oracle) closes most of that gap.
2. **Pure mid-layer KV vectors drift on arbitrary proper nouns:** Compressing arbitrary unseen strings purely into a small fixed-slot continuous vector preserves event templates/habits well (`3/3` behavior compliance) but drifts on rare identifiers (`Mochi → Mittens`, `pollen → peanuts`). That's why Sinter uses **Dual-Mode exact recall** (1-layer mode) or **all-layer `UnifiedStateSnapshotEngine`** (zero-training mode) for verbatim facts.
3. **Small 2B–3B models struggle on 4-way simultaneous rule stacking (`T2`):** On `sinter-verify`, 3B models pass single-rule, long-skill (`T4`), clean-branch isolation (`T3`), and override (`T6`), while reliably dropping 1 of 4 simultaneous unrelated format tags (`T2`).
4. **Hosted APIs cannot inject KV/SSM tensors:** Cloud backends behind `sinter serve` use the exact same SQLite/vault/Persona Core logic locally on CPU, delivering active hits via `cache_safe` tail injection rather than internal attention KV tensors.

---

## 6. Reproducing the Public Benchmarks

```bash
# 1. Fetch official public datasets
mkdir -p ./bench_data
curl -fsSL https://raw.githubusercontent.com/snap-research/locomo/main/data/locomo10.json -o ./bench_data/locomo10.json
curl -fsSL https://rome.baulab.info/data/dsets/zsre_mend_eval.json -o ./bench_data/zsre_mend_eval.json
curl -fsSL https://rome.baulab.info/data/dsets/counterfact.json -o ./bench_data/counterfact.json

# 2. Run the full suite (CUDA or ROCm)
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 python3 benchmarks/run_public_benchmarks.py \
  --data-dir ./bench_data \
  --models /path/to/Llama-3.2-3B-Instruct /path/to/Ministral-3-3B-Instruct-2512-BF16 \
  --verify-models /path/to/Llama-3.2-3B-Instruct /path/to/Ministral-3-3B-Instruct-2512-BF16 /path/to/gemma-4-E2B-it \
  --embed-model sentence-transformers/all-MiniLM-L6-v2 \
  --zsre-n 200 --counterfact-n 200 --locomo-convs 2 \
  --out-json ./bench_data/results.json
```
