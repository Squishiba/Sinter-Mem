# Sinter Benchmarks & Empirical Verification

All numbers on this page were measured directly on local consumer/workstation AMD ROCm hardware (**RX 7900 XT 20 GB** and **MI100 32 GB**) and single-thread CPU — **zero synthetic claims, zero cherry-picking**, with exact reproduction commands included below.

---

## 1. Public Benchmarks (Zero Training / Zero Gradients)

Evaluated with [`benchmarks/run_public_benchmarks.py`](../benchmarks/run_public_benchmarks.py) on an **AMD Radeon RX 7900 XT (20 GB)** using Sinter's shipped **`UnifiedStateSnapshotEngine`** (all-layer clean-branch KV snapshots, zero fine-tuning) and default 22M-param **`all-MiniLM-L6-v2`** CPU router (`OMP_NUM_THREADS=2`).

### A. Official `CounterFact` (`N = 200` Simultaneous Counterfactual Edits)

Every model mounted all 200 counterfactual edits simultaneously via load-time snapshot capture (**~7.5–8.2 s total, `0` gradients**) and routed 100% through Sinter's shipped `SemanticSidecarRouter` (with sibling-free `entity_subject` scoping). Reports both canonical ROME/MEMIT **Logit Preference Score** ($P(\text{new}) > P(\text{old})$) and **Greedy Generation Exact Match**, plus **hard same-relation Neighborhood Locality** (same relation prompt, different subject entity).

| Model | Warmup (`N=200`) | Efficacy OFF → **Sinter** (Logit) | Efficacy **Greedy EM** | Paraphrase OFF → **Sinter** (Logit) | Paraphrase **Greedy EM** | Neighborhood Specificity | Neighborhood Exact Preserve (`OFF == ON`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Ministral-3-3B-Instruct** | `8.21 s` (`41.0 ms/edit`) | `19.5%` → **`89.0%`** | **`90.5%`** | `21.5%` → **`86.0%`** | **`76.5%`** | **`99.5%`** | **`99.5%`** |
| **Llama-3.2-3B-Instruct** | `7.45 s` (`37.2 ms/edit`) | `14.5%` → **`87.5%`** | **`88.0%`** | `19.5%` → **`80.5%`** | **`73.5%`** | **`99.5%`** | **`99.5%`** |

### B. Official `zsRE` (`N = 200` Simultaneous Unique-Subject Edits, `zsre_mend_eval.json`)

All 200 unique-subject edits loaded simultaneously with zero training (standard multi-edit MEMIT protocol deduplicating subjects so simultaneous edits never inject mutually contradictory answers for the same entity). Locality is evaluated on unrelated NaturalQuestions prompts, measuring both exact output preservation (`OFF == ON`) and bit-exact idle logit drift.

| Model | Warmup (`N=200`) | Avg CPU Route | Top-1 Route (`src` / `reph`) | Efficacy OFF → **Sinter** (Oracle) | Paraphrase OFF → **Sinter** (Oracle) | Locality Exact Preserve (FPR) | Idle Max Logit Diff |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Llama-3.2-3B-Instruct** | `8.96 s` (`44.8 ms/edit`) | `22.7 ms` | **`100.0%` / `100.0%`** | `3.5%` → **`89.5%`** (`89.5%`) | `3.5%` → **`82.5%`** (`82.5%`) | **`100.0%`** (`0.0%`) | **`0.000000`** |
| **Ministral-3-3B-Instruct** | `8.60 s` (`43.0 ms/edit`) | `24.9 ms` | **`100.0%` / `100.0%`** | `6.5%` → **`71.0%`** (`71.0%`) | `4.5%` → **`67.5%`** (`67.5%`) | **`100.0%`** (`0.0%`) | **`0.000000`** |

*Note on `zsRE`:* Sinter matched **100.0% of the Gold-Oracle ceiling** on both exact (`src`) and unseen `rephrase` queries across both models (`100.0%` Top-1 routing, `0.0%` locality FPR, `0.000000` idle logit diff). Remaining exact-match misses come from the base 3B model refusing or hedging counterfactual updates (identical even under Gold Oracle).

### C. Official `LoCoMo` Multi-Session Free-Text Personal Memory (`locomo10.json`)

Evaluated across **2 full multi-session conversations (`38` sessions, `787` verbatim turns / `402` 2-turn exchange pairs, `233` answerable episodic QAs)** ingested directly into Sinter's compact **1-slot FP16 Continuous Pad** (sentence-level `sub_key_vecs` + stemmed BM25/Dense RRF + `UnifiedStateSnapshotEngine`, Top-3 clean-branch snapshots, **zero LLM fine-tuning & zero LLM write-time summarization**).

| Model / Retrieval Stack | Warmup | Pad Size on Disk | Top-3 Evidence Recall | Overall F1 OFF → **Sinter** (Oracle) | Single-Hop F1 OFF → **Sinter** (Oracle) | Multi-Hop F1 OFF → **Sinter** | Temporal F1 OFF → **Sinter** | Open-Domain F1 OFF → **Sinter** |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Ministral-3-3B** · Stock `MiniLM-L6` *(22M, 1-turn)* | `51.22 s` | **`1.90 MB`** | **`57.1%`** | `9.8%` → **`25.4%`** (`41.1%`) | `10.7%` → **`33.1%`** (`54.8%`) | `10.7%` → **`21.0%`** | `5.6%` → **`16.4%`** | `19.6%` → `15.6%` |
| **Llama-3.2-3B** · Stock `MiniLM-L6` *(22M, 1-turn)* | `57.97 s` | **`1.90 MB`** | **`57.1%`** | `2.0%` → **`22.1%`** (`32.4%`) | `3.2%` → **`31.2%`** (`46.2%`) | `1.4%` → **`17.7%`** | `0.6%` → **`9.6%`** | `1.0%` → **`17.0%`** |
| **Ministral-3-3B** · Sinter 44M Stack *(22M+22M, 2-turn)* | `35.10 s` | **`1.72 MB`** | **`78.8%`** | `9.8%` → **`31.1%`** (`41.0%`, **`75.8%`** Oracle) | `10.7%` → **`43.7%`** (`55.7%`) | `10.7%` → **`28.0%`** | `5.6%` → **`12.7%`** | `19.6%` → `19.3%` |
| **Llama-3.2-3B** · Sinter 44M Stack *(22M+22M, 2-turn)* | `38.71 s` | **`1.72 MB`** | **`78.8%`** | `2.0%` → **`27.6%`** (`32.2%`, **`85.6%`** Oracle) | `3.2%` → **`41.8%`** (`48.1%`) | `1.4%` → **`21.6%`** | `0.6%` → **`8.4%`** | `1.0%` → **`16.3%`** |

*Note on `LoCoMo`:* Both rows ingest **100% verbatim dialogue** with zero offline LLM summarization or entity-graph extraction. The **Sinter 44M Stack** pairs our conversational hard-negative-trained `SinterMemEmbedder-22M` + `SinterReranker-22M` (trained strictly on non-LoCoMo datasets: `Synthetic-Persona-Chat`, `HotpotQA`, `MuSiQue`, `SQuAD v2`, `DialogSum`, `CoQA`; `~75 ms/query` total on 2 CPU threads, `0/50` idle FPR) over 2-turn exchange pairs matching `ContinuousSinterSession` graduation — reaching **`78.8%` Top-3 evidence recall** and **`75.8–85.6%` of Gold-Evidence Oracle F1** (`13.8×` over OFF on Llama-3.2) inside a **`1.72 MB`** persistent pad.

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

1. **Verbatim raw-turn `LoCoMo` without LLM summarization still faces indirect-date & multi-hop limits:** With stock 22M `all-MiniLM-L6-v2` + sentence `sub_key_vecs` + stemmed BM25/RRF, Sinter hits `57.1%` Top-3 recall (`61.7–68.1%` of Oracle F1) out of the box; adding our 44M conversational retrieval stack (`SinterMemEmbedder-22M + SinterReranker-22M`, `~75 ms` CPU) lifts that to **`78.8%` Top-3 recall (`75.8–85.6%` of Oracle F1)** with zero LLM summarization. Remaining misses are mostly relative-date arithmetic (*"last week"* vs. a session header) and split multi-turn answers.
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
