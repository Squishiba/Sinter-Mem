# Sinter — Instant, Context-Free Memory for LLMs

![Sinter Showcase](demo/sinter_showcase.webp)

**Sinter** gives any frozen LLM persistent, hot-swappable memories and standing rules — **without stuffing your system prompt, without fine-tuning, and without slowing down generation.**

When a memory isn't relevant to your current message, Sinter turns it completely off (`0` extra tokens, bit-for-bit identical output). When it *is* relevant, Sinter activates only the memories that apply — in microseconds.

---

## How Sinter Is Different

Most LLM memory tools force an awkward trade-off: either keep stuffing more text into your prompt every turn, or stop everything to retrain the model. Sinter takes a different path.

| Approach | Extra Prompt Tokens | Learns Immediately? | Interference on Unrelated Chats | Keeps Exact Facts? |
| --- | --- | --- | --- | --- |
| **System Prompts** | Grows forever on every turn | Yes | High (rules bleed everywhere) | Yes |
| **RAG / Memory Plugins** | Adds retrieved text every turn | Yes | Medium (noisy chunks) | Usually |
| **LoRA / Fine-Tuning** | `0` tokens | **No** (slow offline training) | High (catastrophic forgetting) | Unreliable |
| **Sinter** | **`0` tokens** for habits; on-demand only for exact facts | **Yes** (instant, no retraining) | **Zero** (`0.000000` leak when gated off) | **Yes** (verbatim recall) |

---

## Getting Started

> **Want step-by-step walkthroughs or hard benchmark numbers?** See the [**User Guide**](docs/user_guide.md) and [**Benchmarks (`CounterFact`, `zsRE`, `LoCoMo`, 5-Arch Silicon & Scaling)**](docs/benchmarks.md).

### 1. Install

```bash
git clone https://github.com/Squishiba/Sinter-Mem.git
cd Sinter-Mem
pip install -e .
```

> Works on **CUDA**, **ROCm**, **Apple Silicon (MPS)**, and **CPU**. No forked inference engine required.

### 2. Try the Visual Console & Memory Manager (No GPU Required)

Sinter ships with a zero-dependency **Windows 98 Classic** browser app featuring a guided walkthrough, side-by-side **Memory OFF vs. ON** tester, and a calm **Memory DB** manager (with **Simple** and **Advanced** modes, project tags, `SKILL.md` import/export, two-way `Fire Less` / `Fire More` self-tuning, and per-model memory scoping):

```bash
# Explore the interactive demo & walkthrough offline:
python3 demo/server.py --mock --port 8765

# Or open straight onto the Memory Manager backed by a local SQLite database:
sinter-ui --db sinter.db --port 8765
```

Open `http://127.0.0.1:8765` in your browser to add, edit, pin, organize by project or model, tune firing sensitivity, archive, or restore memories with one click.

### 3. Verify Any Local Model in Under a Minute (`sinter-verify`)

Before trusting Sinter on a new model you just downloaded (Transformers, Sliding-Window/KV-Shared models like Gemma 4, or Mamba-2 hybrids like Nemotron), run the built-in compatibility suite:

```bash
# 4-test quick check (~5–20 seconds on GPU)
sinter-verify --model <hf_model_id_or_path> --quick

# Full 7-test stress suite (long-context needle, 4-memory stacking, clean-branch
# multi-turn isolation, 215-token SKILL.md, Unicode/JSON, and user overrides)
sinter-verify --model <hf_model_id_or_path> --out report.json
```

### 4. One Unified Gateway for Every Harness & Model (`sinter serve` + `sinter mcp`)

Instead of running separate proxies per backend, start **one** Sinter Gateway on **one** port (`:8770`) that hosts the Win98 UI, all your local servers (vLLM / `llama-server` / Ollama), and all your hosted APIs (Anthropic / OpenAI / OpenRouter / Gemini) behind a single shared database or encrypted multi-user vault:

```bash
# 1. Guided setup (explicitly asks permission before scanning ports or wiring OpenCode,
#    Antigravity, Claude Code, Codex, or Continue; always saves .bak backups; zero duplicate models!)
sinter setup

# 2. Start ONE unified gateway (Win98 UI at / + OpenAI /v1 + Responses + Anthropic /v1/messages)
sinter serve --config sinter.toml

# 3. Universal shell routing for ANY CLI harness or SDK (zero config edits):
eval "$(sinter env)"         # routes every CLI/SDK in this shell transparently
sinter wrap claude           # or wrap one command with auto git-repo project scoping

# Or print manual copy-paste snippets for any harness:
sinter connect antigravity   # or: opencode | claude-code | codex | continue | openwebui | cursor | mcp
```

- **Zero mode fissure:** Local backends with compiled Sinter KV/SSM artifacts automatically get **0-token KV/SSM injection**; uncompiled local models and hosted APIs automatically get the **local CPU semantic gate** (`all-MiniLM-L6-v2`, ~5–12 ms/turn, zero GPU) + **cache-safe tail injection** (Pinned rules in the stable system prefix, dynamic memories in `<sinter_memory>` on the latest user turn so provider prompt caches stay hot, and **0 tokens on idle turns**).
- **Header-free project & backend routing:** Harnesses that can't set custom HTTP headers can scope directly in the URL — e.g. `http://127.0.0.1:8770/p/my-repo/v1` or `http://127.0.0.1:8770/b/anthropic`.
- **OAuth / locked harnesses (`sinter-mcp`):** For clients where you can't override `baseURL` (Claude Desktop, Antigravity, etc.), run `sinter mcp --db sinter.db` (or `--vault-dir ./vaults`) to expose the exact same vault and semantic gate over stdio MCP (`sinter_recall`, `sinter_remember`, `sinter_tune`, `sinter_forget`, `sinter_list`).
- **Multi-user encrypted vaults:** Create per-user AES-256-GCM vaults with `sinter-vault --vault-dir ./vaults create-user alice` and set `vault_dir = "./vaults"` in `sinter.toml` — both the Win98 UI and every proxy/MCP route enforce strict per-user isolation (`X-Sinter-Token` or `Authorization: Bearer <token>`, never leaking vault tokens to upstream APIs).

### 5. Attach Directly to PyTorch / HuggingFace

**Zero-gradient Unified State-Snapshot** (works on quantized & hybrid Attention/Mamba-2 models with zero training, invisible ~1–3s load-time warmup):

```python
import sinter

store = sinter.SQLiteLessonStore("sinter.db")
warmup = sinter.InvisibleWarmupManager(store, cache_dir=".sinter_cache")

# Starts serving immediately; captures KV + SSM snapshots in the background on load
warmup.attach_model(model, tokenizer, model_id="my-model")

# Ephemerally inject 1..K active snapshots onto a clean branch of any prefix cache
engine = sinter.UnifiedStateSnapshotEngine()
branch_cache = engine.stack_onto_cache(base_cache, active_snaps, model)
```

Or use **1-layer compiled Sinter** (ultra-compact `~32–132 KiB` per memory, exportable to `llama.cpp` / C99):

```python
import sinter

cal = sinter.calibrate_hf_model(model, tokenizer)
engine = sinter.SinterEngine.from_bundle("model.ball.pt")
with sinter.attach_hf_model(model, engine, layer_id=cal.best_layer_id):
    out = model.generate(**inputs, max_new_tokens=128)

engine.export_sinter_bin("model.sinter.bin")
```

Run the zero-download CPU examples to see both modes work immediately:

```bash
# Zero-gradient Unified State-Snapshot + Invisible Auto-Warmup walkthrough (~1s, CPU)
python3 examples/04_state_snapshot_warmup.py

# 1-layer Sinter + Dual-Mode + .sinter.bin export walkthrough (~1s, CPU)
python3 examples/01_quickstart_pytorch.py
```

### 6. Use with `llama.cpp` / C99 (Zero Python)

Export any memory bundle with `engine.export_sinter_bin("model.sinter.bin")` and drop the single header [`c/sinter_ggml.h`](c/sinter_ggml.h) into your C/C++ runtime. See [`docs/llamacpp_integration.md`](docs/llamacpp_integration.md) and [`examples/03_c99_llamacpp_bridge.c`](examples/03_c99_llamacpp_bridge.c).

---

## How It Works (Plain English)

1. **Three kinds of memory, handled the right way:**
   * **Standing habits & coding style** (like *"always start Bash scripts with `set -euo pipefail`"* or *"double-check pinouts against the datasheet"*) are injected directly into a single middle attention layer — costing **`0` prompt tokens** even when active.
   * **Exact facts** (IP addresses, ports, names, IDs) are kept verbatim and only revealed on the specific turns that ask for them — costing **`0` tokens** on every other turn.
   * **Agent skills (`SKILL.md` playbooks)** are routed on-demand by the exact same fast gate (with `Strict / Balanced / Lenient` presets, multi-turn stickiness so a skill doesn't vanish mid-task, and a Top-`K` cap so you never dump a 50-skill catalog into context) — costing **`0` tokens** on idle turns and actually beating full-catalog prompt stuffing on multi-flag compliance (`15/15` vs `12/15`).

2. **Per-memory automatic gate (`0` bleed on unrelated turns):**
   Before the model responds, Sinter reads the prompt's internal representation and scores each memory or skill independently in microseconds. Unrelated items are completely switched off — not "turned down," literally skipped — so unrelated chats stay **bit-for-bit identical** to the untouched model.

3. **Instant edits, two-way self-tuning, and safe scaling:**
   * **No retraining or background "dreaming":** Adding, editing, or deleting a memory takes milliseconds and never disturbs other memories.
   * **Two-way self-tuning (`Fire Less` / `Fire More`):** Tell Sinter when any memory or skill fired too often or missed a turn — it nudges *only* that item's trigger in milliseconds with zero drift on sibling memories.
   * **Projects & Smart Fade:** Group memories by project so work rules don't leak across repos. Unused memories can gently fade and auto-archive based on *active turns in that project* — pausing automatically whenever you take a break, with one-click undo anytime.
   * **Clean storage:** Human-readable metadata, skills, history, and projects live in a portable `sinter.db` (SQLite) or plain `lessons.jsonl` / `SKILL.md` files, while compiled model weights stay in lightweight sidecar files (`.ball.pt` / `.sinter.bin`).

4. **Zero-gradient Unified State-Snapshot & Model-Scoped Memories:**
   * **Invisible load-time warmup (`InvisibleWarmupManager`):** Plain text in `sinter.db` / `SKILL.md` is always the universal source of truth. When you load a new model (including quantized models or Mamba-2 hybrids), Sinter fingerprints it and captures native Attention `KV` + Mamba-2 `SSM` state snapshots in a single background forward pass (~30–400 ms per memory, `0` gradients) — caching them by `(model_fingerprint, content_hash)` so subsequent loads are instant.
   * **Clean-branch turn-boundary injection:** Active snapshots are stacked into a single continuous system block on an ephemeral branch at the current turn boundary, preserving frozen long-context prefix caches (even past `SWA=512` sliding windows!) with **`0` multi-turn bleed**.
   * **Model-scoped memories:** Mark any memory as **All Models** (default) or **This Model Only** (for model-specific quirks) — Sinter automatically isolates model-specific rules whenever you swap models.
   * **Multi-user encrypted vaults (optional):** Sharing one GPU server? Flip on `--vault-dir ./vaults` to give each person their own physically isolated `AES-256-GCM` + `scrypt` encrypted SQLite vault and encrypted snapshot cache unlocked via their personal Bearer API key (`0` plaintext bytes on disk, automatic idle key zeroization, plus optional read-only shared team rules).

5. **Experimental: Continuous Mode & Composable Persona Cores (off by default):**
   * **Gradual fading instead of abrupt compaction cliffs:** Toggle on per session/project via `!continuous on` (or `/continuous on`, MCP `/sinter:continuous` prompt, `sinter_continuous` tool, or the Win98 UI toggle) without changing models. Completed turns (including multi-step tool-call turns as atomic units) graduate smoothly into a compact, portable multi-timescale weight-pad (`PersistentMoEWeightPad`, ~25 KiB/bank, ring-buffered SHA-256 snapshots with instant rollback) and trim in cache-friendly stride batches (`recent_window=12, stride=6`) so upstream KV prefix caches stay hot.
   * **Composable Persona Cores:** Create, stack, weight, fork, or blend multiple named cores (`!continuous core new`, `core use coding:1.0 + homelab:0.7`, `core load/unload`, `core clone`, `core mix a + b -> c`, `@core` targeted writes). Works across local PyTorch/HF (`UnifiedStateSnapshotEngine` hot-swap in ~2–3s) as well as any OpenAI/Anthropic backend behind `sinter serve`.

---

## Verified Across 5 Model Families

Tested on live hardware across both **Zero-Gradient Unified State-Snapshot** (`0` gradients, `0.000000` idle leak, `0` multi-turn clean-branch leaks) and **1-Layer Auto-Calibrated Sinter**:

| Model Family | Architecture | Unified State-Snapshot (0 Gradients) | Frozen Long-Context + Turn-1 Needle | Long ~215-tok Skill / Unicode / Override |
| --- | --- | --- | --- | --- |
| **Ministral-3-3B** | Dense RoPE + `llama_4_scaling` | **`12/12`** + `4/4` 4-stack (`30 ms`/mem) | **`5/5`** (`T=771`, `0` re-prefill) | `5/5` / `4/4` / Obeyed |
| **Gemma-4-E2B-it** | `28` SWA=512 + `7` Full, KV-Shared | **`12/12`** + `4/4` 4-stack (`53 ms`/mem) | **`5/5`** at **`T=1,544`** (3× past SWA!) | `5/5` / `4/4` / Obeyed |
| **Nemotron-Nano-9B-v2** | **`24` Mamba-2 SSM + `4` NoPE Attn** | **`12/12`** + `4/4` 4-stack (`~390 ms`, `5.5×` SVD) | **`4/4`** (`T=819`), needle kept (`T=878`) | `5/5` / `4/4` / Obeyed |
| **Llama-3.2-3B-Instruct** | Dense RoPE | **`4/4`** single (`100%` Oracle parity) + `4/4` stack | `4/5` (`T=829`, needle kept) | `5/5` / `4/4` / Obeyed |
| **Qwen4-35B-A3B** *(vLLM)* | MoE + Gated DeltaNet (`L19` Sinter) | `0/24` leaks; **`~0%` decode slowdown** (`61.0 → 61.3 tok/s`) | — | `15/15` gated skill (`0` idle tok) |

* **Scales cleanly:** Sub-linear lookup stays **`~1.5 ms` at 10,000 memories** on CPU (`100%` recall) while capping active attention memory at a fixed tiny slot (`<= 32` rows).
* **Cross-language verified:** The C99 header [`c/sinter_ggml.h`](c/sinter_ggml.h) matches PyTorch to within `3e-7` across all math operations.

---

## Running Tests & Examples

```bash
# Run all 23 CPU + C99 test suites (no GPU required)
for t in tests/test_*.py; do
  CUDA_VISIBLE_DEVICES="" HIP_VISIBLE_DEVICES="" ROCR_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 python3 "$t" || exit 1
done

# Verify any local/HF model with the built-in 7-test compatibility suite
sinter-verify --model <hf_model_id_or_path> --quick

# Calibrate any HuggingFace model for 1-layer Sinter
python3 examples/02_calibrate_hf_model.py --model <hf_model_id_or_path> --out calibration.json

# Compile and run the C99 llama.cpp bridge example
gcc -O2 -Wall -Wextra -Werror -std=c99 -Ic examples/03_c99_llamacpp_bridge.c -lm -o /tmp/sinter_bridge
```

---

## Deep Dive & Docs

Want the exact attention-merge math, layer-depth sweep charts, 10,000-memory scaling benchmarks, and full module reference?

* [**Benchmarks & Empirical Results (`CounterFact`, `zsRE`, `LoCoMo`, 5-Arch Silicon, Scaling & C99)**](docs/benchmarks.md) — full measured numbers, honest caveats, and reproducible [`benchmarks/run_public_benchmarks.py`](benchmarks/run_public_benchmarks.py).
* [**User Guide & Real-World Walkthroughs**](docs/user_guide.md) — plain-English step-by-step recipes (`sinter-ui` + `sinter-proxy`, `SKILL.md` template, projects/models, `sinter-verify`, Python warmup).
* [**Technical Overview & Benchmarks**](SINTER_OVERVIEW.md) — full architecture, exact equations, and multi-model study.
* [**`llama.cpp` Integration Guide**](docs/llamacpp_integration.md) — step-by-step C99/C++ wiring with `c/sinter_ggml.h`.
* [**Changelog**](CHANGELOG.md) & [**Contributing**](CONTRIBUTING.md)
* Licensed under **Apache-2.0** ([`LICENSE`](LICENSE)).
