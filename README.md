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

### 1. Install

```bash
git clone https://github.com/Squishiba/Sinter-Mem.git
cd Sinter-Mem
pip install -e .
```

> Works on **CUDA**, **ROCm**, **Apple Silicon (MPS)**, and **CPU**. No forked inference engine required.

### 2. Try the Visual Console & Memory Manager (No GPU Required)

Sinter ships with a zero-dependency browser app featuring a guided walkthrough, side-by-side **Memory OFF vs. ON** tester, and a visual **Memory DB** manager (with **Simple** and **Advanced** modes):

```bash
# Explore the interactive demo & walkthrough offline:
python3 demo/server.py --mock --port 8765

# Or open straight onto the Memory Manager backed by a local SQLite database:
sinter-ui --db sinter.db --port 8765
```

Open `http://127.0.0.1:8765` in your browser to add, edit, pin, organize by project, archive, or restore memories with one click.

### 3. Drop-In OpenAI Proxy (Works with vLLM, Ollama, SGLang, `llama-server`)

Point any existing chat UI or agent at Sinter's built-in proxy so it automatically routes memories from the same `sinter.db` file:

```bash
sinter-proxy --upstream http://127.0.0.1:8000 --db sinter.db --port 8090
```

Send requests to `http://127.0.0.1:8090/v1/chat/completions` (streaming supported). Pass an optional `X-Sinter-Project: my-repo` header to isolate memories per project.

### 4. Attach Directly to PyTorch / HuggingFace (5 Lines)

```python
import sinter

# 1) One-time automatic setup: picks the best layer and strength for your model
cal = sinter.calibrate_hf_model(model, tokenizer)

# 2) Attach your memory bundle to the frozen model
engine = sinter.SinterEngine.from_bundle("model.ball.pt")
with sinter.attach_hf_model(model, engine, layer_id=cal.best_layer_id):
    out = model.generate(**inputs, max_new_tokens=128)

# 3) Optional: export a portable binary for llama.cpp / C99
engine.export_sinter_bin("model.sinter.bin")
```

Run the self-contained zero-download demo to see it work immediately on CPU:

```bash
python3 examples/01_quickstart_pytorch.py
```

### 5. Use with `llama.cpp` / C99 (Zero Python)

Export any memory bundle with `engine.export_sinter_bin("model.sinter.bin")` and drop the single header [`c/sinter_ggml.h`](c/sinter_ggml.h) into your C/C++ runtime. See [`docs/llamacpp_integration.md`](docs/llamacpp_integration.md) and [`examples/03_c99_llamacpp_bridge.c`](examples/03_c99_llamacpp_bridge.c).

---

## How It Works (Plain English)

1. **Two kinds of memory, handled the right way:**
   * **Standing habits & coding style** (like *"always start Bash scripts with `set -euo pipefail`"* or *"double-check pinouts against the datasheet"*) are turned into tiny memory entries injected directly into a single middle attention layer — costing **`0` prompt tokens** even when active.
   * **Exact facts** (IP addresses, ports, names, IDs) shouldn't be fuzzily compressed, because neural compression can give a model a *"tip-of-the-tongue"* near-miss (like recalling `443` instead of `9443`). Sinter automatically keeps exact facts verbatim and only reveals them on the specific turns that ask for them — costing **`0` tokens** on every other turn.

2. **Per-memory automatic gate (`0` bleed on unrelated turns):**
   Before the model responds, Sinter reads the prompt's internal representation and scores each memory independently in microseconds. Unrelated memories are completely switched off — not "turned down," literally skipped — so unrelated chats stay **bit-for-bit identical** to the untouched model.

3. **Instant edits, pushback, and safe scaling:**
   * **No retraining or background "dreaming":** Adding, editing, or deleting a memory takes milliseconds and never disturbs other memories.
   * **Self-healing pushback:** If a memory fires at the wrong time, giving it pushback tightens *only* that memory's trigger (and auto-quarantines repeat offenders unless pinned).
   * **Projects & Smart Fade:** Group memories by project so work rules don't leak across repos. Unused memories can gently fade and auto-archive based on *active turns in that project* — pausing automatically whenever you take a break, with one-click undo anytime.
   * **Clean storage:** Human-readable metadata, history, and projects live in a portable `sinter.db` (SQLite) or plain `lessons.jsonl` rulebook, while compiled model weights stay in lightweight sidecar files (`.ball.pt` / `.sinter.bin`).

4. **Automatic calibration for any model:**
   Different model families store representations at very different scales and depths. Sinter's one-time `calibrate_hf_model()` probes a handful of candidate layers and automatically picks the sweet spot — no hand-tuning required.

---

## Verified Across 5 Model Families

Tested on live hardware with automatic calibration (zero fluency blowups across all 5 architectures and `0.000000` leak on unrelated prompts):

| Model Family | Auto-Selected Layer | Live Result | Exported Size |
| --- | --- | --- | ---: |
| **Qwen4-35B-A3B** *(MoE, vLLM)* | Layer 19 / 40 | `0/24` leaks; **`~0%` decode slowdown** (`61.00 → 61.27 tok/s`) | — |
| **Llama-3.2-3B-Instruct** *(HF)* | Layer 18 / 28 | `3/3` coding rule + `3/3` fact recall, `0.000000` leak | `132 KiB` |
| **Gemma-4-E2B-it** *(HF)* | Layer 14 / 35 | `3/3` coding rule (`100%`), `0.000000` leak | `44 KiB` |
| **Ministral-3-3B** *(HF)* | Layer 4 / 26 | `3/3` coding rule (`100%`), `0.000000` leak | `88 KiB` |
| **Nemotron-Nano-9B-v2** *(Mamba-2 Hybrid, HF)* | Layer 30 / 56 | Recalled rules & facts inside reasoning trace, `0.000000` leak | `99 KiB` |

* **Scales cleanly:** Sub-linear lookup stays **`~1.5 ms` at 10,000 memories** on CPU (`100%` recall) while capping active attention memory at a fixed tiny slot (`<= 32` rows).
* **Cross-language verified:** The C99 header [`c/sinter_ggml.h`](c/sinter_ggml.h) matches PyTorch to within `3e-7` across all math operations.

---

## Running Tests & Examples

```bash
# Run all 14 CPU + C99 test suites (no GPU required)
for t in tests/test_*.py; do
  CUDA_VISIBLE_DEVICES="" HIP_VISIBLE_DEVICES="" ROCR_VISIBLE_DEVICES="" python3 "$t" || exit 1
done

# Calibrate any HuggingFace model
python3 examples/02_calibrate_hf_model.py --model <hf_model_id_or_path> --out calibration.json

# Compile and run the C99 llama.cpp bridge example
gcc -O2 -Wall -Wextra -Werror -std=c99 -Ic examples/03_c99_llamacpp_bridge.c -lm -o /tmp/sinter_bridge
```

---

## Deep Dive & Docs

Want the exact attention-merge math, layer-depth sweep charts, 10,000-memory scaling benchmarks, and full module reference?

* [**Technical Overview & Benchmarks**](SINTER_OVERVIEW.md) — full architecture, exact equations, and multi-model study.
* [**`llama.cpp` Integration Guide**](docs/llamacpp_integration.md) — step-by-step C99/C++ wiring with `c/sinter_ggml.h`.
* [**Changelog**](CHANGELOG.md) & [**Contributing**](CONTRIBUTING.md)
* Licensed under **Apache-2.0** ([`LICENSE`](LICENSE)).
