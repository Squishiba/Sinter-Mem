# Contributing to Sinter

Thanks for contributing to **Sinter** (`sinter-memory`)! Everything in this repo is designed to stay lightweight, model-agnostic, and verifiable on CPU.

## Repository Layout

- `universal_attn_memory/` — core Python package (re-exported via the thin `sinter/` alias).
  - `adapters/` — pure-PyTorch/HuggingFace (`hf_transformers.py`) and upstream `vLLM`/`SGLang` (`vllm_sglang.py`) adapters.
- `c/` — zero-dependency header-only C99/C++17 runtime (`sinter_ggml.h`) and cross-language test harness (`test_sinter_ggml.c`).
- `examples/` — runnable quickstarts for PyTorch/HF, `calibrate_hf_model`, and C99/`llama.cpp`.
- `demo/` — offline zero-dependency Glass-Box Memory Console (`server.py` + `index.html`).
- `tests/` — 11 CPU-only unit, parity, and scaling benchmark suites.

## Running All Tests (CPU-Only)

No GPU is required to run the full test suite or verify C99 cross-language parity:

```bash
for t in tests/test_*.py; do
  echo "=== $t ==="
  CUDA_VISIBLE_DEVICES="" HIP_VISIBLE_DEVICES="" ROCR_VISIBLE_DEVICES="" python3 "$t" || exit 1
done
```

### C99 Header Check

`tests/test_serving_agnostic.py` compiles and runs `c/test_sinter_ggml.c` automatically when `gcc` is available:

```bash
gcc -O2 -Wall -Wextra -Werror -std=c99 -Ic c/test_sinter_ggml.c -lm -o /tmp/test_sinter_ggml
```

### Offline Dual-Arch Triton Check

`tests/test_universal_attn_memory.py` compiles both Triton kernels offline for `gfx908` (Wave64) and `gfx1030` (Wave32) when Triton is installed, asserting `0` VGPR/SGPR spills and `0 B` scratch memory.

## Conventions

- Keep core modules **free of hard dependencies** on `transformers`, `vllm`, or `sglang`.
- Allocate persistent graph-captured buffers inside `with torch.inference_mode(False):`.
- Keep `c/sinter_ggml.h` strictly `-Wall -Wextra -Werror -std=c99` clean with zero external libraries.
- Avoid introducing absolute local paths or hard-coded private hosts in code, docs, or tests.
- Add `# SPDX-License-Identifier: Apache-2.0` to new source files and verify all 11 test suites pass before submitting a PR.
