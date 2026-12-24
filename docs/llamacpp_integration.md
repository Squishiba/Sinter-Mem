# Integrating Sinter into `llama.cpp` / `ggml` (Zero-Python C99)

Embed compiled `.sinter.bin` (`SNTR` v1) bundles directly inside `llama.cpp`, `ggml`, or any C/C++ inference engine using the single header [`c/sinter_ggml.h`](../c/sinter_ggml.h) — **zero Python, zero LAPACK, zero BLAS**.

---

## 1. Export a Portable `.sinter.bin` Bundle

Calibrate once on the target model family, then export solo K/V rows + gate rows into a flat CRC32-verified binary:

```python
import sinter

cal = sinter.calibrate_hf_model(model, tokenizer)
engine = sinter.SinterEngine.from_bundle("model.ball.pt")
engine.export_sinter_bin(
    "model.sinter.bin",
    model_hint="llama-3.2-3b-instruct",
    rope_mode="nope",
)
```

Format (`SNTR` v1, 64-byte header + IEEE CRC32):
- FP32 gate weights `[N, D_feat]`, biases `[N]`, thresholds `[N]`, and active log-gains `[N]`.
- FP16 solo K/V rows `[N, R, H_kv, D_k]` and `[N, R, H_kv, D_v]` (typically `44–135 KiB` total).

---

## 2. Hook Into `llama.cpp` at One Mid-Depth Layer `L`

Include [`c/sinter_ggml.h`](../c/sinter_ggml.h) (C99 / C++17 compatible) and run the 5-call sequence on `bundle.layer_id`:

```c
#include <math.h>
#include "sinter_ggml.h"

/* Load once at model startup (verifies magic, version, and IEEE CRC32). */
sinter_bundle_t bundle;
if (sinter_bundle_load("model.sinter.bin", &bundle) != 0) {
    /* handle error */
}

/* Pre-allocate fixed scratch buffers (reused across every turn & token). */
int sel_ids[SINTER_MAX_LOWDIN_K];
float sel_probs[SINTER_MAX_LOWDIN_K];
float k_act[4 * R * H_kv * D_k];
float v_act[4 * R * H_kv * D_v];
float rb_act[4 * R];

/* 1. On prefill at layer L: select up to max_active lessons (~30 us). */
int k_active = sinter_gate_select(&bundle, h_feat, /*max_active=*/4, sel_ids, sel_probs, NULL);

/* 2. Gather solo KV + JIT cyclic-Jacobi Lowdin ortho + Bus AGC into fixed slot. */
int active_rows = sinter_prepare_active_kv(
    &bundle, sel_ids, k_active,
    /*ortho_strength=*/0.8f, /*ortho_eps=*/1e-3f,
    /*headroom_scale=*/0.70710678f, /*agc_knee=*/1.0f,
    k_act, v_act, rb_act
);

/* 3. Option A — Online LSE merge (preferred when context LSE is available): */
if (active_rows > 0) {
    sinter_mem_attn_fp32(
        n_head, (int)bundle.num_kv_heads, (int)bundle.head_dim, (int)bundle.v_head_dim,
        active_rows, 1.0f / sqrtf((float)bundle.head_dim),
        q_cur, k_act, v_act, rb_act, o_mem, lse_mem
    );
    sinter_online_lse_merge_fp32(
        n_head, (int)bundle.v_head_dim,
        o_ctx, lse_ctx, o_mem, lse_mem, o_out
    );
}
/* Note: when active_rows == 0, lse_mem == -INFINITY and merge performs zero writes (bit-exact). */

/* 3. Option B — KV-prefix prepend (when using a stock ggml_flash_attn_ext graph):
 *    Prepend k_act/v_act (NoPE — do NOT apply RoPE!) as extra KV columns and
 *    add rb_act[r] to the attention mask bias for column r.
 */

/* Free once at shutdown. */
sinter_bundle_free(&bundle);
```

See the complete runnable reference in [`examples/03_c99_llamacpp_bridge.c`](../examples/03_c99_llamacpp_bridge.c).

---

## 3. Build & Parity Verification

```bash
gcc -O2 -Wall -Wextra -Werror -std=c99 -Ic examples/03_c99_llamacpp_bridge.c -lm -o /tmp/sinter_bridge
/tmp/sinter_bridge model.sinter.bin
```

Verified cross-language parity against PyTorch FP32 reference:
- Gate probabilities: `<= 1.19e-07` | Bus AGC `row_bias`: `0.00e+00` *(bit-exact)*
- JIT Löwdin `V`: `<= 2.38e-07` | `o_mem`: `<= 2.98e-07` | `lse_mem` / `o_merged`: `<= 2.38e-07`
- Empty bank (`lse_mem == -INFINITY`): `memcmp == 0` *(bit-exact)*
