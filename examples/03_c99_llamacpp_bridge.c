/* SPDX-License-Identifier: Apache-2.0
 * 03_c99_llamacpp_bridge.c — Zero-Python C99 Sinter runtime example.
 *
 * Shows the 5-call sequence used to embed `.sinter.bin` bundles inside
 * llama.cpp / ggml or any C/C++ inference engine with zero external libraries.
 *
 * Compile:
 *   gcc -O2 -Wall -Wextra -Werror -std=c99 -Ic examples/03_c99_llamacpp_bridge.c -lm -o /tmp/sinter_bridge
 * Run:
 *   /tmp/sinter_bridge path/to/bundle.sinter.bin
 */

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include "sinter_ggml.h"

int main(int argc, char **argv) {
    sinter_bundle_t bundle;
    float *h_feat = NULL;
    float *q = NULL, *o_ctx = NULL, *lse_ctx = NULL;
    float *k_act = NULL, *v_act = NULL, *rb_act = NULL;
    float *o_mem = NULL, *lse_mem = NULL, *o_out = NULL;
    int sel_ids[SINTER_MAX_LOWDIN_K];
    float sel_probs[SINTER_MAX_LOWDIN_K];
    int max_active = 4;
    int num_q_heads;
    int k_active, active_rows, i;
    uint32_t d;

    if (argc != 2) {
        fprintf(stderr, "Usage: %s <bundle.sinter.bin>\n", argv[0]);
        return 2;
    }

    /* 1. Load & CRC32-verify portable `.sinter.bin` (SNTR v1). */
    if (sinter_bundle_load(argv[1], &bundle) != 0) {
        fprintf(stderr, "Failed to load bundle: %s\n", argv[1]);
        return 1;
    }
    num_q_heads = (int)bundle.num_kv_heads * 4;
    printf("Loaded SNTR v1: layer=%u lessons=%u rows/lesson=%u H_kv=%u D_k=%u D_v=%u D_feat=%u\n",
           bundle.layer_id, bundle.num_lessons, bundle.rows_per_lesson,
           bundle.num_kv_heads, bundle.head_dim, bundle.v_head_dim, bundle.feature_dim);

    /* Allocate small fixed scratch buffers (reused across every token/request). */
    h_feat  = (float *)calloc(bundle.feature_dim, sizeof(float));
    q       = (float *)calloc((size_t)num_q_heads * bundle.head_dim, sizeof(float));
    o_ctx   = (float *)calloc((size_t)num_q_heads * bundle.v_head_dim, sizeof(float));
    lse_ctx = (float *)calloc((size_t)num_q_heads, sizeof(float));
    k_act   = (float *)calloc((size_t)max_active * bundle.rows_per_lesson * bundle.num_kv_heads * bundle.head_dim, sizeof(float));
    v_act   = (float *)calloc((size_t)max_active * bundle.rows_per_lesson * bundle.num_kv_heads * bundle.v_head_dim, sizeof(float));
    rb_act  = (float *)calloc((size_t)max_active * bundle.rows_per_lesson, sizeof(float));
    o_mem   = (float *)calloc((size_t)num_q_heads * bundle.v_head_dim, sizeof(float));
    lse_mem = (float *)calloc((size_t)num_q_heads, sizeof(float));
    o_out   = (float *)calloc((size_t)num_q_heads * bundle.v_head_dim, sizeof(float));
    if (!h_feat || !q || !o_ctx || !lse_ctx || !k_act || !v_act || !rb_act || !o_mem || !lse_mem || !o_out) {
        fprintf(stderr, "Allocation failed\n");
        sinter_bundle_free(&bundle);
        return 1;
    }

    /* Example L2-normalized prompt hidden vector (use layer L's hidden state in llama.cpp). */
    if (bundle.feature_dim >= 2u) {
        h_feat[0] = 0.70710678f;
        h_feat[1] = 0.70710678f;
    } else if (bundle.feature_dim == 1u) {
        h_feat[0] = 1.0f;
    }
    for (d = 0; d < (uint32_t)num_q_heads * bundle.head_dim; ++d) q[d] = 0.1f;
    for (d = 0; d < (uint32_t)num_q_heads * bundle.v_head_dim; ++d) o_ctx[d] = 0.5f;

    /* 2. Exact relevance-gate selection (~30 us). */
    k_active = sinter_gate_select(&bundle, h_feat, max_active, sel_ids, sel_probs, NULL);
    printf("Selected %d active lesson(s):", k_active);
    for (i = 0; i < k_active; ++i) printf(" [id=%d p=%.3f]", sel_ids[i], sel_probs[i]);
    printf("\n");

    /* 3. Gather solo KV + JIT cyclic-Jacobi Lowdin + Bus AGC into fixed slot. */
    active_rows = sinter_prepare_active_kv(
        &bundle, sel_ids, k_active,
        /*ortho_strength=*/0.8f, /*ortho_eps=*/1e-3f,
        /*headroom_scale=*/0.70710678f, /*agc_knee=*/1.0f,
        k_act, v_act, rb_act
    );

    /* 4. Exact GQA memory attention over <= 32 active rows. */
    sinter_mem_attn_fp32(
        num_q_heads, (int)bundle.num_kv_heads, (int)bundle.head_dim, (int)bundle.v_head_dim,
        active_rows, 1.0f / sqrtf((float)bundle.head_dim),
        q, k_act, v_act, rb_act, o_mem, lse_mem
    );

    /* 5. Bit-exact online LSE merge (zero writes when lse_mem == -INFINITY). */
    sinter_online_lse_merge_fp32(
        num_q_heads, (int)bundle.v_head_dim,
        o_ctx, lse_ctx, o_mem, lse_mem, o_out
    );
    printf("Active rows=%d | merged o_out[0]=%.6f (ctx=%.6f)\n",
           active_rows, o_out[0], o_ctx[0]);

    free(h_feat); free(q); free(o_ctx); free(lse_ctx);
    free(k_act); free(v_act); free(rb_act);
    free(o_mem); free(lse_mem); free(o_out);
    sinter_bundle_free(&bundle);
    printf("C99_BRIDGE_OK\n");
    return 0;
}
