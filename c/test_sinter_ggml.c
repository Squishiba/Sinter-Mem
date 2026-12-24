/* SPDX-License-Identifier: Apache-2.0
 * test_sinter_ggml.c — Cross-language parity check for sinter_ggml.h vs PyTorch.
 *
 * Usage: test_sinter_ggml <bundle.sinter.bin> <fixture.bin> <out.bin>
 * Compile: gcc -O2 -Wall -Wextra -Werror -std=c99 -I. c/test_sinter_ggml.c -lm -o /tmp/test_sinter_ggml
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "sinter_ggml.h"

static int read_all(FILE *fp, void *buf, size_t nbytes) {
    return fread(buf, 1, nbytes, fp) == nbytes ? 0 : -1;
}

static int write_all(FILE *fp, const void *buf, size_t nbytes) {
    return fwrite(buf, 1, nbytes, fp) == nbytes ? 0 : -1;
}

int main(int argc, char **argv) {
    sinter_bundle_t bundle;
    FILE *fp, *out;
    uint32_t params[4]; /* num_q_heads, max_active, dummy, dummy */
    float fparams[4];   /* ortho_strength, ortho_eps, headroom_scale, agc_knee */
    int num_q_heads, max_active, k_active, active_rows;
    float *h_feat = NULL, *q = NULL, *o_ctx = NULL, *lse_ctx = NULL;
    float *all_probs = NULL, *sel_probs = NULL;
    int *sel_ids = NULL;
    float *k_act = NULL, *v_act = NULL, *rb_act = NULL;
    float *o_mem = NULL, *lse_mem = NULL, *o_merged = NULL;
    float *o_empty = NULL, *lse_empty = NULL;
    int rc;

    if (argc != 4) {
        fprintf(stderr, "Usage: %s <bundle.sinter.bin> <fixture.bin> <out.bin>\n", argv[0]);
        return 2;
    }
    rc = sinter_bundle_load(argv[1], &bundle);
    if (rc != 0) {
        fprintf(stderr, "sinter_bundle_load failed: %d\n", rc);
        return 3;
    }

    fp = fopen(argv[2], "rb");
    if (!fp) { sinter_bundle_free(&bundle); return 4; }
    if (read_all(fp, params, sizeof(params)) != 0 ||
        read_all(fp, fparams, sizeof(fparams)) != 0) {
        fclose(fp); sinter_bundle_free(&bundle); return 5;
    }
    num_q_heads = (int)params[0];
    max_active = (int)params[1];

    h_feat  = (float *)malloc((size_t)bundle.feature_dim * sizeof(float));
    q       = (float *)malloc((size_t)num_q_heads * bundle.head_dim * sizeof(float));
    o_ctx   = (float *)malloc((size_t)num_q_heads * bundle.v_head_dim * sizeof(float));
    lse_ctx = (float *)malloc((size_t)num_q_heads * sizeof(float));
    if (read_all(fp, h_feat, (size_t)bundle.feature_dim * sizeof(float)) != 0 ||
        read_all(fp, q, (size_t)num_q_heads * bundle.head_dim * sizeof(float)) != 0 ||
        read_all(fp, o_ctx, (size_t)num_q_heads * bundle.v_head_dim * sizeof(float)) != 0 ||
        read_all(fp, lse_ctx, (size_t)num_q_heads * sizeof(float)) != 0) {
        fclose(fp); sinter_bundle_free(&bundle); return 6;
    }
    fclose(fp);

    all_probs = (float *)malloc((size_t)bundle.num_lessons * sizeof(float));
    sel_probs = (float *)malloc((size_t)max_active * sizeof(float));
    sel_ids   = (int *)malloc((size_t)max_active * sizeof(int));
    k_act     = (float *)malloc((size_t)max_active * bundle.rows_per_lesson * bundle.num_kv_heads * bundle.head_dim * sizeof(float));
    v_act     = (float *)malloc((size_t)max_active * bundle.rows_per_lesson * bundle.num_kv_heads * bundle.v_head_dim * sizeof(float));
    rb_act    = (float *)malloc((size_t)max_active * bundle.rows_per_lesson * sizeof(float));
    o_mem     = (float *)malloc((size_t)num_q_heads * bundle.v_head_dim * sizeof(float));
    lse_mem   = (float *)malloc((size_t)num_q_heads * sizeof(float));
    o_merged  = (float *)malloc((size_t)num_q_heads * bundle.v_head_dim * sizeof(float));
    o_empty   = (float *)malloc((size_t)num_q_heads * bundle.v_head_dim * sizeof(float));
    lse_empty = (float *)malloc((size_t)num_q_heads * sizeof(float));

    k_active = sinter_gate_select(&bundle, h_feat, max_active, sel_ids, sel_probs, all_probs);
    active_rows = sinter_prepare_active_kv(
        &bundle, sel_ids, k_active, fparams[0], fparams[1], fparams[2], fparams[3],
        k_act, v_act, rb_act
    );
    float scale = 1.0f / sqrtf((float)bundle.head_dim);
    sinter_mem_attn_fp32(
        num_q_heads, (int)bundle.num_kv_heads, (int)bundle.head_dim, (int)bundle.v_head_dim,
        active_rows, scale, q, k_act, v_act, rb_act, o_mem, lse_mem
    );
    sinter_online_lse_merge_fp32(
        num_q_heads, (int)bundle.v_head_dim, o_ctx, lse_ctx, o_mem, lse_mem, o_merged
    );

    /* Bit-exact empty identity check. */
    sinter_mem_attn_fp32(
        num_q_heads, (int)bundle.num_kv_heads, (int)bundle.head_dim, (int)bundle.v_head_dim,
        0, scale, q, k_act, v_act, rb_act, o_mem, lse_empty
    );
    sinter_online_lse_merge_fp32(
        num_q_heads, (int)bundle.v_head_dim, o_ctx, lse_ctx, o_mem, lse_empty, o_empty
    );
    if (memcmp(o_empty, o_ctx, (size_t)num_q_heads * bundle.v_head_dim * sizeof(float)) != 0) {
        fprintf(stderr, "Empty LSE merge was NOT bit-exact!\n");
        return 7;
    }

    out = fopen(argv[3], "wb");
    if (!out) return 8;
    {
        uint32_t hdr[2] = { (uint32_t)k_active, (uint32_t)active_rows };
        if (write_all(out, hdr, sizeof(hdr)) != 0 ||
            write_all(out, all_probs, (size_t)bundle.num_lessons * sizeof(float)) != 0 ||
            write_all(out, sel_ids, (size_t)k_active * sizeof(int)) != 0 ||
            write_all(out, v_act, (size_t)active_rows * bundle.num_kv_heads * bundle.v_head_dim * sizeof(float)) != 0 ||
            write_all(out, rb_act, (size_t)active_rows * sizeof(float)) != 0 ||
            write_all(out, o_mem, (size_t)num_q_heads * bundle.v_head_dim * sizeof(float)) != 0 ||
            write_all(out, lse_mem, (size_t)num_q_heads * sizeof(float)) != 0 ||
            write_all(out, o_merged, (size_t)num_q_heads * bundle.v_head_dim * sizeof(float)) != 0) {
            fclose(out); return 9;
        }
    }
    fclose(out);

    free(h_feat); free(q); free(o_ctx); free(lse_ctx);
    free(all_probs); free(sel_probs); free(sel_ids);
    free(k_act); free(v_act); free(rb_act);
    free(o_mem); free(lse_mem); free(o_merged);
    free(o_empty); free(lse_empty);
    sinter_bundle_free(&bundle);
    return 0;
}
