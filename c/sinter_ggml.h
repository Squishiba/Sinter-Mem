/* SPDX-License-Identifier: Apache-2.0
 * sinter_ggml.h — Zero-dependency header-only C99/C++17 Sinter runtime.
 *
 * Compatible with llama.cpp / ggml C/C++ stacks (no Python, no LAPACK, no BLAS).
 * Loads `.sinter.bin` (SNTR v1) bundles, runs exact relevance-gate selection,
 * cyclic Jacobi JIT Lowdin orthogonalization (k <= 8), Bus AGC, GQA/MQA
 * memory attention, and bit-exact online log-sum-exp (LSE) merge.
 */

#ifndef SINTER_GGML_H
#define SINTER_GGML_H

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef __cplusplus
extern "C" {
#endif

#define SINTER_BIN_HEADER_SIZE 64u
#define SINTER_MAX_LOWDIN_K    8u

typedef struct {
    uint32_t layer_id;
    uint32_t num_lessons;
    uint32_t rows_per_lesson;
    uint32_t num_kv_heads;
    uint32_t head_dim;
    uint32_t v_head_dim;
    uint32_t feature_dim;
    uint32_t json_meta_bytes;
    char *json_meta;          /* NUL-terminated UTF-8 metadata */
    float *w_gate;            /* [N, D_feat] */
    float *b_gate;            /* [N] */
    float *tau;               /* [N] */
    float *gain_active;       /* [N] */
    uint16_t *k_solo_f16;     /* [N, R, H_kv, D_k] IEEE-754 half */
    uint16_t *v_solo_f16;     /* [N, R, H_kv, D_v] IEEE-754 half */
} sinter_bundle_t;

static inline uint32_t sinter_read_u32_le(const uint8_t *p) {
    return ((uint32_t)p[0]) | ((uint32_t)p[1] << 8) |
           ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}

static inline uint16_t sinter_read_u16_le(const uint8_t *p) {
    return (uint16_t)(((uint16_t)p[0]) | ((uint16_t)p[1] << 8));
}

/* Standard IEEE CRC-32 matching Python zlib.crc32. */
static inline uint32_t sinter_crc32(const uint8_t *data, size_t len) {
    uint32_t crc = 0xFFFFFFFFu;
    size_t i;
    int bit;
    for (i = 0; i < len; ++i) {
        crc ^= (uint32_t)data[i];
        for (bit = 0; bit < 8; ++bit) {
            uint32_t mask = -(crc & 1u);
            crc = (crc >> 1) ^ (0xEDB88320u & mask);
        }
    }
    return ~crc;
}

/* Exact IEEE-754 binary16 -> float32 conversion (normals, subnormals, inf/nan). */
static inline float sinter_f16_to_f32(uint16_t h) {
    uint32_t sign = ((uint32_t)(h & 0x8000u)) << 16;
    uint32_t exp  = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    uint32_t bits;
    if (exp == 0u) {
        if (mant == 0u) {
            bits = sign;
        } else {
            exp = 1u;
            while ((mant & 0x0400u) == 0u) {
                mant <<= 1;
                --exp;
            }
            mant &= 0x03FFu;
            bits = sign | ((exp + 112u) << 23) | (mant << 13);
        }
    } else if (exp == 31u) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float out;
    memcpy(&out, &bits, sizeof(out));
    return out;
}

static inline void sinter_bundle_free(sinter_bundle_t *b) {
    if (!b) return;
    free(b->json_meta);
    free(b->w_gate);
    free(b->b_gate);
    free(b->tau);
    free(b->gain_active);
    free(b->k_solo_f16);
    free(b->v_solo_f16);
    memset(b, 0, sizeof(*b));
}

/* Returns 0 on success, negative error code on failure. */
static inline int sinter_bundle_load(const char *path, sinter_bundle_t *out) {
    FILE *fp = NULL;
    uint8_t header[SINTER_BIN_HEADER_SIZE];
    long fsize;
    size_t payload_size, off = 0, expected;
    uint8_t *payload = NULL;
    uint32_t version, expected_crc, actual_crc;
    size_t n, r, h_kv, dk, dv, df, n_w, n_k, n_v, i;

    if (!path || !out) return -1;
    memset(out, 0, sizeof(*out));
    fp = fopen(path, "rb");
    if (!fp) return -2;
    if (fseek(fp, 0, SEEK_END) != 0) { fclose(fp); return -3; }
    fsize = ftell(fp);
    if (fsize < (long)SINTER_BIN_HEADER_SIZE) { fclose(fp); return -4; }
    if (fseek(fp, 0, SEEK_SET) != 0) { fclose(fp); return -5; }
    if (fread(header, 1, SINTER_BIN_HEADER_SIZE, fp) != SINTER_BIN_HEADER_SIZE) {
        fclose(fp);
        return -6;
    }
    if (memcmp(header, "SNTR", 4) != 0) { fclose(fp); return -7; }
    version = sinter_read_u32_le(header + 4);
    if (version != 1u) { fclose(fp); return -8; }

    out->layer_id        = sinter_read_u32_le(header + 8);
    out->num_lessons     = sinter_read_u32_le(header + 12);
    out->rows_per_lesson = sinter_read_u32_le(header + 16);
    out->num_kv_heads    = sinter_read_u32_le(header + 20);
    out->head_dim        = sinter_read_u32_le(header + 24);
    out->v_head_dim      = sinter_read_u32_le(header + 28);
    out->feature_dim     = sinter_read_u32_le(header + 32);
    out->json_meta_bytes = sinter_read_u32_le(header + 36);
    expected_crc         = sinter_read_u32_le(header + 40);

    payload_size = (size_t)fsize - SINTER_BIN_HEADER_SIZE;
    n = out->num_lessons;
    r = out->rows_per_lesson;
    h_kv = out->num_kv_heads;
    dk = out->head_dim;
    dv = out->v_head_dim;
    df = out->feature_dim;
    n_w = n * df;
    n_k = n * r * h_kv * dk;
    n_v = n * r * h_kv * dv;
    expected = (size_t)out->json_meta_bytes + n_w * 4u + 3u * n * 4u + n_k * 2u + n_v * 2u;
    if (payload_size != expected) { fclose(fp); return -9; }

    payload = (uint8_t *)malloc(payload_size > 0 ? payload_size : 1u);
    if (!payload) { fclose(fp); return -10; }
    if (payload_size > 0 && fread(payload, 1, payload_size, fp) != payload_size) {
        free(payload); fclose(fp); return -11;
    }
    fclose(fp);

    actual_crc = sinter_crc32(payload, payload_size);
    if (actual_crc != expected_crc) {
        free(payload);
        sinter_bundle_free(out);
        return -12;
    }

    out->json_meta   = (char *)malloc((size_t)out->json_meta_bytes + 1u);
    out->w_gate      = (float *)malloc((n_w > 0 ? n_w : 1u) * sizeof(float));
    out->b_gate      = (float *)malloc((n > 0 ? n : 1u) * sizeof(float));
    out->tau         = (float *)malloc((n > 0 ? n : 1u) * sizeof(float));
    out->gain_active = (float *)malloc((n > 0 ? n : 1u) * sizeof(float));
    out->k_solo_f16  = (uint16_t *)malloc((n_k > 0 ? n_k : 1u) * sizeof(uint16_t));
    out->v_solo_f16  = (uint16_t *)malloc((n_v > 0 ? n_v : 1u) * sizeof(uint16_t));
    if (!out->json_meta || !out->w_gate || !out->b_gate || !out->tau ||
        !out->gain_active || !out->k_solo_f16 || !out->v_solo_f16) {
        free(payload);
        sinter_bundle_free(out);
        return -13;
    }

    if (out->json_meta_bytes > 0) memcpy(out->json_meta, payload + off, out->json_meta_bytes);
    out->json_meta[out->json_meta_bytes] = '\0';
    off += out->json_meta_bytes;

    for (i = 0; i < n_w; ++i) {
        uint32_t u = sinter_read_u32_le(payload + off + i * 4u);
        memcpy(&out->w_gate[i], &u, sizeof(float));
    }
    off += n_w * 4u;
    for (i = 0; i < n; ++i) {
        uint32_t u = sinter_read_u32_le(payload + off + i * 4u);
        memcpy(&out->b_gate[i], &u, sizeof(float));
    }
    off += n * 4u;
    for (i = 0; i < n; ++i) {
        uint32_t u = sinter_read_u32_le(payload + off + i * 4u);
        memcpy(&out->tau[i], &u, sizeof(float));
    }
    off += n * 4u;
    for (i = 0; i < n; ++i) {
        uint32_t u = sinter_read_u32_le(payload + off + i * 4u);
        memcpy(&out->gain_active[i], &u, sizeof(float));
    }
    off += n * 4u;
    for (i = 0; i < n_k; ++i) out->k_solo_f16[i] = sinter_read_u16_le(payload + off + i * 2u);
    off += n_k * 2u;
    for (i = 0; i < n_v; ++i) out->v_solo_f16[i] = sinter_read_u16_le(payload + off + i * 2u);

    free(payload);
    return 0;
}

/* Exact relevance gate selection: returns count of active lessons (<= max_active).
 * Writes sorted (descending prob) lesson indices into out_ids and probs into out_probs. */
static inline int sinter_gate_select(
    const sinter_bundle_t *b,
    const float *h_feat,
    int max_active,
    int *out_ids,
    float *out_probs,
    float *out_all_probs /* optional [num_lessons] or NULL */
) {
    uint32_t i, d;
    int count = 0;
    if (!b || !h_feat || max_active <= 0) return 0;

    for (i = 0; i < b->num_lessons; ++i) {
        const float *w = b->w_gate + (size_t)i * b->feature_dim;
        double dot = (double)b->b_gate[i];
        float p;
        for (d = 0; d < b->feature_dim; ++d) dot += (double)w[d] * (double)h_feat[d];
        if (dot > 40.0) p = 1.0f;
        else if (dot < -40.0) p = 0.0f;
        else p = (float)(1.0 / (1.0 + exp(-dot)));
        if (out_all_probs) out_all_probs[i] = p;

        if (p >= b->tau[i]) {
            /* Insert sorted descending into top max_active buffer. */
            int pos = count;
            if (count < max_active) {
                ++count;
            } else if (p <= out_probs[max_active - 1]) {
                continue;
            } else {
                pos = max_active - 1;
            }
            while (pos > 0 && p > out_probs[pos - 1]) {
                if (pos < max_active) {
                    out_probs[pos] = out_probs[pos - 1];
                    out_ids[pos] = out_ids[pos - 1];
                }
                --pos;
            }
            out_probs[pos] = p;
            out_ids[pos] = (int)i;
        }
    }
    return count;
}

/* Cyclic Jacobi symmetric eigendecomposition for (G + eps*I)^(-1/2), k <= 8. */
static inline void sinter_lowdin_jit_fp32(
    int k,
    int dim,
    const float *v_centroids_in,  /* [k, dim] */
    float ortho_strength,
    float ortho_eps,
    float headroom_scale,
    float *v_centroids_out        /* [k, dim] */
) {
    double orig_norms[SINTER_MAX_LOWDIN_K];
    double unit_m[SINTER_MAX_LOWDIN_K * 1]; /* unused placeholder */
    double G[SINTER_MAX_LOWDIN_K][SINTER_MAX_LOWDIN_K];
    double V[SINTER_MAX_LOWDIN_K][SINTER_MAX_LOWDIN_K];
    double inv_sqrt[SINTER_MAX_LOWDIN_K][SINTER_MAX_LOWDIN_K];
    int i, j, d, sweep, p, q;
    (void)unit_m;

    if (k <= 0 || dim <= 0) return;
    if (k == 1 || ortho_strength <= 0.0f) {
        for (i = 0; i < k * dim; ++i) v_centroids_out[i] = v_centroids_in[i];
        return;
    }
    if (k > (int)SINTER_MAX_LOWDIN_K) k = (int)SINTER_MAX_LOWDIN_K;

    for (i = 0; i < k; ++i) {
        double ss = 0.0;
        for (d = 0; d < dim; ++d) {
            double x = (double)v_centroids_in[(size_t)i * dim + d];
            ss += x * x;
        }
        orig_norms[i] = sqrt(ss > 1e-24 ? ss : 1e-24);
    }

    for (i = 0; i < k; ++i) {
        for (j = 0; j < k; ++j) {
            double dot = 0.0;
            for (d = 0; d < dim; ++d) {
                double a = (double)v_centroids_in[(size_t)i * dim + d] / orig_norms[i];
                double b = (double)v_centroids_in[(size_t)j * dim + d] / orig_norms[j];
                dot += a * b;
            }
            G[i][j] = dot + (i == j ? (double)ortho_eps : 0.0);
            V[i][j] = (i == j ? 1.0 : 0.0);
        }
    }

    /* Cyclic Jacobi sweeps (converges quadratically to ~1e-14 for k <= 8). */
    for (sweep = 0; sweep < 50; ++sweep) {
        double max_off = 0.0;
        for (p = 0; p < k - 1; ++p) {
            for (q = p + 1; q < k; ++q) {
                double apq = fabs(G[p][q]);
                if (apq > max_off) max_off = apq;
            }
        }
        if (max_off < 1e-13) break;
        for (p = 0; p < k - 1; ++p) {
            for (q = p + 1; q < k; ++q) {
                double apq = G[p][q];
                double app, aqq, tau, t, c, s;
                if (fabs(apq) < 1e-15) continue;
                app = G[p][p];
                aqq = G[q][q];
                tau = (aqq - app) / (2.0 * apq);
                t = (tau >= 0.0) ? (1.0 / (tau + sqrt(1.0 + tau * tau)))
                                 : (-1.0 / (-tau + sqrt(1.0 + tau * tau)));
                c = 1.0 / sqrt(1.0 + t * t);
                s = t * c;
                G[p][p] = app - t * apq;
                G[q][q] = aqq + t * apq;
                G[p][q] = 0.0;
                G[q][p] = 0.0;
                for (i = 0; i < k; ++i) {
                    if (i != p && i != q) {
                        double gip = G[i][p], giq = G[i][q];
                        G[i][p] = G[p][i] = c * gip - s * giq;
                        G[i][q] = G[q][i] = s * gip + c * giq;
                    }
                    {
                        double vip = V[i][p], viq = V[i][q];
                        V[i][p] = c * vip - s * viq;
                        V[i][q] = s * vip + c * viq;
                    }
                }
            }
        }
    }

    for (i = 0; i < k; ++i) {
        for (j = 0; j < k; ++j) {
            double acc = 0.0;
            for (p = 0; p < k; ++p) {
                double ev = G[p][p] > (double)ortho_eps ? G[p][p] : (double)ortho_eps;
                acc += V[i][p] * (1.0 / sqrt(ev)) * V[j][p];
            }
            inv_sqrt[i][j] = acc;
        }
    }

    /* Apply inv_sqrt, blend with ortho_strength, renormalize to orig_norm * headroom_scale. */
    for (i = 0; i < k; ++i) {
        double ss_ortho = 0.0;
        for (d = 0; d < dim; ++d) {
            double acc = 0.0;
            for (j = 0; j < k; ++j) {
                double uj = (double)v_centroids_in[(size_t)j * dim + d] / orig_norms[j];
                acc += inv_sqrt[i][j] * uj;
            }
            v_centroids_out[(size_t)i * dim + d] = (float)acc;
            ss_ortho += acc * acc;
        }
        double ortho_n = sqrt(ss_ortho > 1e-24 ? ss_ortho : 1e-24);
        double ss_blend = 0.0;
        for (d = 0; d < dim; ++d) {
            double ui = (double)v_centroids_in[(size_t)i * dim + d] / orig_norms[i];
            double oi = (double)v_centroids_out[(size_t)i * dim + d] / ortho_n;
            double bl = (1.0 - (double)ortho_strength) * ui + (double)ortho_strength * oi;
            v_centroids_out[(size_t)i * dim + d] = (float)bl;
            ss_blend += bl * bl;
        }
        double bl_n = sqrt(ss_blend > 1e-24 ? ss_blend : 1e-24);
        double target_scale = (orig_norms[i] * (double)headroom_scale) / bl_n;
        for (d = 0; d < dim; ++d) {
            v_centroids_out[(size_t)i * dim + d] = (float)((double)v_centroids_out[(size_t)i * dim + d] * target_scale);
        }
    }
}

/* Gather active solo K/V rows, apply JIT Lowdin + Bus AGC into caller buffers.
 * Returns total active rows (= k * bundle->rows_per_lesson). */
static inline int sinter_prepare_active_kv(
    const sinter_bundle_t *b,
    const int *active_ids,
    int k,
    float ortho_strength,
    float ortho_eps,
    float headroom_scale,
    float agc_knee,
    float *out_k_fp32,    /* [k * R * H_kv * D_k] */
    float *out_v_fp32,    /* [k * R * H_kv * D_v] */
    float *out_row_bias   /* [k * R] */
) {
    uint32_t r = b->rows_per_lesson;
    uint32_t h_kv = b->num_kv_heads;
    uint32_t dk = b->head_dim;
    uint32_t dv = b->v_head_dim;
    size_t k_per_row = (size_t)h_kv * dk;
    size_t v_per_row = (size_t)h_kv * dv;
    size_t k_per_lesson = (size_t)r * k_per_row;
    size_t v_per_lesson = (size_t)r * v_per_row;
    float *v_cent_in = NULL;
    float *v_cent_out = NULL;
    double agc_shift = 0.0;
    int i;
    uint32_t rr;
    size_t d;

    if (k <= 0) return 0;

    /* Compute Bus AGC uniform log-shift matching MemoryBall / ActiveSlotSinterRuntime. */
    if (k >= 2 && agc_knee > 0.0f) {
        double e2 = 0.0;
        for (i = 0; i < k; ++i) {
            double g = (double)b->gain_active[active_ids[i]];
            if (g > 80.0) g = 80.0;
            double amp = exp(g);
            e2 += amp * amp;
        }
        double energy = sqrt(e2);
        if (energy > (double)agc_knee) {
            agc_shift = log((double)agc_knee / energy);
        }
    }

    /* Gather K and V (f16 -> f32). */
    for (i = 0; i < k; ++i) {
        int lid = active_ids[i];
        const uint16_t *ks = b->k_solo_f16 + (size_t)lid * k_per_lesson;
        const uint16_t *vs = b->v_solo_f16 + (size_t)lid * v_per_lesson;
        float *kd = out_k_fp32 + (size_t)i * k_per_lesson;
        float *vd = out_v_fp32 + (size_t)i * v_per_lesson;
        for (d = 0; d < k_per_lesson; ++d) kd[d] = sinter_f16_to_f32(ks[d]);
        for (d = 0; d < v_per_lesson; ++d) vd[d] = sinter_f16_to_f32(vs[d]);
        for (rr = 0; rr < r; ++rr) {
            out_row_bias[(size_t)i * r + rr] = (float)((double)b->gain_active[lid] + agc_shift);
        }
    }

    /* Apply JIT Lowdin on V centroids when k >= 2. */
    if (k >= 2 && ortho_strength > 0.0f) {
        v_cent_in = (float *)malloc((size_t)k * v_per_row * sizeof(float));
        v_cent_out = (float *)malloc((size_t)k * v_per_row * sizeof(float));
        if (v_cent_in && v_cent_out) {
            for (i = 0; i < k; ++i) {
                const float *vd = out_v_fp32 + (size_t)i * v_per_lesson;
                for (d = 0; d < v_per_row; ++d) {
                    double acc = 0.0;
                    for (rr = 0; rr < r; ++rr) acc += (double)vd[(size_t)rr * v_per_row + d];
                    v_cent_in[(size_t)i * v_per_row + d] = (float)(acc / (double)r);
                }
            }
            sinter_lowdin_jit_fp32(k, (int)v_per_row, v_cent_in, ortho_strength, ortho_eps, headroom_scale, v_cent_out);
            for (i = 0; i < k; ++i) {
                float *vd = out_v_fp32 + (size_t)i * v_per_lesson;
                for (rr = 0; rr < r; ++rr) {
                    for (d = 0; d < v_per_row; ++d) {
                        double old_m = (double)v_cent_in[(size_t)i * v_per_row + d];
                        double new_m = (double)v_cent_out[(size_t)i * v_per_row + d];
                        double orig = (double)vd[(size_t)rr * v_per_row + d];
                        vd[(size_t)rr * v_per_row + d] = (float)((orig - old_m) * (double)headroom_scale + new_m);
                    }
                }
            }
        }
        free(v_cent_in);
        free(v_cent_out);
    }

    return k * (int)r;
}

/* Exact GQA/MQA attention over active memory rows returning (o_mem, lse_mem). */
static inline void sinter_mem_attn_fp32(
    int num_q_heads,
    int num_kv_heads,
    int head_dim,
    int v_head_dim,
    int active_rows,
    float scale,
    const float *q,         /* [num_q_heads, head_dim] */
    const float *k_mem,     /* [active_rows, num_kv_heads, head_dim] */
    const float *v_mem,     /* [active_rows, num_kv_heads, v_head_dim] */
    const float *row_bias,  /* [active_rows] or NULL */
    float *o_mem,           /* [num_q_heads, v_head_dim] */
    float *lse_mem          /* [num_q_heads] */
) {
    int group = num_q_heads / num_kv_heads;
    int qh, r, d;
    if (active_rows <= 0) {
        for (qh = 0; qh < num_q_heads; ++qh) lse_mem[qh] = -INFINITY;
        return;
    }
    for (qh = 0; qh < num_q_heads; ++qh) {
        int kvh = qh / group;
        const float *qh_ptr = q + (size_t)qh * head_dim;
        float *oh_ptr = o_mem + (size_t)qh * v_head_dim;
        double max_s = -INFINITY;
        double sum_e = 0.0;
        int any_valid = 0;

        for (d = 0; d < v_head_dim; ++d) oh_ptr[d] = 0.0f;

        /* Pass 1: exact max score. */
        for (r = 0; r < active_rows; ++r) {
            double bias = row_bias ? (double)row_bias[r] : 0.0;
            const float *kr;
            double s = 0.0;
            if (!isfinite(bias) && bias < 0.0) continue;
            kr = k_mem + ((size_t)r * num_kv_heads + kvh) * head_dim;
            for (d = 0; d < head_dim; ++d) s += (double)qh_ptr[d] * (double)kr[d];
            s = s * (double)scale + bias;
            if (s > max_s) max_s = s;
            any_valid = 1;
        }
        if (!any_valid) {
            lse_mem[qh] = -INFINITY;
            continue;
        }
        /* Pass 2: weighted sum over V. */
        for (r = 0; r < active_rows; ++r) {
            double bias = row_bias ? (double)row_bias[r] : 0.0;
            const float *kr, *vr;
            double s = 0.0, e;
            if (!isfinite(bias) && bias < 0.0) continue;
            kr = k_mem + ((size_t)r * num_kv_heads + kvh) * head_dim;
            vr = v_mem + ((size_t)r * num_kv_heads + kvh) * v_head_dim;
            for (d = 0; d < head_dim; ++d) s += (double)qh_ptr[d] * (double)kr[d];
            s = s * (double)scale + bias;
            e = exp(s - max_s);
            sum_e += e;
            for (d = 0; d < v_head_dim; ++d) oh_ptr[d] += (float)(e * (double)vr[d]);
        }
        if (sum_e > 0.0) {
            float inv = (float)(1.0 / sum_e);
            for (d = 0; d < v_head_dim; ++d) oh_ptr[d] *= inv;
            lse_mem[qh] = (float)(max_s + log(sum_e));
        } else {
            lse_mem[qh] = -INFINITY;
        }
    }
}

/* Exact online log-sum-exp combine. Bit-exact identity o_out == o_ctx if lse_mem == -INFINITY. */
static inline void sinter_online_lse_merge_fp32(
    int num_heads,
    int head_dim,
    const float *o_ctx,     /* [num_heads, head_dim] */
    const float *lse_ctx,   /* [num_heads] */
    const float *o_mem,     /* [num_heads, head_dim] */
    const float *lse_mem,   /* [num_heads] */
    float *o_out            /* [num_heads, head_dim] (may alias o_ctx) */
) {
    int h, d;
    for (h = 0; h < num_heads; ++h) {
        size_t base = (size_t)h * head_dim;
        float lm = lse_mem[h];
        if (!isfinite(lm) && lm < 0.0f) {
            if (o_out != o_ctx) {
                memcpy(o_out + base, o_ctx + base, (size_t)head_dim * sizeof(float));
            }
            continue;
        }
        float lc = lse_ctx[h];
        double m = (double)(lc > lm ? lc : lm);
        double wc = (isfinite(lc) || lc > 0.0f) ? exp((double)lc - m) : 0.0;
        double wm = exp((double)lm - m);
        double denom = wc + wm;
        if (denom < 1e-38) denom = 1e-38;
        for (d = 0; d < head_dim; ++d) {
            o_out[base + d] = (float)((wc * (double)o_ctx[base + d] + wm * (double)o_mem[base + d]) / denom);
        }
    }
}

#ifdef __cplusplus
}
#endif

#endif /* SINTER_GGML_H */
