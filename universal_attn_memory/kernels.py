# SPDX-License-Identifier: Apache-2.0
"""Portable Wave32 (gfx1030) + Wave64 (gfx908) + CUDA Triton kernels for UAM.

Design goals:
- Zero 3D register tensors -> 0 VGPR spills, 0 SGPR spills, 0 B scratch on BOTH
  CDNA1 ``gfx908`` (Wave64) and RDNA2 ``gfx1030`` (Wave32).
- Works for arbitrary ``(num_q_heads, num_kv_heads, head_dim, v_head_dim)``
  including GQA, MQA, MLA (``v_head_dim != head_dim``), and ``int8_per_token_head``.
- Bit-exact identity ``O_out == O_ctx`` whenever ``lse_mem == -inf``.
- Zero atomics, 100% deterministic, 100% HIP/CUDA graph capture safe.
"""

from __future__ import annotations

import re
from typing import Any

import torch

try:
    import triton
    import triton.language as tl

    HAS_TRITON = True
except ImportError:
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    HAS_TRITON = False


def _next_pow2(n: int) -> int:
    return 1 << (n - 1).bit_length() if n > 1 else 1


# ---------------------------------------------------------------------------
# Pure-PyTorch CPU / fallback reference mirrors (exact online LSE math)
# ---------------------------------------------------------------------------

def uam_mem_attn_cpu_ref(
    q: torch.Tensor,
    keys: torch.Tensor,
    values: torch.Tensor,
    lengths: torch.Tensor,
    slot_map: torch.Tensor,
    gains: torch.Tensor | None,
    scale: float,
    *,
    k_scales: torch.Tensor | None = None,
    v_scales: torch.Tensor | None = None,
    row_gain_bias: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact FP32-accumulated reference for ``_uam_mem_attn_kernel``.

    Args:
        q: ``[M, H_q, D_k]`` query tensor.
        keys: ``[Cap, R_max, H_kv, D_k]`` memory key bank (float or int8).
        values: ``[Cap, R_max, H_kv, D_v]`` memory value bank (float or int8).
        lengths: ``[Cap]`` int32 active row counts.
        slot_map: ``[M]`` int32 token -> bank slot (``-1`` = inactive).
        gains: optional ``[M]`` float32 natural-log bias on memory scores.
        scale: attention dot-product scale (typically ``D_k ** -0.5``).
        k_scales / v_scales: optional ``[Cap, R_max, H_kv]`` FP32 scales (int8 KV).

    Returns:
        ``(out_mem [M, H_q, D_v], lse_mem [M, H_q])`` in ``(q.dtype, float32)``.
    """
    M, H_q, D_k = q.shape
    H_kv = keys.shape[2]
    D_v = values.shape[3]
    group = H_q // H_kv
    out_mem = torch.zeros((M, H_q, D_v), dtype=q.dtype, device=q.device)
    lse_mem = torch.full((M, H_q), -float("inf"), dtype=torch.float32, device=q.device)
    kv_int8 = k_scales is not None and v_scales is not None

    for m in range(M):
        slot = int(slot_map[m].item())
        if slot < 0:
            continue
        bank_len = int(lengths[slot].item())
        if bank_len <= 0:
            continue
        g_bias = float(gains[m].item()) if gains is not None else 0.0
        km = keys[slot, :bank_len].float()
        vm = values[slot, :bank_len].float()
        if kv_int8:
            assert k_scales is not None and v_scales is not None
            km = km * k_scales[slot, :bank_len].float().unsqueeze(-1)
            vm = vm * v_scales[slot, :bank_len].float().unsqueeze(-1)
        qm = q[m].float().view(H_kv, group, D_k)
        # [H_kv, group, bank_len]
        scores = torch.einsum("kgd,rkd->kgr", qm, km) * scale + g_bias
        if row_gain_bias is not None:
            rb = (row_gain_bias[m, :bank_len] if row_gain_bias.ndim == 2 else row_gain_bias[:bank_len]).float()
            valid = rb > -float("inf")
            if not bool(valid.any()):
                continue
            scores = torch.where(valid[None, None, :], scores + rb[None, None, :], -float("inf"))
        max_s = scores.max(dim=-1, keepdim=True).values
        exp_s = torch.where(scores > -float("inf"), torch.exp(scores - max_s), torch.zeros_like(scores))
        denom = exp_s.sum(dim=-1)
        lse = max_s.squeeze(-1) + torch.log(denom.clamp_min(1e-38))
        weights = exp_s / denom.unsqueeze(-1).clamp_min(1e-38)
        om = torch.einsum("kgr,rkd->kgd", weights, vm).reshape(H_q, D_v)
        out_mem[m] = om.to(q.dtype)
        lse_mem[m] = lse.reshape(H_q)
    return out_mem, lse_mem


def uam_lse_merge_cpu_ref(
    o_ctx: torch.Tensor,
    lse_ctx: torch.Tensor,
    o_mem: torch.Tensor,
    lse_mem: torch.Tensor,
    *,
    in_place: bool = True,
    update_lse: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact FP32 online log-sum-exp combine (bit-exact identity if ``lse_mem == -inf``)."""
    out = o_ctx if in_place else o_ctx.clone()
    out_lse = lse_ctx if (in_place and update_lse) else lse_ctx.clone()
    active = lse_mem > -float("inf")
    if not bool(active.any()):
        return out, out_lse

    lc = lse_ctx[active].float()
    lm = lse_mem[active].float()
    m = torch.maximum(lc, lm)
    w_ctx = torch.where(lc > -float("inf"), torch.exp(lc - m), torch.zeros_like(lc))
    w_mem = torch.where(lm > -float("inf"), torch.exp(lm - m), torch.zeros_like(lm))
    denom = (w_ctx + w_mem).clamp_min(1e-38)
    merged = (
        w_ctx.unsqueeze(-1) * o_ctx[active].float()
        + w_mem.unsqueeze(-1) * o_mem[active].float()
    ) / denom.unsqueeze(-1)
    out[active] = merged.to(o_ctx.dtype)
    if update_lse:
        out_lse[active] = m + torch.log(denom)
    return out, out_lse


# ---------------------------------------------------------------------------
# Triton Kernels (Wave32 gfx1030 + Wave64 gfx908 + CUDA, 0 spills)
# ---------------------------------------------------------------------------

if HAS_TRITON:

    @triton.jit
    def _uam_mem_attn_kernel(
        q_ptr,
        keys_ptr,
        values_ptr,
        k_scale_ptr,
        v_scale_ptr,
        lengths_ptr,
        slot_map_ptr,
        gains_ptr,
        row_bias_ptr,
        out_mem_ptr,
        lse_mem_ptr,
        stride_q_m,
        stride_q_h,
        stride_o_m,
        stride_o_h,
        stride_lse_m,
        scale,
        HAS_GAINS: tl.constexpr,
        USE_ROW_BIAS: tl.constexpr,
        ROW_BIAS_2D: tl.constexpr,
        KV_INT8: tl.constexpr,
        NUM_KV_HEADS: tl.constexpr,
        GROUP_SIZE: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        V_HEAD_DIM: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_D: tl.constexpr,
        BLOCK_DV: tl.constexpr,
        MAX_ROWS: tl.constexpr,
    ) -> None:
        """Compute exact ``(O_mem, LSE_mem)`` per ``(token, q_head)`` across bank slots.

        Uses 2D ``[BLOCK_N, BLOCK_D]`` reductions with FP32 online softmax so
        every architecture (gfx908 Wave64, gfx1030 Wave32, CUDA) stays spill-free
        and supports arbitrary GQA/MQA ratios and ``V_HEAD_DIM != HEAD_DIM``.
        """
        m = tl.program_id(0)
        q_h = tl.program_id(1)
        slot = tl.load(slot_map_ptr + m)
        if slot < 0:
            tl.store(lse_mem_ptr + m * stride_lse_m + q_h, -float("inf"))
            return
        bank_len = tl.load(lengths_ptr + slot)
        if bank_len <= 0:
            tl.store(lse_mem_ptr + m * stride_lse_m + q_h, -float("inf"))
            return

        kv_h = q_h // GROUP_SIZE
        d_offs = tl.arange(0, BLOCK_D)
        dv_offs = tl.arange(0, BLOCK_DV)
        d_mask = d_offs < HEAD_DIM
        dv_mask = dv_offs < V_HEAD_DIM

        q_vec = tl.load(
            q_ptr + m * stride_q_m + q_h * stride_q_h + d_offs,
            mask=d_mask,
            other=0.0,
        ).to(tl.float32)
        gain = tl.load(gains_ptr + m) if HAS_GAINS else 0.0

        k_stride_r: tl.constexpr = NUM_KV_HEADS * HEAD_DIM
        k_stride_s: tl.constexpr = MAX_ROWS * k_stride_r
        v_stride_r: tl.constexpr = NUM_KV_HEADS * V_HEAD_DIM
        v_stride_s: tl.constexpr = MAX_ROWS * v_stride_r
        k_base = keys_ptr + slot.to(tl.int64) * k_stride_s + kv_h * HEAD_DIM
        v_base = values_ptr + slot.to(tl.int64) * v_stride_s + kv_h * V_HEAD_DIM
        if KV_INT8:
            ks_base = k_scale_ptr + slot.to(tl.int64) * (MAX_ROWS * NUM_KV_HEADS) + kv_h
            vs_base = v_scale_ptr + slot.to(tl.int64) * (MAX_ROWS * NUM_KV_HEADS) + kv_h

        m_i = -float("inf")
        l_i = 0.0
        acc = tl.zeros((BLOCK_DV,), dtype=tl.float32)

        for start_n in range(0, bank_len, BLOCK_N):
            n_offs = start_n + tl.arange(0, BLOCK_N)
            n_mask = n_offs < bank_len
            k_tile = tl.load(
                k_base + n_offs[:, None] * k_stride_r + d_offs[None, :],
                mask=n_mask[:, None] & d_mask[None, :],
                other=0.0,
            ).to(tl.float32)
            v_tile = tl.load(
                v_base + n_offs[:, None] * v_stride_r + dv_offs[None, :],
                mask=n_mask[:, None] & dv_mask[None, :],
                other=0.0,
            ).to(tl.float32)
            if KV_INT8:
                ks = tl.load(ks_base + n_offs * NUM_KV_HEADS, mask=n_mask, other=0.0)
                vs = tl.load(vs_base + n_offs * NUM_KV_HEADS, mask=n_mask, other=0.0)
                k_tile = k_tile * ks[:, None]
                v_tile = v_tile * vs[:, None]

            scores = tl.sum(k_tile * q_vec[None, :], axis=1) * scale + gain
            if USE_ROW_BIAS:
                rb_base = (row_bias_ptr + m.to(tl.int64) * MAX_ROWS) if ROW_BIAS_2D else row_bias_ptr
                rb = tl.load(rb_base + n_offs, mask=n_mask, other=-float("inf"))
                valid_n = n_mask & (rb > -float("inf"))
                scores = tl.where(valid_n, scores + rb, -float("inf"))
            else:
                valid_n = n_mask
                scores = tl.where(valid_n, scores, -float("inf"))
            m_ij = tl.max(scores, axis=0)
            m_new = tl.maximum(m_i, m_ij)
            alpha = tl.where((m_i > -float("inf")) & (m_new > -float("inf")), tl.exp(m_i - m_new), 0.0)
            p = tl.where(valid_n & (m_new > -float("inf")), tl.exp(scores - m_new), 0.0)
            l_i = l_i * alpha + tl.sum(p, axis=0)
            acc = acc * alpha + tl.sum(p[:, None] * v_tile, axis=0)
            m_i = m_new

        inv_l = tl.where(l_i > 0.0, 1.0 / tl.maximum(l_i, 1.0e-38), 0.0)
        out_vec = acc * inv_l
        lse = tl.where(
            l_i > 0.0, m_i + tl.log(tl.maximum(l_i, 1.0e-38)), -float("inf")
        )
        tl.store(
            out_mem_ptr + m * stride_o_m + q_h * stride_o_h + dv_offs,
            out_vec.to(out_mem_ptr.dtype.element_ty),
            mask=dv_mask,
        )
        tl.store(lse_mem_ptr + m * stride_lse_m + q_h, lse)

    @triton.jit
    def _uam_lse_merge_kernel(
        o_ctx_ptr,
        lse_ctx_ptr,
        o_mem_ptr,
        lse_mem_ptr,
        stride_oc_m,
        stride_oc_h,
        stride_lc_m,
        stride_om_m,
        stride_om_h,
        stride_lm_m,
        V_HEAD_DIM: tl.constexpr,
        BLOCK_DV: tl.constexpr,
        UPDATE_LSE: tl.constexpr,
    ) -> None:
        """Zero-atomic in-place online LSE combine.

        Bit-exact identity (zero writes to ``o_ctx_ptr``) when ``lse_mem == -inf``.
        """
        m = tl.program_id(0)
        h = tl.program_id(1)
        lm = tl.load(lse_mem_ptr + m * stride_lm_m + h)
        if lm == -float("inf"):
            return
        lc = tl.load(lse_ctx_ptr + m * stride_lc_m + h)
        m_val = tl.maximum(lc, lm)
        w_ctx = tl.where(lc > -float("inf"), tl.exp(lc - m_val), 0.0)
        w_mem = tl.exp(lm - m_val)
        denom = tl.maximum(w_ctx + w_mem, 1.0e-38)

        dv_offs = tl.arange(0, BLOCK_DV)
        dv_mask = dv_offs < V_HEAD_DIM
        oc_ptrs = o_ctx_ptr + m * stride_oc_m + h * stride_oc_h + dv_offs
        om_ptrs = o_mem_ptr + m * stride_om_m + h * stride_om_h + dv_offs
        o_ctx = tl.load(oc_ptrs, mask=dv_mask, other=0.0).to(tl.float32)
        o_mem = tl.load(om_ptrs, mask=dv_mask, other=0.0).to(tl.float32)
        merged = (w_ctx * o_ctx + w_mem * o_mem) / denom
        tl.store(oc_ptrs, merged.to(o_ctx_ptr.dtype.element_ty), mask=dv_mask)
        if UPDATE_LSE:
            tl.store(lse_ctx_ptr + m * stride_lc_m + h, m_val + tl.log(denom))


def uam_mem_attn(
    q: torch.Tensor,
    keys: torch.Tensor,
    values: torch.Tensor,
    lengths: torch.Tensor,
    slot_map: torch.Tensor,
    gains: torch.Tensor | None,
    scale: float,
    *,
    k_scales: torch.Tensor | None = None,
    v_scales: torch.Tensor | None = None,
    row_gain_bias: torch.Tensor | None = None,
    out_mem: torch.Tensor | None = None,
    lse_mem: torch.Tensor | None = None,
    block_n: int = 16,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Dispatch ``_uam_mem_attn_kernel`` on GPU or exact CPU reference on CPU."""
    if not q.is_cuda or not HAS_TRITON:
        o, lse = uam_mem_attn_cpu_ref(
            q, keys, values, lengths, slot_map, gains, scale,
            k_scales=k_scales, v_scales=v_scales, row_gain_bias=row_gain_bias,
        )
        if out_mem is not None:
            out_mem.copy_(o)
            o = out_mem
        if lse_mem is not None:
            lse_mem.copy_(lse)
            lse = lse_mem
        return o, lse

    M, H_q, D_k = q.shape
    H_kv = keys.shape[2]
    D_v = values.shape[3]
    if out_mem is None:
        out_mem = torch.empty((M, H_q, D_v), dtype=q.dtype, device=q.device)
    if lse_mem is None:
        lse_mem = torch.empty((M, H_q), dtype=torch.float32, device=q.device)
    kv_int8 = k_scales is not None and v_scales is not None
    ks = k_scales if kv_int8 else keys
    vs = v_scales if kv_int8 else values
    g_ptr = gains if gains is not None else lse_mem
    use_rb = row_gain_bias is not None
    rb_2d = use_rb and row_gain_bias.ndim == 2
    rb_ptr = row_gain_bias if use_rb else lse_mem
    eff_bn = 8 if (D_k >= 256 and block_n > 8) else block_n
    _uam_mem_attn_kernel[(M, H_q)](
        q, keys, values, ks, vs, lengths, slot_map, g_ptr, rb_ptr, out_mem, lse_mem,
        q.stride(0), q.stride(1),
        out_mem.stride(0), out_mem.stride(1), lse_mem.stride(0),
        float(scale),
        HAS_GAINS=gains is not None,
        USE_ROW_BIAS=use_rb,
        ROW_BIAS_2D=rb_2d,
        KV_INT8=kv_int8,
        NUM_KV_HEADS=H_kv,
        GROUP_SIZE=H_q // H_kv,
        HEAD_DIM=D_k,
        V_HEAD_DIM=D_v,
        BLOCK_N=eff_bn,
        BLOCK_D=_next_pow2(D_k),
        BLOCK_DV=_next_pow2(D_v),
        MAX_ROWS=keys.shape[1],
        num_warps=4,
        num_stages=1,
    )
    return out_mem, lse_mem


def uam_lse_merge(
    o_ctx: torch.Tensor,
    lse_ctx: torch.Tensor,
    o_mem: torch.Tensor,
    lse_mem: torch.Tensor,
    *,
    update_lse: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Dispatch ``_uam_lse_merge_kernel`` in-place on GPU or CPU reference on CPU."""
    if not o_ctx.is_cuda or not HAS_TRITON:
        return uam_lse_merge_cpu_ref(
            o_ctx, lse_ctx, o_mem, lse_mem, in_place=True, update_lse=update_lse
        )
    M, H_q, D_v = o_ctx.shape
    _uam_lse_merge_kernel[(M, H_q)](
        o_ctx, lse_ctx, o_mem, lse_mem,
        o_ctx.stride(0), o_ctx.stride(1), lse_ctx.stride(0),
        o_mem.stride(0), o_mem.stride(1), lse_mem.stride(0),
        V_HEAD_DIM=D_v,
        BLOCK_DV=_next_pow2(D_v),
        UPDATE_LSE=update_lse,
        num_warps=2,
        num_stages=1,
    )
    return o_ctx, lse_ctx


# ---------------------------------------------------------------------------
# Dual-architecture offline Triton compiler verification
# ---------------------------------------------------------------------------

def _parse_amdgcn_resources(asm: str) -> dict[str, int]:
    def grab(pat: str, default: int = 0) -> int:
        m = re.search(pat, asm)
        return int(m.group(1)) if m else default

    return {
        "vgpr": grab(r"\.vgpr_count:\s*(\d+)", -1),
        "sgpr": grab(r"\.sgpr_count:\s*(\d+)", -1),
        "vgpr_spill": grab(r"\.vgpr_spill_count:\s*(\d+)", 0),
        "sgpr_spill": grab(r"\.sgpr_spill_count:\s*(\d+)", 0),
        "scratch_bytes": grab(r"\.private_segment_fixed_size:\s*(\d+)", 0),
        "lds_bytes": grab(r"\.group_segment_fixed_size:\s*(\d+)", 0),
    }


def compile_uam_kernels_offline(
    targets: tuple[tuple[str, str, int], ...] = (
        ("hip", "gfx908", 64),   # MI100 Wave64
        ("hip", "gfx1030", 32),  # V620 Wave32
    ),
    head_configs: tuple[tuple[str, int, int, int, int, str], ...] = (
        ("gqa_32q_8kv_d128_fp16", 32, 8, 128, 128, "fp16"),
        ("qsa_16q_2kv_d256_fp16", 16, 2, 256, 256, "fp16"),
        ("qsa_16q_2kv_d256_int8", 16, 2, 256, 256, "int8"),
        ("dsa_16q_1kv_d256_fp16", 16, 1, 256, 256, "fp16"),
    ),
    block_n: int = 16,
    num_warps: int = 4,
) -> list[dict[str, Any]]:
    """Compile both UAM Triton kernels offline for each ``(backend, arch, warp_size)`` target."""
    if not HAS_TRITON:
        raise RuntimeError("Triton is required for compile_uam_kernels_offline()")
    from triton.backends.compiler import GPUTarget

    reports: list[dict[str, Any]] = []
    for backend, arch, warp_size in targets:
        target = GPUTarget(backend, arch, warp_size)
        for cfg_name, h_q, h_kv, d_k, d_v, kv_kind in head_configs:
            kv_int8 = kv_kind == "int8"
            kv_ptr = "*i8" if kv_int8 else "*fp16"
            sig_attn = {
                "q_ptr": "*fp16", "keys_ptr": kv_ptr, "values_ptr": kv_ptr,
                "k_scale_ptr": "*fp32" if kv_int8 else kv_ptr,
                "v_scale_ptr": "*fp32" if kv_int8 else kv_ptr,
                "lengths_ptr": "*i32", "slot_map_ptr": "*i32", "gains_ptr": "*fp32",
                "row_bias_ptr": "*fp32",
                "out_mem_ptr": "*fp16", "lse_mem_ptr": "*fp32",
                "stride_q_m": "i32", "stride_q_h": "i32",
                "stride_o_m": "i32", "stride_o_h": "i32", "stride_lse_m": "i32",
                "scale": "fp32",
            }
            eff_bn = 8 if (d_k >= 256 and block_n > 8) else block_n
            for use_rb in (False, True):
                cx_attn = {
                    "HAS_GAINS": True,
                    "USE_ROW_BIAS": use_rb,
                    "ROW_BIAS_2D": use_rb,
                    "KV_INT8": kv_int8,
                    "NUM_KV_HEADS": h_kv,
                    "GROUP_SIZE": h_q // h_kv,
                    "HEAD_DIM": d_k, "V_HEAD_DIM": d_v,
                    "BLOCK_N": eff_bn, "BLOCK_D": _next_pow2(d_k), "BLOCK_DV": _next_pow2(d_v),
                    "MAX_ROWS": 128,
                }
                ck_attn = triton.compile(
                    triton.compiler.ASTSource(fn=_uam_mem_attn_kernel, signature=sig_attn, constexprs=cx_attn),
                    target=target,
                    options={"num_warps": num_warps, "num_stages": 1},
                )
                res_attn = _parse_amdgcn_resources(ck_attn.asm.get("amdgcn", ""))
                tag = f"{cfg_name}_rb{int(use_rb)}"
                reports.append({"arch": arch, "warp_size": warp_size, "kernel": "_uam_mem_attn_kernel", "config": tag, **res_attn})

            # Compile merge kernel once per distinct D_v per arch
            if cfg_name in ("gqa_32q_8kv_d128_fp16", "qsa_16q_2kv_d256_fp16"):
                sig_m = {
                    "o_ctx_ptr": "*fp16", "lse_ctx_ptr": "*fp32",
                    "o_mem_ptr": "*fp16", "lse_mem_ptr": "*fp32",
                    "stride_oc_m": "i32", "stride_oc_h": "i32", "stride_lc_m": "i32",
                    "stride_om_m": "i32", "stride_om_h": "i32", "stride_lm_m": "i32",
                }
                cx_m = {"V_HEAD_DIM": d_v, "BLOCK_DV": _next_pow2(d_v), "UPDATE_LSE": False}
                ck_m = triton.compile(
                    triton.compiler.ASTSource(fn=_uam_lse_merge_kernel, signature=sig_m, constexprs=cx_m),
                    target=target,
                    options={"num_warps": 2, "num_stages": 1},
                )
                res_m = _parse_amdgcn_resources(ck_m.asm.get("amdgcn", ""))
                reports.append({"arch": arch, "warp_size": warp_size, "kernel": "_uam_lse_merge_kernel", "config": f"dv{d_v}_fp16", **res_m})
    return reports
