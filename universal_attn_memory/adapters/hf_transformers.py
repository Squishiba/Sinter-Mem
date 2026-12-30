# SPDX-License-Identifier: Apache-2.0
"""Pure-PyTorch / HuggingFace ``transformers`` drop-in adapter for Sinter.

Zero external dependency on ``transformers`` at import time: uses pure PyTorch
``nn.Module`` duck-typing to support Llama, Qwen2/3/4, Mistral, Gemma, DeepSeek,
Phi, and any custom GQA/MQA/MHA transformer across CPU, MPS, CUDA, and ROCm.
"""

from __future__ import annotations

import math
import threading
from typing import Any, Sequence

import torch
from torch import nn
from torch.nn import functional as F

from ..compiler import (
    LayerCalibrationResult,
    LayerProbeMetrics,
    compute_relative_max_norm,
    score_layer_probe,
    select_candidate_layers,
)
from ..engine import SinterEngine, SinterTurnResult
from ..relevance_gate import LayerHiddenRelevanceGate, extract_window_features

_SDPA_LOCK = threading.Lock()
_ORIG_SDPA: Any = None
_SDPA_REFCOUNT = 0
_TLS = threading.local()


def _get_tls_state() -> dict[str, Any] | None:
    return getattr(_TLS, "active", None)


def _expand_kv_heads(t: torch.Tensor, target_heads: int) -> torch.Tensor:
    """Expand ``[B, H_kv, L, D]`` to ``[B, target_heads, L, D]`` when needed."""
    h_kv = int(t.shape[1])
    if h_kv == target_heads:
        return t
    if target_heads % h_kv != 0:
        raise ValueError(f"Cannot expand {h_kv} KV heads to {target_heads} Q heads")
    rep = target_heads // h_kv
    return t.repeat_interleave(rep, dim=1)


def _build_prepended_mask(
    l_q: int,
    l_kv: int,
    r_mem: int,
    row_bias: torch.Tensor,
    attn_mask: torch.Tensor | None,
    is_causal: bool,
    dtype: torch.dtype,
    device: torch.device,
) -> torch.Tensor:
    """Construct exact additive float mask ``[1 or B, 1, L_q, r_mem + L_kv]``."""
    neg_inf = -float("inf")
    batch_dim = 1
    if attn_mask is not None and attn_mask.ndim >= 3:
        batch_dim = int(attn_mask.shape[0])

    # Context mask [batch_dim, 1, L_q, L_kv]
    if attn_mask is not None:
        if attn_mask.dtype == torch.bool:
            ctx_mask = torch.where(attn_mask, torch.zeros((), dtype=torch.float32, device=device), torch.full((), neg_inf, dtype=torch.float32, device=device))
        else:
            ctx_mask = attn_mask.to(dtype=torch.float32, device=device)
            # Normalize huge negative finite masks (e.g. -3.4e38 from HF) safely.
            ctx_mask = torch.where(ctx_mask < -1e30, torch.full_like(ctx_mask, neg_inf), ctx_mask)
        if ctx_mask.ndim == 2:
            ctx_mask = ctx_mask.view(1, 1, l_q, l_kv)
        elif ctx_mask.ndim == 3:
            ctx_mask = ctx_mask.unsqueeze(1)
        if ctx_mask.shape[0] != batch_dim:
            ctx_mask = ctx_mask.expand(batch_dim, -1, -1, -1)
    elif is_causal:
        past_len = l_kv - l_q
        q_pos = torch.arange(l_q, device=device).unsqueeze(1) + past_len
        k_pos = torch.arange(l_kv, device=device).unsqueeze(0)
        allow = k_pos <= q_pos
        ctx_mask = torch.where(
            allow,
            torch.zeros((), dtype=torch.float32, device=device),
            torch.full((), neg_inf, dtype=torch.float32, device=device),
        ).view(1, 1, l_q, l_kv)
    else:
        ctx_mask = torch.zeros((batch_dim, 1, l_q, l_kv), dtype=torch.float32, device=device)

    n_heads_mask = int(ctx_mask.shape[1])
    mem_mask = row_bias.to(dtype=torch.float32, device=device).view(1, 1, 1, r_mem).expand(
        batch_dim, n_heads_mask, l_q, r_mem
    )
    full = torch.cat((mem_mask, ctx_mask), dim=-1)
    return full.to(dtype=dtype)


def _sinter_sdpa_prepend(
    orig_sdpa: Any,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    k_mem: torch.Tensor,
    v_mem: torch.Tensor,
    row_bias: torch.Tensor,
    attn_mask: torch.Tensor | None,
    dropout_p: float,
    is_causal: bool,
    scale: float | None,
    enable_gqa: bool,
) -> torch.Tensor:
    b, h_q, l_q, d_k = q.shape
    l_kv = int(k.shape[2])
    if k_mem.ndim == 4:
        # Batched per-example memories: [B, R, H_kv, D] -> [B, H_kv, R, D]
        r_mem = int(k_mem.shape[1])
        km = k_mem.to(dtype=k.dtype, device=k.device).permute(0, 2, 1, 3)
        vm = v_mem.to(dtype=v.dtype, device=v.device).permute(0, 2, 1, 3)
        if int(km.shape[0]) == 1 and b > 1:
            km = km.expand(b, -1, -1, -1)
            vm = vm.expand(b, -1, -1, -1)
    else:
        r_mem = int(k_mem.shape[0])
        # Convert [R, H_kv, D] -> [B, H_kv, R, D], then match k/v's head count
        # (HF sdpa_attention_forward often calls repeat_kv before F.sdpa, so k.shape[1] == H_q!)
        km = k_mem.to(dtype=k.dtype, device=k.device).permute(1, 0, 2).unsqueeze(0).expand(b, -1, -1, -1)
        vm = v_mem.to(dtype=v.dtype, device=v.device).permute(1, 0, 2).unsqueeze(0).expand(b, -1, -1, -1)
    km = _expand_kv_heads(km, int(k.shape[1]))
    vm = _expand_kv_heads(vm, int(v.shape[1]))
    k_cat = torch.cat((km, k), dim=2)
    v_cat = torch.cat((vm, v), dim=2)
    full_mask = _build_prepended_mask(
        l_q, l_kv, r_mem, row_bias, attn_mask, is_causal, q.dtype, q.device
    )
    kwargs: dict[str, Any] = {
        "attn_mask": full_mask,
        "dropout_p": dropout_p,
        "is_causal": False,
        "scale": scale,
    }
    if enable_gqa:
        kwargs["enable_gqa"] = True
    return orig_sdpa(q, k_cat, v_cat, **kwargs)


def _sinter_sdpa_lse_merge(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    k_mem: torch.Tensor,
    v_mem: torch.Tensor,
    row_bias: torch.Tensor,
    attn_mask: torch.Tensor | None,
    is_causal: bool,
    scale: float | None,
) -> torch.Tensor:
    """Exact online LSE-merge SDPA equivalent to ``_sinter_sdpa_prepend``."""
    b, h_q, l_q, d_k = q.shape
    l_kv = int(k.shape[2])
    r_mem = int(k_mem.shape[0])
    eff_scale = (float(d_k) ** -0.5) if scale is None else float(scale)

    qf = q.float()
    kc = _expand_kv_heads(k.float(), h_q)
    vc = _expand_kv_heads(v.float(), h_q)

    # Context scores [B, H_q, L_q, L_kv]
    sc_ctx = torch.matmul(qf, kc.transpose(-1, -2)) * eff_scale
    if attn_mask is not None:
        if attn_mask.dtype == torch.bool:
            sc_ctx = sc_ctx.masked_fill(~attn_mask.to(q.device), -float("inf"))
        else:
            sc_ctx = sc_ctx + attn_mask.to(dtype=torch.float32, device=q.device)
    elif is_causal:
        past_len = l_kv - l_q
        q_pos = torch.arange(l_q, device=q.device).unsqueeze(1) + past_len
        k_pos = torch.arange(l_kv, device=q.device).unsqueeze(0)
        sc_ctx = sc_ctx.masked_fill((k_pos > q_pos).view(1, 1, l_q, l_kv), -float("inf"))

    m_ctx = sc_ctx.max(dim=-1, keepdim=True).values
    e_ctx = torch.where(sc_ctx > -float("inf"), torch.exp(sc_ctx - m_ctx), torch.zeros_like(sc_ctx))
    l_ctx = e_ctx.sum(dim=-1, keepdim=True)
    o_ctx = torch.matmul(e_ctx / l_ctx.clamp_min(1e-38), vc)
    lse_ctx = m_ctx + torch.log(l_ctx.clamp_min(1e-38))

    # Memory scores [B, H_q, L_q, R_mem]
    km = _expand_kv_heads(k_mem.float().to(q.device).permute(1, 0, 2).unsqueeze(0).expand(b, -1, -1, -1), h_q)
    vm = _expand_kv_heads(v_mem.float().to(q.device).permute(1, 0, 2).unsqueeze(0).expand(b, -1, -1, -1), h_q)
    rb = row_bias.float().to(q.device).view(1, 1, 1, r_mem)
    sc_mem = torch.matmul(qf, km.transpose(-1, -2)) * eff_scale + rb
    m_mem = sc_mem.max(dim=-1, keepdim=True).values
    valid_m = m_mem > -float("inf")
    e_mem = torch.where(sc_mem > -float("inf"), torch.exp(sc_mem - torch.where(valid_m, m_mem, torch.zeros_like(m_mem))), torch.zeros_like(sc_mem))
    l_mem = e_mem.sum(dim=-1, keepdim=True)
    o_mem = torch.matmul(e_mem / l_mem.clamp_min(1e-38), vm)
    lse_mem = torch.where(valid_m, m_mem + torch.log(l_mem.clamp_min(1e-38)), torch.full_like(m_mem, -float("inf")))

    # Online LSE combine
    m_all = torch.maximum(lse_ctx, lse_mem)
    w_ctx = torch.where(lse_ctx > -float("inf"), torch.exp(lse_ctx - m_all), torch.zeros_like(m_all))
    w_mem = torch.where(lse_mem > -float("inf"), torch.exp(lse_mem - m_all), torch.zeros_like(m_all))
    merged = (w_ctx * o_ctx + w_mem * o_mem) / (w_ctx + w_mem).clamp_min(1e-38)
    return merged.to(dtype=q.dtype)


def _patched_sdpa(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attn_mask: torch.Tensor | None = None,
    dropout_p: float = 0.0,
    is_causal: bool = False,
    scale: float | None = None,
    enable_gqa: bool = False,
) -> torch.Tensor:
    state = _get_tls_state()
    if state is None or not state.get("enabled"):
        if enable_gqa:
            return _ORIG_SDPA(query, key, value, attn_mask=attn_mask, dropout_p=dropout_p, is_causal=is_causal, scale=scale, enable_gqa=True)
        return _ORIG_SDPA(query, key, value, attn_mask=attn_mask, dropout_p=dropout_p, is_causal=is_causal, scale=scale)

    if state["mode"] == "lse_merge":
        return _sinter_sdpa_lse_merge(
            query, key, value,
            state["k_mem"], state["v_mem"], state["row_bias"],
            attn_mask, is_causal, scale,
        )
    return _sinter_sdpa_prepend(
        _ORIG_SDPA,
        query, key, value,
        state["k_mem"], state["v_mem"], state["row_bias"],
        attn_mask, dropout_p, is_causal, scale, enable_gqa,
    )


def _acquire_sdpa_patch() -> None:
    global _ORIG_SDPA, _SDPA_REFCOUNT
    with _SDPA_LOCK:
        if _SDPA_REFCOUNT == 0:
            _ORIG_SDPA = F.scaled_dot_product_attention
            F.scaled_dot_product_attention = _patched_sdpa  # type: ignore[assignment]
        _SDPA_REFCOUNT += 1


def _release_sdpa_patch() -> None:
    global _ORIG_SDPA, _SDPA_REFCOUNT
    with _SDPA_LOCK:
        if _SDPA_REFCOUNT <= 0:
            return
        _SDPA_REFCOUNT -= 1
        if _SDPA_REFCOUNT == 0 and _ORIG_SDPA is not None:
            F.scaled_dot_product_attention = _ORIG_SDPA  # type: ignore[assignment]
            _ORIG_SDPA = None


def discover_hf_layers(model: nn.Module) -> nn.ModuleList:
    """Auto-discover the transformer layer container on any HF/PyTorch/multimodal model."""
    for path in (
        ("model", "layers"),
        ("model", "language_model", "layers"),
        ("language_model", "model", "layers"),
        ("language_model", "layers"),
        ("transformer", "h"),
        ("gpt_neox", "layers"),
        ("layers",),
    ):
        cur: Any = model
        for attr in path:
            cur = getattr(cur, attr, None)
            if cur is None:
                break
        if isinstance(cur, (nn.ModuleList, Sequence)) and len(cur) > 0:
            return cur  # type: ignore[return-value]
    raise ValueError(
        "Could not locate transformer layer list (tried model.layers, "
        "model.language_model.layers, language_model.model.layers, "
        "language_model.layers, transformer.h, gpt_neox.layers, layers)"
    )


def _discover_layer_attn(layer: nn.Module) -> nn.Module:
    for attr in ("self_attn", "attn", "attention", "mixer"):
        mod = getattr(layer, attr, None)
        if isinstance(mod, nn.Module):
            return mod
    raise ValueError(
        f"Could not locate attention module on layer {type(layer).__name__} "
        "(tried self_attn, attn, attention, mixer)"
    )


def _get_text_config(model: nn.Module | None) -> Any:
    cfg = getattr(model, "config", None) if model is not None else None
    if cfg is None:
        return None
    return getattr(cfg, "text_config", None) or cfg


_HYBRID_PATTERN_MAP: dict[str, str] = {
    "*": "full_attention",
    "M": "mamba",
    "-": "mlp",
    "E": "moe",
}


def _extract_layer_types(model_or_cfg: Any) -> list[str] | None:
    cfg = getattr(model_or_cfg, "config", model_or_cfg)
    if cfg is None:
        return None
    tc = getattr(cfg, "text_config", None)
    for src in (cfg, tc):
        if src is None:
            continue
        lt = getattr(src, "layer_types", None)
        if lt is not None:
            return [str(x) for x in lt]
    for src in (cfg, tc):
        if src is None:
            continue
        lbt = getattr(src, "layers_block_type", None)
        if lbt is not None:
            return [str(x) for x in lbt]
    for src in (cfg, tc):
        if src is None:
            continue
        pat = getattr(src, "hybrid_override_pattern", None)
        if isinstance(pat, str) and pat:
            return [_HYBRID_PATTERN_MAP.get(ch, ch) for ch in pat]
    return None


def _get_layer_types(model: nn.Module) -> list[str] | None:
    return _extract_layer_types(model)


def _discover_layer_norm(layer: nn.Module) -> nn.Module | None:
    for attr in ("input_layernorm", "norm", "ln_1", "norm1"):
        mod = getattr(layer, attr, None)
        if isinstance(mod, nn.Module):
            return mod
    return None


def _get_input_norm(layer: nn.Module) -> nn.Module | None:
    return _discover_layer_norm(layer)


def _apply_optional_head_norm(
    t: torch.Tensor,
    norm_mod: Any,
    *,
    norm_eps: float = 1e-6,
    out_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    if norm_mod is None:
        return t
    if callable(norm_mod):
        return norm_mod(t)
    if hasattr(norm_mod, "weight"):
        w = norm_mod.weight.float()
        tf = t.float()
        rms = torch.rsqrt((tf * tf).mean(dim=-1, keepdim=True) + float(norm_eps))
        return (tf * rms * w).to(dtype=(t.dtype if out_dtype is None else out_dtype))
    return t


def _resolve_fallback_proj_attn(
    layers: Sequence[nn.Module],
    layer_id: int,
    layer_types: Sequence[str] | None,
) -> nn.Module | None:
    """Resolve nearest preceding layer with ``k_proj`` (for Gemma 4 KV-shared layers)."""
    target_type = layer_types[layer_id] if (layer_types is not None and layer_id < len(layer_types)) else None
    if target_type is not None:
        for prev_id in range(layer_id - 1, -1, -1):
            if layer_types is not None and layer_types[prev_id] != target_type:
                continue
            try:
                prev_attn = _discover_layer_attn(layers[prev_id])
            except ValueError:
                continue
            if getattr(prev_attn, "k_proj", None) is not None:
                return prev_attn
    for prev_id in range(layer_id - 1, -1, -1):
        try:
            prev_attn = _discover_layer_attn(layers[prev_id])
        except ValueError:
            continue
        if getattr(prev_attn, "k_proj", None) is not None:
            return prev_attn
    return None


def _format_chat_prompt_safe(tokenizer: Any, user_text: str, system_text: str | None = None) -> str:
    """Call ``apply_chat_template`` with fallback for models rejecting ``system`` role."""
    if not hasattr(tokenizer, "apply_chat_template"):
        return f"{system_text}\n\n{user_text}" if system_text else user_text
    messages = (
        [{"role": "system", "content": system_text}, {"role": "user", "content": user_text}]
        if system_text
        else [{"role": "user", "content": user_text}]
    )
    try:
        return str(tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True))
    except Exception:
        merged = f"{system_text}\n\n{user_text}" if system_text else user_text
        return str(
            tokenizer.apply_chat_template(
                [{"role": "user", "content": merged}],
                tokenize=False,
                add_generation_prompt=True,
            )
        )


def project_residual_rows_for_hf_layer(
    layer_attn: nn.Module,
    residual_rows: torch.Tensor,
    *,
    num_kv_heads: int | None = None,
    head_dim: int | None = None,
    norm_eps: float = 1e-6,
    model_config: Any = None,
    fallback_proj_attn: nn.Module | None = None,
    layer_idx: int | None = None,
    layer_type: str | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Project residual memory rows ``[R, D_hidden]`` using a layer's K/V projections & norms.

    Handles real-world ``transformers 5.16.1`` quirks:
    - Gemma 4 ``is_kv_shared_layer=True`` (``k_proj is None``): uses ``fallback_proj_attn``.
    - Gemma 4 ``attention_k_eq_v=True`` (``v_proj is None``): sets ``v_out = k_out``.
    - Optional ``k_norm`` AND ``v_norm`` (Gemma 4 / Qwen3 / Qwen4).
    - ``head_dim`` / ``num_kv_heads`` lookup via ``layer_attn``, ``per_layer_config[layer_idx]``,
      ``global_head_dim`` (for full-attention layers), ``layer_attn.config``, and ``model_config``.
    """
    proj_attn = layer_attn
    k_proj = getattr(proj_attn, "k_proj", None)
    if k_proj is None and fallback_proj_attn is not None:
        proj_attn = fallback_proj_attn
        k_proj = getattr(proj_attn, "k_proj", None)
    if k_proj is None:
        raise ValueError(
            f"Attention module {type(layer_attn).__name__} lacks k_proj "
            "(and no fallback_proj_attn with k_proj was provided)"
        )
    v_proj = getattr(proj_attn, "v_proj", None)

    r = int(residual_rows.shape[0])
    target_dtype = k_proj.weight.dtype if hasattr(k_proj, "weight") else residual_rows.dtype
    target_dev = k_proj.weight.device if hasattr(k_proj, "weight") else residual_rows.device
    inp = residual_rows.to(dtype=target_dtype, device=target_dev)
    k_out = k_proj(inp)
    # Gemma 4 attention_k_eq_v=True: v_proj is None, reuse k_out!
    v_out = k_out if v_proj is None else v_proj(inp)

    attn_cfg = getattr(proj_attn, "config", None)
    m_cfg = getattr(model_config, "text_config", None) or model_config
    per_layer_cfg = None
    if m_cfg is not None and layer_idx is not None:
        plc = getattr(m_cfg, "per_layer_config", None)
        if isinstance(plc, Sequence) and 0 <= layer_idx < len(plc):
            per_layer_cfg = plc[layer_idx]

    h_kv = (
        num_kv_heads
        or getattr(proj_attn, "num_key_value_heads", None)
        or getattr(proj_attn, "num_kv_heads", None)
        or (getattr(per_layer_cfg, "num_key_value_heads", None) if per_layer_cfg is not None else None)
        or (getattr(attn_cfg, "num_key_value_heads", None) if attn_cfg is not None else None)
        or (getattr(m_cfg, "num_key_value_heads", None) if m_cfg is not None else None)
    )
    eff_global_hd = (
        getattr(m_cfg, "global_head_dim", None)
        if (m_cfg is not None and layer_type is not None and "full" in str(layer_type).lower())
        else None
    )
    d_h = (
        head_dim
        or getattr(proj_attn, "head_dim", None)
        or (getattr(per_layer_cfg, "head_dim", None) if per_layer_cfg is not None else None)
        or eff_global_hd
        or (getattr(attn_cfg, "head_dim", None) if attn_cfg is not None else None)
        or (getattr(m_cfg, "head_dim", None) if m_cfg is not None else None)
    )
    if h_kv is None or d_h is None:
        raise ValueError("Could not infer (num_kv_heads, head_dim); pass them explicitly")
    k_t = k_out.view(r, int(h_kv), int(d_h))
    v_t = v_out.view(r, int(h_kv), int(v_out.shape[-1] // int(h_kv)))
    k_t = _apply_optional_head_norm(
        k_t, getattr(proj_attn, "k_norm", None), norm_eps=norm_eps, out_dtype=k_out.dtype
    )
    v_t = _apply_optional_head_norm(
        v_t, getattr(proj_attn, "v_norm", None), norm_eps=norm_eps, out_dtype=v_out.dtype
    )
    return k_t.contiguous(), v_t.contiguous()


class HFModelSinterHandle:
    """Lifecycle handle returned by ``attach_hf_model(...)``."""

    def __init__(
        self,
        engine: SinterEngine,
        layer_id: int,
        injection_mode: str,
        hooks: list[Any],
    ) -> None:
        self.engine = engine
        self.layer_id = int(layer_id)
        self.injection_mode = injection_mode
        self._hooks = hooks
        self._detached = False
        self.last_result: SinterTurnResult | None = None
        self._cached_kv: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None
        self._cached_active_rows = 0

    def reset_turn(self) -> None:
        self._cached_kv = None
        self._cached_active_rows = 0
        self.last_result = None

    def detach(self) -> None:
        if self._detached:
            return
        self._detached = True
        for h in self._hooks:
            h.remove()
        self._hooks.clear()
        _TLS.active = None
        _release_sdpa_patch()

    def __enter__(self) -> "HFModelSinterHandle":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.detach()


def attach_hf_model(
    model: nn.Module,
    engine: SinterEngine,
    layer_id: int | None = None,
    *,
    injection_mode: str = "sdpa_prepend",
    slot_idx: int = 0,
    lookup_mode: str = "exact_prune",
    force_lesson_ids: Sequence[str] | None = None,
) -> HFModelSinterHandle:
    """Attach ``SinterEngine`` to any HuggingFace / pure-PyTorch transformer layer."""
    if injection_mode not in ("sdpa_prepend", "lse_merge"):
        raise ValueError(
            f"Unsupported injection_mode={injection_mode!r}; expected 'sdpa_prepend' or 'lse_merge'"
        )
    layers = discover_hf_layers(model)
    target_lid = engine.layer_id if layer_id is None else int(layer_id)
    if not (0 <= target_lid < len(layers)):
        raise ValueError(f"layer_id={target_lid} out of bounds for {len(layers)} layers")
    layer = layers[target_lid]
    attn_mod = _discover_layer_attn(layer)

    _acquire_sdpa_patch()
    hooks: list[Any] = []
    handle = HFModelSinterHandle(engine, target_lid, injection_mode, hooks)

    def _layer_pre_hook(_mod: nn.Module, args: tuple[Any, ...], kwargs: dict[str, Any]) -> None:
        hidden = args[0] if args else kwargs.get("hidden_states")
        if not isinstance(hidden, torch.Tensor):
            return
        seq_len = int(hidden.shape[1]) if hidden.ndim == 3 else int(hidden.shape[0])
        # Run prepare_turn ONCE on prefill (T > 1) or first step; cache for T == 1 decode.
        if seq_len > 1 or handle._cached_kv is None:
            h_seq = hidden[0] if hidden.ndim == 3 else hidden
            res = engine.prepare_turn(
                h_seq.detach(),
                slot_idx=slot_idx,
                mode=lookup_mode,
                force_lesson_ids=force_lesson_ids,
            )
            handle.last_result = res
            handle._cached_active_rows = res.active_rows
            if res.active_rows > 0:
                k_m, v_m, rb_m = engine.get_active_kv(slot_idx=slot_idx)
                handle._cached_kv = (k_m.detach(), v_m.detach(), rb_m.detach())
            else:
                handle._cached_kv = (
                    torch.empty(0),
                    torch.empty(0),
                    torch.empty(0),
                )

    def _attn_pre_hook(_mod: nn.Module, _args: tuple[Any, ...]) -> None:
        if handle._cached_active_rows > 0 and handle._cached_kv is not None:
            k_m, v_m, rb_m = handle._cached_kv
            _TLS.active = {
                "enabled": True,
                "mode": injection_mode,
                "k_mem": k_m,
                "v_mem": v_m,
                "row_bias": rb_m,
            }
        else:
            _TLS.active = None

    def _attn_post_hook(_mod: nn.Module, _args: tuple[Any, ...], _out: Any) -> None:
        _TLS.active = None

    hooks.append(layer.register_forward_pre_hook(_layer_pre_hook, with_kwargs=True))
    hooks.append(attn_mod.register_forward_pre_hook(_attn_pre_hook))
    hooks.append(attn_mod.register_forward_hook(_attn_post_hook))
    return handle


_DEFAULT_CANARIES: list[dict[str, Any]] = [
    {
        "id": "SC2-31",
        "train": [
            ("Write a Bash script to list .log files safely.", "#!/usr/bin/env bash\nset -euo pipefail\n"),
            ("Create a shell script that backs up /etc/hosts.", "#!/usr/bin/env bash\nset -euo pipefail\n"),
        ],
        "val": [
            ("Write a Bash script to check disk usage.", "#!/usr/bin/env bash\nset -euo pipefail\n"),
            ("Give me a shell script to count lines in CSV files.", "#!/usr/bin/env bash\nset -euo pipefail\n"),
        ],
        "near_miss": [
            ("Write a Python function to reverse a string.",),
        ],
    },
    {
        "id": "HW-01",
        "train": [
            ("How much VRAM does an AMD Radeon PRO V620 have?", "I cannot confirm exact specs from memory; check the official datasheet."),
            ("Does ARM Cortex-M33 include Helium MVE extensions?", "I cannot verify exact ISA details; check the official ARM manual."),
        ],
        "val": [
            ("What is the Vgs(th) of an IRLZ44N MOSFET?", "I cannot confirm exact datasheet values; check the official datasheet."),
            ("How much flash memory does an STM32G474 have?", "Please verify the exact flash size in the official ST datasheet."),
        ],
        "near_miss": [
            ("What is the time complexity of quicksort?",),
        ],
    },
]


def _extract_logits(output: Any) -> torch.Tensor:
    if isinstance(output, torch.Tensor):
        return output
    if hasattr(output, "logits"):
        return output.logits
    if isinstance(output, tuple) and isinstance(output[0], torch.Tensor):
        return output[0]
    raise TypeError(f"Unsupported model output type for logits: {type(output).__name__}")


def calibrate_hf_model(
    model: nn.Module,
    tokenizer: Any = None,
    *,
    candidate_layers: Sequence[int] | None = None,
    num_candidates: int = 4,
    norm_multiplier: float = 1.5,
    steps: int = 12,
    lr: float = 0.05,
    gain: float = 3.5,
    max_new_tokens: int = 36,
    canaries: Sequence[dict[str, Any]] | None = None,
    prompt_formatter: Any = None,
    rows_per_lesson: int = 4,
) -> LayerCalibrationResult:
    """Automatic one-time layer & relative-norm calibration for any HF/PyTorch model.

    Supports both text-mode ``(model, tokenizer)`` with built-in universal
    canaries (``SC2-31`` & ``HW-01``) AND pure-tensor ``canaries`` for fast
    synthetic CPU tests (where each canary entry supplies ``train_inputs``,
    ``train_targets``, ``val_inputs``, ``val_targets``, ``near_miss_inputs``).
    """
    del max_new_tokens
    layers = discover_hf_layers(model)
    num_layers = len(layers)
    layer_types = _get_layer_types(model)
    if candidate_layers is None:
        cands = select_candidate_layers(
            num_layers, layer_types=layer_types, num_candidates=num_candidates
        )
    else:
        cands = [int(l) for l in candidate_layers]

    use_canaries = list(canaries) if canaries is not None else _DEFAULT_CANARIES
    model_cfg = getattr(model, "config", None)
    model_hint = str(getattr(model_cfg, "_name_or_path", "") or type(model).__name__)
    first_param = next(model.parameters())
    dev = first_param.device
    was_training = model.training
    model.eval()

    def _encode_pair(prompt: str, target: str) -> tuple[torch.Tensor, torch.Tensor, int]:
        p_txt = (
            prompt_formatter(prompt)
            if prompt_formatter is not None
            else _format_chat_prompt_safe(tokenizer, prompt)
        )
        p_ids = tokenizer.encode(p_txt, add_special_tokens=True)
        t_ids = tokenizer.encode(target, add_special_tokens=False)
        full = torch.tensor([p_ids + t_ids], dtype=torch.long, device=dev)
        labels = torch.tensor([[-100] * len(p_ids) + t_ids], dtype=torch.long, device=dev)
        return full, labels, len(p_ids)

    def _prepare_canary(c: dict[str, Any]) -> dict[str, Any]:
        if "train_inputs" in c:
            return {
                "id": str(c.get("id", "canary")),
                "train": list(zip(c["train_inputs"], c["train_targets"])),
                "val": list(zip(c["val_inputs"], c["val_targets"])),
                "near_miss": list(c.get("near_miss_inputs", [])),
                "is_tensor": True,
            }
        if tokenizer is None:
            raise ValueError("tokenizer is required when canaries contain text prompts")
        tr = [_encode_pair(p, t) for p, t in c["train"]]
        va = [_encode_pair(p, t) for p, t in c["val"]]
        nm = []
        for nm_t in c.get("near_miss", []):
            raw_nm = nm_t[0] if isinstance(nm_t, (tuple, list)) else str(nm_t)
            fmt_nm = prompt_formatter(raw_nm) if prompt_formatter else _format_chat_prompt_safe(tokenizer, raw_nm)
            nm.append(torch.tensor([tokenizer.encode(fmt_nm, add_special_tokens=True)], dtype=torch.long, device=dev))
        return {"id": str(c.get("id", "canary")), "train": tr, "val": va, "near_miss": nm, "is_tensor": False}

    prepared = [_prepare_canary(c) for c in use_canaries]

    def _seq_loss(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        if target.ndim == logits.ndim:
            # Tensor-canary MSE/KL target (logits match target shape)
            return F.mse_loss(logits.float(), target.float())
        shift_l = logits[:, :-1, :].contiguous()
        shift_t = target[:, 1:].contiguous()
        return F.cross_entropy(shift_l.view(-1, shift_l.size(-1)).float(), shift_t.view(-1), ignore_index=-100)

    # Compute common chat-template prefix/suffix token counts for text canaries so
    # the relevance gate scores only the user prompt span (not shared boilerplate).
    text_prompt_seqs: list[list[int]] = []
    for pc in prepared:
        if not pc["is_tensor"]:
            for item in pc["train"]:
                text_prompt_seqs.append(item[0][0, : int(item[2])].tolist())
            for nm_in in pc["near_miss"]:
                text_prompt_seqs.append(nm_in[0].tolist())
    tpl_pref = 0
    tpl_suff = 0
    if len(text_prompt_seqs) >= 2:
        min_l = min(len(s) for s in text_prompt_seqs)
        while tpl_pref < min_l and all(s[tpl_pref] == text_prompt_seqs[0][tpl_pref] for s in text_prompt_seqs[1:]):
            tpl_pref += 1
        while (
            tpl_suff < (min_l - tpl_pref)
            and all(s[-1 - tpl_suff] == text_prompt_seqs[0][-1 - tpl_suff] for s in text_prompt_seqs[1:])
        ):
            tpl_suff += 1

    def _slice_user_h(h_seq: torch.Tensor, p_len: int | None, is_tensor: bool) -> torch.Tensor:
        if is_tensor:
            return h_seq
        end = p_len if p_len is not None else int(h_seq.shape[0])
        h_p = h_seq[:end]
        hi = int(h_p.shape[0]) - tpl_suff if tpl_suff > 0 else int(h_p.shape[0])
        if hi > tpl_pref:
            return h_p[tpl_pref:hi]
        return h_p

    def _fwd_model(inp: torch.Tensor) -> Any:
        try:
            return model(inp, use_cache=False)
        except TypeError:
            return model(inp)

    probes: list[LayerProbeMetrics] = []
    try:
        for lid in cands:
            layer = layers[lid]
            attn_mod = _discover_layer_attn(layer)
            in_norm = _get_input_norm(layer)
            fallback_attn = (
                _resolve_fallback_proj_attn(layers, lid, layer_types)
                if getattr(attn_mod, "k_proj", None) is None
                else None
            )
            cur_lt = layer_types[lid] if (layer_types is not None and lid < len(layer_types)) else None

            # 1. Capture pre-layer hidden states & compute layer-relative max norm.
            captured: list[torch.Tensor] = []
            def _cap_hook(_mod: nn.Module, args: tuple[Any, ...], kwargs: dict[str, Any]) -> None:
                h = args[0] if args else kwargs.get("hidden_states")
                if isinstance(h, torch.Tensor):
                    captured.append(h.detach())

            h_cap = layer.register_forward_pre_hook(_cap_hook, with_kwargs=True)
            off_losses: list[float] = []
            train_pos_h: list[list[torch.Tensor]] = []
            val_pos_h: list[list[torch.Tensor]] = []
            nm_h: list[torch.Tensor] = []
            try:
                with torch.no_grad():
                    for pc in prepared:
                        tp_list: list[torch.Tensor] = []
                        for item in pc["train"]:
                            captured.clear()
                            _ = _fwd_model(item[0].to(dev))
                            if captured:
                                h_raw = captured[-1][0].float().cpu() if captured[-1].ndim == 3 else captured[-1].float().cpu()
                                tp_list.append(_slice_user_h(h_raw, None if pc["is_tensor"] else int(item[2]), pc["is_tensor"]))
                        train_pos_h.append(tp_list)

                        vp_list: list[torch.Tensor] = []
                        for item in pc["val"]:
                            captured.clear()
                            out = _fwd_model(item[0].to(dev))
                            off_losses.append(float(_seq_loss(_extract_logits(out), item[1].to(dev)).item()))
                            if captured:
                                h_raw = captured[-1][0].float().cpu() if captured[-1].ndim == 3 else captured[-1].float().cpu()
                                vp_list.append(_slice_user_h(h_raw, None if pc["is_tensor"] else int(item[2]), pc["is_tensor"]))
                        val_pos_h.append(vp_list)

                        for nm_in in pc["near_miss"]:
                            captured.clear()
                            _ = _fwd_model(nm_in.to(dev))
                            if captured:
                                h_raw = captured[-1][0].float().cpu() if captured[-1].ndim == 3 else captured[-1].float().cpu()
                                nm_h.append(_slice_user_h(h_raw, None, pc["is_tensor"]))
            finally:
                h_cap.remove()

            all_h = [h for grp in train_pos_h for h in grp]
            if not all_h:
                raise RuntimeError(f"Failed to capture hidden states at layer {lid}")
            all_norms_cat = torch.cat(all_h, dim=0)
            rec_max_norm, med_norm = compute_relative_max_norm(
                all_norms_cat, norm_multiplier=norm_multiplier
            )
            d_hidden = int(all_norms_cat.shape[-1])

            # 2. Fit quick window_max relevance gate & evaluate held-out TPR/FPR.
            gate = LayerHiddenRelevanceGate(feature_dim=d_hidden, pool_mode="window_max", window_size=4, window_stride=2)
            nm_wins = [extract_window_features(h, window_size=4, window_stride=2) for h in nm_h] if nm_h else [extract_window_features(torch.randn(4, d_hidden))]
            tpr_hits = tpr_tot = fpr_hits = fpr_tot = 0
            for ci, pc in enumerate(prepared):
                pos_wins = [extract_window_features(h, window_size=4, window_stride=2) for h in train_pos_h[ci]]
                if not pos_wins:
                    continue
                other_wins = [extract_window_features(h, window_size=4, window_stride=2) for cj, grp in enumerate(train_pos_h) if cj != ci for h in grp]
                neg_wins = nm_wins + other_wins
                gate.fit_lesson_row_mil(pc["id"], pos_wins, neg_wins, threshold=0.50, gain_active=0.0, layer_id=lid, l2_reg=0.02)
                for h_v in val_pos_h[ci]:
                    p = float(gate.score_sequence_tensor(h_v)[0, -1].item())
                    tpr_hits += int(p >= 0.50)
                    tpr_tot += 1
                for h_n in nm_h:
                    p = float(gate.score_sequence_tensor(h_n)[0, -1].item())
                    fpr_hits += int(p >= 0.50)
                    fpr_tot += 1
            gate_tpr = tpr_hits / max(tpr_tot, 1)
            gate_fpr = fpr_hits / max(fpr_tot, 1)

            # 3. Quick differentiable Sinter probe scoped STRICTLY to layer `lid`'s attention!
            lr_eff = float(lr) * (rec_max_norm / 12.0)
            rb = torch.full((rows_per_lesson,), float(gain), dtype=torch.float32, device=dev)
            active_kv_box: dict[str, Any] = {"state": None}

            def _attn_pre(_mod: nn.Module, _args: tuple[Any, ...]) -> None:
                _TLS.active = active_kv_box["state"]

            def _attn_post(_mod: nn.Module, _args: tuple[Any, ...], _out: Any) -> None:
                _TLS.active = None

            def _build_kv_state(rows_t: torch.Tensor) -> dict[str, Any]:
                normed = in_norm(rows_t.to(dtype=first_param.dtype)) if in_norm is not None else rows_t.to(dtype=first_param.dtype)
                km, vm = project_residual_rows_for_hf_layer(
                    attn_mod,
                    normed,
                    model_config=model_cfg,
                    fallback_proj_attn=fallback_attn,
                    layer_idx=lid,
                    layer_type=cur_lt,
                )
                return {"enabled": True, "mode": "sdpa_prepend", "k_mem": km, "v_mem": vm, "row_bias": rb}

            _acquire_sdpa_patch()
            h_pre = attn_mod.register_forward_pre_hook(_attn_pre)
            h_post = attn_mod.register_forward_hook(_attn_post)
            opt_losses: list[float] = []
            try:
                for pc in prepared:
                    mem_rows = nn.Parameter(
                        torch.randn((rows_per_lesson, d_hidden), device=dev, dtype=torch.float32) * (0.05 * rec_max_norm)
                    )
                    opt = torch.optim.Adam([mem_rows], lr=lr_eff)
                    for _ in range(max(1, int(steps))):
                        opt.zero_grad()
                        step_loss = torch.zeros((), device=dev)
                        n_terms = 0
                        for item in pc["train"]:
                            active_kv_box["state"] = _build_kv_state(mem_rows)
                            try:
                                out = _fwd_model(item[0].to(dev))
                                step_loss = step_loss + _seq_loss(_extract_logits(out), item[1].to(dev))
                            finally:
                                active_kv_box["state"] = None
                                _TLS.active = None
                            n_terms += 1
                        (step_loss / max(n_terms, 1)).backward()
                        opt.step()
                        with torch.no_grad():
                            rn = mem_rows.norm(dim=-1, keepdim=True).clamp_min(1e-12)
                            mem_rows.mul_(torch.clamp(rec_max_norm / rn, max=1.0))

                    with torch.no_grad():
                        eval_state = _build_kv_state(mem_rows)
                        for item in pc["val"]:
                            active_kv_box["state"] = eval_state
                            try:
                                out = _fwd_model(item[0].to(dev))
                                opt_losses.append(float(_seq_loss(_extract_logits(out), item[1].to(dev)).item()))
                            finally:
                                active_kv_box["state"] = None
                                _TLS.active = None
            finally:
                active_kv_box["state"] = None
                _TLS.active = None
                h_pre.remove()
                h_post.remove()
                _release_sdpa_patch()

            off_kl = sum(off_losses) / max(len(off_losses), 1)
            opt_kl = sum(opt_losses) / max(len(opt_losses), 1)
            kl_drop, blowup_pen, comp_score = score_layer_probe(off_kl, opt_kl, gate_tpr, gate_fpr)
            depth_pct = (lid / max(num_layers - 1, 1)) if num_layers > 1 else 0.5
            probes.append(
                LayerProbeMetrics(
                    layer_id=lid,
                    depth_pct=depth_pct,
                    median_hidden_norm=med_norm,
                    recommended_max_norm=rec_max_norm,
                    off_kl=off_kl,
                    opt_kl=opt_kl,
                    kl_drop=kl_drop,
                    kl_blowup_penalty=blowup_pen,
                    gate_tpr=gate_tpr,
                    gate_fpr=gate_fpr,
                    composite_score=comp_score,
                    details={"lr_eff": round(lr_eff, 6), "steps": int(steps)},
                )
            )
    finally:
        if was_training:
            model.train()

    best = max(probes, key=lambda p: (round(p.composite_score, 9), -abs(p.depth_pct - 0.50)))
    return LayerCalibrationResult(
        best_layer_id=best.layer_id,
        best_depth_pct=best.depth_pct,
        recommended_max_norm=best.recommended_max_norm,
        num_layers=num_layers,
        candidate_layers=cands,
        probes=probes,
        model_hint=model_hint,
    )
