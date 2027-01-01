# SPDX-License-Identifier: Apache-2.0
"""Unified KV + Mamba-2/SSM State-Snapshot Engine & Invisible Auto-Warmup.

Pure PyTorch + Python stdlib (zero hard dependency on ``transformers`` at import).
Key invariants:
- **Ephemeral Clean-Branch:** ``stack_onto_cache`` NEVER mutates ``base_cache``.
- **Single-System-Block Delimiter Stripping:** strips duplicate open/close chat
  headers when composing multiple snapshots and applies exact positive RoPE
  shifts ``delta = T_cur - start >= 0`` for attention layers.
- **Associative State Monoid (SSM/Mamba-2):** composes recurrent states exactly
  via ``S_out = a_bar * S_base + S_mem`` (with optional FP16 truncated SVD
  compression for large recurrent states).
- **Invisible Load-Time Auto-Warmup:** asynchronously caches snapshots keyed by
  ``(model_fingerprint, lesson_id, content_sha256)`` with pinned-first priority
  and zero startup blocking.
"""

from __future__ import annotations

from contextlib import contextmanager
import copy
from dataclasses import dataclass, field
import hashlib
import io
import json
import os
import pathlib
import threading
import time
from typing import TYPE_CHECKING, Any, Callable, Sequence

import torch
import torch.nn.functional as F

if TYPE_CHECKING:
    from .store import LessonStore


def content_sha256(text: str) -> str:
    """Return full lowercase SHA-256 hex digest of UTF-8 text."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def fingerprint_from_model_name(model_id: str) -> str:
    """Deterministic ``fp_<16hex>`` fingerprint derived from a model identifier string."""
    digest = hashlib.sha256(model_id.strip().lower().encode("utf-8")).hexdigest()[:16]
    return f"fp_{digest}"


@dataclass(frozen=True)
class ModelFingerprint:
    """Deterministic architectural fingerprint identifying snapshot-compatible models."""

    fingerprint: str
    model_id: str
    architecture: str
    num_layers: int
    hidden_size: int
    num_kv_heads: int
    head_dim: int
    has_ssm: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "fingerprint": self.fingerprint,
            "model_id": self.model_id,
            "architecture": self.architecture,
            "num_layers": int(self.num_layers),
            "hidden_size": int(self.hidden_size),
            "num_kv_heads": int(self.num_kv_heads),
            "head_dim": int(self.head_dim),
            "has_ssm": bool(self.has_ssm),
        }

    @classmethod
    def from_dict(cls, obj: dict[str, Any]) -> "ModelFingerprint":
        return cls(
            fingerprint=str(obj["fingerprint"]),
            model_id=str(obj.get("model_id", "")),
            architecture=str(obj.get("architecture", "")),
            num_layers=int(obj.get("num_layers", 0)),
            hidden_size=int(obj.get("hidden_size", 0)),
            num_kv_heads=int(obj.get("num_kv_heads", 0)),
            head_dim=int(obj.get("head_dim", 0)),
            has_ssm=bool(obj.get("has_ssm", False)),
        )


def _unwrap_text_config(config: Any) -> Any:
    if config is None:
        return None
    for attr in ("text_config", "language_config", "llm_config"):
        sub = getattr(config, attr, None)
        if sub is not None:
            return sub
    return config


def _config_has_ssm(cfg: Any, raw_cfg: Any = None) -> bool:
    for c in (cfg, raw_cfg):
        if c is None:
            continue
        pat = getattr(c, "hybrid_override_pattern", None)
        if isinstance(pat, str) and ("M" in pat or "m" in pat):
            return True
        for attr in ("layers_block_type", "layer_types"):
            lt = getattr(c, attr, None)
            if isinstance(lt, (list, tuple)):
                if any(
                    any(tok in str(x).lower() for tok in ("mamba", "ssm", "linear_attention", "deltanet", "gdn"))
                    for x in lt
                ):
                    return True
        if getattr(c, "num_ssm_heads", None) or getattr(c, "mamba_num_heads", None) or getattr(c, "ssm_state_size", None):
            return True
    return False


def _safe_cfg_attr(cfg: Any, attr: str, default: Any = None) -> Any:
    if cfg is None:
        return default
    try:
        val = getattr(cfg, attr, default)
        return default if val is None else val
    except Exception:
        # Handle transformers heterogeneous per-layer configs (e.g., Gemma-4 head_dim).
        plc = getattr(cfg, "per_layer_config", None)
        if isinstance(plc, (list, tuple)) and plc:
            try:
                v0 = getattr(plc[0], attr, default)
                if v0 is not None:
                    return v0
            except Exception:
                pass
        return default


def compute_model_fingerprint(model_or_config: Any, model_id: str | None = None) -> ModelFingerprint:
    """Compute a deterministic ``fp_<16hex>`` ``ModelFingerprint`` from a model or config."""
    raw_cfg = getattr(model_or_config, "config", model_or_config)
    cfg = _unwrap_text_config(raw_cfg)
    mid = str(
        model_id
        or _safe_cfg_attr(raw_cfg, "_name_or_path", "")
        or _safe_cfg_attr(cfg, "_name_or_path", "")
        or _safe_cfg_attr(model_or_config, "name_or_path", "")
        or ""
    ).strip()

    archs = _safe_cfg_attr(raw_cfg, "architectures", None) or _safe_cfg_attr(cfg, "architectures", None)
    if isinstance(archs, (list, tuple)) and archs:
        arch = str(archs[0])
    else:
        arch = str(_safe_cfg_attr(cfg, "model_type", None) or _safe_cfg_attr(raw_cfg, "model_type", None) or type(model_or_config).__name__)

    num_layers = int(_safe_cfg_attr(cfg, "num_hidden_layers", None) or _safe_cfg_attr(cfg, "num_layers", None) or _safe_cfg_attr(cfg, "n_layer", 0) or 0)
    hidden_size = int(_safe_cfg_attr(cfg, "hidden_size", None) or _safe_cfg_attr(cfg, "d_model", None) or _safe_cfg_attr(cfg, "n_embd", 0) or 0)
    num_q_heads = int(_safe_cfg_attr(cfg, "num_attention_heads", None) or _safe_cfg_attr(cfg, "n_head", 0) or 0)
    num_kv_heads = int(_safe_cfg_attr(cfg, "num_key_value_heads", None) or num_q_heads or 0)
    head_dim = int(
        _safe_cfg_attr(cfg, "head_dim", None)
        or _safe_cfg_attr(cfg, "global_head_dim", None)
        or (hidden_size // num_q_heads if num_q_heads > 0 else 0)
        or 0
    )
    has_ssm = _config_has_ssm(cfg, raw_cfg)

    canonical = json.dumps(
        {
            "architecture": arch,
            "num_layers": num_layers,
            "hidden_size": hidden_size,
            "num_kv_heads": num_kv_heads,
            "head_dim": head_dim,
            "has_ssm": has_ssm,
            "model_id": mid,
        },
        sort_keys=True,
        separators=(",", ":"),
    )
    fp = f"fp_{hashlib.sha256(canonical.encode('utf-8')).hexdigest()[:16]}"
    return ModelFingerprint(
        fingerprint=fp,
        model_id=mid,
        architecture=arch,
        num_layers=num_layers,
        hidden_size=hidden_size,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        has_ssm=has_ssm,
    )


@dataclass(frozen=True)
class SystemDelimiters:
    """Detected chat-template system-block token delimiters."""

    sys_open_ids: list[int]
    sys_close_ids: list[int]
    bos_len: int
    family: str


def _as_int_list(out: Any) -> list[int]:
    if isinstance(out, dict) or hasattr(out, "get"):
        val = out.get("input_ids", out)
    elif hasattr(out, "input_ids"):
        val = out.input_ids
    else:
        val = out
    if isinstance(val, torch.Tensor):
        val = val.reshape(-1).tolist()
    elif isinstance(val, list) and val and isinstance(val[0], list):
        val = val[0]
    return [int(x) for x in val]


def _infer_family(config: Any, open_text: str) -> str:
    low_t = open_text.lower()
    if config is not None:
        cfg = _unwrap_text_config(config)
        mt = str(getattr(cfg, "model_type", "") or "").lower()
        if "gemma" in mt:
            return "gemma"
        if "llama" in mt:
            return "llama"
        if "mistral" in mt or "ministral" in mt:
            return "mistral"
        if "qwen" in mt:
            return "qwen"
        if "nemotron" in mt:
            return "nemotron"
    if "<|turn>system" in low_t:
        return "gemma"
    if "[system_prompt]" in low_t:
        return "mistral"
    if "<|start_header_id|>" in low_t:
        return "llama"
    if "<|im_start|>" in low_t:
        return "qwen"
    if "<special_10>" in low_t:
        return "nemotron"
    return "generic"


def detect_system_delimiters(tokenizer: Any, config: Any = None) -> SystemDelimiters:
    """Auto-detect ``(sys_open_ids, sys_close_ids, bos_len, family)`` for any chat tokenizer."""
    canary_a = "ALPHA_PROBE_9471"
    canary_b = "ZEBRA_TOKEN_8219"
    user_probe = "QUIET_MANGO_11"

    apply_fn = getattr(tokenizer, "apply_chat_template", None)
    if callable(apply_fn):
        def _call_tpl(msgs: list[dict[str, str]]) -> list[int]:
            try:
                return _as_int_list(apply_fn(msgs, tokenize=True, add_generation_prompt=True))
            except Exception:
                return _as_int_list(apply_fn(msgs, tokenize=True, add_generation_prompt=False))

        try:
            ids_a = _call_tpl([{"role": "system", "content": canary_a}, {"role": "user", "content": user_probe}])
            ids_b = _call_tpl([{"role": "system", "content": canary_b}, {"role": "user", "content": user_probe}])
            ids_u = _call_tpl([{"role": "user", "content": user_probe}])

            # Common prefix between disjoint canaries == exact sys_open_ids!
            lcp = 0
            lim_p = min(len(ids_a), len(ids_b))
            while lcp < lim_p and ids_a[lcp] == ids_b[lcp]:
                lcp += 1
            # Common suffix between disjoint canaries == sys_close_ids + user_turn_ids.
            lcs_ab = 0
            lim_s = min(len(ids_a) - lcp, len(ids_b) - lcp)
            while lcs_ab < lim_s and ids_a[-1 - lcs_ab] == ids_b[-1 - lcs_ab]:
                lcs_ab += 1

            bos_id = getattr(tokenizer, "bos_token_id", None)
            bos_len = 0
            if bos_id is not None and ids_a and ids_u and ids_a[0] == int(bos_id) and ids_u[0] == int(bos_id):
                bos_len = 1

            sys_open_ids = ids_a[:lcp]
            tail_ab = ids_a[len(ids_a) - lcs_ab :] if lcs_ab > 0 else []

            # Separate sys_close_ids from user_turn_ids inside tail_ab.
            if sys_open_ids and len(ids_u) >= len(sys_open_ids) and ids_u[: len(sys_open_ids)] == sys_open_ids:
                # Implicit default system block (e.g. Llama-3.2, Nemotron): find where user turn starts in tail_ab.
                close_len = 0
                dec_fn = getattr(tokenizer, "decode", None)
                role_start_tok = sys_open_ids[bos_len] if len(sys_open_ids) > bos_len else None
                for k in range(1, min(len(tail_ab), 8)):
                    if role_start_tok is not None and tail_ab[k] == role_start_tok:
                        close_len = k
                        break
                    if callable(dec_fn):
                        try:
                            tok_s = str(dec_fn([tail_ab[k]])).lower()
                            if any(m in tok_s for m in ("<special_11>", "<|start_header_id|>", "<|turn>", "<|im_start|>", "[inst]")):
                                close_len = k
                                break
                        except Exception:
                            pass
                if close_len == 0 and tail_ab:
                    close_len = 1
                sys_close_ids = tail_ab[:close_len]
            else:
                usr_body = ids_u[bos_len:]
                lcs_au = 0
                lim_u = min(lcs_ab, len(usr_body))
                while lcs_au < lim_u and ids_a[-1 - lcs_au] == usr_body[-1 - lcs_au]:
                    lcs_au += 1
                close_start = len(ids_a) - lcs_ab
                close_end = len(ids_a) - lcs_au
                sys_close_ids = ids_a[close_start:close_end] if close_end >= close_start else []

            open_text = ""
            dec_fn = getattr(tokenizer, "decode", None)
            if callable(dec_fn):
                try:
                    open_text = str(dec_fn(sys_open_ids))
                except Exception:
                    open_text = ""
            return SystemDelimiters(
                sys_open_ids=sys_open_ids,
                sys_close_ids=sys_close_ids,
                bos_len=bos_len,
                family=_infer_family(config, open_text),
            )
        except Exception:
            pass

    # Clean fallback for tokenizers without a chat template.
    enc_fn = getattr(tokenizer, "encode", None)
    bos_id = getattr(tokenizer, "bos_token_id", None)
    if callable(enc_fn):
        try:
            open_ids = _as_int_list(enc_fn("System:\n", add_special_tokens=True))
            close_ids = _as_int_list(enc_fn("\n\n", add_special_tokens=False))
        except TypeError:
            open_ids = _as_int_list(enc_fn("System:\n"))
            close_ids = _as_int_list(enc_fn("\n\n"))
    else:
        open_ids, close_ids = [], []
    bos_len = 1 if (bos_id is not None and open_ids and open_ids[0] == int(bos_id)) else 0
    return SystemDelimiters(
        sys_open_ids=open_ids,
        sys_close_ids=close_ids,
        bos_len=bos_len,
        family="fallback",
    )


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    """Standard RoPE half-rotation ``[-x2, x1]`` over the last dimension."""
    half = x.shape[-1] // 2
    x1 = x[..., :half]
    x2 = x[..., half:]
    return torch.cat((-x2, x1), dim=-1)


def _broadcast_cos_sin(cos: torch.Tensor, sin: torch.Tensor, k: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    c = cos.to(device=k.device, dtype=torch.float32)
    s = sin.to(device=k.device, dtype=torch.float32)
    if c.ndim == 2:
        c = c.unsqueeze(0).unsqueeze(0)
        s = s.unsqueeze(0).unsqueeze(0)
    elif c.ndim == 3:
        c = c.unsqueeze(1)
        s = s.unsqueeze(1)
    return c, s


def apply_rope_key(k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Apply ``(cos, sin)`` rotary embedding to key tensor ``k [B, H_kv, T, D]``."""
    c, s = _broadcast_cos_sin(cos, sin, k)
    kf = k.float()
    out = kf * c + rotate_half(kf) * s
    return out.to(dtype=k.dtype)


def _call_rotary_emb(rotary_emb: Any, x: torch.Tensor, pos: torch.Tensor, layer_type: str | None) -> tuple[torch.Tensor, torch.Tensor]:
    if layer_type is not None:
        try:
            cos, sin = rotary_emb(x, pos, layer_type=layer_type)
            return cos, sin
        except TypeError:
            pass
    cos, sin = rotary_emb(x, pos)
    return cos, sin


def shift_key_forward(
    k: torch.Tensor,
    delta: int,
    rotary_emb: Any,
    *,
    start_pos: int = 0,
    layer_type: str | None = None,
    position_ids: torch.Tensor | None = None,
) -> torch.Tensor:
    """Shift cached RoPE key tensor forward by ``delta`` positions exactly.

    Uses the exact RoPE group identity ``R(p + delta) R(p)^-1 = R(delta)``
    computed in FP32 so there is zero drift across multi-snapshot stacking.
    Returns ``k`` untouched when ``delta == 0`` or ``rotary_emb is None`` (NoPE).
    """
    if int(delta) == 0 or rotary_emb is None:
        return k
    bsz, _h_kv, t_len, _d = k.shape
    if position_ids is not None:
        pos_orig = position_ids.to(device=k.device, dtype=torch.long)
    else:
        pos_orig = torch.arange(start_pos, start_pos + t_len, device=k.device, dtype=torch.long).unsqueeze(0).expand(bsz, -1)
    pos_new = pos_orig + int(delta)

    cos_o, sin_o = _call_rotary_emb(rotary_emb, k, pos_orig, layer_type)
    cos_n, sin_n = _call_rotary_emb(rotary_emb, k, pos_new, layer_type)
    co, so = _broadcast_cos_sin(cos_o, sin_o, k)
    cn, sn = _broadcast_cos_sin(cos_n, sin_n, k)
    cos_d = cn * co + sn * so
    sin_d = sn * co - cn * so
    return apply_rope_key(k, cos_d, sin_d)


@dataclass
class UnifiedStateSnapshot:
    """CPU-resident portable KV + Mamba-2/SSM state snapshot for one rule/memory."""

    kv_layers: dict[int, tuple[torch.Tensor, torch.Tensor]] = field(default_factory=dict)
    ssm_layers: dict[int, dict[str, torch.Tensor]] = field(default_factory=dict)
    layer_types: dict[int, str] = field(default_factory=dict)
    n_open: int = 0
    n_close: int = 0
    n_total: int = 0
    bos_len: int = 0
    model_fingerprint: str = ""
    lesson_id: str = ""
    content_hash: str = ""
    snap_ms: float = 0.0
    compressed_rank: int | None = None

    def compress_ssm_svd(self, rank: int = 16) -> "UnifiedStateSnapshot":
        """Return a copy with Mamba-2 ``recurrent_state`` matrices truncated-SVD compressed to FP16."""
        new_ssm: dict[int, dict[str, torch.Tensor]] = {}
        eff_rank = max(1, int(rank))
        for lid, payload in self.ssm_layers.items():
            if "recurrent_state" not in payload:
                new_ssm[lid] = {k: v.detach().cpu().clone() for k, v in payload.items()}
                continue
            s = payload["recurrent_state"].detach().cpu().float()
            d_dim, n_dim = int(s.shape[-2]), int(s.shape[-1])
            r = min(eff_rank, d_dim, n_dim)
            u, sv, vh = torch.linalg.svd(s, full_matrices=False)
            sqrt_s = sv[..., :r].clamp_min(0.0).sqrt()
            u_r = (u[..., :r] * sqrt_s.unsqueeze(-2)).to(torch.float16).contiguous()
            vh_r = (sqrt_s.unsqueeze(-1) * vh[..., :r, :]).to(torch.float16).contiguous()
            entry: dict[str, torch.Tensor] = {"u_r": u_r, "vh_r": vh_r}
            for k, v in payload.items():
                if k != "recurrent_state":
                    entry[k] = v.detach().cpu().clone()
            new_ssm[lid] = entry
        return UnifiedStateSnapshot(
            kv_layers={lid: (k.detach().cpu().clone(), v.detach().cpu().clone()) for lid, (k, v) in self.kv_layers.items()},
            ssm_layers=new_ssm,
            layer_types=dict(self.layer_types),
            n_open=self.n_open,
            n_close=self.n_close,
            n_total=self.n_total,
            bos_len=self.bos_len,
            model_fingerprint=self.model_fingerprint,
            lesson_id=self.lesson_id,
            content_hash=self.content_hash,
            snap_ms=self.snap_ms,
            compressed_rank=eff_rank,
        )

    def reconstruct_ssm_state(self, layer_idx: int, dtype: torch.dtype | None = None) -> torch.Tensor:
        """Reconstruct the dense recurrent state tensor for ``layer_idx``."""
        payload = self.ssm_layers[int(layer_idx)]
        if "recurrent_state" in payload:
            s = payload["recurrent_state"]
        elif "u_r" in payload and "vh_r" in payload:
            s = torch.matmul(payload["u_r"].float(), payload["vh_r"].float())
        else:
            raise KeyError(f"SSM layer {layer_idx} missing recurrent_state or (u_r, vh_r)")
        return s.to(dtype=dtype) if dtype is not None else s

    def save(self, path: str | pathlib.Path, *, crypto: Any = None, aad: bytes = b"") -> pathlib.Path:
        """Atomically save snapshot using pure tensors/primitives (``weights_only=True`` safe)."""
        p = pathlib.Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        raw = {
            "format": "sinter-state-snapshot/v1",
            "kv_layers": {int(k): (kv[0].detach().cpu(), kv[1].detach().cpu()) for k, kv in self.kv_layers.items()},
            "ssm_layers": {int(k): {sk: sv.detach().cpu() for sk, sv in d.items()} for k, d in self.ssm_layers.items()},
            "layer_types": {int(k): str(v) for k, v in self.layer_types.items()},
            "n_open": int(self.n_open),
            "n_close": int(self.n_close),
            "n_total": int(self.n_total),
            "bos_len": int(self.bos_len),
            "model_fingerprint": str(self.model_fingerprint),
            "lesson_id": str(self.lesson_id),
            "content_hash": str(self.content_hash),
            "snap_ms": float(self.snap_ms),
            "compressed_rank": self.compressed_rank,
        }
        tmp = p.with_suffix(p.suffix + f".tmp.{os.getpid()}.{threading.get_ident()}")
        if crypto is not None:
            buf = io.BytesIO()
            torch.save(raw, buf)
            enc = crypto.encrypt_bytes(buf.getvalue(), aad=aad)
            tmp.write_bytes(enc)
        else:
            torch.save(raw, str(tmp))
        os.replace(tmp, p)
        return p

    @classmethod
    def load(cls, path: str | pathlib.Path, *, crypto: Any = None, aad: bytes = b"") -> "UnifiedStateSnapshot":
        """Load snapshot safely with ``torch.load(..., weights_only=True)``."""
        p = pathlib.Path(path)
        if crypto is not None:
            plain = crypto.decrypt_bytes(p.read_bytes(), aad=aad)
            raw = torch.load(io.BytesIO(plain), map_location="cpu", weights_only=True)
        else:
            raw = torch.load(str(p), map_location="cpu", weights_only=True)
        if not isinstance(raw, dict) or raw.get("format") != "sinter-state-snapshot/v1":
            raise ValueError(f"Invalid UnifiedStateSnapshot format in {path}")
        return cls(
            kv_layers={int(k): (kv[0], kv[1]) for k, kv in (raw.get("kv_layers") or {}).items()},
            ssm_layers={int(k): dict(d) for k, d in (raw.get("ssm_layers") or {}).items()},
            layer_types={int(k): str(v) for k, v in (raw.get("layer_types") or {}).items()},
            n_open=int(raw.get("n_open", 0)),
            n_close=int(raw.get("n_close", 0)),
            n_total=int(raw.get("n_total", 0)),
            bos_len=int(raw.get("bos_len", 0)),
            model_fingerprint=str(raw.get("model_fingerprint", "")),
            lesson_id=str(raw.get("lesson_id", "")),
            content_hash=str(raw.get("content_hash", "")),
            snap_ms=float(raw.get("snap_ms", 0.0)),
            compressed_rank=(None if raw.get("compressed_rank") is None else int(raw["compressed_rank"])),
        )


def _clone_tensor_opt(t: Any, device: torch.device | None) -> Any:
    if isinstance(t, torch.Tensor):
        return t.to(device=device).clone() if device is not None else t.clone()
    if isinstance(t, dict):
        return {k: _clone_tensor_opt(v, device) for k, v in t.items()}
    return copy.deepcopy(t)


def clone_dynamic_cache(src: Any, config: Any = None, device: str | torch.device | None = None) -> Any:
    """Deep-clone an Attention/Sliding-Window/Mamba-2 cache without mutating ``src``."""
    if src is None:
        return None
    dev = torch.device(device) if device is not None else None
    cls = type(src)
    text_cfg = _unwrap_text_config(config) if config is not None else None
    # Construct fresh empty cache container cleanly (works for both HF and duck-typed caches).
    try:
        out = cls(config=text_cfg) if text_cfg is not None else cls()
    except TypeError:
        try:
            out = cls()
        except TypeError:
            out = copy.copy(src)
            out.layers = []

    if hasattr(src, "layers") and isinstance(src.layers, list):
        new_layers: list[Any] = []
        for layer in src.layers:
            nl = copy.copy(layer)
            for attr in (
                "keys",
                "values",
                "conv_states",
                "recurrent_states",
                "conv_state",
                "recurrent_state",
                "_sliding_window_tensor",
                "has_previous_state",
                "is_conv_states_initialized",
                "is_recurrent_states_initialized",
                "conv_kernel_size",
            ):
                if hasattr(layer, attr):
                    setattr(nl, attr, _clone_tensor_opt(getattr(layer, attr), dev))
            for attr in ("cumulative_length", "is_initialized", "sliding_window", "max_batch_size", "max_cache_len", "record_past"):
                if hasattr(layer, attr):
                    setattr(nl, attr, copy.deepcopy(getattr(layer, attr)))
            if dev is not None and hasattr(nl, "device"):
                nl.device = dev
            new_layers.append(nl)
        out.layers = new_layers
        for attr in ("_seen_tokens", "seen_tokens"):
            if hasattr(src, attr):
                setattr(out, attr, copy.deepcopy(getattr(src, attr)))
        return out

    # Fallback for legacy tuple-of-tensors KV caches.
    if isinstance(src, (tuple, list)):
        return type(src)((_clone_tensor_opt(k, dev), _clone_tensor_opt(v, dev)) for k, v in src)
    return copy.deepcopy(src)


def _discover_model_layers(model: Any) -> list[Any]:
    for path in (
        ("model", "language_model", "layers"),
        ("language_model", "model", "layers"),
        ("model", "layers"),
        ("transformer", "h"),
        ("backbone", "layers"),
        ("layers",),
    ):
        cur = model
        ok = True
        for attr in path:
            cur = getattr(cur, attr, None)
            if cur is None:
                ok = False
                break
        if ok and hasattr(cur, "__len__") and hasattr(cur, "__getitem__"):
            return list(cur)
    return []


def _discover_rotary_emb(model: Any) -> Any:
    for path in (
        ("model", "language_model", "rotary_emb"),
        ("language_model", "model", "rotary_emb"),
        ("model", "rotary_emb"),
        ("transformer", "rotary_emb"),
        ("rotary_emb",),
    ):
        cur = model
        for attr in path:
            cur = getattr(cur, attr, None)
            if cur is None:
                break
        if cur is not None:
            return cur
    return None


def _is_mamba2_mixer(mod: Any) -> bool:
    return (
        hasattr(mod, "A_log")
        and hasattr(mod, "in_proj")
        and hasattr(mod, "dt_bias")
    )


def _extract_layer_ssm_state(layer_obj: Any) -> dict[str, torch.Tensor] | None:
    out: dict[str, torch.Tensor] = {}
    for rec_attr in ("recurrent_states", "recurrent_state"):
        val = getattr(layer_obj, rec_attr, None)
        if isinstance(val, dict):
            val = val.get(0)
        if isinstance(val, torch.Tensor) and val.numel() > 0:
            out["recurrent_state"] = val.detach().cpu().clone()
            break
    for conv_attr in ("conv_states", "conv_state"):
        val = getattr(layer_obj, conv_attr, None)
        if isinstance(val, dict):
            val = val.get(0)
        if isinstance(val, torch.Tensor) and val.numel() > 0:
            out["conv_state"] = val.detach().cpu().clone()
            break
    return out if out else None


def _compute_mamba2_log_decay_from_input(mixer: Any, hidden_states: torch.Tensor) -> torch.Tensor | None:
    """Compute cumulative ``a_bar = exp(sum_t dt_eff_t * (-exp(A_log)))``."""
    try:
        proj = mixer.in_proj(hidden_states)
        n_heads = int(mixer.A_log.shape[0])
        dt = proj[..., -n_heads:].float()
        dt_bias = mixer.dt_bias.float().view(1, 1, n_heads)
        a_neg = -torch.exp(mixer.A_log.float()).view(1, 1, n_heads)
        dt_eff = F.softplus(dt + dt_bias)
        limit = getattr(mixer, "time_step_limit", None)
        if limit is not None and len(limit) >= 2:
            dt_eff = dt_eff.clamp(min=float(limit[0]), max=float(limit[1]))
        log_decay = (dt_eff * a_neg).sum(dim=1)  # [B, H]
        return torch.exp(log_decay).view(log_decay.shape[0], n_heads, 1, 1).detach().cpu()
    except Exception:
        return None


def update_deltanet_transition_mask(
    m_prev: torch.Tensor | None,
    k: torch.Tensor,
    alpha: torch.Tensor,
    beta: torch.Tensor,
) -> torch.Tensor:
    """Exact O(1)-memory Gated DeltaNet cumulative transition matrix update.

    Tracks ``M = prod_t [alpha_t * (I - beta_t * k_t k_t^T)]`` in FP32 so any
    pre-computed memory state ``S_mem`` can later be front-spliced into the
    past via ``S_new = S_mem @ M + S_chat`` with zero recomputation and
    automatic supersession masking of overwritten keys.

    Args:
        m_prev: Previous transition matrix ``[B?, H, Dk, Dk]`` or ``None`` (starts at ``I``).
        k: Normalized DeltaNet keys ``[H, T, Dk]`` or ``[B, H, T, Dk]``.
        alpha: Per-step decay gates ``[H, T]`` or ``[B, H, T]``.
        beta: Per-step write gates ``[H, T]`` or ``[B, H, T]``.
    """
    squeeze_b = False
    if k.ndim == 3:
        k = k.unsqueeze(0)
        alpha = alpha.unsqueeze(0)
        beta = beta.unsqueeze(0)
        squeeze_b = True
    bsz, n_heads, seq_len, dk = k.shape
    dev = k.device
    if m_prev is None:
        m = torch.eye(dk, device=dev, dtype=torch.float32).view(1, 1, dk, dk).expand(bsz, n_heads, -1, -1).clone()
    else:
        m = m_prev.to(device=dev, dtype=torch.float32)
        if m.ndim == 3:
            m = m.unsqueeze(0)
        m = m.clone()

    kf = k.float()
    af = alpha.float()
    bf = beta.float()
    for t in range(seq_len):
        kt = kf[:, :, t, :]  # [B, H, Dk]
        at = af[:, :, t].unsqueeze(-1).unsqueeze(-1)  # [B, H, 1, 1]
        bt = bf[:, :, t].unsqueeze(-1).unsqueeze(-1)  # [B, H, 1, 1]
        mk = torch.matmul(m, kt.unsqueeze(-1))  # [B, H, Dk, 1]
        m = at * (m - bt * torch.matmul(mk, kt.unsqueeze(-2)))
    return m.squeeze(0) if squeeze_b else m


def compose_deltanet_front_splice(
    s_mem: torch.Tensor,
    m_chat: torch.Tensor | None,
    s_chat: torch.Tensor,
) -> torch.Tensor:
    """Front-splice a pre-computed DeltaNet/SSM memory state into the past of ``s_chat``.

    Supports both diagonal Mamba-2 masks (``M * S_mem + S_chat``) and full
    Gated DeltaNet transition matrices (``S_mem @ M + S_chat``).
    """
    sm = s_mem.float()
    sc = s_chat.float()
    if m_chat is None:
        return (sm + sc).to(dtype=s_chat.dtype)
    m = m_chat.to(device=sc.device, dtype=torch.float32)
    # Full square transition matrix [..., Dk, Dk] matching last dim of S [..., Dv, Dk]
    if m.ndim >= 2 and m.shape[-1] == sm.shape[-1] and m.shape[-2] == sm.shape[-1] and m.shape[-1] > 1:
        while m.ndim < sm.ndim:
            m = m.unsqueeze(0)
        out = torch.matmul(sm, m) + sc
    else:
        while m.ndim < sm.ndim:
            m = m.unsqueeze(-1)
        out = m * sm + sc
    return out.to(dtype=s_chat.dtype)


class AssociativeTransitionTracker:
    """O(1)-memory inference-time tracker for hybrid Mamba-2 / Gated DeltaNet transition masks ``M``.

    Attach around live chat prefill/decode forward passes to accumulate exact
    cumulative decay/erasure masks ``M_l`` per recurrent layer. Pre-computed
    memory snapshots can then be front-spliced into the live cache in <1 ms
    via ``UnifiedStateSnapshotEngine.front_splice_onto_cache(..., transition_masks=tracker.masks)``
    with 0% chat cache invalidation!
    """

    def __init__(self) -> None:
        self.masks: dict[int, torch.Tensor] = {}
        self._hooks: list[Any] = []
        self._recording: bool = False

    def reset(self) -> None:
        """Clear accumulated transition masks (call when starting a fresh conversation)."""
        self.masks.clear()

    def record_mamba2_decay(self, layer_idx: int, m_chunk: torch.Tensor) -> None:
        """Multiply a new diagonal Mamba-2 decay chunk into ``masks[layer_idx]``."""
        mc = m_chunk.detach().cpu().float()
        prev = self.masks.get(int(layer_idx))
        self.masks[int(layer_idx)] = mc if prev is None else (prev * mc)

    def record_deltanet_step(
        self,
        layer_idx: int,
        k: torch.Tensor,
        alpha: torch.Tensor,
        beta: torch.Tensor,
    ) -> None:
        """Update a Gated DeltaNet square transition matrix ``masks[layer_idx]``."""
        prev = self.masks.get(int(layer_idx))
        updated = update_deltanet_transition_mask(prev, k.detach(), alpha.detach(), beta.detach())
        self.masks[int(layer_idx)] = updated.detach().cpu()

    def attach(self, model: Any) -> int:
        """Register lightweight pre-hooks on all Mamba-2 mixers in ``model``."""
        self.detach()
        layers = _discover_model_layers(model)
        count = 0
        for lid, layer_mod in enumerate(layers):
            mixer = getattr(layer_mod, "mixer", None)
            if mixer is not None and _is_mamba2_mixer(mixer):
                def _make_hook(layer_idx: int, mx: Any):
                    def _pre_hook(_mod: Any, args: tuple[Any, ...]):
                        if self._recording and args and isinstance(args[0], torch.Tensor):
                            ab = _compute_mamba2_log_decay_from_input(mx, args[0])
                            if ab is not None:
                                self.record_mamba2_decay(layer_idx, ab)
                        return None
                    return _pre_hook
                self._hooks.append(mixer.register_forward_pre_hook(_make_hook(lid, mixer)))
                count += 1
        return count

    def detach(self) -> None:
        for h in self._hooks:
            try:
                h.remove()
            except Exception:
                pass
        self._hooks.clear()
        self._recording = False

    @contextmanager
    def track(self, model: Any | None = None):
        """Context manager enabling transition-mask accumulation during a forward pass."""
        auto_attached = False
        if model is not None and not self._hooks:
            self.attach(model)
            auto_attached = True
        prev = self._recording
        self._recording = True
        try:
            yield self
        finally:
            self._recording = prev
            if auto_attached:
                self.detach()


class UnifiedStateSnapshotEngine:
    """Captures and ephemerally stacks unified Attention KV + Mamba-2 SSM snapshots."""

    def capture_snapshot(
        self,
        model: Any,
        tokenizer: Any,
        rule_text: str,
        *,
        lesson_id: str = "",
        model_fingerprint: str | None = None,
        delimiters: SystemDelimiters | None = None,
        ssm_svd_rank: int | None = None,
    ) -> UnifiedStateSnapshot:
        """Run one forward pass capturing CPU KV + SSM + exact ``a_bar`` state."""
        t0 = time.perf_counter()
        raw_cfg = getattr(model, "config", None)
        fp = model_fingerprint or compute_model_fingerprint(model).fingerprint
        delims = delimiters or detect_system_delimiters(tokenizer, raw_cfg)

        enc_fn = getattr(tokenizer, "encode", None)
        if callable(enc_fn):
            try:
                rule_ids = _as_int_list(enc_fn(rule_text, add_special_tokens=False))
            except TypeError:
                rule_ids = _as_int_list(enc_fn(rule_text))
        else:
            raise ValueError("tokenizer must provide an encode() method")

        full_ids = list(delims.sys_open_ids) + rule_ids + list(delims.sys_close_ids)
        try:
            dev = next(model.parameters()).device
        except (StopIteration, AttributeError):
            dev = torch.device("cpu")
        input_ids = torch.tensor([full_ids], dtype=torch.long, device=dev)

        # Hook Mamba-2 mixers to compute exact cumulative decay a_bar.
        a_bars: dict[int, torch.Tensor] = {}
        hooks: list[Any] = []
        layers = _discover_model_layers(model)
        for lid, layer_mod in enumerate(layers):
            mixer = getattr(layer_mod, "mixer", None)
            if mixer is not None and _is_mamba2_mixer(mixer):
                def _make_hook(layer_idx: int, mx: Any):
                    def _pre_hook(_mod: Any, args: tuple[Any, ...]):
                        if args and isinstance(args[0], torch.Tensor):
                            ab = _compute_mamba2_log_decay_from_input(mx, args[0])
                            if ab is not None:
                                a_bars[layer_idx] = ab
                        return None
                    return _pre_hook
                hooks.append(mixer.register_forward_pre_hook(_make_hook(lid, mixer)))

        try:
            with torch.no_grad():
                out = model(input_ids=input_ids, use_cache=True)
        finally:
            for h in hooks:
                h.remove()

        pkv = getattr(out, "past_key_values", None)
        kv_layers: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        ssm_layers: dict[int, dict[str, torch.Tensor]] = {}
        layer_types: dict[int, str] = {}

        if pkv is not None and hasattr(pkv, "layers"):
            for lid, layer_obj in enumerate(pkv.layers):
                k = getattr(layer_obj, "keys", None)
                v = getattr(layer_obj, "values", None)
                if isinstance(k, torch.Tensor) and isinstance(v, torch.Tensor) and k.numel() > 0:
                    kv_layers[lid] = (k.detach().cpu().clone(), v.detach().cpu().clone())
                    layer_types[lid] = "sliding_attention" if hasattr(layer_obj, "sliding_window") else "full_attention"
                ssm_d = _extract_layer_ssm_state(layer_obj)
                if ssm_d is not None:
                    if lid in a_bars:
                        ssm_d["a_bar"] = a_bars[lid]
                    elif hasattr(layer_obj, "a_bar") and isinstance(layer_obj.a_bar, torch.Tensor):
                        ssm_d["a_bar"] = layer_obj.a_bar.detach().cpu().clone()
                    ssm_layers[lid] = ssm_d
                    layer_types[lid] = "mamba2"
        elif isinstance(pkv, (tuple, list)):
            for lid, pair in enumerate(pkv):
                if isinstance(pair, (tuple, list)) and len(pair) >= 2:
                    kv_layers[lid] = (pair[0].detach().cpu().clone(), pair[1].detach().cpu().clone())
                    layer_types[lid] = "full_attention"

        snap = UnifiedStateSnapshot(
            kv_layers=kv_layers,
            ssm_layers=ssm_layers,
            layer_types=layer_types,
            n_open=len(delims.sys_open_ids),
            n_close=len(delims.sys_close_ids),
            n_total=len(full_ids),
            bos_len=delims.bos_len,
            model_fingerprint=fp,
            lesson_id=lesson_id,
            content_hash=content_sha256(rule_text),
            snap_ms=(time.perf_counter() - t0) * 1e3,
        )
        if ssm_svd_rank is not None and ssm_layers:
            snap = snap.compress_ssm_svd(rank=ssm_svd_rank)
        return snap

    def _get_base_attn_len(self, cache: Any) -> int:
        if cache is None or not hasattr(cache, "layers"):
            return 0
        for layer_obj in cache.layers:
            cum = getattr(layer_obj, "cumulative_length", None)
            if isinstance(cum, int) and cum > 0:
                return cum
            k = getattr(layer_obj, "keys", None)
            if isinstance(k, torch.Tensor) and k.numel() > 0:
                return int(k.shape[2])
        return 0

    def stack_onto_cache(
        self,
        base_cache: Any,
        snapshots: Sequence[UnifiedStateSnapshot],
        model: Any,
        *,
        device: str | torch.device | None = None,
    ) -> Any:
        """Ephemerally stack snapshots onto a cloned branch of ``base_cache``."""
        if not snapshots:
            return clone_dynamic_cache(base_cache, getattr(model, "config", None), device=device)

        dev = torch.device(device) if device is not None else None
        if dev is None:
            try:
                dev = next(model.parameters()).device
            except (StopIteration, AttributeError):
                dev = torch.device("cpu")

        text_cfg = _unwrap_text_config(getattr(model, "config", None))
        if base_cache is None:
            try:
                from transformers.cache_utils import DynamicCache
                out = DynamicCache(config=text_cfg) if text_cfg is not None else DynamicCache()
            except Exception as exc:
                raise ValueError(
                    "base_cache is None and transformers.cache_utils.DynamicCache is unavailable"
                ) from exc
        else:
            out = clone_dynamic_cache(base_cache, text_cfg, device=dev)
        rotary_emb = _discover_rotary_emb(model)
        base_len = self._get_base_attn_len(base_cache)
        had_base_tokens = base_len > 0

        # Track per-layer cursor for exact positive delta = T_cur - start!
        t_cur = base_len
        n_snaps = len(snapshots)

        for j, snap in enumerate(snapshots):
            start = (snap.bos_len if had_base_tokens else 0) if j == 0 else snap.n_open
            end = snap.n_total if j == n_snaps - 1 else (snap.n_total - snap.n_close)
            if end < start:
                end = start
            delta = t_cur - start
            if delta < 0:
                raise ValueError(
                    f"Negative RoPE shift delta={delta} (t_cur={t_cur}, start={start}) for snapshot {snap.lesson_id!r}"
                )

            # 1. Attention / Sliding-Window KV layers
            for lid, (k_cpu, v_cpu) in snap.kv_layers.items():
                k_sl = k_cpu[:, :, start:end, :].to(device=dev)
                v_sl = v_cpu[:, :, start:end, :].to(device=dev)
                ltype = snap.layer_types.get(lid)
                k_rot = shift_key_forward(
                    k_sl,
                    delta,
                    rotary_emb,
                    start_pos=start,
                    layer_type=ltype,
                )
                if lid >= len(out.layers):
                    if hasattr(out, "update") and callable(out.update):
                        out.update(k_rot, v_sl, lid)
                    continue
                target_layer = out.layers[lid]
                if hasattr(target_layer, "update") and callable(target_layer.update):
                    target_layer.update(k_rot, v_sl)
                else:
                    old_k = getattr(target_layer, "keys", None)
                    old_v = getattr(target_layer, "values", None)
                    if isinstance(old_k, torch.Tensor) and old_k.numel() > 0:
                        target_layer.keys = torch.cat((old_k, k_rot), dim=2)
                        target_layer.values = torch.cat((old_v, v_sl), dim=2)
                    else:
                        target_layer.keys = k_rot
                        target_layer.values = v_sl

            # 2. Mamba-2 / SSM layers via Associative State Monoid: S_out = a_bar * S_base + S_mem
            for lid, ssm_d in snap.ssm_layers.items():
                if lid >= len(out.layers):
                    continue
                target_layer = out.layers[lid]
                rec_attr = "recurrent_states" if hasattr(target_layer, "recurrent_states") else "recurrent_state"
                conv_attr = "conv_states" if hasattr(target_layer, "conv_states") else "conv_state"
                raw_rec = getattr(target_layer, rec_attr, None)
                is_dict_rec = isinstance(raw_rec, dict)
                s_base = raw_rec.get(0) if is_dict_rec else raw_rec
                target_dtype = s_base.dtype if isinstance(s_base, torch.Tensor) else torch.float32
                s_mem = snap.reconstruct_ssm_state(lid, dtype=target_dtype).to(device=dev)
                if isinstance(s_base, torch.Tensor) and s_base.numel() > 0 and (had_base_tokens or j > 0):
                    a_bar = ssm_d.get("a_bar")
                    if a_bar is not None:
                        ab = a_bar.to(device=dev, dtype=torch.float32)
                        while ab.ndim < s_base.ndim:
                            ab = ab.unsqueeze(-1)
                        s_out = (ab * s_base.float() + s_mem.float()).to(dtype=target_dtype)
                    else:
                        s_out = (s_base.float() + s_mem.float()).to(dtype=target_dtype)
                else:
                    s_out = s_mem
                if is_dict_rec:
                    raw_rec[0] = s_out
                    if hasattr(target_layer, "is_recurrent_states_initialized") and isinstance(target_layer.is_recurrent_states_initialized, dict):
                        target_layer.is_recurrent_states_initialized[0] = True
                else:
                    setattr(target_layer, rec_attr, s_out)
                if "conv_state" in ssm_d:
                    conv_val = ssm_d["conv_state"].to(device=dev)
                    raw_conv = getattr(target_layer, conv_attr, None)
                    if isinstance(raw_conv, dict):
                        raw_conv[0] = conv_val
                        if hasattr(target_layer, "is_conv_states_initialized") and isinstance(target_layer.is_conv_states_initialized, dict):
                            target_layer.is_conv_states_initialized[0] = True
                        if hasattr(target_layer, "conv_kernel_size") and isinstance(target_layer.conv_kernel_size, dict):
                            target_layer.conv_kernel_size[0] = int(conv_val.shape[-1])
                    else:
                        setattr(target_layer, conv_attr, conv_val.to(dtype=target_dtype))
                if hasattr(target_layer, "has_previous_state"):
                    if isinstance(target_layer.has_previous_state, dict):
                        target_layer.has_previous_state[0] = True
                    else:
                        target_layer.has_previous_state = True
                if hasattr(target_layer, "device"):
                    target_layer.device = dev
                if hasattr(target_layer, "dtype"):
                    target_layer.dtype = s_out.dtype

            t_cur += (end - start)

        return out

    def _set_cache_attn_len(self, cache: Any, new_len: int) -> None:
        if cache is None:
            return
        for attr in ("_seen_tokens", "seen_tokens"):
            if hasattr(cache, attr):
                try:
                    setattr(cache, attr, int(new_len))
                except Exception:
                    pass
        if hasattr(cache, "layers"):
            for layer_obj in cache.layers:
                if hasattr(layer_obj, "cumulative_length") and isinstance(getattr(layer_obj, "cumulative_length", None), int):
                    k = getattr(layer_obj, "keys", None)
                    if isinstance(k, torch.Tensor) and k.numel() > 0:
                        layer_obj.cumulative_length = int(k.shape[2])

    def front_splice_onto_cache(
        self,
        base_cache: Any,
        snapshots: Sequence[UnifiedStateSnapshot],
        model: Any,
        *,
        pin_len: int = 1,
        transition_masks: dict[int, torch.Tensor] | None = None,
        device: str | torch.device | None = None,
    ) -> Any:
        """Zero-invalidation front-splice of pre-computed snapshots into a live chat cache.

        NEVER mutates ``base_cache``:
        - **Attention layers:** keeps ``[0:pin_len]`` (e.g. ``<BOS>`` or ``<BOS>+system``)
          pinned at position 0, inserts snapshot bodies right after ``pin_len`` with exact
          RoPE positioning, and RoPE-shifts ``base_cache[pin_len:]`` forward by ``+inserted_len``.
        - **Mamba-2 / Gated DeltaNet layers:** composes ``snapshots`` into ``S_mem`` and
          blends into the past of ``base_cache`` via ``compose_deltanet_front_splice(S_mem, M, S_chat)``
          (diagonal ``M * S_mem + S_chat`` for Mamba-2 or matrix ``S_mem @ M + S_chat`` for DeltaNet)
          while preserving ``base_cache``'s live ``conv_state``.
        """
        if not snapshots:
            return clone_dynamic_cache(base_cache, getattr(model, "config", None), device=device)
        if base_cache is None or self._get_base_attn_len(base_cache) == 0:
            return self.stack_onto_cache(base_cache, snapshots, model, device=device)

        dev = torch.device(device) if device is not None else None
        if dev is None:
            try:
                dev = next(model.parameters()).device
            except (StopIteration, AttributeError):
                dev = torch.device("cpu")

        text_cfg = _unwrap_text_config(getattr(model, "config", None))
        out = clone_dynamic_cache(base_cache, text_cfg, device=dev)
        rotary_emb = _discover_rotary_emb(model)
        base_len = self._get_base_attn_len(out)
        eff_pin = max(0, min(int(pin_len), base_len))
        n_snaps = len(snapshots)

        # 1. Attention layers: [0:eff_pin] + RoPE(snap bodies) + RoPE(base[eff_pin:], +inserted_len)
        all_kv_lids: set[int] = set()
        for snap in snapshots:
            all_kv_lids.update(snap.kv_layers.keys())
        new_attn_len = base_len

        for lid in sorted(all_kv_lids):
            if not hasattr(out, "layers") or lid >= len(out.layers):
                continue
            target_layer = out.layers[lid]
            old_k = getattr(target_layer, "keys", None)
            old_v = getattr(target_layer, "values", None)
            if not (isinstance(old_k, torch.Tensor) and isinstance(old_v, torch.Tensor) and old_k.numel() > 0):
                continue
            l_base = int(old_k.shape[2])
            l_pin = min(eff_pin, l_base)
            k_parts = [old_k[:, :, :l_pin, :]] if l_pin > 0 else []
            v_parts = [old_v[:, :, :l_pin, :]] if l_pin > 0 else []
            cur_pos = l_pin

            for j, snap in enumerate(snapshots):
                kv_pair = snap.kv_layers.get(lid)
                if kv_pair is None:
                    continue
                k_cpu, v_cpu = kv_pair
                start = snap.bos_len if j == 0 else snap.n_open
                end = snap.n_total if j == n_snaps - 1 else (snap.n_total - snap.n_close)
                if end <= start:
                    start = min(snap.bos_len, int(k_cpu.shape[2]))
                    end = int(k_cpu.shape[2])
                if end <= start:
                    continue
                k_sl = k_cpu[:, :, start:end, :].to(device=dev, dtype=old_k.dtype)
                v_sl = v_cpu[:, :, start:end, :].to(device=dev, dtype=old_v.dtype)
                delta_s = cur_pos - start
                if delta_s != 0:
                    k_sl = shift_key_forward(
                        k_sl,
                        delta_s,
                        rotary_emb,
                        start_pos=start,
                        layer_type=snap.layer_types.get(lid),
                    )
                k_parts.append(k_sl)
                v_parts.append(v_sl)
                cur_pos += int(k_sl.shape[2])

            if l_pin < l_base:
                delta_tail = cur_pos - l_pin
                k_tail = old_k[:, :, l_pin:, :]
                if delta_tail != 0:
                    k_tail = shift_key_forward(
                        k_tail,
                        delta_tail,
                        rotary_emb,
                        start_pos=l_pin,
                        layer_type=snapshots[0].layer_types.get(lid),
                    )
                k_parts.append(k_tail)
                v_parts.append(old_v[:, :, l_pin:, :])

            target_layer.keys = torch.cat(k_parts, dim=2)
            target_layer.values = torch.cat(v_parts, dim=2)
            new_attn_len = max(new_attn_len, int(target_layer.keys.shape[2]))

        # 2. Hybrid Mamba-2 / Gated DeltaNet layers: compose S_mem sequentially, then S_out = compose(S_mem, M, S_chat)
        all_ssm_lids: set[int] = set()
        for snap in snapshots:
            all_ssm_lids.update(snap.ssm_layers.keys())
        for lid in sorted(all_ssm_lids):
            if not hasattr(out, "layers") or lid >= len(out.layers):
                continue
            target_layer = out.layers[lid]
            rec_attr = "recurrent_states" if hasattr(target_layer, "recurrent_states") else "recurrent_state"
            raw_rec = getattr(target_layer, rec_attr, None)
            is_dict_rec = isinstance(raw_rec, dict)
            s_chat = raw_rec.get(0) if is_dict_rec else raw_rec
            if not (isinstance(s_chat, torch.Tensor) and s_chat.numel() > 0):
                continue

            s_mem_acc: torch.Tensor | None = None
            for snap in snapshots:
                ssm_d = snap.ssm_layers.get(lid)
                if ssm_d is None:
                    continue
                sm = snap.reconstruct_ssm_state(lid, dtype=torch.float32).to(device=dev)
                if s_mem_acc is None:
                    s_mem_acc = sm
                else:
                    a_bar = ssm_d.get("a_bar")
                    if a_bar is not None:
                        ab = a_bar.to(device=dev, dtype=torch.float32)
                        while ab.ndim < s_mem_acc.ndim:
                            ab = ab.unsqueeze(-1)
                        s_mem_acc = ab * s_mem_acc + sm
                    else:
                        s_mem_acc = s_mem_acc + sm
            if s_mem_acc is None:
                continue

            m_mask = transition_masks.get(lid) if transition_masks else None
            s_out = compose_deltanet_front_splice(s_mem_acc, m_mask, s_chat)
            if is_dict_rec:
                raw_rec[0] = s_out
            else:
                setattr(target_layer, rec_attr, s_out)

        self._set_cache_attn_len(out, new_attn_len)
        return out

    def snip_and_shift_cache(
        self,
        base_cache: Any,
        model: Any,
        *,
        pin_len: int = 1,
        drop_end: int = 1,
        device: str | torch.device | None = None,
    ) -> Any:
        """Zero-invalidation sliding-window trim: pin ``[0:pin_len]``, drop ``[pin_len:drop_end]``,
        and RoPE-shift ``[drop_end:]`` leftward by ``-(drop_end - pin_len)``.

        SSM / DeltaNet recurrent layers are left untouched (already O(1) memory with built-in decay).
        """
        if base_cache is None:
            return None
        dev = torch.device(device) if device is not None else None
        text_cfg = _unwrap_text_config(getattr(model, "config", None))
        out = clone_dynamic_cache(base_cache, text_cfg, device=dev)
        base_len = self._get_base_attn_len(out)
        eff_pin = max(0, min(int(pin_len), base_len))
        eff_drop_end = max(eff_pin, min(int(drop_end), base_len))
        drop_len = eff_drop_end - eff_pin
        if drop_len <= 0:
            return out

        rotary_emb = _discover_rotary_emb(model)
        new_attn_len = base_len - drop_len
        if hasattr(out, "layers"):
            for layer_obj in out.layers:
                old_k = getattr(layer_obj, "keys", None)
                old_v = getattr(layer_obj, "values", None)
                if not (isinstance(old_k, torch.Tensor) and isinstance(old_v, torch.Tensor) and old_k.numel() > 0):
                    continue
                l_base = int(old_k.shape[2])
                l_pin = min(eff_pin, l_base)
                l_drop_end = max(l_pin, min(eff_drop_end, l_base))
                l_drop = l_drop_end - l_pin
                if l_drop <= 0:
                    continue
                k_parts = [old_k[:, :, :l_pin, :]] if l_pin > 0 else []
                v_parts = [old_v[:, :, :l_pin, :]] if l_pin > 0 else []
                if l_drop_end < l_base:
                    ltype = "sliding_attention" if hasattr(layer_obj, "sliding_window") else "full_attention"
                    k_tail = shift_key_forward(
                        old_k[:, :, l_drop_end:, :],
                        -l_drop,
                        rotary_emb,
                        start_pos=l_drop_end,
                        layer_type=ltype,
                    )
                    k_parts.append(k_tail)
                    v_parts.append(old_v[:, :, l_drop_end:, :])
                layer_obj.keys = torch.cat(k_parts, dim=2) if k_parts else old_k[:, :, :0, :]
                layer_obj.values = torch.cat(v_parts, dim=2) if v_parts else old_v[:, :, :0, :]
                new_attn_len = int(layer_obj.keys.shape[2])

        self._set_cache_attn_len(out, new_attn_len)
        return out


@dataclass(frozen=True)
class WarmupStatus:
    """Progress snapshot returned by ``InvisibleWarmupManager``."""

    model_fingerprint: str
    total: int
    warm_hits: int
    captured: int
    pending: int
    errors: int
    running: bool


class InvisibleWarmupManager:
    """Non-blocking background state-snapshot warmer keyed by ``(model_fp, lesson_id, sha256)``."""

    def __init__(
        self,
        store: "LessonStore",
        cache_dir: str | pathlib.Path,
        *,
        max_ram_snapshots: int = 64,
        ssm_svd_rank: int | None = None,
        crypto: Any = None,
        snapshot_fn: Callable[[Any, Any, Any, str], UnifiedStateSnapshot] | None = None,
    ) -> None:
        self.store = store
        self.cache_dir = pathlib.Path(cache_dir)
        self.max_ram_snapshots = max(1, int(max_ram_snapshots))
        self.ssm_svd_rank = ssm_svd_rank
        self.crypto = crypto
        self.snapshot_fn = snapshot_fn
        self._engine = UnifiedStateSnapshotEngine()
        self._lock = threading.RLock()
        self._ram: dict[str, UnifiedStateSnapshot] = {}
        self._ram_order: list[str] = []
        self._worker: threading.Thread | None = None
        self._stop_ev = threading.Event()
        self._model_fp = ""
        self._total = 0
        self._warm_hits = 0
        self._captured = 0
        self._pending = 0
        self._errors = 0

    def _put_ram(self, lesson_id: str, snap: UnifiedStateSnapshot) -> None:
        with self._lock:
            if lesson_id in self._ram_order:
                self._ram_order.remove(lesson_id)
            self._ram[lesson_id] = snap
            self._ram_order.append(lesson_id)
            while len(self._ram_order) > self.max_ram_snapshots:
                evict = self._ram_order.pop(0)
                self._ram.pop(evict, None)

    def _lookup_existing_ref(self, lesson_id: str, model_fp: str) -> Any:
        get_refs = getattr(self.store, "get_artifact_refs", None)
        if not callable(get_refs):
            return None
        refs = get_refs(lesson_id=lesson_id, model_id=model_fp, layer_id=-1)
        return refs[0] if refs else None

    def _save_ref(self, lesson_id: str, model_fp: str, pt_path: pathlib.Path, chash: str) -> None:
        put_ref = getattr(self.store, "put_artifact_ref", None)
        if not callable(put_ref):
            return
        from .store import CompiledArtifactRef
        put_ref(
            CompiledArtifactRef(
                lesson_id=lesson_id,
                model_id=model_fp,
                layer_id=-1,
                artifact_path=str(pt_path),
                sha256=chash,
                format="state_snapshot/v1",
                metadata={"backend": "state_snapshot"},
            )
        )

    def attach_model(
        self,
        model: Any,
        tokenizer: Any,
        *,
        model_id: str | None = None,
        block: bool = False,
        project_id: str | None = None,
    ) -> WarmupStatus:
        """Load warm snapshots from disk and queue missing/edited ones asynchronously."""
        self.shutdown()
        self._stop_ev.clear()
        fp_info = compute_model_fingerprint(model, model_id=model_id)
        fp = fp_info.fingerprint
        delims = detect_system_delimiters(tokenizer, getattr(model, "config", None))

        list_kwargs: dict[str, Any] = {"status": "active"}
        if project_id is not None:
            list_kwargs["project_id"] = project_id
            list_kwargs["include_global"] = True
        try:
            lessons = self.store.list_lessons(model_fingerprint=fp, **list_kwargs)
        except TypeError:
            lessons = [
                ls for ls in self.store.list_lessons(**list_kwargs)
                if getattr(ls, "model_scope", "all") in ("all", fp)
            ]
        # Priority order: pinned first, then highest fire_count, then lesson_id.
        lessons.sort(key=lambda ls: (0 if ls.pinned else 1, -int(ls.fire_count), ls.lesson_id))

        to_capture: list[Any] = []
        warm_hits = 0
        with self._lock:
            self._model_fp = fp
            self._ram.clear()
            self._ram_order.clear()
            self._total = len(lessons)
            self._captured = 0
            self._errors = 0

        for ls in lessons:
            chash = content_sha256(ls.rule)
            ref = self._lookup_existing_ref(ls.lesson_id, fp)
            if ref is not None and ref.sha256 == chash and pathlib.Path(ref.artifact_path).exists():
                try:
                    snap = UnifiedStateSnapshot.load(ref.artifact_path, crypto=self.crypto)
                    self._put_ram(ls.lesson_id, snap)
                    warm_hits += 1
                    continue
                except Exception:
                    pass
            to_capture.append((ls, chash))

        with self._lock:
            self._warm_hits = warm_hits
            self._pending = len(to_capture)

        def _run_captures() -> None:
            out_dir = self.cache_dir / fp
            out_dir.mkdir(parents=True, exist_ok=True)
            for ls, chash in to_capture:
                if self._stop_ev.is_set():
                    break
                try:
                    if self.snapshot_fn is not None:
                        snap = self.snapshot_fn(model, tokenizer, ls, fp)
                    else:
                        snap = self._engine.capture_snapshot(
                            model,
                            tokenizer,
                            ls.rule,
                            lesson_id=ls.lesson_id,
                            model_fingerprint=fp,
                            delimiters=delims,
                            ssm_svd_rank=self.ssm_svd_rank,
                        )
                    pt_path = out_dir / f"{ls.lesson_id}.pt"
                    snap.save(pt_path, crypto=self.crypto)
                    self._save_ref(ls.lesson_id, fp, pt_path, chash)
                    self._put_ram(ls.lesson_id, snap)
                    with self._lock:
                        self._captured += 1
                        self._pending = max(0, self._pending - 1)
                except Exception:
                    with self._lock:
                        self._errors += 1
                        self._pending = max(0, self._pending - 1)

        if not to_capture:
            return self.status()
        if block:
            _run_captures()
            return self.status()
        worker = threading.Thread(target=_run_captures, daemon=True, name="sinter-warmup")
        with self._lock:
            self._worker = worker
        worker.start()
        return self.status()

    def get_snapshot(self, lesson_id: str) -> UnifiedStateSnapshot | None:
        with self._lock:
            return self._ram.get(lesson_id)

    def status(self) -> WarmupStatus:
        with self._lock:
            running = bool(self._worker is not None and self._worker.is_alive())
            return WarmupStatus(
                model_fingerprint=self._model_fp,
                total=self._total,
                warm_hits=self._warm_hits,
                captured=self._captured,
                pending=self._pending,
                errors=self._errors,
                running=running,
            )

    def wait(self, timeout: float | None = None) -> bool:
        with self._lock:
            w = self._worker
        if w is None:
            return True
        w.join(timeout=timeout)
        return not w.is_alive()

    def shutdown(self) -> None:
        self._stop_ev.set()
        with self._lock:
            w = self._worker
        if w is not None and w.is_alive():
            w.join(timeout=2.0)
        with self._lock:
            self._worker = None
