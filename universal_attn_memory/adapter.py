# SPDX-License-Identifier: Apache-2.0
"""Model-agnostic adapter contract for Universal Attention-Memory Serving.

Zero model-specific assumptions: any GQA, MQA, MLA, QSA, or DSA layer maps
its geometry and KV storage format onto ``MemoryAttentionAdapter``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, runtime_checkable

import torch

SUPPORTED_KV_DTYPES = ("float16", "bfloat16", "float32", "int8_per_token_head")
SUPPORTED_ROPE_MODES = ("none", "nope", "prefix", "relative")


def _torch_dtype_from_kv(kv_dtype: str) -> torch.dtype:
    if kv_dtype == "float16":
        return torch.float16
    if kv_dtype == "bfloat16":
        return torch.bfloat16
    if kv_dtype == "float32":
        return torch.float32
    if kv_dtype == "int8_per_token_head":
        return torch.int8
    raise ValueError(
        f"Unsupported kv_dtype={kv_dtype!r}; expected one of {SUPPORTED_KV_DTYPES}"
    )


@runtime_checkable
class MemoryAttentionAdapter(Protocol):
    """Minimal protocol any vLLM attention layer satisfies to attach UAM."""

    layer_id: int
    num_q_heads: int
    num_kv_heads: int
    head_dim: int
    v_head_dim: int
    scaling: float
    kv_dtype: str
    rope_mode: str

    @property
    def gqa_group_size(self) -> int: ...

    @property
    def is_quantized_kv(self) -> bool: ...

    @property
    def storage_dtype(self) -> torch.dtype: ...

    def key_bank_shape(self, capacity: int, max_rows: int) -> tuple[int, int, int, int]: ...

    def value_bank_shape(self, capacity: int, max_rows: int) -> tuple[int, int, int, int]: ...

    def project_memory_rows(
        self,
        raw_rows: torch.Tensor,
        w_k: torch.Tensor,
        w_v: torch.Tensor,
        *,
        k_norm_weight: torch.Tensor | None = None,
        norm_eps: float = 1e-6,
    ) -> tuple[torch.Tensor, torch.Tensor]: ...


@dataclass(frozen=True)
class BaseMemoryAdapter:
    """Validated concrete geometry & storage descriptor shared by all adapters."""

    layer_id: int
    num_q_heads: int
    num_kv_heads: int
    head_dim: int
    v_head_dim: int | None = None
    scaling: float | None = None
    kv_dtype: str = "float16"
    rope_mode: str = "none"

    def __post_init__(self) -> None:
        if self.layer_id < 0:
            raise ValueError(f"layer_id must be >= 0, got {self.layer_id}")
        if self.num_q_heads <= 0 or self.num_kv_heads <= 0:
            raise ValueError("num_q_heads and num_kv_heads must be positive")
        if self.num_q_heads % self.num_kv_heads != 0:
            raise ValueError(
                f"num_q_heads ({self.num_q_heads}) must be divisible by "
                f"num_kv_heads ({self.num_kv_heads})"
            )
        if self.head_dim <= 0:
            raise ValueError(f"head_dim must be positive, got {self.head_dim}")
        v_dim = self.head_dim if self.v_head_dim is None else self.v_head_dim
        if v_dim <= 0:
            raise ValueError(f"v_head_dim must be positive, got {v_dim}")
        object.__setattr__(self, "v_head_dim", v_dim)
        if self.scaling is None:
            object.__setattr__(self, "scaling", float(self.head_dim) ** -0.5)
        elif self.scaling <= 0:
            raise ValueError(f"scaling must be positive, got {self.scaling}")
        if self.kv_dtype not in SUPPORTED_KV_DTYPES:
            raise ValueError(
                f"Unsupported kv_dtype={self.kv_dtype!r}; expected {SUPPORTED_KV_DTYPES}"
            )
        if self.rope_mode not in SUPPORTED_ROPE_MODES:
            raise ValueError(
                f"Unsupported rope_mode={self.rope_mode!r}; expected {SUPPORTED_ROPE_MODES}"
            )

    @property
    def gqa_group_size(self) -> int:
        return self.num_q_heads // self.num_kv_heads

    @property
    def is_quantized_kv(self) -> bool:
        return self.kv_dtype == "int8_per_token_head"

    @property
    def storage_dtype(self) -> torch.dtype:
        return _torch_dtype_from_kv(self.kv_dtype)

    def key_bank_shape(self, capacity: int, max_rows: int) -> tuple[int, int, int, int]:
        return (capacity, max_rows, self.num_kv_heads, self.head_dim)

    def value_bank_shape(self, capacity: int, max_rows: int) -> tuple[int, int, int, int]:
        assert self.v_head_dim is not None
        return (capacity, max_rows, self.num_kv_heads, self.v_head_dim)

    def project_memory_rows(
        self,
        raw_rows: torch.Tensor,
        w_k: torch.Tensor,
        w_v: torch.Tensor,
        *,
        k_norm_weight: torch.Tensor | None = None,
        norm_eps: float = 1e-6,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Project raw residual memory rows ``[R, D_hidden]`` into ``(K_mem, V_mem)``.

        Applies linear K/V projections (``w_k: [H_kv*D_k, D_hidden]``,
        ``w_v: [H_kv*D_v, D_hidden]``) and optional per-head RMSNorm on ``K_mem``.
        """
        if raw_rows.ndim != 2:
            raise ValueError(f"raw_rows must be 2D [R, D_hidden], got {tuple(raw_rows.shape)}")
        r_count = int(raw_rows.shape[0])
        assert self.v_head_dim is not None
        k_proj = torch.nn.functional.linear(raw_rows.float(), w_k.float()).view(
            r_count, self.num_kv_heads, self.head_dim
        )
        v_proj = torch.nn.functional.linear(raw_rows.float(), w_v.float()).view(
            r_count, self.num_kv_heads, self.v_head_dim
        )
        if k_norm_weight is not None:
            nw = k_norm_weight.float()
            if nw.shape == (self.head_dim,):
                nw = nw.view(1, 1, self.head_dim)
            elif nw.shape == (self.num_kv_heads * self.head_dim,):
                nw = nw.view(1, self.num_kv_heads, self.head_dim)
            else:
                raise ValueError(
                    f"k_norm_weight shape {tuple(nw.shape)} incompatible with "
                    f"({self.num_kv_heads}, {self.head_dim})"
                )
            rms = torch.rsqrt((k_proj * k_proj).mean(dim=-1, keepdim=True) + float(norm_eps))
            k_proj = k_proj * rms * nw
        out_dtype = raw_rows.dtype if raw_rows.is_floating_point() else torch.float16
        return k_proj.to(dtype=out_dtype).contiguous(), v_proj.to(dtype=out_dtype).contiguous()

    def validate_kv_pair(
        self,
        keys: torch.Tensor,
        values: torch.Tensor,
        k_scales: torch.Tensor | None = None,
        v_scales: torch.Tensor | None = None,
    ) -> int:
        """Validate ``[rows, num_kv_heads, dim]`` memory tensors and return row count."""
        if keys.ndim != 3 or values.ndim != 3:
            raise ValueError("Memory keys/values must be 3D [rows, num_kv_heads, dim]")
        if keys.shape[0] != values.shape[0]:
            raise ValueError(
                f"keys/values row count mismatch: {keys.shape[0]} vs {values.shape[0]}"
            )
        if keys.shape[1:] != (self.num_kv_heads, self.head_dim):
            raise ValueError(
                f"keys shape {tuple(keys.shape[1:])} != {(self.num_kv_heads, self.head_dim)}"
            )
        if values.shape[1:] != (self.num_kv_heads, self.v_head_dim):
            raise ValueError(
                f"values shape {tuple(values.shape[1:])} != {(self.num_kv_heads, self.v_head_dim)}"
            )
        if self.is_quantized_kv:
            if keys.dtype != torch.int8 or values.dtype != torch.int8:
                raise ValueError("int8_per_token_head requires int8 keys and values")
            if k_scales is None or v_scales is None:
                raise ValueError("int8_per_token_head requires k_scales and v_scales")
            exp_scale_shape = (keys.shape[0], self.num_kv_heads)
            if k_scales.shape != exp_scale_shape or v_scales.shape != exp_scale_shape:
                raise ValueError(
                    f"scale shape mismatch: expected {exp_scale_shape}, "
                    f"got {tuple(k_scales.shape)} / {tuple(v_scales.shape)}"
                )
        return int(keys.shape[0])


@dataclass(frozen=True)
class GenericGQAMemoryAdapter(BaseMemoryAdapter):
    """Adapter for any standard Llama / Mistral / Qwen GQA or MQA layer."""

    layer_id: int = 0
    num_q_heads: int = 32
    num_kv_heads: int = 8
    head_dim: int = 128
    v_head_dim: int | None = None
    scaling: float | None = None
    kv_dtype: str = "float16"
    rope_mode: str = "none"


@dataclass(frozen=True)
class Qwen4QSAMemoryAdapter(BaseMemoryAdapter):
    """Drop-in bridge matching Qwen4 QSA bank shapes on MI100 (gfx908) & V620 (gfx1030).

    - Qwen4-35B-A3B TP1 (MI100): ``num_q_heads=16, num_kv_heads=2, head_dim=256``
    - Swift-15 / Big Qwen TP1 (V620): ``num_q_heads=24, num_kv_heads=2, head_dim=256``
    """

    layer_id: int = 15
    num_q_heads: int = 16
    num_kv_heads: int = 2
    head_dim: int = 256
    v_head_dim: int | None = None
    scaling: float | None = None
    kv_dtype: str = "float16"
    rope_mode: str = "prefix"
    rotary_dims: int = 64

    @classmethod
    def for_mi100_qwen4_35b(
        cls,
        layer_id: int = 15,
        *,
        kv_dtype: str = "float16",
        rope_mode: str = "prefix",
    ) -> "Qwen4QSAMemoryAdapter":
        return cls(
            layer_id=layer_id,
            num_q_heads=16,
            num_kv_heads=2,
            head_dim=256,
            kv_dtype=kv_dtype,
            rope_mode=rope_mode,
        )

    @classmethod
    def for_v620_swift15(
        cls,
        layer_id: int = 15,
        *,
        tp_size: int = 1,
        kv_dtype: str = "float16",
        rope_mode: str = "prefix",
    ) -> "Qwen4QSAMemoryAdapter":
        if tp_size not in (1, 2):
            raise ValueError(f"Unsupported Swift-15 TP size: {tp_size}")
        return cls(
            layer_id=layer_id,
            num_q_heads=24 // tp_size,
            num_kv_heads=2 // tp_size,
            head_dim=256,
            kv_dtype=kv_dtype,
            rope_mode=rope_mode,
        )


@dataclass(frozen=True)
class NemoChonkDSAMemoryAdapter(BaseMemoryAdapter):
    """Drop-in bridge for NemoChonk-Nano's 8 DSA layers (16H / 1KV x 256, NoPE)."""

    layer_id: int = 0
    num_q_heads: int = 16
    num_kv_heads: int = 1
    head_dim: int = 256
    v_head_dim: int | None = None
    scaling: float | None = None
    kv_dtype: str = "float16"
    rope_mode: str = "nope"
    default_layers: tuple[int, ...] = (0, 1, 2, 3, 4, 5, 6, 7)

    @classmethod
    def for_nemochonk_nano(
        cls,
        layer_id: int,
        *,
        kv_dtype: str = "float16",
    ) -> "NemoChonkDSAMemoryAdapter":
        return cls(
            layer_id=layer_id,
            num_q_heads=16,
            num_kv_heads=1,
            head_dim=256,
            kv_dtype=kv_dtype,
            rope_mode="nope",
        )
