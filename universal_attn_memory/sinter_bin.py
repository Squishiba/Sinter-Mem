# SPDX-License-Identifier: Apache-2.0
"""Portable little-endian binary format (`.sinter.bin` / SNTR v1) for zero-Python runtimes.

Header layout (64 bytes, `<4s10I20x`):
  - magic           [4s]   "SNTR"
  - version         [u32]  1
  - layer_id        [u32]
  - num_lessons     [u32]  N
  - rows_per_lesson [u32]  R
  - num_kv_heads    [u32]  H_kv
  - head_dim        [u32]  D_k
  - v_head_dim      [u32]  D_v
  - feature_dim     [u32]  D_feat
  - json_meta_bytes [u32]
  - payload_crc32   [u32]  IEEE CRC32 of all bytes following the 64-byte header
  - reserved        [20B]  zero-filled

Payload layout:
  1. UTF-8 JSON metadata (`json_meta_bytes` bytes)
  2. W_gate      [N, D_feat]            float32 LE
  3. b_gate      [N]                    float32 LE
  4. tau         [N]                    float32 LE
  5. gain_active [N]                    float32 LE
  6. K_solo      [N, R, H_kv, D_k]      float16 LE
  7. V_solo      [N, R, H_kv, D_v]      float16 LE
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import pathlib
import struct
from typing import Any, Mapping, Sequence
import zlib

import numpy as np
import torch

from .memory_ball import LessonSpec
from .relevance_gate import LayerHiddenRelevanceGate

SINTER_BIN_MAGIC = b"SNTR"
SINTER_BIN_VERSION = 1
_HEADER_FMT = "<4s10I20x"
HEADER_SIZE = struct.calcsize(_HEADER_FMT)
assert HEADER_SIZE == 64


@dataclass
class SinterBinData:
    """In-memory representation of a loaded `.sinter.bin` file."""

    layer_id: int
    num_lessons: int
    rows_per_lesson: int
    num_kv_heads: int
    head_dim: int
    v_head_dim: int
    feature_dim: int
    metadata: dict[str, Any]
    lesson_ids: list[str]
    w_gate: torch.Tensor      # [N, D_feat] float32
    b_gate: torch.Tensor      # [N] float32
    tau: torch.Tensor         # [N] float32
    gain_active: torch.Tensor # [N] float32
    k_solo: torch.Tensor      # [N, R, H_kv, D_k] float16
    v_solo: torch.Tensor      # [N, R, H_kv, D_v] float16


def export_sinter_bin(
    path: str | pathlib.Path,
    *,
    layer_id: int,
    lessons: Mapping[str, LessonSpec] | Sequence[LessonSpec],
    gate: LayerHiddenRelevanceGate,
    model_hint: str = "",
    rope_mode: str = "nope",
    ortho_strength: float = 0.8,
    headroom_scale: float = 0.70710678,
    extra_metadata: dict[str, Any] | None = None,
) -> pathlib.Path:
    """Export solo lesson K/V + relevance gate rows into a `.sinter.bin` file."""
    spec_map: dict[str, LessonSpec] = (
        dict(lessons) if isinstance(lessons, Mapping) else {s.lesson_id: s for s in lessons}
    )
    lesson_ids = [lid for lid in gate.lesson_order if lid in spec_map]
    if not lesson_ids:
        raise ValueError("Cannot export empty .sinter.bin (no matching lessons between library and gate)")

    first = spec_map[lesson_ids[0]]
    rows_r = int(first.keys.shape[0])
    h_kv = int(first.keys.shape[1])
    d_k = int(first.keys.shape[2])
    d_v = int(first.values.shape[2])
    feat_d = int(gate.feature_dim)

    k_list: list[torch.Tensor] = []
    v_list: list[torch.Tensor] = []
    w_list: list[torch.Tensor] = []
    b_list: list[float] = []
    t_list: list[float] = []
    g_list: list[float] = []

    for lid in lesson_ids:
        sp = spec_map[lid]
        ge = gate.entries[lid]
        if tuple(sp.keys.shape) != (rows_r, h_kv, d_k):
            raise ValueError(
                f"Lesson {lid!r} keys shape {tuple(sp.keys.shape)} != ({rows_r}, {h_kv}, {d_k})"
            )
        if tuple(sp.values.shape) != (rows_r, h_kv, d_v):
            raise ValueError(
                f"Lesson {lid!r} values shape {tuple(sp.values.shape)} != ({rows_r}, {h_kv}, {d_v})"
            )
        k_list.append(sp.keys.detach().to(device="cpu", dtype=torch.float16).contiguous())
        v_list.append(sp.values.detach().to(device="cpu", dtype=torch.float16).contiguous())
        w_list.append(ge.weight.detach().to(device="cpu", dtype=torch.float32).contiguous())
        b_list.append(float(ge.bias))
        t_list.append(float(ge.threshold))
        g_list.append(float(ge.gain_active))

    meta: dict[str, Any] = {
        "lesson_ids": lesson_ids,
        "model_hint": str(model_hint),
        "rope_mode": str(rope_mode),
        "dtype": "fp16",
        "pool_mode": gate.pool_mode,
        "window_size": gate.window_size,
        "window_stride": gate.window_stride,
        "ortho_strength": float(ortho_strength),
        "headroom_scale": float(headroom_scale),
    }
    if extra_metadata:
        meta.update(extra_metadata)
    meta_bytes = json.dumps(meta, separators=(",", ":"), ensure_ascii=True).encode("utf-8")

    w_arr = np.ascontiguousarray(torch.stack(w_list, dim=0).numpy(), dtype="<f4")
    b_arr = np.ascontiguousarray(np.asarray(b_list, dtype="<f4"))
    t_arr = np.ascontiguousarray(np.asarray(t_list, dtype="<f4"))
    g_arr = np.ascontiguousarray(np.asarray(g_list, dtype="<f4"))
    k_arr = np.ascontiguousarray(torch.stack(k_list, dim=0).numpy(), dtype="<f2")
    v_arr = np.ascontiguousarray(torch.stack(v_list, dim=0).numpy(), dtype="<f2")

    parts = [
        meta_bytes,
        w_arr.tobytes(),
        b_arr.tobytes(),
        t_arr.tobytes(),
        g_arr.tobytes(),
        k_arr.tobytes(),
        v_arr.tobytes(),
    ]
    crc = 0
    for part in parts:
        crc = zlib.crc32(part, crc)
    crc &= 0xFFFFFFFF

    header = struct.pack(
        _HEADER_FMT,
        SINTER_BIN_MAGIC,
        SINTER_BIN_VERSION,
        int(layer_id),
        len(lesson_ids),
        rows_r,
        h_kv,
        d_k,
        d_v,
        feat_d,
        len(meta_bytes),
        crc,
    )
    out_path = pathlib.Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("wb") as fh:
        fh.write(header)
        for part in parts:
            fh.write(part)
    return out_path


def load_sinter_bin(path: str | pathlib.Path) -> SinterBinData:
    """Load and validate a `.sinter.bin` (`SNTR` v1) file including CRC32 check."""
    raw = pathlib.Path(path).read_bytes()
    if len(raw) < HEADER_SIZE:
        raise ValueError(f"Truncated .sinter.bin header: {len(raw)} < {HEADER_SIZE}")
    (
        magic,
        version,
        layer_id,
        n,
        rows_r,
        h_kv,
        d_k,
        d_v,
        feat_d,
        meta_len,
        expected_crc,
    ) = struct.unpack_from(_HEADER_FMT, raw, 0)
    if magic != SINTER_BIN_MAGIC:
        raise ValueError(f"Bad .sinter.bin magic: {magic!r}")
    if version != SINTER_BIN_VERSION:
        raise ValueError(f"Unsupported .sinter.bin version: {version}")

    payload = raw[HEADER_SIZE:]
    actual_crc = zlib.crc32(payload) & 0xFFFFFFFF
    if actual_crc != expected_crc:
        raise ValueError(
            f".sinter.bin CRC32 mismatch: got 0x{actual_crc:08x}, expected 0x{expected_crc:08x}"
        )

    expected_bytes = (
        meta_len
        + n * feat_d * 4
        + 3 * n * 4
        + n * rows_r * h_kv * d_k * 2
        + n * rows_r * h_kv * d_v * 2
    )
    if len(payload) != expected_bytes:
        raise ValueError(
            f".sinter.bin payload size mismatch: got {len(payload)}, expected {expected_bytes}"
        )

    off = 0
    meta = json.loads(payload[off : off + meta_len].decode("utf-8"))
    off += meta_len

    def _take(count: int, np_dtype: str, shape: tuple[int, ...]) -> torch.Tensor:
        nonlocal off
        nbytes = count * np.dtype(np_dtype).itemsize
        arr = np.frombuffer(payload, dtype=np_dtype, count=count, offset=off).reshape(shape).copy()
        off += nbytes
        return torch.from_numpy(arr)

    w_gate = _take(n * feat_d, "<f4", (n, feat_d))
    b_gate = _take(n, "<f4", (n,))
    tau = _take(n, "<f4", (n,))
    gain_active = _take(n, "<f4", (n,))
    k_solo = _take(n * rows_r * h_kv * d_k, "<f2", (n, rows_r, h_kv, d_k))
    v_solo = _take(n * rows_r * h_kv * d_v, "<f2", (n, rows_r, h_kv, d_v))
    lesson_ids = [str(x) for x in meta.get("lesson_ids", [f"L{i}" for i in range(n)])]

    return SinterBinData(
        layer_id=int(layer_id),
        num_lessons=int(n),
        rows_per_lesson=int(rows_r),
        num_kv_heads=int(h_kv),
        head_dim=int(d_k),
        v_head_dim=int(d_v),
        feature_dim=int(feat_d),
        metadata=meta,
        lesson_ids=lesson_ids,
        w_gate=w_gate,
        b_gate=b_gate,
        tau=tau,
        gain_active=gain_active,
        k_solo=k_solo,
        v_solo=v_solo,
    )
