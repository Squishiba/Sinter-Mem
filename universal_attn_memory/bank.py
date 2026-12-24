# SPDX-License-Identifier: Apache-2.0
"""Persistent, address-stable memory bank pool & async lease prewarmer.

All persistent tensors are allocated inside ``with torch.inference_mode(False):``
so background RPC / prewarmer threads can safely call ``copy_()`` / ``fill_()``
without triggering ``Inplace update to inference tensor outside InferenceMode``.
"""

from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
import threading
from typing import Sequence

import torch

from .adapter import MemoryAttentionAdapter


@dataclass
class LeaseEntry:
    """Metadata tracking a mounted memory lease inside a bank pool."""

    lease_id: str
    slot_id: int
    num_rows: int
    pins: int = 0
    ready: bool = False
    gain: float = 0.0
    ready_event: object | None = None
    pending_future: Future | None = field(default=None, repr=False)


class UniversalMemoryBankPool:
    """Fixed-address per-layer memory bank supporting mixed batches & graph replay."""

    def __init__(
        self,
        adapter: MemoryAttentionAdapter,
        capacity: int = 64,
        max_rows: int = 128,
        max_batch_tokens: int = 512,
        device: str | torch.device = "cpu",
    ) -> None:
        if capacity <= 0 or max_rows <= 0 or max_batch_tokens <= 0:
            raise ValueError("capacity, max_rows, and max_batch_tokens must be positive")
        self.adapter = adapter
        self.capacity = int(capacity)
        self.max_rows = int(max_rows)
        self.max_batch_tokens = int(max_batch_tokens)
        self.device = torch.device(device)
        self._lock = threading.RLock()

        # Allocate strictly outside inference_mode so RPC/prewarmer threads may mutate in place.
        with torch.inference_mode(False):
            storage_dtype = adapter.storage_dtype
            k_shape = adapter.key_bank_shape(self.capacity, self.max_rows)
            v_shape = adapter.value_bank_shape(self.capacity, self.max_rows)
            self.keys = torch.zeros(k_shape, dtype=storage_dtype, device=self.device)
            self.values = torch.zeros(v_shape, dtype=storage_dtype, device=self.device)
            if adapter.is_quantized_kv:
                s_shape = (self.capacity, self.max_rows, adapter.num_kv_heads)
                self.k_scales: torch.Tensor | None = torch.ones(
                    s_shape, dtype=torch.float32, device=self.device
                )
                self.v_scales: torch.Tensor | None = torch.ones(
                    s_shape, dtype=torch.float32, device=self.device
                )
            else:
                self.k_scales = None
                self.v_scales = None
            self.lengths = torch.zeros(
                (self.capacity,), dtype=torch.int32, device=self.device
            )
            self.slot_map = torch.full(
                (self.max_batch_tokens,), -1, dtype=torch.int32, device=self.device
            )
            self.gains = torch.zeros(
                (self.max_batch_tokens,), dtype=torch.float32, device=self.device
            )
            self.row_biases = torch.zeros(
                (self.max_batch_tokens, self.max_rows),
                dtype=torch.float32,
                device=self.device,
            )

        self._free_slots: list[int] = list(range(self.capacity - 1, -1, -1))
        self._leases: dict[str, LeaseEntry] = {}

    def _alloc_slot_locked(self) -> int:
        if not self._free_slots:
            raise RuntimeError(
                f"UniversalMemoryBankPool capacity exhausted (cap={self.capacity})"
            )
        return self._free_slots.pop()

    def _validate_and_check_rows(
        self,
        keys: torch.Tensor,
        values: torch.Tensor,
        k_scales: torch.Tensor | None,
        v_scales: torch.Tensor | None,
    ) -> int:
        n_rows = self.adapter.validate_kv_pair(keys, values, k_scales, v_scales)
        if n_rows > self.max_rows:
            raise ValueError(
                f"Lease rows ({n_rows}) exceed pool max_rows ({self.max_rows})"
            )
        return n_rows

    def mount(
        self,
        lease_id: str,
        keys: torch.Tensor,
        values: torch.Tensor,
        *,
        k_scales: torch.Tensor | None = None,
        v_scales: torch.Tensor | None = None,
        gain: float = 0.0,
        stream: object | None = None,
    ) -> LeaseEntry:
        """Synchronously mount (or reuse) a lease into a fixed-address bank slot."""
        n_rows = self._validate_and_check_rows(keys, values, k_scales, v_scales)
        with self._lock:
            existing = self._leases.get(lease_id)
            if existing is not None:
                existing.gain = float(gain)
                return existing
            slot_id = self._alloc_slot_locked()
            entry = LeaseEntry(
                lease_id=lease_id,
                slot_id=slot_id,
                num_rows=n_rows,
                gain=float(gain),
                ready=False,
            )
            self._leases[lease_id] = entry

        self._write_slot(
            slot_id,
            n_rows,
            keys,
            values,
            k_scales=k_scales,
            v_scales=v_scales,
            stream=stream,
            non_blocking=False,
        )
        with self._lock:
            entry.ready = True
        return entry

    def reserve_for_async(
        self,
        lease_id: str,
        keys: torch.Tensor,
        values: torch.Tensor,
        *,
        k_scales: torch.Tensor | None = None,
        v_scales: torch.Tensor | None = None,
        gain: float = 0.0,
    ) -> tuple[LeaseEntry, bool]:
        """Reserve a slot without stalling; returns ``(entry, newly_allocated)``."""
        n_rows = self._validate_and_check_rows(keys, values, k_scales, v_scales)
        with self._lock:
            existing = self._leases.get(lease_id)
            if existing is not None:
                return existing, False
            slot_id = self._alloc_slot_locked()
            entry = LeaseEntry(
                lease_id=lease_id,
                slot_id=slot_id,
                num_rows=n_rows,
                gain=float(gain),
                ready=False,
            )
            self._leases[lease_id] = entry
            return entry, True

    def _write_slot(
        self,
        slot_id: int,
        n_rows: int,
        keys: torch.Tensor,
        values: torch.Tensor,
        *,
        k_scales: torch.Tensor | None = None,
        v_scales: torch.Tensor | None = None,
        stream: object | None = None,
        non_blocking: bool = False,
    ) -> None:
        with torch.inference_mode(False):
            if stream is not None and self.device.type == "cuda":
                with torch.cuda.stream(stream):
                    self._copy_tensors_to_slot(
                        slot_id, n_rows, keys, values, k_scales, v_scales, non_blocking
                    )
            else:
                self._copy_tensors_to_slot(
                    slot_id, n_rows, keys, values, k_scales, v_scales, non_blocking
                )

    def _copy_tensors_to_slot(
        self,
        slot_id: int,
        n_rows: int,
        keys: torch.Tensor,
        values: torch.Tensor,
        k_scales: torch.Tensor | None,
        v_scales: torch.Tensor | None,
        non_blocking: bool,
    ) -> None:
        target_dtype = self.keys.dtype
        self.keys[slot_id, :n_rows].copy_(
            keys.to(dtype=target_dtype, device=keys.device), non_blocking=non_blocking
        )
        self.values[slot_id, :n_rows].copy_(
            values.to(dtype=target_dtype, device=values.device),
            non_blocking=non_blocking,
        )
        if self.k_scales is not None and self.v_scales is not None:
            assert k_scales is not None and v_scales is not None
            self.k_scales[slot_id, :n_rows].copy_(
                k_scales.to(dtype=torch.float32, device=k_scales.device),
                non_blocking=non_blocking,
            )
            self.v_scales[slot_id, :n_rows].copy_(
                v_scales.to(dtype=torch.float32, device=v_scales.device),
                non_blocking=non_blocking,
            )
        self.lengths[slot_id] = n_rows

    def get(self, lease_id: str) -> LeaseEntry | None:
        with self._lock:
            return self._leases.get(lease_id)

    def pin(self, lease_id: str) -> LeaseEntry:
        with self._lock:
            entry = self._leases[lease_id]
            entry.pins += 1
            return entry

    def unpin(self, lease_id: str) -> None:
        with self._lock:
            entry = self._leases.get(lease_id)
            if entry is None:
                return
            entry.pins = max(0, entry.pins - 1)

    def evict(self, lease_id: str, *, force: bool = False) -> bool:
        """Evict a lease and recycle its fixed-address slot ID."""
        with self._lock:
            entry = self._leases.get(lease_id)
            if entry is None:
                return False
            if entry.pins > 0 and not force:
                raise RuntimeError(
                    f"Cannot evict pinned lease {lease_id!r} (pins={entry.pins})"
                )
            self._leases.pop(lease_id)
            with torch.inference_mode(False):
                self.lengths[entry.slot_id] = 0
            self._free_slots.append(entry.slot_id)
            return True

    def build_routing(
        self,
        lease_ids: Sequence[str | None],
        *,
        gains_override: Sequence[float] | None = None,
        into_pool_buffers: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor, bool]:
        """Populate per-token ``(slot_map, gains)`` for mixed batches.

        ``None`` entries map to ``slot = -1`` (exact no-op identity in kernels).
        Returns ``(slot_map_view, gains_view, has_active_memory)``.
        """
        n_tokens = len(lease_ids)
        if n_tokens > self.max_batch_tokens:
            raise ValueError(
                f"Batch tokens ({n_tokens}) exceed pool max_batch_tokens ({self.max_batch_tokens})"
            )
        if gains_override is not None and len(gains_override) != n_tokens:
            raise ValueError("gains_override length must match lease_ids length")

        slots_host: list[int] = []
        gains_host: list[float] = []
        has_active = False
        with self._lock:
            for idx, lid in enumerate(lease_ids):
                if lid is None:
                    slots_host.append(-1)
                    gains_host.append(0.0)
                    continue
                entry = self._leases.get(lid)
                if entry is None or not entry.ready or entry.num_rows <= 0:
                    slots_host.append(-1)
                    gains_host.append(0.0)
                    continue
                slots_host.append(entry.slot_id)
                g_val = entry.gain if gains_override is None else float(gains_override[idx])
                gains_host.append(g_val)
                has_active = True

        if into_pool_buffers:
            with torch.inference_mode(False):
                s_view = self.slot_map[:n_tokens]
                g_view = self.gains[:n_tokens]
                if n_tokens:
                    s_view.copy_(torch.tensor(slots_host, dtype=torch.int32))
                    g_view.copy_(torch.tensor(gains_host, dtype=torch.float32))
            return s_view, g_view, has_active

        return (
            torch.tensor(slots_host, dtype=torch.int32, device=self.device),
            torch.tensor(gains_host, dtype=torch.float32, device=self.device),
            has_active,
        )


class AsyncLeasePrewarmer:
    """Stages lease K/V into pinned host memory and DMA-copies on a dedicated copy stream.

    Eliminates the Run 0 cold-install decode dip (e.g. ``65.2 -> 60.7 tok/s``) by
    overlapping lease DMA with upstream tokenization / prefill / previous decode steps.
    """

    def __init__(self, pool: UniversalMemoryBankPool) -> None:
        self.pool = pool
        self._is_cuda = pool.device.type == "cuda"
        self._copy_stream = torch.cuda.Stream(device=pool.device) if self._is_cuda else None
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="uam-prewarm")
        self._lock = threading.Lock()
        self._staged_count = 0

    @property
    def staged_count(self) -> int:
        with self._lock:
            return self._staged_count

    def _stage_pinned(self, tensor: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
        out = tensor.detach().to(device="cpu", dtype=dtype).contiguous()
        if self._is_cuda:
            out = out.pin_memory()
        return out

    def prewarm(
        self,
        lease_id: str,
        keys: torch.Tensor,
        values: torch.Tensor,
        *,
        k_scales: torch.Tensor | None = None,
        v_scales: torch.Tensor | None = None,
        gain: float = 0.0,
    ) -> LeaseEntry:
        """Reserve a slot and asynchronously stage + DMA-copy ``(K_mem, V_mem)``."""
        entry, newly_allocated = self.pool.reserve_for_async(
            lease_id, keys, values, k_scales=k_scales, v_scales=v_scales, gain=gain
        )
        if not newly_allocated:
            return entry

        def _do_copy() -> None:
            k_host = self._stage_pinned(keys, self.pool.keys.dtype)
            v_host = self._stage_pinned(values, self.pool.values.dtype)
            ks_host = (
                self._stage_pinned(k_scales, torch.float32)
                if k_scales is not None and self.pool.k_scales is not None
                else None
            )
            vs_host = (
                self._stage_pinned(v_scales, torch.float32)
                if v_scales is not None and self.pool.v_scales is not None
                else None
            )
            event = None
            self.pool._write_slot(
                entry.slot_id,
                entry.num_rows,
                k_host,
                v_host,
                k_scales=ks_host,
                v_scales=vs_host,
                stream=self._copy_stream,
                non_blocking=self._is_cuda,
            )
            if self._is_cuda and self._copy_stream is not None:
                event = torch.cuda.Event()
                event.record(self._copy_stream)
            with self.pool._lock:
                entry.ready_event = event
                entry.ready = True
            with self._lock:
                self._staged_count += 1

        entry.pending_future = self._executor.submit(_do_copy)
        return entry

    def wait_ready(self, lease_id: str, compute_stream: object | None = None) -> LeaseEntry:
        """Wait for a prewarmed lease with a stream event barrier on GPU (no host stall)."""
        entry = self.pool.get(lease_id)
        if entry is None:
            raise KeyError(f"Unknown lease_id={lease_id!r}")
        fut = entry.pending_future
        if fut is not None:
            fut.result()
            entry.pending_future = None
        if (
            self._is_cuda
            and entry.ready_event is not None
            and compute_stream is not None
        ):
            compute_stream.wait_event(entry.ready_event)  # type: ignore[attr-defined]
        elif self._is_cuda and entry.ready_event is not None:
            entry.ready_event.synchronize()  # type: ignore[attr-defined]
        return entry

    def close(self) -> None:
        self._executor.shutdown(wait=True)
