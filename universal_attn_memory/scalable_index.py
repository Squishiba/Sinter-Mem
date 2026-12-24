# SPDX-License-Identifier: Apache-2.0
"""Scalable O(1)-Decode / Sub-Linear Lookup Sinter Backend.

Provides:
1. ``extract_latest_turn_windows`` — slices only windows overlapping the latest
   turn (aligned to ``window_stride``) so long chat histories never inflate
   ``window_max`` gate latency linearly with total conversation tokens.
2. ``IVFMIPSLessonIndex`` — sub-linear relevance-gate lookup for large N:
   - Zero-overhead auto-bypass to exact single-GEMM brute force when
     ``N <= ivf_min_lessons`` (default ``128``).
   - Spherical k-means clustering into ``K = clamp(int(sqrt(N)), 8, 512)``
     clusters when ``N > ivf_min_lessons`` (or ``force_ivf=True``).
   - ``mode="exact_prune"``: 100.0% mathematically guaranteed exact recall using
     spherical triangle-inequality cluster upper bounds (ZERO false misses!).
   - ``mode="nprobe"``: fast ``O(sqrt(N))`` top-``nprobe`` MIPS lookup.
   - O(K) incremental ``add_lesson`` / ``remove_lesson`` without global rebuilds.
3. ``ActiveSlotSinterRuntime`` — O(1) decode attention & O(1) JIT active-set
   sintering:
   - Raw solo lesson library (strictly O(1) add/remove, zero O(N^3) rebuild).
   - Fixed-address ``UniversalMemoryBankPool`` sized for ONLY
     ``max_active * rows_per_lesson`` rows (e.g. ``4 * 8 = 32`` rows total) so
     ``data_ptr()`` never changes across requests (100% HIP/CUDA graph safe!).
   - JIT Löwdin orthogonalization over ONLY the ``k <= max_active`` firing
     lessons (``<= 4x4`` matrix, strictly O(1) regardless of N!).
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
import threading
import time
from typing import Any, Sequence

import torch
from torch.nn import functional as F

from .adapter import MemoryAttentionAdapter
from .bank import UniversalMemoryBankPool
from .consolidator import AnalyticProjectionConsolidator
from .memory_ball import LessonSpec, _quantize_int8_per_token_head
from .relevance_gate import LayerHiddenRelevanceGate, LessonGateEntry, extract_window_features

_EPS_NORM = 1e-12
_BOUND_PAD = 1e-4


def _logit_prob(tau: float) -> float:
    t = max(min(float(tau), 1.0 - 1e-7), 1e-7)
    return math.log(t / (1.0 - t))


def extract_latest_turn_windows(
    hidden_seq: torch.Tensor,
    *,
    turn_start_idx: int = 0,
    window_size: int = 8,
    window_stride: int = 2,
    pool_stream_dim: bool = True,
    out_dtype: torch.dtype = torch.float32,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Extract L2-normalized sliding windows covering only the latest turn.

    Aligns the slice start down to a multiple of ``window_stride`` so every
    extracted window matches the full-sequence stride grid identically.
    """
    if window_size <= 0 or window_stride <= 0:
        raise ValueError("window_size and window_stride must be positive")
    t_len = int(hidden_seq.shape[0])
    if t_len <= 0:
        raise ValueError("hidden_seq must contain at least 1 token")
    raw_start = max(0, int(turn_start_idx) - int(window_size) + 1)
    # Snap down to stride grid for exact alignment with full-sequence avg_pool1d.
    aligned_start = (raw_start // int(window_stride)) * int(window_stride)
    aligned_start = min(aligned_start, max(0, t_len - 1))
    return extract_window_features(
        hidden_seq[aligned_start:],
        window_size=window_size,
        window_stride=window_stride,
        pool_stream_dim=pool_stream_dim,
        out_dtype=out_dtype,
        eps=eps,
    )


@dataclass(frozen=True)
class IndexQueryResult:
    """Result returned by ``IVFMIPSLessonIndex.query(...)`` / ``query_turn(...)``."""

    active_lesson_ids: list[str]
    probs: list[float]
    scores_all: torch.Tensor | None
    mode_used: str  # "brute_force" | "exact_prune" | "nprobe"
    clusters_scanned: int
    total_clusters: int
    lessons_scored: int
    total_lessons: int
    latency_us: float


class _ClusterMeta:
    __slots__ = (
        "members",
        "cos_theta",
        "sin_theta",
        "max_w_norm",
        "min_w_norm",
        "max_margin",
        "unprunable",
        "member_tensor",
        "packed_start",
        "packed_end",
        "packed_ids",
        "overflow_indices",
        "dirty_pack",
    )

    def __init__(self) -> None:
        self.members: list[int] = []
        self.cos_theta: float = 1.0
        self.sin_theta: float = 0.0
        self.max_w_norm: float = 0.0
        self.min_w_norm: float = 0.0
        self.max_margin: float = -float("inf")
        self.unprunable: bool = False
        self.member_tensor: torch.Tensor | None = None
        self.packed_start: int = 0
        self.packed_end: int = 0
        self.packed_ids: list[str] = []
        self.overflow_indices: list[int] = []
        self.dirty_pack: bool = False


class IVFMIPSLessonIndex:
    """Sub-linear IVF-MIPS relevance-gate index with 100% exact-prune mode."""

    def __init__(
        self,
        gate: LayerHiddenRelevanceGate | None = None,
        *,
        ivf_min_lessons: int = 128,
        nprobe: int = 8,
        kmeans_iters: int = 12,
        seed: int = 42,
        force_ivf: bool = False,
    ) -> None:
        if ivf_min_lessons < 0:
            raise ValueError("ivf_min_lessons must be >= 0")
        if nprobe <= 0:
            raise ValueError("nprobe must be positive")
        self.ivf_min_lessons = int(ivf_min_lessons)
        self.nprobe = int(nprobe)
        self.kmeans_iters = int(kmeans_iters)
        self.seed = int(seed)
        self.force_ivf = bool(force_ivf)

        self._device = torch.device("cpu")
        self._dim = 0
        self._lesson_order: list[str] = []
        self._id_to_idx: dict[str, int] = {}
        self._alive: list[bool] = []
        self._weights: torch.Tensor | None = None      # [N_cap, D] fp32
        self._unit_weights: torch.Tensor | None = None # [N_cap, D] fp32
        self._w_norms: torch.Tensor | None = None      # [N_cap] fp32
        self._biases: torch.Tensor | None = None       # [N_cap] fp32
        self._thresholds: torch.Tensor | None = None   # [N_cap] fp32
        self._gains: torch.Tensor | None = None        # [N_cap] fp32
        self._margins: torch.Tensor | None = None      # [N_cap] fp32 (b_i - logit(tau_i))
        self._row_count = 0
        self._zero_norm: list[bool] = []

        self._centroids: torch.Tensor | None = None    # [K, D] fp32 unit
        self._clusters: list[_ClusterMeta] = []
        self._packed_weights: torch.Tensor | None = None
        self._packed_biases: torch.Tensor | None = None
        self._packed_thresholds: torch.Tensor | None = None
        self._packed_to_global: list[int] = []
        self._built = False
        self._alive_count = 0
        self._idx_to_cluster: list[int] = []

        # Cached compact cluster bound tensors for vectorized exact_prune.
        self._c_cos_theta: torch.Tensor | None = None
        self._c_sin_theta: torch.Tensor | None = None
        self._c_max_wnorm: torch.Tensor | None = None
        self._c_min_wnorm: torch.Tensor | None = None
        self._c_max_margin: torch.Tensor | None = None
        self._c_unprunable: torch.Tensor | None = None
        self._c_nonempty: torch.Tensor | None = None

        if gate is not None:
            self.load_from_gate(gate, auto_build=True)

    @property
    def num_lessons(self) -> int:
        return self._alive_count

    @property
    def num_clusters(self) -> int:
        return len(self._clusters)

    def _should_use_ivf(self) -> bool:
        if not self._built or self._centroids is None or not self._clusters:
            return False
        if self.force_ivf:
            return True
        return self._alive_count > self.ivf_min_lessons

    def load_from_gate(self, gate: LayerHiddenRelevanceGate, *, auto_build: bool = True) -> None:
        self._dim = gate.feature_dim
        self._device = gate._weights.device
        n = len(gate.lesson_order)
        self._lesson_order = list(gate.lesson_order)
        self._id_to_idx = {lid: i for i, lid in enumerate(self._lesson_order)}
        self._alive = [True] * n
        self._alive_count = n
        self._row_count = n
        self._idx_to_cluster = [-1] * n
        if n == 0:
            self._weights = torch.zeros((0, self._dim), dtype=torch.float32, device=self._device)
            self._unit_weights = torch.zeros((0, self._dim), dtype=torch.float32, device=self._device)
            self._w_norms = torch.zeros((0,), dtype=torch.float32, device=self._device)
            self._biases = torch.zeros((0,), dtype=torch.float32, device=self._device)
            self._thresholds = torch.zeros((0,), dtype=torch.float32, device=self._device)
            self._gains = torch.zeros((0,), dtype=torch.float32, device=self._device)
            self._margins = torch.zeros((0,), dtype=torch.float32, device=self._device)
            self._zero_norm = []
            self._centroids = None
            self._clusters = []
            self._built = False
            return

        w = gate._weights.detach().to(dtype=torch.float32, device=self._device).contiguous()
        b = gate._biases.detach().to(dtype=torch.float32, device=self._device).contiguous()
        tau = gate._thresholds.detach().to(dtype=torch.float32, device=self._device).contiguous()
        g = gate._gains_active.detach().to(dtype=torch.float32, device=self._device).contiguous()
        wn = w.norm(dim=-1)
        uw = w / wn.unsqueeze(-1).clamp_min(_EPS_NORM)
        margins = torch.tensor(
            [float(b[i].item()) - _logit_prob(float(tau[i].item())) for i in range(n)],
            dtype=torch.float32,
            device=self._device,
        )
        self._weights = w
        self._unit_weights = uw
        self._w_norms = wn
        self._biases = b
        self._thresholds = tau
        self._gains = g
        self._margins = margins
        self._zero_norm = [bool(float(wn[i].item()) <= _EPS_NORM) for i in range(n)]
        if auto_build and (n > self.ivf_min_lessons or self.force_ivf):
            self.build()
        else:
            self._centroids = None
            self._clusters = []
            self._built = False

    def _recompute_cluster_meta(self, c_idx: int) -> None:
        assert self._centroids is not None
        assert self._unit_weights is not None and self._w_norms is not None
        assert self._margins is not None and self._thresholds is not None
        cm = self._clusters[c_idx]
        alive_members = [i for i in cm.members if self._alive[i]]
        cm.members = alive_members
        if not alive_members:
            cm.cos_theta = 1.0
            cm.sin_theta = 0.0
            cm.max_w_norm = 0.0
            cm.min_w_norm = 0.0
            cm.max_margin = -float("inf")
            cm.unprunable = False
            cm.member_tensor = None
            return
        idx_t = torch.tensor(alive_members, dtype=torch.long, device=self._device)
        cm.member_tensor = idx_t
        mu = self._centroids[c_idx]
        uw_c = self._unit_weights.index_select(0, idx_t)
        wn_c = self._w_norms.index_select(0, idx_t)
        m_c = self._margins.index_select(0, idx_t)
        tau_c = self._thresholds.index_select(0, idx_t)
        cos_vals = (uw_c @ mu).clamp(-1.0, 1.0)
        cos_min = float(cos_vals.min().item())
        cm.cos_theta = cos_min
        cm.sin_theta = math.sqrt(max(1.0 - cos_min * cos_min, 0.0))
        cm.max_w_norm = float(wn_c.max().item())
        cm.min_w_norm = float(wn_c.min().item())
        cm.max_margin = float(m_c.max().item())
        cm.unprunable = bool((tau_c <= 0.0).any().item()) or any(self._zero_norm[i] for i in alive_members)

    def _sync_cluster_tensors(self) -> None:
        k = len(self._clusters)
        if k == 0:
            self._c_cos_theta = None
            return
        self._c_cos_theta = torch.tensor([c.cos_theta for c in self._clusters], dtype=torch.float32, device=self._device)
        self._c_sin_theta = torch.tensor([c.sin_theta for c in self._clusters], dtype=torch.float32, device=self._device)
        self._c_max_wnorm = torch.tensor([c.max_w_norm for c in self._clusters], dtype=torch.float32, device=self._device)
        self._c_min_wnorm = torch.tensor([c.min_w_norm for c in self._clusters], dtype=torch.float32, device=self._device)
        self._c_max_margin = torch.tensor([c.max_margin for c in self._clusters], dtype=torch.float32, device=self._device)
        self._c_unprunable = torch.tensor([c.unprunable for c in self._clusters], dtype=torch.bool, device=self._device)
        self._c_nonempty = torch.tensor([bool(c.members) for c in self._clusters], dtype=torch.bool, device=self._device)

    def build(self, *, num_clusters: int | None = None) -> None:
        """Build spherical k-means clusters and exact Cauchy-Schwarz / triangle bounds."""
        if self._alive_count == 0 or self._unit_weights is None:
            self._centroids = None
            self._clusters = []
            self._built = False
            return

        alive_indices = [i for i, a in enumerate(self._alive) if a]
        n = len(alive_indices)
        k_auto = max(8, min(512, int(round(math.sqrt(n)))))
        k = min(n, k_auto if num_clusters is None else max(1, int(num_clusters)))

        alive_t = torch.tensor(alive_indices, dtype=torch.long, device=self._device)
        uw = self._unit_weights.index_select(0, alive_t)  # [n, D]

        gen = torch.Generator(device="cpu").manual_seed(self.seed)
        perm = torch.randperm(n, generator=gen)[:k].to(device=self._device)
        centroids = uw.index_select(0, perm).clone()
        centroids = centroids / centroids.norm(dim=-1, keepdim=True).clamp_min(_EPS_NORM)

        assign = torch.zeros((n,), dtype=torch.long, device=self._device)
        for _ in range(self.kmeans_iters):
            sims = uw @ centroids.transpose(0, 1)  # [n, k]
            new_assign = sims.argmax(dim=1)
            if torch.equal(new_assign, assign):
                break
            assign = new_assign
            new_c = torch.zeros_like(centroids)
            new_c.index_add_(0, assign, uw)
            norms = new_c.norm(dim=-1, keepdim=True)
            non_empty = norms.squeeze(-1) > _EPS_NORM
            if bool(non_empty.all().item()):
                centroids = new_c / norms
            else:
                centroids = torch.where(
                    non_empty.unsqueeze(-1),
                    new_c / norms.clamp_min(_EPS_NORM),
                    centroids,
                )

        self._centroids = centroids.contiguous()
        self._clusters = [_ClusterMeta() for _ in range(k)]
        self._idx_to_cluster = [-1] * len(self._lesson_order)
        assign_cpu = assign.tolist()
        for local_i, c_idx in enumerate(assign_cpu):
            global_i = alive_indices[local_i]
            self._clusters[c_idx].members.append(global_i)
            self._idx_to_cluster[global_i] = c_idx
        for c_idx in range(k):
            self._recompute_cluster_meta(c_idx)
        # Pack cluster rows contiguously so query() runs ZERO index_select gather copies!
        pack_order: list[int] = []
        cursor = 0
        for cm in self._clusters:
            cm.packed_start = cursor
            pack_order.extend(cm.members)
            cursor += len(cm.members)
            cm.packed_end = cursor
            cm.packed_ids = [self._lesson_order[i] for i in cm.members]
            cm.overflow_indices = []
            cm.dirty_pack = False
        if pack_order:
            po_t = torch.tensor(pack_order, dtype=torch.long, device=self._device)
            self._packed_weights = self._weights.index_select(0, po_t).contiguous()
            self._packed_biases = self._biases.index_select(0, po_t).contiguous()
            self._packed_thresholds = self._thresholds.index_select(0, po_t).contiguous()
            self._packed_to_global = pack_order
        else:
            self._packed_weights = None
            self._packed_biases = None
            self._packed_thresholds = None
            self._packed_to_global = []
        self._sync_cluster_tensors()
        self._built = True

    def add_lesson(self, entry: LessonGateEntry) -> None:
        """Incrementally insert or replace one lesson in O(K) without global rebuild."""
        if entry.lesson_id in self._id_to_idx:
            self.remove_lesson(entry.lesson_id)
        if self._dim == 0:
            self._dim = int(entry.weight.shape[0])
        if int(entry.weight.shape[0]) != self._dim:
            raise ValueError(f"weight dim {entry.weight.shape[0]} != index dim {self._dim}")

        w_row = entry.weight.detach().to(dtype=torch.float32, device=self._device).unsqueeze(0)
        wn = w_row.norm(dim=-1)
        uw_row = w_row / wn.unsqueeze(-1).clamp_min(_EPS_NORM)
        b_row = torch.tensor([float(entry.bias)], dtype=torch.float32, device=self._device)
        t_row = torch.tensor([float(entry.threshold)], dtype=torch.float32, device=self._device)
        g_row = torch.tensor([float(entry.gain_active)], dtype=torch.float32, device=self._device)
        m_row = torch.tensor(
            [float(entry.bias) - _logit_prob(float(entry.threshold))],
            dtype=torch.float32,
            device=self._device,
        )

        new_idx = self._row_count
        self._row_count += 1
        self._lesson_order.append(entry.lesson_id)
        self._id_to_idx[entry.lesson_id] = new_idx
        self._alive.append(True)
        self._alive_count += 1
        self._zero_norm.append(bool(float(wn.item()) <= _EPS_NORM))

        # Geometric 2x capacity growth keeps add_lesson strictly amortized O(K)!
        if self._weights is None or self._weights.shape[0] == 0:
            cap = 16
            self._weights = torch.zeros((cap, self._dim), dtype=torch.float32, device=self._device)
            self._unit_weights = torch.zeros((cap, self._dim), dtype=torch.float32, device=self._device)
            self._w_norms = torch.zeros((cap,), dtype=torch.float32, device=self._device)
            self._biases = torch.zeros((cap,), dtype=torch.float32, device=self._device)
            self._thresholds = torch.zeros((cap,), dtype=torch.float32, device=self._device)
            self._gains = torch.zeros((cap,), dtype=torch.float32, device=self._device)
            self._margins = torch.zeros((cap,), dtype=torch.float32, device=self._device)
        elif new_idx >= self._weights.shape[0]:
            old_cap = int(self._weights.shape[0])
            new_cap = max(old_cap * 2, old_cap + 64)
            def _grow(buf: torch.Tensor, tail_shape: tuple[int, ...]) -> torch.Tensor:
                nb = torch.zeros((new_cap, *tail_shape), dtype=buf.dtype, device=buf.device)
                nb[:old_cap].copy_(buf)
                return nb
            self._weights = _grow(self._weights, (self._dim,))
            self._unit_weights = _grow(self._unit_weights, (self._dim,))
            self._w_norms = _grow(self._w_norms, ())
            self._biases = _grow(self._biases, ())
            self._thresholds = _grow(self._thresholds, ())
            self._gains = _grow(self._gains, ())
            self._margins = _grow(self._margins, ())

        self._weights[new_idx].copy_(w_row[0])
        self._unit_weights[new_idx].copy_(uw_row[0])
        self._w_norms[new_idx] = wn[0]
        self._biases[new_idx] = b_row[0]
        self._thresholds[new_idx] = t_row[0]
        self._gains[new_idx] = g_row[0]
        self._margins[new_idx] = m_row[0]

        if self._built and self._centroids is not None and self._clusters:
            # Assign to nearest existing centroid and update ONLY that cluster's bounds!
            sims = (self._centroids @ uw_row[0]).squeeze(-1)
            c_idx = int(sims.argmax().item())
            self._idx_to_cluster.append(c_idx)
            cm = self._clusters[c_idx]
            cm.members.append(new_idx)
            cm.overflow_indices.append(new_idx)
            # Incremental bound update in O(1) (tightens/expands safely).
            cos_val = max(-1.0, min(1.0, float(sims[c_idx].item())))
            if len(cm.members) == 1:
                cm.cos_theta = cos_val
                cm.sin_theta = math.sqrt(max(1.0 - cos_val * cos_val, 0.0))
                cm.max_w_norm = float(wn.item())
                cm.min_w_norm = float(wn.item())
                cm.max_margin = float(m_row.item())
                cm.unprunable = (entry.threshold <= 0.0) or self._zero_norm[new_idx]
            else:
                if cos_val < cm.cos_theta:
                    cm.cos_theta = cos_val
                    cm.sin_theta = math.sqrt(max(1.0 - cos_val * cos_val, 0.0))
                w_val = float(wn.item())
                if w_val > cm.max_w_norm:
                    cm.max_w_norm = w_val
                if w_val < cm.min_w_norm:
                    cm.min_w_norm = w_val
                m_val = float(m_row.item())
                if m_val > cm.max_margin:
                    cm.max_margin = m_val
                if entry.threshold <= 0.0 or self._zero_norm[new_idx]:
                    cm.unprunable = True
            cm.member_tensor = torch.tensor(cm.members, dtype=torch.long, device=self._device)
            self._sync_cluster_tensors()
        else:
            self._idx_to_cluster.append(-1)
            if self._alive_count > self.ivf_min_lessons or self.force_ivf:
                self.build()

    def remove_lesson(self, lesson_id: str) -> bool:
        """Mark one lesson removed and update its cluster metadata immediately."""
        idx = self._id_to_idx.pop(lesson_id, None)
        if idx is None or not self._alive[idx]:
            return False
        self._alive[idx] = False
        self._alive_count -= 1
        if self._built and 0 <= idx < len(self._idx_to_cluster):
            c_idx = self._idx_to_cluster[idx]
            self._idx_to_cluster[idx] = -1
            if 0 <= c_idx < len(self._clusters):
                cm = self._clusters[c_idx]
                cm.dirty_pack = True
                if idx in cm.overflow_indices:
                    cm.overflow_indices.remove(idx)
                self._recompute_cluster_meta(c_idx)
                self._sync_cluster_tensors()
        return True

    def _query_vectors(
        self,
        unit_queries: torch.Tensor,
        *,
        mode: str = "exact_prune",
        nprobe: int | None = None,
        return_all_scores: bool = False,
        top_k: int | None = None,
    ) -> IndexQueryResult:
        """Query using ``[C, D]`` unit-normalized feature vectors (max-pooled across C)."""
        t0 = time.perf_counter()
        if unit_queries.ndim == 1:
            q = unit_queries.unsqueeze(0)
        elif unit_queries.ndim == 2:
            q = unit_queries
        else:
            raise ValueError(f"Expected [D] or [C, D] query vectors, got {tuple(unit_queries.shape)}")
        q = q.to(dtype=torch.float32, device=self._device)
        q = q / q.norm(dim=-1, keepdim=True).clamp_min(_EPS_NORM)

        total_n = self._alive_count
        if total_n == 0 or self._weights is None or self._biases is None or self._thresholds is None:
            lat = (time.perf_counter() - t0) * 1e6
            return IndexQueryResult([], [], None, "brute_force", 0, self.num_clusters, 0, 0, lat)

        use_ivf = self._should_use_ivf() and mode in ("exact_prune", "nprobe")
        if not use_ivf:
            # Exact single-GEMM brute-force bypass (zero overhead at small N!).
            n_rows = self._row_count
            logits = F.linear(q, self._weights[:n_rows], self._biases[:n_rows])  # [C, n_rows]
            peak_logits = logits.max(dim=0).values
            probs_t = torch.sigmoid(peak_logits)
            alive_mask = torch.tensor(self._alive[:n_rows], dtype=torch.bool, device=self._device)
            hits_mask = alive_mask & (probs_t >= self._thresholds[:n_rows])
            hit_idx = torch.nonzero(hits_mask, as_tuple=False).squeeze(-1).tolist()
            hits = sorted(
                [(self._lesson_order[i], float(probs_t[i].item())) for i in hit_idx],
                key=lambda p: p[1],
                reverse=True,
            )
            if top_k is not None:
                hits = hits[: int(top_k)]
            lat = (time.perf_counter() - t0) * 1e6
            scores_all = probs_t if return_all_scores else None
            return IndexQueryResult(
                [h[0] for h in hits],
                [h[1] for h in hits],
                scores_all,
                "brute_force",
                0,
                self.num_clusters,
                total_n,
                total_n,
                lat,
            )

        assert self._centroids is not None
        assert self._c_cos_theta is not None and self._c_sin_theta is not None
        assert self._c_max_wnorm is not None and self._c_min_wnorm is not None
        assert self._c_max_margin is not None and self._c_unprunable is not None
        assert self._c_nonempty is not None

        k_total = len(self._clusters)
        s = (q @ self._centroids.transpose(0, 1)).clamp(-1.0, 1.0)  # [C, K]

        if mode == "exact_prune":
            # Spherical triangle-inequality upper bound (100% mathematically exact!).
            s_perp = torch.sqrt((1.0 - s * s).clamp_min(0.0))
            cos_t = self._c_cos_theta.unsqueeze(0)
            sin_t = self._c_sin_theta.unsqueeze(0)
            ub_cos = torch.where(s >= cos_t, torch.ones_like(s), s * cos_t + s_perp * sin_t)
            max_wn = self._c_max_wnorm.unsqueeze(0)
            min_wn = self._c_min_wnorm.unsqueeze(0)
            ub_dot = torch.where(ub_cos >= 0.0, max_wn * ub_cos, min_wn * ub_cos)
            ub_margin = ub_dot + self._c_max_margin.unsqueeze(0)  # [C, K]
            can_fire = self._c_nonempty & (self._c_unprunable | (ub_margin.max(dim=0).values >= -_BOUND_PAD))
            cand_clusters = torch.nonzero(can_fire, as_tuple=False).squeeze(-1).tolist()
        else:
            # Fast sub-linear top-nprobe MIPS lookup.
            eff_nprobe = min(k_total, self.nprobe if nprobe is None else max(1, int(nprobe)))
            cluster_scores = s.max(dim=0).values
            cluster_scores = cluster_scores.masked_fill(~self._c_nonempty, -2.0)
            cand_clusters = torch.topk(cluster_scores, k=eff_nprobe).indices.tolist()

        # If exact_prune couldn't skip >= 20% of clusters, skip index_select gather overhead
        # and run the contiguous single GEMM directly!
        if mode == "exact_prune" and len(cand_clusters) > int(0.8 * k_total):
            n_rows = self._row_count
            logits = F.linear(q, self._weights[:n_rows], self._biases[:n_rows])
            peak_logits = logits.max(dim=0).values
            probs_t = torch.sigmoid(peak_logits)
            alive_mask = torch.tensor(self._alive[:n_rows], dtype=torch.bool, device=self._device)
            hits_mask = alive_mask & (probs_t >= self._thresholds[:n_rows])
            hit_idx = torch.nonzero(hits_mask, as_tuple=False).squeeze(-1).tolist()
            hits = sorted(
                [(self._lesson_order[i], float(probs_t[i].item())) for i in hit_idx],
                key=lambda p: p[1],
                reverse=True,
            )
            if top_k is not None:
                hits = hits[: int(top_k)]
            lat = (time.perf_counter() - t0) * 1e6
            scores_all = probs_t if return_all_scores else None
            return IndexQueryResult(
                [h[0] for h in hits],
                [h[1] for h in hits],
                scores_all,
                mode,
                len(cand_clusters),
                k_total,
                total_n,
                total_n,
                lat,
            )

        # Zero-copy evaluation directly over contiguous packed cluster slices!
        hits: list[tuple[str, float]] = []
        lessons_scored = 0
        scores_all = (
            torch.zeros((len(self._lesson_order),), dtype=torch.float32, device=self._device)
            if return_all_scores
            else None
        )
        can_use_packed = (
            self._packed_weights is not None
            and self._packed_biases is not None
            and self._packed_thresholds is not None
        )
        for c_idx in cand_clusters:
            cm = self._clusters[c_idx]
            if not cm.members:
                continue
            if can_use_packed and not cm.dirty_pack:
                s0, s1 = cm.packed_start, cm.packed_end
                if s1 > s0:
                    lessons_scored += s1 - s0
                    lg = F.linear(q, self._packed_weights[s0:s1], self._packed_biases[s0:s1])
                    pk = lg.max(dim=0).values
                    pr = torch.sigmoid(pk)
                    th = self._packed_thresholds[s0:s1]
                    hi = torch.nonzero(pr >= th, as_tuple=False).squeeze(-1).tolist()
                    for li in hi:
                        hits.append((cm.packed_ids[li], float(pr[li].item())))
                    if scores_all is not None:
                        for li in range(s1 - s0):
                            scores_all[self._packed_to_global[s0 + li]] = pr[li]
                if cm.overflow_indices:
                    ov = cm.overflow_indices
                    ov_t = torch.tensor(ov, dtype=torch.long, device=self._device)
                    lessons_scored += len(ov)
                    lg = F.linear(q, self._weights.index_select(0, ov_t), self._biases.index_select(0, ov_t))
                    pk = lg.max(dim=0).values
                    pr = torch.sigmoid(pk)
                    th = self._thresholds.index_select(0, ov_t)
                    hi = torch.nonzero(pr >= th, as_tuple=False).squeeze(-1).tolist()
                    for li in hi:
                        hits.append((self._lesson_order[ov[li]], float(pr[li].item())))
                    if scores_all is not None:
                        scores_all.index_copy_(0, ov_t, pr)
            elif cm.member_tensor is not None:
                mt = cm.member_tensor
                m_cpu = cm.members
                lessons_scored += len(m_cpu)
                lg = F.linear(q, self._weights.index_select(0, mt), self._biases.index_select(0, mt))
                pk = lg.max(dim=0).values
                pr = torch.sigmoid(pk)
                th = self._thresholds.index_select(0, mt)
                hi = torch.nonzero(pr >= th, as_tuple=False).squeeze(-1).tolist()
                for li in hi:
                    hits.append((self._lesson_order[m_cpu[li]], float(pr[li].item())))
                if scores_all is not None:
                    scores_all.index_copy_(0, mt, pr)

        hits.sort(key=lambda p: p[1], reverse=True)
        if top_k is not None:
            hits = hits[: int(top_k)]

        lat = (time.perf_counter() - t0) * 1e6
        return IndexQueryResult(
            [h[0] for h in hits],
            [h[1] for h in hits],
            scores_all,
            mode,
            len(cand_clusters),
            k_total,
            lessons_scored,
            total_n,
            lat,
        )

    def query(
        self,
        features: torch.Tensor,
        *,
        mode: str = "exact_prune",
        nprobe: int | None = None,
        return_all_scores: bool = False,
        top_k: int | None = None,
    ) -> IndexQueryResult:
        """Query pre-extracted ``[D]`` or ``[C, D]`` L2-normalized feature vector(s)."""
        return self._query_vectors(
            features, mode=mode, nprobe=nprobe, return_all_scores=return_all_scores, top_k=top_k
        )

    def query_turn(
        self,
        hidden_seq: torch.Tensor,
        *,
        turn_start_idx: int = 0,
        window_size: int = 8,
        window_stride: int = 2,
        pool_mode: str = "window_max",
        mode: str = "exact_prune",
        nprobe: int | None = None,
        top_k: int | None = None,
        is_hc: bool = False,
    ) -> IndexQueryResult:
        """Query a turn inside a potentially long conversation sequence ``[T, D]``."""
        x = hidden_seq.mean(dim=1) if (hidden_seq.ndim == 3 and is_hc) else hidden_seq
        if pool_mode == "window_max":
            if x.ndim == 1:
                u = x.unsqueeze(0)
            else:
                u = extract_latest_turn_windows(
                    x,
                    turn_start_idx=turn_start_idx,
                    window_size=window_size,
                    window_stride=window_stride,
                )
        else:
            if x.ndim == 2:
                u = x[turn_start_idx:].mean(dim=0, keepdim=True) if turn_start_idx < x.shape[0] else x[-1:]
            else:
                u = x.unsqueeze(0)
        return self._query_vectors(u, mode=mode, nprobe=nprobe, top_k=top_k)


@dataclass(frozen=True)
class ActiveSlotSelection:
    """Telemetry returned by ``ActiveSlotSinterRuntime.prepare_request(...)``."""

    active_lesson_ids: list[str]
    probs: list[float]
    agc_shift: float
    active_rows: int
    lookup_ms: float
    sinter_ms: float
    mode_used: str
    clusters_scanned: int
    lessons_scored: int


class ActiveSlotSinterRuntime:
    """O(1)-decode & O(1)-JIT-sinter runtime backed by a tiny fixed-address bank slot."""

    def __init__(
        self,
        adapter: MemoryAttentionAdapter,
        *,
        max_active: int = 4,
        rows_per_lesson: int = 8,
        num_slots: int = 8,
        max_batch_tokens: int = 512,
        device: str | torch.device = "cpu",
        gate: LayerHiddenRelevanceGate | None = None,
        consolidator: AnalyticProjectionConsolidator | None = None,
        ivf_min_lessons: int = 128,
        nprobe: int = 8,
        force_ivf: bool = False,
        agc_knee: float = 1.0,
        soft_knee: bool = False,
        pool_mode: str = "window_max",
        window_size: int = 8,
        window_stride: int = 2,
    ) -> None:
        if max_active <= 0 or rows_per_lesson <= 0 or num_slots <= 0:
            raise ValueError("max_active, rows_per_lesson, and num_slots must be positive")
        self.adapter = adapter
        self.max_active = int(max_active)
        self.rows_per_lesson = int(rows_per_lesson)
        self.num_slots = int(num_slots)
        self.device = torch.device(device)
        self.agc_knee = float(agc_knee)
        self.soft_knee = bool(soft_knee)
        self.pool_mode = str(pool_mode)
        self.window_size = int(window_size)
        self.window_stride = int(window_stride)
        self._lock = threading.RLock()

        # Solo raw lesson library (add/remove is strictly O(1), zero global rebuild!).
        self.library: dict[str, LessonSpec] = {}
        self.gate: LayerHiddenRelevanceGate | None = gate
        self.index = IVFMIPSLessonIndex(
            gate=gate,
            ivf_min_lessons=ivf_min_lessons,
            nprobe=nprobe,
            force_ivf=force_ivf,
        )
        self.consolidator = (
            consolidator if consolidator is not None else AnalyticProjectionConsolidator()
        )

        # Tiny fixed-address active bank: ONLY max_active * rows_per_lesson rows!
        self.max_active_rows = self.max_active * self.rows_per_lesson
        self.pool = UniversalMemoryBankPool(
            adapter,
            capacity=self.num_slots,
            max_rows=self.max_active_rows,
            max_batch_tokens=max_batch_tokens,
            device=self.device,
        )

    def add_lesson(self, spec: LessonSpec, gate_entry: LessonGateEntry) -> None:
        """Strictly O(1) library insert + O(K) incremental index insert (no O(N^3)!)."""
        with self._lock:
            self.library[spec.lesson_id] = spec
            if self.gate is None:
                self.gate = LayerHiddenRelevanceGate(
                    feature_dim=int(gate_entry.weight.shape[0]),
                    pool_mode=self.pool_mode,
                    window_size=self.window_size,
                    window_stride=self.window_stride,
                    device=self.device,
                )
            self.gate.add_entry(gate_entry)
            self.index.add_lesson(gate_entry)

    def remove_lesson(self, lesson_id: str) -> bool:
        """Strictly O(1) library remove + local cluster metadata update."""
        with self._lock:
            existed = self.library.pop(lesson_id, None) is not None
            if self.gate is not None:
                self.gate.remove_lesson(lesson_id)
            self.index.remove_lesson(lesson_id)
            return existed

    def _compute_agc_shift(self, gains: Sequence[float]) -> float:
        if len(gains) <= 1:
            return 0.0
        energy = math.sqrt(sum(math.exp(min(float(g), 80.0)) ** 2 for g in gains))
        if energy <= 0.0:
            return 0.0
        if self.soft_knee:
            target = self.agc_knee * math.tanh(energy / self.agc_knee)
            scale = min(1.0, target / energy)
        else:
            scale = 1.0 if energy <= self.agc_knee else (self.agc_knee / energy)
        return math.log(max(scale, 1e-38))

    def prepare_request(
        self,
        hidden_states: torch.Tensor | None = None,
        *,
        slot_idx: int = 0,
        turn_start_idx: int = 0,
        force_lesson_ids: Sequence[str] | None = None,
        router_weight: torch.Tensor | None = None,
        mode: str = "exact_prune",
        nprobe: int | None = None,
        is_hc: bool = False,
    ) -> ActiveSlotSelection:
        """Select up to ``max_active`` lessons and JIT-sinter them into fixed slot ``slot_idx``."""
        if not (0 <= slot_idx < self.num_slots):
            raise ValueError(f"slot_idx={slot_idx} out of range [0, {self.num_slots})")

        t_lookup = time.perf_counter()
        if force_lesson_ids is not None:
            active_ids = [lid for lid in dict.fromkeys(force_lesson_ids) if lid in self.library][: self.max_active]
            probs = [1.0] * len(active_ids)
            mode_used = "forced"
            clusters_scanned = 0
            lessons_scored = 0
        else:
            if hidden_states is None:
                raise ValueError("Provide hidden_states or force_lesson_ids")
            qres = self.index.query_turn(
                hidden_states,
                turn_start_idx=turn_start_idx,
                window_size=(self.gate.window_size if self.gate is not None else self.window_size),
                window_stride=(self.gate.window_stride if self.gate is not None else self.window_stride),
                pool_mode=(self.gate.pool_mode if self.gate is not None else self.pool_mode),
                mode=mode,
                nprobe=nprobe,
                top_k=self.max_active,
                is_hc=is_hc,
            )
            active_ids = [lid for lid in qres.active_lesson_ids if lid in self.library][: self.max_active]
            probs = qres.probs[: len(active_ids)]
            mode_used = qres.mode_used
            clusters_scanned = qres.clusters_scanned
            lessons_scored = qres.lessons_scored
        lookup_ms = (time.perf_counter() - t_lookup) * 1e3

        t_sinter = time.perf_counter()
        if not active_ids:
            with torch.inference_mode(False):
                self.pool.lengths[slot_idx] = 0
                self.pool.row_biases[slot_idx].fill_(-float("inf"))
            return ActiveSlotSelection(
                active_lesson_ids=[],
                probs=[],
                agc_shift=0.0,
                active_rows=0,
                lookup_ms=lookup_ms,
                sinter_ms=(time.perf_counter() - t_sinter) * 1e3,
                mode_used=mode_used,
                clusters_scanned=clusters_scanned,
                lessons_scored=lessons_scored,
            )

        # JIT Active-Set Sintering over ONLY k <= max_active lessons (O(k^3) = O(1)!).
        active_specs = [self.library[lid] for lid in active_ids]
        pairs = self.consolidator.consolidate_layer(active_specs, router_weight=router_weight)
        k_cat = torch.cat([p[0] for p in pairs], dim=0)
        v_cat = torch.cat([p[1] for p in pairs], dim=0)
        active_rows = int(k_cat.shape[0])
        if active_rows > self.max_active_rows:
            raise ValueError(
                f"Active sintered rows ({active_rows}) exceed max_active_rows ({self.max_active_rows})"
            )

        # Gains + Bus AGC
        gains: list[float] = []
        for lid in active_ids:
            if self.gate is not None and lid in self.gate.entries:
                gains.append(float(self.gate.entries[lid].gain_active))
            else:
                gains.append(0.0)
        agc_shift = self._compute_agc_shift(gains)

        with torch.inference_mode(False):
            if self.pool.adapter.is_quantized_kv:
                kq, ks = _quantize_int8_per_token_head(k_cat)
                vq, vs = _quantize_int8_per_token_head(v_cat)
                self.pool._copy_tensors_to_slot(
                    slot_idx, active_rows,
                    kq.to(self.device), vq.to(self.device),
                    ks.to(self.device), vs.to(self.device),
                    non_blocking=False,
                )
            else:
                self.pool._copy_tensors_to_slot(
                    slot_idx, active_rows,
                    k_cat.to(self.device), v_cat.to(self.device),
                    None, None,
                    non_blocking=False,
                )
            self.pool.row_biases[slot_idx].fill_(-float("inf"))
            cursor = 0
            for (kc, _), g_val in zip(pairs, gains):
                r = int(kc.shape[0])
                self.pool.row_biases[slot_idx, cursor : cursor + r] = float(g_val + agc_shift)
                cursor += r

        sinter_ms = (time.perf_counter() - t_sinter) * 1e3
        return ActiveSlotSelection(
            active_lesson_ids=active_ids,
            probs=probs,
            agc_shift=agc_shift,
            active_rows=active_rows,
            lookup_ms=lookup_ms,
            sinter_ms=sinter_ms,
            mode_used=mode_used,
            clusters_scanned=clusters_scanned,
            lessons_scored=lessons_scored,
        )
