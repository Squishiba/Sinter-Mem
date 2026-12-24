# SPDX-License-Identifier: Apache-2.0
"""Stage 1 Lesson Admission Head (~50 us, model-agnostic MIL interrupt detector).

Taps the same mid-depth layer hidden states ``H [T, D]`` (or HyperConnection
``[T, S, D]`` / single vector ``[D]``) as ``LayerHiddenRelevanceGate`` and
classifies each turn into:
  0: ``"disposable"``     (one-off reply, "just for this message", "don't save")
  1: ``"session"``        (temporary task context for the current conversation)
  2: ``"durable_lesson"`` (lasting preference, correction, or reusable rule)

Architecture:
- Global branch over ``[L2_norm(last_token), L2_norm(mean_token)]`` (dim ``2D``).
- Per-window MIL branch over L2-normalized sliding-window mean chunks
  ``extract_window_features(H)`` (dim ``D``), max-pooled across windows so a
  correction buried inside a long turn or tool output never dilutes.
- Pure tensorized additive log-odds fusion: ``logits = global_logits + mil_logits``.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import time
from typing import Any, Sequence

import torch
from torch import nn
from torch.nn import functional as F

from .relevance_gate import (
    _extract_batched_window_features,
    _l2_normalize,
    extract_window_features,
)

ADMISSION_FORMAT = "uam-admission-head/v1"
ADMISSION_LABELS: tuple[str, str, str] = ("disposable", "session", "durable_lesson")


@dataclass(frozen=True)
class AdmissionDecision:
    """Output of ``LessonAdmissionHead.decide(...)``."""

    label: str
    probs: tuple[float, float, float]
    p_admit: float
    triggered: bool
    peak_window_idx: int
    latency_us: float


class LessonAdmissionHead(nn.Module):
    """Lightweight 3-class MIL turn-admission head (disposable / session / durable_lesson)."""

    def __init__(
        self,
        hidden_dim: int,
        *,
        bottleneck_dim: int = 128,
        window_size: int = 8,
        window_stride: int = 2,
        dropout: float = 0.0,
        device: str | torch.device = "cpu",
        dtype: torch.dtype = torch.float32,
    ) -> None:
        super().__init__()
        if hidden_dim <= 0:
            raise ValueError(f"hidden_dim must be positive, got {hidden_dim}")
        if bottleneck_dim < 0:
            raise ValueError(f"bottleneck_dim must be >= 0, got {bottleneck_dim}")
        if window_size <= 0 or window_stride <= 0:
            raise ValueError("window_size and window_stride must be positive")
        self.hidden_dim = int(hidden_dim)
        self.bottleneck_dim = int(bottleneck_dim)
        self.window_size = int(window_size)
        self.window_stride = int(window_stride)
        self.dropout = float(dropout)
        self.num_classes = len(ADMISSION_LABELS)

        dev = torch.device(device)
        in_global = 2 * self.hidden_dim
        if self.bottleneck_dim == 0:
            self.global_head: nn.Module = nn.Linear(in_global, self.num_classes, device=dev, dtype=dtype)
            self.window_head: nn.Module = nn.Linear(self.hidden_dim, self.num_classes, device=dev, dtype=dtype)
        else:
            drop_g: nn.Module = nn.Dropout(self.dropout) if self.dropout > 0.0 else nn.Identity()
            drop_w: nn.Module = nn.Dropout(self.dropout) if self.dropout > 0.0 else nn.Identity()
            self.global_head = nn.Sequential(
                nn.LayerNorm(in_global, device=dev, dtype=dtype),
                nn.Linear(in_global, self.bottleneck_dim, device=dev, dtype=dtype),
                nn.SiLU(),
                drop_g,
                nn.Linear(self.bottleneck_dim, self.num_classes, device=dev, dtype=dtype),
            )
            self.window_head = nn.Sequential(
                nn.LayerNorm(self.hidden_dim, device=dev, dtype=dtype),
                nn.Linear(self.hidden_dim, self.bottleneck_dim, device=dev, dtype=dtype),
                nn.SiLU(),
                drop_w,
                nn.Linear(self.bottleneck_dim, self.num_classes, device=dev, dtype=dtype),
            )

    def _model_dtype(self) -> torch.dtype:
        return next(self.parameters()).dtype

    def _prepare_seq(
        self,
        hidden_states: torch.Tensor,
        *,
        is_hc: bool = False,
    ) -> tuple[torch.Tensor, bool, bool]:
        """Return ``(x_btd [B, T, D], squeeze_batch, is_single_vec)``."""
        x = hidden_states.to(dtype=self._model_dtype())
        if x.ndim == 1:
            return x.view(1, 1, self.hidden_dim), True, True
        if x.ndim == 2:
            return x.unsqueeze(0), True, False
        if x.ndim == 3:
            if is_hc:
                return x.mean(dim=1).unsqueeze(0), True, False
            return x, False, False
        if x.ndim == 4:
            # Batched HC [B, T, S, D] -> mean over S
            return x.mean(dim=2), False, False
        raise ValueError(
            f"Expected 1D/2D/3D/4D hidden_states ending in D={self.hidden_dim}, got {tuple(hidden_states.shape)}"
        )

    def _extract_pair(
        self,
        x_btd: torch.Tensor,
        *,
        eps: float = 1e-6,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return ``(global_vec [B, 2D], win_feats [B, C, D])`` with zero host syncs."""
        last_n = _l2_normalize(x_btd[:, -1, :], eps=eps)
        mean_n = _l2_normalize(x_btd.mean(dim=1), eps=eps)
        g_vec = torch.cat((last_n, mean_n), dim=-1)
        win_u = _extract_batched_window_features(
            x_btd,
            window_size=self.window_size,
            window_stride=self.window_stride,
            out_dtype=x_btd.dtype,
            eps=eps,
        )
        return g_vec, win_u

    def _score_pair(
        self,
        g_vec: torch.Tensor,
        win_u: torch.Tensor,
        *,
        lse_tau: float | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return ``(combined_logits [B, 3], win_logits [B, C, 3])``."""
        g_logits = self.global_head(g_vec)       # [B, 3]
        w_logits = self.window_head(win_u)       # [B, C, 3]
        if lse_tau is not None:
            w_pool = lse_tau * torch.logsumexp(w_logits / lse_tau, dim=1)
        else:
            w_pool = w_logits.max(dim=1).values
        return g_logits + w_pool, w_logits

    def forward(
        self,
        hidden_states: torch.Tensor,
        *,
        is_hc: bool = False,
        lse_tau: float | None = None,
    ) -> torch.Tensor:
        """Graph-safe forward returning ``[3]`` (for ``[D]``/``[T, D]``/HC) or ``[B, 3]`` logits."""
        x_btd, squeeze, _ = self._prepare_seq(hidden_states, is_hc=is_hc)
        if int(x_btd.shape[-1]) != self.hidden_dim:
            raise ValueError(
                f"hidden_states last dim {x_btd.shape[-1]} != hidden_dim {self.hidden_dim}"
            )
        g_vec, win_u = self._extract_pair(x_btd)
        logits, _ = self._score_pair(g_vec, win_u, lse_tau=lse_tau)
        return logits.squeeze(0) if squeeze else logits

    @torch.no_grad()
    def decide(
        self,
        hidden_states: torch.Tensor,
        *,
        threshold: float = 0.65,
        include_session: bool = False,
        is_hc: bool = False,
    ) -> AdmissionDecision:
        """Run fast Stage-1 admission classification on one turn."""
        t0 = time.perf_counter()
        was_training = self.training
        self.eval()
        try:
            x_btd, _, is_single_vec = self._prepare_seq(hidden_states, is_hc=is_hc)
            if int(x_btd.shape[-1]) != self.hidden_dim:
                raise ValueError(
                    f"hidden_states last dim {x_btd.shape[-1]} != hidden_dim {self.hidden_dim}"
                )
            g_vec, win_u = self._extract_pair(x_btd)
            logits, w_logits = self._score_pair(g_vec, win_u, lse_tau=None)
            probs_t = torch.softmax(logits[0].float(), dim=-1)
            probs_list = probs_t.tolist()
            pred_idx = int(torch.argmax(probs_t).item())
            peak_win = -1 if is_single_vec else int(torch.argmax(w_logits[0, :, 2]).item())
        finally:
            if was_training:
                self.train()

        probs = (float(probs_list[0]), float(probs_list[1]), float(probs_list[2]))
        p_admit = probs[1] + probs[2] if include_session else probs[2]
        latency_us = (time.perf_counter() - t0) * 1e6
        return AdmissionDecision(
            label=ADMISSION_LABELS[pred_idx],
            probs=probs,
            p_admit=float(p_admit),
            triggered=bool(p_admit >= threshold),
            peak_window_idx=peak_win,
            latency_us=float(latency_us),
        )

    def _precompute_features(
        self,
        seqs: Sequence[torch.Tensor],
        *,
        is_hc: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Pre-extract ``(g_vecs [N, 2D], w_pad [N, C_max, D], w_mask [N, C_max])``."""
        dtype = self._model_dtype()
        dev = next(self.parameters()).device
        g_list: list[torch.Tensor] = []
        w_list: list[torch.Tensor] = []
        for s in seqs:
            x = s.detach().to(device=dev, dtype=dtype)
            if x.ndim == 1:
                x = x.unsqueeze(0)
            elif x.ndim == 3 and is_hc:
                x = x.mean(dim=1)
            elif x.ndim != 2:
                raise ValueError(f"Expected 1D/2D (or 3D HC) sequence, got {tuple(s.shape)}")
            if int(x.shape[-1]) != self.hidden_dim:
                raise ValueError(f"Sequence dim {x.shape[-1]} != hidden_dim {self.hidden_dim}")
            last_n = _l2_normalize(x[-1], eps=1e-6)
            mean_n = _l2_normalize(x.mean(dim=0), eps=1e-6)
            g_list.append(torch.cat((last_n, mean_n), dim=-1))
            w_list.append(
                extract_window_features(
                    x,
                    window_size=self.window_size,
                    window_stride=self.window_stride,
                    out_dtype=dtype,
                    eps=1e-6,
                )
            )
        g_all = torch.stack(g_list, dim=0)
        c_max = max(int(w.shape[0]) for w in w_list)
        w_pad = torch.zeros((len(w_list), c_max, self.hidden_dim), dtype=dtype, device=dev)
        w_mask = torch.zeros((len(w_list), c_max), dtype=torch.bool, device=dev)
        for i, w in enumerate(w_list):
            c = int(w.shape[0])
            w_pad[i, :c] = w
            w_mask[i, :c] = True
        return g_all, w_pad, w_mask

    @staticmethod
    def _metrics(logits: torch.Tensor, labels: torch.Tensor, prefix: str) -> dict[str, float]:
        preds = logits.argmax(dim=-1)
        acc = float((preds == labels).float().mean().item())
        tp = int(((preds == 2) & (labels == 2)).sum().item())
        fp = int(((preds == 2) & (labels != 2)).sum().item())
        fn = int(((preds != 2) & (labels == 2)).sum().item())
        non_dur = int((labels != 2).sum().item())
        prec = tp / max(tp + fp, 1)
        rec = tp / max(tp + fn, 1)
        f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0.0 else 0.0
        ftr = fp / max(non_dur, 1)
        return {
            f"{prefix}_acc": acc,
            f"{prefix}_durable_precision": prec,
            f"{prefix}_durable_recall": rec,
            f"{prefix}_durable_f1": f1,
            f"{prefix}_false_trigger_rate": ftr,
        }

    def fit_from_hidden(
        self,
        train_seqs: Sequence[torch.Tensor],
        train_labels: Sequence[int],
        *,
        val_seqs: Sequence[torch.Tensor] | None = None,
        val_labels: Sequence[int] | None = None,
        epochs: int = 80,
        lr: float = 3e-3,
        weight_decay: float = 1e-2,
        class_weights: Sequence[float] | None = None,
        seed: int = 42,
        is_hc: bool = False,
        lse_warmup_frac: float = 0.35,
    ) -> dict[str, float]:
        """Deterministic CPU trainer using 2-stage LogSumExp -> hard-max MIL pooling."""
        if len(train_seqs) != len(train_labels) or not train_seqs:
            raise ValueError("train_seqs and train_labels must be non-empty and equal length")
        dev = next(self.parameters()).device
        y_tr = torch.tensor([int(y) for y in train_labels], dtype=torch.long, device=dev)
        if bool(((y_tr < 0) | (y_tr >= self.num_classes)).any().item()):
            raise ValueError(f"train_labels must be in [0, {self.num_classes - 1}]")

        g_tr, w_tr, m_tr = self._precompute_features(train_seqs, is_hc=is_hc)
        has_val = val_seqs is not None and val_labels is not None and len(val_seqs) > 0
        if has_val:
            assert val_seqs is not None and val_labels is not None
            g_va, w_va, m_va = self._precompute_features(val_seqs, is_hc=is_hc)
            y_va = torch.tensor([int(y) for y in val_labels], dtype=torch.long, device=dev)

        cw = (
            torch.tensor([float(c) for c in class_weights], dtype=torch.float32, device=dev)
            if class_weights is not None
            else None
        )

        torch.manual_seed(int(seed))
        warmup_epochs = max(1, int(round(epochs * lse_warmup_frac)))
        with torch.inference_mode(False):
            opt = torch.optim.AdamW(self.parameters(), lr=float(lr), weight_decay=float(weight_decay))
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs, 1))
            self.train()
            for ep in range(epochs):
                tau: float | None = 0.5 if ep < warmup_epochs else None
                opt.zero_grad()
                gl = self.global_head(g_tr)
                wl = self.window_head(w_tr).masked_fill(~m_tr.unsqueeze(-1), -1e4)
                wp = tau * torch.logsumexp(wl / tau, dim=1) if tau is not None else wl.max(dim=1).values
                logits = gl + wp
                loss = F.cross_entropy(logits.float(), y_tr, weight=cw)
                loss.backward()
                opt.step()
                sched.step()

            self.eval()
            with torch.no_grad():
                gl_t = self.global_head(g_tr)
                wl_t = self.window_head(w_tr).masked_fill(~m_tr.unsqueeze(-1), -1e4)
                logits_tr = gl_t + wl_t.max(dim=1).values
                metrics = {
                    "train_loss": float(F.cross_entropy(logits_tr.float(), y_tr, weight=cw).item()),
                    **self._metrics(logits_tr, y_tr, "train"),
                }
                if has_val:
                    gl_v = self.global_head(g_va)
                    wl_v = self.window_head(w_va).masked_fill(~m_va.unsqueeze(-1), -1e4)
                    logits_va = gl_v + wl_v.max(dim=1).values
                    metrics["val_loss"] = float(F.cross_entropy(logits_va.float(), y_va, weight=cw).item())
                    metrics.update(self._metrics(logits_va, y_va, "val"))
        return metrics

    def head_config(self) -> dict[str, Any]:
        return {
            "hidden_dim": self.hidden_dim,
            "bottleneck_dim": self.bottleneck_dim,
            "window_size": self.window_size,
            "window_stride": self.window_stride,
            "dropout": self.dropout,
            "labels": list(ADMISSION_LABELS),
        }

    def head_state_dict(self) -> dict[str, Any]:
        return {
            "format": ADMISSION_FORMAT,
            "config": self.head_config(),
            "state_dict": {k: v.detach().cpu().clone() for k, v in self.state_dict().items()},
        }

    def load_head_state_dict(self, state: dict[str, Any]) -> None:
        if state.get("format") != ADMISSION_FORMAT:
            raise ValueError(
                f"Unsupported admission head format {state.get('format')!r}; expected {ADMISSION_FORMAT!r}"
            )
        cfg = state.get("config", {})
        if int(cfg.get("hidden_dim", self.hidden_dim)) != self.hidden_dim:
            raise ValueError(
                f"hidden_dim mismatch: state={cfg.get('hidden_dim')} vs head={self.hidden_dim}"
            )
        if int(cfg.get("bottleneck_dim", self.bottleneck_dim)) != self.bottleneck_dim:
            raise ValueError(
                f"bottleneck_dim mismatch: state={cfg.get('bottleneck_dim')} vs head={self.bottleneck_dim}"
            )
        if int(cfg.get("window_size", self.window_size)) != self.window_size:
            raise ValueError(
                f"window_size mismatch: state={cfg.get('window_size')} vs head={self.window_size}"
            )
        if int(cfg.get("window_stride", self.window_stride)) != self.window_stride:
            raise ValueError(
                f"window_stride mismatch: state={cfg.get('window_stride')} vs head={self.window_stride}"
            )
        self.load_state_dict(state["state_dict"], strict=True)

    @classmethod
    def from_state_dict(
        cls,
        state: dict[str, Any],
        *,
        device: str | torch.device = "cpu",
    ) -> "LessonAdmissionHead":
        if state.get("format") != ADMISSION_FORMAT:
            raise ValueError(
                f"Unsupported admission head format {state.get('format')!r}; expected {ADMISSION_FORMAT!r}"
            )
        cfg = state["config"]
        head = cls(
            hidden_dim=int(cfg["hidden_dim"]),
            bottleneck_dim=int(cfg["bottleneck_dim"]),
            window_size=int(cfg["window_size"]),
            window_stride=int(cfg["window_stride"]),
            dropout=float(cfg.get("dropout", 0.0)),
            device=device,
        )
        head.load_head_state_dict(state)
        return head
