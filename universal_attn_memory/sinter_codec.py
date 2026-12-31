# SPDX-License-Identifier: Apache-2.0
"""Dual-Head Sinter-Codec (Z_sinter): Isotropic Routing Key + Invertible Payload Slots.

Solves the fundamental mismatch of off-the-shelf search embedders for neural
memory pads and cross-model bridges:
- **Slot 0 (Isotropic Routing Key `k in R^{d_z}`):** Contrastively trained on
  Fact <-> Question pairs + hard look-alike distractors + hyperspherical
  uniformity regularization so MoE bank routing & cross-model retrieval stay
  sharp and cone-free, while opposing negations on the same entity share a
  topic key for clean supersession.
- **Slots 1..S-1 (Invertible Exact-Payload Slots `P in R^{(S-1) x d_z}`):**
  Trained with a lightweight causal Transformer autoencoder decoder to
  reconstruct exact original tokens verbatim (proper nouns, numbers, days,
  negations) — proving zero lexical information is lost inside Z_sinter.

Once trained on general text + QA/negation data, ``SinterDualCodec`` is frozen
forever as a model-agnostic "USB-C v2" canonical standard.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .canonical_bridge import VersionedPadCheckpointStore, _PerceiverBlock, deterministic_slot_pool

CODEC_FORMAT = "sinter-dual-codec/v1"


@dataclass(frozen=True)
class SinterCodecConfig:
    backbone_name: str = "BAAI/bge-large-en-v1.5"
    canonical_dim: int = 1024
    num_slots: int = 16
    unfreeze_top_layers: int = 8
    dropout: float = 0.05

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def uniformity_loss(z: torch.Tensor, t: float = 2.0) -> torch.Tensor:
    """Wang & Isola hyperspherical uniformity loss (prevents cone anisotropy)."""
    if z.shape[0] < 2:
        return torch.zeros((), device=z.device, dtype=z.dtype)
    zn = F.normalize(z.float(), p=2, dim=-1, eps=1e-6)
    sq_pdist = torch.pdist(zn, p=2).pow(2)
    return torch.log(torch.exp(-float(t) * sq_pdist).mean().clamp_min(1e-12))


def contrastive_routing_loss(
    fact_keys: torch.Tensor,
    query_keys: torch.Tensor,
    hard_neg_keys: torch.Tensor | None = None,
    *,
    temperature: float = 0.06,
    hard_neg_margin: float = 0.35,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Symmetric InfoNCE between Fact <-> Question keys + hard look-alike distractor margin."""
    fk = F.normalize(fact_keys.float(), p=2, dim=-1, eps=1e-6)  # [B, D]
    qk = F.normalize(query_keys.float(), p=2, dim=-1, eps=1e-6)  # [B, D]
    b = int(fk.shape[0])
    logits = (qk @ fk.transpose(0, 1)) / float(temperature)  # [B, B]
    labels = torch.arange(b, device=fk.device)
    loss_q2f = F.cross_entropy(logits, labels)
    loss_f2q = F.cross_entropy(logits.transpose(0, 1), labels)
    loss = 0.5 * (loss_q2f + loss_f2q)

    # Hard negative look-alike suppression (e.g. unanswerable SQuAD v2 / wrong-person Q)
    hn_loss_val = 0.0
    if hard_neg_keys is not None and hard_neg_keys.shape[0] == b:
        hk = F.normalize(hard_neg_keys.float(), p=2, dim=-1, eps=1e-6)
        hn_cos = (fk * hk).sum(dim=-1)
        pos_cos = (fk * qk).sum(dim=-1)
        # Push hard distractor below margin AND below matched positive by >= 0.25
        hn_pen = F.relu(hn_cos - float(hard_neg_margin)).mean() + F.relu(hn_cos - pos_cos + 0.25).mean()
        loss = loss + 1.5 * hn_pen
        hn_loss_val = float(hn_pen.item())

    with torch.no_grad():
        top1 = float((logits.argmax(dim=-1) == labels).float().mean().item())
        pos_c = float((fk * qk).sum(dim=-1).mean().item())
    return loss, {"top1_batch": top1, "pos_cos": pos_c, "hn_loss": hn_loss_val}


class SinterDualCodec(nn.Module):
    """Bidirectional encoder with specialized Routing Key (Slot 0) + Invertible Payload (Slots 1..S-1)."""

    def __init__(
        self,
        backbone: nn.Module,
        config: SinterCodecConfig,
    ) -> None:
        super().__init__()
        self.backbone = backbone
        self.cfg = config
        d = int(config.canonical_dim)
        s = int(config.num_slots)
        if s < 2:
            raise ValueError("num_slots must be >= 2 (slot 0 = routing key, slots 1..S-1 = payload)")

        # Freeze lower backbone layers; keep top K layers trainable for clean specialization
        self._configure_backbone_grad(int(config.unfreeze_top_layers))

        # Head 1: Residual Isotropic Routing Key MLP (zero-init output -> starts at pretrained geometry!)
        self.key_norm = nn.LayerNorm(d)
        self.key_mlp = nn.Sequential(
            nn.Linear(d, d),
            nn.GELU(),
            nn.Dropout(config.dropout) if config.dropout > 0 else nn.Identity(),
            nn.Linear(d, d),
        )
        nn.init.zeros_(self.key_mlp[-1].weight)
        nn.init.zeros_(self.key_mlp[-1].bias)

        # Head 2: Residual Perceiver Refiner for Invertible Payload Slots (Slots 1..S-1)
        self.payload_kv_norm = nn.LayerNorm(d)
        self.payload_block = _PerceiverBlock(
            latent_dim=d, num_heads=8, ffn_mult=2.0, dropout=config.dropout
        )
        self.payload_out_norm = nn.LayerNorm(d)
        self.payload_out_proj = nn.Linear(d, d, bias=False)
        nn.init.zeros_(self.payload_out_proj.weight)

    def _configure_backbone_grad(self, unfreeze_top: int) -> None:
        for p in self.backbone.parameters():
            p.requires_grad_(False)
        if unfreeze_top <= 0:
            return
        # Discover standard BERT/BGE/RoBERTa/DeBERTa encoder layer list
        layers = None
        enc = getattr(self.backbone, "encoder", None)
        if enc is not None and hasattr(enc, "layer"):
            layers = enc.layer
        elif hasattr(self.backbone, "layers"):
            layers = self.backbone.layers
        if layers is not None and len(layers) > 0:
            for layer in layers[-unfreeze_top:]:
                for p in layer.parameters():
                    p.requires_grad_(True)
        else:
            for p in self.backbone.parameters():
                p.requires_grad_(True)

    def forward_from_hidden(
        self,
        token_hidden: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Map backbone token states ``[B, T, d_z]`` -> ``[B, S, d_z]`` (Slot 0 = Key, 1..S-1 = Payload)."""
        # Order-preserving deterministic base slots [B, S, d_z]
        base_slots = deterministic_slot_pool(
            token_hidden.float(),
            attention_mask=attention_mask,
            num_slots=self.cfg.num_slots,
            sigma=0.14,  # Tighter Gaussian spans for 15 payload slots -> sharper token locality!
            normalize=False,
        )
        # Slot 0: Routing Key with residual MLP
        k_base = base_slots[:, 0, :]
        k_out = F.normalize(k_base + self.key_mlp(self.key_norm(k_base)), p=2, dim=-1, eps=1e-6)

        # Slots 1..S-1: Invertible Payload with residual cross-attention refinement over token states
        p_base = base_slots[:, 1:, :]  # [B, S-1, d_z]
        kv = self.payload_kv_norm(token_hidden.float())
        kpm = (~attention_mask.to(dtype=torch.bool, device=token_hidden.device)) if attention_mask is not None else None
        p_ref = self.payload_block(p_base, kv, key_padding_mask=kpm)
        p_out = F.normalize(p_base + self.payload_out_proj(self.payload_out_norm(p_ref)), p=2, dim=-1, eps=1e-6)

        return torch.cat((k_out.unsqueeze(1), p_out), dim=1)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        out = self.backbone(input_ids=input_ids, attention_mask=attention_mask)
        tok_h = out.last_hidden_state if hasattr(out, "last_hidden_state") else out[0]
        return self.forward_from_hidden(tok_h, attention_mask=attention_mask)

    def state_dict_trainable(self) -> dict[str, torch.Tensor]:
        """Compact state dict saving only trainable backbone top-layers + Dual Heads."""
        return {k: v.detach().cpu() for k, v in self.state_dict().items() if self.get_parameter(k).requires_grad}

    def load_state_dict_trainable(self, state: dict[str, torch.Tensor]) -> None:
        self.load_state_dict(state, strict=False)


class _DecoderLayer(nn.Module):
    """ROCm-safe causal self-attention + cross-attention to payload slots + FFN."""

    def __init__(self, d_model: int, num_heads: int, dropout: float = 0.05) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.num_heads = int(num_heads)
        self.hd = self.d_model // self.num_heads

        # Causal self-attn
        self.ln1 = nn.LayerNorm(d_model)
        self.sq = nn.Linear(d_model, d_model, bias=False)
        self.sk = nn.Linear(d_model, d_model, bias=False)
        self.sv = nn.Linear(d_model, d_model, bias=False)
        self.so = nn.Linear(d_model, d_model, bias=False)

        # Cross-attn to payload slots
        self.ln2 = nn.LayerNorm(d_model)
        self.cq = nn.Linear(d_model, d_model, bias=False)
        self.ck = nn.Linear(d_model, d_model, bias=False)
        self.cv = nn.Linear(d_model, d_model, bias=False)
        self.co = nn.Linear(d_model, d_model, bias=False)

        # FFN
        self.ln3 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 3),
            nn.GELU(),
            nn.Dropout(dropout) if dropout > 0 else nn.Identity(),
            nn.Linear(d_model * 3, d_model),
        )
        self.drop = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

    def _mha(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        o_proj: nn.Linear,
        causal: bool = False,
    ) -> torch.Tensor:
        b, lq, _ = q.shape
        lk = k.shape[1]
        qh = q.view(b, lq, self.num_heads, self.hd).transpose(1, 2)
        kh = k.view(b, lk, self.num_heads, self.hd).transpose(1, 2)
        vh = v.view(b, lk, self.num_heads, self.hd).transpose(1, 2)
        sc = torch.matmul(qh, kh.transpose(-1, -2)) * (self.hd ** -0.5)
        if causal:
            cmask = torch.triu(torch.ones((lq, lk), device=q.device, dtype=torch.bool), diagonal=1)
            sc = sc.masked_fill(cmask.view(1, 1, lq, lk), -1e9)
        attn = torch.softmax(sc, dim=-1)
        out = torch.matmul(attn, vh).transpose(1, 2).contiguous().view(b, lq, self.d_model)
        return o_proj(out)

    def forward(self, x: torch.Tensor, mem: torch.Tensor) -> torch.Tensor:
        h1 = self.ln1(x)
        x = x + self.drop(self._mha(self.sq(h1), self.sk(h1), self.sv(h1), self.so, causal=True))
        h2 = self.ln2(x)
        x = x + self.drop(self._mha(self.cq(h2), self.ck(mem), self.cv(mem), self.co, causal=False))
        x = x + self.drop(self.ffn(self.ln3(x)))
        return x


class CodecReconstructionDecoder(nn.Module):
    """Training-only 3-layer autoencoder decoder verifying exact reconstruction from Payload Slots."""

    def __init__(
        self,
        vocab_size: int,
        canonical_dim: int,
        *,
        d_model: int = 512,
        num_layers: int = 3,
        num_heads: int = 8,
        max_len: int = 128,
        dropout: float = 0.05,
    ) -> None:
        super().__init__()
        self.vocab_size = int(vocab_size)
        self.d_model = int(d_model)
        self.max_len = int(max_len)

        self.tok_emb = nn.Embedding(self.vocab_size, self.d_model)
        self.pos_emb = nn.Embedding(self.max_len, self.d_model)
        self.mem_proj = nn.Sequential(
            nn.LayerNorm(canonical_dim),
            nn.Linear(canonical_dim, self.d_model, bias=False),
            nn.LayerNorm(self.d_model),
        )
        self.layers = nn.ModuleList(
            [_DecoderLayer(self.d_model, num_heads, dropout=dropout) for _ in range(int(num_layers))]
        )
        self.ln_f = nn.LayerNorm(self.d_model)
        self.lm_head = nn.Linear(self.d_model, self.vocab_size, bias=False)
        # Weight tying for crisp rare-token / proper-noun reconstruction!
        self.lm_head.weight = self.tok_emb.weight

    def forward(self, decoder_input_ids: torch.Tensor, payload_slots: torch.Tensor) -> torch.Tensor:
        b, t = decoder_input_ids.shape
        pos = torch.arange(t, device=decoder_input_ids.device).unsqueeze(0).expand(b, -1)
        x = self.tok_emb(decoder_input_ids) + self.pos_emb(pos)
        mem = self.mem_proj(payload_slots.float())
        for layer in self.layers:
            x = layer(x, mem)
        return self.lm_head(self.ln_f(x))

    @torch.no_grad()
    def greedy_reconstruct(
        self,
        payload_slots: torch.Tensor,
        *,
        bos_id: int,
        eos_id: int,
        max_tokens: int = 48,
    ) -> list[int]:
        """Reconstruct token IDs greedily from ONLY ``payload_slots [S-1, d_z]``."""
        mem = payload_slots.unsqueeze(0) if payload_slots.ndim == 2 else payload_slots
        dev = mem.device
        seq = [int(bos_id)]
        for _ in range(max_tokens):
            inp = torch.tensor([seq], dtype=torch.long, device=dev)
            logits = self.forward(inp, mem)[0, -1]
            nxt = int(logits.argmax().item())
            if nxt == int(eos_id):
                break
            seq.append(nxt)
        return seq[1:]


class SinterDualCodecEmbedder:
    """Sinter ``TextEmbedder`` + full-slot encoder backed by a frozen ``SinterDualCodec``.

    Implements Sinter's ``TextEmbedder`` protocol (``name``, ``dim``,
    ``encode(texts) -> np.ndarray`` using Slot 0 isotropic routing keys) so it
    plugs directly into ``SemanticSidecarRouter`` AND ``ContinuousSinterSession``,
    while also exposing ``encode_slots(texts) -> Tensor[B, S, d_z]`` for
    ``PersistentMoEWeightPad``.
    """

    def __init__(
        self,
        codec: SinterDualCodec,
        tokenizer: Any,
        *,
        device: str | torch.device = "cpu",
        max_length: int = 128,
        batch_size: int = 32,
        name: str | None = None,
    ) -> None:
        self.codec = codec.to(device).eval()
        self.tokenizer = tokenizer
        self.device = torch.device(device)
        self.max_length = int(max_length)
        self.batch_size = int(batch_size)
        self._name = name or f"sinter-dual-codec:{codec.cfg.backbone_name}"

    @classmethod
    def from_checkpoint(
        cls,
        backbone_path: str | Path,
        snapshot_dir: str | Path,
        *,
        version: int | None = None,
        device: str | torch.device = "cpu",
        max_length: int = 128,
        batch_size: int = 32,
    ) -> "SinterDualCodecEmbedder":
        """Load a frozen trained ``SinterDualCodec`` from a SHA-256 checkpoint store."""
        from transformers import AutoModel, AutoTokenizer

        store = VersionedPadCheckpointStore(snapshot_dir)
        rec, payload = store.load_snapshot(version=version, map_location="cpu", verify_sha256=True)
        cfg = SinterCodecConfig(**payload["config"])
        tok = AutoTokenizer.from_pretrained(str(backbone_path))
        backbone = AutoModel.from_pretrained(str(backbone_path), dtype=torch.float32)
        codec = SinterDualCodec(backbone, cfg)
        t_state = payload.get("trainable_state") or payload.get("codec_trainable_state")
        if t_state is None:
            raise KeyError("Checkpoint missing 'trainable_state'")
        codec.load_state_dict_trainable(t_state)
        for p in codec.parameters():
            p.requires_grad_(False)
        return cls(
            codec,
            tok,
            device=device,
            max_length=max_length,
            batch_size=batch_size,
            name=f"sinter-dual-codec:{rec.snapshot_id}",
        )

    @property
    def name(self) -> str:
        return self._name

    @property
    def dim(self) -> int:
        return int(self.codec.cfg.canonical_dim)

    @property
    def num_slots(self) -> int:
        return int(self.codec.cfg.num_slots)

    @torch.no_grad()
    def encode_slots(self, texts: Sequence[str]) -> torch.Tensor:
        """Encode ``texts`` -> float32 CPU tensor ``[N, S, d_z]`` (Slot 0 = routing key)."""
        items = list(texts)
        if not items:
            return torch.zeros((0, self.num_slots, self.dim), dtype=torch.float32)
        chunks: list[torch.Tensor] = []
        for i in range(0, len(items), self.batch_size):
            batch = items[i : i + self.batch_size]
            enc = self.tokenizer(
                batch,
                padding=True,
                truncation=True,
                max_length=self.max_length,
                return_tensors="pt",
            )
            z = self.codec(
                enc["input_ids"].to(self.device),
                attention_mask=enc["attention_mask"].to(self.device),
            )
            chunks.append(z.detach().float().cpu())
        return torch.cat(chunks, dim=0)

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        """Sinter ``TextEmbedder`` interface: return Slot-0 isotropic routing keys ``(N, d_z)``."""
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        slots = self.encode_slots(texts)
        return slots[:, 0, :].numpy().astype(np.float32, copy=False)


class EmbedderPadAdapter:
    """Adapt any Sinter ``TextEmbedder`` (including ``HashNgramEmbedder``) to emit ``[N, S, d_z]`` slots."""

    def __init__(self, embedder: Any, *, num_slots: int = 16) -> None:
        self.embedder = embedder
        self._num_slots = int(num_slots)

    @property
    def name(self) -> str:
        return str(getattr(self.embedder, "name", type(self.embedder).__name__))

    @property
    def dim(self) -> int:
        return int(self.embedder.dim)

    @property
    def num_slots(self) -> int:
        if hasattr(self.embedder, "num_slots"):
            return int(self.embedder.num_slots)
        return self._num_slots

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        return self.embedder.encode(texts)

    def encode_queries(self, texts: Sequence[str]) -> np.ndarray:
        if hasattr(self.embedder, "encode_queries") and callable(self.embedder.encode_queries):
            return self.embedder.encode_queries(texts)
        return self.embedder.encode(texts)

    def encode_query_slots(self, texts: Sequence[str]) -> torch.Tensor:
        if hasattr(self.embedder, "encode_queries") and callable(self.embedder.encode_queries):
            items = list(texts)
            if not items:
                return torch.zeros((0, self.num_slots, self.dim), dtype=torch.float32)
            keys = torch.from_numpy(np.asarray(self.embedder.encode_queries(items), dtype=np.float32))
            keys = F.normalize(keys, p=2, dim=-1, eps=1e-6)
            out = torch.zeros((len(items), self.num_slots, self.dim), dtype=torch.float32)
            out[:, :, :] = keys.unsqueeze(1)
            return out
        return self.encode_slots(texts)

    def encode_slots(self, texts: Sequence[str]) -> torch.Tensor:
        if hasattr(self.embedder, "encode_slots") and callable(self.embedder.encode_slots):
            return self.embedder.encode_slots(texts)
        items = list(texts)
        if not items:
            return torch.zeros((0, self.num_slots, self.dim), dtype=torch.float32)
        keys = torch.from_numpy(np.asarray(self.embedder.encode(items), dtype=np.float32))
        keys = F.normalize(keys, p=2, dim=-1, eps=1e-6)
        # Build deterministic span-pooled multi-slot payload from word chunks so MoE pad stays informative.
        out = torch.zeros((len(items), self.num_slots, self.dim), dtype=torch.float32)
        out[:, 0, :] = keys
        n_pay = self.num_slots - 1
        if n_pay <= 0:
            return out
        for row_idx, txt in enumerate(items):
            words = txt.split()
            if len(words) <= 1:
                out[row_idx, 1:, :] = keys[row_idx].unsqueeze(0).expand(n_pay, -1)
                continue
            spans: list[str] = []
            for s in range(n_pay):
                lo = int((s * len(words)) // n_pay)
                hi = max(lo + 1, int(((s + 1) * len(words)) // n_pay))
                spans.append(" ".join(words[lo:hi]))
            span_vecs = torch.from_numpy(np.asarray(self.embedder.encode(spans), dtype=np.float32))
            blended = F.normalize(0.35 * keys[row_idx].unsqueeze(0) + 0.65 * span_vecs, p=2, dim=-1, eps=1e-6)
            out[row_idx, 1:, :] = blended
        return out
