# SPDX-License-Identifier: Apache-2.0
"""CPU unit tests for Dual-Head SinterDualCodec + CodecReconstructionDecoder."""

from __future__ import annotations

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch
from torch import nn
from torch.nn import functional as F

from universal_attn_memory.sinter_codec import (
    CodecReconstructionDecoder,
    SinterCodecConfig,
    SinterDualCodec,
    contrastive_routing_loss,
    uniformity_loss,
)


class _DummyBackbone(nn.Module):
    def __init__(self, vocab: int = 128, d: int = 64) -> None:
        super().__init__()
        self.emb = nn.Embedding(vocab, d)
        self.layers = nn.ModuleList([nn.Linear(d, d) for _ in range(4)])

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor | None = None):
        h = self.emb(input_ids)
        for l in self.layers:
            h = h + F.gelu(l(h))
        return (h,)


def test_dual_codec_shapes_grads_and_losses() -> None:
    torch.manual_seed(0)
    bb = _DummyBackbone(vocab=128, d=64)
    cfg = SinterCodecConfig(backbone_name="dummy", canonical_dim=64, num_slots=8, unfreeze_top_layers=2)
    codec = SinterDualCodec(bb, cfg)
    dec = CodecReconstructionDecoder(vocab_size=128, canonical_dim=64, d_model=64, num_layers=2, num_heads=4, max_len=32)

    # Bottom 2 backbone layers frozen, top 2 unfrozen
    assert not bb.layers[0].weight.requires_grad
    assert not bb.layers[1].weight.requires_grad
    assert bb.layers[2].weight.requires_grad
    assert bb.layers[3].weight.requires_grad

    ids = torch.randint(3, 128, (4, 12))
    ids[:, 0] = 1  # BOS
    ids[:, -1] = 2  # EOS
    mask = torch.ones_like(ids)
    q_ids = torch.randint(3, 128, (4, 10))
    q_mask = torch.ones_like(q_ids)
    hn_ids = torch.randint(3, 128, (4, 10))

    z_f = codec(ids, attention_mask=mask)
    z_q = codec(q_ids, attention_mask=q_mask)
    z_hn = codec(hn_ids, attention_mask=q_mask)
    assert z_f.shape == (4, 8, 64)
    assert torch.isfinite(z_f).all()

    # Routing loss + uniformity loss on Slot 0
    r_loss, r_stats = contrastive_routing_loss(z_f[:, 0], z_q[:, 0], z_hn[:, 0])
    u_loss = uniformity_loss(z_f[:, 0])

    # Autoencoder verbatim reconstruction loss on Slots 1..7
    logits = dec(ids[:, :-1], z_f[:, 1:])
    rec_loss = F.cross_entropy(logits.reshape(-1, 128), ids[:, 1:].reshape(-1))

    total = r_loss + 0.2 * u_loss + rec_loss
    total.backward()

    assert codec.key_mlp[-1].weight.grad is not None and codec.key_mlp[-1].weight.grad.abs().sum().item() > 0
    assert codec.payload_out_proj.weight.grad is not None and codec.payload_out_proj.weight.grad.abs().sum().item() > 0
    assert bb.layers[3].weight.grad is not None and bb.layers[3].weight.grad.abs().sum().item() > 0
    assert bb.layers[0].weight.grad is None

    # Greedy reconstruction smoke test
    out_toks = dec.greedy_reconstruct(z_f[0, 1:], bos_id=1, eos_id=2, max_tokens=10)
    assert isinstance(out_toks, list) and len(out_toks) <= 10


if __name__ == "__main__":
    test_dual_codec_shapes_grads_and_losses()
    print("ALL sinter_codec CPU tests PASSED")
