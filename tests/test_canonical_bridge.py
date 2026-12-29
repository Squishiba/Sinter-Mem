# SPDX-License-Identifier: Apache-2.0
"""CPU unit tests for canonical_bridge.py (Stage 0 foundation + versioned snapshots)."""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch
from torch import nn
from torch.nn import functional as F

from universal_attn_memory.canonical_bridge import (
    CanonicalSpec,
    DifferentiableSinterInjector,
    HostBridgeIn,
    HostBridgeOut,
    MultiLayerDifferentiableSinterInjector,
    MultiLayerHostBridgeOut,
    VersionedPadCheckpointStore,
    capture_layer_hidden,
    deterministic_slot_pool,
)


class _TinyAttn(nn.Module):
    def __init__(self, d: int = 32, h_q: int = 4, h_kv: int = 2) -> None:
        super().__init__()
        self.num_heads = h_q
        self.num_key_value_heads = h_kv
        self.head_dim = d // h_q
        self.q_proj = nn.Linear(d, h_q * self.head_dim, bias=False)
        self.k_proj = nn.Linear(d, h_kv * self.head_dim, bias=False)
        self.v_proj = nn.Linear(d, h_kv * self.head_dim, bias=False)
        self.o_proj = nn.Linear(h_q * self.head_dim, d, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t, _ = x.shape
        q = self.q_proj(x).view(b, t, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(b, t, self.num_key_value_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(b, t, self.num_key_value_heads, self.head_dim).transpose(1, 2)
        rep = self.num_heads // self.num_key_value_heads
        k = k.repeat_interleave(rep, dim=1)
        v = v.repeat_interleave(rep, dim=1)
        out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.o_proj(out.transpose(1, 2).contiguous().view(b, t, -1))


class _TinyBlock(nn.Module):
    def __init__(self, d: int = 32) -> None:
        super().__init__()
        self.input_layernorm = nn.LayerNorm(d)
        self.self_attn = _TinyAttn(d=d)
        self.mlp = nn.Sequential(nn.Linear(d, d * 2), nn.GELU(), nn.Linear(d * 2, d))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.self_attn(self.input_layernorm(x))
        x = x + self.mlp(x)
        return x


class _TinyLM(nn.Module):
    def __init__(self, vocab: int = 64, d: int = 32, n_layers: int = 4) -> None:
        super().__init__()
        self.embed = nn.Embedding(vocab, d)
        self.layers = nn.ModuleList([_TinyBlock(d) for _ in range(n_layers)])
        self.lm_head = nn.Linear(d, vocab, bias=False)

    def forward(self, input_ids: torch.Tensor, **_: object) -> torch.Tensor:
        h = self.embed(input_ids)
        for layer in self.layers:
            h = layer(h)
        return self.lm_head(h)


def test_deterministic_slot_pool_order_and_masking() -> None:
    torch.manual_seed(0)
    # Build two sequences with same tokens in reversed order -> slots 1..S-1 must differ!
    tok_a = torch.randn(1, 10, 16)
    tok_b = torch.flip(tok_a, dims=[1])
    z_a = deterministic_slot_pool(tok_a, num_slots=6)
    z_b = deterministic_slot_pool(tok_b, num_slots=6)
    assert z_a.shape == (1, 6, 16)
    # Slot 0 is global mean -> identical under reversal
    assert torch.allclose(z_a[0, 0], z_b[0, 0], atol=1e-5)
    # Positional span slots must distinguish order
    assert not torch.allclose(z_a[0, 1], z_b[0, 1], atol=1e-2)

    # Masking invariance: appending garbage padded tokens must not alter output
    tok_pad = torch.cat([tok_a, torch.randn(1, 4, 16) * 100.0], dim=1)
    mask = torch.tensor([[1] * 10 + [0] * 4], dtype=torch.bool)
    z_pad = deterministic_slot_pool(tok_pad, attention_mask=mask, num_slots=6)
    assert torch.allclose(z_a, z_pad, atol=1e-5)


def test_bridge_in_out_and_differentiable_injection() -> None:
    torch.manual_seed(42)
    spec = CanonicalSpec(num_slots=6, canonical_dim=24)
    model = _TinyLM(vocab=64, d=32, n_layers=4)
    for p in model.parameters():
        p.requires_grad_(False)

    bridge_in = HostBridgeIn(host_dim=32, canonical_dim=spec.canonical_dim, num_slots=spec.num_slots, latent_dim=32, num_heads=4)
    bridge_out = HostBridgeOut(
        canonical_dim=spec.canonical_dim,
        host_dim=32,
        num_rows=4,
        latent_dim=32,
        num_heads=4,
        max_row_norm=5.0,
    )

    x_lesson = torch.randint(0, 64, (1, 8))
    x_prompt = torch.randint(0, 64, (1, 10))
    targets = torch.randint(0, 64, (1, 10))

    # Capture Peak-1 hidden state
    h_l1 = capture_layer_hidden(model, layer_id=1, input_ids=x_lesson)
    assert h_l1.shape == (1, 8, 32)

    # Baseline OFF output
    with torch.no_grad():
        logits_off = model(x_prompt)

    with DifferentiableSinterInjector(model, layer_id=2, injection_mode="sdpa_prepend") as inj:
        # 1. Disabled injector must be bit-for-bit identical to OFF
        with torch.no_grad():
            logits_idle = model(x_prompt)
        assert torch.equal(logits_off, logits_idle), "Idle injector leaked!"

        # 2. -inf row_bias must also produce zero leak
        z0 = bridge_in(h_l1).squeeze(0)
        rows0, _ = bridge_out(z0)
        assert float(rows0.norm(dim=-1).max().item()) <= 5.0 + 1e-4
        inj.set_memory(rows0.detach(), torch.full((4,), -float("inf")))
        with torch.no_grad():
            logits_masked = model(x_prompt)
        assert torch.allclose(logits_off, logits_masked, atol=1e-6)
        inj.clear_memory()

        # 3. Live differentiable injection -> non-zero finite gradients into BOTH bridge_in & bridge_out
        z = bridge_in(h_l1).squeeze(0)
        rows, gain = bridge_out(z)
        inj.set_memory(rows, gain)
        logits_on = model(x_prompt)
        loss = F.cross_entropy(logits_on.view(-1, 64), targets.view(-1))
        loss.backward()
        inj.clear_memory()

    assert bridge_out.out_proj.weight.grad is not None
    assert torch.isfinite(bridge_out.out_proj.weight.grad).all()
    assert bridge_out.out_proj.weight.grad.abs().sum().item() > 0.0
    assert bridge_in.out_proj.weight.grad is not None
    assert bridge_in.out_proj.weight.grad.abs().sum().item() > 0.0
    # Frozen host must remain zero-grad
    for p in model.parameters():
        assert p.grad is None


def test_versioned_checkpoint_store_and_rollback() -> None:
    with tempfile.TemporaryDirectory() as td:
        store = VersionedPadCheckpointStore(td)
        r1 = store.save_snapshot({"w": torch.tensor([1.0, 2.0])}, tag="init", metrics={"loss": 1.0})
        r2 = store.save_snapshot({"w": torch.tensor([9.0, 9.0])}, tag="bad_update", metrics={"loss": 9.9})
        assert store.active_version == 2
        assert r2.parent_version == 1
        assert len(store.list_snapshots()) == 2

        # Rollback to v1
        rb = store.rollback(1)
        assert rb.version == 1
        assert store.active_version == 1
        rec, payload = store.load_snapshot()
        assert rec.snapshot_id == r1.snapshot_id
        assert torch.equal(payload["w"], torch.tensor([1.0, 2.0]))

        # Tamper detection via SHA-256
        p2 = Path(td) / r2.filename
        p2.write_bytes(p2.read_bytes() + b"corrupt")
        try:
            store.load_snapshot(2, verify_sha256=True)
            raise AssertionError("Expected SHA-256 mismatch error")
        except ValueError:
            pass


def test_multi_layer_bridge_and_injector() -> None:
    torch.manual_seed(7)
    model = _TinyLM(vocab=64, d=32, n_layers=4)
    for p in model.parameters():
        p.requires_grad_(False)

    bridge_in = HostBridgeIn(host_dim=32, canonical_dim=24, num_slots=8, latent_dim=32, num_heads=4, num_layers=2, dropout=0.1)
    bridge_out = MultiLayerHostBridgeOut(
        canonical_dim=24,
        host_dim=32,
        layer_ids=[1, 2, 3],
        max_row_norms=[4.0, 5.0, 6.0],
        rows_per_layer=4,
        latent_dim=32,
        num_heads=4,
        num_layers=2,
        dropout=0.1,
    )
    x_in = torch.randn(2, 10, 32)
    mask = torch.tensor([[1] * 10, [1] * 6 + [0] * 4], dtype=torch.bool)
    z = bridge_in(x_in, attention_mask=mask)
    assert z.shape == (2, 8, 24)
    assert torch.isfinite(z).all()

    x_prompt = torch.randint(0, 64, (1, 10))
    targets = torch.randint(0, 64, (1, 10))
    with torch.no_grad():
        logits_off = model(x_prompt)

    with MultiLayerDifferentiableSinterInjector(model, [1, 2, 3]) as inj:
        with torch.no_grad():
            assert torch.equal(logits_off, model(x_prompt))
        # Also test batched B=2 per-example injection!
        lmap_b = bridge_out(z)  # [2, 4, 32] per layer
        assert lmap_b[1][0].shape == (2, 4, 32)
        inj.set_memories(lmap_b)
        x_batch = torch.randint(0, 64, (2, 10))
        t_batch = torch.randint(0, 64, (2, 10))
        logits_on = model(x_batch)
        loss = F.cross_entropy(logits_on.view(-1, 64), t_batch.view(-1))
        loss.backward()
        inj.clear_memories()

    for proj in bridge_out.out_projs:
        assert proj.weight.grad is not None and proj.weight.grad.abs().sum().item() > 0.0
        assert torch.isfinite(proj.weight.grad).all()
    assert bridge_in.out_proj.weight.grad is not None and torch.isfinite(bridge_in.out_proj.weight.grad).all()


if __name__ == "__main__":
    test_deterministic_slot_pool_order_and_masking()
    test_bridge_in_out_and_differentiable_injection()
    test_multi_layer_bridge_and_injector()
    test_versioned_checkpoint_store_and_rollback()
    print("ALL canonical_bridge CPU tests PASSED")
