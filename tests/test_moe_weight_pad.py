# SPDX-License-Identifier: Apache-2.0
"""CPU unit tests for PersistentMoEWeightPad (Stage 1 physics: MoE spawn, fade, supersession, rollback)."""

from __future__ import annotations

import math
from pathlib import Path
import sys
import tempfile

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch
from torch.nn import functional as F

from universal_attn_memory.canonical_bridge import VersionedPadCheckpointStore
from universal_attn_memory.moe_weight_pad import PadConfig, PersistentMoEWeightPad


def _rand_unit(dim: int, gen: torch.Generator) -> torch.Tensor:
    return F.normalize(torch.randn(dim, generator=gen), p=2, dim=-1)


def _rand_slots(s: int, dim: int, gen: torch.Generator) -> torch.Tensor:
    return F.normalize(torch.randn(s, dim, generator=gen), p=2, dim=-1)


def test_organic_spawn_recall_and_isolation() -> None:
    g = torch.Generator().manual_seed(0)
    cfg = PadConfig(num_slots=8, canonical_dim=64, bank_hidden_dim=64, spawn_cos_threshold=0.55)
    pad = PersistentMoEWeightPad(cfg)

    # Write 12 orthogonal episodes -> should spawn distinct banks with high recall & zero smearing
    keys = [_rand_unit(64, g) for _ in range(12)]
    vals = [_rand_slots(8, 64, g) for _ in range(12)]
    for i in range(12):
        pad.write(keys[i], vals[i], exact_fact_text=f"Episode fact #{i}")

    assert pad.num_banks >= 8, f"Expected organic spawning, got {pad.num_banks} banks"

    # Recall every earlier episode accurately!
    cos_scores = []
    for i in range(12):
        res = pad.read(keys[i], reheat=False)
        cos = float((res.z_slots * vals[i]).sum(dim=-1).mean().item())
        cos_scores.append(cos)
        assert res.recommended_gain_bias > -float("inf")
        assert res.exact_anchors and res.exact_anchors[0]["text"] == f"Episode fact #{i}"

    mean_cos = sum(cos_scores) / len(cos_scores)
    assert mean_cos > 0.85, f"Expected high MoE recall cos > 0.85, got {mean_cos:.4f}"

    # Unrelated novel key must stay idle (-inf gain bias -> 0.000000 leak!)
    unrel_k = _rand_unit(64, g)
    # Orthogonalize against all written keys
    kmat = torch.stack(keys, dim=0)
    proj = (unrel_k @ kmat.T) @ torch.linalg.pinv(kmat @ kmat.T) @ kmat
    unrel_k = F.normalize(unrel_k - proj, p=2, dim=-1)
    idle_res = pad.read(unrel_k, reheat=False)
    assert math.isinf(idle_res.recommended_gain_bias) and idle_res.recommended_gain_bias < 0


def test_supersession_and_gradual_fade_with_reheating() -> None:
    g = torch.Generator().manual_seed(1)
    cfg = PadConfig(
        num_slots=8,
        canonical_dim=64,
        bank_hidden_dim=64,
        fast_decay=0.85,
        bank_heat_decay=0.92,
        bank_reheat_boost=0.40,
        bank_online_steps=10,
    )
    pad = PersistentMoEWeightPad(cfg)

    k_topic = _rand_unit(64, g)
    z_old = _rand_slots(8, 64, g)
    z_new = _rand_slots(8, 64, g)

    pad.write(k_topic, z_old, exact_fact_text="DB is PostgreSQL")
    r_old = pad.read(k_topic, reheat=False)
    assert float((r_old.z_slots * z_old).sum(dim=-1).mean().item()) > 0.85

    # Supersede with new decision on the same topic key!
    pad.write(k_topic, z_new, exact_fact_text="DB switched to SQLite")
    r_new = pad.read(k_topic, reheat=False)
    cos_new = float((r_new.z_slots * z_new).sum(dim=-1).mean().item())
    cos_old = float((r_new.z_slots * z_old).sum(dim=-1).mean().item())
    assert cos_new > 0.80 and cos_new > cos_old + 0.40, f"Supersession failed: new={cos_new:.3f}, old={cos_old:.3f}"
    assert r_new.exact_anchors[0]["text"] == "DB switched to SQLite"

    # Let time pass (20 unrelated turns) -> availability smoothly decays, then reheats on recall!
    avail_before = r_new.availability
    for _ in range(20):
        pad.step_time_decay()
    r_faded = pad.read(k_topic, reheat=True)
    assert r_faded.availability < avail_before, "Availability should fade smoothly over idle turns"
    r_reheated = pad.read(k_topic, reheat=False)
    assert r_reheated.availability > r_faded.availability, "Recalling faded bank should reheat availability"


def test_versioned_checkpoint_and_rollback() -> None:
    g = torch.Generator().manual_seed(2)
    cfg = PadConfig(num_slots=8, canonical_dim=64, bank_hidden_dim=64)
    pad = PersistentMoEWeightPad(cfg)
    k1 = _rand_unit(64, g)
    z1 = _rand_slots(8, 64, g)
    z_bad = _rand_slots(8, 64, g)

    with tempfile.TemporaryDirectory() as td:
        store = VersionedPadCheckpointStore(td)
        pad.write(k1, z1, exact_fact_text="Good memory")
        pad.save_checkpoint(store, tag="good_v1")

        # Simulate bad poisoning write + save v2
        pad.write(k1, z_bad, exact_fact_text="Poisoned memory")
        pad.save_checkpoint(store, tag="poison_v2")

        # Rollback to v1 and reload
        store.rollback(1)
        rec, restored = PersistentMoEWeightPad.load_checkpoint(store)
        assert rec.version == 1
        r = restored.read(k1, reheat=False)
        assert float((r.z_slots * z1).sum(dim=-1).mean().item()) > 0.85
        assert r.exact_anchors[0]["text"] == "Good memory"


if __name__ == "__main__":
    test_organic_spawn_recall_and_isolation()
    test_supersession_and_gradual_fade_with_reheating()
    test_versioned_checkpoint_and_rollback()
    print("ALL moe_weight_pad CPU tests PASSED")
