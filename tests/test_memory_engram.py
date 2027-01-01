# SPDX-License-Identifier: Apache-2.0
"""CPU unit tests for Sinter's O(1) Hard-Capped MemoryEngramTable & pad integration."""

from __future__ import annotations

import pathlib
import sys
import tempfile

import torch

ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from universal_attn_memory import (
    ContinuousSessionConfig,
    ContinuousSinterSession,
    EngramConfig,
    HashNgramEmbedder,
    MemoryEngramTable,
    PadConfig,
    PersistentMoEWeightPad,
    VersionedPadCheckpointStore,
)


def test_engram_exact_ngrams_co_occurrence_bridge_and_hard_cap() -> None:
    eg = MemoryEngramTable(EngramConfig(max_slots=64, max_anchors_per_slot=6, max_co_edges=8))

    # 1. Index multi-hop facts & verify O(1) co-occurrence bridging (Harbor Observatory -> Zephyr Kestrel -> Bunker 4B)
    eg.write("A1", "Alice consulted Dr. Zephyr Kestrel at Harbor Observatory.", turn=1, meta={"session_id": "s1"})
    eg.write("A2", "We ordered extra espresso beans for the lounge.", turn=2, meta={"session_id": "s2"})
    eg.write("A3", "Dr. Zephyr Kestrel moved the calibration vaults to Bunker 4B.", turn=3, meta={"session_id": "s3"})
    eg.write("A4", "Project Helios runs on port 8742 with Radeon V620.", turn=4, meta={"session_id": "s4"})

    # Exact identifier lookup (port 8742 + V620)
    res_id = eg.lookup("Which port does Radeon V620 run on?", top_k=5)
    assert "A4" in res_id["direct_scores"]
    assert max(res_id["direct_scores"], key=res_id["direct_scores"].get) == "A4"

    # O(1) co-occurrence multi-hop bridge: query mentions Harbor Observatory -> bridges to A3 (Bunker 4B)!
    res_mh = eg.lookup("What did Alice's Harbor Observatory contact do?", top_k=5, include_co_bridges=True)
    assert "A1" in res_mh["direct_scores"]
    assert "A3" in res_mh["bridge_scores"], f"Expected O(1) co-occurrence bridge to A3, got {res_mh}"

    # Fast Bloom idle-turn guard
    assert eg.has_any_hit("quantum chromodynamics gluon confinement") is False
    assert eg.has_any_hit("Radeon V620") is True

    # 2. Diversity-aware entity slot: 10 turns about Caroline across 5 sessions keep diverse sessions!
    for i in range(10):
        eg.write(
            f"C{i}",
            f"Caroline talked about hobby_{i} during meetup_{i}.",
            turn=10 + i,
            meta={"session_id": f"sess_{i % 5}"},
        )
    res_ent = eg.lookup("Tell me about Caroline", top_k=6)
    assert len(res_ent["entity_profile_anchors"]) >= 4

    # 3. Hard slot cap enforced on write/export + pinned slot protection!
    eg.write("PIN1", "Pinned core secret code XENON-991.", turn=30, pinned=True)
    for i in range(80):
        eg.write(f"BULK{i}", f"Synthetic entity_{i} visited location_{i} with tag_{i}.", turn=31 + i)
    state = eg.export_state()
    assert len(state["slots"]) <= 64, f"Expected hard cap <= 64 slots, got {len(state['slots'])}"
    assert "xenon-991" in state["slots"], "Pinned Engram slot must never be evicted!"

    # 4. Round-trip serialization + forget/supersede cleanup
    restored = MemoryEngramTable.from_state(state)
    assert restored.has_any_hit("XENON-991") is True
    assert restored.remove_anchor("PIN1") is True
    assert restored.has_any_hit("XENON-991") is False
    print("[PASS] test_engram_exact_ngrams_co_occurrence_bridge_and_hard_cap")


def test_pad_engram_checkpoint_roundtrip_legacy_rebuild_and_rerank_bridge() -> None:
    torch.manual_seed(42)
    emb = HashNgramEmbedder(dim=128)

    class _EngramBridgeReranker:
        name = "mock-engram-bridge-reranker"

        def score(self, query: str, docs: list[str]) -> list[float]:
            out = []
            ql = query.lower()
            for d in docs:
                dl = d.lower()
                if "quantum" in ql:
                    out.append(-4.0)
                elif "harbor observatory" in ql and "bunker 4b" in dl:
                    out.append(4.2)
                elif "harbor observatory" in ql and "harbor observatory" in dl:
                    out.append(3.6)
                else:
                    out.append(-2.0)
            return out

    with tempfile.TemporaryDirectory() as tmp:
        sess = ContinuousSinterSession.open(
            tmp,
            encoder=emb,
            reranker=_EngramBridgeReranker(),
            pad_config=PadConfig(num_slots=4, canonical_dim=128, max_banks=8, engram_max_slots=512),
            session_config=ContinuousSessionConfig(
                recall_top_k=3,
                recall_min_cos=0.20,
                enable_engram_recall=True,
                enable_two_hop_recall=False,  # Prove O(1) Engram ALONE nails 2-hop without 2nd embedder pass!
                enable_neighbor_expansion=False,
                stitch_top_neighbors=0,
            ),
        )
        r1 = sess.remember("Alice consulted Dr. Zephyr Kestrel at Harbor Observatory.", meta={"session_id": "s1"})
        sess.remember("We ordered extra coffee filters for the kitchen.", meta={"session_id": "s2"})
        r3 = sess.remember("Dr. Zephyr Kestrel moved the calibration vaults to Bunker 4B.", meta={"session_id": "s3"})

        # O(1) Engram co-occurrence bridge surfaces Bunker 4B even with dense 2-hop disabled!
        rr = sess.recall("What happened with Alice's Harbor Observatory contact?", reheat=True)
        texts = [h["text"] for h in rr.exact_anchors]
        assert any("Bunker 4B" in t for t in texts), f"Engram O(1) bridge must surface Bunker 4B, got {texts}"
        assert sess.pad.status_summary()["engram"]["num_slots"] > 0

        # Idle query still returns 0 anchors!
        rr_idle = sess.recall("Explain quantum chromodynamics confinement.", reheat=False)
        assert rr_idle.exact_anchors == []

        # Save & reopen preserves Engram state cleanly
        sess.save_checkpoint(tag="with_engram")
        reopened = ContinuousSinterSession.open(tmp, encoder=emb, reranker=_EngramBridgeReranker())
        assert reopened.pad.engram.total_docs == 3
        assert reopened.pad.engram.has_any_hit("Bunker 4B") is True

        # Forget removes anchor from both exact_anchors and Engram table
        assert reopened.pad.forget_anchor(r3["anchor_id"]) is True
        assert reopened.pad.engram.has_any_hit("Bunker 4B") is False

        # Legacy checkpoint without 'engram' key auto-rebuilds Engram table on load!
        leg_dir = pathlib.Path(tmp) / "legacy"
        store = VersionedPadCheckpointStore(leg_dir)
        pad = PersistentMoEWeightPad(PadConfig(num_slots=2, canonical_dim=128, max_banks=4))
        k_vec = emb.encode(["Service Atlas listens on port 9123."])[0]
        k_t = torch.tensor(k_vec, dtype=torch.float32)
        pad.write(k_t, k_t.unsqueeze(0).expand(2, -1), exact_fact_text="Service Atlas listens on port 9123.")
        # Manually save legacy-shaped payload lacking 'engram'
        store.save_snapshot(
            {
                "config": pad.cfg.to_dict(),
                "spec": pad.spec.to_dict(),
                "num_banks": len(pad.banks),
                "state_dict": pad.state_dict(),
                "exact_anchors": pad.exact_anchors,
            },
            tag="legacy_v1",
        )
        _, loaded_leg = PersistentMoEWeightPad.load_checkpoint(store)
        assert loaded_leg.engram.total_docs == 1
        assert loaded_leg.engram.has_any_hit("9123") is True
        assert r1["anchor_id"] is not None
    print("[PASS] test_pad_engram_checkpoint_roundtrip_legacy_rebuild_and_rerank_bridge")


if __name__ == "__main__":
    test_engram_exact_ngrams_co_occurrence_bridge_and_hard_cap()
    test_pad_engram_checkpoint_roundtrip_legacy_rebuild_and_rerank_bridge()
    print("\nALL_MEMORY_ENGRAM_TESTS_PASSED")
