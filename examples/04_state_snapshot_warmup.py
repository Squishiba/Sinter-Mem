#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Runnable zero-download walkthrough: Unified State-Snapshot & Invisible Load-Time Warmup.

Demonstrates the complete real-world lifecycle on CPU in ~1 second (no GPU, no HF downloads):
  1. Populate a local SQLite `sinter.db` with universal + model-scoped memories.
  2. Attach a model via `InvisibleWarmupManager`:
     - Computes a deterministic `ModelFingerprint`
     - Automatically filters out memories scoped to other models
     - Captures pinned memories first in the background (0 startup blocking)
  3. Re-attach the same model -> instant warm cache hit (0 recaptures!).
  4. Edit one memory -> ONLY that edited memory re-snapshots automatically.
  5. Stack 2 active snapshots onto a frozen multi-turn prefix cache using
     `UnifiedStateSnapshotEngine.stack_onto_cache(...)`, proving:
     - Single-System-Block delimiter stripping (no duplicate `<system>` headers)
     - Ephemeral Clean-Branch immutability (`base_cache` stays bit-exact untouched!)

Run:
    python3 examples/04_state_snapshot_warmup.py
"""

from __future__ import annotations

import pathlib
import sys
import tempfile
from types import SimpleNamespace

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import torch
import torch.nn as nn

import sinter


# ---------------------------------------------------------------------------
# Tiny self-contained synthetic RoPE Transformer + chat tokenizer (CPU, 0 DL)
# ---------------------------------------------------------------------------

class _TinyTokenizer:
    """Minimal chat tokenizer mimicking `<bos><|sys|>...<|/sys|><|user|>...`."""

    bos_token_id = 1
    eos_token_id = 2
    chat_template = "synthetic"

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        toks = [10 + (abs(hash(w)) % 200) for w in text.split()] or [10]
        return ([self.bos_token_id] + toks) if add_special_tokens else toks

    def apply_chat_template(self, messages, tokenize=True, add_generation_prompt=True):
        ids = [self.bos_token_id]
        for m in messages:
            if m["role"] == "system":
                ids += [3, 4] + self.encode(m["content"]) + [5]
            elif m["role"] == "user":
                ids += [6] + self.encode(m["content"]) + [7]
        if add_generation_prompt:
            ids += [8]
        return ids

    def decode(self, ids) -> str:
        return " ".join(str(x) for x in ids)


class _TinyRotary(nn.Module):
    def __init__(self, head_dim: int, base: float = 10000.0):
        super().__init__()
        inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2).float() / head_dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def forward(self, x: torch.Tensor, position_ids: torch.Tensor):
        freqs = position_ids.float().unsqueeze(-1) * self.inv_freq.view(1, 1, -1)
        emb = torch.cat((freqs, freqs), dim=-1)
        return emb.cos().to(dtype=x.dtype), emb.sin().to(dtype=x.dtype)


class _TinyCacheLayer:
    def __init__(self):
        self.keys: torch.Tensor | None = None
        self.values: torch.Tensor | None = None
        self.is_initialized = False

    def update(self, k: torch.Tensor, v: torch.Tensor):
        if self.keys is None:
            self.keys, self.values = k, v
        else:
            self.keys = torch.cat((self.keys, k), dim=2)
            self.values = torch.cat((self.values, v), dim=2)
        self.is_initialized = True
        return self.keys, self.values


class _TinyCache:
    def __init__(self, config=None, num_layers: int = 2):
        n = getattr(config, "num_hidden_layers", num_layers) if config is not None else num_layers
        self.layers = [_TinyCacheLayer() for _ in range(n)]

    def get_seq_length(self) -> int:
        for layer in self.layers:
            if layer.keys is not None:
                return int(layer.keys.shape[2])
        return 0


class _TinyRoPEModel(nn.Module):
    """Minimal 2-layer causal model returning a KV cache with RoPE applied."""

    def __init__(self, vocab: int = 256, d_model: int = 32, n_kv: int = 2, head_dim: int = 16):
        super().__init__()
        self.config = SimpleNamespace(
            architectures=["TinyRoPEForCausalLM"],
            model_type="llama",
            num_hidden_layers=2,
            hidden_size=d_model,
            num_attention_heads=n_kv,
            num_key_value_heads=n_kv,
            head_dim=head_dim,
        )
        self.embed = nn.Embedding(vocab, d_model)
        self.k_projs = nn.ModuleList([nn.Linear(d_model, n_kv * head_dim, bias=False) for _ in range(2)])
        self.v_projs = nn.ModuleList([nn.Linear(d_model, n_kv * head_dim, bias=False) for _ in range(2)])
        self.model = SimpleNamespace(rotary_emb=_TinyRotary(head_dim), layers=[])
        self.n_kv = n_kv
        self.head_dim = head_dim

    def forward(self, input_ids: torch.Tensor, past_key_values=None, use_cache: bool = True):
        bsz, seq_len = input_ids.shape
        h = self.embed(input_ids)
        cache = past_key_values if past_key_values is not None else _TinyCache(self.config)
        past_len = cache.get_seq_length()
        pos = torch.arange(past_len, past_len + seq_len, device=input_ids.device).unsqueeze(0).expand(bsz, -1)
        cos, sin = self.model.rotary_emb(h, pos)
        for lid in range(2):
            k = self.k_projs[lid](h).view(bsz, seq_len, self.n_kv, self.head_dim).transpose(1, 2)
            v = self.v_projs[lid](h).view(bsz, seq_len, self.n_kv, self.head_dim).transpose(1, 2)
            k = sinter.apply_rope_key(k, cos, sin)
            cache.layers[lid].update(k, v)
        return SimpleNamespace(past_key_values=cache)


def main() -> None:
    torch.manual_seed(0)
    model = _TinyRoPEModel().eval()
    tokenizer = _TinyTokenizer()

    with tempfile.TemporaryDirectory(prefix="sinter_ex04_") as tmp:
        tmp_dir = pathlib.Path(tmp)
        store = sinter.SQLiteLessonStore(tmp_dir / "sinter.db")

        # 1) Save 3 realistic memories: 2 universal ("all") + 1 scoped to a different model
        store.put(
            sinter.StoredLesson(
                lesson_id="bash-strict",
                rule="Always start Bash scripts with #!/usr/bin/env bash and set -euo pipefail.",
                memory_type="behavior",
                pinned=True,
                model_scope="all",
            )
        )
        store.put(
            sinter.StoredLesson(
                lesson_id="home-nas",
                rule="Verified personal memory: home NAS is at 198.51.100.42:9443.",
                memory_type="exact_fact",
                model_scope="all",
            )
        )
        store.put(
            sinter.StoredLesson(
                lesson_id="other-model-quirk",
                rule="Workaround that only applies to a completely different model.",
                memory_type="behavior",
                model_scope="fp_other_model_only",
            )
        )

        # 2) First load: InvisibleWarmupManager fingerprints the model & warms in the background
        warmup = sinter.InvisibleWarmupManager(store, cache_dir=tmp_dir / "snapshots")
        fp = sinter.compute_model_fingerprint(model, model_id="tiny-demo-model")
        print(f"1) Model loaded: id={fp.model_id} fingerprint={fp.fingerprint}")

        warmup.attach_model(model, tokenizer, model_id="tiny-demo-model", block=False)
        warmup.wait(timeout=10.0)
        st1 = warmup.status()
        print(
            f"   First warmup complete: total={st1.total} captured={st1.captured} warm_hits={st1.warm_hits} "
            f"(other-model-quirk excluded -> {warmup.get_snapshot('other-model-quirk') is None})"
        )
        assert st1.total == 2 and st1.captured == 2 and st1.warm_hits == 0
        assert warmup.get_snapshot("other-model-quirk") is None

        # 3) Second load of the same model -> 100% warm disk reuse (0 forward passes!)
        warmup.attach_model(model, tokenizer, model_id="tiny-demo-model", block=True)
        st2 = warmup.status()
        print(f"2) Second load (warm cache): total={st2.total} warm_hits={st2.warm_hits} captured={st2.captured}")
        assert st2.warm_hits == 2 and st2.captured == 0

        # 4) Edit 1 memory -> ONLY that edited memory re-snapshots on next load!
        edited = store.get("home-nas")
        assert edited is not None
        edited.rule = "Verified personal memory: home NAS moved to 198.51.100.42:9444."
        store.put(edited)
        warmup.attach_model(model, tokenizer, model_id="tiny-demo-model", block=True)
        st3 = warmup.status()
        print(f"3) After editing 1 memory: warm_hits={st3.warm_hits} recaptured={st3.captured}")
        assert st3.warm_hits == 1 and st3.captured == 1

        # 5) Stack 2 active snapshots onto a frozen 24-token conversation prefix cache
        base_prompt = torch.randint(10, 200, (1, 24))
        with torch.no_grad():
            base_cache = model(base_prompt, use_cache=True).past_key_values
        base_k0_before = base_cache.layers[0].keys.clone()

        snap_engine = sinter.UnifiedStateSnapshotEngine()
        s1 = warmup.get_snapshot("bash-strict")
        s2 = warmup.get_snapshot("home-nas")
        assert s1 is not None and s2 is not None

        branch_cache = snap_engine.stack_onto_cache(base_cache, [s1, s2], model)

        # Verify Single-System-Block length (no duplicate open/close headers!)
        expected_len = (
            24
            + (s1.n_total - s1.n_close - s1.bos_len)
            + (s2.n_total - s2.n_open)
        )
        actual_len = branch_cache.get_seq_length()
        # Verify Ephemeral Clean-Branch: base_cache was NEVER mutated!
        base_diff = float((base_cache.layers[0].keys - base_k0_before).abs().max().item())
        print(
            f"4) Turn-boundary clean-branch stack: base_len=24 -> branch_len={actual_len} "
            f"(expected={expected_len}, single-system-block=OK), base_cache_drift={base_diff:.6f}"
        )
        assert actual_len == expected_len
        assert base_diff == 0.0

        warmup.shutdown()
        store.close()
        print("STATE_SNAPSHOT_WALKTHROUGH_OK")


if __name__ == "__main__":
    main()
