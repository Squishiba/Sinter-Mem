# Changelog

All notable changes to **Sinter (`sinter-memory`)** are documented in this file.

## v0.1.0 — Initial Open-Source Release

### Core Architecture
- Model-agnostic `MemoryAttentionAdapter` contract supporting GQA, MQA, MLA, QSA, and DSA layers across FP16, BF16, FP32, and `int8_per_token_head` KV banks.
- Fixed-address `UniversalMemoryBankPool` and `AsyncLeasePrewarmer` (`torch.inference_mode(False)` safe for CUDA/HIP graph capture and async RPC mutation).
- Portable dual-architecture Triton kernels (`_uam_mem_attn_kernel`, `_uam_lse_merge_kernel`) verified `0` VGPR/SGPR spills and `0 B` scratch on both CDNA1 `gfx908` (Wave64) and RDNA2 `gfx1030` (Wave32), plus `AuxStreamOverlapEngine` and `SinglePassVirtualTileHelper`.

### Memory Ball, Gating & Zero-Dreaming Minting
- `MemoryBall` with multi-layer spread, O(1) selective masking (`USE_ROW_BIAS=True`), and relative-balance Bus AGC.
- `AnalyticProjectionConsolidator` (symmetric Löwdin orthogonalization, optional MoE router-nullspace projection, key repulsion) and `SetTransformerConsolidator` (`SubsetMaskDropoutLoss`).
- Independent O(1) `LayerHiddenRelevanceGate` with both `vector` mode and matched-filter sliding-window `pool_mode="window_max"` (2-stage LogSumExp → hard-max MIL BCE).
- Zero-dreaming Perceiver `LessonWriterHead` (`uam-lesson-writer/v1`), portable `LessonCompiler` (`lessons.jsonl` → `.ball.pt` with `OFF_KL` native-skip and anisotropic-cone duplicate detection), and `sinter-mint` CLI (`instant`, `compile`, `info`, `remove`).
- 2-stage `LessonAdmissionHead` (`disposable` / `session` / `durable_lesson`) and async `AutoMintController` with hard-veto, self-veto, and `TOOL_OUTPUT` discovery support.

### Dual-Mode & Scaling
- Dual-Mode Sinter (`dual_mode.py`): routes `"behavior"` to Layer-L KV rows (`0` prompt tokens) and `"exact_fact"` to gated verbatim `ExactFactStore` micro-recall (`0` tokens unless active).
- Scalable backend (`scalable_index.py`): `IVFMIPSLessonIndex` (small-$N$ brute-force auto-bypass, `exact_prune` 100%-recall spherical triangle-inequality bounds, fast zero-copy packed `nprobe` MIPS), `extract_latest_turn_windows`, and `ActiveSlotSinterRuntime` (fixed `max_active * R` slot with JIT Löwdin sintering).

### Serving-Agnostic Adapters, C99 Runtime & Calibration
- Top-level `SinterEngine` facade and `import sinter` package alias.
- Zero-dependency pure-PyTorch / HuggingFace `attach_hf_model` (`sdpa_prepend` and `lse_merge`) with compatibility for Gemma 4 (`is_kv_shared_layer`, `attention_k_eq_v`, `v_norm`, `global_head_dim`, `text_config`), Mistral 3 multimodal, and Nemotron-H (`layer.mixer`, `layer.norm`, `hybrid_override_pattern`).
- Upstream `vLLM` / `SGLang` adapter (`VLLMSGLangSinterAdapter`).
- Portable `.sinter.bin` (`SNTR` v1 + IEEE CRC32) binary format and header-only C99/C++17 runtime (`c/sinter_ggml.h`) verified `<= 2.98e-7` max abs diff vs PyTorch.
- Layer-relative norm scaling (`compute_relative_max_norm`), global-attention candidate selection (`select_candidate_layers`), blowup-penalized scoring (`score_layer_probe`), and automatic `calibrate_hf_model` across 5 distinct model architectures.
- Self-contained Glass-Box Memory Console demo (`demo/server.py`, `demo/index.html`).

### Memory Lifecycle, Pruning & Self-Healing
- Added `MemoryLifecycleManager`, `LessonLifecycleRecord`, `ConflictCandidate`, and `LifecycleReport` (`universal_attn_memory/lifecycle.py`).
- Automatic $O(1)$ `record_fire(...)` telemetry in `SinterEngine.prepare_turn`, anchored single-row online pushback self-healing, auto-quarantine with `pinned=True` protection, domain conflict detection, reversible tombstones (`forget`, `supersede`, `archive`, `restore`), and stale pruning.
- Extended `AutoMintController` with `action: "add" | "replace" | "forget"` + `target_id` and conflict logging; extended `sinter-mint` CLI with `--mode prune` and `--mode restore`.

### Storage-Agnostic `LessonStore` Layer
- Added `StoredLesson`, `CompiledArtifactRef`, `LessonStore`, WAL/FTS5 `SQLiteLessonStore` (with automatic `LIKE` fallback and zero bulk tensor blobs), and `JsonlLessonStore` (`universal_attn_memory/store.py`).
- Wired optional `store` directly into `MemoryLifecycleManager` for automatic persistence and audit logging of fires, pushbacks, tombstones, pruning, and restores.
- **Extended `sinter-mint` CLI** with `--db`, `--mode import-jsonl`, and `--mode export-jsonl`.

### Project Tags & Project-Activity Smart Timer Fade
- Added `FADE_MODES`, `ProjectConfig`, `compute_retention`, `projects` table, and idempotent legacy `lessons` schema migration (`project_id`, `stability_turns`, `last_fired_turn`) across `SQLiteLessonStore`, `JsonlLessonStore`, and `MemoryLifecycleManager`.
- Added `record_turn`, `set_project`, `get_retention`, `retention_map`, `prune_faded`, and project-scoped `SinterEngine.prepare_turn(..., project_id=...)` with zero cross-project bleed and 100% full-strength active injection.

### Drop-In OpenAI Proxy & `llama.cpp` Guide
- Added zero-dependency stdlib `SinterOpenAIProxy`, `SinterProxyConfig`, `create_proxy_server`, and `sinter-proxy` CLI (`universal_attn_memory/proxy.py`) supporting `/health`, `/v1/models`, `/v1/chat/completions`, `/v1/completions`, SSE streaming, `X-Sinter-Project` scoping, `vllm_xargs.attn_memory` + Bus AGC, and `[Verified Memory]` / `[Standing Rules]` fallback.
- Added concise [`docs/llamacpp_integration.md`](docs/llamacpp_integration.md) and included `docs/*` in `MANIFEST.in`.

### Frutiger Aero Browser `Memory DB` Manager (`sinter-ui`)
- Added `sinter-ui` entry point (`universal_attn_memory/ui_cli.py`) opening directly onto `--default-tab db` (offline `--mock` when `--vllm-url` is omitted) and bundled `demo/` assets in `pyproject.toml` and `MANIFEST.in`.
- Wired WAL/FTS5 `SQLiteLessonStore` and `MemoryLifecycleManager` into `demo/server.py` with `--db`, `--default-tab`, and `/api/db/*` REST endpoints (`lessons`, `events`, `upsert`, `action`, `prune`, `export_jsonl`, `import_jsonl`).
- Added the 3rd Frutiger Aero **`Memory DB`** tab to `demo/index.html` with debounced search, status/type filter pills with live counts, inline `+ New Memory` / `Prune Stale` / `Import JSONL` drawers, editable inspector, compiled artifact badges, and lifecycle audit timeline.
